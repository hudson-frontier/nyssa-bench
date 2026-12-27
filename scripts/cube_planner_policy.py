"""Closed-loop cube planners for the pinned ManiSkill 3.0.1 reference tasks."""

from importlib.metadata import version
from pathlib import Path

import numpy as np

from nyssa_bench.policies.base import Policy
from nyssa_bench.policies.identity import artifact_digests, control_artifacts
from nyssa_bench.policies.scripted_oracle_policy import ScriptedOraclePolicy
from scripts import (
    contact_pose_replay,
    pick_cube_route,
    push_cube_route,
    stack_cube_route,
)

PICK = "maniskill_pick_cube"
PUSH = "maniskill_push_cube"
STACK = "maniskill_stack_cube"
TASKS = {PICK: ("panda", 80), PUSH: ("panda", 80), STACK: ("panda_wristcam", 120)}


def _array(value, size):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    vector = np.asarray(value, dtype=np.float32).reshape(size)
    if not np.isfinite(vector).all():
        raise ValueError("nonfinite cube observation")
    return vector


def _flag(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    flag = np.asarray(value).item()
    if type(flag) is not bool:
        raise ValueError("expected a boolean cube grasp flag")
    return flag


class CubePlanner(Policy):
    """Run the collection controllers one action at a time, with fresh per-episode state."""

    component_id = "reference_cube_planner"

    def __init__(self):
        self._commands = None
        self._task = None
        self._held = False

    def identity_artifacts(self):
        return control_artifacts(
            {
                "adapter": Path(__file__), "controller_math": Path(contact_pose_replay.__file__),
                "oracle_wrapper": Path(ScriptedOraclePolicy.control_step_hook.__code__.co_filename),
                PICK: Path(pick_cube_route.__file__), PUSH: Path(push_cube_route.__file__),
                STACK: Path(stack_cube_route.__file__),
            },
            {
                "control_mode": "pd_ee_delta_pose", "translation_limits_m": [-0.1, 0.1],
                "rotation_scale_rad": -0.1, "stack_cube_half_size_m": 0.02,
                "stack_feedback": "simulator is_cubeA_grasped after each executed step",
                "scipy": version("scipy"), "numpy": version("numpy"),
            },
        )

    def metadata(self):
        return {
            "adapter_id": "scripted_oracle", "policy_id": "planner_oracle", "policy_family": "planner_oracle",
            "policy_version": "0.1.0", "checkpoint_id": "maniskill-cube-planners-v1",
            "identity_kind": "implementation", "observation_modalities": ["state_dict"],
            "action_representation": "pd_ee_delta_pose", "action_dimension": 7,
            "prediction_horizon": 1, "execution_horizon": 1, "device": "cpu",
            **artifact_digests(self.identity_artifacts()),
        }

    def reset(self, task=None, seed=None):
        self.close()
        key = getattr(task, "task_id", None)
        if key not in TASKS or task.engine != "maniskill":
            raise ValueError("expected a supported ManiSkill cube task")
        robot, horizon = TASKS[key]
        if (
            task.robot != robot or task.success.get("control_mode") != "pd_ee_delta_pose"
            or task.success.get("max_steps") != horizon or task.success.get("action_dimensions") != 7
        ):
            raise ValueError("unexpected reference cube controller, robot or horizon")
        self._task = key
        self._held = False
        args = (np.full(3, -0.1, dtype=np.float32), np.full(3, 0.1, dtype=np.float32), -0.1, horizon)
        if key == STACK:
            self._commands = stack_cube_route.stack_cube_commands(*args, 2 * float(np.float32(0.02)))
        elif key == PUSH:
            self._commands = push_cube_route.push_cube_commands(*args)
        else:
            self._commands = pick_cube_route.pick_cube_commands(*args)
        next(self._commands)

    def control_step_hook(self):
        return self

    def on_lifecycle(self, context, payload):
        if context.phase != "after_engine_step" or context.branch_kind is not None or self._task != STACK:
            return
        if context.task_id != STACK or self._held is not None:
            raise ValueError("unexpected StackCube transition")
        self._held = _flag(payload["info"]["is_cubeA_grasped"])

    def act(self, observation):
        if self._commands is None:
            raise RuntimeError("reset the cube planner before requesting an action")
        space = observation.get("action_space", {})
        if (
            space.get("type") != "box" or space.get("shape") != [7]
            or space.get("low") != [-1.0] * 7 or space.get("high") != [1.0] * 7
        ):
            raise ValueError("cube planner requires seven normalized Cartesian commands")
        extra = observation["raw"]["extra"]
        values = {"tcp_pose": _array(extra["tcp_pose"], 7)}
        if self._task == STACK:
            if self._held is None:
                raise RuntimeError("missing StackCube transition feedback")
            for key in ("cubeA_pose", "cubeB_pose"):
                values[key] = _array(extra[key], 7)
        else:
            values.update(obj_pose=_array(extra["obj_pose"], 7), goal_pos=_array(extra["goal_pos"], 3))
            if self._task == PICK:
                values["is_grasped"] = _flag(extra["is_grasped"])
        try:
            action = self._commands.send((values, {"is_cubeA_grasped": self._held}))
        except StopIteration:
            self.close()
            raise RuntimeError("cube planner exceeded the task horizon") from None
        if self._task == STACK:
            self._held = None
        return action

    def close(self):
        if self._commands is not None:
            self._commands.close()
        self._commands = None
        self._task = None


def create_policy():
    return CubePlanner()
