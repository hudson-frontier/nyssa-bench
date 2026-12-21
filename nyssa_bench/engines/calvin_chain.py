"""Experimental CalvinChain profile. Optional dependencies load on demand."""

import os
from copy import deepcopy
from pathlib import Path

import numpy as np

from nyssa_bench.core.task import TaskSpec
from nyssa_bench.engines.base import NyssaEngine

GOALS = ("open_drawer", "close_drawer", "turn_on_lightbulb")


def profile():
    return TaskSpec(
        "calvin_drawer_light",
        "calvin",
        "Panda",
        "validation",
        "Open and close the drawer then turn on the light",
        success={"max_steps": 1080},
    )


def _make():
    import hydra
    from calvin_agent.evaluation.utils import get_env_state_for_initial_condition
    from calvin_env.envs.play_table_env import get_env
    from omegaconf import OmegaConf

    root = Path(os.environ["NYSSA_CALVIN_ROOT"]) / "calvin_models" / "conf"
    oracle = hydra.utils.instantiate(
        OmegaConf.load(root / "callbacks/rollout/tasks/new_playtable_tasks.yaml")
    )
    labels = OmegaConf.load(root / "annotations/new_playtable_validation.yaml")
    start = get_env_state_for_initial_condition(
        {
            "slider": "left",
            "drawer": "closed",
            "lightbulb": 0,
            "led": 0,
            "red_block": "table",
            "blue_block": "slider_right",
            "pink_block": "table",
            "grasped": 0,
        }
    )
    env = get_env(Path(os.environ["NYSSA_CALVIN_DATA"]) / "validation", show_gui=False)
    return env, oracle, labels, start


class CalvinChain(NyssaEngine):
    def __init__(self, factory=_make):
        self.factory = factory
        self.env = self.frame = self.task = None
        self.ready = False

    def load_task(self, task_spec):
        self.close()
        self.task = None
        if task_spec != profile():
            raise ValueError("incompatible task profile")
        self.task = task_spec

    def reset(self, seed=None):
        self.close()
        if self.task is None:
            raise RuntimeError("load task first")
        seed = 0 if seed is None else seed
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("invalid seed")
        self.t = 0
        try:
            obs, info = self._start(seed)
            self.ready = True
            return obs, info
        except Exception:
            self.close()
            raise

    def step(self, action):
        if not self.ready:
            raise RuntimeError("reset required")
        self.ready = False
        result = self._advance(action)
        self.ready = not (result[2] or result[3])
        return result

    def get_state(self):
        return {}

    def close(self):
        self.ready = False
        env, self.env = self.env, None
        self.frame = None
        if env is not None:
            self._shutdown(env)

    def _shutdown(self, env):
        env.close()

    def render(self):
        return None if self.frame is None else self.frame.copy()

    def _obs(self, raw):
        result = {}
        for view in ("rgb_static", "rgb_gripper"):
            image = np.asarray(raw["rgb_obs"][view])
            if (
                image.ndim != 3
                or image.shape[-1] != 3
                or not image.size
                or image.dtype != np.uint8
            ):
                raise ValueError(view)
            result[view] = image.copy()
        self.frame = result["rgb_static"].copy()
        state = np.asarray(raw["robot_obs"])
        if state.shape != (15,) or not np.isfinite(state).all():
            raise ValueError("robot state")
        return {
            **result,
            "robot_obs": state.copy(),
            "instruction": self.prompts[min(len(self.history), len(GOALS) - 1)],
        }

    def _start(self, seed):
        self.env, self.oracle, labels, start = self.factory()
        self.prompts = [labels[k][0] for k in GOALS]
        if not all(isinstance(x, str) and x.strip() for x in self.prompts):
            raise ValueError("empty instruction")
        self.env.reset(robot_obs=start[0], scene_obs=start[1])
        self.baseline = deepcopy(self.env.get_info())
        self.history = []
        self.elapsed = 0
        return self._obs(self.env.get_obs()), {
            "requested_seed": seed,
            "start": "fixed",
            "goals": GOALS,
        }

    def _advance(self, action):
        a = np.asarray(action)
        if (
            a.shape != (7,)
            or a.dtype.kind not in "fiu"
            or not np.isfinite(a).all()
            or (a > 1).any()
            or (a < -1).any()
            or a[-1] not in (-1, 1)
        ):
            raise ValueError("invalid relative action")
        raw, _, done, info = self.env.step(a.astype(float))
        self.elapsed += 1
        self.t += 1
        goal = GOALS[len(self.history)]
        matched = goal in self.oracle.get_task_info_for_set(self.baseline, info, {goal})
        if matched:
            self.history.append((goal, self.t))
            self.baseline = deepcopy(info)
            self.elapsed = 0
        success = len(self.history) == len(GOALS)
        terminal = success or bool(done)
        return (
            self._obs(raw),
            float(matched),
            terminal,
            self.elapsed >= 360 and not terminal,
            {
                "goal": goal,
                "success": success,
                "history": self.history.copy(),
                "goal_changed": matched and not terminal,
            },
        )
