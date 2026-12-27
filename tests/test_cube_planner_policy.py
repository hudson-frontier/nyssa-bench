from types import SimpleNamespace

import numpy as np
import pytest

from nyssa_bench.core.task import TaskSpec
from nyssa_bench.policies.scripted_oracle_policy import ScriptedOraclePolicy
from nyssa_bench.runners.lifecycle import LifecycleContext
from scripts.cube_planner_policy import PICK, PUSH, STACK, CubePlanner


def _observation():
    return {
        "raw": {"extra": {
            "tcp_pose": [[0, 0, 0.085, 0, 1, 0, 0]],
            "obj_pose": [[0, 0, 0.02, 1, 0, 0, 0]], "goal_pos": [[0.2, 0.1, 0.12]],
            "cubeA_pose": [[0, 0, 0.02, 1, 0, 0, 0]], "cubeB_pose": [[0.2, 0.1, 0.02, 1, 0, 0, 0]],
            "is_grasped": [False],
        }},
        "action_space": {"type": "box", "shape": [7], "low": [-1] * 7, "high": [1] * 7},
    }


@pytest.mark.parametrize("task_id", [PICK, PUSH, STACK])
def test_cube_planner_uses_bounded_actions_and_resets_every_episode(task_id):
    pytest.importorskip("scipy")
    task = TaskSpec.load(task_id)
    policy = CubePlanner()
    obs = _observation()
    with pytest.raises(RuntimeError, match="reset"):
        policy.act(obs)
    policy.reset(task, 3)
    first = policy.act(obs)
    assert first.shape == (7,) and first.dtype == np.float32 and np.abs(first).max() <= 1
    assert first[-1] == (-1 if task_id == PUSH else 1)
    if task_id == STACK:
        policy.on_lifecycle(LifecycleContext(STACK, 0, 3, "after_engine_step", 0),
                            {"info": {"is_cubeA_grasped": [False]}})
    obs["raw"]["extra"]["tcp_pose"][0][2] = 0.025
    policy.act(obs)
    policy.reset(task, 4)
    np.testing.assert_array_equal(policy.act(_observation()), first)
    policy.close()
    with pytest.raises(RuntimeError, match="reset"):
        policy.act(obs)


def test_oracle_hook_uses_only_main_rollout_feedback(monkeypatch):
    pytest.importorskip("scipy")
    monkeypatch.setenv("NYSSA_SCRIPTED_ORACLE_POLICY", "scripts.cube_planner_policy:create_policy")
    policy = ScriptedOraclePolicy()
    hook = policy.control_step_hook()
    assert isinstance(hook, CubePlanner)
    assert policy.metadata()["policy_family"] == "planner_oracle"
    policy.reset(TaskSpec.load(STACK), 2)
    obs = _observation()
    policy.act(obs)
    branch = LifecycleContext(STACK, 0, 2, "after_engine_step", 0, branch_kind="counterfactual")
    hook.on_lifecycle(branch, {"info": {"is_cubeA_grasped": [True]}})
    with pytest.raises(RuntimeError, match="feedback"):
        policy.act(obs)
    context = LifecycleContext(STACK, 0, 2, "after_engine_step", 0)
    with pytest.raises(ValueError, match="boolean"):
        hook.on_lifecycle(context, {"info": {"is_cubeA_grasped": [1]}})
    hook.on_lifecycle(context, {"info": {"is_cubeA_grasped": [False]}})
    with pytest.raises(ValueError, match="unexpected"):
        hook.on_lifecycle(context, {"info": {"is_cubeA_grasped": [True]}})
    obs["raw"]["extra"]["tcp_pose"][0][2] = 0.025
    assert policy.act(obs)[-1] == -1
    hook.on_lifecycle(LifecycleContext(STACK, 0, 2, "after_engine_step", 1),
                      {"info": {"is_cubeA_grasped": [True]}})
    assert policy.act(obs)[2] > 0
    policy.close()


def test_planner_rejects_other_tasks_invalid_controllers_and_nonfinite_state():
    policy = CubePlanner()
    task = TaskSpec.load(PICK)
    policy.reset(task, 1)
    obs = _observation()
    obs["action_space"]["shape"] = [6]
    with pytest.raises(ValueError, match="seven normalized"):
        policy.act(obs)
    obs = _observation()
    obs["raw"]["extra"]["tcp_pose"][0][0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        policy.act(obs)
    with pytest.raises(ValueError, match="controller"):
        policy.reset(SimpleNamespace(task_id=PICK, robot="fetch", engine="maniskill"), 2)
    with pytest.raises(ValueError, match="supported"):
        policy.reset(TaskSpec.load("maniskill_push_t"), 3)
    with pytest.raises(RuntimeError, match="reset"):
        policy.act(obs)
