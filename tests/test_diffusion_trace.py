import os

import numpy as np
import pytest

from nyssa_bench.policies import diffusion_trace as m


def fixture():
    steps = [
        {
            "observation": {"raw": [0]},
            "info": {
                "proposed_action_timestamp": 0,
                "proposed_action_age_steps": i,
                "policy_action_chunk_size": 4 if i == 0 else 0,
                "action_before_stressors": [i + 1] * 7,
            },
            "terminated": i == 1,
            "truncated": False,
        }
        for i in range(2)
    ]
    for s in steps:
        s["info"]["action_before_stressors"] = np.divide(
            s["info"]["action_before_stressors"], 16
        ).tolist()
    plan = {
        "history": np.zeros((2, 128)),
        "actions": np.arange(16)[:, None] * np.ones((1, 7)) / 16,
        "started_ns": 10,
        "generated_ns": 20,
    }
    return steps, {"plans": {"0": plan}, "executed_ns": {"0": 21, "1": 22}}


def test_partial():
    assert m.audit_commands(*fixture()) == {
        "steps": 2,
        "discarded": 2,
        "age_ns": [1, 2],
    }


@pytest.mark.parametrize("key", ["clock", "action", "history", "terminal", "tail", "commit"])
def test_mismatch(key):
    steps, trace = fixture()
    if key == "clock":
        trace["executed_ns"]["1"] = 19
    if key == "action":
        steps[0]["info"]["action_before_stressors"] = [0] * 7
    if key == "history":
        trace["plans"]["0"]["history"][0, 0] = 1
    if key == "terminal":
        steps[0]["truncated"] = True
    if key == "tail":
        trace["plans"]["0"]["actions"][-1, 0] = np.nan
    if key == "commit":
        steps[0]["info"]["policy_action_chunk_size"] = 3
    with pytest.raises(ValueError):
        m.audit_commands(steps, trace)


def test_bundle():
    root = os.getenv("NYSSA_TRACE_ROOT")
    if not root:
        pytest.skip("requires recorded pilot")
    for task in m.TASK_IDS:
        assert m.audit_bundle(root, task)["early_stop"]


def test_condition_rejects_changed_executed_action_and_incomplete_tail():
    steps, _ = fixture()
    for step in steps:
        step["action"] = step["info"]["action_before_stressors"].copy()
    episode = {"steps": steps}
    m._audit_condition(episode, "clean", "condition")
    m._audit_condition(episode, "early_stop", "condition")
    steps[-1]["terminated"] = False
    with pytest.raises(ValueError, match="termination"):
        m._audit_condition(episode, "clean", "condition")
    steps[-1]["action"][0] = 0
    with pytest.raises(ValueError, match="differs"):
        m._audit_condition(episode, "early_stop", "condition")
