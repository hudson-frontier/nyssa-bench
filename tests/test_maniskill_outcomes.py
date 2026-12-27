from types import SimpleNamespace

import numpy as np
import pytest

from nyssa_bench.policies.zero_action_policy import ZeroActionPolicy
from scripts.check_maniskill_outcomes import _execute, summarize


def test_outcomes_distinguish_transient_success_and_a_censored_endpoint():
    drop = summarize([False, True, False], terminated=False, truncated=True, horizon=3)
    assert drop["success_at_any_step"] and not drop["final_success"]
    assert drop["first_success_step"] == 1 and drop["post_success_steps"] == 1
    assert not drop["terminated_on_first_success"] and not drop["post_success_unobserved"]
    early = summarize([True], terminated=True, truncated=False, horizon=3)
    assert early["first_success_step"] == 0 and early["post_success_steps"] == 0
    assert early["terminated_on_first_success"] and early["post_success_unobserved"]
    stopped = summarize([False, True], terminated=False, truncated=False, horizon=3)
    assert stopped["post_success_unobserved"] and not stopped["terminated_on_first_success"]
    miss = summarize([False] * 3, terminated=False, truncated=True, horizon=3)
    assert miss["first_success_step"] is None and miss["post_success_steps"] is None


@pytest.mark.parametrize("values", [[], [False] * 4, [0, 1], [None]])
def test_outcome_trace_requires_bounded_explicit_scores(values):
    with pytest.raises(ValueError, match="outcome trace"):
        summarize(values, terminated=False, truncated=False, horizon=3)


TASK = SimpleNamespace(task_id="maniskill_pick_cube", robot="panda", success={"max_steps": 3, "control_mode": "cartesian"})


class Engine:
    max_steps = 3
    rate = 20
    early = False

    def load_task(self, task):
        self.task = task

    def reset(self, seed):
        self.step_count = 0
        self.obs = {"action_space": {"type": "box", "shape": [2], "low": [-1.0] * 2, "high": [1.0] * 2}}
        return self.obs, {"simulator_seed": seed, "simulator_configuration": {
            "robot_uid": self.task.robot, "horizon_steps": self.max_steps,
            "controller": self.task.success["control_mode"], "control_hz": self.rate,
        }}

    def step(self, command):
        self.step_count += 1
        return self.obs, 0.0, self.early, self.step_count == self.max_steps, {"success": bool(command[0])}

    def close(self):
        self.closed = True


def test_control_lanes_use_the_full_horizon_even_after_an_earlier_hit():
    positive = _execute(TASK, 17, fixture=[[0.5, 0], [0, 0], [0, 0]], factory=Engine)
    negative = _execute(TASK, 17, policy=ZeroActionPolicy(), factory=Engine)
    assert positive["initial_observation_sha256"] == negative["initial_observation_sha256"]
    assert positive["success_trace"] == [True, False, False]
    assert negative["success_trace"] == [False] * 3
    assert not positive["final_success"] and not negative["success_at_any_step"]


@pytest.mark.parametrize("command", [[0], [0, 0, 0], [1.5, 0], [np.nan, 0]])
def test_control_rejects_commands_before_the_engine_can_fit_them(command):
    engine = Engine()
    with pytest.raises(ValueError, match="invalid command"):
        _execute(TASK, 21, fixture=[command], factory=lambda: engine)
    assert engine.closed and not engine.step_count


def test_control_rejects_early_end_or_an_unexpected_rate():
    engine = Engine()
    engine.early = True
    with pytest.raises(ValueError, match="stopped"):
        _execute(TASK, 21, policy=ZeroActionPolicy(), factory=lambda: engine)
    engine.rate = 10
    with pytest.raises(ValueError, match="live simulator"):
        _execute(TASK, 21, policy=ZeroActionPolicy(), factory=lambda: engine)
