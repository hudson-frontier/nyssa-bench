from types import SimpleNamespace

import numpy as np
import pytest

from scripts import verify_cube_bc as verify


class Native:
    def start_episode(self):
        self.calls = 0

    def __call__(self, obs):
        assert obs["flat"].shape == (128,) and obs["flat"].dtype == np.float32
        self.calls += 1
        return np.full(7, self.calls / 4)


def _episode(task="maniskill_push_cube"):
    space = {"type": "box", "shape": [7], "low": [-1] * 7, "high": [1] * 7}
    steps = [SimpleNamespace(
        action=[value] * 7, info={"action_before_stressors": [value] * 7},
        observation={"raw": {}, "action_space": space},
    ) for value in (0.25, 0.5)]
    return SimpleNamespace(task_id=task, seed=10, episode_index=0, simulator_seed=10,
                           initial_observation_sha256="f" * 64, initial_task_state_sha256=None,
                           simulator_configuration={}, stressor_context={}, steps=steps)


@pytest.fixture
def encoded(monkeypatch):
    def history(_):
        return SimpleNamespace(encode=lambda raw: np.zeros(128))
    monkeypatch.setattr(verify, "_history", history)
    return _episode()


def test_native_comparison_resets_and_checks_pre_delay_commands(encoded):
    policy = Native()
    assert verify.compare_episode(policy, encoded, shifted=False) == 0
    encoded.steps[0].action = [0] * 7
    assert verify.compare_episode(policy, encoded, shifted=True) == 0
    with pytest.raises(ValueError, match="clean command"):
        verify.compare_episode(policy, encoded, shifted=False)
    encoded.steps[0].info["action_before_stressors"] = [0] * 7
    with pytest.raises(ValueError, match="native proposal"):
        verify.compare_episode(policy, encoded, shifted=True)


@pytest.mark.parametrize("value", [[0] * 6, [0] * 8, [[0] * 7], [True] * 7, [1.01] * 7, [np.nan] * 7])
def test_native_commands_are_never_fitted_or_clipped(value):
    with pytest.raises(ValueError, match="seven"):
        verify._vector(value)


def test_rejects_training_alias_and_missing_delay(monkeypatch):
    ep = _episode()
    run = SimpleNamespace(episodes=[ep], metadata={"engine_name": "maniskill",
                          "policy_metadata": {"adapter_id": "cube_robomimic"}, "seed": 79})
    monkeypatch.setattr(verify, "require_unassisted_policy_actions", lambda run: None)
    verify._check_run(run, ep.task_id, [1], False)
    with pytest.raises(ValueError, match="training"):
        verify._check_run(run, ep.task_id, [ep.seed + 2**32], False)
    with pytest.raises(ValueError, match="missing delayed"):
        verify._check_run(run, ep.task_id, [1], True)
    ep.stressor_context["applications"] = [1]
    with pytest.raises(ValueError, match="unexpected shift"):
        verify._check_run(run, ep.task_id, [1], False)


def test_history_route_rejects_unknown_task():
    with pytest.raises(ValueError, match="unknown cube"):
        verify._history("other")
