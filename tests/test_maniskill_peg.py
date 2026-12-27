from types import SimpleNamespace

import numpy as np
import pytest

from nyssa_bench.core.episode import EpisodeResult, StepRecord
from nyssa_bench.core.task import TaskSpec
from nyssa_bench.engines.maniskill_adapter import ManiSkillEngine
from nyssa_bench.engines.maniskill_peg import (
    PEG_TASK,
    verify_peg_episode,
    verify_peg_step,
)


@pytest.mark.parametrize("position, verdict", [
    ([-0.015, 0.02, -0.02], True), ([-0.01501, 0, 0], False),
    ([0, -0.02001, 0], False), ([0, 0, 0.02001], False), ([0, 0.018, 0.018], True),
])
def test_native_peg_uses_componentwise_inclusive_bounds(position, verdict):
    info = {"peg_head_pos_at_hole": np.array([position], np.float32), "success": verdict}
    verify_peg_step(info, float(np.float32(0.02)))
    with pytest.raises(ValueError, match="verdict"):
        verify_peg_step({**info, "success": not verdict}, float(np.float32(0.02)))


@pytest.mark.parametrize("position", [None, True, [0, 0], [0, 0, np.inf], [0, 0, np.nan], ["0", "0", "0"]])
def test_peg_rejects_invalid_head_measurements(position):
    with pytest.raises(ValueError, match="finite"):
        verify_peg_step({"peg_head_pos_at_hole": position, "success": False}, 0.02)


def _episode():
    episode = EpisodeResult(PEG_TASK, 0, 7, True, None, {})
    for i, x in enumerate((-0.08, 0.0)):
        raw = {"extra": {"box_hole_radius": [0.02]}}
        info = {"peg_head_pos_at_hole": [[x, 0, 0]], "success": bool(i)}
        episode.steps.append(StepRecord({"raw": raw}, [0.0] * 7, 0.0, bool(i), False, info))
    return episode


def test_peg_checks_intermediate_verdict_and_final_result():
    episode = _episode()
    verify_peg_episode(episode, observation_noise=False)
    episode.steps[0].info["success"] = True
    with pytest.raises(ValueError, match="post-action"):
        verify_peg_episode(episode, observation_noise=False)
    episode = _episode()
    episode.success = False
    with pytest.raises(ValueError, match="final"):
        verify_peg_episode(episode, observation_noise=False)


def test_peg_requires_fixed_unperturbed_radius_under_observation_noise():
    episode = _episode()
    with pytest.raises(ValueError, match="unperturbed"):
        verify_peg_episode(episode, observation_noise=True)
    for step in episode.steps:
        step.info["peg_hole_radius_m"] = 0.02
    episode.steps[0].observation["raw"]["extra"]["box_hole_radius"] = [0.03]
    verify_peg_episode(episode, observation_noise=True)
    with pytest.raises(ValueError, match="observation"):
        verify_peg_episode(episode, observation_noise=False)
    episode.steps[1].info["peg_hole_radius_m"] = 0.05
    with pytest.raises(ValueError, match="changing"):
        verify_peg_episode(episode, observation_noise=True)


def test_adapter_keeps_peg_geometry_out_of_extra_policy_fields(monkeypatch):
    engine = ManiSkillEngine()
    engine.task_spec = TaskSpec.load(PEG_TASK)
    observation = {"extra": {"box_hole_radius": [0.02]}}
    info = {"success": True, "peg_head_pos_at_hole": [[0, 0.019, 0]]}
    engine.env = SimpleNamespace(step=lambda _: (observation, 1, True, False, info))
    monkeypatch.setattr(engine, "_coerce_action", lambda a: a)
    wrapped, _, _, _, result = engine.step([0] * 7)
    assert result["peg_hole_radius_m"] == 0.02
    assert wrapped["raw"] == observation
    assert set(wrapped["raw"]["extra"]) == {"box_hole_radius"}
    info["success"] = False
    with pytest.raises(ValueError, match="verdict"):
        engine.step([0] * 7)
    del info["success"]
    with pytest.raises(ValueError, match="missing native"):
        engine.step([0] * 7)


def test_non_reference_observation_mode_keeps_native_behavior(monkeypatch):
    engine = ManiSkillEngine()
    engine.task_spec = TaskSpec.load(PEG_TASK)
    engine._requested_configuration = {"obs_mode": "state"}
    engine.env = SimpleNamespace(step=lambda _: (np.zeros(13), 0.0, False, False, {"success": False}))
    monkeypatch.setattr(engine, "_coerce_action", lambda a: a)
    obs, _, _, _, info = engine.step([0] * 7)
    assert obs["raw"].shape == (13,)
    assert info == {"success": False}
