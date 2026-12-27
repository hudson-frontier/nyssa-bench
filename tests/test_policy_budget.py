import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from nyssa_bench.policy_tracks.artifacts import load_policy_track_registry
from scripts import plan_policy_budget as budget

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs/policy_tracks/nyssa_policy_tracks_v0_1.json"


def test_paired_variance_and_zero_disagreements_are_diagnostic():
    outcomes = budget._outcomes([True, True, False], [True, False, True])
    assert outcomes["paired_sample_variance"] == 1
    assert outcomes["lost"] == outcomes["gained"] == 1
    assert outcomes["paired_difference"] == 0
    constant = budget._outcomes([False] * 3, [False] * 3)
    assert constant["paired_sample_variance"] == 0
    assert constant["clean_ci95"][1] > 0.5
    with pytest.raises(ValueError, match="two paired"):
        budget._outcomes([True], [True])


def _pilot(tmp_path):
    registry = load_policy_track_registry(REGISTRY)
    pilot = {track.track_id: {task: {} for task in track.evaluation_task_ids}
             for track in registry.tracks if track.required_for_release}
    path = tmp_path / "pilot.json"
    path.write_text(json.dumps(pilot))
    return path


def _pair(root, entry, track, task):
    return {task: "same"}, {
        "identity": {"checkpoint_sha256": track.track_id},
        "clean": {"seconds_per_episode": 1, "pinned_bytes_per_episode": 100},
        "shifted": {"seconds_per_episode": 2, "pinned_bytes_per_episode": 200},
        "fingerprint_sha256": {lane: f"{task}-{track.track_id}-{lane}" for lane in ("clean", "shifted")},
        "shift_seed": 401,
    }


def test_registry_budget_keeps_floor_and_excludes_optional_tracks(tmp_path, monkeypatch):
    monkeypatch.setattr(budget, "_pair", _pair)
    report = budget.plan_budget(REGISTRY, ROOT, _pilot(tmp_path))
    assert report["release_ready"] is False
    assert report["planned_episodes"] == 7200
    assert report["projected_serial_hours"] == 3
    assert report["projected_pinned_bytes"] == 1_080_000
    shared = report["shared_schedule"]
    assert shared["reference_episodes"] == 12_600
    assert shared["reference_steps_at_full_horizon"] == 1_799_000
    starts = shared["minimum_starts_by_task"]
    assert len(starts) == 12 and sum(starts.values()) == 1800
    assert {k for k, v in starts.items() if v == 300} == set(load_policy_track_registry(REGISTRY).benchmark_task_subset)
    assert sorted(starts.values()) == [100] * 9 + [300] * 3
    assert report["worst_case_wilson_width"] <= 0.2
    assert len(report["cells"]) == 12


def test_budget_rejects_mismatched_starts_and_incomplete_tracks(tmp_path, monkeypatch):
    path = _pilot(tmp_path)

    def different(root, entry, track, task):
        _, row = _pair(root, entry, track, task)
        return {task: track.track_id}, row

    monkeypatch.setattr(budget, "_pair", different)
    with pytest.raises(ValueError, match="starts differ"):
        budget.plan_budget(REGISTRY, ROOT, path)
    path.write_text("{}")
    with pytest.raises(ValueError, match="required tracks"):
        budget.plan_budget(REGISTRY, ROOT, path)


@pytest.mark.parametrize("change", [
    {"simulator_configuration": {"reset_options": {"reconfigure": True}}},
    {"simulator_seed": 4},
    {"episode_index": 1},
    {"initial_observation_sha256": "b" * 64},
])
def test_same_observation_is_insufficient_for_cross_track_pairing(tmp_path, monkeypatch, change):
    def differing_reset(root, entry, track, task):
        _, row = _pair(root, entry, track, task)
        data = {
            "task_id": task, "seed": 3, "episode_index": 0,
            "initial_observation_sha256": "a" * 64, "initial_task_state_sha256": None,
            "simulator_seed": 3, "simulator_configuration": {"reset_options": {}},
        }
        if track.track_id == "robomimic_bc":
            data.update(change)
        return budget._start_evidence([SimpleNamespace(**data)]), row

    monkeypatch.setattr(budget, "_pair", differing_reset)
    with pytest.raises(ValueError, match="pilot starts differ across tracks"):
        budget.plan_budget(REGISTRY, ROOT, _pilot(tmp_path))


@pytest.mark.parametrize("wall", [0, -1, float("inf"), float("nan"), True, None])
def test_invalid_timings_are_not_extrapolated(wall):
    with pytest.raises(ValueError, match="wall time"):
        budget._cost(SimpleNamespace(metadata={"wall_time_seconds": wall}))


def test_budget_rejects_fingerprint_outside_pilot_root(tmp_path):
    entry = {"clean": "../outside.json", "shifted": "shifted.json", "pilot_family": "random"}
    with pytest.raises(ValueError, match="escapes evidence root"):
        budget._pair(tmp_path, entry, None, "task")


def test_budget_rejects_identical_checkpoint_for_different_tracks(tmp_path, monkeypatch):
    def duplicate(root, entry, track, task):
        starts, row = _pair(root, entry, track, task)
        row["identity"]["checkpoint_sha256"] = "reused"
        return starts, row

    monkeypatch.setattr(budget, "_pair", duplicate)
    with pytest.raises(ValueError, match="distinct control"):
        budget.plan_budget(REGISTRY, ROOT, _pilot(tmp_path))


def test_budget_does_not_mix_different_delays(tmp_path, monkeypatch):
    def different_seed(root, entry, track, task):
        starts, row = _pair(root, entry, track, task)
        if track.track_id == "robomimic_bc":
            row["shift_seed"] = 402
        return starts, row

    monkeypatch.setattr(budget, "_pair", different_seed)
    with pytest.raises(ValueError, match="shift seeds"):
        budget.plan_budget(REGISTRY, ROOT, _pilot(tmp_path))
