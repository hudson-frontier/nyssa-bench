import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import check_delay_warmup as check

TASK = SimpleNamespace(task_id="maniskill_pick_cube", robot="panda", success={"max_steps": 80, "control_mode": "pose"})


class Engine:
    max_steps = 80
    rate = 20

    def load_task(self, task):
        self.task = task

    def reset(self, seed):
        self.seed, self.steps = seed, 0
        self.obs = {"action_space": {"type": "box", "shape": [2], "low": [-1] * 2, "high": [1] * 2}}
        return self.obs, {"simulator_configuration": {
            "robot_uid": self.task.robot, "horizon_steps": 80, "controller": "pose", "control_hz": self.rate,
        }}

    def step(self, action):
        np.testing.assert_array_equal(action, np.zeros(2))
        self.steps += 1
        assert self.steps <= 2
        early = self.seed == 71000001 and self.steps == 1
        transient = self.seed == 71000002 and self.steps == 1
        truncated = self.seed == 71000003 and self.steps == 2
        return self.obs, 0, early, truncated, {"success": early or transient}

    def close(self):
        self.closed = True


def test_check_preserves_all_candidates_and_reports_only_aggregate_counts():
    starts = list(range(71000001, 71000005))
    engine = Engine()
    report = check.check_starts(TASK, starts, 2, factory=lambda: engine)
    assert starts == list(range(71000001, 71000005)) and engine.closed
    assert report["checked_starts"] == 4 and report["zero_steps"] == 7
    assert report["any_success"] == 2 and report["episode_ended"] == 2
    assert report["flagged_starts"] == 3 and not report["release_ready"]
    assert not any(str(seed) in json.dumps(report) for seed in starts)


@pytest.mark.parametrize("starts", [[], [False], ["1"], [1, 1], [-1], [1, 2**32 + 1]])
def test_seed_validation_runs_before_environment_creation(starts):
    with pytest.raises(ValueError):
        check.check_starts(TASK, starts, 2, factory=lambda: pytest.fail("unexpected load"))


@pytest.mark.parametrize("delay", [0, -1, True, 1.5, 80])
def test_invalid_prefix_length_is_rejected(delay):
    with pytest.raises(ValueError, match="positive delay"):
        check.check_starts(TASK, [1], delay, factory=Engine)


def test_live_contract_failure_closes_engine():
    engine = Engine()
    engine.rate = 19
    with pytest.raises(ValueError, match="live task"):
        check.check_starts(TASK, [1], 2, factory=lambda: engine)
    assert engine.closed


def test_local_flag_callback_keeps_aggregate_report_free_of_seeds():
    starts = list(range(71000001, 71000005))
    excluded = []
    report = check.check_starts(TASK, starts, 2, factory=Engine, on_flag=excluded.append)
    assert excluded == starts[:3]
    assert not any(str(seed) in json.dumps(report) for seed in starts)


@pytest.mark.parametrize("candidate", [79, 2**32 + 79])
def test_all_attempts_excluded_across_tasks_before_loading_the_simulator(monkeypatch, candidate):
    review = {"reference_sha256": "f" * 64, "batches": [
        {"task_id": "maniskill_place_sphere", "attempted_starts": [78, 79],
         "demonstrations": [{"episode_seed": 78}], "audit_sha256": "b" * 64},
        {"task_id": TASK.task_id, "attempted_starts": [80], "audit_sha256": "a" * 64},
    ]}
    monkeypatch.setattr(check, "inventory", lambda *_: review)
    starts, audits = check.training_exclusions("reference.json", "f" * 64, ["first", "second"])
    assert starts == {78, 79, 80} and audits == ["a" * 64, "b" * 64]
    with pytest.raises(ValueError, match="overlaps") as error:
        check.check_starts(TASK, [candidate], 2, training_starts=starts,
                           factory=lambda: pytest.fail("unexpected environment"))
    assert str(candidate) not in str(error.value)
    with pytest.raises(ValueError, match="differs"):
        check.training_exclusions("reference.json", "c" * 64, ["first"])
    assert check.training_exclusions("reference.json", "f" * 64, []) == (set(), [])


def test_reference_warmup_uses_pinned_task_and_keeps_registry_subset(tmp_path, monkeypatch):
    registry = Path("configs/policy_tracks/nyssa_policy_tracks_v0_1.json")
    schedule = tmp_path / "local.json"
    schedule.write_text("[71000001]")
    task_id = "maniskill_push_t"
    monkeypatch.setattr(check, "version", lambda _: "3.0.1")
    seen = []

    def inspect(task, seeds, delay, **kwargs):
        seen.append((task.task_id, seeds, delay))
        return {"checked_starts": len(seeds), "flagged_starts": 0, "release_ready": False}

    monkeypatch.setattr(check, "check_starts", inspect)
    with pytest.raises(ValueError, match="outside"):
        check.check_schedule(registry, Path("."), task_id, schedule)
    with pytest.raises(ValueError, match="reference task"):
        check.check_schedule(registry, Path("."), "unknown", schedule, scope="reference")
    assert seen == []
    report = check.check_schedule(registry, Path("."), task_id, schedule, scope="reference")
    assert seen == [(task_id, [71000001], 2)]
    assert report["scope"] == "reference" and not report["release_ready"]
    assert report["registry_sha256"] == check.file_digest(registry)
    assert report["schedule_sha256"] == check.file_digest(schedule)
    assert "71000001" not in json.dumps(report) and str(schedule) not in json.dumps(report)
    reference = check.load_reference_benchmark(Path("configs/reference/nyssa_reference_v0_1.json"))
    entry = next(item for item in reference.tasks if item.contract.task_id == task_id)
    unsupported = entry.model_copy(update={"supported_stressors": ("action_gaussian_noise",)})
    monkeypatch.setattr(check, "load_reference_benchmark", lambda _: SimpleNamespace(tasks=[unsupported]))
    with pytest.raises(ValueError, match="supporting action delay"):
        check.check_schedule(registry, Path("."), task_id, schedule, scope="reference")
    assert len(seen) == 1


def test_cli_does_not_disclose_start_or_location_and_refuses_overwrite(tmp_path, monkeypatch, capsys):
    starts = tmp_path / "secret.json"
    out = tmp_path / "report.json"
    args = ["tracks.json", "--task", TASK.task_id, "--starts", str(starts), "--out", str(out)]
    monkeypatch.setattr(check, "version", lambda _: "3.0.1")

    def invalid(*args):
        raise ValueError(f"bad schedule at {starts}, seed 71000001")

    monkeypatch.setattr(check, "check_schedule", invalid)
    with pytest.raises(SystemExit):
        check.main(args)
    message = capsys.readouterr().err
    assert "71000001" not in message and str(starts) not in message and not out.exists()
    monkeypatch.setattr(check, "check_schedule", lambda *_: {"flagged_starts": 1, "checked_starts": 3})
    assert check.main(args) == 2
    before = out.read_bytes()
    with pytest.raises(SystemExit):
        check.main(args)
    assert out.read_bytes() == before
