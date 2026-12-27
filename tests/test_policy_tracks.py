from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from nyssa_bench.core.episode import EpisodeResult, StepRecord
from nyssa_bench.core.suite import Suite
from nyssa_bench import cli
from nyssa_bench.metrics.vector import build_metric_vector
from nyssa_bench.cli import main
from nyssa_bench.policy_tracks import evaluator as track_evaluator
from nyssa_bench.policy_tracks import (
    PolicyTrack,
    PolicyTrackRegistry,
    evaluate_policy_tracks,
)
from nyssa_bench.policy_tracks.candidate import build_policy_track_candidate
from nyssa_bench.policies.diffusion_policy_adapter import DiffusionPolicyAdapter
from nyssa_bench.policies.lerobot_adapter import LeRobotPolicy
from nyssa_bench.policies.openvla_adapter import OpenVLAPolicy
from nyssa_bench.policies import robomimic_adapter
from nyssa_bench.policies.identity import artifact_bytes
from nyssa_bench.policies.random_policy import RandomPolicy
from nyssa_bench.reference_benchmark import ArtifactReference
from nyssa_bench.regression.evidence import RunEvidence, _policy_identity_artifact_hashes
from nyssa_bench.regression.protocol import PolicyCheckpointIdentity
from nyssa_bench.stressors import StressorConfig


ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = ROOT / "configs" / "policy_tracks" / "nyssa_policy_tracks_v0_1.json"


def test_cli_requires_private_schedule_for_non_diagnostic_track(tmp_path, capsys):
    out = tmp_path / "missing-protected-schedule"
    with pytest.raises(SystemExit) as error:
        main(["run", "--suite", "nyssa_reference_manipulation_v0_1", "--engine", "maniskill",
              "--track-registry", str(CANDIDATE), "--track", "random_sanity", "--out", str(out)])
    assert error.value.code == 2
    assert "policy track evaluation requires --protected-reference and --protected-starts" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("engine", ["maniskill", "mujoco"])
def test_cli_preflights_all_protected_starts_before_loading_runner(tmp_path, monkeypatch, capsys, engine):
    registry = build_policy_track_candidate(ROOT)
    track = next(track for track in registry.tracks if track.track_id == "robomimic_bc")
    track = track.model_copy(update={"training_provenance": ArtifactReference(path="training.json", sha256="a" * 64)})
    task = Suite.load("nyssa_reference_manipulation_v0_1").filter_tasks(["maniskill_pick_cube"]).tasks[0]
    other_task_id = "maniskill_peg_insertion_side"
    reference = SimpleNamespace(tasks=[
        SimpleNamespace(contract=SimpleNamespace(task_id=task.task_id, engine_ids=("maniskill",))),
        SimpleNamespace(contract=SimpleNamespace(task_id=other_task_id, engine_ids=("maniskill",))),
    ])
    monkeypatch.setattr(cli, "_load_suite", lambda _: SimpleNamespace(tasks=(task,)))
    monkeypatch.setattr(cli, "load_policy_track_registry", lambda _: registry)
    monkeypatch.setattr(cli, "find_track", lambda *_: track)
    monkeypatch.setattr(cli, "bind_track_run", lambda *args, **kwargs: ({}, None))
    monkeypatch.setattr(cli, "file_digest", lambda _: registry.reference_benchmark.sha256)
    monkeypatch.setattr(cli, "load_reference_benchmark", lambda _: reference)
    monkeypatch.setattr(cli, "protected_task_spec_digests", lambda *_: {task.task_id: task.runtime_sha256})
    monkeypatch.setattr(cli, "protected_track_run_starts", lambda *args, **kwargs: {task.task_id: (1,)})
    monkeypatch.setattr(cli, "load_protected_starts", lambda *_: {
        task.task_id: frozenset((1, 2)), other_task_id: frozenset((2**32 + 17,)),
    })
    monkeypatch.setattr(track_evaluator, "_training_check", lambda *_: {
        "status": "passed", "evidence": {"training_episode_seeds": [17]},
    })
    runner = Mock()
    monkeypatch.setattr(cli, "PolicyRunner", runner)

    with pytest.raises(SystemExit) as error:
        main(["run", "--suite", "nyssa_reference_manipulation_v0_1", "--engine", engine,
              "--track-registry", str(CANDIDATE), "--track", track.track_id,
              "--protected-reference", str(tmp_path / "reference.json"), "--protected-starts",
              str(tmp_path / "initial_states.json"), "--out", str(tmp_path / "result")])

    assert error.value.code == 2
    message = capsys.readouterr().err
    expected = ("protected schedule overlaps the training seed inventory" if engine == "maniskill"
                else "run engine differs from the committed task definitions")
    assert expected in message
    assert str(2**32 + 17) not in message
    runner.assert_not_called()


def test_robomimic_identity_is_canonical_and_rejects_stale_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("NYSSA_TASK_ROBOMIMIC_DIR", str(tmp_path))
    monkeypatch.delenv("NYSSA_ROBOMIMIC_FEATURE_DIM", raising=False)
    monkeypatch.setattr(robomimic_adapter, "load_robomimic_checkpoint", lambda _: SimpleNamespace(_nyssa_flat_feature_dim=17))
    a, b = (SimpleNamespace(task_id=value) for value in ("maniskill_pick_cube", "maniskill_push_cube"))
    checkpoint = tmp_path / f"{a.task_id}.pth"
    checkpoint.write_bytes(b"first checkpoint")
    (tmp_path / f"{b.task_id}.pth").write_bytes(b"second checkpoint")
    first = robomimic_adapter.TaskRoboMimicPolicy()
    second = robomimic_adapter.TaskRoboMimicPolicy()
    first.prepare_identity((a, b))
    second.prepare_identity((b, a))
    assert first.metadata()["checkpoint_sha256"] == second.metadata()["checkpoint_sha256"]
    assert first.metadata()["preprocessing_sha256"] == second.metadata()["preprocessing_sha256"]
    second.feature_dim = 18
    assert first.metadata()["preprocessing_sha256"] != second.metadata()["preprocessing_sha256"]
    checkpoint.write_bytes(b"replaced checkpoint")
    with pytest.raises(ValueError, match="checkpoint changed after loading"):
        first.prepare_identity((a,))


def test_regression_identity_artifacts_reject_altered_preprocessing(tmp_path):
    policy = RandomPolicy()
    metadata = policy.metadata()
    identity = PolicyCheckpointIdentity(
        metadata["policy_id"], metadata["checkpoint_id"], metadata["checkpoint_sha256"],
        metadata["preprocessing_sha256"],
    )
    names = {}
    for key, doc in policy.identity_artifacts().items():
        names[key] = f"{key}.json"
        (tmp_path / names[key]).write_bytes(artifact_bytes(doc))
    assert len(_policy_identity_artifact_hashes(tmp_path, {"policy_identity_artifacts": names}, identity)) == 2
    (tmp_path / names["preprocessing_sha256"]).write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="preprocessing_sha256"):
        _policy_identity_artifact_hashes(tmp_path, {"policy_identity_artifacts": names}, identity)


def test_committed_policy_candidate_is_deterministic_and_honest() -> None:
    expected = build_policy_track_candidate(ROOT).model_dump(mode="json")
    committed = json.loads(CANDIDATE.read_text(encoding="utf-8"))

    assert committed == expected
    report = evaluate_policy_tracks(
        PolicyTrackRegistry.model_validate(committed), root=ROOT
    )
    assert report["status"] == "evidence_missing"
    assert report["release_ready"] is False
    assert report["validated_oracle"] is False
    assert report["validated_learned_policy_families"] == []
    assert report["status_counts"] == {
        "passed": 5,
        "failed": 0,
        "missing": 19,
        "not_applicable": 7,
    }
    assert all(track["validated"] is False for track in report["tracks"])


def test_validated_track_requires_every_native_artifact() -> None:
    track = build_policy_track_candidate(ROOT).tracks[1]
    payload = track.model_dump(mode="json")
    payload["status"] = "validated"

    with pytest.raises(ValidationError, match="validated policy track is missing"):
        PolicyTrack.model_validate(payload)


def test_sanity_control_cannot_be_promoted() -> None:
    track = build_policy_track_candidate(ROOT).tracks[-1]
    payload = track.model_dump(mode="json")
    payload["status"] = "validated"

    with pytest.raises(ValidationError, match="sanity controls"):
        PolicyTrack.model_validate(payload)


def test_all_tracks_must_share_the_same_evaluation_design() -> None:
    registry = build_policy_track_candidate(ROOT)
    tracks = list(registry.tracks)
    tracks[1] = tracks[1].model_copy(update={"evaluation_seeds": (42,)})

    with pytest.raises(ValidationError, match="same evaluation design"):
        PolicyTrackRegistry.model_validate(
            {**registry.model_dump(mode="json"), "tracks": tracks}
        )


def _training_record(track):
    source = track.contract.training_data[0]
    return {
        "format": "nyssa-policy-training-provenance-v1",
        "policy_id": track.contract.policy_id,
        "checkpoint_sha256": track.contract.checkpoint_sha256,
        "preprocessing_sha256": track.contract.preprocessing_sha256,
        "training_data": [
            {
                "dataset_id": source.dataset_id,
                "dataset_version": source.dataset_version,
                "sha256": source.sha256,
                "split_ids": list(source.split_ids),
                "episode_seeds": [0, 1],
                "asset_ids": ["train-assets"],
                "task_ids": list(track.evaluation_task_ids),
                "demonstration_ids": ["demo-0"],
            }
        ],
        "action_transform": {
            "representation": track.contract.action_representation,
            "lower_bounds": list(track.contract.action_lower_bounds),
            "upper_bounds": list(track.contract.action_upper_bounds),
        },
        "temporal_context": {
            "prediction_horizon": track.contract.prediction_horizon,
            "execution_horizon": track.contract.execution_horizon,
        },
        "compute": {
            "hardware": "unit-gpu",
            "accelerator_count": 1,
            "training_hours": 1.0,
            "peak_memory_gb": 8.0,
            "precision": "fp32",
        },
    }


def test_track_checks_committed_training_membership_without_publishing_seeds(tmp_path, monkeypatch):
    from nyssa_bench.reference_benchmark import training_lineage

    registry = build_policy_track_candidate(ROOT)
    track = registry.tracks[1]
    data = _training_record(track)
    data["training_data"][0]["episode_seeds"] = [8091234]
    data["training_data"][0]["demonstration_ids"] = list(track.evaluation_task_ids)
    path = tmp_path / "training.json"
    path.write_text(json.dumps(data))
    ref = ArtifactReference(path="training.json", sha256=_sha(path))
    track = track.model_copy(update={"training_provenance": ref})
    benchmark = track_evaluator.load_reference_benchmark(ROOT / registry.reference_benchmark.path)
    starts = {task_id: {7} for task_id in track.evaluation_task_ids}
    inventory = {task_id: {8091234} for task_id in track.evaluation_task_ids}
    monkeypatch.setattr(training_lineage, "public_initial_states", lambda *_: inventory)
    monkeypatch.setattr(training_lineage, "public_training_demonstrations",
                        lambda *_: {task: (task, 8091234) for task in track.evaluation_task_ids})
    track_evaluator.preflight_protected_training_seeds(
        track, tmp_path, starts, engine="maniskill", benchmark=benchmark,
    )
    local_ref = tmp_path / "reference.json"
    local_ref.write_text(benchmark.model_dump_json())
    reference = ArtifactReference(path=local_ref.name, sha256=_sha(local_ref))

    def check():
        report = track_evaluator._evaluate_track(
            track, tmp_path, minimum_episodes_per_task=100, training_reference=reference,
        )
        assert "8091234" not in json.dumps(report)
        return next(row for row in report["checks"] if row["check_id"].endswith(":training_provenance"))

    result = check()
    assert result["status"] == "passed" and result["evidence"]["training_episode_count"] == 1
    inventory[track.evaluation_task_ids[0]] = {8100001}
    with pytest.raises(ValueError, match="require valid training provenance"):
        track_evaluator.preflight_protected_training_seeds(
            track, tmp_path, starts, engine="maniskill", benchmark=benchmark,
        )
    assert check()["status"] == "failed"
    local_ref.write_text("{}")
    assert "differs from the registry" in check()["reason"]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("split_ids", ["nyssa-reference-v0.1-hidden_test"], "evaluation split"),
        ("asset_ids", ["reference-hidden-assets-v0.1"], "assets overlap"),
    ],
)
def test_training_leakage_is_rejected(
    tmp_path: Path, field: str, value: list[str], message: str
) -> None:
    registry = build_policy_track_candidate(ROOT)
    track = registry.tracks[1]
    training = _training_record(track)
    training["training_data"][0][field] = value
    path = tmp_path / "training.json"
    path.write_text(json.dumps(training), encoding="utf-8")
    reference = ArtifactReference(path="training.json", sha256=_sha(path))
    updated = track.model_copy(update={"training_provenance": reference})
    with pytest.raises(ValueError, match="require valid training provenance"):
        track_evaluator.preflight_protected_training_seeds(
            updated, tmp_path, {track.evaluation_task_ids[0]: (2,)}, engine="maniskill",
        )
    tracks = tuple(
        updated if item.track_id == track.track_id else item for item in registry.tracks
    )
    local_registry = registry.model_copy(update={"tracks": tracks})

    report = evaluate_policy_tracks(local_registry, root=tmp_path)
    check = next(
        item
        for item in report["checks"]
        if item["check_id"] == "track:robomimic_bc:training_provenance"
    )

    assert check["status"] == "failed"
    assert message in check["reason"]


def test_protected_preflight_rejects_maniskill_training_alias(tmp_path: Path, monkeypatch) -> None:
    track = build_policy_track_candidate(ROOT).tracks[1]
    starts = {track.evaluation_task_ids[0]: (2**32 + 17,)}
    with pytest.raises(ValueError, match="require pinned training provenance"):
        track_evaluator.preflight_protected_training_seeds(track, tmp_path, starts, engine="maniskill")
    track = track.model_copy(update={
        "training_provenance": ArtifactReference(path="training.json", sha256="a" * 64),
    })
    monkeypatch.setattr(track_evaluator, "_training_check", lambda *args: {
        "status": "passed", "evidence": {"training_episode_seeds": [17]},
    })
    with pytest.raises(ValueError, match="overlaps the training seed inventory"):
        track_evaluator.preflight_protected_training_seeds(track, tmp_path, starts, engine="maniskill")
    track_evaluator.preflight_protected_training_seeds(track, tmp_path, starts, engine="mujoco")


def test_changed_setup_document_fails_instead_of_becoming_missing(
    tmp_path: Path,
) -> None:
    registry = build_policy_track_candidate(ROOT)
    copied = tmp_path / "setup.md"
    copied.write_text("changed", encoding="utf-8")
    track = registry.tracks[0].model_copy(
        update={
            "setup_document": ArtifactReference(
                path="setup.md",
                sha256=registry.tracks[0].setup_document.sha256,
            )
        }
    )
    local = registry.model_copy(update={"tracks": (track, *registry.tracks[1:])})

    report = evaluate_policy_tracks(local, root=tmp_path)
    check = next(
        item
        for item in report["checks"]
        if item["check_id"] == "track:planner_oracle:setup"
    )

    assert check["status"] == "failed"
    assert "SHA-256 mismatch" in check["reason"]


def test_cli_writes_policy_track_reports(tmp_path: Path) -> None:
    out = tmp_path / "report"

    exit_code = main(
        [
            "audit-policy-tracks",
            str(CANDIDATE),
            "--repo-root",
            str(ROOT),
            "--out",
            str(out),
        ]
    )

    assert exit_code == 2
    assert (out / "policy_tracks.json").is_file()
    assert "evidence_missing" in (out / "policy_tracks.html").read_text(
        encoding="utf-8"
    )


@pytest.mark.parametrize(
    ("adapter_type", "adapter_id"),
    [
        (DiffusionPolicyAdapter, "diffusion"),
        (LeRobotPolicy, "lerobot"),
        (OpenVLAPolicy, "openvla"),
    ],
)
def test_external_adapters_delegate_lifecycle_and_metadata(
    adapter_type: type, adapter_id: str
) -> None:
    class Model:
        def __init__(self) -> None:
            self.reset_args = None
            self.closed = False

        def reset(self, *, task=None, seed=None) -> None:
            self.reset_args = (task, seed)

        def close(self) -> None:
            self.closed = True

        def metadata(self) -> dict[str, str]:
            return {"checkpoint_id": "unit"}

        def act(self, observation):
            return [0.0]

    model = Model()
    adapter = adapter_type(model=model)

    adapter.reset(task="pick", seed=7)
    metadata = adapter.metadata()
    adapter.close()

    assert model.reset_args == ("pick", 7)
    assert model.closed is True
    assert metadata["adapter"] == adapter_id
    assert metadata["checkpoint_id"] == "unit"


def test_native_run_pair_requires_complete_keys_replays_ledgers_and_uncertainty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    track = build_policy_track_candidate(ROOT).tracks[1]
    clean = _run_evidence(tmp_path / "clean", shifted=False)
    shifted = _run_evidence(tmp_path / "shifted", shifted=True)
    monkeypatch.setattr(track_evaluator, "run_validity_available", lambda _: True)
    monkeypatch.setattr(track_evaluator, "benchmark_validity_available", lambda _: True)

    track_evaluator._validate_run_pair(
        clean,
        shifted,
        track,
        training_episode_seeds=set(),
        minimum_episodes_per_task=2,
    )

    shifted.episodes[0].episode_index = 99
    with pytest.raises(ValueError, match="not completely paired"):
        track_evaluator._validate_run_pair(
            clean,
            shifted,
            track,
            training_episode_seeds=set(),
            minimum_episodes_per_task=2,
        )


@pytest.mark.parametrize("intervention", ["configuration", "expert", "recovery"])
def test_policy_track_rejects_intervention_in_baseline(tmp_path, monkeypatch, intervention):
    track = build_policy_track_candidate(ROOT).tracks[1]
    clean = _run_evidence(tmp_path / "clean", shifted=False)
    shifted = _run_evidence(tmp_path / "shifted", shifted=True)
    monkeypatch.setattr(track_evaluator, "run_validity_available", lambda _: True)
    monkeypatch.setattr(track_evaluator, "benchmark_validity_available", lambda _: True)
    if intervention == "configuration":
        clean.metadata["failure_monitors"] = {"intervention_enabled": True}
        reason = "baseline run enabled action intervention"
    else:
        shifted.episodes[0].steps[0].info["action_source"] = intervention
        reason = "baseline run contains an intervened action"

    with pytest.raises(ValueError, match=reason):
        track_evaluator._validate_run_pair(clean, shifted, track, set(), 2)


def test_policy_run_sample_floor_requires_distinct_episode_seeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    track = build_policy_track_candidate(ROOT).tracks[1]
    clean = _run_evidence(tmp_path / "clean", shifted=False)
    shifted = _run_evidence(tmp_path / "shifted", shifted=True)
    monkeypatch.setattr(track_evaluator, "run_validity_available", lambda _: True)
    monkeypatch.setattr(track_evaluator, "benchmark_validity_available", lambda _: True)
    for run in (clean, shifted):
        run.episodes[1].seed = run.episodes[0].seed

    with pytest.raises(ValueError, match="repeats an episode seed"):
        track_evaluator._validate_run_pair(clean, shifted, track, set(), 2)


def test_protected_policy_audit_rejects_mismatched_runtime_task_specs(tmp_path, monkeypatch):
    track = build_policy_track_candidate(ROOT).tracks[1]
    reference = ArtifactReference(path="fingerprint.json", sha256="a" * 64)
    track = track.model_copy(update={"clean_run_fingerprints": (reference,), "shifted_run_fingerprints": (reference,)})
    clean = _run_evidence(tmp_path / "clean", shifted=False)
    shifted = _run_evidence(tmp_path / "shifted", shifted=True)
    committed = {task_id: "b" * 64 for task_id in track.evaluation_task_ids}
    clean.metadata["task_runtime_sha256"] = committed
    shifted.metadata["task_runtime_sha256"] = {**committed, track.evaluation_task_ids[0]: "c" * 64}
    runs = iter((clean, shifted))
    monkeypatch.setattr(track_evaluator, "_load_run", lambda *args: next(runs))

    result = track_evaluator._result_check(track, tmp_path, 2, task_digests=committed)

    assert result["status"] == "failed"
    assert result["reason"] == "policy run task definitions differ from the committed reference"


@pytest.mark.parametrize(
    ("engine", "reason"),
    [("mujoco", "policy run engine differs from the committed task definitions"),
     ("maniskill", "protected schedule overlaps the training seed inventory")],
)
def test_protected_policy_audit_checks_engine_and_training_on_other_tasks(tmp_path, monkeypatch, engine, reason):
    track = build_policy_track_candidate(ROOT).tracks[1]
    clean = _run_evidence(tmp_path / "clean", shifted=False)
    shifted = _run_evidence(tmp_path / "shifted", shifted=True)
    reference = ArtifactReference(path="fingerprint.json", sha256="a" * 64)
    track = track.model_copy(update={"clean_run_fingerprints": (reference,), "shifted_run_fingerprints": (reference,),
                                     "evaluation_seeds": (clean.metadata["seed"],)})
    clean.metadata["engine_name"] = shifted.metadata["engine_name"] = engine
    other_task = "maniskill_peg_insertion_side"
    starts = {task_id: frozenset(ep.seed for ep in clean.episodes if ep.task_id == task_id)
              for task_id in track.evaluation_task_ids}
    starts[other_task] = frozenset({2**32 + 17})
    engines = dict.fromkeys(starts, "maniskill")
    runs = iter((clean, shifted))
    monkeypatch.setattr(track_evaluator, "_load_run", lambda *_: next(runs))
    monkeypatch.setattr(track_evaluator, "_training_episode_seeds", lambda *_: {17})

    result = track_evaluator._result_check(track, tmp_path, 2, protected_starts=starts, task_engines=engines)

    assert result["status"] == "failed"
    assert result["reason"] == reason
    assert str(2**32 + 17) not in str(result)


@pytest.mark.parametrize("invalid", [
    None, {}, {"action_horizon": 16, "execution_horizon": True},
    {"action_horizon": 16, "execution_horizon": 16}, {"action_horizon": 4, "execution_horizon": 4},
])
def test_track_context_rejects_mismatched_diffusion_horizons(tmp_path, invalid):
    track = next(t for t in build_policy_track_candidate(ROOT).tracks if t.track_id == "diffusion_action_chunk")
    run = _run_evidence(tmp_path / "paired", shifted=False)
    run.metadata.update(
        policy_track=track_evaluator.track_context(track, diagnostic=False),
        policy_metadata=track_evaluator.policy_identity(track), seed=track.evaluation_seeds[0],
        action_sequence={"action_horizon": 16, "execution_horizon": 4},
    )
    for ep in run.episodes:
        ep.simulator_configuration = {
            "controller": track.contract.action_representation,
            "action_space": {"low": list(track.contract.action_lower_bounds),
                             "high": list(track.contract.action_upper_bounds),
                             "shape": [track.contract.action_dimension]},
        }
    track_evaluator._validate_track_context(run, track, diagnostic=False)
    run.metadata["action_sequence"] = invalid
    with pytest.raises(ValueError, match="action horizons differ"):
        track_evaluator._validate_track_context(run, track, diagnostic=False)


def test_protected_tracks_cannot_mix_cpu_reset_settings(tmp_path, monkeypatch):
    clean = _run_evidence(tmp_path / "clean", shifted=False)
    shifted = _run_evidence(tmp_path / "shifted", shifted=True)
    ref = ArtifactReference(path="fingerprint.json", sha256="a" * 64)
    track = build_policy_track_candidate(ROOT).tracks[1].model_copy(update={
        "clean_run_fingerprints": (ref,), "shifted_run_fingerprints": (ref,),
        "evaluation_seeds": (clean.metadata["seed"],),
    })
    starts = {task: frozenset(ep.seed for ep in clean.episodes if ep.task_id == task)
              for task in track.evaluation_task_ids}
    for run in (clean, shifted):
        for ep in run.episodes:
            ep.initial_observation_sha256 = "d" * 64
            ep.simulator_configuration = {"simulation_backend": "physx_cpu"}
    monkeypatch.setattr(track_evaluator, "_training_episode_seeds", lambda *_: set())
    monkeypatch.setattr(track_evaluator, "_validate_track_context", lambda *args, **kwargs: None)
    monkeypatch.setattr(track_evaluator, "_validate_run_pair", lambda *args, **kwargs: None)
    shared = {}

    def audit():
        runs = iter((clean, shifted))
        monkeypatch.setattr(track_evaluator, "_load_run", lambda *_: next(runs))
        return track_evaluator._result_check(track, tmp_path, 2, protected_starts=starts, shared_resets=shared)

    assert audit()["status"] == "passed"
    assert len(shared) == 6
    for run in (clean, shifted):
        run.episodes[0].simulator_configuration["reset_options"] = {"reconfigure": True}
    result = audit()
    assert result["status"] == "failed" and "reset settings" in result["reason"]
    assert str(clean.episodes[0].seed) not in str(result)


def test_cli_exports_reference_delay_from_track(tmp_path: Path) -> None:
    out = tmp_path / "shift.json"
    assert main([
        "policy-track-stressor", str(CANDIDATE), "--track", "robomimic_bc", "--out", str(out),
    ]) == 0
    config = StressorConfig.load(out)
    assert config.condition_id == "reference-action-delay-s05"
    assert config.stressors[0].severity == 0.5
    assert config.stressors[0].parameters == {"max_delay_steps": 4}
    example = StressorConfig.load(ROOT / "configs" / "stressors" / "action_delay_s05.yaml")
    assert example.condition_id == "action_delay_s05"


@pytest.mark.parametrize("defect", ["renamed", "wrong_delay", "unchanged", "too_short", "duplicate"])
def test_track_delay_audit_rejects_inconsistent_evidence(tmp_path, monkeypatch, defect):
    track = build_policy_track_candidate(ROOT).tracks[1]
    clean = _run_evidence(tmp_path / "clean", shifted=False)
    shifted = _run_evidence(tmp_path / "shifted", shifted=True)
    monkeypatch.setattr(track_evaluator, "run_validity_available", lambda _: True)
    monkeypatch.setattr(track_evaluator, "benchmark_validity_available", lambda _: True)
    if defect == "duplicate":
        reference = ArtifactReference(path="fingerprint.json", sha256="a" * 64)
        track = track.model_copy(update={
            "clean_run_fingerprints": (reference, reference), "shifted_run_fingerprints": (reference,),
        })
        runs = iter((clean, clean, shifted))
        monkeypatch.setattr(track_evaluator, "_load_run", lambda *args: next(runs))
        result = track_evaluator._result_check(track, tmp_path, 2)
        assert result["status"] == "failed"
        assert "duplicate runs" in str(result)
        return
    episode = shifted.episodes[0]
    if defect == "renamed":
        shifted.metadata["stressor_config"]["stressors"][0]["parameters"]["max_delay_steps"] = 8
        message = "parameters differ"
    elif defect == "wrong_delay":
        episode.stressor_context["applications"][0]["applied_parameters"]["delay_steps"] = 3
        message = "different applied action delay"
    elif defect == "too_short":
        for row in shifted.episodes:
            row.steps[:] = row.steps[:2]
        message = "no distinguishable delayed command"
    else:
        episode.steps[0].action = episode.steps[0].info["action_before_stressors"]
        message = "executed action does not match"
    with pytest.raises(ValueError, match=message):
        track_evaluator._validate_run_pair(clean, shifted, track, set(), 2)


def test_maniskill_pair_rejects_training_aliases_and_unverifiable_backend_seeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    track = build_policy_track_candidate(ROOT).tracks[1]
    clean = _run_evidence(tmp_path / "clean", shifted=False)
    shifted = _run_evidence(tmp_path / "shifted", shifted=True)
    monkeypatch.setattr(track_evaluator, "run_validity_available", lambda _: True)
    monkeypatch.setattr(track_evaluator, "benchmark_validity_available", lambda _: True)
    for run in (clean, shifted):
        run.metadata["engine_name"] = "maniskill"
        for episode in run.episodes:
            episode.seed += 2**32

    with pytest.raises(ValueError, match="overlaps the training seed schedule") as error:
        track_evaluator._validate_run_pair(clean, shifted, track, {100_000}, 2)
    assert str(error.value) == "ManiSkill evaluation seed overlaps the training seed schedule"
    with pytest.raises(ValueError, match="inconsistent simulator seed evidence"):
        track_evaluator._validate_run_pair(clean, shifted, track, set(), 2)

    for run in (clean, shifted):
        for episode in run.episodes:
            episode.simulator_seed = 100_000 + episode.episode_index
            episode.simulator_seed_mapping = "nyssa-maniskill-uint32-v1"
    track_evaluator._validate_run_pair(clean, shifted, track, set(), 2)


def _run_evidence(root: Path, *, shifted: bool) -> RunEvidence:
    root.mkdir()
    episodes = []
    hashes = {}
    config = build_policy_track_candidate(ROOT).tracks[1].stressor_config
    assert config is not None
    for task_id in (
        "maniskill_pick_cube",
        "maniskill_push_cube",
        "maniskill_stack_cube",
    ):
        for index in range(2):
            replay = Path("videos") / f"{task_id}-{index}.mp4"
            path = root / replay
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"mp4-evidence")
            hashes[replay.as_posix()] = _sha(path)
            episodes.append(
                EpisodeResult(
                    task_id=task_id,
                    episode_index=index,
                    seed=100_000 + index,
                    success=index == 0,
                    failure_label=None if index == 0 else "missed_target",
                    metrics={},
                    replay_path=replay.as_posix(),
                    steps=[
                        StepRecord({}, [value], 0.0, False, False, {"action_before_stressors": [before]})
                        for before, value in ((0.5, 0.0), (0.25, 0.0), (-0.5, 0.5))
                    ] if shifted else [],
                    stressor_context=(
                        {
                            "condition_id": config["condition_id"],
                            "applications": [
                                {
                                    "stressor_id": "action_delay",
                                    "status": "applied",
                                    "requested": deepcopy(config["stressors"][0]),
                                    "applied_parameters": {
                                        "delay_steps": 2, "max_delay_steps": 4, "initial_action": "zeros",
                                    },
                                }
                            ]
                        }
                        if shifted
                        else {}
                    ),
                    failure_ledger=object(),  # type: ignore[arg-type]
                )
            )
    summary = {
        "episodes": len(episodes),
        "success_count": sum(episode.success for episode in episodes),
    }
    summary["metric_vector"] = build_metric_vector(summary, episodes)
    return RunEvidence(
        root=root,
        metadata={
            "seed": 10000,
            "stressor_config": (
                config if shifted else None
            ),
        },
        manifest={},
        summary=summary,
        episodes=tuple(episodes),
        artifacts_sha256=hashes,
    )


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
