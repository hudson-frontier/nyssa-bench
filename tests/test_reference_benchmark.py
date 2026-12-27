from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from nyssa_bench import cli
from nyssa_bench.cli import main
from nyssa_bench.core.episode import EpisodeResult, StepRecord
from nyssa_bench.core.task import TaskSpec
from nyssa_bench.engines.maniskill_seeds import MANISKILL_SEED_MAPPING
from nyssa_bench.failures.ledger import FailureEventLedger
from nyssa_bench.metrics.vector import build_metric_vector
from nyssa_bench.nep import (
    AssetContract,
    PolicyContract,
    SplitLineageContract,
    TaskContract,
    TrainingDataContract,
)
from nyssa_bench.policies.identity import artifact_bytes
from nyssa_bench.policies.zero_action_policy import ZeroActionPolicy
from nyssa_bench.reference_benchmark import (
    ArtifactReference,
    BenchmarkSplit,
    ExperimentalDesign,
    ReferenceBenchmarkSpec,
    ReferenceTask,
    SplitDimensionCommitment,
    evaluate_reference_benchmark,
)
from nyssa_bench.reference_benchmark.candidate import (
    CANDIDATE_TASKS,
    build_reference_candidate,
)
from nyssa_bench.reference_benchmark.protected_starts import (
    protected_task_spec_digests,
    protected_track_run_starts,
    require_paired_initial_observations,
    verify_private_split_dimension,
)
from nyssa_bench.regression.evidence import _episode_from_dict
from nyssa_bench.regression.protocol import (
    PolicyCheckpointIdentity,
    RunArtifactReference,
)
from nyssa_bench.stressors import StressorConfig, StressorSpec
from nyssa_bench.validity import AuditResult, BenchmarkValidityReport

MECHANISMS = (
    "grasp_place",
    "nonprehensile",
    "stacking",
    "contact_insertion",
    "articulated",
    "clutter_distractors",
    "multi_stage",
)
DIMENSIONS = (
    "assets",
    "initial_states",
    "poses",
    "task_variants",
    "demonstrations",
)
ROOT = Path(__file__).resolve().parents[1]


def test_committed_candidate_is_generated_from_runtime_task_specs() -> None:
    expected = build_reference_candidate(ROOT).model_dump(mode="json")
    committed = json.loads(
        (ROOT / "configs/reference/nyssa_reference_v0_1.json").read_text(
            encoding="utf-8"
        )
    )
    suite = yaml.safe_load(
        (ROOT / "configs/suites/nyssa_reference_manipulation_v0_1.yaml").read_text(
            encoding="utf-8"
        )
    )

    assert committed == expected
    assert suite["tasks"] == [task.task_id for task in CANDIDATE_TASKS]
    report = evaluate_reference_benchmark(
        ReferenceBenchmarkSpec.model_validate(committed), root=ROOT
    )
    assert report["status"] == "evidence_missing"
    assert report["status_counts"] == {
        "passed": 12,
        "failed": 0,
        "missing": 57,
        "not_applicable": 0,
    }


def test_candidate_reports_missing_evidence_without_claiming_release(
    tmp_path: Path,
) -> None:
    spec = _spec(tmp_path, status="candidate", committed=False, evidence=False)

    report = evaluate_reference_benchmark(spec, root=tmp_path)

    assert report["status"] == "evidence_missing"
    assert report["release_ready"] is False
    assert report["task_count"] == 12
    assert set(report["mechanism_coverage"]) == set(MECHANISMS)
    assert report["status_counts"]["missing"] == 57
    assert report["status_counts"]["failed"] == 0


def test_release_requires_and_validates_all_evidence(tmp_path: Path) -> None:
    spec = _spec(tmp_path, status="release", committed=True, evidence=True)

    missing = evaluate_reference_benchmark(spec, root=tmp_path)
    assert not missing["release_ready"]
    assert missing["checks"][0]["status"] == "missing"
    schedule = tmp_path / "splits/hidden_test/initial_states.json"
    report = evaluate_reference_benchmark(spec, root=tmp_path, protected_starts=schedule)

    assert report["status"] == "release_ready"
    assert report["release_ready"] is True
    assert report["status_counts"]["missing"] == 0
    assert report["status_counts"]["failed"] == 0
    assert report["status_counts"]["passed"] == 70
    assert "task_seeds" not in json.dumps(report)
    poses = schedule.with_name("poses.json")
    poses.write_bytes(b'{"private":"do not include in the report"}')
    schedule.write_bytes(b"{}")
    failed = evaluate_reference_benchmark(spec, root=tmp_path, protected_starts=schedule)
    assert not failed["release_ready"]
    assert failed["checks"][0]["status"] == "failed"
    pose_check = next(check for check in failed["checks"] if check["check_id"] == "split:hidden_test:poses")
    assert pose_check["status"] == "failed"
    assert pose_check["reason"] == "private split inventory digest differs from its commitment"
    assert "do not include in the report" not in json.dumps(failed)
    assert str(poses) not in json.dumps(failed)


@pytest.mark.parametrize("training_seed", [0, 2**32])
def test_release_rejects_learned_training_overlap(tmp_path: Path, training_seed: int) -> None:
    spec = _spec(tmp_path, status="release", committed=True, evidence=True)
    first, *later = spec.learned_policy_evidence
    path = tmp_path / first.path
    manifest = json.loads(path.read_bytes())
    provenance_path = tmp_path / manifest["training_provenance"]["path"]
    provenance = json.loads(provenance_path.read_bytes())
    provenance["training_data"][0]["episode_seeds"] = [training_seed]
    _write_json(provenance_path, provenance)
    manifest["training_provenance"]["sha256"] = _sha(provenance_path)
    _write_json(path, manifest)
    spec = spec.model_copy(update={"learned_policy_evidence": (first.model_copy(update={"sha256": _sha(path)}), *later)})

    report = evaluate_reference_benchmark(
        spec, root=tmp_path, protected_starts=tmp_path / "splits/hidden_test/initial_states.json",
    )
    assert not report["release_ready"]
    check = next(check for check in report["checks"] if check["check_id"] == "learned_policy_families")
    assert check["status"] == "failed"
    assert check["reason"] == "ManiSkill evaluation seed overlaps the training seed schedule"


@pytest.mark.parametrize("seeds", [[], [20_000], [30_000], [10_000 + 2**32], [10_000, 80_000]])
def test_protected_training_must_belong_to_its_named_partition(tmp_path, seeds):
    from nyssa_bench.reference_benchmark.training_lineage import (
        verify_training_membership,
    )

    spec = _spec(tmp_path, status="candidate", committed=True, evidence=False)
    source = {"split_ids": ["train"], "task_ids": ["task-00"], "episode_seeds": seeds}
    with pytest.raises(ValueError, match="committed") as error:
        verify_training_membership(spec, tmp_path, {"training_data": [source]})
    assert not any(str(seed) in str(error.value) for seed in seeds)


def test_reference_training_membership_respects_dataset_task_scope(tmp_path, monkeypatch):
    from nyssa_bench.reference_benchmark import training_lineage as lineage

    spec = _spec(tmp_path, status="candidate", committed=True, evidence=False)
    monkeypatch.setattr(lineage, "public_initial_states", lambda *_: {"a": {11}, "b": {12}, "c": {13}})
    monkeypatch.setattr(lineage, "public_training_demonstrations", lambda *_: {"x": ("a", 11), "y": ("b", 12)})
    source = {"split_ids": ["train"], "task_ids": ["a", "b"], "episode_seeds": [11, 12],
              "demonstration_ids": ["x", "y"]}
    external = {"split_ids": ["external"], "task_ids": ["other"], "episode_seeds": [90]}
    lineage.verify_training_membership(spec, tmp_path, {"training_data": [source, external]})
    for update in ({"episode_seeds": [11]}, {"episode_seeds": [11, 12, 13]}, {"task_ids": ["unknown"]}):
        with pytest.raises(ValueError, match="training source"):
            lineage.verify_training_membership(spec, tmp_path, {"training_data": [{**source, **update}]})


def test_training_checks_each_committed_demonstration_against_the_source(tmp_path):
    from nyssa_bench.reference_benchmark.training_lineage import (
        verify_training_membership,
    )

    spec = _spec(tmp_path, status="candidate", committed=True, evidence=False)
    source = {"split_ids": ["train"], "task_ids": ["task-00"], "episode_seeds": [10_000],
              "demonstration_ids": [f"{_digest('train')}/traj_0"]}
    verify_training_membership(spec, tmp_path, {"training_data": [source]})
    for change in (
        {"task_ids": ["task-01"]}, {"episode_seeds": [10_001]},
        {"demonstration_ids": [f"{_digest('train')}/traj_99"]},
        {"demonstration_ids": [f"{_digest('validation')}/traj_0"]},
    ):
        with pytest.raises(ValueError, match="demonstration") as error:
            verify_training_membership(spec, tmp_path, {"training_data": [{**source, **change}]})
        assert _digest("train") not in str(error.value)
    changed = _replace_public_inventory(
        tmp_path, spec, "demonstrations", lambda data: data["items"][0].update(episode_seed=True),
    )
    with pytest.raises(ValueError, match="committed task and start"):
        verify_training_membership(changed, tmp_path, {"training_data": [source]})


@pytest.mark.parametrize("leaked_start", [0, 2**32])
def test_committed_initial_states_reject_public_protected_overlap(tmp_path: Path, leaked_start: int) -> None:
    from nyssa_bench.reference_benchmark.protected_starts import (
        audit_initial_state_partitions,
        load_protected_starts,
    )

    spec = _spec(tmp_path, status="candidate", committed=True, evidence=False)
    starts = load_protected_starts(spec, tmp_path / "splits/hidden_test/initial_states.json")
    audit_initial_state_partitions(spec, tmp_path, starts)
    split = spec.splits[0]
    dimension = next(item for item in split.dimensions if item.dimension == "initial_states")
    assert dimension.public_artifact is not None
    path = tmp_path / dimension.public_artifact.path
    payload = json.loads(path.read_bytes())
    payload["task_seeds"]["task-00"][0] = leaked_start
    _write_json(path, payload)
    digest = _sha(path)
    changed = dimension.model_copy(update={
        "content_sha256": digest,
        "public_artifact": dimension.public_artifact.model_copy(update={"sha256": digest}),
    })
    split = split.model_copy(update={
        "dimensions": tuple(changed if item.dimension == "initial_states" else item for item in split.dimensions),
    })
    changed_spec = spec.model_copy(update={"splits": (split, *spec.splits[1:])})
    with pytest.raises(ValueError, match="initial-state partitions overlap or alias"):
        audit_initial_state_partitions(changed_spec, tmp_path, starts)


@pytest.mark.parametrize("alias", [0, 2**32])
@pytest.mark.parametrize("reverse", [False, True])
def test_training_starts_cannot_move_to_a_different_protected_task(tmp_path, alias, reverse):
    from nyssa_bench.reference_benchmark.protected_starts import (
        audit_initial_state_partitions,
    )

    spec = _spec(tmp_path, status="candidate", committed=True, evidence=False)
    if reverse:
        spec = spec.model_copy(update={"splits": tuple(reversed(spec.splits))})
    train = next(split for split in spec.splits if split.partition == "train")
    dimension = next(item for item in train.dimensions if item.dimension == "initial_states")
    source = tmp_path / dimension.public_artifact.path
    data = json.loads(source.read_bytes())
    # Reserve a start for only one task. Other tasks no longer use it for training.
    data["task_seeds"]["task-00"][0] = 94567812
    _write_json(source, data)
    digest = _sha(source)
    changed = dimension.model_copy(update={
        "content_sha256": digest,
        "public_artifact": dimension.public_artifact.model_copy(update={"sha256": digest}),
    })
    updated = train.model_copy(update={"dimensions": tuple(
        changed if d.dimension == "initial_states" else d for d in train.dimensions
    )})
    spec = spec.model_copy(update={"splits": tuple(
        updated if s.partition == "train" else s for s in spec.splits
    )})
    starts = {task.contract.task_id: frozenset(range(50)) for task in spec.tasks}
    audit_initial_state_partitions(spec, tmp_path, starts)
    starts["task-01"] = frozenset([94567812 + alias, *range(1, 50)])
    with pytest.raises(ValueError, match="across tasks") as exc:
        audit_initial_state_partitions(spec, tmp_path, starts)
    assert "94567812" not in str(exc.value) and str(94567812 + alias) not in str(exc.value)


def test_cli_commits_private_inventories_without_disclosing_them(tmp_path, capsys):
    spec = _spec(tmp_path, status="candidate", committed=True, evidence=False)
    hidden = spec.splits[-1]
    pending = hidden.model_copy(update={"dimensions": tuple(
        item.model_copy(update={"status": "pending", "content_sha256": _digest(f"pending-{item.dimension}"),
                                "item_count": 1}) for item in hidden.dimensions
    )})
    path = tmp_path / "candidate.json"
    output = tmp_path / "commitment.json"
    schedule = tmp_path / "splits/hidden_test/initial_states.json"
    path.write_text(spec.model_copy(update={"splits": (*spec.splits[:-1], pending)}).model_dump_json())
    args = ["commit-reference-split", str(path), "--protected-starts", str(schedule),
            "--repo-root", str(tmp_path), "--out", str(output)]
    assert main(args) == 0
    observed = BenchmarkSplit.model_validate_json(output.read_bytes())
    assert observed == hidden.model_copy(update={"contamination_status": "unknown"})
    public_text = capsys.readouterr().out + output.read_text()
    assert all(value not in public_text for value in (str(tmp_path), "task_seeds", "fixture_id"))
    with pytest.raises(SystemExit, match="2"):
        main(args)
    assert "output already exists" in capsys.readouterr().err


def test_shared_commitment_checks_run_capacity_before_writing(tmp_path, capsys):
    spec = _spec(tmp_path, status="candidate", committed=True, evidence=False)
    hidden = spec.splits[-1]
    pending = hidden.model_copy(update={"dimensions": tuple(
        item.model_copy(update={"status": "pending", "content_sha256": _digest("pending-starts")})
        if item.dimension == "initial_states" else item for item in hidden.dimensions
    )})
    path = tmp_path / "candidate.json"
    path.write_text(spec.model_copy(update={"splits": (*spec.splits[:-1], pending)}).model_dump_json())
    output = tmp_path / "out.json"
    schedule = tmp_path / "splits/hidden_test/initial_states.json"
    registry = json.loads((ROOT / "configs/policy_tracks/nyssa_policy_tracks_v0_1.json").read_bytes())
    registry_path = tmp_path / "tracks.json"
    registry["reference_benchmark"].update(path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    registry["benchmark_task_subset"] = ["task-00", "task-01"]
    split_digest = hashlib.sha256(artifact_bytes(pending.model_dump(mode="json"))).hexdigest()
    for track in registry["tracks"]:
        track.update(evaluation_task_ids=registry["benchmark_task_subset"],
                     evaluation_split_id=hidden.split_id, evaluation_split_sha256=split_digest)
    _write_json(registry_path, registry)
    args = ["commit-reference-split", str(path), "--protected-starts", str(schedule),
            "--track-registry", str(registry_path), "--repo-root", str(tmp_path), "--out", str(output)]
    data = json.loads(schedule.read_bytes())
    for a, b, other, message in (
        (100, 100, 100, "cannot fill"),
        (300, 301, 100, "same number"),
        (301, 301, 100, "cannot fill"),
        (300, 300, 50, "precision target"),
    ):
        for index, count in enumerate([a, b] + [other] * 10):
            data["task_seeds"][f"task-{index:02d}"] = list(range(810000, 810000 + count))
        _write_json(schedule, data)
        with pytest.raises(SystemExit, match="2"):
            main(args)
        error = capsys.readouterr().err
        assert message in error and str(schedule) not in error and "810000" not in error
        assert not output.exists()
    for key in data["task_seeds"]:
        if key not in registry["benchmark_task_subset"]:
            # The 0.2 Wilson interval target raises the 50-start floor to 93.
            data["task_seeds"][key] = list(range(810000, 810093))
    _write_json(schedule, data)
    for bad_split in (False, True):
        changed = json.loads(registry_path.read_bytes())
        if bad_split:
            for track in changed["tracks"]:
                track["evaluation_split_sha256"] = "b" * 64
        else:
            changed["reference_benchmark"]["sha256"] = "a" * 64
        _write_json(registry_path, changed)
        with pytest.raises(SystemExit, match="2"):
            main(args)
        error = capsys.readouterr().err
        assert ("hidden split" if bad_split else "policy registry") in error
        assert not output.exists()
        _write_json(registry_path, registry)
    assert main(args) == 0
    result = BenchmarkSplit.model_validate_json(output.read_bytes())
    starts = next(d for d in result.dimensions if d.dimension == "initial_states")
    assert starts.item_count == 2 * 300 + 10 * 93
    assert result.contamination_status == "unknown"
    assert "810000" not in output.read_text() and str(schedule) not in output.read_text()


def test_commitment_rejects_changed_inventory_and_public_alias(tmp_path, capsys):
    spec = _spec(tmp_path, status="candidate", committed=True, evidence=False)
    path = tmp_path / "candidate.json"
    path.write_text(spec.model_dump_json())
    output = tmp_path / "commitment.json"
    schedule = tmp_path / "splits/hidden_test/initial_states.json"
    args = ["commit-reference-split", str(path), "--protected-starts", str(schedule),
            "--repo-root", str(tmp_path), "--out", str(output)]
    original = json.loads(schedule.read_bytes())
    for seed, message in ((100_000, "existing commitment"), (2**32 + 10_000, "overlap or alias")):
        original["task_seeds"]["task-00"][0] = seed
        _write_json(schedule, original)
        with pytest.raises(SystemExit, match="2"):
            main(args)
        error = capsys.readouterr().err
        assert message in error and str(seed) not in error and str(schedule) not in error
        assert not output.exists()


def _replace_public_inventory(tmp_path, spec, name, change):
    split = spec.splits[0]
    inventory = tmp_path / "splits" / split.partition / f"{name}.json"
    data = json.loads(inventory.read_bytes())
    change(data)
    _write_json(inventory, data)
    ref = ArtifactReference(path=inventory.relative_to(tmp_path).as_posix(), sha256=_sha(inventory))
    updated = split.model_copy(update={"dimensions": tuple(
        dim.model_copy(update={"public_artifact": ref, "content_sha256": ref.sha256})
        if dim.dimension == name else dim for dim in split.dimensions
    )})
    return spec.model_copy(update={"splits": (updated, *spec.splits[1:])})


@pytest.mark.parametrize("name", ["assets", "poses", "task_variants", "demonstrations"])
def test_protected_inventory_rejects_repackaged_public_entry(tmp_path, name):
    from nyssa_bench.reference_benchmark.protected_starts import (
        build_protected_commitment,
        verified_protected_schedule,
    )

    spec = _spec(tmp_path, status="candidate", committed=True, evidence=False)
    schedule = tmp_path / "splits/hidden_test/initial_states.json"
    private = json.loads(schedule.with_name(f"{name}.json").read_bytes())
    copied = private["items"][0]
    if name in {"assets", "demonstrations"}:
        # Repacking the same content with a new task label must not bypass separation.
        copied = {**copied, "task_id": "other-task", "split": "train"}
    changed = _replace_public_inventory(tmp_path, spec, name, lambda data: data["items"].__setitem__(2, copied))
    for fn in (build_protected_commitment, verified_protected_schedule):
        with pytest.raises(ValueError, match="overlaps a public partition") as exc:
            fn(changed, schedule, tmp_path)
        assert copied["fixture_id"] not in str(exc.value)
    # Exercise both iteration orders without generating full oracle packs.
    for splits in (changed.splits, tuple(reversed(changed.splits))):
        release = changed.model_copy(update={"status": "release", "splits": splits})
        report = evaluate_reference_benchmark(release, root=tmp_path, protected_starts=schedule)
        assert any(check["status"] == "failed" and "overlaps a public partition" in check["reason"]
                   for check in report["checks"])
        assert copied["fixture_id"] not in json.dumps(report)


@pytest.mark.parametrize("defect", ["size", "identity", "duplicate", "format"])
def test_reference_checks_public_entries_even_when_digest_matches(tmp_path, defect):
    spec = _spec(tmp_path, status="candidate", committed=True, evidence=False)

    def change(data):
        if defect == "size":
            data["items"].pop()
        elif defect == "identity":
            data["split_id"] = "other"
        elif defect == "duplicate":
            data["items"][:2] = [{"a": 1, "b": 2}, {"b": 2, "a": 1}]
        else:
            data["format"] = "nyssa-private-split-inventory-v1"

    changed = _replace_public_inventory(tmp_path, spec, "assets", change)
    report = evaluate_reference_benchmark(changed, root=tmp_path)
    check = next(row for row in report["checks"] if row["check_id"] == "split:train:assets")
    assert check["status"] == "failed" and "public split inventory" in check["reason"]


@pytest.mark.parametrize("field", ["sha256", "asset_id", "asset_version", "license_id"])
def test_verified_asset_must_match_the_protected_inventory(tmp_path, field):
    from nyssa_bench.reference_benchmark.protected_starts import (
        build_protected_commitment,
        verified_protected_schedule,
    )

    spec = _spec(tmp_path, status="candidate", committed=True, evidence=False)
    task = spec.tasks[0].model_copy(update={"asset_provenance_status": "verified"})
    spec = spec.model_copy(update={"tasks": (task, *spec.tasks[1:])})
    schedule = tmp_path / "splits/hidden_test/initial_states.json"
    verified_protected_schedule(spec, schedule, tmp_path)
    path = schedule.with_name("assets.json")
    data = json.loads(path.read_bytes())
    data["items"][0][field] = _digest("private-alternative") if field == "sha256" else "private-alternative"
    _write_json(path, data)
    split = spec.splits[-1]
    hidden = split.model_copy(update={"dimensions": tuple(
        dim.model_copy(update={"content_sha256": _sha(path)}) if dim.dimension == "assets" else dim
        for dim in split.dimensions
    )})
    changed = spec.model_copy(update={"splits": (*spec.splits[:-1], hidden)})
    for fn in (build_protected_commitment, verified_protected_schedule):
        with pytest.raises(ValueError, match="verified task contract") as error:
            fn(changed, schedule, tmp_path)
        assert str(path) not in str(error.value) and data["items"][0][field] not in str(error.value)
    report = evaluate_reference_benchmark(
        changed.model_copy(update={"status": "release"}), root=tmp_path, protected_starts=schedule,
    )
    check = next(row for row in report["checks"] if row["check_id"] == "split:hidden_test:assets")
    assert check["status"] == "failed" and "verified task contract" in check["reason"]
    assert data["items"][0][field] not in json.dumps(report)


def test_demonstration_identity_ignores_labels_but_distinguishes_groups(tmp_path):
    from nyssa_bench.reference_benchmark.protected_starts import (
        build_protected_commitment,
    )

    spec = _spec(tmp_path, status="candidate", committed=True, evidence=False)
    schedule = tmp_path / "splits/hidden_test/initial_states.json"
    validation = json.loads((tmp_path / "splits/validation/demonstrations.json").read_bytes())
    entry = {**validation["items"][0], "task_id": "new-name"}
    changed = _replace_public_inventory(
        tmp_path, spec, "demonstrations", lambda data: data["items"].__setitem__(0, entry),
    )
    with pytest.raises(ValueError, match="public partitions share a demonstration"):
        build_protected_commitment(changed, schedule, tmp_path)
    report = evaluate_reference_benchmark(changed, root=tmp_path)
    assert any(row["status"] == "failed" and row["reason"] == "public partitions share a demonstration"
               for row in report["checks"])
    entry["trajectory_group"] = "traj_99"
    different = _replace_public_inventory(
        tmp_path, spec, "demonstrations", lambda data: data["items"].__setitem__(0, entry),
    )
    build_protected_commitment(different, schedule, tmp_path)


@pytest.mark.parametrize("dimension,item", [
    ("assets", {"sha256": "invalid"}),
    ("assets", {"asset_id": "unbound"}),
    ("demonstrations", {"trajectory_group": "traj_1"}),
    ("demonstrations", {"recording_sha256": "a" * 64}),
    ("demonstrations", {"recording_sha256": "a" * 64, "trajectory_group": "/traj_1"}),
    ("demonstrations", {"recording_sha256": "a" * 64, "trajectory_group": "traj_1", "x": float("inf")}),
])
def test_private_content_identity_is_required(tmp_path, dimension, item):
    inventory = tmp_path / f"{dimension}.json"
    _write_json(inventory, {"format": "nyssa-private-split-inventory-v1", "split_id": "hidden_test",
                            "dimension": dimension, "items": [item]})
    commitment = SplitDimensionCommitment(
        dimension=dimension, content_sha256=_sha(inventory), item_count=1, status="committed",
    )
    with pytest.raises(ValueError, match="private split inventory") as exc:
        verify_private_split_dimension(tmp_path / "initial_states.json", "hidden_test", commitment)
    assert "traj_1" not in str(exc.value)


def test_protected_inventory_rejects_duplicate_keys_even_with_matching_digest(tmp_path: Path) -> None:
    from nyssa_bench.reference_benchmark.protected_starts import load_protected_starts

    spec = _spec(tmp_path, status="candidate", committed=True, evidence=False)
    split = next(item for item in spec.splits if item.partition == "hidden_test")
    schedule = tmp_path / "splits/hidden_test/initial_states.json"
    original = schedule.read_text(encoding="utf-8")
    assert original.lstrip().startswith("{")
    schedule.write_text(original.replace("{", '{"split_id": "other-split",', 1), encoding="utf-8")
    changed = split.model_copy(update={
        "dimensions": tuple(
            item.model_copy(update={"content_sha256": _sha(schedule)})
            if item.dimension == "initial_states" else item for item in split.dimensions
        ),
    })
    updated = spec.model_copy(update={"splits": tuple(changed if item == split else item for item in spec.splits)})
    with pytest.raises(ValueError, match="initial-state inventory is not valid JSON"):
        load_protected_starts(updated, schedule)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"split_id": "train"}, "format or split identity"),
        ({"dimension": "assets"}, "format or split identity"),
        ({"items": []}, "size differs"),
    ],
)
def test_private_inventory_checks_content_even_with_matching_digest(
    tmp_path: Path, change: dict[str, Any], message: str,
) -> None:
    schedule = tmp_path / "initial_states.json"
    inventory = tmp_path / "poses.json"
    _write_json(inventory, {
        "format": "nyssa-private-split-inventory-v1", "split_id": "hidden_test",
        "dimension": "poses", "items": [{"fixture_id": "private-pose"}], **change,
    })
    commitment = SplitDimensionCommitment(
        dimension="poses", content_sha256=_sha(inventory), item_count=1, status="committed",
    )
    with pytest.raises(ValueError, match=message):
        verify_private_split_dimension(schedule, "hidden_test", commitment)


@pytest.mark.parametrize(
    ("items", "message"),
    [
        ([None, {"pose_id": "other"}], "entries must be non-empty objects"),
        ([{}, {"pose_id": "other"}], "entries must be non-empty objects"),
        ([{"coordinate": float("inf")}, {"pose_id": "other"}], "entries must contain finite JSON values"),
        ([{"pose_id": "private", "axes": {"x": 0, "y": 1}},
          {"axes": {"y": 1, "x": 0}, "pose_id": "private"}], "contains duplicate entries"),
    ],
)
def test_private_inventory_rejects_invalid_entries_with_valid_hash_and_count(tmp_path, items, message):
    schedule = tmp_path / "initial_states.json"
    inventory = tmp_path / "poses.json"
    _write_json(inventory, {"format": "nyssa-private-split-inventory-v1", "split_id": "hidden_test",
                            "dimension": "poses", "items": items})
    commitment = SplitDimensionCommitment(
        dimension="poses", content_sha256=_sha(inventory), item_count=2, status="committed",
    )
    with pytest.raises(ValueError, match=message) as error:
        verify_private_split_dimension(schedule, "hidden_test", commitment)
    assert str(tmp_path) not in str(error.value)
    assert '"pose_id"' not in str(error.value)


def test_protected_track_run_uses_committed_private_starts(tmp_path: Path) -> None:
    spec = _spec(tmp_path, status="release", committed=True, evidence=True)
    schedule = tmp_path / "splits/hidden_test/initial_states.json"
    split = next(split for split in spec.splits if split.partition == "hidden_test")
    options = {
        "evidence_root": tmp_path,
        "task_ids": ("task-00", "task-01"),
        "split_id": split.split_id,
        "split_sha256": hashlib.sha256(artifact_bytes(split.model_dump(mode="json"))).hexdigest(),
        "run_seeds": (192, 193),
        "minimum_episodes": spec.experimental_design.minimum_episodes_per_condition,
    }
    private_starts = json.loads(schedule.read_text())["task_seeds"]
    with pytest.raises(ValueError, match="required episode count"):
        protected_track_run_starts(spec, schedule, run_seed=192, **options)
    options["run_seeds"] = (192,)
    result = protected_track_run_starts(spec, schedule, run_seed=192, **options)
    assert result == {task_id: tuple(sorted(private_starts[task_id])) for task_id in options["task_ids"]}
    with pytest.raises(ValueError, match="outside the declared track"):
        protected_track_run_starts(spec, schedule, run_seed=193, **options)
    with pytest.raises(ValueError, match="train initial-state inventory is unavailable"):
        protected_track_run_starts(
            spec, schedule, run_seed=192, **{**options, "evidence_root": tmp_path / "missing"},
        )
    schedule.with_name("poses.json").unlink()
    with pytest.raises(ValueError, match="private split inventory is unavailable"):
        protected_track_run_starts(spec, schedule, run_seed=192, **options)
    schedule.write_bytes(b"{}")
    with pytest.raises(ValueError, match="differs from its commitment"):
        protected_track_run_starts(spec, schedule, run_seed=192, **options)


def test_protected_task_binding_checks_pinned_bytes_and_loaded_settings(tmp_path: Path) -> None:
    spec = _spec(tmp_path, status="candidate", committed=False, evidence=False)
    task = spec.tasks[0]
    task_id = task.contract.task_id
    path = tmp_path / task.task_spec.path
    loaded = TaskSpec.load(path)
    assert protected_task_spec_digests(spec, tmp_path, [task_id]) == {task_id: loaded.runtime_sha256}
    modified = TaskSpec.from_dict({**loaded.to_dict(), "success": {**loaded.success, "success_info_keys": ["wrong"]}})
    assert modified.runtime_sha256 != loaded.runtime_sha256
    path.write_text(yaml.safe_dump(modified.to_dict()), encoding="utf-8")
    with pytest.raises(ValueError, match="task spec differs from its commitment"):
        protected_task_spec_digests(spec, tmp_path, [task_id])


def test_cli_runs_reference_control_on_committed_task_starts(tmp_path, monkeypatch, capsys):
    spec = _spec(tmp_path, status="candidate", committed=True, evidence=False)
    reference = tmp_path / "reference.json"
    reference.write_text(spec.model_dump_json(), encoding="utf-8")
    schedule = tmp_path / "splits/hidden_test/initial_states.json"
    task = tmp_path / spec.tasks[0].task_spec.path
    suite = tmp_path / "suite.yaml"
    suite.write_text(yaml.safe_dump({"suite_id": "control", "tasks": [str(task)]}), encoding="utf-8")
    run_args = [
        "run", "--suite", str(suite), "--out", str(tmp_path / "run"), "--reference-control",
        "--policy", "zero_action", "--protected-reference", str(reference), "--protected-starts",
        str(schedule), "--evidence-root", str(tmp_path),
    ]

    def runner(**kwargs):
        assert isinstance(kwargs["policy"], ZeroActionPolicy)
        assert kwargs["capture_replay"]
        assert kwargs["episodes"] == 50
        assert kwargs["episode_starts"] == {"task-00": tuple(range(50))}
        assert kwargs["track_context"]["format"] == "nyssa-reference-control-run-v1"
        assert kwargs["track_context"]["split_sha256"] == _contract_hash(spec.splits[-1])
        assert kwargs["track_context"]["policy"]["policy_id"] == "zero_action"
        assert kwargs["track_context"]["robot_uid"] == "panda"
        assert kwargs["track_context"]["horizon_steps"] == 100

        class Runner:
            def evaluate(self, suite):
                assert tuple(task.task_id for task in suite.tasks) == ("task-00",)
                return type("Report", (), {"summary": {"success_rate": 0.0}})()

        return Runner()

    monkeypatch.setattr(cli, "PolicyRunner", runner)
    assert main(run_args) == 0
    with pytest.raises(SystemExit) as error:
        main([*run_args, "--enable-recovery"])
    assert error.value.code == 2
    assert "without intervention" in capsys.readouterr().err
    with pytest.raises(SystemExit) as error:
        main([*run_args, "--policy", "scripted_oracle"])
    assert error.value.code == 2
    assert "unsupported reference negative control" in capsys.readouterr().err


def test_cli_binds_reference_oracle_outside_policy_tracks(tmp_path, monkeypatch, capsys):
    spec = _spec(tmp_path, status="candidate", committed=True, evidence=False)
    reference = tmp_path / "reference.json"
    reference.write_text(spec.model_dump_json(), encoding="utf-8")
    schedule = tmp_path / "splits/hidden_test/initial_states.json"
    task = tmp_path / spec.tasks[0].task_spec.path
    suite = tmp_path / "suite.yaml"
    suite.write_text(yaml.safe_dump({"suite_id": "oracle", "tasks": [str(task)]}), encoding="utf-8")
    policy_path = tmp_path / "oracle.json"
    document = {
        "policy_id": "planner_oracle", "policy_family": "planner", "policy_version": "1.0.0",
        "checkpoint_id": "planner-v1", "checkpoint_sha256": "a" * 64, "preprocessing_sha256": "b" * 64,
        "observation_modalities": ["state_dict"], "action_representation": "pd_ee_delta_pose",
        "action_dimension": 7, "action_lower_bounds": [-1.0] * 7, "action_upper_bounds": [1.0] * 7,
        "prediction_horizon": 1, "execution_horizon": 1, "state_semantics": "resettable",
        "deterministic_seeding": True,
    }
    _write_json(policy_path, document)
    arguments = [
        "run", "--suite", str(suite), "--out", str(tmp_path / "run"), "--policy", "scripted_oracle",
        "--reference-oracle-contract", str(policy_path), "--protected-reference", str(reference),
        "--protected-starts", str(schedule), "--evidence-root", str(tmp_path),
    ]

    class Runner:
        def __init__(self, **kwargs):
            assert kwargs["policy"] == "scripted_oracle"
            assert kwargs["capture_replay"] and kwargs["episodes"] == 50
            assert kwargs["episode_starts"] == {"task-00": tuple(range(50))}
            binding = kwargs["track_context"]
            assert binding["format"] == "nyssa-reference-oracle-run-v1"
            assert binding["policy"]["checkpoint_sha256"] == "a" * 64
            assert binding["action_contract"]["shape"] == [7]
            assert (binding["robot_uid"], binding["horizon_steps"]) == ("panda", 100)

        def evaluate(self, suite):
            assert tuple(task.task_id for task in suite.tasks) == ("task-00",)
            return type("Report", (), {"summary": {"success_rate": 0.0}})()

    monkeypatch.setattr(cli, "PolicyRunner", Runner)
    assert main(arguments) == 0
    _write_json(policy_path, {**document, "action_representation": "pd_joint_pos"})
    with pytest.raises(SystemExit) as error:
        main(arguments)
    assert error.value.code == 2
    assert "oracle controller differs" in capsys.readouterr().err


def test_cli_protected_learned_run_preflights_other_tasks(tmp_path, monkeypatch, capsys):
    spec = _spec(tmp_path, status="candidate", committed=True, evidence=False)
    reference = tmp_path / "reference.json"
    reference.write_text(spec.model_dump_json(), encoding="utf-8")
    schedule = tmp_path / "splits/hidden_test/initial_states.json"
    task = tmp_path / spec.tasks[0].task_spec.path
    suite = tmp_path / "suite.yaml"
    suite.write_text(yaml.safe_dump({"suite_id": "learned", "tasks": [str(task)]}), encoding="utf-8")
    (tmp_path / "evidence").mkdir()
    evidence = _learned_evidence(tmp_path, "diffusion", _contract_hash(spec.splits[-1]), task_ids=["task-00"])
    payload = json.loads((tmp_path / evidence.path).read_bytes())
    contract = tmp_path / "policy.json"
    _write_json(contract, payload["policy_contract"])
    training = tmp_path / payload["training_provenance"]["path"]
    arguments = [
        "run", "--suite", str(suite), "--out", str(tmp_path / "run"), "--policy", "diffusion",
        "--reference-learned-contract", str(contract), "--reference-training-provenance", str(training),
        "--protected-reference", str(reference), "--protected-starts", str(schedule), "--evidence-root", str(tmp_path),
    ]

    class Runner:
        def __init__(self, **kwargs):
            assert kwargs["episodes"] == 50 and kwargs["capture_replay"]
            assert kwargs["track_context"]["format"] == "nyssa-reference-learned-run-v1"
            assert (kwargs["policy_action_horizon"], kwargs["policy_execution_horizon"]) == (8, 4)

        def evaluate(self, suite):
            return type("Report", (), {"summary": {"success_rate": 0.0}})()

    monkeypatch.setattr(cli, "PolicyRunner", Runner)
    assert main(arguments) == 0
    provenance = json.loads(training.read_bytes())
    provenance["training_data"][0]["episode_seeds"] = [2**32 + 11]
    _write_json(training, provenance)
    with pytest.raises(SystemExit) as error:
        main(arguments)
    assert error.value.code == 2
    assert "overlaps the training seed schedule" in capsys.readouterr().err
    provenance["training_data"][0]["episode_seeds"] = [20_001]
    _write_json(training, provenance)
    with pytest.raises(SystemExit) as error:
        main(arguments)
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "committed starts" in message and "20001" not in message
    from nyssa_bench.nep import PolicyContract
    from nyssa_bench.reference_benchmark.evaluator import _audit_learned_training

    payload["training_provenance"]["sha256"] = _sha(training)
    with pytest.raises(ValueError, match="committed starts"):
        _audit_learned_training(
            payload, PolicyContract.model_validate(payload["policy_contract"]), spec, tmp_path, None,
        )


def test_task_routed_learned_families_support_different_action_dimensions(tmp_path):
    spec = _spec(tmp_path, status="release", committed=True, evidence=True)
    routed = {}
    for index, task in enumerate(spec.tasks):
        task_id = task.contract.task_id
        child = _learned_evidence(tmp_path, "task_routed_bc", _contract_hash(spec.splits[-1]),
                                  task_ids=[task_id], action_dimension=6 if index == 0 else 7)
        routed[task_id] = json.loads((tmp_path / child.path).read_bytes())
    path = tmp_path / "evidence/routed.json"
    payload = {"format": "nyssa-reference-task-routed-policy-v1", "policy_family": "task_routed_bc", "tasks": routed}
    _write_json(path, payload)

    def audit():
        release = spec.model_copy(update={"learned_policy_evidence": (
            spec.learned_policy_evidence[0], ArtifactReference(path="evidence/routed.json", sha256=_sha(path)),
        )})
        report = evaluate_reference_benchmark(
            release, root=tmp_path, protected_starts=tmp_path / "splits/hidden_test/initial_states.json",
        )
        return next(row for row in report["checks"] if row["check_id"] == "learned_policy_families")

    assert audit()["status"] == "passed"
    provenance_ref = routed["task-00"]["training_provenance"]
    provenance_path = tmp_path / provenance_ref["path"]
    changed = json.loads(provenance_path.read_bytes())
    original = provenance_path.read_bytes()
    changed["training_data"][0]["episode_seeds"].append(10_001)
    _write_json(provenance_path, changed)
    provenance_ref["sha256"] = _sha(provenance_path)
    _write_json(path, payload)
    assert "differs from the evaluated run" in audit()["reason"]
    provenance_path.write_bytes(original)
    provenance_ref["sha256"] = _sha(provenance_path)
    routed.pop("task-00")
    _write_json(path, payload)
    result = audit()
    assert result["status"] == "failed"
    assert "must cover every reference task" in result["reason"]


def test_protected_pairs_require_matching_initial_observations() -> None:
    clean = EpisodeResult("task", 0, 100, False, None, {}, initial_observation_sha256="a" * 64)
    shifted = EpisodeResult("task", 0, 100, False, None, {})
    with pytest.raises(ValueError, match="lacks a valid initial observation digest"):
        require_paired_initial_observations([clean], [shifted])
    shifted.initial_observation_sha256 = "b" * 64
    with pytest.raises(ValueError, match="initial observations differ"):
        require_paired_initial_observations([clean], [shifted])
    shifted.initial_observation_sha256 = "a" * 64
    require_paired_initial_observations([clean], [shifted])
    shifted.simulator_configuration = {"reset_options": {"reconfigure": True}}
    with pytest.raises(ValueError, match="reset settings"):
        require_paired_initial_observations([clean], [shifted])
    clean.simulator_configuration = shifted.simulator_configuration.copy()
    require_paired_initial_observations(iter([clean]), iter([shifted]))


def test_protected_clutter_pairs_bind_privileged_reset_identity() -> None:
    task = "maniskill_pick_clutter_ycb"
    initial = "a" * 64
    clean = EpisodeResult(task, 0, 100, False, None, {}, initial_observation_sha256=initial)
    shifted = EpisodeResult(task, 0, 100, False, None, {}, initial_observation_sha256=initial)
    with pytest.raises(ValueError, match="lacks an initial task-state digest"):
        require_paired_initial_observations([clean], [shifted])
    clean.initial_task_state_sha256 = "b" * 64
    shifted.initial_task_state_sha256 = "bad"
    with pytest.raises(ValueError, match="lacks a valid initial task-state digest"):
        require_paired_initial_observations([clean], [shifted])
    shifted.initial_task_state_sha256 = "c" * 64
    with pytest.raises(ValueError, match="initial observations differ"):
        require_paired_initial_observations([clean], [shifted])
    shifted.initial_task_state_sha256 = clean.initial_task_state_sha256
    require_paired_initial_observations([clean], [_episode_from_dict(shifted.to_dict())])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("observation", "learned policy families have different initial observations"),
        ("reset", "learned policy families have different initial observations or reset settings"),
        ("shift", "learned policy families use different shifted conditions"),
        ("live_horizon", "reference evidence has an invalid episode horizon"),
        ("unsupported_shift", "shifted reference run uses a stressor outside the task contract"),
        ("wrong_applied_shift", "shifted reference episode stressors differ from its run configuration"),
        ("unchanged_delayed_action", "executed action does not match the declared 2-step delay"),
        ("task_identity", "run task definitions differ from the committed reference"),
        ("training_inventory", "training provenance differs from the evaluated run"),
        ("action_horizon", "action horizons differ"),
        ("unbound_policy", "learned evidence requires protected learned runs"),
        ("recovery_action", "baseline run contains an intervened action"),
    ],
)
def test_protected_release_compares_learned_families(tmp_path: Path, change: str, message: str) -> None:
    spec = _spec(tmp_path, status="release", committed=True, evidence=True)
    a, b = spec.learned_policy_evidence
    evidence_path = tmp_path / b.path
    payload = json.loads(evidence_path.read_bytes())
    for entry in payload["run_fingerprints"]:
        fp_path = tmp_path / entry["path"]
        fp = json.loads(fp_path.read_bytes())
        reference = fp["run_reference"]
        run_path = tmp_path / reference["run_dir"]
        episodes_path = run_path / "episodes.json"
        episodes = json.loads(episodes_path.read_bytes())
        if change == "observation":
            episodes[0]["initial_observation_sha256"] = "f" * 64
        elif change == "reset":
            episodes[0]["simulator_configuration"]["reset_options"] = {"reconfigure": True}
        elif change == "live_horizon":
            episodes[0]["simulator_configuration"]["horizon_steps"] = 1
        elif change == "wrong_applied_shift" and reference["run_dir"].endswith("-shifted"):
            episodes[0]["stressor_context"]["applications"][0]["stressor_id"] = "observation_gaussian_noise"
        elif change == "unchanged_delayed_action" and reference["run_dir"].endswith("-shifted"):
            steps = episodes[0]["steps"]
            steps[2]["action"] = steps[2]["info"]["action_before_stressors"]
        elif change in {"task_identity", "training_inventory", "action_horizon", "unbound_policy"}:
            metadata_path = run_path / "run.yaml"
            metadata = yaml.safe_load(metadata_path.read_bytes())
            if change == "task_identity":
                metadata["task_runtime_sha256"]["task-00"] = "f" * 64
            elif change == "action_horizon":
                metadata["action_sequence"]["action_horizon"] = True
            elif change == "unbound_policy":
                metadata["policy_track"].pop("format")
            else:
                metadata["policy_track"]["training_provenance_sha256"] = "b" * 64
            fp["policy_track"] = metadata["policy_track"]
            metadata_path.write_text(yaml.safe_dump(metadata), encoding="utf-8")
            reference["artifacts_sha256"]["run.yaml"] = _sha(metadata_path)
        elif change == "recovery_action":
            episodes[0]["steps"][0]["info"]["recovery_applied"] = True
        elif change in {"shift", "unsupported_shift"} and reference["run_dir"].endswith("-shifted"):
            metadata_path = run_path / "run.yaml"
            metadata = yaml.safe_load(metadata_path.read_bytes())
            if change == "shift":
                metadata["stressor_config"]["condition_id"] = "other-shift"
                for episode in episodes:
                    episode["stressor_context"]["condition_id"] = "other-shift"
            else:
                metadata["stressor_config"]["stressors"][0]["stressor_id"] = "friction_scale"
                for episode in episodes:
                    episode["stressor_context"]["applications"][0]["stressor_id"] = "friction_scale"
            metadata_path.write_text(yaml.safe_dump(metadata), encoding="utf-8")
            reference["artifacts_sha256"]["run.yaml"] = _sha(metadata_path)
        _write_json(episodes_path, episodes)
        reference["artifacts_sha256"]["episodes.json"] = _sha(episodes_path)
        _write_json(fp_path, fp)
        entry["sha256"] = _sha(fp_path)
    _write_json(evidence_path, payload)
    spec = spec.model_copy(update={
        "learned_policy_evidence": (a, b.model_copy(update={"sha256": _sha(evidence_path)})),
    })
    report = evaluate_reference_benchmark(
        spec, root=tmp_path, protected_starts=tmp_path / "splits/hidden_test/initial_states.json",
    )
    row = next(check for check in report["checks"] if check["check_id"] == "learned_policy_families")
    assert row["status"] == "failed" and message in row["reason"]


@pytest.mark.parametrize("missing", [True, False])
def test_protected_oracle_starts_must_match_learned_evidence(tmp_path: Path, missing: bool) -> None:
    spec = _spec(tmp_path, status="release", committed=True, evidence=True)
    task = spec.tasks[0]
    oracle_ref = task.solvability_evidence
    assert oracle_ref is not None
    oracle_path = tmp_path / oracle_ref.path
    evidence = json.loads(oracle_path.read_bytes())
    fp_ref = evidence["run_fingerprints"][0]
    fp_path = tmp_path / fp_ref["path"]
    fp = json.loads(fp_path.read_bytes())
    run = fp["run_reference"]
    episodes_path = tmp_path / run["run_dir"] / "episodes.json"
    episodes = json.loads(episodes_path.read_bytes())
    if missing:
        episodes[0].pop("initial_observation_sha256")
    else:
        episodes[0]["initial_observation_sha256"] = "f" * 64
    _write_json(episodes_path, episodes)
    run["artifacts_sha256"]["episodes.json"] = _sha(episodes_path)
    _write_json(fp_path, fp)
    fp_ref["sha256"] = _sha(fp_path)
    if not missing:
        control_ref = evidence["negative_controls"]["zero_action"][0]
        control_path = tmp_path / control_ref["path"]
        control = json.loads(control_path.read_bytes())
        control_run = control["run_reference"]
        attempts_path = tmp_path / control_run["run_dir"] / "episodes.json"
        attempts = json.loads(attempts_path.read_bytes())
        attempts[0]["initial_observation_sha256"] = "f" * 64
        _write_json(attempts_path, attempts)
        control_run["artifacts_sha256"]["episodes.json"] = _sha(attempts_path)
        _write_json(control_path, control)
        control_ref["sha256"] = _sha(control_path)
    _write_json(oracle_path, evidence)
    task = task.model_copy(update={
        "solvability_evidence": oracle_ref.model_copy(update={"sha256": _sha(oracle_path)}),
    })
    report = evaluate_reference_benchmark(
        spec.model_copy(update={"tasks": (task, *spec.tasks[1:])}), root=tmp_path,
        protected_starts=tmp_path / "splits/hidden_test/initial_states.json",
    )
    check_id = "task:task-00:solvability" if missing else "learned_policy_families"
    row = next(check for check in report["checks"] if check["check_id"] == check_id)
    assert row["status"] == "failed"
    assert ("lacks a valid initial observation digest" if missing else
            "learned and oracle runs have different initial observations") in row["reason"]


def test_tampered_task_and_evidence_are_failed_not_missing(tmp_path: Path) -> None:
    spec = _spec(tmp_path, status="candidate", committed=False, evidence=False)
    task_path = tmp_path / spec.tasks[0].task_spec.path
    task_path.write_text("task_id: changed\n", encoding="utf-8")

    report = evaluate_reference_benchmark(spec, root=tmp_path)

    check = next(
        item for item in report["checks"] if item["check_id"] == "task:task-00:contract"
    )
    assert check["status"] == "failed"
    assert "SHA-256 mismatch" in check["reason"]
    assert report["status"] == "failed"


@pytest.mark.parametrize(
    "defect", ["none", "missing_fingerprint", "altered_replay", "diagnostic", "wrong_start", "missing_control",
               "wrong_control_action", "control_as_oracle", "wrong_control_binding", "intervened_control",
               "intervened_oracle", "high_control_success", "missing_oracle_role", "missing_control_role",
               "wrong_control_identity", "wrong_control_horizon", "control_recovery"],
)
def test_release_reopens_oracle_run_packs(tmp_path: Path, defect: str) -> None:
    spec = _spec(tmp_path, status="candidate", committed=True, evidence=False)
    task = spec.tasks[0]
    reference = _solvability_evidence(
        tmp_path, task.contract.task_id, task.contract, _contract_hash(spec.splits[-1]),
    )
    evidence_path = tmp_path / reference.path
    payload = json.loads(evidence_path.read_bytes())
    fingerprint_path = tmp_path / payload["run_fingerprints"][0]["path"]
    if defect == "missing_fingerprint":
        payload.pop("run_fingerprints")
    elif defect == "altered_replay":
        (fingerprint_path.parent / "oracle-task-00" / "task-00-0.mp4").write_bytes(b"changed")
    elif defect in {"diagnostic", "control_as_oracle", "wrong_control_binding", "missing_oracle_role",
                    "missing_control_role", "wrong_control_identity", "wrong_control_horizon"}:
        entry = payload["run_fingerprints"][0]
        if defect in {"wrong_control_binding", "missing_control_role", "wrong_control_identity", "wrong_control_horizon"}:
            entry = payload["negative_controls"]["zero_action"][0]
            fingerprint_path = tmp_path / entry["path"]
        fingerprint = json.loads(fingerprint_path.read_bytes())
        if defect == "diagnostic":
            fingerprint["policy_track"]["diagnostic"] = True
        elif defect in {"missing_control_role", "missing_oracle_role"}:
            fingerprint["policy_track"].pop("format")
        elif defect == "wrong_control_identity":
            fingerprint["policy_track"]["policy"]["checkpoint_id"] = "wrong"
        elif defect == "wrong_control_horizon":
            fingerprint["policy_track"]["horizon_steps"] = 99
        else:
            fingerprint["policy_track"].update({"format": "nyssa-reference-control-run-v1", "control": "random"})
        run = tmp_path / fingerprint["run_reference"]["run_dir"]
        metadata_path = run / "run.yaml"
        metadata = yaml.safe_load(metadata_path.read_bytes())
        metadata["policy_track"] = fingerprint["policy_track"]
        metadata_path.write_text(yaml.safe_dump(metadata), encoding="utf-8")
        fingerprint["run_reference"]["artifacts_sha256"]["run.yaml"] = _sha(metadata_path)
        _write_json(fingerprint_path, fingerprint)
        entry["sha256"] = _sha(fingerprint_path)
    elif defect == "wrong_start":
        fingerprint = json.loads(fingerprint_path.read_bytes())
        run = tmp_path / fingerprint["run_reference"]["run_dir"]
        episodes_path = run / "episodes.json"
        rows = json.loads(episodes_path.read_bytes())
        rows[0]["seed"] = 99
        rows[0]["simulator_seed"] = 99
        _write_json(episodes_path, rows)
        fingerprint["run_reference"]["artifacts_sha256"]["episodes.json"] = _sha(episodes_path)
        _write_json(fingerprint_path, fingerprint)
        payload["run_fingerprints"][0]["sha256"] = _sha(fingerprint_path)
    elif defect == "missing_control":
        payload.pop("negative_controls")
    elif defect in {"wrong_control_action", "intervened_control", "intervened_oracle", "high_control_success",
                    "control_recovery"}:
        control = (payload["run_fingerprints"][0] if defect == "intervened_oracle"
                   else payload["negative_controls"]["zero_action"][0])
        fingerprint_path = tmp_path / control["path"]
        fingerprint = json.loads(fingerprint_path.read_bytes())
        episode_file = tmp_path / fingerprint["run_reference"]["run_dir"] / "episodes.json"
        episodes = json.loads(episode_file.read_bytes())
        if defect == "wrong_control_action":
            episodes[0]["steps"][0]["action"][0] = 0.01
        elif defect == "control_recovery":
            episodes[0]["steps"][0]["info"]["recovery_applied"] = True
        elif defect == "high_control_success":
            for episode in episodes[:3]:
                episode["success"] = episode["steps"][-1]["info"]["success"] = True
            payload["max_trivial_success_rate"] = 1.0
        else:
            episodes[0]["steps"][0]["info"]["action_source"] = "expert"
        _write_json(episode_file, episodes)
        fingerprint["run_reference"]["artifacts_sha256"]["episodes.json"] = _sha(episode_file)
        _write_json(fingerprint_path, fingerprint)
        control["sha256"] = _sha(fingerprint_path)
    _write_json(evidence_path, payload)
    changed = task.model_copy(update={
        "solvability_evidence": reference.model_copy(update={"sha256": _sha(evidence_path)}),
    })
    report = evaluate_reference_benchmark(
        spec.model_copy(update={"status": "release", "tasks": (changed, *spec.tasks[1:])}),
        root=tmp_path,
        protected_starts=tmp_path / "splits/hidden_test/initial_states.json",
    )
    check = next(row for row in report["checks"] if row["check_id"] == "task:task-00:solvability")
    if defect == "none":
        assert check["status"] == "passed"
        audit = check["evidence"]["shortcut_solvability"]
        assert audit["evidence"]["threshold"] == 0.05
        assert audit["inputs"]["baselines"] == [
            {"kind": "trivial", "episodes": 50, "success_rate": 0.0, "policy_id": "zero_action"},
        ]
        return
    assert check["status"] == "failed"
    assert not report["release_ready"]
    assert {
        "missing_fingerprint": "requires pinned run fingerprints",
        "altered_replay": "artifact hash mismatch",
        "diagnostic": "requires a protected evaluation run",
        "wrong_start": "start outside the committed protected schedule",
        "missing_control": "lacks the declared negative controls",
        "high_control_success": "negative controls exceed the shortcut threshold",
        "wrong_control_action": "actions differ from the declared policy",
        "control_as_oracle": "control binding differs from its evaluation role",
        "wrong_control_binding": "control binding differs from its evaluation role",
        "missing_oracle_role": "requires a protected oracle binding",
        "missing_control_role": "negative control lacks its launch binding",
        "wrong_control_identity": "control binding differs from its pinned policy identity",
        "wrong_control_horizon": "control binding differs from its task contract",
        "intervened_control": "negative control contains an intervened action",
        "control_recovery": "baseline run contains an intervened action",
        "intervened_oracle": "baseline run contains an intervened action",
    }[defect] in check["reason"]


@pytest.mark.parametrize("field,value", [
    ("predicate", "unverified"), ("score_at", "any_step"), ("terminate_on_success", True),
    ("maximum_speed_m_s", 1.0), ("consecutive_control_steps", 1),
])
def test_reference_clutter_contract_cannot_weaken_placement(field, value):
    spec = build_reference_candidate(ROOT)
    task = next(task for task in spec.tasks if task.contract.task_id == "maniskill_pick_clutter_ycb")
    task.contract.success_predicate[field] = value
    report = evaluate_reference_benchmark(spec, root=ROOT)
    result = next(row for row in report["checks"] if row["check_id"] == "task:maniskill_pick_clutter_ycb:contract")
    assert result["status"] == "failed"
    assert "placement predicate" in result["reason"]


def test_reference_release_rejects_early_success_for_final_step_scoring(tmp_path):
    spec = _spec(tmp_path, status="candidate", committed=True, evidence=False)
    task = spec.tasks[0]
    contract = task.contract.model_copy(update={
        "success_predicate": {**task.contract.success_predicate, "score_at": "final_step", "terminate_on_success": False},
    })
    task = task.model_copy(update={
        "contract": contract,
        "solvability_evidence": _solvability_evidence(tmp_path, contract.task_id, contract, _contract_hash(spec.splits[-1])),
    })
    report = evaluate_reference_benchmark(
        spec.model_copy(update={"status": "release", "tasks": (task, *spec.tasks[1:])}),
        root=tmp_path,
        protected_starts=tmp_path / "splits/hidden_test/initial_states.json",
    )
    result = next(row for row in report["checks"] if row["check_id"] == "task:task-00:solvability")
    assert result["status"] == "failed"
    assert "requires the full task horizon" in result["reason"]


def test_hidden_content_cannot_be_exposed() -> None:
    artifact = ArtifactReference(path="hidden.json", sha256="a" * 64)
    dimensions = tuple(
        SplitDimensionCommitment(
            dimension=dimension,
            content_sha256="a" * 64,
            item_count=1,
            status="committed",
            public_artifact=artifact,
        )
        for dimension in DIMENSIONS
    )

    with pytest.raises(ValidationError, match="cannot expose artifact paths"):
        BenchmarkSplit(
            split_id="hidden",
            partition="hidden_test",
            producer_id="owner",
            evaluator_id="evaluator",
            protected=True,
            contents_published=False,
            contamination_status="clean",
            dimensions=dimensions,
        )


def test_split_hash_collisions_and_cycles_are_rejected(tmp_path: Path) -> None:
    spec = _spec(tmp_path, status="candidate", committed=False, evidence=False)
    payload = spec.model_dump(mode="json")
    payload["splits"][1]["parent_split_ids"] = [payload["splits"][2]["split_id"]]
    payload["splits"][2]["parent_split_ids"] = [payload["splits"][1]["split_id"]]

    with pytest.raises(ValidationError, match="cycle"):
        ReferenceBenchmarkSpec.model_validate(payload)

    payload = spec.model_dump(mode="json")
    payload["splits"][1]["dimensions"][0]["content_sha256"] = payload["splits"][0][
        "dimensions"
    ][0]["content_sha256"]
    with pytest.raises(ValidationError, match="content collision"):
        ReferenceBenchmarkSpec.model_validate(payload)


def test_cli_writes_machine_and_human_reports(tmp_path: Path) -> None:
    spec = _spec(tmp_path, status="candidate", committed=False, evidence=False)
    path = tmp_path / "reference.json"
    path.write_text(
        json.dumps(spec.model_dump(mode="json"), indent=2), encoding="utf-8"
    )
    out = tmp_path / "report"

    exit_code = main(
        [
            "audit-reference",
            str(path),
            "--repo-root",
            str(tmp_path),
            "--out",
            str(out),
        ]
    )

    assert exit_code == 2
    assert (out / "reference_benchmark.json").is_file()
    assert "evidence_missing" in (out / "reference_benchmark.html").read_text(
        encoding="utf-8"
    )


def _spec(
    root: Path,
    *,
    status: str,
    committed: bool,
    evidence: bool,
) -> ReferenceBenchmarkSpec:
    splits = tuple(
        _split(root, partition, committed=committed)
        for partition in ("train", "validation", "public_test", "hidden_test")
    )
    tasks = tuple(_task(root, index, evidence=evidence) for index in range(12))
    split_digest = _contract_hash(splits[-1])
    if evidence:
        tasks = tuple(
            task.model_copy(update={
                "solvability_evidence": _solvability_evidence(
                    root, task.contract.task_id, task.contract, split_digest,
                )
            }) for task in tasks
        )
    learned = (
        tuple(
            _learned_evidence(root, family, split_digest)
            for family in ("diffusion", "transformer_bc")
        )
        if evidence
        else ()
    )
    return ReferenceBenchmarkSpec(
        benchmark_id="unit_reference",
        benchmark_version="1.0.0",
        status=status,  # type: ignore[arg-type]
        tasks=tasks,
        splits=splits,
        experimental_design=ExperimentalDesign(
            paired_seeds=True,
            minimum_episodes_per_condition=50,
            target_success_ci95_width=0.2,
            bootstrap_samples=1000,
            minimum_oracle_success_rate=0.8,
            required_learned_policy_families=2,
            required_controls=("oracle", "zero_action"),
            primary_metrics=("clean_success_rate", "failure_event_distribution"),
            rationale="Fifty paired episodes bound the prespecified success interval.",
        ),
        learned_policy_evidence=learned,
    )


def _task(root: Path, index: int, *, evidence: bool) -> ReferenceTask:
    task_id = f"task-{index:02d}"
    path = root / "tasks" / f"{task_id}.yaml"
    path.parent.mkdir(exist_ok=True)
    task_yaml = {
        "task_id": task_id,
        "engine": "maniskill",
        "robot": "panda",
        "scene": task_id,
        "description": f"Reference task {index}",
        "success": {
            "engine_env_ids": {"maniskill": "PickCube-v1"},
            "success_info_keys": ["success"],
            "obs_mode": "state_dict",
            "control_mode": "pd_ee_delta_pose",
            "max_steps": 100,
        },
        "randomization": {"seed": True},
        "failure_labels": ["missed_target", "timeout"],
    }
    path.write_text(yaml.safe_dump(task_yaml, sort_keys=False), encoding="utf-8")
    contract = TaskContract(
        task_id=task_id,
        task_version="1.0.0",
        engine_ids=("maniskill",),
        robot_id="panda",
        scene_id=task_id,
        horizon_steps=100,
        observation_modalities=("state_dict",),
        action_representation="pd_ee_delta_pose",
        success_predicate={
            "info_key": "success",
            "engine_env_id": "PickCube-v1",
        },
        assets=(
            AssetContract(
                asset_id=f"asset-{index}",
                asset_version="1.0.0",
                sha256=_digest(f"asset-{index}"),
                license_id="Apache-2.0",
                split="hidden_test",
            ),
        ),
        split_lineage=SplitLineageContract(
            split_id="hidden_test",
            partition="hidden_test",
            lineage_sha256=_digest(f"lineage-{index}"),
        ),
    )
    return ReferenceTask(
        contract=contract,
        task_spec=ArtifactReference(
            path=path.relative_to(root).as_posix(), sha256=_sha(path)
        ),
        mechanisms=(MECHANISMS[index] if index < len(MECHANISMS) else "grasp_place",),
        supported_stressors=("action_delay", "observation_gaussian_noise"),
        failure_capabilities=("info.success", "progress", "action_bounds"),
        asset_provenance_status="verified" if evidence else "pending",
        success_predicate_status="verified" if evidence else "pending",
    )


def _split(root: Path, partition: str, *, committed: bool) -> BenchmarkSplit:
    dimensions = []
    for dimension in DIMENSIONS:
        artifact = None
        item_count = 10
        content_hash = _digest(f"{partition}:{dimension}:pending")
        if committed:
            content = root / "splits" / partition / f"{dimension}.json"
            content.parent.mkdir(parents=True, exist_ok=True)
            if partition == "hidden_test" and dimension == "initial_states":
                _write_json(content, {
                    "format": "nyssa-protected-initial-states-v1",
                    "split_id": partition,
                    "task_seeds": {f"task-{i:02d}": list(range(50)) for i in range(12)},
                })
                item_count = 600
            elif dimension == "initial_states":
                offset = {"train": 10_000, "validation": 20_000, "public_test": 30_000}[partition]
                _write_json(content, {
                    "format": "nyssa-public-initial-states-v1",
                    "split_id": partition,
                    "task_seeds": {f"task-{i:02d}": list(range(offset, offset + 50)) for i in range(12)},
                })
                item_count = 600
            else:
                kind = "private" if partition == "hidden_test" else "public"
                if dimension in {"assets", "demonstrations"}:
                    item_count = 12
                items = [{"fixture_id": f"{partition}-{index}"} for index in range(item_count)]
                for index, item in enumerate(items):
                    if dimension == "assets":
                        item["sha256"] = _digest(item["fixture_id"])
                        if partition == "hidden_test":
                            item.update(asset_id=f"asset-{index}", asset_version="1.0.0",
                                        license_id="Apache-2.0", sha256=_digest(f"asset-{index}"))
                    if dimension == "demonstrations":
                        item.update(recording_sha256=_digest(partition), trajectory_group=f"traj_{index}")
                        if partition == "train":
                            item["task_id"] = f"task-{index:02d}"
                            item["episode_seed"] = 10_000
                _write_json(content, {
                    "format": f"nyssa-{kind}-split-inventory-v1",
                    "split_id": partition,
                    "dimension": dimension,
                    "items": items,
                })
            content_hash = _sha(content)
            if partition != "hidden_test":
                artifact = ArtifactReference(
                    path=content.relative_to(root).as_posix(), sha256=content_hash
                )
        dimensions.append(
            SplitDimensionCommitment(
                dimension=dimension,  # type: ignore[arg-type]
                content_sha256=content_hash,
                item_count=item_count,
                status="committed" if committed else "pending",
                public_artifact=artifact,
            )
        )
    order = ["train", "validation", "public_test", "hidden_test"]
    index = order.index(partition)
    return BenchmarkSplit(
        split_id=partition,
        partition=partition,  # type: ignore[arg-type]
        parent_split_ids=(order[index - 1],) if index else (),
        producer_id="owner",
        evaluator_id="independent-evaluator" if partition == "hidden_test" else "owner",
        protected=partition == "hidden_test",
        contents_published=False if partition == "hidden_test" else True,
        contamination_status="clean" if committed else "unknown",
        dimensions=tuple(dimensions),
    )


def _solvability_evidence(
    root: Path, task_id: str, contract: TaskContract, split_digest: str,
) -> ArtifactReference:
    path = root / "evidence" / f"{task_id}.json"
    identity = PolicyCheckpointIdentity(
        policy_name="planner-oracle",
        checkpoint_id="oracle",
        checkpoint_sha256=_digest("oracle"),
        preprocessing_sha256=_digest("oracle-preprocessing"),
    )
    zero = ZeroActionPolicy().metadata()
    zero_identity = PolicyCheckpointIdentity(
        policy_name=zero["policy_id"], checkpoint_id=zero["checkpoint_id"],
        checkpoint_sha256=zero["checkpoint_sha256"], preprocessing_sha256=zero["preprocessing_sha256"],
    )
    payload = {
        "format": "nyssa-reference-solvability-v1",
        "task_id": task_id,
        "task_contract_sha256": _contract_hash(contract),
        "oracle_policy_id": "planner-oracle",
        "episodes": 50,
        "success_rate": 1.0,
        "run_fingerprints": [
            _native_fingerprint(root, f"oracle-{task_id}", identity, [task_id], split_digest, oracle=True)
        ],
        "negative_controls": {"zero_action": [
            _native_fingerprint(root, f"zero-{task_id}", zero_identity, [task_id], split_digest, control="zero_action")
        ]},
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return ArtifactReference(path=path.relative_to(root).as_posix(), sha256=_sha(path))


def _learned_evidence(root: Path, family: str, split_digest: str, *, task_ids=None, action_dimension=7) -> ArtifactReference:
    routed = task_ids is not None
    task_ids = task_ids or [f"task-{index:02d}" for index in range(12)]
    name = f"{family}-{task_ids[0]}" if routed else family
    path = root / "evidence" / f"policy-{name}.json"
    dataset = TrainingDataContract(
        dataset_id="reference-training-demos", dataset_version="1.0.0",
        sha256=_digest("reference-training-demos"), split_ids=("train",), license_id="Apache-2.0",
    )
    policy = PolicyContract(
        policy_id=f"policy-{name}",
        policy_version="1.0.0",
        policy_family=family,
        checkpoint_id="checkpoint",
        checkpoint_sha256=_digest(f"checkpoint-{name}"),
        preprocessing_sha256=_digest(f"preprocess-{name}"),
        observation_modalities=("state_dict",),
        action_representation="pd_ee_delta_pose",
        action_dimension=action_dimension,
        action_lower_bounds=(-1.0,) * action_dimension,
        action_upper_bounds=(1.0,) * action_dimension,
        prediction_horizon=8,
        execution_horizon=4,
        state_semantics="resettable",
        deterministic_seeding=True,
        training_data=(dataset,),
    )
    identity = PolicyCheckpointIdentity(
        policy_name=policy.policy_id,
        checkpoint_id=policy.checkpoint_id,
        checkpoint_sha256=policy.checkpoint_sha256,
        preprocessing_sha256=policy.preprocessing_sha256,
    )
    provenance = path.with_name(f"training-{name}.json")
    _write_json(provenance, {
        "format": "nyssa-policy-training-provenance-v1",
        "policy_id": policy.policy_id, "checkpoint_sha256": policy.checkpoint_sha256,
        "preprocessing_sha256": policy.preprocessing_sha256,
        "training_data": [{
            **dataset.model_dump(mode="json"),
            "episode_seeds": [10_000], "asset_ids": ["training-asset"],
            "task_ids": task_ids,
            "demonstration_ids": [f"{_digest('train')}/traj_{int(task[-2:])}" for task in task_ids],
        }],
    })
    training_sha = hashlib.sha256(artifact_bytes(json.loads(provenance.read_bytes()))).hexdigest()
    payload = {
        "format": "nyssa-reference-learned-policy-v1",
        "policy_contract": policy.model_dump(mode="json"),
        "policy_id": policy.policy_id,
        "checkpoint_sha256": policy.checkpoint_sha256,
        "training_provenance": {"path": provenance.relative_to(root).as_posix(), "sha256": _sha(provenance)},
        "task_ids": task_ids,
        "run_fingerprints": [
            _native_fingerprint(root, f"run-{name}", identity, task_ids, split_digest,
                                learned=policy, training_sha=training_sha),
            _native_fingerprint(
                root, f"run-{name}-shifted", identity, task_ids, split_digest, shifted=True,
                learned=policy, training_sha=training_sha,
            ),
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return ArtifactReference(path=path.relative_to(root).as_posix(), sha256=_sha(path))


def _write_json(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


def _native_fingerprint(
    root, name, identity, task_ids, split_digest, *, shifted=False, control=None, oracle=False,
    learned=None, training_sha=None,
):
    path = root / name
    path.mkdir()
    dimension = learned.action_dimension if learned is not None else 7
    action_space = {"type": "box", "shape": [dimension], "low": [-1.0] * dimension, "high": [1.0] * dimension}
    delay = StressorSpec("action_delay", 0.4)
    if shifted:
        actions = [[0.2] * dimension, [0.4] * dimension, [0.6] * dimension]
        shifted_steps = [
            StepRecord({"action_space": action_space}, action, 0.0, index == 2, False,
                       {"success": index == 2, "action_before_stressors": actions[index]})
            for index, action in enumerate([[0.0] * dimension, [0.0] * dimension, actions[0]])
        ]
    episodes = [
        EpisodeResult(
            task_id=task_id, episode_index=seed, seed=seed, success=control is None,
            failure_label=None, metrics={}, replay_path=f"{task_id}-{seed}.mp4",
            steps=shifted_steps if shifted else [StepRecord(
                {"action_space": action_space},
                [0.0] * dimension, 0.0, True, False, {"success": control is None},
            )],
            failure_ledger=FailureEventLedger(
                task_id=task_id, episode_index=seed, episode_seed=seed, engine_name="maniskill",
            ).snapshot(),
            simulator_configuration={"robot_uid": "panda", "controller": "pd_ee_delta_pose",
                                     "horizon_steps": 100, "action_space": action_space},
            initial_observation_sha256=_digest(f"{task_id}:{seed}:initial"),
            simulator_seed=seed, simulator_seed_mapping=MANISKILL_SEED_MAPPING,
            stressor_context={
                "condition_id": "delay", "applications": [{"status": "applied", "stressor_id": "action_delay",
                    "requested": delay.to_dict(), "applied_parameters": {
                        "delay_steps": 2, "max_delay_steps": 5, "initial_action": "zeros",
                    }}],
            } if shifted else {},
        ) for task_id in task_ids for seed in range(50)
    ]
    track = {"diagnostic": False, "split_id": "hidden_test", "split_sha256": split_digest}
    if control is not None:
        track.update({
            "format": "nyssa-reference-control-run-v1", "control": control,
            "robot_uid": "panda", "horizon_steps": 100, "action_contract": {"controller": "pd_ee_delta_pose"},
            "policy": {"policy_id": identity.policy_name, "adapter_id": control,
                       "checkpoint_id": identity.checkpoint_id, "checkpoint_sha256": identity.checkpoint_sha256,
                       "preprocessing_sha256": identity.preprocessing_sha256},
        })
    if oracle or learned is not None:
        track.update({
            "format": "nyssa-reference-oracle-run-v1" if oracle else "nyssa-reference-learned-run-v1",
            "robot_uid": "panda", "horizon_steps": 100,
            "policy": {"policy_id": identity.policy_name, "checkpoint_id": identity.checkpoint_id,
                       "checkpoint_sha256": identity.checkpoint_sha256,
                       "preprocessing_sha256": identity.preprocessing_sha256},
            "action_contract": {"controller": "pd_ee_delta_pose", "shape": [dimension],
                                "low": [-1.0] * dimension, "high": [1.0] * dimension},
        })
    if learned is not None:
        track["training_provenance_sha256"] = training_sha
    (path / "run.yaml").write_text(yaml.safe_dump({
        "run_id": name, "engine_name": "maniskill", "policy_name": identity.policy_name,
        "policy_metadata": identity.to_dict(), "policy_track": track,
        **({"action_sequence": {"action_horizon": learned.prediction_horizon,
                                "execution_horizon": learned.execution_horizon}} if learned is not None else {}),
        "task_runtime_sha256": {task_id: TaskSpec.load(root / "tasks" / f"{task_id}.yaml").runtime_sha256
                                for task_id in task_ids},
        "stressor_config": StressorConfig("delay", (delay,)).to_dict() if shifted else None,
    }), encoding="utf-8")
    _write_json(path / "episodes.json", [episode.to_dict() for episode in episodes])
    _write_json(path / "dataset_manifest.json", {})
    validity = _valid_result()
    _write_json(path / "metrics.json", {
        "metric_vector": build_metric_vector({}, episodes),
        "public_claim_validation": {**validity["run_validity"], "checks": {"fixture": True}},
        "benchmark_validity": validity["benchmark_validity"],
    })
    digests = {item.name: _sha(item) for item in path.iterdir()}
    for episode in episodes:
        replay_bytes = f"{name}:{episode.replay_path}".encode()
        (path / episode.replay_path).write_bytes(replay_bytes)
        digests[episode.replay_path] = hashlib.sha256(replay_bytes).hexdigest()
    reference = RunArtifactReference(
        run_dir=name, run_id=name, artifact_binding="pinned",
        artifacts_sha256=digests,
    )
    fingerprint = root / f"{name}.json"
    _write_json(fingerprint, {
        "format": "nyssa-regression-run-fingerprint-v1",
        "policy_identity": identity.to_dict(), "policy_track": track,
        "run_reference": reference.to_dict(),
    })
    (root / "evidence").mkdir(exist_ok=True)
    return ArtifactReference(path=fingerprint.name, sha256=_sha(fingerprint)).model_dump()


def _valid_result() -> dict[str, Any]:
    audit_ids = (
        "shortcut_solvability",
        "train_evaluation_leakage",
        "language_observation_ablations",
        "statistical_precision",
        "paired_design",
        "rank_stability",
        "hidden_test_integrity",
    )
    audits = tuple(
        AuditResult(
            audit_id=audit_id,
            category="unit",
            status="passed",
            severity="blocking",
            inputs={"prespecified": True},
            evidence={"valid": True},
            remediation="No remediation required.",
            claim_impact="block",
            summary="Reference fixture passed.",
        )
        for audit_id in audit_ids
    )
    validity = BenchmarkValidityReport(
        benchmark_id="unit_reference",
        benchmark_version="1.0.0",
        claim_tier="public_simulation",
        spec_sha256="a" * 64,
        audits=audits,
        metadata={"required_audits": list(audit_ids)},
    ).to_dict()
    return {
        "run_validity": {
            "status": "validated",
            "public_claim": True,
            "failures": [],
        },
        "benchmark_validity": validity,
    }


def _contract_hash(contract: TaskContract | BenchmarkSplit) -> str:
    encoded = json.dumps(
        contract.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
