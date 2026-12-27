from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from nyssa_bench.core.episode import EpisodeResult
from nyssa_bench.core.task import TaskSpec
from nyssa_bench.engines.maniskill_clutter import (
    CLUTTER_HORIZON,
    CLUTTER_PREDICATE,
    clutter_joint_observations,
    clutter_success_predicate,
    verify_clutter_trace,
)
from nyssa_bench.engines.maniskill_peg import PEG_TASK, verify_peg_episode
from nyssa_bench.engines.maniskill_seeds import (
    MANISKILL_SEED_MAPPING,
    maniskill_simulator_seed,
    validate_maniskill_seed_schedule,
)
from nyssa_bench.nep import PolicyContract
from nyssa_bench.policies.identity import artifact_bytes
from nyssa_bench.reference_benchmark.controls import (
    NON_LEARNED_FAMILIES,
    REFERENCE_CONTROL_FORMAT,
    REFERENCE_LEARNED_FORMAT,
    REFERENCE_ORACLE_FORMAT,
    reference_control_policy,
    verify_reference_training,
)
from nyssa_bench.reference_benchmark.protected_starts import (
    audit_initial_state_partitions,
    load_protected_starts,
    protected_task_spec_digests,
    public_inventory_items,
    require_complete_protected_starts,
    require_paired_initial_observations,
    require_protected_episodes,
    reset_digests,
    verify_private_split_dimension,
)
from nyssa_bench.reference_benchmark.protocol import (
    ArtifactReference,
    ReferenceBenchmarkSpec,
    ReferenceTask,
)
from nyssa_bench.regression.evidence import (
    RunEvidence,
    load_pinned_run_fingerprint,
    native_failure_ledger_available,
    replay_evidence_available,
    require_unassisted_policy_actions,
    verify_run_horizons,
)
from nyssa_bench.regression.protocol import PolicyCheckpointIdentity
from nyssa_bench.stressors import StressorConfig
from nyssa_bench.stressors.evidence import validate_applied_shift
from nyssa_bench.validity import BenchmarkValidityReport
from nyssa_bench.validity.audits import audit_shortcut_solvability

REFERENCE_REPORT_FORMAT = "nyssa-reference-benchmark-report-v1"
REQUIRED_VALIDITY_AUDITS = {
    "shortcut_solvability",
    "train_evaluation_leakage",
    "language_observation_ablations",
    "statistical_precision",
    "paired_design",
    "rank_stability",
    "hidden_test_integrity",
}


def evaluate_reference_benchmark(
    spec: ReferenceBenchmarkSpec, *, root: str | Path, protected_starts: str | Path | None = None,
) -> dict[str, Any]:
    base = Path(root).resolve()
    checks = []
    starts = None
    oracle_starts: list[EpisodeResult] = []
    if spec.status == "release":
        if protected_starts is None:
            checks.append(_check("protected_initial_states", "missing",
                                 "private evaluator start schedule is required"))
        else:
            try:
                starts = load_protected_starts(spec, protected_starts)
                audit_initial_state_partitions(spec, base, starts)
            except OSError:
                starts = None
                checks.append(_check("protected_initial_states", "failed",
                                     "could not read the private evaluator schedule"))
            except ValueError as exc:
                starts = None
                checks.append(_check("protected_initial_states", "failed", str(exc)))
            else:
                checks.append(_check("protected_initial_states", "passed", None))
    for task in spec.tasks:
        checks.append(_task_check(task, base))
        checks.append(
            _check(
                f"task:{task.contract.task_id}:asset_provenance",
                "passed" if task.asset_provenance_status == "verified" else "missing",
                None
                if task.asset_provenance_status == "verified"
                else "asset identities, hashes, and licenses are not verified",
            )
        )
        checks.append(
            _check(
                f"task:{task.contract.task_id}:success_predicate",
                "passed" if task.success_predicate_status == "verified" else "missing",
                None
                if task.success_predicate_status == "verified"
                else "simulator success semantics are not execution-verified",
            )
        )
        checks.append(_solvability_check(task, spec, base, starts, oracle_starts))
    inventories: dict[str, dict[bool, set[bytes]]] = {}
    for split in spec.splits:
        for dimension in split.dimensions:
            check_id = f"split:{split.split_id}:{dimension.dimension}"
            if dimension.status == "pending":
                checks.append(_check(check_id, "missing", "commitment is pending"))
                continue
            if split.contamination_status == "unknown":
                checks.append(
                    _check(check_id, "missing", "contamination audit is pending")
                )
                continue
            if split.contamination_status == "contaminated":
                checks.append(_check(check_id, "failed", "split is contaminated"))
                continue
            if dimension.public_artifact is not None:
                if dimension.dimension == "initial_states":
                    error = _verify_reference(dimension.public_artifact, base)
                else:
                    error = None
                    try:
                        items = public_inventory_items(base, split.split_id, dimension)
                        _record_inventory(inventories, dimension.dimension, items, private=False)
                    except ValueError as exc:
                        error = str(exc)
                checks.append(
                    _check(
                        check_id,
                        "failed" if error else "passed",
                        error,
                        dimension.public_artifact,
                    )
                )
            else:
                if spec.status == "release":
                    if protected_starts is None:
                        checks.append(_check(check_id, "missing", "private evaluator inventory is required"))
                        continue
                    try:
                        if dimension.dimension == "initial_states":
                            if starts is None:
                                raise ValueError("private initial-state inventory did not pass its audit")
                        else:
                            items = verify_private_split_dimension(
                                Path(protected_starts), split.split_id, dimension, reference=spec,
                            )
                            _record_inventory(inventories, dimension.dimension, items, private=True)
                    except ValueError as exc:
                        checks.append(_check(check_id, "failed", str(exc)))
                        continue
                checks.append(
                    _check(
                        check_id,
                        "passed",
                        "private inventory verified" if spec.status == "release" else "protected content commitment only",
                        {
                            "content_sha256": dimension.content_sha256,
                            "item_count": dimension.item_count,
                        },
                    )
                )
    checks.extend(_learned_policy_checks(spec, base, starts, oracle_starts))
    statuses = Counter(check["status"] for check in checks)
    evidence_complete = statuses["failed"] == 0 and statuses["missing"] == 0
    return {
        "format": REFERENCE_REPORT_FORMAT,
        "benchmark_id": spec.benchmark_id,
        "benchmark_version": spec.benchmark_version,
        "spec_sha256": spec.sha256,
        "declared_status": spec.status,
        "status": (
            "release_ready"
            if spec.status == "release" and evidence_complete
            else "candidate_complete"
            if evidence_complete
            else "failed"
            if statuses["failed"]
            else "evidence_missing"
        ),
        "release_ready": spec.status == "release" and evidence_complete,
        "task_count": len(spec.tasks),
        "mechanism_coverage": sorted(
            {mechanism for task in spec.tasks for mechanism in task.mechanisms}
        ),
        "oracle_control_policy_ids": _oracle_policy_ids(spec, base),
        "checks": checks,
        "status_counts": {
            status: statuses.get(status, 0)
            for status in ("passed", "failed", "missing", "not_applicable")
        },
        "claim_boundary": (
            "A candidate manifest or passing structural check is not validated "
            "reference-benchmark evidence. Release readiness requires protected "
            "commitments, oracle result packs, and distinct learned policy tracks."
        ),
    }


def _record_inventory(
    inventories: dict[str, dict[bool, set[bytes]]], name: str, items: set[bytes], *, private: bool,
) -> None:
    seen = inventories.setdefault(name, {True: set(), False: set()})
    if seen[not private] & items:
        raise ValueError("protected inventory overlaps a public partition")
    if not private and name == "demonstrations" and seen[False] & items:
        raise ValueError("public partitions share a demonstration")
    seen[private].update(items)


def _task_check(task: ReferenceTask, root: Path) -> dict[str, Any]:
    check_id = f"task:{task.contract.task_id}:contract"
    error = _verify_reference(task.task_spec, root)
    if error:
        return _check(check_id, "failed", error, task.task_spec)
    path = _resolve(root, task.task_spec.path)
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(payload, Mapping):
            raise ValueError("task YAML must contain a mapping")
        runtime = TaskSpec.from_dict(dict(payload), source_path=path)
        contract = task.contract
        expected_engine = (
            contract.engine_ids[0] if len(contract.engine_ids) == 1 else None
        )
        observed_horizon = runtime.success.get("max_steps")
        observed_modality = runtime.success.get("obs_mode")
        if runtime.task_id != contract.task_id:
            raise ValueError("TaskSpec and TaskContract IDs differ")
        if expected_engine is not None and runtime.engine != expected_engine:
            raise ValueError("TaskSpec and TaskContract engines differ")
        if runtime.robot != contract.robot_id or runtime.scene != contract.scene_id:
            raise ValueError("TaskSpec and TaskContract robot or scene differ")
        if observed_horizon != contract.horizon_steps:
            raise ValueError("TaskSpec and TaskContract horizons differ")
        if observed_modality not in contract.observation_modalities:
            raise ValueError(
                "TaskSpec observation mode is not declared by its contract"
            )
        if runtime.success.get("control_mode") != contract.action_representation:
            raise ValueError("TaskSpec and TaskContract action representations differ")
        if not runtime.success.get("engine_env_ids"):
            raise ValueError("reference TaskSpec lacks an explicit simulator mapping")
        env_ids = runtime.success["engine_env_ids"]
        if not isinstance(env_ids, Mapping) or env_ids.get(runtime.engine) != (
            contract.success_predicate.get("engine_env_id")
        ):
            raise ValueError("TaskSpec and TaskContract simulator mappings differ")
        if (
            runtime.task_id == "maniskill_pick_clutter_ycb"
            or env_ids.get(runtime.engine) == "PickClutterYCB-v1"
            or CLUTTER_PREDICATE in (runtime.success.get("predicate"), contract.success_predicate.get("predicate"))
        ) and (
            runtime.success.get("predicate") != CLUTTER_PREDICATE
            or contract.success_predicate != clutter_success_predicate()
            or contract.success_predicate.get("terminate_on_success") is not False
        ):
            raise ValueError("PickClutterYCB requires the reference placement predicate")
        if not runtime.failure_labels:
            raise ValueError("reference TaskSpec lacks failure labels")
    except (OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        return _check(check_id, "failed", str(exc), task.task_spec)
    return _check(
        check_id,
        "passed",
        None,
        {
            "task_spec": task.task_spec.model_dump(mode="json"),
            "task_contract_sha256": _contract_sha256(task),
        },
    )


def _solvability_check(
    task: ReferenceTask, spec: ReferenceBenchmarkSpec, root: Path,
    protected_starts: dict[str, frozenset[int]] | None,
    oracle_starts: list[EpisodeResult],
) -> dict[str, Any]:
    check_id = f"task:{task.contract.task_id}:solvability"
    reference = task.solvability_evidence
    if reference is None:
        return _check(check_id, "missing", "oracle solvability evidence is absent")
    error = _verify_reference(reference, root)
    if error:
        return _check(check_id, "failed", error, reference)
    try:
        payload = _load_json(_resolve(root, reference.path))
        if payload.get("format") != "nyssa-reference-solvability-v1":
            raise ValueError("unsupported solvability evidence format")
        if payload.get("task_id") != task.contract.task_id:
            raise ValueError("solvability evidence task identity differs")
        if payload.get("task_contract_sha256") != _contract_sha256(task):
            raise ValueError("solvability evidence uses a different task contract")
        if not isinstance(payload.get("oracle_policy_id"), str) or not payload.get(
            "oracle_policy_id"
        ):
            raise ValueError("solvability evidence lacks an oracle identity")
        episodes = _positive_int(payload.get("episodes"))
        success_rate = _rate(payload.get("success_rate"))
        if (
            episodes is None
            or episodes < spec.experimental_design.minimum_episodes_per_condition
        ):
            raise ValueError("solvability evidence is underpowered")
        if (
            success_rate is None
            or success_rate < spec.experimental_design.minimum_oracle_success_rate
        ):
            raise ValueError(
                "oracle did not meet the prespecified solvability threshold"
            )
        if spec.status == "release" or "run_fingerprints" in payload:
            runs = _load_reference_runs(payload, spec, root, (task,), protected_starts)
            rows = [episode for run in runs for episode in run.episodes]
            policy_id = payload["oracle_policy_id"]
            if any(
                run.metadata.get("logical_policy_id", run.metadata.get("policy_name")) != policy_id
                for run in runs
            ):
                raise ValueError("live oracle policy differs from solvability evidence")
            if any(run.metadata.get("stressor_config") for run in runs):
                raise ValueError("oracle solvability requires clean runs")
            if episodes != len(rows) or not math.isclose(
                success_rate, sum(ep.success for ep in rows) / len(rows),
                rel_tol=0.0, abs_tol=1e-9,
            ):
                raise ValueError("reported oracle outcomes differ from pinned episodes")
            if protected_starts is not None:
                oracle_observations = reset_digests(rows)
                baselines = _audit_negative_controls(payload, task, spec, root, protected_starts, oracle_observations)
                if baselines:
                    shortcut = audit_shortcut_solvability({"baselines": baselines})
                    evidence = {**reference.model_dump(mode="json"), "shortcut_solvability": shortcut.to_dict()}
                    if shortcut.status != "passed":
                        return _check(check_id, "failed", "negative controls exceed the shortcut threshold", evidence)
                    oracle_starts.extend(rows)
                    return _check(check_id, "passed", None, evidence)
                oracle_starts.extend(rows)
        else:
            _validated_result(payload)
    except (OSError, TypeError, ValueError) as exc:
        return _check(check_id, "failed", str(exc), reference)
    return _check(check_id, "passed", None, reference)


def _learned_policy_checks(
    spec: ReferenceBenchmarkSpec, root: Path,
    protected_starts: dict[str, frozenset[int]] | None,
    oracle_starts: list[EpisodeResult],
) -> list[dict[str, Any]]:
    required = spec.experimental_design.required_learned_policy_families
    if not spec.learned_policy_evidence:
        return [
            _check(
                "learned_policy_families",
                "missing",
                f"requires {required} distinct learned policy families",
            )
        ]
    families = set()
    evidence = []
    errors = []
    common_clean: dict[tuple[str, int], str] | None = None
    oracle_observations = reset_digests(oracle_starts)
    common_shift: str | None = None
    for reference in spec.learned_policy_evidence:
        error = _verify_reference(reference, root)
        if error:
            errors.append(error)
            continue
        try:
            payload = _load_json(_resolve(root, reference.path))
            if payload.get("format") == "nyssa-reference-task-routed-policy-v1":
                family, runs = _load_task_routed_reference_policy(payload, spec, root, protected_starts)
                if protected_starts is not None:
                    common_clean, common_shift = _compare_learned_conditions(
                        runs, common_clean, common_shift, oracle_observations,
                    )
                families.add(family)
                evidence.append(reference.model_dump(mode="json"))
                continue
            if payload.get("format") != "nyssa-reference-learned-policy-v1":
                raise ValueError("unsupported learned-policy evidence format")
            contract_data = payload.get("policy_contract")
            if not isinstance(contract_data, Mapping):
                raise ValueError("learned evidence lacks a policy contract")
            contract = PolicyContract.model_validate(contract_data)
            if contract.policy_family in NON_LEARNED_FAMILIES:
                raise ValueError(
                    "control policy cannot satisfy learned-policy coverage"
                )
            if (
                payload.get("policy_id") != contract.policy_id
                or payload.get("checkpoint_sha256") != contract.checkpoint_sha256
            ):
                raise ValueError(
                    "learned result and policy checkpoint identities differ"
                )
            task_ids = payload.get("task_ids")
            expected_tasks = {task.contract.task_id for task in spec.tasks}
            if (
                not isinstance(task_ids, list)
                or len(task_ids) != len(expected_tasks)
                or not all(isinstance(task_id, str) for task_id in task_ids)
                or set(task_ids) != expected_tasks
            ):
                raise ValueError("learned-policy evidence does not cover every task")
            if spec.status == "release" or "run_fingerprints" in payload:
                training_sha256 = _audit_learned_training(payload, contract, spec, root, protected_starts)
                runs = _load_reference_runs(
                    payload, spec, root, spec.tasks, protected_starts,
                    expected_policy=PolicyCheckpointIdentity(
                        policy_name=contract.policy_id,
                        checkpoint_id=contract.checkpoint_id,
                        checkpoint_sha256=contract.checkpoint_sha256,
                        preprocessing_sha256=contract.preprocessing_sha256,
                    ),
                )
                _verify_learned_bindings(runs, contract, training_sha256)
                if protected_starts is not None:
                    common_clean, common_shift = _compare_learned_conditions(
                        runs, common_clean, common_shift, oracle_observations,
                    )
            else:
                _validated_result(payload)
            families.add(contract.policy_family)
            evidence.append(reference.model_dump(mode="json"))
        except (OSError, TypeError, ValueError) as exc:
            errors.append(str(exc))
    if errors:
        return [
            _check("learned_policy_families", "failed", "; ".join(errors), evidence)
        ]
    if len(families) < required:
        return [
            _check(
                "learned_policy_families",
                "missing",
                f"found {len(families)} of {required} distinct families",
                evidence,
            )
        ]
    return [_check("learned_policy_families", "passed", None, evidence)]


def _compare_learned_conditions(
    runs: list[RunEvidence], common_clean: dict[tuple[str, int], str] | None,
    common_shift: str | None, oracle_observations: dict[tuple[str, int], str],
) -> tuple[dict[tuple[str, int], str], str]:
    clean = reset_digests(
        episode for run in runs if not run.metadata.get("stressor_config") for episode in run.episodes
    )
    shifts = {_json_sha256(run.metadata["stressor_config"]) for run in runs if run.metadata.get("stressor_config")}
    if len(shifts) != 1:
        raise ValueError("learned reference tasks use different shifted conditions")
    shift, = shifts
    if common_clean is not None:
        if shift != common_shift:
            raise ValueError("learned policy families use different shifted conditions")
        if common_clean != clean:
            raise ValueError("learned policy families have different initial observations or reset settings")
    if any(clean.get(key) != digest for key, digest in oracle_observations.items()):
        raise ValueError("learned and oracle runs have different initial observations or reset settings")
    return clean, shift


def _load_task_routed_reference_policy(
    payload: Mapping[str, Any], spec: ReferenceBenchmarkSpec, root: Path,
    protected_starts: dict[str, frozenset[int]] | None,
) -> tuple[str, list[RunEvidence]]:
    tasks = {task.contract.task_id: task for task in spec.tasks}
    entries = payload.get("tasks")
    if not isinstance(entries, Mapping) or entries.keys() != tasks.keys():
        raise ValueError("task-routed learned evidence must cover every reference task")
    family = payload.get("policy_family")
    if not isinstance(family, str) or not family.strip() or family in NON_LEARNED_FAMILIES:
        raise ValueError("task-routed evidence requires a learned policy family")
    runs = []
    for task_id, task in tasks.items():
        item = entries[task_id]
        if not isinstance(item, Mapping):
            raise ValueError("task-routed learned evidence requires one contract and result per task")
        contract = PolicyContract.model_validate(item.get("policy_contract"))
        if contract.policy_family != family or not contract.training_data:
            raise ValueError("task-routed learned contract differs from its declared family or lacks training data")
        if contract.action_representation != task.contract.action_representation:
            raise ValueError("task-routed learned controller differs from its reference task")
        training_sha256 = _audit_learned_training(item, contract, spec, root, protected_starts)
        task_runs = _load_reference_runs(
            item, spec, root, (task,), protected_starts,
            expected_policy=PolicyCheckpointIdentity(
                policy_name=contract.policy_id, checkpoint_id=contract.checkpoint_id,
                checkpoint_sha256=contract.checkpoint_sha256, preprocessing_sha256=contract.preprocessing_sha256,
            ),
        )
        _verify_learned_bindings(task_runs, contract, training_sha256)
        runs.extend(task_runs)
    return family, runs


def _verify_learned_bindings(runs: list[RunEvidence], contract: PolicyContract, training_sha256: str) -> None:
    """Enforce the same launch-time contract for shared and task-specific checkpoints."""
    expected_space = {"shape": [contract.action_dimension], "low": list(contract.action_lower_bounds),
                      "high": list(contract.action_upper_bounds)}
    for run in runs:
        track = run.metadata["policy_track"]
        if track.get("format") != REFERENCE_LEARNED_FORMAT:
            raise ValueError("learned evidence requires protected learned runs")
        if track.get("training_provenance_sha256") != training_sha256:
            raise ValueError("training provenance differs from the evaluated run")
        verify_run_horizons(run.metadata.get("action_sequence"), contract)
        for episode in run.episodes:
            live = episode.simulator_configuration or {}
            space = live.get("action_space") or {}
            if live.get("controller") != contract.action_representation or any(
                space.get(key) != value for key, value in expected_space.items()
            ):
                raise ValueError("learned action space differs from the policy contract")


def _audit_negative_controls(
    payload: Mapping[str, Any], task: ReferenceTask, spec: ReferenceBenchmarkSpec, root: Path,
    protected_starts: dict[str, frozenset[int]], oracle_observations: dict[tuple[str, int], str],
) -> list[dict[str, Any]]:
    required = set(spec.experimental_design.required_controls) - {"oracle"}
    if not required:
        return []
    controls = payload.get("negative_controls")
    if not isinstance(controls, Mapping) or set(controls) != required:
        raise ValueError("reference solvability lacks the declared negative controls")
    baselines = []
    for control, fingerprints in sorted(controls.items()):
        policy = reference_control_policy(control)
        identity = policy.metadata()
        expected = PolicyCheckpointIdentity(
            policy_name=identity["policy_id"], checkpoint_id=identity["checkpoint_id"],
            checkpoint_sha256=identity["checkpoint_sha256"],
            preprocessing_sha256=identity["preprocessing_sha256"],
        )
        runs = _load_reference_runs(
            {"run_fingerprints": fingerprints}, spec, root, (task,), protected_starts,
            expected_policy=expected, require_shift=False, reference_control=control,
        )
        if any(run.metadata.get("stressor_config") for run in runs):
            raise ValueError("reference negative controls require clean runs")
        episodes = [episode for run in runs for episode in run.episodes]
        if reset_digests(episodes) != oracle_observations:
            raise ValueError("reference negative control starts differ from the oracle")
        for episode in episodes:
            policy.reset(task=task.contract, seed=episode.seed)
            for step in episode.steps:
                if step.info.get("action_source", "policy") != "policy":
                    raise ValueError("reference negative control contains an intervened action")
                observed = np.asarray(step.action, dtype=float)
                proposed = np.asarray(policy.act(step.observation), dtype=float)
                if observed.shape != proposed.shape or not np.allclose(observed, proposed, rtol=0, atol=1e-6):
                    raise ValueError("reference negative control actions differ from the declared policy")
        for run in runs:
            require_unassisted_policy_actions(run)
        if not episodes:
            raise ValueError("reference negative control lacks episodes")
        baselines.append({
            "policy_id": control, "kind": "trivial", "episodes": len(episodes),
            "success_rate": sum(ep.success for ep in episodes) / len(episodes),
        })
    return baselines


def _audit_learned_training(
    payload: Mapping[str, Any], contract: PolicyContract, spec: ReferenceBenchmarkSpec, root: Path,
    protected_starts: dict[str, frozenset[int]] | None,
) -> str:
    if not isinstance(payload.get("training_provenance"), Mapping):
        raise ValueError("protected learned evidence requires pinned training provenance")
    reference = ArtifactReference.model_validate(payload["training_provenance"])
    error = _verify_reference(reference, root)
    if error:
        raise ValueError(f"training provenance could not be verified: {error}")
    training = _load_json(_resolve(root, reference.path))
    verify_reference_training(spec, contract, training, protected_starts, root=root)
    return hashlib.sha256(artifact_bytes(training)).hexdigest()


def _verify_clutter_episode(episode: EpisodeResult) -> None:
    if len(episode.steps) != CLUTTER_HORIZON:
        raise ValueError("PickClutterYCB requires the full 150-step horizon")
    for step in episode.steps:
        obs = step.observation
        if not isinstance(obs, dict) or set(obs) != {"raw", "action_space"}:
            raise ValueError("unexpected PickClutterYCB policy observation")
        space = obs["action_space"]
        if (
            not isinstance(space, dict) or set(space) - {"type", "shape", "low", "high", "dtype"}
            or space.get("type") != "box" or space.get("shape") != [7]
            or space.get("low") != [-1.0] * 7 or space.get("high") != [1.0] * 7
            or space.get("dtype", "float32") != "float32"
        ):
            raise ValueError("unexpected PickClutterYCB action metadata")
        clutter_joint_observations(obs["raw"], frames=1)
    rows = [step.info.get("success_evidence") for step in episode.steps]
    verify_clutter_trace(rows)
    if episode.success is not rows[-1]["success"]:
        raise ValueError("PickClutterYCB outcome differs from final placement evidence")
    if any(step.info.get("success") is not row["success"] for step, row in zip(episode.steps, rows, strict=True)):
        raise ValueError("PickClutterYCB step verdict differs from placement evidence")


def _load_reference_runs(
    payload: Mapping[str, Any],
    spec: ReferenceBenchmarkSpec,
    root: Path,
    tasks: tuple[ReferenceTask, ...],
    protected_starts: dict[str, frozenset[int]] | None,
    *,
    expected_policy: PolicyCheckpointIdentity | None = None,
    require_shift: bool = True,
    reference_control: str | None = None,
) -> list[RunEvidence]:
    references = payload.get("run_fingerprints")
    if not isinstance(references, list) or not references:
        raise ValueError("reference release evidence requires pinned run fingerprints")
    tasks_by_id = {task.contract.task_id: task for task in tasks}
    task_digests = protected_task_spec_digests(spec, root, tasks_by_id) if spec.status == "release" else None
    split_digests = {
        split.split_id: _json_sha256(split.model_dump(mode="json"))
        for split in spec.splits
        if split.partition == "hidden_test" and split.protected
    }
    runs = []
    run_ids = set()
    replay_paths = set()
    starts: dict[str, dict[str, set[int]]] = {
        lane: {task_id: set() for task_id in tasks_by_id} for lane in ("clean", "shifted")
    }
    shifted_conditions = set()
    maniskill_starts = set()
    for record in references:
        reference = ArtifactReference.model_validate(record)
        error = _verify_reference(reference, root)
        if error:
            raise ValueError(error)
        path = _resolve(root, reference.path)
        fingerprint = _load_json(path)
        run = load_pinned_run_fingerprint(
            fingerprint, fingerprint_dir=path.parent, evidence_root=root,
            expected_policy=expected_policy,
        )
        if protected_starts is not None:
            require_protected_episodes(run.episodes, protected_starts)
        if run.metadata["run_id"] in run_ids:
            raise ValueError("reference evidence repeats a run")
        run_ids.add(run.metadata["run_id"])
        _validated_result({
            "run_validity": run.summary.get("public_claim_validation"),
            "benchmark_validity": run.summary.get("benchmark_validity"),
        }, spec=spec)
        track = run.metadata.get("policy_track")
        if not isinstance(track, Mapping) or track.get("diagnostic") is not False:
            raise ValueError("reference evidence requires a protected evaluation run")
        if track.get("format") == REFERENCE_CONTROL_FORMAT and (
            reference_control is None or track.get("control") != reference_control
        ):
            raise ValueError("reference control binding differs from its evaluation role")
        binding_format = track.get("format")
        if reference_control is not None:
            if binding_format != REFERENCE_CONTROL_FORMAT:
                raise ValueError("reference negative control lacks its launch binding")
            control_metadata = reference_control_policy(reference_control).metadata()
            if track.get("policy") != {key: control_metadata[key] for key in (
                "adapter_id", "policy_id", "checkpoint_id", "checkpoint_sha256", "preprocessing_sha256",
            )}:
                raise ValueError("reference control binding differs from its pinned policy identity")
        elif expected_policy is None and binding_format != REFERENCE_ORACLE_FORMAT:
            raise ValueError("reference solvability requires a protected oracle binding")
        if binding_format in {REFERENCE_ORACLE_FORMAT, REFERENCE_LEARNED_FORMAT}:
            if binding_format == REFERENCE_ORACLE_FORMAT:
                if expected_policy is not None or run.metadata.get("stressor_config"):
                    raise ValueError("reference oracle binding requires a clean oracle result")
            elif expected_policy is None or not require_shift:
                raise ValueError("reference learned binding differs from its evaluation role")
            identity = PolicyCheckpointIdentity.from_dict(fingerprint["policy_identity"])
            if binding_format == REFERENCE_ORACLE_FORMAT and identity.policy_name in {
                "zero_action", "random", "random_sanity",
            }:
                raise ValueError("reference oracle cannot use a negative control")
            if track.get("policy") != {
                "policy_id": identity.policy_name,
                "checkpoint_id": identity.checkpoint_id,
                "checkpoint_sha256": identity.checkpoint_sha256,
                "preprocessing_sha256": identity.preprocessing_sha256,
            }:
                raise ValueError("reference binding differs from its pinned policy identity")
            require_unassisted_policy_actions(run)
        if task_digests is not None:
            expected_digests = {ep.task_id: task_digests[ep.task_id] for ep in run.episodes if ep.task_id in task_digests}
            if run.metadata.get("task_runtime_sha256") != expected_digests:
                raise ValueError("run task definitions differ from the committed reference")
        shift = run.metadata.get("stressor_config")
        lane = "shifted" if shift else "clean"
        if shift:
            if not isinstance(shift, Mapping):
                raise ValueError("invalid shifted condition in reference run")
            shifted_conditions.add(_json_sha256(shift))
        for episode in run.episodes:
            task = tasks_by_id.get(episode.task_id)
            if task is None:
                raise ValueError("run contains a task outside the reference evidence")
            contract = task.contract
            split_id = contract.split_lineage.split_id
            if (
                split_id not in split_digests
                or track.get("split_id") != split_id
                or track.get("split_sha256") != split_digests[split_id]
            ):
                raise ValueError("run split differs from the protected reference split")
            if run.metadata.get("engine_name") not in contract.engine_ids:
                raise ValueError("run simulator differs from the reference task")
            if run.metadata["engine_name"] == "maniskill":
                if (
                    episode.simulator_seed_mapping != MANISKILL_SEED_MAPPING
                    or episode.simulator_seed != maniskill_simulator_seed(episode.seed)
                ):
                    raise ValueError("reference episode lacks consistent live ManiSkill seed evidence")
                maniskill_starts.add(episode.seed)
            live = episode.simulator_configuration or {}
            if live.get("robot_uid") != contract.robot_id or live.get("controller") != contract.action_representation:
                raise ValueError("live robot or controller differs from the reference task")
            if binding_format == REFERENCE_CONTROL_FORMAT and (
                track.get("robot_uid") != contract.robot_id or track.get("horizon_steps") != contract.horizon_steps
                or track.get("action_contract") != {"controller": contract.action_representation}
            ):
                raise ValueError("reference control binding differs from its task contract")
            if binding_format in {REFERENCE_ORACLE_FORMAT, REFERENCE_LEARNED_FORMAT}:
                space = live.get("action_space") or {}
                if (
                    track.get("robot_uid") != contract.robot_id
                    or track.get("horizon_steps") != contract.horizon_steps
                    or track.get("action_contract") != {
                        "controller": contract.action_representation,
                        "shape": space.get("shape"),
                        "low": space.get("low"),
                        "high": space.get("high"),
                    }
                    or any(space.get(key) is None for key in ("shape", "low", "high"))
                ):
                    raise ValueError("reference binding differs from its live action contract")
            if (
                type(live.get("horizon_steps")) is not int
                or live["horizon_steps"] != contract.horizon_steps
                or not episode.steps
                or len(episode.steps) > contract.horizon_steps
            ):
                raise ValueError("reference evidence has an invalid episode horizon")
            if episode.steps[-1].info.get("success") is not episode.success:
                raise ValueError("reference episode outcome differs from its final step verdict")
            if (
                contract.success_predicate.get("score_at") == "final_step"
                and contract.success_predicate.get("terminate_on_success") is False
                and len(episode.steps) != contract.horizon_steps
            ):
                raise ValueError("final-step reference scoring requires the full task horizon")
            if contract.success_predicate.get("predicate") == CLUTTER_PREDICATE:
                _verify_clutter_episode(episode)
            if not native_failure_ledger_available(episode) or not replay_evidence_available(run, episode):
                raise ValueError("reference episode lacks a native failure ledger or pinned replay")
            replay_path = (run.root / episode.replay_path).resolve()
            if replay_path in replay_paths:
                raise ValueError("reference evidence reuses a replay file across episodes")
            replay_paths.add(replay_path)
            applications = episode.stressor_context.get("applications", [])
            if lane == "shifted" and (
                episode.stressor_context.get("condition_id") != shift.get("condition_id")
                or not isinstance(applications, list)
                or not applications
                or any(not isinstance(app, Mapping) or app.get("status") != "applied" for app in applications)
            ):
                raise ValueError("shifted reference episode lacks applied stressor evidence")
            if lane == "shifted":
                declared = shift.get("stressors")
                if not isinstance(declared, list) or not declared or any(
                    not isinstance(entry, Mapping)
                    or entry.get("stressor_id") not in task.supported_stressors
                    for entry in declared
                ):
                    raise ValueError("shifted reference run uses a stressor outside the task contract")
                if [entry.get("stressor_id") for entry in applications] != [
                    entry["stressor_id"] for entry in declared
                ]:
                    raise ValueError("shifted reference episode stressors differ from its run configuration")
            if lane == "clean" and applications:
                raise ValueError("clean reference episode contains stressor applications")
            if episode.task_id == PEG_TASK:
                verify_peg_episode(
                    episode,
                    observation_noise=any(app["stressor_id"] == "observation_gaussian_noise" for app in applications),
                )
            task_seeds = starts[lane][episode.task_id]
            if episode.seed in task_seeds:
                raise ValueError("reference evidence repeats an episode seed for a task")
            task_seeds.add(episode.seed)
        if shift and spec.status == "release":
            validate_applied_shift(run.episodes, StressorConfig.from_dict(dict(shift)))
        runs.append(run)
    validate_maniskill_seed_schedule(sorted(maniskill_starts), redact_seeds=spec.status == "release")
    if any(len(seeds) < spec.experimental_design.minimum_episodes_per_condition
           for seeds in starts["clean"].values()):
        raise ValueError("pinned result packs are below the per-task episode minimum")
    if protected_starts is not None:
        require_complete_protected_starts(starts["clean"], protected_starts, tasks_by_id)
    if expected_policy is not None and require_shift and (
        len(shifted_conditions) != 1 or starts["clean"] != starts["shifted"]
    ):
        raise ValueError("learned reference runs require one shifted condition paired with clean starts")
    if expected_policy is not None and require_shift and protected_starts is not None:
        require_paired_initial_observations(
            (ep for run in runs if not run.metadata.get("stressor_config") for ep in run.episodes),
            (ep for run in runs if run.metadata.get("stressor_config") for ep in run.episodes),
        )
    return runs


def _oracle_policy_ids(spec: ReferenceBenchmarkSpec, root: Path) -> list[str]:
    policy_ids = set()
    for task in spec.tasks:
        reference = task.solvability_evidence
        if reference is None or _verify_reference(reference, root):
            continue
        try:
            payload = _load_json(_resolve(root, reference.path))
        except (OSError, ValueError):
            continue
        policy_id = payload.get("oracle_policy_id")
        if isinstance(policy_id, str) and policy_id.strip():
            policy_ids.add(policy_id)
    return sorted(policy_ids)


def _validated_result(
    payload: Mapping[str, Any], *, spec: ReferenceBenchmarkSpec | None = None,
) -> None:
    run = payload.get("run_validity")
    benchmark = payload.get("benchmark_validity")
    if not (
        isinstance(run, Mapping)
        and run.get("status") == "validated"
        and run.get("public_claim") is True
        and run.get("failures") == []
    ):
        raise ValueError("result did not pass RunValidity")
    if not isinstance(benchmark, Mapping):
        raise ValueError("result lacks BenchmarkValidity")
    report = BenchmarkValidityReport.from_dict(benchmark)
    if spec is not None and (
        (report.benchmark_id, report.benchmark_version) != (spec.benchmark_id, spec.benchmark_version)
        or not isinstance(run.get("checks"), Mapping)
        or not run["checks"]
        or not all(result is True for result in run["checks"].values())
    ):
        raise ValueError("native validity evidence does not qualify this reference benchmark")
    if not report.claim_ready:
        raise ValueError("result did not pass BenchmarkValidity")
    passed = {audit.audit_id for audit in report.audits if audit.status == "passed"}
    missing = sorted(REQUIRED_VALIDITY_AUDITS - passed)
    if missing:
        raise ValueError(
            "BenchmarkValidity lacks required passing audits: " + ", ".join(missing)
        )


def _verify_reference(reference: ArtifactReference, root: Path) -> str | None:
    try:
        path = _resolve(root, reference.path)
        if _sha256_file(path) != reference.sha256:
            return "artifact SHA-256 mismatch"
    except (OSError, ValueError) as exc:
        return f"artifact is unavailable: {exc}"
    return None


def _resolve(root: Path, value: str) -> Path:
    path = (root / value).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"reference path escapes root: {value}") from exc
    return path


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
        )
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid JSON evidence: {path}") from exc
    if not isinstance(value, Mapping):
        raise ValueError("JSON evidence must contain an object")
    return dict(value)


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant is forbidden: {value}")


def _contract_sha256(task: ReferenceTask) -> str:
    return _json_sha256(task.contract.model_dump(mode="json"))


def _json_sha256(data: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _positive_int(value: Any) -> int | None:
    return (
        value
        if isinstance(value, int) and not isinstance(value, bool) and value > 0
        else None
    )


def _rate(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if 0.0 <= result <= 1.0 else None


def _check(
    check_id: str,
    status: str,
    reason: str | None,
    evidence: Any = None,
) -> dict[str, Any]:
    if hasattr(evidence, "model_dump"):
        evidence = evidence.model_dump(mode="json")
    return {
        "check_id": check_id,
        "status": status,
        "reason": reason,
        "evidence": evidence,
    }
