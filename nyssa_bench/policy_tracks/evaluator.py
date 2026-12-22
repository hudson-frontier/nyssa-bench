from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from nyssa_bench.core.episode import EpisodeResult
from nyssa_bench.engines.maniskill_seeds import (
    MANISKILL_SEED_MAPPING,
    MANISKILL_SEED_SPACE,
    maniskill_simulator_seed,
    validate_maniskill_seed_schedule,
)
from nyssa_bench.policy_tracks.binding import policy_identity, track_context
from nyssa_bench.policy_tracks.protocol import (
    ComputeContract,
    PolicyTrack,
    PolicyTrackRegistry,
)
from nyssa_bench.reference_benchmark import (
    ArtifactReference,
    evaluate_reference_benchmark,
    load_reference_benchmark,
)
from nyssa_bench.reference_benchmark.protected_starts import (
    load_protected_starts,
    partition_protected_starts,
    require_complete_protected_starts,
    require_paired_initial_observations,
    require_protected_episodes,
)
from nyssa_bench.regression.evidence import (
    RunEvidence,
    benchmark_validity_available,
    load_pinned_run_fingerprint,
    native_failure_ledger_available,
    replay_evidence_available,
    run_validity_available,
)
from nyssa_bench.regression.protocol import PolicyCheckpointIdentity
from nyssa_bench.stressors import StressorConfig
from nyssa_bench.stressors.builtin import ActionDelayStressor


POLICY_TRACK_REPORT_FORMAT = "nyssa-policy-track-report-v1"


def evaluate_policy_tracks(
    registry: PolicyTrackRegistry, *, root: str | Path, protected_starts: str | Path | None = None,
) -> dict[str, Any]:
    base = Path(root).resolve()
    starts: dict[str, frozenset[int]] = {}
    checks = [_reference_check(registry, base, protected_starts, starts)]
    track_reports = []
    for track in registry.tracks:
        report = _evaluate_track(
            track, base, minimum_episodes_per_task=registry.minimum_episodes_per_task,
            protected_starts=starts or None,
        )
        track_reports.append(report)
        checks.extend(report["checks"])
    statuses = Counter(check["status"] for check in checks)
    learned = [
        report
        for report in track_reports
        if report["role"] in {"learned", "vla"} and report["validated"]
    ]
    families = {report["policy_family"] for report in learned}
    oracle = any(
        report["role"] == "oracle_control" and report["validated"]
        for report in track_reports
    )
    release_ready = bool(
        registry.status == "release"
        and statuses["failed"] == 0
        and statuses["missing"] == 0
        and oracle
        and len(families) >= registry.required_learned_policy_families
    )
    return {
        "format": POLICY_TRACK_REPORT_FORMAT,
        "registry_id": registry.registry_id,
        "registry_version": registry.registry_version,
        "registry_sha256": registry.sha256,
        "declared_status": registry.status,
        "status": (
            "release_ready"
            if release_ready
            else "failed"
            if statuses["failed"]
            else "evidence_missing"
        ),
        "release_ready": release_ready,
        "validated_oracle": oracle,
        "validated_learned_policy_families": sorted(families),
        "tracks": track_reports,
        "checks": checks,
        "status_counts": {
            status: statuses.get(status, 0)
            for status in ("passed", "failed", "missing", "not_applicable")
        },
        "claim_boundary": (
            "Adapter or conformance availability is not a validated policy track. "
            "Promotion requires checkpoint-bound training provenance and paired, "
            "replay-backed clean and shifted result packs."
        ),
    }


def _reference_check(
    registry: PolicyTrackRegistry, root: Path,
    protected_starts: str | Path | None = None,
    verified_starts: dict[str, frozenset[int]] | None = None,
) -> dict[str, Any]:
    reference = registry.reference_benchmark
    error = _verify(reference, root)
    if error:
        return _check("reference_benchmark", "failed", error, reference)
    try:
        spec = load_reference_benchmark(_resolve(root, reference.path))
        if spec.status != "release":
            return _check(
                "reference_benchmark",
                "missing",
                "reference benchmark is still a candidate",
                reference,
            )
        if not set(registry.benchmark_task_subset) <= {
            task.contract.task_id for task in spec.tasks
        }:
            raise ValueError("policy task subset is outside the reference benchmark")
        split_ids = {track.evaluation_split_id for track in registry.tracks}
        split_hashes = {track.evaluation_split_sha256 for track in registry.tracks}
        split = next((item for item in spec.splits if item.split_id in split_ids), None)
        if split is None or len(split_ids) != 1 or len(split_hashes) != 1:
            raise ValueError("policy evaluation split is not uniquely defined")
        observed_hash = _model_sha256(split.model_dump(mode="json"))
        if split_hashes != {observed_hash}:
            raise ValueError("policy evaluation split hash differs from the benchmark")
        if split.partition != "hidden_test" or not split.protected:
            raise ValueError("policy release requires the protected hidden-test split")
        design = spec.experimental_design
        if registry.minimum_episodes_per_task < design.minimum_episodes_per_condition:
            raise ValueError("policy episode minimum falls below the reference design")
        if (
            registry.required_learned_policy_families
            < design.required_learned_policy_families
        ):
            raise ValueError("policy family minimum falls below the reference design")
        reference_report = evaluate_reference_benchmark(
            spec, root=root, protected_starts=protected_starts,
        )
        if not reference_report["release_ready"]:
            if reference_report["status_counts"]["failed"]:
                raise ValueError("pinned reference benchmark failed its evidence audit")
            return _check(
                "reference_benchmark", "missing",
                "pinned reference benchmark evidence is incomplete", reference,
            )
        if protected_starts is not None and verified_starts is not None:
            try:
                verified_starts.update(load_protected_starts(spec, protected_starts))
            except OSError:
                raise ValueError("could not read the private evaluator schedule") from None
    except (OSError, TypeError, ValueError) as exc:
        return _check("reference_benchmark", "failed", str(exc), reference)
    return _check("reference_benchmark", "passed", None, reference)


def _evaluate_track(
    track: PolicyTrack, root: Path, *, minimum_episodes_per_task: int,
    protected_starts: dict[str, frozenset[int]] | None = None,
) -> dict[str, Any]:
    prefix = f"track:{track.track_id}"
    checks = [
        _artifact_check(f"{prefix}:setup", track.setup_document, root),
        _identity_artifact_check(
            f"{prefix}:checkpoint",
            track.checkpoint_artifact,
            track.contract.checkpoint_sha256,
            root,
        ),
        _identity_artifact_check(
            f"{prefix}:preprocessing",
            track.preprocessing_artifact,
            track.contract.preprocessing_sha256,
            root,
        ),
    ]
    if track.role in {"learned", "vla"}:
        checks.append(_training_check(track, root))
    else:
        checks.append(
            _check(
                f"{prefix}:training_provenance",
                "not_applicable",
                "control track has no learned training phase",
            )
        )
    checks.append(_conformance_check(track, root))
    checks.append(_result_check(
        track, root, minimum_episodes_per_task, protected_starts=protected_starts,
    ))
    validated = bool(
        track.status == "validated"
        and all(item["status"] in {"passed", "not_applicable"} for item in checks)
    )
    if not track.required_for_release and track.status == "integration_only":
        for check in checks:
            if check["status"] == "missing":
                check["status"] = "not_applicable"
                check["reason"] = "optional candidate track is not release-blocking"
    return {
        "track_id": track.track_id,
        "role": track.role,
        "declared_status": track.status,
        "required_for_release": track.required_for_release,
        "policy_id": track.contract.policy_id,
        "policy_family": track.contract.policy_family,
        "validated": validated,
        "checks": checks,
    }


def _artifact_check(
    check_id: str, reference: ArtifactReference | None, root: Path
) -> dict[str, Any]:
    if reference is None:
        return _check(check_id, "missing", "artifact reference is absent")
    error = _verify(reference, root)
    return _check(check_id, "failed" if error else "passed", error, reference)


def _identity_artifact_check(
    check_id: str,
    reference: ArtifactReference | None,
    expected_sha256: str,
    root: Path,
) -> dict[str, Any]:
    result = _artifact_check(check_id, reference, root)
    if result["status"] != "passed" or reference is None:
        return result
    if reference.sha256 != expected_sha256:
        return _check(
            check_id,
            "failed",
            "artifact hash differs from the NEP policy contract",
            reference,
        )
    return result


def _training_check(track: PolicyTrack, root: Path) -> dict[str, Any]:
    check_id = f"track:{track.track_id}:training_provenance"
    reference = track.training_provenance
    if reference is None:
        return _check(check_id, "missing", "training provenance is absent")
    error = _verify(reference, root)
    if error:
        return _check(check_id, "failed", error, reference)
    try:
        payload = _load_json(_resolve(root, reference.path))
        if payload.get("format") != "nyssa-policy-training-provenance-v1":
            raise ValueError("unsupported training provenance format")
        if (
            payload.get("policy_id") != track.contract.policy_id
            or payload.get("checkpoint_sha256") != track.contract.checkpoint_sha256
            or payload.get("preprocessing_sha256")
            != track.contract.preprocessing_sha256
        ):
            raise ValueError("training and policy contract identities differ")
        sources = payload.get("training_data")
        if not isinstance(sources, list) or not sources:
            raise ValueError("training provenance lacks source datasets")
        declared = {
            (item.dataset_id, item.dataset_version, item.sha256): set(item.split_ids)
            for item in track.contract.training_data
        }
        observed = {}
        training_episode_seeds = set()
        training_assets = set()
        for source in sources:
            if not isinstance(source, Mapping):
                raise ValueError("training source must be a mapping")
            key = (
                source.get("dataset_id"),
                source.get("dataset_version"),
                source.get("sha256"),
            )
            split_ids = _string_set(source.get("split_ids"), "training split IDs")
            observed[key] = split_ids
            training_episode_seeds.update(
                _integer_set(source.get("episode_seeds"), "training episode seeds")
            )
            training_assets.update(
                _string_set(source.get("asset_ids"), "training asset IDs")
            )
            _string_set(source.get("task_ids"), "training task IDs")
            _string_set(source.get("demonstration_ids"), "training demonstration IDs")
        if any(
            track.evaluation_split_id in split_ids for split_ids in observed.values()
        ):
            raise ValueError("evaluation split occurs in training provenance")
        if training_assets.intersection(track.evaluation_asset_ids):
            raise ValueError("training and evaluation assets overlap")
        if observed != declared:
            raise ValueError("training sources differ from the NEP policy contract")
        action_transform = payload.get("action_transform")
        if not (
            isinstance(action_transform, Mapping)
            and action_transform.get("representation")
            == track.contract.action_representation
            and action_transform.get("lower_bounds")
            == list(track.contract.action_lower_bounds)
            and action_transform.get("upper_bounds")
            == list(track.contract.action_upper_bounds)
        ):
            raise ValueError("training provenance lacks an action transform")
        temporal = payload.get("temporal_context")
        if not (
            isinstance(temporal, Mapping)
            and temporal.get("prediction_horizon") == track.contract.prediction_horizon
            and temporal.get("execution_horizon") == track.contract.execution_horizon
        ):
            raise ValueError(
                "training temporal context differs from the policy contract"
            )
        if not isinstance(payload.get("compute"), Mapping):
            raise ValueError("training compute provenance is absent")
        ComputeContract.model_validate(payload["compute"])
        payload["_training_episode_seeds"] = sorted(training_episode_seeds)
    except (OSError, TypeError, ValueError) as exc:
        return _check(check_id, "failed", str(exc), reference)
    return _check(
        check_id,
        "passed",
        None,
        {
            "reference": reference.model_dump(mode="json"),
            "training_episode_seeds": payload["_training_episode_seeds"],
        },
    )


def _conformance_check(track: PolicyTrack, root: Path) -> dict[str, Any]:
    check_id = f"track:{track.track_id}:conformance"
    if not track.conformance_reports:
        return _check(check_id, "missing", "per-task conformance reports are absent")
    task_ids = set()
    errors = []
    for reference in track.conformance_reports:
        error = _verify(reference, root)
        if error:
            errors.append(error)
            continue
        try:
            payload = _load_json(_resolve(root, reference.path))
            if not (
                payload.get("format") == "nyssa-policy-conformance-report-v1"
                and payload.get("status") == "conformant"
                and payload.get("conformant") is True
                and payload.get("smoke", {}).get("status") == "passed"
                and payload.get("policy_contract")
                == track.contract.model_dump(mode="json")
            ):
                raise ValueError("policy conformance report did not pass its contract")
            binding = payload.get("policy_track")
            if binding is not None and binding != track_context(track, diagnostic=True):
                raise ValueError("policy conformance report belongs to a different track or split")
            if payload.get("task_id") in task_ids:
                raise ValueError("duplicate policy conformance report for a task")
            task_ids.add(payload.get("task_id"))
        except (OSError, TypeError, ValueError) as exc:
            errors.append(str(exc))
    if task_ids != set(track.evaluation_task_ids):
        errors.append("conformance reports do not cover every evaluation task")
    return _check(
        check_id,
        "failed" if errors else "passed",
        "; ".join(errors) if errors else None,
        [item.model_dump(mode="json") for item in track.conformance_reports],
    )


def _result_check(
    track: PolicyTrack, root: Path, minimum_episodes_per_task: int, *,
    protected_starts: dict[str, frozenset[int]] | None = None,
) -> dict[str, Any]:
    check_id = f"track:{track.track_id}:paired_results"
    if not track.clean_run_fingerprints or not track.shifted_run_fingerprints:
        return _check(check_id, "missing", "paired clean and shifted runs are absent")
    try:
        clean = [
            _load_run(reference, track, root)
            for reference in track.clean_run_fingerprints
        ]
        shifted = [
            _load_run(reference, track, root)
            for reference in track.shifted_run_fingerprints
        ]
        if protected_starts is not None:
            for run in (*clean, *shifted):
                require_protected_episodes(run.episodes, protected_starts)
            observed: dict[str, set[int]] = {}
            for run in clean:
                for episode in run.episodes:
                    observed.setdefault(episode.task_id, set()).add(episode.seed)
            require_complete_protected_starts(
                observed, protected_starts, track.evaluation_task_ids,
            )
        clean_by_seed = {_run_seed(run): run for run in clean}
        shifted_by_seed = {_run_seed(run): run for run in shifted}
        if len(clean_by_seed) != len(clean) or len(shifted_by_seed) != len(shifted):
            raise ValueError("paired results contain duplicate runs for a seed")
        expected = set(track.evaluation_seeds)
        if set(clean_by_seed) != expected or set(shifted_by_seed) != expected:
            raise ValueError("run seeds do not match the prespecified evaluation seeds")
        training_seeds = _training_episode_seeds(track, root)
        if protected_starts is not None:
            for seed in track.evaluation_seeds:
                expected_starts = partition_protected_starts(
                    protected_starts, track.evaluation_task_ids, track.evaluation_seeds,
                    seed, minimum_episodes_per_task,
                )
                observed_starts = {
                    task_id: tuple(
                        episode.seed for episode in clean_by_seed[seed].episodes
                        if episode.task_id == task_id
                    )
                    for task_id in track.evaluation_task_ids
                }
                if observed_starts != expected_starts:
                    raise ValueError("policy run differs from its committed protected start block")
                require_paired_initial_observations(
                    clean_by_seed[seed].episodes, shifted_by_seed[seed].episodes,
                )
        clean_start_keys = [
            (episode.task_id, episode.seed) for run in clean for episode in run.episodes
        ]
        if len(set(clean_start_keys)) != len(clean_start_keys):
            raise ValueError("paired results repeat a task start across the evaluation schedule")
        maniskill_runs = [run for run in (*clean, *shifted) if _is_maniskill_run(run)]
        if maniskill_runs:
            validate_maniskill_seed_schedule(
                (episode.seed for run in maniskill_runs for episode in run.episodes),
                training_episode_seeds=training_seeds,
                redact_seeds=True,
            )
        for seed in sorted(expected):
            _validate_track_context(clean_by_seed[seed], track, diagnostic=False)
            _validate_track_context(shifted_by_seed[seed], track, diagnostic=False)
            _validate_run_pair(
                clean_by_seed[seed],
                shifted_by_seed[seed],
                track,
                training_seeds,
                minimum_episodes_per_task,
            )
    except (OSError, TypeError, ValueError) as exc:
        return _check(check_id, "failed", str(exc))
    return _check(
        check_id,
        "passed",
        None,
        {
            "clean": [
                item.model_dump(mode="json") for item in track.clean_run_fingerprints
            ],
            "shifted": [
                item.model_dump(mode="json") for item in track.shifted_run_fingerprints
            ],
        },
    )


def _load_run(
    fingerprint: ArtifactReference, track: PolicyTrack, root: Path
) -> RunEvidence:
    error = _verify(fingerprint, root)
    if error:
        raise ValueError(error)
    path = _resolve(root, fingerprint.path)
    return load_pinned_run_fingerprint(
        _load_json(path),
        fingerprint_dir=path.parent,
        evidence_root=root,
        expected_policy=PolicyCheckpointIdentity(
            policy_name=track.contract.policy_id,
            checkpoint_id=track.contract.checkpoint_id,
            checkpoint_sha256=track.contract.checkpoint_sha256,
            preprocessing_sha256=track.contract.preprocessing_sha256,
        ),
    )


def audit_diagnostic_pair(
    track: PolicyTrack, *, clean_path: str | Path, shifted_path: str | Path,
    conformance_path: str | Path,
) -> dict[str, Any]:
    def load_fingerprint(path: str | Path) -> RunEvidence:
        file = Path(path).resolve()
        reference = ArtifactReference(path=file.name, sha256=_sha256_file(file))
        return _load_run(reference, track, file.parent)

    if track.role in {"learned", "vla"}:
        raise ValueError("the diagnostic pair audit currently supports control tracks only")
    clean = load_fingerprint(clean_path)
    shifted = load_fingerprint(shifted_path)
    for run in (clean, shifted):
        _validate_track_context(run, track, diagnostic=True)
        if not run.metadata.get("policy_identity_artifacts"):
            raise ValueError("diagnostic run must carry its checkpoint and preprocessing artifacts")
        if run.summary.get("public_claim") is not False:
            raise ValueError("diagnostic run must be explicitly ineligible for public claims")
    if _run_seed(clean) != _run_seed(shifted):
        raise ValueError("diagnostic runs do not share a run seed")
    task_ids = tuple(clean.metadata.get("task_ids", ()))
    if len(task_ids) != 1 or task_ids[0] not in track.evaluation_task_ids:
        raise ValueError("diagnostic pair must use one task declared by its track")
    conformance = _load_json(Path(conformance_path))
    if (
        conformance.get("format") != "nyssa-policy-conformance-report-v1"
        or conformance.get("conformant") is not True
        or (conformance.get("smoke") or {}).get("status") != "passed"
        or conformance.get("task_id") != task_ids[0]
        or conformance.get("engine") != clean.metadata.get("engine_name")
        or conformance.get("policy_track") != track_context(track, diagnostic=True)
        or conformance.get("policy_contract") != track.contract.model_dump(mode="json")
    ):
        raise ValueError("conformance does not match the diagnostic track and task")
    diagnostic_track = track.model_copy(update={"evaluation_task_ids": task_ids})
    if len(clean.episodes) != 1 or len(shifted.episodes) != 1:
        raise ValueError("the PickCube diagnostic requires one clean and one shifted episode")
    _validate_run_pair(clean, shifted, diagnostic_track, set(), 1, diagnostic=True)
    return {
        "format": "nyssa-policy-track-diagnostic-v1",
        "status": "diagnostic_passed", "release_ready": False,
        "track_id": track.track_id, "task_ids": list(task_ids), "seed": _run_seed(clean),
        "policy": policy_identity(track),
        "split_id": track.evaluation_split_id, "split_sha256": track.evaluation_split_sha256,
        "stressor_config": track.stressor_config,
        "evidence_sha256": {
            "clean": _sha256_file(Path(clean_path)), "shifted": _sha256_file(Path(shifted_path)),
            "conformance": _sha256_file(Path(conformance_path)),
        },
        "clean_episodes": len(clean.episodes), "shifted_episodes": len(shifted.episodes),
    }


def _validate_track_context(run: RunEvidence, track: PolicyTrack, *, diagnostic: bool) -> None:
    if run.metadata.get("policy_track") != track_context(track, diagnostic=diagnostic):
        raise ValueError("run track, diagnostic flag, split or policy identity differs from the registry")
    if _run_seed(run) not in track.evaluation_seeds:
        raise ValueError("run seed is outside the policy track")
    metadata = run.metadata.get("policy_metadata")
    if not isinstance(metadata, Mapping) or any(
        metadata.get(key) != value for key, value in policy_identity(track).items()
    ):
        raise ValueError("loaded adapter or policy identity differs from the registry")
    expected_shape = [track.contract.action_dimension]
    for episode in run.episodes:
        configuration = episode.simulator_configuration or {}
        if configuration.get("controller") != track.contract.action_representation:
            raise ValueError("live simulator controller differs from the policy track")
        space = configuration.get("action_space") or {}
        if (space.get("shape") != expected_shape
            or space.get("low") != list(track.contract.action_lower_bounds)
            or space.get("high") != list(track.contract.action_upper_bounds)):
            raise ValueError("live simulator action space differs from the policy track")


def _validate_run_pair(
    clean: RunEvidence,
    shifted: RunEvidence,
    track: PolicyTrack,
    training_episode_seeds: set[int],
    minimum_episodes_per_task: int,
    *,
    diagnostic: bool = False,
) -> None:
    maniskill = _is_maniskill_run(clean)
    if maniskill != _is_maniskill_run(shifted):
        raise ValueError("clean and shifted runs disagree on the simulator seed protocol")
    if maniskill:
        validate_maniskill_seed_schedule(
            (episode.seed for run in (clean, shifted) for episode in run.episodes),
            training_episode_seeds=training_episode_seeds,
            redact_seeds=not diagnostic,
        )
    for run in (clean, shifted):
        if not diagnostic and (not run_validity_available(run) or not benchmark_validity_available(run)):
            raise ValueError(
                "policy run did not pass RunValidity and BenchmarkValidity"
            )
        if {episode.task_id for episode in run.episodes} != set(
            track.evaluation_task_ids
        ):
            raise ValueError("policy run task coverage differs from its track")
        if diagnostic and not _is_maniskill_run(run):
            raise ValueError("the PickCube diagnostic requires live ManiSkill evidence")
        if any(episode.seed in training_episode_seeds for episode in run.episodes):
            raise ValueError("training episode seed leaked into evaluation")
        if maniskill:
            for episode in run.episodes:
                if episode.simulator_seed is None and episode.simulator_seed_mapping is None:
                    if 0 <= episode.seed < MANISKILL_SEED_SPACE:
                        continue  # Old result packs passed this value directly to ManiSkill.
                elif (
                    episode.simulator_seed_mapping == MANISKILL_SEED_MAPPING
                    and episode.simulator_seed == maniskill_simulator_seed(episode.seed)
                ):
                    continue
                raise ValueError("ManiSkill episode has missing or inconsistent simulator seed evidence")
        if not all(
            native_failure_ledger_available(episode) for episode in run.episodes
        ):
            raise ValueError("policy run lacks temporal failure ledgers")
        if not all(replay_evidence_available(run, episode) for episode in run.episodes):
            raise ValueError("policy run lacks content-pinned replay evidence")
        task_seeds: dict[str, set[int]] = {}
        for episode in run.episodes:
            seeds = task_seeds.setdefault(episode.task_id, set())
            if episode.seed in seeds:
                raise ValueError("policy run repeats an episode seed for the same task")
            seeds.add(episode.seed)
        if any(
            len(task_seeds[task_id]) < minimum_episodes_per_task
            for task_id in track.evaluation_task_ids
        ):
            raise ValueError("policy run is below the per-task episode requirement")
        _validate_success_uncertainty(run)
    clean_keys = {
        (episode.task_id, episode.seed, episode.episode_index)
        for episode in clean.episodes
    }
    shifted_keys = {
        (episode.task_id, episode.seed, episode.episode_index)
        for episode in shifted.episodes
    }
    if clean_keys != shifted_keys:
        raise ValueError("clean and shifted episode keys are not completely paired")
    if diagnostic or clean.metadata.get("policy_track"):
        clean_configuration = {
            (ep.task_id, ep.seed, ep.episode_index): (ep.simulator_configuration, ep.simulator_seed)
            for ep in clean.episodes
        }
        if any(
            clean_configuration[(ep.task_id, ep.seed, ep.episode_index)]
            != (ep.simulator_configuration, ep.simulator_seed)
            for ep in shifted.episodes
        ):
            raise ValueError("paired simulator configurations or seeds differ")
    if clean.metadata.get("stressor_config"):
        raise ValueError("clean policy run unexpectedly contains stressors")
    stressor = shifted.metadata.get("stressor_config")
    if not isinstance(stressor, Mapping) or stressor.get("condition_id") != (
        track.stressor_condition_id
    ):
        raise ValueError("shifted run does not match the track stressor condition")
    if track.stressor_config is None:
        raise ValueError("track must declare shift parameters to audit paired results")
    config = StressorConfig.from_dict(track.stressor_config)
    if StressorConfig.from_dict(dict(stressor)).to_dict() != config.to_dict():
        raise ValueError("shifted run parameters differ from the declared track shift")
    if any(episode.stressor_context.get("applications") for episode in clean.episodes):
        raise ValueError("clean policy episodes unexpectedly contain stressor applications")
    _validate_applied_shift(shifted, config)


def _validate_applied_shift(run: RunEvidence, config: StressorConfig) -> None:
    specs = [spec.to_dict() for spec in config.stressors]
    delay = None
    if len(specs) == 1 and config.stressors[0].stressor_id == "action_delay":
        delay = ActionDelayStressor().resolve_parameters(config.stressors[0])
    elif any(spec.stressor_id == "action_delay" for spec in config.stressors):
        raise ValueError("policy track delay audit requires action_delay as the only shift")
    replayed = False
    for episode in run.episodes:
        context = episode.stressor_context
        applications = context.get("applications", [])
        if (
            context.get("condition_id") != config.condition_id
            or not isinstance(applications, list)
            or len(applications) != len(specs)
            or any(
                not isinstance(app, Mapping)
                or app.get("status") != "applied"
                or app.get("stressor_id") != spec["stressor_id"]
                or app.get("requested") != spec
                for app, spec in zip(applications, specs)
            )
        ):
            raise ValueError(f"episode {episode.task_id}/{episode.episode_index} lacks matching applied shift evidence")
        if delay is not None:
            if applications[0].get("applied_parameters") != delay:
                raise ValueError("episode reports different applied action delay parameters")
            replayed |= _validate_delay_trace(episode, delay["delay_steps"])
    if delay is not None and not replayed:
        raise ValueError("shifted run contains no distinguishable delayed command after warm-up")


def _validate_delay_trace(episode: EpisodeResult, delay_steps: int) -> bool:
    replayed = False
    proposed = []
    for index, step in enumerate(episode.steps):
        before = _numeric_action(step.info.get("action_before_stressors"))
        executed = _numeric_action(step.action)
        proposed.append(before)
        expected = np.zeros_like(before) if index < delay_steps else proposed[index - delay_steps]
        if before.shape != executed.shape or not np.array_equal(executed, expected):
            raise ValueError(
                f"executed action does not match the declared {delay_steps}-step delay "
                f"for {episode.task_id}/{episode.episode_index} at step {index}"
            )
        if index >= delay_steps and not np.array_equal(executed, before):
            replayed = True
    if not proposed:
        raise ValueError(f"episode {episode.task_id}/{episode.episode_index} lacks an action delay trace")
    return replayed


def _numeric_action(value: Any) -> np.ndarray:
    action = np.asarray(value)
    if not action.size or action.dtype.kind not in "iuf" or not np.isfinite(action).all():
        raise ValueError("action delay trace must contain finite numeric actions")
    return action


def _is_maniskill_run(run: RunEvidence) -> bool:
    return run.metadata.get("engine_name") == "maniskill"


def _validate_success_uncertainty(run: RunEvidence) -> None:
    values = run.metric_vector.get("values")
    if not isinstance(values, Mapping):
        raise ValueError("policy run lacks metric-vector values")
    available = [
        values.get("clean_success_rate"),
        values.get("shifted_success_rate"),
    ]
    measurements = [
        value
        for value in available
        if isinstance(value, Mapping) and value.get("status") == "available"
    ]
    if len(measurements) != 1:
        raise ValueError(
            "run must expose exactly one clean or shifted success estimate"
        )
    interval = measurements[0].get("ci95")
    if not (
        isinstance(interval, list)
        and len(interval) == 2
        and all(isinstance(value, (int, float)) for value in interval)
    ):
        raise ValueError("policy success estimate lacks a confidence interval")


def _training_episode_seeds(track: PolicyTrack, root: Path) -> set[int]:
    if track.training_provenance is None:
        return set()
    error = _verify(track.training_provenance, root)
    if error:
        raise ValueError(error)
    payload = _load_json(_resolve(root, track.training_provenance.path))
    seeds = set()
    for source in payload.get("training_data", []):
        if isinstance(source, Mapping):
            seeds.update(_integer_set(source.get("episode_seeds"), "training seeds"))
    return seeds


def preflight_protected_training_seeds(
    track: PolicyTrack, root: Path, starts: Mapping[str, Sequence[int]], *, engine: str,
) -> None:
    """Reject known training overlap before evaluating an evaluator-owned block."""
    if track.role not in {"learned", "vla"}:
        return
    if track.training_provenance is None:
        raise ValueError("protected learned runs require pinned training provenance")
    result = _training_check(track, root)
    if result["status"] != "passed":
        raise ValueError("protected learned runs require valid training provenance")
    training = result["evidence"]["training_episode_seeds"]
    proposed = {seed for seeds in starts.values() for seed in seeds}
    try:
        if engine == "maniskill":
            validate_maniskill_seed_schedule(proposed, training_episode_seeds=training)
        elif proposed.intersection(training):
            raise ValueError("overlap")
    except ValueError:
        raise ValueError("protected start block overlaps the training seed inventory") from None


def _run_seed(run: RunEvidence) -> int:
    value = run.metadata.get("seed")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("run metadata lacks a valid run seed")
    return value


def _verify(reference: ArtifactReference, root: Path) -> str | None:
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
        raise ValueError(f"policy track path escapes root: {value}") from exc
    return path


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
        )
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid policy-track JSON: {path}") from exc
    if not isinstance(value, Mapping):
        raise ValueError("policy-track artifact must contain a JSON object")
    return dict(value)


def _string_set(value: Any, label: str) -> set[str]:
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(item, str) and item.strip() for item in value)
    ):
        raise ValueError(f"{label} must be a non-empty string list")
    if len(value) != len(set(value)):
        raise ValueError(f"{label} must be unique")
    return set(value)


def _integer_set(value: Any, label: str) -> set[int]:
    if not isinstance(value, list) or not all(
        isinstance(item, int) and not isinstance(item, bool) and item >= 0
        for item in value
    ):
        raise ValueError(f"{label} must be a non-negative integer list")
    if len(value) != len(set(value)):
        raise ValueError(f"{label} must be unique")
    return set(value)


def _check(
    check_id: str, status: str, reason: str | None, evidence: Any = None
) -> dict[str, Any]:
    if hasattr(evidence, "model_dump"):
        evidence = evidence.model_dump(mode="json")
    if isinstance(evidence, tuple):
        evidence = [
            item.model_dump(mode="json") if hasattr(item, "model_dump") else item
            for item in evidence
        ]
    return {
        "check_id": check_id,
        "status": status,
        "reason": reason,
        "evidence": evidence,
    }


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _model_sha256(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant is forbidden: {value}")
