"""Estimate a policy-track run budget from pinned, paired development episodes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from dataclasses import replace
from pathlib import Path

from nyssa_bench.engines.maniskill_seeds import (
    maniskill_simulator_seed,
    validate_maniskill_seed_schedule,
)
from nyssa_bench.metrics.success import _wilson_ci
from nyssa_bench.policies.identity import file_digest
from nyssa_bench.policy_tracks.artifacts import load_policy_track_registry
from nyssa_bench.reference_benchmark import load_reference_benchmark
from nyssa_bench.reference_benchmark.protected_starts import (
    initial_observation_digests,
    protected_start_requirements,
)
from nyssa_bench.regression.evidence import (
    load_pinned_run_fingerprint,
    native_failure_ledger_available,
    replay_evidence_available,
    require_unassisted_policy_actions,
)
from nyssa_bench.stressors import StressorConfig
from nyssa_bench.stressors.evidence import validate_applied_shift


def _cost(run):
    seconds = run.metadata.get("wall_time_seconds")
    if type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("pilot requires positive finite wall time")
    # Only charge bytes for files whose content was verified by the fingerprint.
    size = sum((run.root / name).stat().st_size for name in run.artifacts_sha256)
    return {"seconds_per_episode": seconds / len(run.episodes), "pinned_bytes_per_episode": size / len(run.episodes)}


def _outcomes(before, after):
    if len(before) < 2 or len(before) != len(after):
        raise ValueError("need at least two paired starts")
    differences = [int(b) - int(a) for a, b in zip(before, after, strict=True)]
    return {
        "pairs": len(before),
        "clean_successes": sum(before),
        "shifted_successes": sum(after),
        "clean_ci95": _wilson_ci(sum(before), len(before)),
        "shifted_ci95": _wilson_ci(sum(after), len(after)),
        "lost": differences.count(-1),
        "gained": differences.count(1),
        "paired_difference": statistics.mean(differences),
        "paired_sample_variance": statistics.variance(differences),
    }


def _start_evidence(episodes):
    """Bind each episode key to its initial observation and the actual reset configuration."""
    starts = initial_observation_digests(episodes)
    return {
        (ep.task_id, ep.seed): (
            starts[ep.task_id, ep.seed], ep.episode_index, ep.simulator_seed, ep.simulator_configuration,
        )
        for ep in episodes
    }


def _pair(root, entry, track, task):
    if not isinstance(entry, dict) or set(entry) != {"clean", "shifted", "pilot_family"} or not all(
        isinstance(value, str) and value.strip() for value in entry.values()
    ):
        raise ValueError("expected two fingerprint paths and a pilot family")
    runs, pins = [], {}
    identity = None
    for lane in ("clean", "shifted"):
        path = (root / entry[lane]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("pilot fingerprint escapes evidence root")
        data = path.read_bytes()
        payload = json.loads(data)
        pins[lane] = hashlib.sha256(data).hexdigest()
        if runs and payload["policy_identity"] != identity:
            raise ValueError("pilot policy identity differs across conditions")
        identity = payload["policy_identity"]
        run = load_pinned_run_fingerprint(payload, fingerprint_dir=path.parent, evidence_root=root)
        require_unassisted_policy_actions(run)
        if run.metadata.get("policy_track") or run.metadata.get("engine_name") != "maniskill":
            raise ValueError("only unbound ManiSkill development runs are accepted")
        if run.metadata.get("policy_metadata", {}).get("policy_family") != entry["pilot_family"]:
            raise ValueError("run family differs from the declared pilot family")
        if track.role != "oracle_control" and entry["pilot_family"] != track.contract.policy_family:
            raise ValueError("pilot family differs from the registry")
        if not run.episodes or {episode.task_id for episode in run.episodes} != {task}:
            raise ValueError("each pilot fingerprint must contain only its declared task")
        if any(not native_failure_ledger_available(ep) or not replay_evidence_available(run, ep)
               for ep in run.episodes):
            raise ValueError("pilot lacks native ledgers or pinned replays")
        validate_maniskill_seed_schedule(ep.seed for ep in run.episodes)
        if any(not ep.simulator_configuration or ep.simulator_seed != maniskill_simulator_seed(ep.seed)
               for ep in run.episodes):
            raise ValueError("pilot lacks simulator evidence")
        if any(not ep.steps or ep.steps[-1].info.get("success") is not ep.success for ep in run.episodes):
            raise ValueError("pilot result differs from final step")
        runs.append(run)
    clean, shifted = runs
    if clean.metadata.get("stressor_config") or any(ep.stressor_context.get("applications") for ep in clean.episodes):
        raise ValueError("clean pilot has a shift")
    if not shifted.metadata.get("stressor_config") or not track.stressor_config:
        raise ValueError("missing pilot shift or registry parameters")
    config = StressorConfig.from_dict(shifted.metadata["stressor_config"])
    expected = StressorConfig.from_dict(track.stressor_config)
    # A pilot can supply an explicit seed for a deterministic FIFO. Require
    # the same recorded seed across pilots and verify the actual queue below.
    if len(config.stressors) != 1 or config.stressors[0].stressor_id != "action_delay":
        raise ValueError("only an action-delay pilot is supported")
    comparison = config
    if len(expected.stressors) == 1 and expected.stressors[0].seed is None:
        comparison = replace(config, stressors=(replace(config.stressors[0], seed=None),))
    if comparison.to_dict() != expected.to_dict():
        raise ValueError("pilot shift differs from registry")
    validate_applied_shift(shifted.episodes, config)
    starts = _start_evidence(clean.episodes)
    if starts != _start_evidence(shifted.episodes):
        raise ValueError("pilot initial observations, simulator configurations or episode keys differ")
    matched = {ep.seed: ep for ep in shifted.episodes}
    outcomes = _outcomes([ep.success for ep in clean.episodes], [matched[ep.seed].success for ep in clean.episodes])
    return starts, {
        "identity": identity, "fingerprint_sha256": pins, "pilot_family": entry["pilot_family"],
        "shift_seed": config.stressors[0].seed,
        "clean": _cost(clean), "shifted": _cost(shifted), **outcomes,
    }


def plan_budget(registry_path: Path, repo_root: Path, pilot_path: Path):
    registry = load_policy_track_registry(registry_path)
    root = repo_root.resolve()
    reference = (root / registry.reference_benchmark.path).resolve()
    if not reference.is_relative_to(root) or file_digest(reference) != registry.reference_benchmark.sha256:
        raise ValueError("reference does not match registry")
    spec = load_reference_benchmark(reference)
    starts_per_task = protected_start_requirements(spec, registry)
    design = spec.experimental_design
    reference_lanes = len(design.required_controls) + 2 * design.required_learned_policy_families
    reference_steps = sum(
        starts_per_task[task.contract.task_id] * task.contract.horizon_steps for task in spec.tasks
    )
    count = starts_per_task[registry.benchmark_task_subset[0]] // len(registry.tracks[0].evaluation_seeds)
    z = statistics.NormalDist().inv_cdf(0.975)
    required = {track.track_id: track for track in registry.tracks if track.required_for_release}
    pilot_bytes = pilot_path.read_bytes()
    pilot = json.loads(pilot_bytes)
    if not isinstance(pilot, dict) or set(pilot) != set(required):
        raise ValueError("pilot must cover exactly the required tracks")
    tasks = registry.benchmark_task_subset
    rows, starts, used, owners = [], {}, set(), {}
    for name, track in required.items():
        if not isinstance(pilot[name], dict) or set(pilot[name]) != set(tasks):
            raise ValueError("missing or unexpected pilot task")
        for task in tasks:
            observed, row = _pair(pilot_path.resolve().parent, pilot[name][task], track, task)
            if observed != starts.setdefault(task, observed):
                raise ValueError("pilot starts differ across tracks in observations, episode keys or simulator configuration")
            checkpoint = row["identity"]["checkpoint_sha256"]
            if owners.setdefault(checkpoint, name) != name:
                raise ValueError("pilot needs distinct control and policy identities")
            for digest in row["fingerprint_sha256"].values():
                if digest in used:
                    raise ValueError("reused pilot fingerprint")
                used.add(digest)
            episodes = len(track.evaluation_seeds) * count
            rows.append({
                "track": name, "task": task, "planned_episodes": 2 * episodes,
                "projected_seconds": episodes * (row["clean"]["seconds_per_episode"] + row["shifted"]["seconds_per_episode"]),
                "projected_pinned_bytes": math.ceil(episodes * (
                    row["clean"]["pinned_bytes_per_episode"] + row["shifted"]["pinned_bytes_per_episode"]
                )),
                **row,
            })
    if len({row["shift_seed"] for row in rows}) != 1:
        raise ValueError("pilot shift seeds differ")
    return {
        "scope": "development resource estimate", "release_ready": False,
        "shared_schedule": {
            "minimum_starts_by_task": starts_per_task,
            "reference_episodes": sum(starts_per_task.values()) * reference_lanes,
            "reference_steps_at_full_horizon": reference_steps * reference_lanes,
        },
        "registry_sha256": file_digest(registry_path), "pilot_sha256": hashlib.sha256(pilot_bytes).hexdigest(),
        "episodes_per_run_task_condition": count, "worst_case_wilson_width": z / math.sqrt(count + z**2),
        "planned_episodes": sum(row["planned_episodes"] for row in rows),
        "projected_serial_hours": sum(row["projected_seconds"] for row in rows) / 3600,
        "projected_pinned_bytes": sum(row["projected_pinned_bytes"] for row in rows),
        "cells": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", type=Path)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = plan_budget(args.registry, args.repo_root, args.pilot)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
