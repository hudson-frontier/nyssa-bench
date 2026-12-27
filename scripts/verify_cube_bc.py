"""Compare clean and delayed cube BC proposals with direct native inference."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from nyssa_bench.baselines.pick_cube_features import PICK, PickCubeHistory
from nyssa_bench.baselines.push_cube import PushCubeHistory
from nyssa_bench.baselines.stack_tool_features import STACK, ManipulationHistory
from nyssa_bench.core.task import TaskSpec
from nyssa_bench.engines.maniskill_seeds import (
    maniskill_simulator_seed,
    validate_maniskill_seed_schedule,
)
from nyssa_bench.policies.cube_bc import ROUTES, CubeRoboMimicPolicy
from nyssa_bench.policies.identity import file_digest
from nyssa_bench.reference_benchmark.protected_starts import reset_digests
from nyssa_bench.regression.evidence import (
    load_pinned_run_fingerprint,
    require_unassisted_policy_actions,
)
from nyssa_bench.stressors import StressorConfig
from nyssa_bench.stressors.builtin import ActionDelayStressor
from nyssa_bench.stressors.evidence import validate_applied_shift


def _history(task):
    if task == PICK:
        return PickCubeHistory()
    if task == STACK:
        return ManipulationHistory(STACK)
    if task == "maniskill_push_cube":
        return PushCubeHistory()
    raise ValueError("unknown cube BC route")


def _vector(value):
    raw = np.asarray(value)
    if raw.shape != (7,) or raw.dtype.kind not in "iuf" or not np.isfinite(raw).all() or np.any(np.abs(raw) > 1):
        raise ValueError("expected seven finite normalized commands in bounds")
    return raw.astype(float)


def compare_episode(policy, episode, *, shifted):
    """Rebuild observation history and compare pre-delay commands without fitting or clipping."""
    if not episode.steps:
        raise ValueError("empty episode")
    history = _history(episode.task_id)
    policy.start_episode()
    error = 0.0
    for step in episode.steps:
        space = step.observation["action_space"]
        if (
            space.get("type") != "box" or space.get("shape") != [7]
            or space.get("low") != [-1] * 7 or space.get("high") != [1] * 7
        ):
            raise ValueError("unexpected cube action space")
        features = history.encode(step.observation["raw"])
        if features.shape != (128,) or not np.isfinite(features).all():
            raise ValueError("invalid cube observation features")
        unit = _vector(policy({"flat": features.astype(np.float32)}))
        low, high = np.asarray(space["low"]), np.asarray(space["high"])
        expected = low + (unit + 1) * (high - low) / 2
        requested = _vector(step.info.get("action_before_stressors"))
        error = max(error, float(np.max(np.abs(requested - expected))))
        if error > 1e-6:
            raise ValueError("native proposal differs from the recorded policy request")
        if not shifted and not np.array_equal(requested, _vector(step.action)):
            raise ValueError("clean command differs from the recorded request")
    return error


def _check_run(run, task, excluded, shifted):
    require_unassisted_policy_actions(run)
    if (
        not run.episodes or run.metadata.get("engine_name") != "maniskill"
        or run.metadata.get("policy_metadata", {}).get("adapter_id") != "cube_robomimic"
        or any(ep.task_id != task or ep.simulator_seed != maniskill_simulator_seed(ep.seed) for ep in run.episodes)
    ):
        raise ValueError("expected one routed ManiSkill cube task with simulator seeds")
    validate_maniskill_seed_schedule(
        (ep.seed for ep in run.episodes), training_episode_seeds=excluded, redact_seeds=True,
    )
    shift = run.metadata.get("stressor_config")
    if shifted:
        if not shift:
            raise ValueError("missing delayed condition")
        config = StressorConfig.from_dict(shift)
        if len(config.stressors) != 1 or config.stressors[0].stressor_id != "action_delay":
            raise ValueError("expected action delay alone")
        if ActionDelayStressor().resolve_parameters(config.stressors[0])["delay_steps"] != 2:
            raise ValueError("expected two delayed control steps")
        validate_applied_shift(run.episodes, config)
    elif shift or any(ep.stressor_context.get("applications") for ep in run.episodes):
        raise ValueError("unexpected shift on clean run")
    return run.metadata.get("seed"), [(ep.episode_index, ep.seed) for ep in run.episodes], reset_digests(run.episodes)


def verify(bundle: Path, fingerprints: Path):
    from robomimic.utils.file_utils import policy_from_checkpoint

    tasks = [TaskSpec.load(key) for key in ROUTES]
    routed = CubeRoboMimicPolicy(root=bundle)
    routed.prepare_identity(tasks)
    metadata = routed.metadata()
    index = bundle / "bundle.json"
    inventory = json.loads(index.read_bytes())
    report = {
        "scope": "native cube BC proposal parity", "release_ready": False,
        "bundle_sha256": file_digest(index), "recipe_sha256": file_digest(Path(__file__)),
        "checkpoint_sha256": metadata["checkpoint_sha256"], "preprocessing_sha256": metadata["preprocessing_sha256"],
        "cells": {},
    }
    for task in ROUTES:
        checkpoint = bundle / task / f"{task}.pth"
        native, _ = policy_from_checkpoint(ckpt_path=str(checkpoint), verbose=False)
        if file_digest(checkpoint) != inventory["tasks"][task][checkpoint.name]:
            raise ValueError("native checkpoint changed during loading")
        clean = None
        for lane in ("clean", "shifted"):
            key = f"{task}-{lane}"
            pin = (fingerprints / f"{key}.json").resolve()
            if not pin.is_relative_to(fingerprints.resolve()):
                raise ValueError("fingerprint escapes the evidence directory")
            data = pin.read_bytes()
            payload = json.loads(data)
            identity = payload["policy_identity"]
            if identity["policy_name"] != metadata["policy_id"] or any(
                identity[name] != metadata[name] for name in ("checkpoint_id", "checkpoint_sha256", "preprocessing_sha256")
            ):
                raise ValueError("run differs from the routed cube checkpoint")
            run = load_pinned_run_fingerprint(payload, fingerprint_dir=fingerprints, evidence_root=fingerprints)
            shifted = lane == "shifted"
            starts = _check_run(run, task, inventory["excluded_starts"], shifted)
            if not shifted:
                clean = starts
            elif clean != starts:
                raise ValueError("cube BC conditions have different starts or reset configurations")
            report["cells"][key] = {
                "fingerprint_sha256": hashlib.sha256(data).hexdigest(),
                "episodes": len(run.episodes), "actions": sum(len(ep.steps) for ep in run.episodes),
                "max_abs": max(compare_episode(native, ep, shifted=shifted) for ep in run.episodes),
            }
            del run
    routed.prepare_identity(tasks)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="local trusted cube BC checkpoint bundle")
    parser.add_argument("fingerprints", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("parity report already exists")
    report = verify(args.bundle, args.fingerprints)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
        stream.write("\n")
