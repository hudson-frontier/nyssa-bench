"""Flag starts that finish before the first delayed policy request can execute."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

from nyssa_bench.core.task import TaskSpec
from nyssa_bench.engines.maniskill_adapter import ManiSkillEngine
from nyssa_bench.engines.maniskill_seeds import validate_maniskill_seed_schedule
from nyssa_bench.policies.identity import file_digest
from nyssa_bench.policies.zero_action_policy import ZeroActionPolicy
from nyssa_bench.policy_tracks import load_policy_track_registry
from nyssa_bench.reference_benchmark import load_reference_benchmark
from nyssa_bench.reference_benchmark.protected_starts import protected_task_spec_digests
from nyssa_bench.stressors import StressorConfig
from nyssa_bench.stressors.builtin import ActionDelayStressor
from scripts.inventory_reference_training import inventory


def check_starts(task, seeds, delay, *, training_starts=(), factory=ManiSkillEngine, on_flag=None):
    """Run only the zero-command prefix. Preserve all candidates and return aggregate counts."""
    horizon = task.success["max_steps"]
    if type(delay) is not int or not 0 < delay < horizon:
        raise ValueError("expected a positive delay shorter than the task horizon")
    if (
        not isinstance(seeds, list) or not seeds or any(type(s) is not int or s < 0 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("expected a nonempty list of unique logical starts")
    validate_maniskill_seed_schedule(seeds, training_episode_seeds=training_starts, redact_seeds=True)
    engine = factory()
    zero = ZeroActionPolicy()
    successes = terminals = flagged = steps = 0
    backend = None
    try:
        engine.load_task(task)
        for seed in seeds:
            obs, info = engine.reset(seed)
            config = info["simulator_configuration"]
            if seed == seeds[0]:
                backend = config.get("simulation_backend")
            elif backend != config.get("simulation_backend"):
                raise ValueError("simulator backend changed during warm-up")
            if (
                engine.max_steps != horizon or config["horizon_steps"] != horizon
                or config["robot_uid"] != task.robot or config["controller"] != task.success["control_mode"]
                or config["control_hz"] != 20
            ):
                raise ValueError("live task configuration differs from the reference")
            zero.reset(task=task, seed=seed)
            reached = False
            for _ in range(delay):
                obs, _, terminated, truncated, result = engine.step(zero.act(obs))
                steps += 1
                if type(result.get("success")) is not bool:
                    raise ValueError("warm-up step lacks a boolean outcome")
                reached |= result["success"]
                if terminated or truncated:
                    break
            ended = bool(terminated or truncated)
            successes += int(reached)
            terminals += int(ended)
            flagged += int(reached or ended)
            if on_flag is not None and (reached or ended):
                on_flag(seed)
    finally:
        engine.close()
    return {
        "task_id": task.task_id, "delay_steps": delay, "checked_starts": len(seeds),
        "zero_steps": steps, "any_success": successes, "episode_ended": terminals, "flagged_starts": flagged,
        "control": zero.metadata(), "release_ready": False, "simulation_backend": backend,
    }


def training_exclusions(reference, expected_digest, bundles):
    """Use every attempted start, including failed replays on other tasks."""
    if not bundles:
        return set(), []
    review = inventory(reference, bundles)
    if review["reference_sha256"] != expected_digest:
        raise ValueError("training inventory differs from the reference")
    starts = {seed for batch in review["batches"] for seed in batch["attempted_starts"]}
    audits = sorted(batch["audit_sha256"] for batch in review["batches"])
    return starts, audits


def load_inputs(registry_path: Path, root: Path):
    """Pin the registry, reference and delay used by public and private checks."""
    root = root.resolve()
    registry_sha256 = file_digest(registry_path)
    registry = load_policy_track_registry(registry_path)
    if file_digest(registry_path) != registry_sha256:
        raise ValueError("registry changed during the check")
    path = (root / registry.reference_benchmark.path).resolve()
    if not path.is_relative_to(root) or file_digest(path) != registry.reference_benchmark.sha256:
        raise ValueError("reference differs from the track registry")
    reference = load_reference_benchmark(path)
    if file_digest(path) != registry.reference_benchmark.sha256:
        raise ValueError("reference changed during the check")
    spec = registry.tracks[0].stressor_config
    if not spec:
        raise ValueError("expected an action delay condition")
    config = StressorConfig.from_dict(spec)
    if len(config.stressors) != 1 or config.stressors[0].stressor_id != "action_delay":
        raise ValueError("expected a single action delay")
    delay = ActionDelayStressor().resolve_parameters(config.stressors[0])["delay_steps"]
    return registry, registry_sha256, path, reference, config, delay


def load_delay_task(reference, root, task_id):
    entry = next((item for item in reference.tasks if item.contract.task_id == task_id), None)
    if entry is None or "action_delay" not in entry.supported_stressors:
        raise ValueError("expected a reference task supporting action delay")
    task = TaskSpec.load(task_id)
    if task.engine != "maniskill" or protected_task_spec_digests(reference, root, [task_id]) != {
        task_id: task.runtime_sha256,
    }:
        raise ValueError("runtime task differs from the reference")
    return task


def check_schedule(
    registry_path: Path, root: Path, task_id: str, schedule: Path, training_bundles=(), scope="registry",
):
    registry, registry_sha256, path, reference, config, delay = load_inputs(registry_path, root)
    if scope not in ("registry", "reference"):
        raise ValueError("unknown warm-up scope")
    if scope == "registry" and task_id not in registry.benchmark_task_subset:
        raise ValueError("task is outside the registry subset")
    task = load_delay_task(reference, root, task_id)
    payload = schedule.read_bytes()
    exclusions, audits = training_exclusions(path, registry.reference_benchmark.sha256, training_bundles)
    report = check_starts(task, json.loads(payload), delay, training_starts=exclusions)
    return {
        **report, "format": "nyssa-delay-warmup-check-v2", "scope": scope,
        "schedule_sha256": hashlib.sha256(payload).hexdigest(),
        "training_audit_sha256": audits, "distinct_training_starts": len(exclusions),
        "registry_sha256": registry_sha256, "reference_sha256": registry.reference_benchmark.sha256,
        "task_sha256": task.runtime_sha256, "condition_id": config.condition_id,
        "recipe_sha256": file_digest(Path(__file__)),
        "packages": {name: version(name) for name in ("mani-skill", "sapien", "torch", "numpy", "gymnasium")},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", type=Path)
    parser.add_argument("--task", required=True)
    parser.add_argument("--scope", choices=("registry", "reference"), default="registry",
                        help="check the registry subset or a delay-capable task from its pinned reference")
    parser.add_argument("--starts", type=Path, required=True, help="local JSON array of candidate episode seeds")
    parser.add_argument("--training-bundle", type=Path, action="append", default=[],
                        help="exclude attempted starts from an audited bundle, repeat for every training source")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if version("mani-skill") != "3.0.1":
            parser.error("the warm-up check requires ManiSkill 3.0.1")
        if args.out.exists():
            parser.error("warm-up report already exists")
        report = check_schedule(args.registry, args.repo_root, args.task, args.starts, args.training_bundle, args.scope)
        with args.out.open("x", encoding="utf-8") as output:
            json.dump(report, output, indent=2, allow_nan=False)
            output.write("\n")
    except (OSError, ValueError, RuntimeError, ImportError, TypeError, KeyError):
        parser.error("warm-up check failed, verify the local schedule, registry and simulator installation")
    print(f"Checked {report['checked_starts']} starts, flagged {report['flagged_starts']}")
    return 2 if report["flagged_starts"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
