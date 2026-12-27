"""Prepare screened, review-only ManiSkill validation and public test starts."""

import argparse
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from nyssa_bench.engines.maniskill_seeds import (
    MANISKILL_SEED_SPACE,
    validate_maniskill_seed_schedule,
)
from nyssa_bench.policies.identity import file_digest
from scripts import check_delay_warmup as warmup
from scripts.inventory_reference_training import inventory
from scripts.prepare_reference_training import _write


def prepare(registry_path: Path, root: Path, bundles: list[Path], output: Path, *, first: int, reserve: int):
    """Screen only public candidates for tasks represented in the audited recordings."""
    if output.exists():
        raise FileExistsError(output)
    registry, digest, path, reference, condition, delay = warmup.load_inputs(registry_path, root)
    splits = {s.partition: s for s in reference.splits if s.partition in {"validation", "public_test"}}
    if reference.status != "candidate" or any(
        dim.status != "pending" for split in splits.values() for dim in split.dimensions
        if dim.dimension == "initial_states"
    ):
        raise ValueError("public schedules must still be pending on a candidate")
    count = reference.experimental_design.minimum_episodes_per_condition
    if type(first) is not int or first < 0 or type(reserve) is not int or reserve < 0:
        raise ValueError("first and reserve must be non-negative integers")
    block = count + reserve
    size = 2 * block
    if first + size > MANISKILL_SEED_SPACE:
        raise ValueError("public candidates must fit the ManiSkill seed space")
    review = inventory(path, bundles)
    if review["reference_sha256"] != registry.reference_benchmark.sha256:
        raise ValueError("training inventory differs from the registry")
    packages = {name: version(name) for name in ("mani-skill", "sapien", "torch", "numpy", "gymnasium")}
    if packages["mani-skill"] != "3.0.1":
        raise ValueError("expected ManiSkill 3.0.1")
    training = {seed for batch in review["batches"] for seed in batch["attempted_starts"]}
    candidates = list(range(first, first + size))
    validate_maniskill_seed_schedule(candidates, training_episode_seeds=training, redact_seeds=True)
    tasks = sorted({batch["task_id"] for batch in review["batches"]})
    if not training or not tasks:
        raise ValueError("no audited training attempts")
    report = {
        "scope": "public initial-state drafts for independent review", "release_ready": False,
        "registry_sha256": digest, "reference_sha256": review["reference_sha256"],
        "recipe_sha256": file_digest(Path(__file__)), "warmup_sha256": file_digest(Path(warmup.__file__)),
        "packages": packages, "condition_id": condition.condition_id,
        "selection": "First eligible starts per task from separate validation and public test blocks.",
        "block_size": block,
        "first": first, "candidate_count_per_task": size, "target_per_partition": count,
        "training_audits": sorted(batch["audit_sha256"] for batch in review["batches"]),
        "training_starts": len(training), "missing_tasks": review["missing_tasks"],
        "tasks": {}, "partitions": {},
    }
    schedules = {key: {} for key in splits}
    for key in tasks:
        task = warmup.load_delay_task(reference, root, key)
        flagged = set()
        row = warmup.check_starts(
            task, candidates, delay, training_starts=training, on_flag=flagged.add,
        )
        for index, name in enumerate(("validation", "public_test")):
            pool = candidates[index * block:(index + 1) * block]
            schedules[name][key] = [seed for seed in pool if seed not in flagged][:count]
        if row["flagged_starts"] != len(flagged) or row["checked_starts"] != size:
            raise ValueError("inconsistent warm-up coverage")
        report["tasks"][key] = {
            **row, "task_sha256": task.runtime_sha256, "excluded_starts": sorted(flagged),
            "shortfall": 2 * count - sum(len(schedule[key]) for schedule in schedules.values()),
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "review"
        staged.mkdir()
        # Keep the full screening record, but never publish an undersized schedule.
        if not any(row["shortfall"] for row in report["tasks"].values()):
            for name, split in splits.items():
                payload = {
                    "format": "nyssa-public-initial-states-v1",
                    "split_id": split.split_id, "task_seeds": schedules[name],
                }
                report["partitions"][name] = {
                    "content_sha256": _write(staged / f"{name}.json", payload),
                    "item_count": len(tasks) * count,
                }
        _write(staged / "review.json", report)
        staged.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", type=Path)
    parser.add_argument("bundles", nargs="+", type=Path)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--reserve", type=int, required=True)
    args = parser.parse_args()
    report = prepare(args.registry, args.repo_root, args.bundles, args.out, first=args.first, reserve=args.reserve)
    print(f"Draft only. Screened {len(report['tasks'])} tasks, missing {len(report['missing_tasks'])}.")
    if not report["partitions"]:
        raise SystemExit("Too few eligible starts. See the screening report.")
