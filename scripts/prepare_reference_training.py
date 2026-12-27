"""Prepare review-only training split files from audited reference recordings."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from nyssa_bench.engines.maniskill_seeds import validate_maniskill_seed_schedule
from nyssa_bench.policies.identity import file_digest
from nyssa_bench.reference_benchmark import load_reference_benchmark
from scripts.inventory_reference_training import inventory


def _write(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return file_digest(path)


def prepare(reference: Path, bundles: list[Path], output: Path):
    """Reopen every source. Never update a reference or invent starts for missing tasks."""
    if output.exists():
        raise FileExistsError(output)
    review = inventory(reference, bundles)
    spec = load_reference_benchmark(reference)
    if file_digest(reference) != review["reference_sha256"]:
        raise ValueError("reference changed during training review")
    train = next(split for split in spec.splits if split.partition == "train")
    tasks = {task.contract.task_id: task.contract for task in spec.tasks}
    starts = {}
    demos = []
    pending = []
    recordings = set()
    for batch in review["batches"]:
        task = batch["task_id"]
        starts.setdefault(task, []).extend(batch["attempted_starts"])
        if batch["requires_asset_review"]:
            pending.append(batch["audit_sha256"])
        for row in batch["demonstrations"]:
            key = row["recording_sha256"], row["trajectory_group"]
            if key in recordings:
                raise ValueError("training sources repeat a recorded trajectory")
            recordings.add(key)
            demos.append({
                "task_id": task, "episode_seed": row["episode_seed"],
                "recording_sha256": key[0], "trajectory_group": key[1],
            })
    for task, seeds in starts.items():
        seeds.sort()
        if "maniskill" in tasks[task].engine_ids:
            validate_maniskill_seed_schedule(seeds, redact_seeds=True)
    if len(demos) != review["accepted"] or sum(map(len, starts.values())) != review["attempts"]:
        raise ValueError("training review counts differ from the recording inventory")
    demos.sort(key=lambda row: (row["task_id"], row["recording_sha256"], row["trajectory_group"]))
    dimensions = {
        "initial_states": {
            "format": "nyssa-public-initial-states-v1", "split_id": train.split_id, "task_seeds": starts,
        },
        "demonstrations": {
            "format": "nyssa-public-split-inventory-v1", "split_id": train.split_id,
            "dimension": "demonstrations", "items": demos,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "review"
        staged.mkdir()
        report = {
            "scope": "draft training inventories for independent review", "release_ready": False,
            "split_id": train.split_id, "reference_sha256": review["reference_sha256"],
            "missing_tasks": sorted(set(tasks) - starts.keys()), "pending_asset_audits": sorted(pending),
            "inventory_sha256": _write(staged / "sources.json", review),
            "dimensions": {},
        }
        for name, payload in dimensions.items():
            report["dimensions"][name] = {
                "content_sha256": _write(staged / f"{name}.json", payload),
                "item_count": review["attempts"] if name == "initial_states" else len(demos),
            }
        _write(staged / "review.json", report)
        staged.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("bundles", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    review = prepare(args.reference, args.bundles, args.out)
    print(f"Draft only. Missing tasks {len(review['missing_tasks'])}, pending asset audits {len(review['pending_asset_audits'])}.")
