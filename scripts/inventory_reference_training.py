"""Reopen audited planner bundles and inventory public training sources for review."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from nyssa_bench.engines.maniskill_clutter import clutter_joint_observations
from nyssa_bench.policies.identity import file_digest
from nyssa_bench.reference_benchmark import load_reference_benchmark
from scripts import peg_training_delay
from scripts.audit_reference_planner_demos import (
    load_metadata,
    read_json,
    trajectory_outcome,
    validate_train_seeds,
)
from scripts.pick_clutter_route import TASK_ID as CLUTTER_TASK


def _check_files(root: Path, hashes: dict[str, str]) -> Path:
    files = list((root / "accepted").glob("*.h5"))
    if len(files) != 1:
        raise ValueError("expected a single accepted recording")
    recording = files[0]
    required = {
        "plan.json", "configuration.json", "recordings.json",
        recording.relative_to(root).as_posix(), recording.with_suffix(".json").relative_to(root).as_posix(),
    }
    if not required.issubset(hashes):
        raise ValueError("audit does not pin all required files")
    for name, digest in hashes.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or file_digest(path) != digest:
            raise ValueError("training artifact is unavailable or differs from the audit")
    recordings = read_json(root / "recordings.json")
    for role in ("source", "replay"):
        raw = Path(recordings[role])
        if raw.as_posix() not in hashes or raw.with_suffix(".json").as_posix() not in hashes:
            raise ValueError("audit does not pin the source and replay recordings")
    return recording


def _batch(root, tasks, reference_sha256):
    import h5py

    audit_path = root / "conversion-audit.json"
    audit_hash = file_digest(audit_path)
    audit = read_json(audit_path)
    hashes = audit["sha256"]
    recording = _check_files(root, hashes)
    plan = read_json(root / "plan.json")
    validate_train_seeds(plan)
    task = tasks.get(plan["task_id"])
    if (
        task is None or plan["partition"] != "train" or audit["partition"] != "train"
        or audit["task_id"] != plan["task_id"] or plan["reference_sha256"] != reference_sha256
    ):
        raise ValueError("expected a training audit pinned to this reference")
    contract = task.contract
    if contract.task_id == CLUTTER_TASK and "clutter-scoring.json" not in hashes:
        raise ValueError("PickClutterYCB training requires the pinned scoring trace")
    controller = plan["target_controller"]
    if (
        controller != contract.action_representation or plan["robot_uid"] != contract.robot_id
        or plan["horizon_steps"] != contract.horizon_steps
        or plan["env_id"] != contract.success_predicate["engine_env_id"]
        or plan["reference_task"] != task.task_spec.model_dump(mode="json")
        or plan["assets"] != [asset.model_dump(mode="json") for asset in contract.assets]
    ):
        raise ValueError("training plan differs from the reference task")
    if any(type(item["seed"]) is not int for item in audit["attempts"]) or [
        item["seed"] for item in audit["attempts"]
    ] != plan["seeds"]:
        raise ValueError("audited attempts differ from planned starts")
    accepted = {item["seed"]: item for item in audit["attempts"] if item["exclusions"] == []}
    document, rows = load_metadata(recording, plan, controller)
    requests = peg_training_delay.read_requests(root, plan, hashes=hashes)
    peg_training_delay.check_sidecar(document, requests, plan)
    if document.get("nyssa_partition") != "train":
        raise ValueError("accepted recording requires an explicit train partition")
    if not accepted or rows.keys() != accepted.keys() or type(audit["accepted_count"]) is not int or (
        len(rows) != audit["accepted_count"]
    ):
        raise ValueError("accepted recording differs from the audited starts")
    config = read_json(root / "configuration.json")[controller]
    if config["controller"] != controller or config["robot_uid"] != contract.robot_id or config["control_hz"] != 20:
        raise ValueError("recorded controller differs from the reference")
    digest = file_digest(recording)
    demos = []
    with h5py.File(recording) as handle:
        if set(handle) != {item["replay_group"] for item in accepted.values()}:
            raise ValueError("accepted trajectory groups differ from the audit")
        for seed, row in rows.items():
            group = f"traj_{row['episode_id']}"
            if type(seed) is not int or accepted[seed]["replay_group"] != group:
                raise ValueError("accepted trajectory identity differs from the audit")
            trajectory = handle[group]
            length, _, bounded = trajectory_outcome(trajectory, row, config["action_space"])
            if contract.task_id == CLUTTER_TASK and length != contract.horizon_steps:
                raise ValueError("PickClutterYCB training requires the full task horizon")
            if contract.task_id == CLUTTER_TASK:
                clutter_joint_observations(trajectory.get("obs"), frames=length + 1)
            if not bounded or row["success"] is not True or length > contract.horizon_steps:
                raise ValueError("accepted trajectory lacks bounded, successful replay evidence")
            labels = {}
            if requests is not None:
                targets = peg_training_delay.requested_actions(requests[str(seed)], trajectory["actions"][:])
                if not len(targets):
                    raise ValueError("no requested Cartesian action reached the actuator")
                labels = {"delay_steps": peg_training_delay.DELAY, "training_steps": len(targets),
                          "requested_actions_sha256": hashlib.sha256(targets.tobytes()).hexdigest()}
            demos.append({
                **labels,
                "task_id": contract.task_id, "episode_seed": seed, "recording_sha256": digest,
                "trajectory_group": group, "control_steps": length,
                "actions_sha256": hashlib.sha256(trajectory["actions"][:].tobytes()).hexdigest(),
            })
    if _check_files(root, hashes) != recording or file_digest(audit_path) != audit_hash:
        raise ValueError("accepted recording changed during inventory")
    return {
        "task_id": contract.task_id, "audit_sha256": audit_hash, "attempted_starts": plan["seeds"],
        "demonstrations": demos,
        "reference_assets": plan["assets"], "asset_provenance_status": task.asset_provenance_status,
        "requires_asset_review": task.asset_provenance_status != "verified" or any(
            asset.split != "train" for asset in contract.assets
        ),
    }


def inventory(reference: Path, bundles: list[Path]):
    digest = file_digest(reference)
    spec = load_reference_benchmark(reference)
    if file_digest(reference) != digest:
        raise ValueError("reference changed during inventory")
    tasks = {task.contract.task_id: task for task in spec.tasks}
    if not bundles:
        raise ValueError("provide audited training bundles")
    batches, seen = [], set()
    for bundle in bundles:
        batch = _batch(bundle.resolve(), tasks, digest)
        keys = {(batch["task_id"], seed) for seed in batch["attempted_starts"]}
        if keys & seen:
            raise ValueError("training bundles repeat a task start")
        seen.update(keys)
        batches.append(batch)
    return {
        "scope": "training inventory for independent review", "release_ready": False,
        "reference_sha256": digest, "batches": sorted(batches, key=lambda batch: batch["audit_sha256"]),
        "missing_tasks": sorted(set(tasks) - {batch["task_id"] for batch in batches}),
        "attempts": len(seen), "accepted": sum(len(batch["demonstrations"]) for batch in batches),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("bundles", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = inventory(args.reference, args.bundles)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
        stream.write("\n")
