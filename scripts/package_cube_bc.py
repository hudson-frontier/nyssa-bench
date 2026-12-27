"""Assemble local cube checkpoints with their reviewed HDF5 exports and training exclusions."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from nyssa_bench.policies.cube_bc import (
    FORMAT,
    MANIFEST,
    ROUTES,
    CubeRoboMimicPolicy,
    route_files,
)
from nyssa_bench.policies.identity import file_digest
from scripts.collect_reference_planner_demos import REFERENCE, write_json
from scripts.export_push_cube_bc import encode_trajectory
from scripts.export_stack_tool_bc import _trajectories
from scripts.inventory_reference_training import inventory


def _observations(task, batch, folder):
    """Recompute the inputs from the audited recording, not the supplied export."""
    if task != "maniskill_push_cube":
        for seed, obs, _, _ in _trajectories(folder, batch):
            yield seed, obs
        return
    import h5py

    recording, = (folder / "accepted").glob("*.h5")
    digest = file_digest(recording)
    with h5py.File(recording) as handle:
        for demo in batch["demonstrations"]:
            if demo["recording_sha256"] != digest:
                raise ValueError("PushCube input differs from the audit")
            yield demo["episode_seed"], encode_trajectory(handle[demo["trajectory_group"]], demo["control_steps"])
    if file_digest(recording) != digest:
        raise ValueError("PushCube input changed during packaging")


def _copy_route(task, source, root, review, folders):
    import h5py

    doc = json.loads((source / MANIFEST).read_bytes())
    row = doc["tasks"][task]
    reference = doc.get("reference_sha256", row.get("reference_sha256"))
    audits = doc.get("audit_sha256", row.get("audit_sha256"))
    if isinstance(audits, str):
        audits = [audits]
    if (
        set(doc["tasks"]) != {task} or reference != review["reference_sha256"]
        or not audits or len(set(audits)) != len(audits)
    ):
        raise ValueError("cube BC export lacks unique training audit references")
    batches = [b for b in review["batches"] if b["audit_sha256"] in audits and b["task_id"] == task]
    if len(batches) != len(audits):
        raise ValueError("missing audited cube training batch")
    demos = {d["episode_seed"]: d for batch in batches for d in batch["demonstrations"]}
    if set(row["training_episode_seeds"]) != demos.keys() or row["training_episode_count"] != len(demos):
        raise ValueError("cube BC export differs from audited training starts")
    observations = {
        seed: obs for batch in batches
        for seed, obs in _observations(task, batch, folders[batch["audit_sha256"]])
    }
    directory = root / task
    (directory / "configs").mkdir(parents=True)
    dataset = directory / f"{task}.hdf5"
    config = directory / "configs" / f"{task}_bc.json"
    for field, digest, target in (("hdf5", "dataset_sha256", dataset), ("config", "config_sha256", config)):
        path = source / target.relative_to(directory)
        shutil.copyfile(path, target)
        if file_digest(target) != row[digest]:
            raise ValueError("cube training file digest differs from its export")
        row[field] = target.relative_to(root).as_posix()
    with h5py.File(dataset, "r") as data:
        for group in data["data"].values():
            seed = int(group.attrs["episode_seed"])
            demo = demos.pop(seed, None)
            if demo is None or group.attrs["task_id"] != task:
                raise ValueError("unexpected cube training trajectory")
            actions = group["actions"][:]
            labels = demo.get("training_steps", demo["control_steps"])
            expected = demo.get("requested_actions_sha256", demo["actions_sha256"])
            if (
                actions.shape != (labels, 7) or group["obs/flat"].shape != (labels, 128)
                or not np.array_equal(group["obs/flat"][:], observations[seed][:-1])
                or not np.array_equal(group["next_obs/flat"][:], observations[seed][1:])
                or hashlib.sha256(actions.tobytes()).hexdigest() != expected
            ):
                raise ValueError("cube training labels or observations differ from the audit")
    if demos:
        raise ValueError("incomplete cube training data")
    cfg = json.loads(config.read_bytes())
    cfg["train"].update(data=row["hdf5"], output_dir=f"{task}/checkpoints")
    write_json(config, cfg)
    row["original_config_sha256"] = row["config_sha256"]
    row["config_sha256"] = file_digest(config)
    doc["sources"] = audits
    write_json(directory / MANIFEST, doc)
    checkpoint = source / f"{task}.pth"
    target = directory / checkpoint.name
    digest = file_digest(checkpoint)
    shutil.copyfile(checkpoint, target)
    if file_digest(target) != digest:
        raise ValueError("cube checkpoint changed during packaging")
    return {name: file_digest(directory / name) for name in route_files(task)}


def package(exports: dict[str, Path], bundles: list[Path], output: Path) -> None:
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if set(exports) != ROUTES.keys():
        raise ValueError("provide exactly one export per cube task")
    review = inventory(REFERENCE, bundles)
    folders = {file_digest(folder / "conversion-audit.json"): folder for folder in bundles}
    if set(folders) != {b["audit_sha256"] for b in review["batches"]}:
        raise ValueError("training audits changed during packaging")
    starts = sorted({seed for batch in review["batches"] for seed in batch["attempted_starts"]})
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        root = Path(temporary) / "cube"
        tasks = {task: _copy_route(task, exports[task], root, review, folders) for task in ROUTES}
        write_json(root / "bundle.json", {
            "format": FORMAT, "scope": "local development", "release_ready": False,
            "tasks": tasks, "excluded_starts": starts, "reference_sha256": review["reference_sha256"],
            "training_audits": sorted(b["audit_sha256"] for b in review["batches"]),
            "packager_sha256": file_digest(Path(__file__)),
        })
        CubeRoboMimicPolicy(root=root)
        root.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pick", "push", "stack"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("bundles", type=Path, nargs="+")
    args = parser.parse_args()
    package({"maniskill_pick_cube": args.pick, "maniskill_push_cube": args.push,
             "maniskill_stack_cube": args.stack}, args.bundles, args.out)
