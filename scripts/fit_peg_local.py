"""Fit an optional local regression head from a clearance-v3 BC export."""

import argparse
import json
from pathlib import Path

import numpy as np

from nyssa_bench.baselines.peg_alignment import geometry_digest
from nyssa_bench.baselines.peg_local import (
    LOCAL_LAYOUT,
    LOCAL_WIDTH,
    REGULARIZATION,
    local_digest,
    local_inputs,
    local_labels,
)
from nyssa_bench.engines.maniskill_peg import PEG_TASK
from nyssa_bench.policies.identity import file_digest


def fit(export: Path, output: Path) -> None:
    import h5py

    manifest = export / "task_robomimic_manifest.json"
    manifest_sha = file_digest(manifest)
    doc = json.loads(manifest.read_bytes())
    record = doc["tasks"][PEG_TASK]
    dataset = export / f"{PEG_TASK}.hdf5"
    if (
        doc["format"] != "nyssa-task-robomimic-export-v3" or set(doc["tasks"]) != {PEG_TASK}
        or record["feature_layout"] != "clearance-v3" or record["features_sha256"] != geometry_digest("clearance-v3")
        or record["dataset_sha256"] != file_digest(dataset)
    ):
        raise ValueError("expected an unchanged clearance-v3 BC export")
    designs, targets, seeds = [], [], []
    with h5py.File(dataset) as handle:
        for _, demo in sorted(handle["data"].items()):
            seeds.append(int(demo.attrs["episode_seed"]))
            x = demo["obs/flat"][:]
            actions = demo["actions"][:]
            if (
                demo.attrs["task_id"] != PEG_TASK or x.ndim != 2 or not len(x)
                or actions.shape != (len(x), 7) or not np.isfinite(actions).all() or np.any(abs(actions) > 1)
            ):
                raise ValueError("invalid peg training trajectory")
            selected, design, frames = local_inputs(x)
            # Only the training labels use the last 70 steps. Inference uses observed geometry alone.
            indices = np.flatnonzero(selected)
            indices = indices[indices >= len(x) - 70]
            if len(indices):
                designs.append(design[indices])
                targets.append(local_labels(actions[indices], frames[indices]))
    if (
        len(set(seeds)) != len(seeds) or len(seeds) != record["training_episode_count"]
        or sorted(seeds) != record["training_episode_seeds"] or not designs
    ):
        raise ValueError("empty local subset or inconsistent training starts")
    if file_digest(manifest) != manifest_sha or file_digest(dataset) != record["dataset_sha256"]:
        raise ValueError("BC export changed during fit")
    design, labels = np.concatenate(designs), np.concatenate(targets)
    weights = np.linalg.solve(
        design.T @ design + np.eye(LOCAL_WIDTH) * REGULARIZATION, design.T @ labels,
    )
    result = {
        "layout": LOCAL_LAYOUT, "manifest_sha256": manifest_sha, "encoder_sha256": local_digest(),
        "recipe_sha256": file_digest(Path(__file__)), "trajectories": len(designs), "samples": len(labels),
        "weights": weights.tolist(),
    }
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fit(args.export, args.out)
