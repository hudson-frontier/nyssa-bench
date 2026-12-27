"""Fit a socket-frame BC head using the same audited demonstrations as the base model."""

import argparse
import json
from pathlib import Path

import numpy as np

from nyssa_bench.baselines.charger_local import (
    LAYOUT,
    REGULARIZATION,
    WIDTH,
    design,
    encoder_digest,
    insertion_state,
    transform_command,
)
from nyssa_bench.baselines.contact_features import CHARGER
from nyssa_bench.policies.identity import file_digest
from nyssa_bench.policies.stack_tool_bc import ContactRoboMimicPolicy
from scripts.collect_reference_planner_demos import REFERENCE
from scripts.export_stack_tool_bc import _trajectories
from scripts.inventory_reference_training import inventory


def _samples(folder, batch, dataset):
    import h5py

    recording, = (folder / "accepted").glob("*.h5")
    with h5py.File(recording) as raw:
        for demo, (seed, obs, actions, delay) in zip(batch["demonstrations"], _trajectories(folder, batch), strict=True):
            if seed != demo["episode_seed"] or seed not in dataset:
                raise ValueError("unmatched PlugCharger trajectory")
            group = dataset.pop(seed)
            if (
                group.attrs["task_id"] != CHARGER or group.attrs["delay_steps"] != delay
                or not np.array_equal(group["actions"][:], actions)
                or not np.array_equal(group["obs/flat"][:], obs[:-1])
                or not np.array_equal(group["next_obs/flat"][:], obs[1:])
            ):
                raise ValueError("PlugCharger export differs from the audited recording")
            stream = raw[demo["trajectory_group"]]["obs"]
            values = {name: {k: v[:] for k, v in stream[name].items()} for name in ("agent", "extra")}
            for i, action in enumerate(actions):
                state = insertion_state({name: {k: v[i] for k, v in part.items()} for name, part in values.items()})
                if state is not None:
                    features, frame = state
                    yield features, transform_command(action, frame.inv())


def fit(export: Path, bundles: list[Path], output: Path):
    import h5py

    manifest = export / "task_robomimic_manifest.json"
    digest = file_digest(manifest)
    doc = json.loads(manifest.read_bytes())
    review = inventory(REFERENCE, bundles)
    batches = {b["audit_sha256"]: b for b in review["batches"]}
    sources = {file_digest(path / "conversion-audit.json"): path for path in bundles}
    if (
        set(doc["tasks"]) != {CHARGER} or doc["reference_sha256"] != review["reference_sha256"]
        or any(batch["task_id"] != CHARGER for batch in batches.values())
        or len(sources) != len(bundles) or sources.keys() != batches.keys()
        or sorted(batches) != sorted(doc["audit_sha256"])
    ):
        raise ValueError("expected the original audited PlugCharger bundles")
    ContactRoboMimicPolicy(checkpoint_dir=export)
    row = doc["tasks"][CHARGER]
    path = export / f"{CHARGER}.hdf5"
    if file_digest(path) != row["dataset_sha256"]:
        raise ValueError("PlugCharger export changed before fit")
    samples = []
    with h5py.File(path) as handle:
        data = handle["data"]
        remaining = {int(g.attrs["episode_seed"]): g for g in data.values()}
        if (
            len(remaining) != len(data) or len(data) != review["accepted"]
            or len(data) != row["training_episode_count"] or sorted(remaining) != row["training_episode_seeds"]
        ):
            raise ValueError("inconsistent PlugCharger training starts")
        for audit in doc["audit_sha256"]:
            samples.extend(_samples(sources[audit], batches[audit], remaining))
        if remaining or not samples:
            raise ValueError("incomplete or empty PlugCharger insertion data")
    if file_digest(manifest) != digest or file_digest(path) != row["dataset_sha256"]:
        raise ValueError("PlugCharger export changed during fit")
    features, labels = zip(*samples, strict=True)
    x, y = design(np.stack(features)), np.stack(labels)
    weights = np.linalg.solve(x.T @ x + np.eye(WIDTH) * REGULARIZATION, x.T @ y)
    result = {
        "layout": LAYOUT, "manifest_sha256": digest, "encoder_sha256": encoder_digest(),
        "recipe_sha256": file_digest(Path(__file__)), "samples": len(samples), "weights": weights.tolist(),
    }
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("bundles", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fit(args.export, args.bundles, args.out)
