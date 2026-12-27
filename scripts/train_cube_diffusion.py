"""Fit a CPU diffusion model from one route in an audited cube BC bundle."""

import argparse
import json
from pathlib import Path

import numpy as np

from nyssa_bench.policies.cube_bc import MANIFEST, ROUTES, CubeRoboMimicPolicy
from nyssa_bench.policies.identity import file_digest
from scripts.train_peg_diffusion import _fit, training_windows


def read_export(root: Path, task: str):
    import h5py

    if task not in ROUTES:
        raise ValueError("expected a cube task")
    index = root / "bundle.json"
    digest = file_digest(index)
    policy = CubeRoboMimicPolicy(root=root)
    bundle = json.loads(index.read_bytes())
    route = root / task
    doc = json.loads((route / MANIFEST).read_bytes())
    entry = doc["tasks"][task]
    path = route / f"{task}.hdf5"
    if entry["dataset_sha256"] != file_digest(path):
        raise ValueError("cube training data changed after export")
    episodes, seeds = [], []
    with h5py.File(path) as dataset:
        data = dataset["data"]
        for i in range(len(data)):
            demo = data[f"demo_{i}"]
            obs, act = demo["obs/flat"][:], demo["actions"][:]
            if (
                demo.attrs["task_id"] != task or not len(act)
                or obs.shape != (len(act), 128) or act.shape != (len(act), 7)
                or not np.isfinite(obs).all() or not np.isfinite(act).all() or np.any(np.abs(act) > 1)
            ):
                raise ValueError("invalid cube demonstration")
            episodes.append(training_windows(obs.astype(np.float32), act.astype(np.float32)))
            seeds.append(int(demo.attrs["episode_seed"]))
    if (
        not seeds or len(set(seeds)) != len(seeds) or set(seeds) != policy._policies[task]._training_seeds[task]
        or file_digest(path) != entry["dataset_sha256"] or file_digest(index) != digest
    ):
        raise ValueError("cube bundle changed or training starts are inconsistent")
    metadata = {
        "bundle_sha256": digest, "dataset_sha256": entry["dataset_sha256"],
        "encoder_sha256": entry["features_sha256"], "reference_sha256": bundle["reference_sha256"],
        "excluded_starts": bundle["excluded_starts"], "reader_sha256": file_digest(Path(__file__)),
    }
    sources = [{"training_seeds": seeds, "audit_sha256": doc["sources"]}]
    return episodes, sources, entry["feature_layout"], metadata


def train(root: Path, task: str, output: Path, *, steps: int, seed: int):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if steps < 200 or seed < 0:
        raise ValueError("expected at least 200 updates and a nonnegative seed")
    episodes, sources, layout, metadata = read_export(root, task)
    _fit(episodes, sources, output, task=task, prediction_type="sample", steps=steps,
         seed=seed, layout=layout, cube_metadata=metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("task", choices=tuple(ROUTES))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2200)
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    train(args.bundle, args.task, args.out, steps=args.steps, seed=args.seed)
