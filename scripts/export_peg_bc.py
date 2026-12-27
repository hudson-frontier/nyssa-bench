"""Build a clearance-v3 RoboMimic BC export from the same requests as Diffusion Policy."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from nyssa_bench.baselines.peg_alignment import geometry_digest
from nyssa_bench.baselines.robomimic_bc import write_robomimic_bc_config
from nyssa_bench.policies.identity import file_digest
from scripts.collect_reference_planner_demos import REFERENCE, write_json
from scripts.inventory_reference_training import inventory
from scripts.train_peg_diffusion import (
    ACTION_SIZE,
    FEATURES,
    PEG_TASK,
    read_trajectories,
)

LAYOUT = "clearance-v3"


def export(bundles: list[Path], output: Path, *, seed: int = 37) -> None:
    import h5py

    if output.exists():
        raise FileExistsError(output)
    if not bundles or seed < 0:
        raise ValueError("expected training bundles and a nonnegative seed")
    audit = inventory(REFERENCE, bundles)
    batches = {record["audit_sha256"]: record for record in audit["batches"]}
    if any(batch["task_id"] != PEG_TASK for batch in batches.values()):
        raise ValueError("PegInsertionSide training bundles required")
    transform = {
        "format": "nyssa-action-minmax-v1", "shape": [ACTION_SIZE],
        "low": [-1.0] * ACTION_SIZE, "high": [1.0] * ACTION_SIZE,
    }
    sources, records, seeds, values = [], [], [], []
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "export"
        staged.mkdir()
        dataset = staged / f"{PEG_TASK}.hdf5"
        with h5py.File(dataset, "x") as handle:
            data = handle.create_group("data")
            data.attrs["env_args"] = json.dumps({"env_name": "NyssaFlat-v0", "type": 0, "env_kwargs": {}})
            data.attrs["nyssa_action_transform"] = json.dumps(transform)
            for bundle in bundles:
                episodes, source = read_trajectories(bundle, layout=LAYOUT)
                reviewed = batches.pop(source["audit_sha256"], None)
                if reviewed is None or sorted(source["training_seeds"]) != sorted(
                    d["episode_seed"] for d in reviewed["demonstrations"]
                ):
                    raise ValueError("PegInsertionSide inputs changed after inventory")
                recording, = (bundle / "accepted").glob("*.h5")
                if file_digest(recording) != source["recording_sha256"]:
                    raise ValueError("PegInsertionSide recording changed during export")
                sources.append(str(recording))
                records.append(source)
                for start, (observations, targets) in zip(source["training_seeds"], episodes, strict=True):
                    n = len(targets)
                    if (
                        observations.shape != (n + 1, FEATURES) or not np.isfinite(observations).all()
                        or targets.shape != (n, ACTION_SIZE) or not np.isfinite(targets).all()
                        or n == 0 or np.abs(targets).max() > 1
                    ):
                        raise ValueError("invalid PegInsertionSide observation or target sequence")
                    demo = data.create_group(f"demo_{len(seeds)}")
                    demo.attrs.update(num_samples=n, episode_seed=start, task_id=PEG_TASK,
                                      delay_steps=source.get("delay_steps", 0))
                    demo["obs/flat"] = observations[:-1]
                    demo["next_obs/flat"] = observations[1:]
                    demo["actions"] = targets
                    demo["rewards"] = np.zeros(n, dtype=np.float32)
                    demo["dones"] = np.arange(n) == n - 1
                    seeds.append(start)
                    values.append(observations[:-1])
            if batches or not seeds or len(seeds) != len(set(seeds)) or len(seeds) != audit["accepted"]:
                raise ValueError("expected unique, complete PegInsertionSide training starts")
            features = np.concatenate(values)
            data.attrs["total"] = len(features)
        variance = features.astype(float).var(axis=0)
        if not variance.max() > 1e-12:
            raise ValueError("PegInsertionSide training observations have no variation")
        config = write_robomimic_bc_config(
            data=output / dataset.name, out=staged / "configs" / f"{PEG_TASK}_bc.json",
            output_dir=output / "checkpoints" / PEG_TASK, name=f"nyssa_{PEG_TASK}_bc",
            epochs=35, batch_size=64, seed=seed, learning_rate=5e-4,
        )
        recipe = json.loads(config.read_bytes())
        recipe["train"]["cuda"] = False
        recipe["experiment"]["epoch_every_n_steps"] = 120
        write_json(config, recipe)
        write_json(staged / "task_robomimic_manifest.json", {
            "format": "nyssa-task-robomimic-export-v3", "sources": sources, "training_bundles": records,
            "feature_dim": FEATURES, "success_only": True,
            "observation_quality": {PEG_TASK: {
                "feature_dim": FEATURES, "steps": len(features), "steps_with_observation_payload": len(features),
                "observation_payload_coverage": 1.0, "active_feature_dimensions": int((variance > 1e-12).sum()),
                "feature_variance_max": float(variance.max()),
            }},
            "tasks": {PEG_TASK: {
                "feature_layout": LAYOUT, "features_sha256": geometry_digest(LAYOUT),
                "training_episode_count": len(seeds), "training_episode_seeds": sorted(seeds),
                "action_transform": transform, "reference_sha256": audit["reference_sha256"],
                "hdf5": str(output / dataset.name), "config": str(output / "configs" / config.name),
                "dataset_sha256": file_digest(dataset), "config_sha256": file_digest(config),
            }},
        })
        staged.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundles", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=37)
    args = parser.parse_args()
    export(args.bundles, args.out, seed=args.seed)
