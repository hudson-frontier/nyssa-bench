"""Prepare a PushCube history checkpoint recipe from an audited training recording."""

import argparse
import json
from pathlib import Path

import numpy as np

from nyssa_bench.baselines.push_cube import PUSH_FEATURES, PUSH_LAYOUT, PushCubeHistory
from nyssa_bench.baselines.robomimic_bc import write_robomimic_bc_config
from nyssa_bench.policies.identity import file_digest
from nyssa_bench.policies.push_cube_bc import TASK_ID
from scripts.collect_reference_planner_demos import REFERENCE, write_json
from scripts.inventory_reference_training import inventory


def encode_trajectory(group, steps):
    fields = {"agent": ("qpos", "qvel"), "extra": ("tcp_pose", "obj_pose", "goal_pos")}
    streams = {part: {key: group[f"obs/{part}/{key}"][:] for key in keys} for part, keys in fields.items()}
    if any(len(v) != steps + 1 for stream in streams.values() for v in stream.values()):
        raise ValueError("expected the initial observation and one PushCube observation after each action")
    history = PushCubeHistory()
    return np.stack([
        history.encode({part: {key: v[t] for key, v in stream.items()} for part, stream in streams.items()})
        for t in range(steps + 1)
    ])


def export(bundle: Path, output: Path, *, seed: int = 37) -> None:
    import h5py

    review = inventory(REFERENCE, [bundle])
    batch, = review["batches"]
    if batch["task_id"] != TASK_ID:
        raise ValueError("expected an audited PushCube training bundle")
    recording, = (bundle / "accepted").glob("*.h5")
    live = json.loads((bundle / "configuration.json").read_bytes())["pd_ee_delta_pose"]
    transform = {"format": "nyssa-action-minmax-v1", "shape": [7], "low": [-1.0] * 7, "high": [1.0] * 7}
    if live["horizon_steps"] != 80 or any(live["action_space"][k] != transform[k] for k in ("shape", "low", "high")):
        raise ValueError("expected the 80-step PushCube Cartesian controller")
    episodes = batch["demonstrations"]
    source_hash = file_digest(recording)
    if not episodes or any(row["recording_sha256"] != source_hash for row in episodes):
        raise ValueError("PushCube recording differs from the audited input")
    output.mkdir(parents=True)
    dataset = output / f"{TASK_ID}.hdf5"
    observations = []
    with h5py.File(recording) as raw, h5py.File(dataset, "x") as result:
        data = result.create_group("data")
        data.attrs["env_args"] = json.dumps({"env_name": "NyssaFlat-v0", "type": 0, "env_kwargs": {}})
        data.attrs["nyssa_action_transform"] = json.dumps(transform)
        for i, row in enumerate(episodes):
            trajectory = raw[row["trajectory_group"]]
            n = row["control_steps"]
            features = encode_trajectory(trajectory, n)
            actions = trajectory["actions"][:]
            if actions.shape != (n, 7) or not np.isfinite(actions).all() or np.abs(actions).max() > 1:
                raise ValueError("expected bounded normalized PushCube commands")
            demo = data.create_group(f"demo_{i}")
            demo.attrs.update(num_samples=n, episode_seed=row["episode_seed"], task_id=TASK_ID)
            demo["obs/flat"] = features[:-1]
            demo["next_obs/flat"] = features[1:]
            demo["actions"] = actions
            demo["rewards"] = np.zeros(n, dtype=np.float32)
            demo["dones"] = np.arange(n) == n - 1
            observations.append(features[:-1])
        values = np.concatenate(observations)
        data.attrs["total"] = len(values)
    if file_digest(recording) != source_hash:
        raise ValueError("PushCube recording changed during export")
    variance = values.astype(float).var(axis=0)
    if not variance.max() > 1e-12:
        raise ValueError("PushCube training observations have no variation")
    config = write_robomimic_bc_config(
        data=dataset, out=output / "configs" / f"{TASK_ID}_bc.json", output_dir=output / "checkpoints" / TASK_ID,
        name="nyssa_push_history", epochs=20, batch_size=64, seed=seed, learning_rate=5e-4,
    )
    recipe = json.loads(config.read_bytes())
    recipe["train"]["cuda"] = False
    recipe["experiment"]["epoch_every_n_steps"] = 80
    write_json(config, recipe)
    write_json(output / "task_robomimic_manifest.json", {
        "format": "nyssa-task-robomimic-export-v3", "feature_dim": PUSH_FEATURES,
        "sources": [str(recording)], "success_only": True,
        "observation_quality": {TASK_ID: {
            "feature_dim": PUSH_FEATURES, "steps": len(values), "steps_with_observation_payload": len(values),
            "observation_payload_coverage": 1.0, "active_feature_dimensions": int((variance > 1e-12).sum()),
            "feature_variance_max": float(variance.max()),
        }},
        "tasks": {TASK_ID: {
            "action_transform": transform, "feature_layout": PUSH_LAYOUT, "training_episode_count": len(episodes),
            "training_episode_seeds": sorted(row["episode_seed"] for row in episodes),
            "hdf5": str(dataset), "config": str(config), "recording_sha256": source_hash,
            "reference_sha256": review["reference_sha256"], "audit_sha256": batch["audit_sha256"],
            "features_sha256": file_digest(Path(PushCubeHistory.encode.__code__.co_filename)),
            "dataset_sha256": file_digest(dataset), "config_sha256": file_digest(config),
        }},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=37)
    args = parser.parse_args()
    export(args.bundle, args.out, seed=args.seed)
