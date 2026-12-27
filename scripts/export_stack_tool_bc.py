"""Prepare one task's history-based BC checkpoint from audited Cartesian data."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from nyssa_bench.baselines.contact_features import CONTACT_LAYOUTS, ContactHistory
from nyssa_bench.baselines.pick_cube_features import PICK, PICK_LAYOUT, PickCubeHistory
from nyssa_bench.baselines.push_t_features import (
    PUSH_T,
    PUSH_T_LAYOUT,
    STICK_ACTIONS,
    PushTHistory,
)
from nyssa_bench.baselines.robomimic_bc import write_robomimic_bc_config
from nyssa_bench.baselines.stack_tool_features import (
    DIMENSION,
    LAYOUTS,
    STACK,
    ManipulationHistory,
)
from nyssa_bench.policies.identity import file_digest
from scripts import peg_training_delay
from scripts.collect_reference_planner_demos import REFERENCE, write_json
from scripts.inventory_reference_training import inventory

_LAYOUTS = {**LAYOUTS, **CONTACT_LAYOUTS, PICK: PICK_LAYOUT, PUSH_T: PUSH_T_LAYOUT}


def _history(task):
    if task == PUSH_T:
        return PushTHistory()
    if task == PICK:
        return PickCubeHistory()
    if task in CONTACT_LAYOUTS:
        return ContactHistory(task)
    return ManipulationHistory(task)


def _trajectories(bundle, reviewed):
    import h5py

    plan = json.loads((bundle / "plan.json").read_bytes())
    audit = json.loads((bundle / "conversion-audit.json").read_bytes())
    requests = peg_training_delay.read_requests(bundle, plan, hashes=audit["sha256"])
    contract = json.loads((bundle / "configuration.json").read_bytes())["pd_ee_delta_pose"]["action_space"]
    size = STICK_ACTIONS if reviewed["task_id"] == PUSH_T else 7
    if contract["shape"] != [size] or contract["low"] != [-1.0] * size or contract["high"] != [1.0] * size:
        raise ValueError(f"expected {size} normalized Cartesian commands")
    recording, = (bundle / "accepted").glob("*.h5")
    before = file_digest(recording)
    with h5py.File(recording) as handle:
        for row in reviewed["demonstrations"]:
            if before != row["recording_sha256"]:
                raise ValueError("recording differs from inventory")
            group = handle[row["trajectory_group"]]
            actions = group["actions"][:]
            n = len(actions)
            if actions.shape != (n, size) or not np.isfinite(actions).all():
                raise ValueError("invalid Cartesian training commands")
            seed = row["episode_seed"]
            if requests is not None:
                targets = peg_training_delay.requested_actions(requests[str(seed)], actions)
                if hashlib.sha256(targets.tobytes()).hexdigest() != row["requested_actions_sha256"]:
                    raise ValueError("requested actions differ from inventory")
            else:
                targets = actions
            if len(targets) != row.get("training_steps", row["control_steps"]) or np.abs(targets).max() > 1:
                raise ValueError("unexpected training targets")
            streams = {part: {k: v[:] for k, v in group["obs"][part].items()} for part in ("agent", "extra")}
            if any(len(v) != n + 1 for stream in streams.values() for v in stream.values()):
                raise ValueError("expected one initial observation and one successor per command")
            history = _history(reviewed["task_id"])
            observations = np.stack([
                history.encode({part: {k: v[t] for k, v in stream.items()} for part, stream in streams.items()})
                for t in range(len(targets) + 1)
            ])
            yield seed, observations, targets, row.get("delay_steps", 0)
    if file_digest(recording) != before:
        raise ValueError("recording changed during export")


def export(bundles: list[Path], output: Path, *, seed: int = 37):
    import h5py

    if output.exists():
        raise FileExistsError(output)
    review = inventory(REFERENCE, bundles)
    batches = {b["audit_sha256"]: b for b in review["batches"]}
    tasks = {b["task_id"] for b in batches.values()}
    if len(tasks) != 1 or not tasks <= _LAYOUTS.keys():
        raise ValueError(f"expected one task from {sorted(_LAYOUTS)}")
    task = tasks.pop()
    size = STICK_ACTIONS if task == PUSH_T else 7
    transform = {"format": "nyssa-action-minmax-v1", "shape": [size], "low": [-1.0] * size, "high": [1.0] * size}
    seeds, arrays, sources, audits = [], [], [], []
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "export"
        staged.mkdir()
        dataset = staged / f"{task}.hdf5"
        with h5py.File(dataset, "x") as handle:
            data = handle.create_group("data")
            data.attrs["env_args"] = json.dumps({"env_name": "NyssaFlat-v0", "type": 0, "env_kwargs": {}})
            data.attrs["nyssa_action_transform"] = json.dumps(transform)
            for folder in bundles:
                digest = file_digest(folder / "conversion-audit.json")
                if digest not in batches:
                    raise ValueError("audit differs from training inventory")
                record = batches.pop(digest)
                audits.append(digest)
                recording, = (folder / "accepted").glob("*.h5")
                sources.append(str(recording))
                for start, obs, actions, delay in _trajectories(folder, record):
                    n = len(actions)
                    demo = data.create_group(f"demo_{len(seeds)}")
                    demo.attrs.update(episode_seed=start, num_samples=n, task_id=task, delay_steps=delay)
                    demo["obs/flat"] = obs[:-1]
                    demo["next_obs/flat"] = obs[1:]
                    demo["actions"] = actions
                    demo["rewards"] = np.zeros(n, dtype=np.float32)
                    demo["dones"] = np.arange(n) == n - 1
                    seeds.append(start)
                    arrays.append(obs[:-1])
            if batches or len(seeds) != review["accepted"] or len(set(seeds)) != len(seeds):
                raise ValueError("incomplete or duplicated starts")
            values = np.concatenate(arrays)
            data.attrs["total"] = len(values)
        variance = values.astype(float).var(axis=0)
        if not variance.max() > 1e-12:
            raise ValueError("training inputs must vary")
        config = write_robomimic_bc_config(
            data=output / dataset.name, out=staged / "configs" / f"{task}_bc.json",
            output_dir=output / "checkpoints" / task, name=f"nyssa_{task}_bc",
            epochs=35 if task in (PICK, STACK, PUSH_T) or task in CONTACT_LAYOUTS else 30,
            batch_size=64, seed=seed, learning_rate=5e-4,
        )
        recipe = json.loads(config.read_bytes())
        recipe["train"]["cuda"] = False
        recipe["experiment"]["epoch_every_n_steps"] = 100
        write_json(config, recipe)
        write_json(staged / "task_robomimic_manifest.json", {
            "format": "nyssa-task-robomimic-export-v3", "sources": sources, "success_only": True,
            "feature_dim": DIMENSION, "reference_sha256": review["reference_sha256"], "audit_sha256": audits,
            "observation_quality": {task: {
                "feature_dim": DIMENSION, "steps": len(values), "steps_with_observation_payload": len(values),
                "observation_payload_coverage": 1.0, "active_feature_dimensions": int((variance > 1e-12).sum()),
                "feature_variance_max": float(variance.max()),
            }},
            "tasks": {task: {
                "feature_layout": _LAYOUTS[task],
                "features_sha256": file_digest(Path(_history(task).encode.__code__.co_filename)),
                "scipy": version("scipy"),
                "action_transform": transform, "training_episode_count": len(seeds), "training_episode_seeds": sorted(seeds),
                "config": str(output / "configs" / config.name), "hdf5": str(output / dataset.name),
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
