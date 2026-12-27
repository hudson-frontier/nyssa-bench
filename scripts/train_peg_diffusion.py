"""Fit a CPU LeRobot Diffusion Policy from replay-approved PegInsertionSide bundles."""

from __future__ import annotations

import argparse
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from nyssa_bench.baselines.lerobot_diffusion import (
    ACTION_SIZE,
    EXECUTION,
    FEATURES,
    HISTORY,
    PEG_TASK,
    PREDICTION,
    PROPRIOCEPTION,
)
from nyssa_bench.baselines.peg_alignment import encode_peg, geometry_digest
from nyssa_bench.policies.identity import file_digest
from scripts import peg_training_delay
from scripts.audit_reference_planner_demos import (
    load_metadata,
    read_json,
    trajectory_outcome,
    validate_train_seeds,
)
from scripts.collect_reference_planner_demos import write_json

LAYOUT = "contact-v2"


def training_windows(observations, actions):
    """Include the previous command, padding only within the same episode."""
    if len(observations) != len(actions) or not len(actions):
        raise ValueError("expected one pre-action observation per command")
    indices = np.arange(len(actions))[:, None]
    history = np.maximum(indices + np.arange(1 - HISTORY, 1), 0)
    future = np.clip(indices + np.arange(1 - HISTORY, 1 - HISTORY + PREDICTION), 0, len(actions) - 1)
    return observations[history], actions[future]


def read_trajectories(root: Path, *, layout: str = LAYOUT):
    """Read aligned T+1 observations and T teacher requests from one training bundle."""
    import h5py

    audit_path = root / "conversion-audit.json"
    audit = read_json(audit_path)
    plan = read_json(root / "plan.json")
    validate_train_seeds(plan)
    if (
        plan["partition"] != "train" or audit["partition"] != "train"
        or plan["task_id"] != PEG_TASK or audit["task_id"] != PEG_TASK
        or plan["env_id"] != "PegInsertionSide-v1" or plan["robot_uid"] != "panda_wristcam"
        or plan["target_controller"] != "pd_ee_delta_pose" or plan["horizon_steps"] != 200
    ):
        raise ValueError("expected a PegInsertionSide training bundle at the reference controller and horizon")
    if [row["seed"] for row in audit["attempts"]] != plan["seeds"]:
        raise ValueError("audit attempts differ from the training plan")
    accepted = {row["seed"]: row for row in audit["attempts"] if row["exclusions"] == []}
    if not accepted or len(accepted) != audit["accepted_count"]:
        raise ValueError("inconsistent or empty accepted demonstration set")
    files = [path for path in (root / "accepted").glob("*.h5") if path.is_file()]
    if len(files) != 1:
        raise ValueError("expected one accepted HDF5 recording")
    recording = files[0]
    for path in (root / "plan.json", root / "configuration.json", recording, recording.with_suffix(".json")):
        if file_digest(path) != audit["sha256"].get(path.relative_to(root).as_posix()):
            raise ValueError(f"training input differs from its audit: {path.name}")
    document, rows = load_metadata(recording, plan, plan["target_controller"])
    requests = peg_training_delay.read_requests(root, plan, hashes=audit["sha256"])
    peg_training_delay.check_sidecar(document, requests)
    if document.get("nyssa_partition") != "train" or rows.keys() != accepted.keys():
        raise ValueError("accepted recording differs from the training audit")
    config = read_json(root / "configuration.json")[plan["target_controller"]]
    space = config["action_space"]
    if (
        config["robot_uid"] != plan["robot_uid"] or config["controller"] != plan["target_controller"]
        or config["control_hz"] != 20 or space.get("shape") != [ACTION_SIZE]
        or space.get("low") != [-1.0] * ACTION_SIZE or space.get("high") != [1.0] * ACTION_SIZE
    ):
        raise ValueError("expected seven normalized commands at 20 Hz")
    episodes = []
    with h5py.File(recording) as handle:
        for seed, row in rows.items():
            name = f"traj_{row['episode_id']}"
            if accepted[seed]["replay_group"] != name:
                raise ValueError("accepted episode ID differs from the audited replay")
            trajectory = handle[name]
            length, _, bounded = trajectory_outcome(trajectory, row, space)
            if not bounded or not row["success"] or length > plan["horizon_steps"]:
                raise ValueError("accepted replay must finish successfully within the action bounds and horizon")
            streams = {part: {key: values[:] for key, values in trajectory[f"obs/{part}"].items()}
                       for part in ("agent", "extra")}
            if any(len(values) != length + 1 for fields in streams.values() for values in fields.values()):
                raise ValueError("replay observations and actions are misaligned")
            targets = trajectory["actions"][:].astype(np.float32)
            if requests is not None:
                targets = peg_training_delay.requested_actions(requests[str(seed)], trajectory["actions"][:])
                if not len(targets):
                    raise ValueError("no requested PegInsertionSide action reached the actuator")
            observations = np.stack([
                encode_peg(
                    {part: {key: values[i] for key, values in fields.items()} for part, fields in streams.items()},
                    layout=layout,
                )
                for i in range(len(targets) + 1)
            ])
            episodes.append((observations, targets))
    return episodes, {
        "audit_sha256": file_digest(audit_path), "recording_sha256": file_digest(recording),
        "training_seeds": list(rows),
        **({"delay_steps": peg_training_delay.DELAY, "requests_sha256": audit["sha256"][peg_training_delay.LEDGER]}
           if requests is not None else {}),
    }


def read_batch(root: Path, *, layout: str = LAYOUT):
    episodes, record = read_trajectories(root, layout=layout)
    return [training_windows(obs[:-1], actions) for obs, actions in episodes], record


def train(bundles: list[Path], output: Path, *, prediction_type: str, steps: int, seed: int, layout: str = LAYOUT):
    import torch
    from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

    if layout not in ("contact-v2", "clearance-v3"):
        raise ValueError("unsupported PegInsertionSide training layout")
    if not bundles or steps < 200 or seed < 0:
        raise ValueError("training requires bundles, at least 200 updates and a nonnegative seed")
    if output.exists():
        raise FileExistsError(output)
    records, episodes, seeds = [], [], set()
    for bundle in bundles:
        batch, record = read_batch(bundle, layout=layout)
        if seeds.intersection(record["training_seeds"]):
            raise ValueError("training bundles repeat an episode seed")
        seeds.update(record["training_seeds"])
        episodes.extend(batch)
        records.append(record)
    # Reproduce the lexicographic demo_N order of the original HDF5 export.
    order = sorted(range(len(episodes)), key=lambda i: f"demo_{i}")
    observations = torch.from_numpy(np.concatenate([episodes[i][0] for i in order]))
    actions = torch.from_numpy(np.concatenate([episodes[i][1] for i in order]))
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    config = DiffusionConfig(
        device="cpu", n_obs_steps=HISTORY, horizon=PREDICTION, n_action_steps=EXECUTION,
        down_dims=(64, 96), diffusion_step_embed_dim=64, num_train_timesteps=50, num_inference_steps=16,
        prediction_type=prediction_type, noise_scheduler_type="DDIM", crop_shape=None,
        input_features={
            "observation.state": PolicyFeature(FeatureType.STATE, (PROPRIOCEPTION,)),
            "observation.environment_state": PolicyFeature(FeatureType.ENV, (FEATURES - PROPRIOCEPTION,)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (ACTION_SIZE,))},
        normalization_mapping={key: NormalizationMode.IDENTITY for key in ("STATE", "ENV", "ACTION")},
    )
    model = DiffusionPolicy(config)
    optimizer = torch.optim.AdamW(model.get_optim_params(), lr=3e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=5e-5)
    ema = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.995),
    )
    batch_size = 32
    mask = torch.zeros(batch_size, PREDICTION, dtype=torch.bool)
    for step in range(1, steps + 1):
        rows = torch.randint(len(observations), (batch_size,))
        sample = observations[rows]
        loss, _ = model({"observation.state": sample[:, :, :PROPRIOCEPTION],
                         "observation.environment_state": sample[:, :, PROPRIOCEPTION:],
                         "action": actions[rows], "action_is_pad": mask})
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if step >= 200:
            ema.update_parameters(model)
        if step == 1 or step % 250 == 0:
            print(f"update {step}/{steps}, loss {float(loss.detach()):.6f}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "checkpoint"
        checkpoint = staged / PEG_TASK
        ema.module.eval().save_pretrained(checkpoint)
        write_json(checkpoint / "training.json", {
            "scope": "development", "task": PEG_TASK, "layout": layout, "prediction_type": prediction_type,
            "seed": seed, "steps": steps, "batch_size": batch_size, "device": "cpu", "ema": 0.995,
            "training_demos": len(seeds), "windows": len(observations), "sources": records,
            "training_script_sha256": file_digest(Path(__file__)),
            "geometry_sha256": geometry_digest(layout),
            "packages": {name: version(name) for name in ("torch", "lerobot", "diffusers", "numpy", "h5py")},
        })
        hashes = {name: file_digest(checkpoint / name) for name in ("config.json", "training.json", "model.safetensors")}
        write_json(staged / "parity.json", {"models": {PEG_TASK: {"sha256": hashes}}})
        staged.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundles", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prediction-type", choices=("sample", "epsilon"), default="sample")
    parser.add_argument("--layout", choices=("contact-v2", "clearance-v3"), default=LAYOUT)
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    train(args.bundles, args.out, prediction_type=args.prediction_type, steps=args.steps, seed=args.seed, layout=args.layout)
