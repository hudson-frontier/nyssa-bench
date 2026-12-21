"""Independent CPU forward pass for the fixed three-task development pilot."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from nyssa_bench.baselines.lerobot_diffusion import TASK_IDS
from nyssa_bench.policies.diffusion_trace import audit_bundle
from nyssa_bench.policies.identity import file_digest


def _verify_inputs(root):
    pins = json.loads(
        Path(__file__)
        .with_name("diffusion_pilot_inputs.json")
        .read_text(encoding="utf8")
    )
    for name, expected in pins.items():
        path = root / name
        if not path.resolve().is_relative_to(root.resolve()) or file_digest(path) != expected:
            raise ValueError(f"pilot input changed: {name}")


def _check_config(config):
    required = {
        "type": "diffusion",
        "n_obs_steps": 2,
        "n_action_steps": 4,
        "horizon": 16,
        "noise_scheduler_type": "DDIM",
        "beta_schedule": "squaredcos_cap_v2",
        "num_train_timesteps": 20,
        "num_inference_steps": 10,
        "prediction_type": "epsilon",
        "clip_sample": True,
        "clip_sample_range": 1.0,
        "down_dims": [32, 64],
        "kernel_size": 5,
        "n_groups": 8,
        "diffusion_step_embed_dim": 32,
        "use_film_scale_modulation": True,
    }
    if any(config.get(k) != v for k, v in required.items()) or any(
        config["normalization_mapping"][k] != "IDENTITY"
        for k in ("ACTION", "STATE", "ENV")
    ):
        raise ValueError("unsupported pilot architecture or normalization")
    if (
        config["input_features"]["observation.state"]["shape"] != [18]
        or config["input_features"]["observation.environment_state"]["shape"] != [110]
        or config["output_features"]["action"]["shape"] != [7]
    ):
        raise ValueError("unexpected pilot feature layout")


def _predictor(folder):
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file

    _check_config(json.loads((folder / "config.json").read_text(encoding="utf8")))
    weights = load_file(str(folder / "model.safetensors"), device="cpu")

    def params(path):
        return tuple(
            weights["diffusion.unet." + path + "." + name]
            for name in ("weight", "bias")
        )

    def block(x, path):
        x = F.conv1d(x, *params(path + ".block.0"), padding=2)
        return F.mish(F.group_norm(x, 8, *params(path + ".block.1")))

    def residual(x, path, condition):
        h = block(x, path + ".conv1")
        scale, bias = (
            F.linear(F.mish(condition), *params(path + ".cond_encoder.1"))
            .unsqueeze(-1)
            .chunk(2, dim=1)
        )
        if x.size(1) != h.size(1):
            x = F.conv1d(x, *params(path + ".residual_conv"))
        return x + block(scale * h + bias, path + ".conv2")

    def cosine(t):
        return math.cos((t / 20 + 0.008) / 1.008 * math.pi / 2) ** 2

    beta = torch.tensor(
        [min(0.999, 1 - cosine(t + 1) / cosine(t)) for t in range(20)],
        dtype=torch.float32,
    )
    alpha = (1 - beta).cumprod(0)
    frequencies = torch.exp(torch.arange(16) * (-math.log(10000) / 15))

    @torch.inference_mode()
    def predict(history, generator):
        state = torch.as_tensor(history, dtype=torch.float32).reshape(1, 256)
        sample = torch.randn((1, 16, 7), generator=generator, dtype=torch.float32)
        for t in range(18, -1, -2):
            phase = frequencies * t
            embedding = torch.cat((phase.sin(), phase.cos())).unsqueeze(0)
            h = F.linear(embedding, *params("diffusion_step_encoder.1"))
            h = F.linear(F.mish(h), *params("diffusion_step_encoder.3"))
            cond = torch.cat((h, state), dim=1)
            x = sample.transpose(1, 2)
            for i in range(2):
                for j in range(2):
                    x = residual(x, f"down_modules.{i}.{j}", cond)
                if i == 0:
                    x = F.conv1d(x, *params("down_modules.0.2"), stride=2, padding=1)
            skip = x
            for j in range(2):
                x = residual(x, f"mid_modules.{j}", cond)
            x = torch.cat((x, skip), dim=1)
            for j in range(2):
                x = residual(x, f"up_modules.0.{j}", cond)
            x = F.conv_transpose1d(x, *params("up_modules.0.2"), stride=2, padding=1)
            eps = F.conv1d(block(x, "final_conv.0"), *params("final_conv.1")).transpose(
                1, 2
            )
            previous = alpha[t - 2] if t else torch.tensor(1.0)
            clean = ((sample - (1 - alpha[t]).sqrt() * eps) / alpha[t].sqrt()).clamp(
                -1, 1
            )
            sample = previous.sqrt() * clean + (1 - previous).sqrt() * eps
        return sample[0].numpy()

    return predict


def _error(expected, actual):
    a, b = np.asarray(expected), np.asarray(actual)
    if any(
        x.shape != (16, 7) or x.dtype.kind not in "fiu" or not np.isfinite(x).all()
        for x in (a, b)
    ):
        raise ValueError("invalid action trajectory")
    return float(np.max(np.abs(a.astype(float) - b.astype(float))))


def reproduce(root, task):
    import torch

    root = Path(root)
    audit_bundle(root, task)
    predict = _predictor(root / task)
    rows = {}
    for lane in ("clean", "shifted", "early_stop"):
        path = root / ("closed-loop-" + task) / lane / "chunk_trace.json"
        trace = json.loads(path.read_text(encoding="utf8"))
        errors = []
        for seed, episode in trace.items():
            generator = torch.Generator(device="cpu").manual_seed(int(seed))
            plans = episode["plans"]
            for step in sorted(plans, key=int):
                plan = plans[step]
                errors.append(
                    _error(plan["actions"], predict(plan["history"], generator))
                )
        rows[lane] = {
            "episodes": len(trace),
            "plans": len(errors),
            "max_abs_error": max(errors),
        }
    return rows


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    _verify_inputs(args.root)
    results = {task: reproduce(args.root, task) for task in TASK_IDS}
    _verify_inputs(args.root)
    print(json.dumps(results, indent=2, allow_nan=False))
    return int(
        any(
            row["max_abs_error"] > 1e-4
            for lanes in results.values()
            for row in lanes.values()
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
