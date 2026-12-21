"""Recompute RoboMimic BC actions for the two frozen PickCube pilot checkpoints."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from nyssa_bench.baselines.features import flatten_observation
from scripts.pickcube_checkpoint_pilot import CONDITIONS, EPISODES, audit

WEIGHTS = {
    "baseline": "af62d3e58076c1962e4b0caa3050bb224b593d7e53de9e70746340a8b5498eb5",
    "candidate": "798bfe6fe23b3e6462077f48568da2a6a1d70b8507cd4817936753fc47a4cbd9",
}


def predict(weights, features):
    import torch
    from torch.nn.functional import linear

    x = torch.as_tensor(features, dtype=torch.float32)
    for layer in ("mlp._model.0", "mlp._model.2", "decoder.nets.action"):
        prefix = "policy.nets." + layer
        x = linear(x, weights[prefix + ".weight"], weights[prefix + ".bias"])
        x = x.tanh() if layer.endswith("action") else x.relu()
    return x.numpy()


def compare(steps, predictions, delay):
    if (
        not steps
        or predictions.shape != (len(steps), 7)
        or not np.isfinite(predictions).all()
    ):
        raise ValueError("invalid BC output")
    proposals = np.array([s["info"]["proposed_action"] for s in steps], dtype=float)
    executed = np.array([s["action"] for s in steps], dtype=float)
    expected = np.zeros_like(predictions)
    if len(steps) > delay:
        expected[delay:] = predictions[: len(steps) - delay]
    errors = []
    for actual, target in ((proposals, predictions), (executed, expected)):
        if actual.shape != target.shape or not np.isfinite(actual).all():
            raise ValueError("invalid recorded action")
        errors.append(float(np.max(np.abs(actual - target))))
    if max(errors) > 1e-6:
        raise ValueError(f"BC action mismatch: proposal and execution errors {errors}")
    return max(errors)


def load_weights(root, role):
    import torch

    data = (root / "inputs" / role / "maniskill_pick_cube.pth").read_bytes()
    if hashlib.sha256(data).hexdigest() != WEIGHTS[role]:
        raise ValueError("unexpected BC checkpoint")
    return torch.load(io.BytesIO(data), weights_only=True, map_location="cpu")["model"]


def replay(root):
    audit(root)
    rows = {}
    for role in WEIGHTS:
        weights = load_weights(root, role)
        for condition in CONDITIONS:
            name = f"{role}-{condition}"
            errors = []
            count = 0
            with (root / name / "episodes.jsonl").open(encoding="utf8") as source:
                for line in source:
                    ep = json.loads(line)
                    steps = ep["steps"]
                    features = []
                    for step in steps:
                        obs = step["observation"]
                        space = obs["action_space"]
                        if (
                            ep["task_id"] != "maniskill_pick_cube"
                            or space["shape"] != [7]
                            or space["low"] != [-1] * 7
                            or space["high"] != [1] * 7
                        ):
                            raise ValueError("unexpected task or action bounds")
                        features.append(flatten_observation(obs, 128))
                    if not features or not np.isfinite(features).all():
                        raise ValueError("invalid BC input")
                    predictions = predict(weights, np.stack(features))
                    errors.append(
                        compare(steps, predictions, 2 if condition == "shifted" else 0)
                    )
                    count += len(steps)
            if len(errors) != EPISODES:
                raise ValueError("incomplete pilot")
            rows[name] = {"commands": count, "max_abs_error": max(errors)}
    return rows


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    torch.set_num_threads(1)
    print(json.dumps(replay(parser.parse_args().bundle), indent=2))
