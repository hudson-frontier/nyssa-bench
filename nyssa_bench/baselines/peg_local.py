"""Ridge behavior cloning for the approach to the peg hole."""

from pathlib import Path

import numpy as np

from nyssa_bench.policies.identity import file_digest

LOCAL_LAYOUT = "peg-hole-frame-v1"
LOCAL_WIDTH = 19
REGULARIZATION = 0.25


def local_digest() -> str:
    return file_digest(Path(__file__))


def _axes(columns):
    first, second = columns[:, :3], columns[:, 3:6]
    return np.stack((first, second, np.cross(first, second)), axis=-1)


def local_inputs(observations):
    """Map clearance-v3 rows into hole-relative features and a world rotation."""
    x = np.atleast_2d(observations).astype(float)
    if x.ndim != 2 or x.shape[1] != 128 or not np.isfinite(x).all():
        raise ValueError("expected finite clearance-v3 observations")
    frame = _axes(x[:, 57:63])
    head = x[:, 24:27] / 16
    transverse = head[:, 1:]
    entry = head[:, 0] + x[:, 72] / 20
    angle = np.arccos(np.clip(x[:, 33], -1, 1))
    center = np.linalg.norm(transverse, axis=1)
    selected = (
        (x[:, 78] > 0) & (head[:, 0] > -0.147) & (head[:, 0] < 0.015)
        & (angle < 0.135) & (center < 0.023)
    )
    # Displacement of the wrist relative to the peg if the peg rotates into alignment.
    wrist = -np.einsum("nji,nj->ni", frame, x[:, 30:33] / 12)
    shift = np.einsum("nji,nj->ni", _axes(x[:, 33:39]), wrist) - wrist
    design = np.column_stack((
        np.ones(len(x)), head[:, 0] * 10, transverse * 100, shift * 100, x[:, [38, 35, 34]] * 10,
        x[:, 72:74], np.minimum(0, entry * 50), np.clip(entry * 80, -2, 2),
        np.minimum(2, center * 100), np.clip(-head[:, 0] * 40, 0, 2), (entry > 0).astype(float),
        np.clip((entry + 0.01) * 100, -1, 1), (np.max(abs(transverse), axis=1) < 0.003).astype(float),
    ))
    return selected, design, frame


def local_labels(commands, frames):
    """Project the two three-component command groups into the same basis."""
    return np.column_stack((
        np.einsum("nji,nj->ni", frames, commands[:, :3]),
        np.einsum("nji,nj->ni", frames, commands[:, 3:6]),
        commands[:, 6],
    ))


def local_prediction(flat, weights):
    """Return None outside the learned insertion stage."""
    selected, design, frame = local_inputs(flat)
    if not selected[0]:
        return None
    y = design[0] @ weights
    world = np.r_[frame[0] @ y[:3], frame[0] @ y[3:6], y[6]]
    if not np.isfinite(world).all():
        raise ValueError("nonfinite local peg command")
    return np.clip(world, -1, 1).astype(np.float32)
