"""Geometry features for PegInsertionSide state-based imitation."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np


PEG_INSERTION_FEATURES = 128
PegFeatureLayout = Literal["relative-v1", "contact-v2"]


def _rotation(pose: np.ndarray) -> np.ndarray:
    quaternion = pose[3:]
    length = np.linalg.norm(quaternion)
    if not np.isfinite(length) or length == 0:
        raise ValueError("PegInsertionSide poses require a finite nonzero quaternion")
    w, x, y, z = quaternion / length
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def peg_insertion_features(raw: dict[str, Any], *, layout: PegFeatureLayout = "relative-v1") -> np.ndarray:
    """Encode gripper-to-tail and peg-to-hole geometry from the state observation."""
    agent, extra = raw["agent"], raw["extra"]
    qpos = np.asarray(agent["qpos"], dtype=float).reshape(9)
    qvel = np.asarray(agent["qvel"], dtype=float).reshape(9)
    peg, tcp, hole = (
        np.asarray(extra[key], dtype=float).reshape(7)
        for key in ("peg_pose", "tcp_pose", "box_hole_pose")
    )
    size = np.asarray(extra["peg_half_size"], dtype=float).reshape(3)
    radius = float(np.asarray(extra["box_hole_radius"], dtype=float).item())
    peg_axes, tcp_axes, hole_axes = (_rotation(pose) for pose in (peg, tcp, hole))

    # The grasp point stays toward the tail and inside the peg's extent.
    tail_offset = min(size[0] - 0.012, max(0.05, size[0] * 0.5 + 0.01))
    tail_from_tcp = peg[:3] - peg_axes[:, 0] * tail_offset - tcp[:3]
    head = peg[:3] + peg_axes[:, 0] * size[0]
    head_in_hole = hole_axes.T @ (head - hole[:3])
    if layout == "relative-v1":
        peg_in_hole = hole_axes.T @ (peg[:3] - hole[:3])
        features = np.concatenate((
            qpos[:7], qpos[7:] * 25, qvel[:7] * 0.25, qvel[7:],
            tail_from_tcp * 12, tcp_axes.T @ tail_from_tcp * 12,
            (peg[:3] - tcp[:3]) * 12, peg_in_hole * 12, head_in_hole * 12,
            (hole[:3] - tcp[:3]) * 12, peg[:3] * 5, hole[:3] * 5, tcp[:3] * 5,
            peg_axes[:, :2].T.ravel(), tcp_axes[:, :2].T.ravel(), hole_axes[:, :2].T.ravel(),
            (tcp_axes.T @ peg_axes)[:, :2].T.ravel(), (hole_axes.T @ peg_axes)[:, :2].T.ravel(),
            size * 20, [radius * 20, (peg[2] - size[2]) * 20, np.linalg.norm(tail_from_tcp) * 12],
        ))
    elif layout == "contact-v2":
        # The grasp estimate uses only policy-visible finger width and poses.
        width_error = np.abs(qpos[-2:]).sum() - 2 * size[1]
        lift = peg[2] - size[2]
        held = abs(width_error) < 0.012 and lift > 0.018 and np.linalg.norm(peg[:3] - tcp[:3]) < size[0] + 0.035
        features = np.concatenate((
            qpos[:7], qpos[7:] * 22, qvel[:7] * 0.20, qvel[7:],
            tail_from_tcp * 14, tcp_axes.T @ tail_from_tcp * 14, head_in_hole * 16,
            (hole[:3] - tcp[:3]) * 12, (peg[:3] - tcp[:3]) * 12,
            (hole_axes.T @ peg_axes)[:, :2].T.ravel(), (tcp_axes.T @ peg_axes)[:, :2].T.ravel(),
            tcp_axes[:, :2].T.ravel(), peg_axes[:, :2].T.ravel(), hole_axes[:, :2].T.ravel(),
            peg[:3] * 6, hole[:3] * 6, tcp[:3] * 6, size * 20,
            [radius * 20, lift * 12, width_error * 45, float(held),
             np.linalg.norm(tail_from_tcp[:2]) * 20, np.linalg.norm(head_in_hole[1:]) * 30],
        ))
    else:
        raise ValueError(f"unknown PegInsertionSide feature layout: {layout!r}")
    if not np.isfinite(features).all():
        raise ValueError("PegInsertionSide geometry features must be finite")
    return np.pad(features, (0, PEG_INSERTION_FEATURES - len(features))).astype(np.float32)


def peg_insertion_observation(
    observation: dict[str, Any], *, layout: PegFeatureLayout = "relative-v1",
) -> dict[str, Any]:
    return {**observation, "raw": peg_insertion_features(observation["raw"], layout=layout)}
