"""Episode-local PushCube geometry shared by training and deployment."""

from __future__ import annotations

from typing import Any

import numpy as np

PUSH_FEATURES = 128
PUSH_LAYOUT = "push-history-v1"


def _orientation_error(quaternion: np.ndarray) -> np.ndarray:
    """Shortest rotation from the current wrist to a downward-facing gripper."""
    w, x, y, z = quaternion
    # Multiply a half turn about X by the conjugate of the observed quaternion.
    c = np.cos(np.pi / 2)
    delta = np.array([x + c * w, w - c * x, z - c * y, -y - c * z])
    norm = np.linalg.norm(delta)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("PushCube requires a nonzero wrist quaternion")
    delta /= norm
    if delta[np.flatnonzero(delta)[0]] < 0:
        delta *= -1
    sine = np.linalg.norm(delta[1:])
    scale = 2 * np.arctan2(sine, delta[0]) / sine if sine else 2.0
    return delta[1:] * scale


class PushCubeHistory:
    """Encode one state per control step. Reset before the first state of each episode."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._initial: np.ndarray | None = None
        self._cube: np.ndarray | None = None
        self._tcp: np.ndarray | None = None
        self._minimum_z = float("inf")

    def encode(self, raw: dict[str, Any]) -> np.ndarray:
        agent, extra = raw["agent"], raw["extra"]
        tcp = np.asarray(extra["tcp_pose"], dtype=float).reshape(7)
        cube = np.asarray(extra["obj_pose"], dtype=float).reshape(7)
        goal = np.asarray(extra["goal_pos"], dtype=float).reshape(3)
        q = np.asarray(agent["qpos"], dtype=float).reshape(9)
        v = np.asarray(agent["qvel"], dtype=float).reshape(9)
        if not np.isfinite(np.concatenate((tcp, cube, goal, q, v))).all():
            raise ValueError("PushCube state must be finite")
        orientation = _orientation_error(tcp[3:])
        relative = cube[:3] - tcp[:3]
        planar = goal[:2] - cube[:2]
        behind = relative[:2] - [0.068, 0.0]
        distance = np.linalg.norm(behind)
        initial = cube[:3] if self._initial is None else self._initial
        previous = cube[:3] if self._cube is None else self._cube
        tool = tcp[:3] if self._tcp is None else self._tcp
        # The wrist can rebound after descent. Keep the lowest measured height
        # so a rebound does not look like an unfinished approach.
        minimum = min(self._minimum_z, float(tcp[2]))
        low = float(minimum < 0.034)
        row = np.concatenate((
            q[:7] * 0.3, q[7:] * 25, v[:7] * 0.12, v[7:],
            relative * 10, np.clip(relative * 40, -2, 2), planar * 10,
            (goal - tcp[:3]) * 8, behind * 20, np.clip(behind * 60, -2, 2),
            [distance * 15, (0.08 - tcp[2]) * 20, (0.024 - tcp[2]) * 22,
             float(distance < 0.02), low, q[7:].sum() * 20, abs(behind[1]) * 25],
            orientation * 3, cube[:3] * 4, tcp[:3] * 4, goal * 4,
            np.clip((tcp[:3] - tool) * 45, -1.5, 1.5),
            np.clip((cube[:3] - previous) * 50, -1.5, 1.5),
            np.clip((cube[:3] - initial) * 18, -1.5, 1.5),
            [2.5 * low, np.clip((minimum - 0.034) * 60, -1.5, 1.5)],
        )).astype(np.float32)
        if not np.isfinite(row).all():
            raise ValueError("PushCube features must be finite")
        self._minimum_z = minimum
        self._initial = initial.copy()
        self._cube = cube[:3].copy()
        self._tcp = tcp[:3].copy()
        return np.pad(row, (0, PUSH_FEATURES - len(row)))
