"""Causal PickCube observations for behavior cloning."""

from typing import Any

import numpy as np

PICK = "maniskill_pick_cube"
PICK_LAYOUT = "pick-history-v1"


class PickCubeHistory:
    """Track tool and cube motion within a single grasp episode."""

    def __init__(self, task_id: str = PICK) -> None:
        if task_id != PICK:
            raise ValueError("expected PickCube")
        self.task_id = task_id
        self._tcp = None
        self._cube = None
        self._centered = False

    def encode(self, raw: dict[str, Any]) -> np.ndarray:
        from scipy.spatial.transform import Rotation

        extra = raw["extra"]
        tcp = np.asarray(extra["tcp_pose"], dtype=float).reshape(7)
        cube = np.asarray(extra["obj_pose"], dtype=float).reshape(7)
        goal = np.asarray(extra["goal_pos"], dtype=float).reshape(3)
        q, v = (np.asarray(raw["agent"][key], dtype=float).reshape(9) for key in ("qpos", "qvel"))
        held = np.asarray(extra["is_grasped"]).item()
        if type(held) is not bool or not np.isfinite(np.concatenate((tcp, cube, goal, q, v))).all():
            raise ValueError("PickCube requires a boolean grasp observation and finite poses and joints")
        wrist = Rotation.from_quat(tcp[[4, 5, 6, 3]])
        angular = (Rotation.from_euler("x", np.pi) * wrist.inv()).as_rotvec()
        width = q[-2:].sum()
        relative = cube[:3] - tcp[:3]
        delta = goal - cube[:3]
        plane = np.linalg.norm(relative[:2])
        distance = np.linalg.norm(delta)
        motion = np.zeros(3) if self._tcp is None else tcp[:3] - self._tcp
        cube_motion = np.zeros(3) if self._cube is None else cube[:3] - self._cube
        hover = relative + [0, 0, 0.060]
        close = relative + [0, 0, 0.005]
        centered = plane < 0.009 and abs(close[2]) < 0.012
        high = cube[2] > 0.045
        row = np.concatenate((
            q[:7] * 0.3, q[7:] * 22, v[:7] * 0.12, v[7:],
            relative * 15, np.clip(relative * 80, -2, 2), hover * 16, np.clip(hover * 60, -2, 2),
            close * 25, np.clip(close * 90, -2, 2),
            delta * 12, np.clip(delta * 50, -2, 2), goal * 4, cube[:3] * 4, tcp[:3] * 4, angular * 5,
            np.clip(motion * 55, -1.5, 1.5), np.clip(cube_motion * 55, -1.5, 1.5),
            [width * 25, (width - 0.04) * 25, plane * 20, distance * 15, np.linalg.norm(delta[:2]) * 15,
             float(centered), float(centered and self._centered) * 2, float(held) * 2, float(high),
             float(plane < 0.011), float(width < 0.055), float(distance < 0.020), float(held and not high),
             abs(close[2]) * 25, (cube[2] - 0.020) * 20, np.linalg.norm(v[:7]) * 0.2],
            np.clip(delta * 90, -2, 2) * float(held), np.clip(relative * 90, -2, 2) * float(not held),
            np.clip(angular * 22, -2, 2), np.clip((goal - tcp[:3]) * 20, -2, 2),
        )).astype(np.float32)
        if not np.isfinite(row).all():
            raise ValueError("nonfinite PickCube features")
        self._tcp, self._cube = tcp[:3].copy(), cube[:3].copy()
        self._centered = centered
        return np.pad(row, (0, 128 - len(row)))
