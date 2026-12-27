"""State-only observations for StackCube and PullCubeTool BC checkpoints."""

from __future__ import annotations

from typing import Any

import numpy as np

STACK = "maniskill_stack_cube"
PULL = "maniskill_pull_cube_tool"
LAYOUTS = {STACK: "stack-history-v1", PULL: "pull-tool-v1"}
DIMENSION = 128


def _pose(extra, key):
    pose = np.asarray(extra[key], dtype=float).reshape(7)
    if not np.isfinite(pose).all() or not np.linalg.norm(pose[3:]):
        raise ValueError("expected a finite pose with a nonzero quaternion")
    return pose


def _rotation(pose):
    from scipy.spatial.transform import Rotation

    return Rotation.from_quat(pose[[4, 5, 6, 3]])


def _pull(tcp, tool, cube, q, v):
    from scipy.spatial.transform import Rotation

    wrist, axes = _rotation(tcp), _rotation(tool)
    # The task fixes the handle and hook dimensions in the tool frame.
    grasp = tool[:3] + axes.apply([0.065, 0, 0.003]) - tcp[:3]
    hover = grasp + axes.apply([0, 0, 0.055])
    tip = axes.apply([0.15, 0.05, 0]) + tool[:3] - cube[:3]
    behind = np.r_[0.04 - tip[0], -tip[1]]
    yaw = axes.inv().as_rotvec()
    offset = (axes * Rotation.from_euler("x", np.pi) * wrist.inv()).as_rotvec()
    height = tool[2]
    spread = q[-2:].sum()
    distance = np.linalg.norm(grasp)
    engaged = abs(spread - 0.05) < 0.014 and distance < 0.035
    return np.concatenate((
        q[:7] * 0.35, q[-2:] * 20, v[:7] * 0.15, v[-2:],
        grasp * 12, np.clip(grasp * 60, -2, 2), hover * 10, np.clip(hover * 55, -2, 2), offset * 5,
        yaw * 4, tool[:3] * 4, cube[:3] * 3, tcp[:3] * 3, behind * 8, np.clip(behind * 42, -2, 2),
        tip * 8, np.clip(tip * 25, -2, 2),
        [distance * 15, np.linalg.norm(hover) * 15, np.linalg.norm(behind) * 8,
         (0.145 - height) * 16, (0.027 - height) * 16, float(distance < 0.015), float(height > 0.072),
         float(engaged), (spread - 0.05) * 35, float(spread > 0.062), float(np.linalg.norm(behind) < 0.018),
         float(height < 0.042), float(tool[0] > 0.033)],
        axes.as_matrix()[:, :2].T.ravel(), wrist.as_matrix()[:, :2].T.ravel(),
        wrist.inv().apply(grasp) * 15, axes.inv().apply(cube[:3] - tool[:3]) * 6,
        np.clip(behind * 70, -1, 1), np.clip(offset * 20, -2, 2), np.clip(yaw * 18, -2, 2),
    ))


class ManipulationHistory:
    """Encode each observed control step exactly once and reset between episodes."""

    def __init__(self, task_id: str) -> None:
        if task_id not in LAYOUTS:
            raise ValueError("expected StackCube or PullCubeTool")
        self.task_id = task_id
        self._tcp: np.ndarray | None = None
        self._cube: np.ndarray | None = None
        self._high = 0.0
        self._closest: float | None = None

    def encode(self, raw: dict[str, Any]) -> np.ndarray:
        q, v = (np.asarray(raw["agent"][key], dtype=float).reshape(9) for key in ("qpos", "qvel"))
        if not np.isfinite(q).all() or not np.isfinite(v).all():
            raise ValueError("expected finite Panda joint measurements")
        extra = raw["extra"]
        tcp = _pose(extra, "tcp_pose")
        if self.task_id == STACK:
            row = self._stack(tcp, _pose(extra, "cubeA_pose"), _pose(extra, "cubeB_pose"), q, v)
        else:
            row = _pull(tcp, _pose(extra, "tool_pose"), _pose(extra, "cube_pose"), q, v)
        row = row.astype(np.float32)
        if not np.isfinite(row).all():
            raise ValueError("nonfinite BC observation features")
        return np.pad(row, (0, DIMENSION - len(row)))

    def _stack(self, tcp, cube, base, q, v):
        from scipy.spatial.transform import Rotation

        wrist = _rotation(tcp)
        yaw = _rotation(cube).as_euler("xyz")[2]
        # A quarter turn leaves the square faces equivalent.
        grasp_yaw = (yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
        angular = (Rotation.from_euler("z", grasp_yaw) * Rotation.from_euler("x", np.pi) * wrist.inv()).as_rotvec()
        relative = cube[:3] - tcp[:3]
        stack = base[:3] - cube[:3] + [0, 0, 0.04]
        width = np.abs(q[7:]).sum()
        motion = np.zeros(3) if self._tcp is None else tcp[:3] - self._tcp
        displacement = np.zeros(3) if self._cube is None else cube[:3] - self._cube
        self._high = max(float(cube[2]), self._high)
        self._tcp, self._cube = tcp[:3].copy(), cube[:3].copy()
        dxy = np.linalg.norm(relative[:2])
        gxy = np.linalg.norm(stack[:2])
        nearby = dxy < 0.014 and abs(relative[2] + 0.005) < 0.016
        grasped = 0.024 < width < 0.055 and np.linalg.norm(relative) < 0.030
        lifted = self._high > 0.072
        crossed = lifted and gxy < 0.012
        down = crossed and abs(stack[2]) < 0.007
        steady = down and np.linalg.norm(motion) < 0.008
        if lifted:
            self._closest = gxy if self._closest is None else min(gxy, self._closest)
        closest = 0.15 if self._closest is None else self._closest
        clear = stack + [0, 0, 0.047]
        elev = tcp[2] - 0.095
        return np.concatenate((
            q[:7] * 0.3, q[7:] * 22, v[:7] * 0.12, v[7:], relative * 20, np.clip(relative * 85, -2, 2),
            wrist.inv().apply(relative) * 20, angular * 1.5, np.clip(angular * 12, -2, 2),
            stack * 10, np.clip(stack * 80, -2, 2), clear * 15, np.clip(clear * 60, -2, 2),
            tcp[:3] * 4, cube[:3] * 4, base[:3] * 4, np.clip(motion * 45, -1.5, 1.5),
            np.clip(displacement * 45, -1.5, 1.5),
            [dxy * 18, gxy * 10, closest * 10, (width - 0.04) * 35, (cube[2] - 0.02) * 20,
             (tcp[2] - cube[2]) * 25, np.sin(4 * yaw), np.cos(4 * yaw), grasp_yaw,
             float(nearby), float(grasped), float(lifted), float(crossed), float(down), float(steady),
             self._high * 14, elev * 18, np.clip(elev * 50, -2, 2), np.linalg.norm(motion) * 45,
             float(closest < 0.009), float(self._high > 0.079), float(cube[2] > 0.04),
             float(width < 0.061), float(width < 0.071), float(nearby and width > 0.069), float(nearby and width < 0.060)],
            np.clip((relative + [0, 0, 0.065]) * 50, -2, 2), np.clip((relative + [0, 0, 0.005]) * 75, -2, 2),
            np.clip(stack[:2] * 150, -2, 2), [float(gxy < 0.008) * 2, float(abs(stack[2]) < 0.005) * 1.5],
        ))
