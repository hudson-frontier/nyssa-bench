"""PushT observations shared by BC and Diffusion Policy."""

from typing import Any

import numpy as np

PUSH_T = "maniskill_push_t"
PUSH_T_LAYOUT = "push-t-history-v1"
STICK_ACTIONS = 6
STICK_JOINT_FEATURES = 14


class PushTHistory:
    """Encode the stick and block in world and block coordinates from observed poses."""

    def __init__(self, task_id: str = PUSH_T) -> None:
        if task_id != PUSH_T:
            raise ValueError("expected PushT")
        self.task_id = task_id
        self._previous = None

    def encode(self, raw: dict[str, Any], *, advance: bool = True) -> np.ndarray:
        from scipy.spatial.transform import Rotation

        agent, extra = raw["agent"], raw["extra"]
        q, velocity = (np.asarray(agent[key], dtype=float).reshape(7) for key in ("qpos", "qvel"))
        tcp, block = (np.asarray(extra[key], dtype=float).reshape(7) for key in ("tcp_pose", "obj_pose"))
        goal = np.asarray(extra["goal_pos"], dtype=float).reshape(3)
        if not np.isfinite(np.concatenate((q, velocity, tcp, block, goal))).all():
            raise ValueError("PushT requires finite joints and poses")
        wrist, axes = (Rotation.from_quat(p[[4, 5, 6, 3]]) for p in (tcp, block))
        position = np.stack((tcp[:3], block[:3]))
        previous, previous_axes = (position, axes) if self._previous is None else self._previous
        motion = (position - previous).ravel()
        turn = (axes * previous_axes.inv()).as_rotvec()
        offset = tcp[:3] - block[:3]
        target = goal - block[:3]
        local_tip = axes.inv().apply(offset)
        local_goal = axes.inv().apply(target)
        gap = np.linalg.norm(target[:2])
        distance = np.linalg.norm(offset[:2])
        # Keep joint positions and velocities first for the diffusion state input.
        values = np.concatenate((
            q * 0.35, velocity * 0.15, position.ravel() * 4, goal * 4,
            wrist.as_matrix()[:, :2].T.ravel(), axes.as_matrix()[:, :2].T.ravel(),
            offset * 6, target * 8, (goal - tcp[:3]) * 5,
            np.clip(offset * 14, -2, 2), np.clip(target * 40, -2, 2),
            local_tip * 6, np.clip(local_tip * 20, -2, 2),
            local_goal * 8, np.clip(local_goal * 35, -2, 2),
            np.clip(motion * 35, -2, 2), np.clip(turn * 8, -2, 2),
            offset[:2] / max(distance, 0.01), target[:2] / max(gap, 0.01),
            [distance * 5, gap * 8, min(2, gap * 50), min(2, tcp[2] * 40),
             np.linalg.norm(motion[3:]) * 50, np.linalg.norm(turn) * 5],
        )).astype(np.float32)
        if not np.isfinite(values).all():
            raise ValueError("nonfinite PushT features")
        if advance:
            self._previous = position, axes
        return np.pad(values, (0, 128 - values.size))
