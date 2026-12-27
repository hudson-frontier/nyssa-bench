"""Goal-frame regression for the final stage of PlugCharger behavior cloning."""

from pathlib import Path

import numpy as np

from nyssa_bench.policies.identity import file_digest

LAYOUT = "charger-insertion-v1"
WIDTH = 27
REGULARIZATION = 0.015


def encoder_digest():
    return file_digest(Path(__file__))


def insertion_state(raw):
    """Return measured goal-frame errors only for a raised charger near the socket."""
    from scipy.spatial.transform import Rotation

    tcp, charger, goal = [
        np.asarray(raw["extra"][key], float).reshape(7) for key in ("tcp_pose", "charger_pose", "goal_pose")
    ]
    joints = np.asarray(raw["agent"]["qpos"], float).reshape(9)
    if not np.isfinite(np.concatenate((tcp, charger, goal, joints))).all():
        raise ValueError("expected finite PlugCharger poses and joints")
    axes, target = [Rotation.from_quat(p[[4, 5, 6, 3]]) for p in (charger, goal)]
    offset = target.inv().apply(charger[:3] - goal[:3])
    relative = target.inv() * axes
    angle = relative.as_rotvec()
    if not (
        0.014 < joints[-2:].sum() < 0.049 and charger[2] > 0.044 and -0.006 < -offset[0] < 0.082
        and np.linalg.norm(offset[1:]) < 0.03 and np.linalg.norm(angle) < 0.29
    ):
        return None
    # Wrist displacement under a rigid rotation about the charger origin.
    wrist = target.inv().apply(tcp[:3] - charger[:3])
    shift = relative.inv().apply(wrist) - wrist
    return np.r_[offset, angle, shift], target


def design(values):
    x = np.atleast_2d(values)
    if x.ndim != 2 or x.shape[1] != 9 or not np.isfinite(x).all():
        raise ValueError("expected nine finite goal-frame measurements")
    gap, lateral, angle, shift = -x[:, 0], x[:, 1:3], x[:, 3:6], x[:, 6:9]
    radius = np.linalg.norm(lateral, axis=1)
    tilt = np.linalg.norm(angle, axis=1)
    # Resolve the teacher's alignment pause and the transition to insertion.
    near = gap < 0.047
    tight = (radius < 0.0017) & (tilt < 0.03)
    aligned = (radius < 0.0028) & (tilt < 0.06)
    return np.column_stack((
        np.ones(len(x)), lateral * 100, angle * 10, shift * 100,
        np.clip(1000 * lateral, -2, 2), np.clip(50 * angle, -2, 2),
        np.clip(100 * np.maximum(gap - 0.05, 0), 0, 2), np.clip(180 * (gap - 0.05), -1, 1),
        np.clip(300 * (gap - 0.016), -1, 1), np.clip(250 * gap, 0, 1),
        np.minimum(radius * 500, 1), np.minimum(tilt * 30, 1), tight, aligned, near,
        near & tight, near & aligned, (gap < 0.019) & tight, (gap < 0.019) & aligned,
    ))


def transform_command(command, rotation):
    """Rotate the two three-component command groups while preserving the gripper."""
    action = np.asarray(command)
    if action.shape != (7,) or action.dtype.kind not in "fiu" or not np.isfinite(action).all():
        raise ValueError("expected seven finite PlugCharger commands")
    return np.r_[rotation.apply(action[:3]), rotation.apply(action[3:6]), action[6]]


def predict(raw, weights):
    state = insertion_state(raw)
    if state is None:
        return None
    features, frame = state
    action = transform_command(design(features)[0] @ weights, frame)
    return np.clip(action, -1, 1).astype(np.float32)
