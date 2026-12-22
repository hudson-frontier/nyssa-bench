"""Convert root-frame poses into ManiSkill 3.0.1 Cartesian control commands."""

import numpy as np


def root_frame_delta(current, desired):
    """Return translation and XYZ Euler deltas in the controller's root frame."""
    from scipy.spatial.transform import Rotation

    before = Rotation.from_quat(current[3:], scalar_first=True)
    after = Rotation.from_quat(desired[3:], scalar_first=True)
    return np.r_[desired[:3] - current[:3], (after * before.inv()).as_euler("XYZ")]


def normalized_pose_action(delta, low, high, rotation_scale):
    if not np.isfinite(delta).all():
        raise ValueError("nonfinite Cartesian pose delta")
    translation = np.clip(2 * (delta[:3] - low) / (high - low) - 1, -1, 1)
    # ManiSkill 3.0.1 scales normalized XYZ Euler angles by rot_lower.
    rotation = delta[3:] / rotation_scale
    return np.r_[translation, rotation / max(1.0, np.linalg.norm(rotation))]


def controller_bounds(arm):
    config = arm.config
    if (
        config.frame != "root_translation:root_aligned_body_rotation"
        or not config.use_delta or not config.normalize_action or config.use_target
        or not np.isfinite(config.rot_lower) or config.rot_lower == 0
    ):
        raise ValueError("Cartesian route requires normalized deltas from the measured pose")
    return arm.action_space_low[:3].cpu().numpy(), arm.action_space_high[:3].cpu().numpy()
