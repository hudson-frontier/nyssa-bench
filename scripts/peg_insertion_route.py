"""Collect PegInsertionSide demonstrations with the reference Cartesian controller."""

import numpy as np

from scripts.contact_pose_replay import (
    controller_bounds,
    normalized_pose_action,
    root_frame_delta,
)

INSERTION_LATERAL_OFFSET_M = -0.002
INSERTION_VERTICAL_OFFSET_M = 0.004
INSERTION_ADVANCE_M = 0.010
INSERTION_TRANSVERSE_TOLERANCE_M = 0.006
INSERTION_AXIAL_LAG_M = 0.014
INSERTION_ORIENTATION_TOLERANCE_RAD = 0.05
INSERTION_AXIAL_CORRECTION_LIMIT_M = 0.025
INSERTION_AXIAL_CORRECTION_GAIN = 0.06
INSERTION_TRANSVERSE_CORRECTION_LIMIT_M = 0.012
INSERTION_TRANSVERSE_CORRECTION_GAIN = 0.04
INSERTION_TRANSVERSE_MIN_LAG_M = 0.015
INSERTION_TRANSVERSE_MAX_LAG_M = 0.045


def solve_peg_insertion(env, *, seed, horizon, debug=False, vis=False):
    import sapien
    from mani_skill.examples.motionplanning.base_motionplanner.utils import (
        compute_grasp_info_by_obb,
        get_actor_obb,
    )

    observation, _ = env.reset(seed=seed)
    backend = env.unwrapped
    arm = backend.agent.controller.controllers["arm"]
    low, high = controller_bounds(arm)
    peg_half_length = float(observation["extra"]["peg_half_size"][0, 0])
    approaching = np.array([0, 0, -1])
    grasp = compute_grasp_info_by_obb(
        get_actor_obb(backend.peg), approaching=approaching,
        target_closing=backend.agent.tcp.pose.sp.to_transformation_matrix()[:3, 1],
        depth=0.025,
    )
    pickup = backend.agent.build_grasp_pose(approaching, grasp["closing"], grasp["center"])
    pickup = pickup * sapien.Pose([-max(0.05, peg_half_length / 2 + 0.01), 0, 0])
    approach = pickup * sapien.Pose([0, 0, -0.055])
    phase = "approach"
    lift = None
    insertion_gap = 0.13
    axial_correction = 0.0
    transverse_correction = np.zeros(2)

    for _ in range(horizon):
        extra = observation["extra"]
        tcp = extra["tcp_pose"][0].cpu().numpy()
        tcp_pose = sapien.Pose(tcp[:3], tcp[3:])
        peg_pose = backend.peg.pose.sp
        grasped = bool(backend.agent.is_grasping(backend.peg)[0])

        if phase == "approach" and _near(tcp, approach, 0.005, 0.10):
            phase = "grasp"
        if phase == "grasp" and grasped:
            phase = "lift"
            lift = sapien.Pose(tcp[:3] + [0, 0, 0.075], tcp[3:])
        if phase == "lift" and _near(tcp, lift, 0.005, 0.09):
            phase = "carry"

        grip = 1
        if phase == "approach":
            target = approach
        elif phase == "grasp":
            target = pickup
            if _near(tcp, pickup, 0.005, 0.10):
                grip = -1
        elif phase == "lift":
            target, grip = lift, -1
        else:
            grip = -1
            goal = backend.goal_pose.sp
            # The held peg settles slightly below the commanded pose during
            # insertion. Offset in the hole frame while retaining live pose feedback.
            clearance = 0.078 if phase == "carry" else INSERTION_VERTICAL_OFFSET_M
            if phase == "align" and grasped:
                head_at_hole = (backend.box_hole_pose.sp.inv() * backend.peg_head_pose.sp).p
                axial_correction = _axial_correction(head_at_hole, insertion_gap, axial_correction)
                transverse_correction = _transverse_correction(head_at_hole, insertion_gap, transverse_correction)
            waypoint = goal * sapien.Pose([
                -insertion_gap + axial_correction,
                INSERTION_LATERAL_OFFSET_M + transverse_correction[0],
                clearance + transverse_correction[1],
            ])
            target = waypoint * peg_pose.inv() * tcp_pose
            if phase == "carry" and _near(tcp, target, 0.010, 0.09):
                phase = "align"
            elif phase == "align" and grasped:
                rotation_error = root_frame_delta(tcp, np.r_[target.p, target.q])[3:]
                if _can_advance(head_at_hole, rotation_error, insertion_gap):
                    insertion_gap = max(-0.008, insertion_gap - INSERTION_ADVANCE_M)

        delta = root_frame_delta(tcp, np.r_[target.p, target.q])
        if phase == "align":
            delta[:3] = np.clip(delta[:3] * 0.40, -0.025, 0.025)
            delta[3:] *= 0.45
        else:
            delta[:3] = np.clip(delta[:3] * 0.75, -0.035, 0.035)
            delta[3:] *= 0.75
        action = np.r_[normalized_pose_action(delta, low, high, arm.config.rot_lower), grip]
        result = env.step(action.astype(np.float32))
        observation, _, terminated, truncated, info = result
        if bool(info["success"]) or bool(terminated) or bool(truncated):
            return result
    return result


def _can_advance(head_at_hole, rotation_error, insertion_gap):
    # Allow axial controller lag while the held peg is centered and oriented.
    return (
        np.linalg.norm(rotation_error) < INSERTION_ORIENTATION_TOLERANCE_RAD
        and abs(head_at_hole[1]) <= INSERTION_TRANSVERSE_TOLERANCE_M
        and abs(head_at_hole[2]) <= INSERTION_TRANSVERSE_TOLERANCE_M
        and head_at_hole[0] >= -insertion_gap - INSERTION_AXIAL_LAG_M
    )


def _axial_correction(head_at_hole, insertion_gap, previous):
    # Compensate persistent axial tracking lag while the peg is centered.
    if max(abs(head_at_hole[1]), abs(head_at_hole[2])) > INSERTION_TRANSVERSE_TOLERANCE_M:
        return previous * 0.9
    error = -insertion_gap - head_at_hole[0]
    return float(np.clip(previous + INSERTION_AXIAL_CORRECTION_GAIN * error, 0.0, INSERTION_AXIAL_CORRECTION_LIMIT_M))


def _transverse_correction(head_at_hole, insertion_gap, previous):
    # Correct transverse drift when forward progress stalls near the hole.
    lag = -insertion_gap - head_at_hole[0]
    if not INSERTION_TRANSVERSE_MIN_LAG_M < lag < INSERTION_TRANSVERSE_MAX_LAG_M:
        return previous
    return np.clip(
        previous - INSERTION_TRANSVERSE_CORRECTION_GAIN * np.asarray(head_at_hole[1:]),
        -INSERTION_TRANSVERSE_CORRECTION_LIMIT_M,
        INSERTION_TRANSVERSE_CORRECTION_LIMIT_M,
    )


def _near(tcp, target, position, orientation):
    error = root_frame_delta(tcp, np.r_[target.p, target.q])
    return np.linalg.norm(error[:3]) < position and np.linalg.norm(error[3:]) < orientation
