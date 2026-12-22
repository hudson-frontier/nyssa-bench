"""Collect PlugCharger demonstrations under the reference Cartesian controller."""

import numpy as np

from scripts.contact_pose_replay import (
    controller_bounds,
    normalized_pose_action,
    root_frame_delta,
)


def solve_plug_charger(env, *, seed, horizon, debug=False, vis=False):
    import sapien
    import trimesh
    from mani_skill.examples.motionplanning.base_motionplanner.utils import (
        compute_grasp_info_by_obb,
    )
    from scipy.spatial.transform import Rotation

    observation, _ = env.reset(seed=seed)
    backend = env.unwrapped
    arm = backend.agent.controller.controllers["arm"]
    low, high = controller_bounds(arm)
    obb = trimesh.primitives.Box(
        extents=np.asarray(backend._base_size) * 2,
        transform=backend.charger_base_pose.sp.to_transformation_matrix(),
    )
    approaching = np.array([0, 0, -1])
    grasp = compute_grasp_info_by_obb(
        obb, approaching=approaching,
        target_closing=backend.agent.tcp.pose.sp.to_transformation_matrix()[:3, 1],
        depth=0.025,
    )
    pickup = backend.agent.build_grasp_pose(approaching, grasp["closing"], grasp["center"])
    pickup = pickup * sapien.Pose(
        q=Rotation.from_euler("y", 15, degrees=True).as_quat(scalar_first=True)
    )
    approach = pickup * sapien.Pose([0, 0, -0.05])
    phase = "approach"
    closed_steps = 0
    insert_depth = 0.05
    for _ in range(horizon):
        extra = observation["extra"]
        tcp = extra["tcp_pose"][0].cpu().numpy()
        charger = sapien.Pose(*np.split(extra["charger_pose"][0].cpu().numpy(), [3]))
        goal = sapien.Pose(*np.split(extra["goal_pose"][0].cpu().numpy(), [3]))
        tcp_pose = sapien.Pose(tcp[:3], tcp[3:])
        if phase == "approach" and _near(tcp, approach):
            phase = "grasp"
        if phase == "grasp" and _near(tcp, pickup):
            phase = "close"
        if phase == "close" and closed_steps >= 8:
            phase = "lift"
            lift = sapien.Pose(tcp[:3] + [0, 0, 0.07], tcp[3:])
        if phase == "lift" and _near(tcp, lift):
            phase = "align"

        grip = 1
        if phase == "approach":
            target = approach
        elif phase in {"grasp", "close"}:
            target = pickup
            if phase == "close":
                closed_steps += 1
                grip = -1
        elif phase == "lift":
            target, grip = lift, -1
        else:
            grip = -1
            insertion = goal * sapien.Pose([-insert_depth, 0.0, 0.0])
            target = insertion * charger.inv() * tcp_pose
            if phase == "align" and _near(tcp, target, position=0.0015, orientation=0.025):
                phase = "insert"
            if phase == "insert":
                if _near(tcp, target, position=0.002, orientation=0.035):
                    insert_depth = max(0, insert_depth - 0.004)
                target = goal * sapien.Pose([-insert_depth, 0.0, 0.0]) * charger.inv() * tcp_pose

        delta = root_frame_delta(tcp, np.r_[target.p, target.q])
        delta[:3] = np.clip(delta[:3] * 0.85, -0.035, 0.035)
        action = np.r_[normalized_pose_action(delta, low, high, arm.config.rot_lower), grip]
        result = env.step(action.astype(np.float32))
        observation, _, terminated, truncated, info = result
        if bool(info["success"]) or bool(terminated) or bool(truncated):
            return result
    return result


def _near(tcp, target, *, position=0.004, orientation=0.08):
    error = root_frame_delta(tcp, np.r_[target.p, target.q])
    return np.linalg.norm(error[:3]) < position and np.linalg.norm(error[3:]) < orientation
