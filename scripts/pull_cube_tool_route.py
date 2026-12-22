"""Collect PullCubeTool demonstrations in the reference Cartesian controller."""

import numpy as np

from scripts.contact_pose_replay import (
    controller_bounds,
    normalized_pose_action,
    root_frame_delta,
)


def solve_pull_cube_tool(env, *, seed, horizon, debug=False, vis=False):
    import sapien

    observation, _ = env.reset(seed=seed)
    backend = env.unwrapped
    arm = backend.agent.controller.controllers["arm"]
    low, high = controller_bounds(arm)
    phase = "approach"
    grasp_pose = None
    lift_pose = None
    hook_x = backend.handle_length - backend.hook_length

    for _ in range(horizon):
        extra = observation["extra"]
        tcp = extra["tcp_pose"][0].cpu().numpy()
        cube = extra["cube_pose"][0, :3].cpu().numpy()
        tool_data = extra["tool_pose"][0].cpu().numpy()
        tool = sapien.Pose(tool_data[:3], tool_data[3:])
        tcp_pose = sapien.Pose(tcp[:3], tcp[3:])
        grasped = bool(backend.agent.is_grasping(backend.l_shape_tool)[0])

        if phase == "approach":
            grasp_pose = tool * sapien.Pose([0.065, 0, 0.003], [0, 1, 0, 0])
            target = sapien.Pose(grasp_pose.p + [0, 0, 0.055], grasp_pose.q)
            if _near(tcp, target):
                phase = "grasp"
        if phase == "grasp" and grasped:
            phase = "lift"
            lift_pose = sapien.Pose(tcp[:3] + [0, 0, 0.12], tcp[3:])
        if phase == "lift" and _near(tcp, lift_pose):
            phase = "align"

        grip = 1
        if phase == "grasp":
            target = grasp_pose
            if _near(tcp, target, position_tolerance=0.007):
                grip = -1
        elif phase == "lift":
            target, grip = lift_pose, -1
        elif phase in {"align", "lower", "pull"}:
            grip = -1
            hook = cube + [-hook_x + backend.cube_half_size + 0.02, -backend.width, 0]
            hook[2] = 0.145 if phase == "align" else backend.height / 2 + 0.002
            if phase == "pull":
                hook[0] -= backend.cube_half_size + 0.055
            target = sapien.Pose(hook) * tool.inv() * tcp_pose
            if phase != "pull" and _near(tcp, target):
                phase = "lower" if phase == "align" else "pull"

        delta = root_frame_delta(tcp, np.r_[target.p, target.q])
        delta[:3] = np.clip(delta[:3] * 0.85, -0.035, 0.035)
        result = env.step(
            np.r_[normalized_pose_action(delta, low, high, arm.config.rot_lower), grip].astype(np.float32)
        )
        observation, _, terminated, truncated, info = result
        if bool(info["success"]) or bool(terminated) or bool(truncated):
            return result
    return result


def _near(tcp, desired, *, position_tolerance=0.008):
    error = root_frame_delta(tcp, np.r_[desired.p, desired.q])
    return np.linalg.norm(error[:3]) < position_tolerance and np.linalg.norm(error[3:]) < 0.08
