"""Collect PlaceSphere demonstrations through the reference Cartesian controller."""

import numpy as np

from scripts.contact_pose_replay import (
    controller_bounds,
    normalized_pose_action,
    root_frame_delta,
)


def solve_place_sphere(env, *, seed, horizon, debug=False, vis=False):
    observation, _ = env.reset(seed=seed)
    backend = env.unwrapped
    arm = backend.agent.controller.controllers["arm"]
    low, high = controller_bounds(arm)
    phase = "approach"
    release_pose = None

    for _ in range(horizon):
        extra = observation["extra"]
        tcp = extra["tcp_pose"][0].cpu().numpy()
        sphere = extra["obj_pose"][0, :3].cpu().numpy()
        goal = extra["bin_pos"][0].cpu().numpy().copy()
        goal[2] += backend.radius + backend.block_half_size[0]
        grasped = bool(extra["is_grasped"][0])
        lateral_distance = np.linalg.norm(tcp[:2] - sphere[:2])
        if phase == "approach" and lateral_distance < 0.009 and tcp[2] < sphere[2] + 0.07:
            phase = "grasp"
        if phase == "grasp" and grasped:
            phase = "lift"
        if phase == "lift" and sphere[2] >= 0.095:
            phase = "place"
        if phase == "place" and np.linalg.norm(sphere - goal) < 0.004:
            phase = "release"
            release_pose = tcp[:3].copy()

        if phase == "approach":
            target, grip = sphere + [0, 0, 0.05], 1
        elif phase == "grasp":
            target = sphere + [0, 0, 0.003]
            grip = -1 if lateral_distance < 0.008 and abs(tcp[2] - sphere[2]) < 0.013 else 1
        elif phase == "lift":
            target, grip = tcp[:3] + [0, 0, 0.04], -1
        elif phase == "place":
            target, grip = tcp[:3] + goal - sphere, -1
            if np.linalg.norm(sphere[:2] - goal[:2]) > 0.008:
                target[2] = tcp[2]
        else:
            target, grip = release_pose, 1

        delta = root_frame_delta(tcp, np.r_[target, [0, 1, 0, 0]])
        delta[:3] = np.clip(delta[:3] * 0.85, -0.055, 0.055)
        action = np.r_[normalized_pose_action(delta, low, high, arm.config.rot_lower), grip]
        result = env.step(action.astype(np.float32))
        observation, _, terminated, truncated, info = result
        if bool(info["success"]) or bool(terminated) or bool(truncated):
            return result
    return result
