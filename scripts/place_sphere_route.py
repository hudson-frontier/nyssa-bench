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
    closure_steps = 0
    held_target = None
    previous_tcp_position = None

    for _ in range(horizon):
        extra = observation["extra"]
        tcp = extra["tcp_pose"][0].cpu().numpy()
        sphere = extra["obj_pose"][0, :3].cpu().numpy()
        goal = extra["bin_pos"][0].cpu().numpy().copy()
        goal[2] += backend.radius + backend.block_half_size[0]
        grasped = bool(extra["is_grasped"][0])
        position = tcp[:3]
        movement = np.zeros(3) if previous_tcp_position is None else position - previous_tcp_position
        previous_tcp_position = position.copy()
        lateral_distance = np.linalg.norm(position[:2] - sphere[:2])
        if phase == "approach" and lateral_distance < 0.009 and position[2] < sphere[2] + 0.061:
            phase = "descend"
        if phase == "descend":
            close_to_grasp = lateral_distance < 0.009 and abs(position[2] - sphere[2] - 0.006) < 0.010
            closure_steps = closure_steps + 1 if close_to_grasp else 0
            if closure_steps >= 2:
                phase = "close"
                held_target = sphere + [0, 0, 0.006]

        if phase == "approach":
            target, grip = sphere + [0, 0, 0.052], 1
        elif phase == "descend":
            target, grip = sphere + [0, 0, 0.006], 1
        elif phase == "close":
            target, grip = held_target, -1
            if grasped:
                phase = "carry"
        elif phase == "carry":
            target, grip = tcp[:3] + goal - sphere, -1
            if np.linalg.norm(sphere[:2] - goal[:2]) > 0.015:
                target[2] = max(position[2], 0.106)
            elif np.linalg.norm(sphere - goal) < 0.008 and np.linalg.norm(movement) < 0.006:
                phase = "release"
                held_target = position.copy()
                target, grip = held_target, 1
        else:
            target, grip = held_target, 1

        delta = root_frame_delta(tcp, np.r_[target, [0, 1, 0, 0]])
        gain = 0.42 if phase in {"descend", "close", "release"} else 0.65
        delta[:3] = np.clip(delta[:3] * gain - 0.30 * movement, -0.038, 0.038)
        delta[3:] *= 0.55
        action = np.r_[normalized_pose_action(delta, low, high, arm.config.rot_lower), grip]
        result = env.step(action.astype(np.float32))
        observation, _, terminated, truncated, info = result
        if bool(info["success"]) or bool(terminated) or bool(truncated):
            return result
    return result
