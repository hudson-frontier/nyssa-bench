"""PushCube demonstrations using the measured Cartesian controller."""

import numpy as np

from scripts.contact_pose_replay import (
    controller_bounds,
    normalized_pose_action,
    root_frame_delta,
)


def push_target(phase, position, cube, goal):
    """Approach from behind the cube, lower the closed fingers, then advance."""
    behind = cube[:2] - [0.068, 0.0]
    if phase == "approach" and np.linalg.norm(position[:2] - behind) < 0.012 and abs(position[2] - 0.08) < 0.02:
        phase = "descend"
    if phase == "descend" and abs(position[2] - 0.024) < 0.01:
        phase = "push"
    if phase == "push":
        # The pinned PushCube task always places its goal along positive X.
        return phase, np.array([
            min(goal[0] - 0.015, position[0] + 0.024),
            cube[1] - 0.3 * (goal[1] - cube[1]),
            0.024,
        ])
    return phase, np.r_[behind, 0.08 if phase == "approach" else 0.024]


def solve_push_cube(env, *, seed, horizon, debug=False, vis=False):
    if horizon <= 0:
        raise ValueError("PushCube requires a positive horizon")
    observation, _ = env.reset(seed=seed)
    arm = env.unwrapped.agent.controller.controllers["arm"]
    low, high = controller_bounds(arm)
    commands = push_cube_commands(low, high, arm.config.rot_lower, horizon)
    next(commands)
    for _ in range(horizon):
        extra = observation["extra"]
        values = {key: extra[key][0].cpu().numpy() for key in ("tcp_pose", "obj_pose", "goal_pos")}
        action = commands.send((values, {}))
        result = env.step(action)
        observation, _, terminated, truncated, info = result
        if bool(info["success"]) or bool(terminated) or bool(truncated):
            return result
    return result


def push_cube_commands(low, high, rotation_scale, horizon):
    """Yield one controller request for each new observation."""
    action = None
    phase = "approach"
    previous = None
    for _ in range(horizon):
        extra, _info = yield action
        tcp = extra["tcp_pose"].astype(float)
        cube = extra["obj_pose"][:3].astype(float)
        goal = extra["goal_pos"].astype(float)
        position = tcp[:3]
        movement = np.zeros(3) if previous is None else position - previous
        previous = position.copy()
        phase, target = push_target(phase, position, cube, goal)
        delta = root_frame_delta(tcp, np.r_[target, [0, 1, 0, 0]])
        gain = 0.46 if phase == "descend" else 0.68
        delta[:3] = np.clip(gain * delta[:3] - 0.26 * movement, -0.038, 0.038)
        delta[3:] *= 0.55
        action = np.r_[normalized_pose_action(delta, low, high, rotation_scale), -1.0].astype(np.float32)
    yield action
