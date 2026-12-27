"""Collect PickCube demonstrations through the reference Cartesian controller."""

import numpy as np

from scripts.contact_pose_replay import (
    controller_bounds,
    normalized_pose_action,
    root_frame_delta,
)


def solve_pick_cube(env, *, seed, horizon, debug=False, vis=False):
    if horizon <= 0:
        raise ValueError("expected a positive horizon")
    observation, _ = env.reset(seed=seed)
    backend = env.unwrapped
    arm = backend.agent.controller.controllers["arm"]
    low, high = controller_bounds(arm)
    commands = pick_cube_commands(low, high, arm.config.rot_lower, horizon)
    next(commands)
    for _ in range(horizon):
        extra = observation["extra"]
        values = {key: extra[key][0].cpu().numpy() for key in ("tcp_pose", "obj_pose", "goal_pos")}
        values["is_grasped"] = bool(extra["is_grasped"][0])
        action = commands.send((values, {}))
        result = env.step(action)
        observation, _, terminated, truncated, info = result
        if bool(info["success"]) or bool(terminated) or bool(truncated):
            return result
    return result


def pick_cube_commands(low, high, rotation_scale, horizon):
    """Yield one controller request for each new observation."""
    action = None
    phase = "approach"
    closed_at = None
    settled_steps = 0
    previous = None
    for step in range(horizon):
        extra, _info = yield action
        tcp = extra["tcp_pose"]
        cube = extra["obj_pose"][:3]
        goal = extra["goal_pos"]
        held = bool(extra["is_grasped"])
        position = tcp[:3]
        movement = np.zeros(3) if previous is None else position - previous
        previous = position.copy()
        lateral = np.linalg.norm(position[:2] - cube[:2])
        if phase == "approach" and lateral < 0.011 and abs(position[2] - cube[2] - 0.06) < 0.014:
            phase = "descend"
        if phase == "descend":
            close_to_cube = lateral < 0.009 and abs(position[2] - cube[2] - 0.005) < 0.012
            settled_steps = settled_steps + 1 if close_to_cube else 0
            if settled_steps >= 2:
                phase = "close"
                closed_at = step
        if phase == "close" and held:
            phase = "carry"
        elif (phase == "close" and step - closed_at >= 10) or (phase == "carry" and not held and cube[2] < 0.035):
            phase = "approach"
            settled_steps = 0

        if phase == "approach":
            target, grip = cube + [0, 0, 0.060], 1.0
        elif phase in {"descend", "close"}:
            target, grip = cube + [0, 0, 0.005], -1.0 if phase == "close" else 1.0
        else:
            target, grip = position + goal - cube, -1.0
            if cube[2] < 0.045 and np.linalg.norm(goal[:2] - cube[:2]) > 0.020:
                target = np.r_[position[:2], max(position[2] + 0.030, goal[2])]
        delta = root_frame_delta(tcp, np.r_[target, [0, 1, 0, 0]])
        gain = 0.48 if phase in {"descend", "close"} else 0.73
        delta[:3] = np.clip(gain * delta[:3] - 0.28 * movement, -0.039, 0.039)
        delta[3:] *= 0.65
        action = np.r_[normalized_pose_action(delta, low, high, rotation_scale), grip].astype(np.float32)
    yield action
