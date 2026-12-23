"""Collect StackCube demonstrations through the reference Cartesian controller."""

import numpy as np

from scripts.contact_pose_replay import controller_bounds, normalized_pose_action, root_frame_delta


def solve_stack_cube(env, *, seed, horizon, debug=False, vis=False):
    from scipy.spatial.transform import Rotation

    observation, info = env.reset(seed=seed)
    backend = env.unwrapped
    arm = backend.agent.controller.controllers["arm"]
    low, high = controller_bounds(arm)
    stack_gap = 2 * float(backend.cube_half_size[2])
    phase = "approach"
    phase_start = 0
    previous = None
    for step in range(horizon):
        extra = observation["extra"]
        tcp = extra["tcp_pose"][0].cpu().numpy()
        cube = extra["cubeA_pose"][0].cpu().numpy()
        base = extra["cubeB_pose"][0].cpu().numpy()
        position = tcp[:3]
        movement = np.zeros(3) if previous is None else position - previous
        previous = position.copy()
        held = bool(info["is_cubeA_grasped"][0])
        grasp_offset = np.linalg.norm(position[:2] - cube[:2])
        stack_offset = np.linalg.norm(cube[:2] - base[:2])
        if phase == "approach" and grasp_offset < 0.010 and abs(position[2] - cube[2] - 0.065) < 0.016:
            phase, phase_start = "descend", step
        if phase == "descend" and grasp_offset < 0.008 and abs(position[2] - cube[2] - 0.005) < 0.010:
            phase, phase_start = "close", step
        if phase == "close" and held:
            phase, phase_start = "lift", step
            lift_target = position + [0, 0, 0.073]
        elif phase in {"descend", "close"} and step - phase_start > 14:
            phase, phase_start = "approach", step
        if phase == "lift" and (position[2] >= lift_target[2] - 0.014 or step - phase_start > 14):
            phase, phase_start = "transport", step
        if phase in {"lift", "transport", "lower"} and not held and cube[2] < stack_gap:
            phase, phase_start = "approach", step
        if phase == "transport" and stack_offset < 0.008:
            phase, phase_start = "lower", step
        if (phase == "lower" and stack_offset < 0.008
                and abs(cube[2] - base[2] - stack_gap) < 0.005 and np.linalg.norm(movement) < 0.007):
            phase, phase_start = "release", step
            release_position = position.copy()

        rotation = tcp[3:]
        if phase in {"approach", "descend", "close"}:
            cube_yaw = Rotation.from_quat(cube[3:], scalar_first=True).as_euler("xyz")[2]
            # Choose the nearest equivalent top-down grasp for the square faces.
            yaw = (cube_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
            rotation = (Rotation.from_euler("z", yaw) * Rotation.from_euler("x", np.pi)).as_quat(scalar_first=True)
            target = cube[:3] + [0, 0, 0.065 if phase == "approach" else 0.005]
            grip = -1.0 if phase == "close" else 1.0
        elif phase == "lift":
            target, grip = lift_target, -1.0
        elif phase == "release":
            target = release_position + [0, 0, 0.035 if step - phase_start > 7 else 0]
            grip = 1.0
        else:
            desired_cube = base[:3] + [0, 0, stack_gap + (0.047 if phase == "transport" else 0.001)]
            target, grip = position + desired_cube - cube[:3], -1.0
        delta = root_frame_delta(tcp, np.r_[target, rotation])
        gain = 0.46 if phase in {"descend", "close", "lower", "release"} else 0.68
        delta[:3] = np.clip(gain * delta[:3] - 0.26 * movement, -0.038, 0.038)
        delta[3:] *= 0.55
        action = np.r_[normalized_pose_action(delta, low, high, arm.config.rot_lower), grip].astype(np.float32)
        result = env.step(action)
        observation, _, terminated, truncated, info = result
        if bool(info["success"]) or bool(terminated) or bool(truncated):
            return result
    return result
