"""Collect full-horizon, privileged PickClutterYCB teacher trajectories."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from unittest.mock import patch

import numpy as np

from nyssa_bench.engines.maniskill_clutter import (
    CLUTTER_HORIZON,
    clutter_reset_state_sha256,
    evaluate_clutter_placement,
    verify_clutter_trace,
)
from scripts.contact_pose_replay import (
    controller_bounds,
    normalized_pose_action,
    root_frame_delta,
)

TASK_ID = "maniskill_pick_clutter_ycb"
ENV_ID = "PickClutterYCB-v1"
HORIZON = CLUTTER_HORIZON
SCENE_SHA256 = "70ec176c7036f326ea7813b77f8c03bea9db5960198498957a49b2895a9ec338"


@dataclass(frozen=True)
class Grasp:
    depth_m: float = 0.018
    yaw_deg: float = 0.0
    hold_offset_m: float | None = None
    travel_m: float = 0.040
    tilt_deg: float = 0.0
    adjust_reach: bool = False


ORIGINAL_PROPOSALS = (
    Grasp(),
    Grasp(0.026, 0, 0.005, 0.033),
    Grasp(0.023, 0, 0.006, 0.038, 25, True),
    Grasp(0.024, 0, 0.006, 0.034, 0, True),
    Grasp(0.025, 50, 0.006, 0.038, 0, True),
    Grasp(0.021, 0, 0.006, 0.038, -25, True),
)
PROPOSALS = ORIGINAL_PROPOSALS + (
    Grasp(0.023, 0, 0.003, 0.038, 25, True),
    Grasp(0.018, 0, 0.006, 0.036, 40, True),
)


def planning_contract(proposals=PROPOSALS):
    return {"proposals": [asdict(g) for g in proposals], "maximum_planning_steps": len(proposals) * HORIZON}


def proposal_count(contract):
    """Validate existing six-proposal bundles against their original budget."""
    for proposals in (PROPOSALS, ORIGINAL_PROPOSALS):
        if contract == planning_contract(proposals):
            return len(proposals)
    raise ValueError("unexpected PickClutterYCB planning contract")


def plan_grasp(env, seed, records):
    """Search in the planning environment. Record only the selected execution in the source environment."""
    attempts = []
    selected = None
    initial = None
    step = env.step
    for index, grasp in enumerate(PROPOSALS):
        records.clear()
        commands = []

        def capture(action, commands=commands):
            if action.shape != (7,) or not np.isfinite(action).all() or np.abs(action).max() > 1:
                raise ValueError("invalid PickClutterYCB planning command")
            commands.append(action.copy())
            return step(action)

        with patch.object(env, "step", capture):
            solve_pick_clutter(env, seed=seed, horizon=HORIZON, grasp=grasp)
        trace = records[str(seed)]
        steps = trace["steps"]
        if len(commands) != HORIZON or len(steps) != HORIZON:
            raise ValueError("PickClutterYCB planning requires a full horizon")
        target = verify_clutter_trace(steps)
        identity = (trace["initial_state_sha256"], target)
        if initial is None:
            initial = identity
        if identity != initial:
            raise ValueError("PickClutterYCB planning changed the initial scene or target")
        final = steps[-1]
        attempts.append({
            "index": index, "success": final["success"], "reason": final["reason"],
            "stable_steps": final["stable_steps"], "initial_state_sha256": initial[0], "target_id": target,
        })
        if selected is None or final["success"]:
            selected = index, commands, trace
        if final["success"]:
            break
    index, commands, trace = selected
    return commands, trace, {
        "planning_attempts": attempts, "selected_proposal": index, "planning_steps": len(attempts) * HORIZON,
    }


def select_grasp_solver(planner, search_records, source_records, outcomes):
    def solve(env, *, seed, horizon, debug=False, vis=False):
        if horizon != HORIZON:
            raise ValueError("PickClutterYCB requires its full reference horizon")
        commands, expected, outcomes[seed] = plan_grasp(planner, seed, search_records)
        env.reset(seed=seed)
        for action in commands:
            result = env.step(action)
            if bool(result[2]) or bool(result[3]):
                break
        if source_records.get(str(seed)) != expected:
            raise ValueError("PickClutterYCB selected plan differs from its recorded execution")
        return result

    return solve


def record_placement(env, records):
    """Score inside RecordEpisode and keep privileged traces outside policy inputs."""
    import gymnasium as gym

    class PlacementRecorder(gym.Wrapper):
        def reset(self, *, seed=None, options=None, **kwargs):
            obs, info = super().reset(seed=seed, options=options, **kwargs)
            self.previous = evaluate_clutter_placement(self.unwrapped)
            self.trace = {
                "initial_state_sha256": clutter_reset_state_sha256(self.unwrapped, self.previous),
                "target_id": self.previous["target_id"],
                "goal": self.previous["goal_position_m"],
                "steps": [], "tcp_pose": [], "target_pose": [],
            }
            self.append_poses()
            return obs, info

        def append_poses(self):
            scene = self.unwrapped
            self.trace["tcp_pose"].append(scene.agent.tcp.pose.raw_pose[0].cpu().tolist())
            self.trace["target_pose"].append(scene.target_object.pose.raw_pose[0].cpu().tolist())

        def step(self, action):
            obs, reward, terminated, truncated, info = super().step(action)
            self.previous = evaluate_clutter_placement(self.unwrapped, self.previous)
            self.append_poses()
            self.trace["steps"].append(self.previous)
            if len(self.trace["steps"]) == 1:
                seed = int(self.unwrapped._episode_seed[0])
                if str(seed) in records:
                    raise ValueError("duplicate PickClutterYCB trajectory")
                records[str(seed)] = self.trace
            outcome = info["success"].new_full(info["success"].shape, self.previous["success"])
            return obs, reward, terminated, truncated, {**info, "success": outcome}

    return PlacementRecorder(env)


def solve_pick_clutter(env, *, seed, horizon, debug=False, vis=False, grasp=PROPOSALS[0]):
    import sapien
    from mani_skill.examples.motionplanning.base_motionplanner.utils import (
        compute_grasp_info_by_obb,
        get_actor_obb,
    )
    from scipy.spatial.transform import Rotation

    if horizon != HORIZON:
        raise ValueError("PickClutterYCB requires its full reference horizon")
    env.reset(seed=seed)
    scene = env.unwrapped
    target = scene.target_object
    actor = next(a for a in scene.selectable_target_objects[0] if a._objs[0].name == target._objs[0].name)
    arm = scene.agent.controller.controllers["arm"]
    low, high = controller_bounds(arm)
    root = scene.agent.robot.pose.sp.inv()
    goal = (root * sapien.Pose(scene.goal_pos[0].cpu().numpy())).p
    phase, phase_step = "raise", 0
    previous = None
    retry = 0
    offsets = ((0.0, 0.0), (0.008, 0.0), (-0.008, 0.0), (0.0, 0.008), (0.0, -0.008))
    initial_width = closed_width = None

    def grasp_pose():
        closing = Rotation.from_rotvec([0, 0, (retry % 4) * np.pi / 2]).apply(
            scene.agent.tcp.pose.sp.to_transformation_matrix()[:3, 1],
        )
        info = compute_grasp_info_by_obb(
            get_actor_obb(actor), approaching=np.array([0, 0, -1]), target_closing=closing, depth=grasp.depth_m,
        )
        if grasp.hold_offset_m is None:
            pose = root * scene.agent.build_grasp_pose([0, 0, -1], info["closing"], info["center"])
        else:
            rotated = Rotation.from_euler("z", grasp.yaw_deg, degrees=True).apply(info["closing"])
            if np.dot(rotated, scene.agent.tcp.pose.sp.to_transformation_matrix()[:3, 1]) < 0:
                rotated *= -1
            approach = Rotation.from_rotvec(rotated * np.deg2rad(grasp.tilt_deg)).apply([0, 0, -1])
            pose = root * scene.agent.build_grasp_pose(approach, rotated, info["center"])
        pose.p = np.r_[pose.p[:2] + offsets[retry % len(offsets)], max(pose.p[2], 0.014)]
        return pose

    for index in range(horizon):
        tool = root * scene.agent.tcp.pose.sp
        obj = root * target.pose.sp
        tcp = np.r_[tool.p, tool.q]
        movement = np.zeros(3) if previous is None else tool.p - previous
        previous = tool.p.copy()
        grasped = bool(scene.agent.is_grasping(target)[0])
        elapsed = index - phase_step
        if phase == "raise":
            initial_width = closed_width = None
            destination = sapien.Pose(tool.p + [0, 0, max(0.0, 0.14 - tool.p[2])], tool.q)
            grip = 1
            if tool.p[2] > 0.122 or elapsed >= 12:
                phase, phase_step = "hover", index
        elif phase == "hover":
            pick = grasp_pose()
            destination = (pick * sapien.Pose([0, 0, -0.070]) if grasp.adjust_reach
                           else sapien.Pose(pick.p + [0, 0, 0.073], pick.q))
            grip = 1
            error = root_frame_delta(tcp, np.r_[destination.p, destination.q])
            distance, angle = np.linalg.norm(error[:3]), np.linalg.norm(error[3:])
            wait, radius, tolerance = (10, 0.035, 0.50) if grasp.adjust_reach else (12, 0.021, 0.45)
            if (distance < 0.009 and angle < 0.12) or (elapsed > wait and distance < radius and angle < tolerance):
                phase, phase_step = "descend", index
            elif elapsed > 16:
                retry += 1
                phase, phase_step = "raise", index
        elif phase == "descend":
            destination, grip = pick, 1
            error = root_frame_delta(tcp, np.r_[pick.p, pick.q])
            if (np.linalg.norm(error[:3]) < 0.015 and np.linalg.norm(error[3:]) < 0.19) or (
                grasp.adjust_reach and elapsed > 8 and np.linalg.norm(error[:2]) < 0.020 and abs(error[2]) < 0.038
            ):
                phase, phase_step = "close", index
            elif elapsed > 13:
                retry += 1
                phase, phase_step = "raise", index
        elif phase == "close":
            destination, grip = pick, -1
            if grasped:
                initial_width = float(scene.agent.robot.get_qpos()[0, -1].cpu())
                lift = sapien.Pose(tool.p + [0, 0, 0.115], tool.q)
                phase, phase_step = "lift", index
            elif elapsed > 9:
                retry += 1
                phase, phase_step = "raise", index
        elif phase == "lift":
            destination, grip = lift, -1
            if np.linalg.norm(tool.p - lift.p) < 0.012:
                phase, phase_step = "carry", index
        else:
            error = goal - obj.p
            if np.linalg.norm(error[:2]) > 0.030:
                error[2] = max(error[2], 0.0)
            if phase == "settle" and np.linalg.norm(goal - obj.p) > (0.025 if grasp.hold_offset_m is None else 0.032):
                phase, phase_step = "carry", index
            elif phase == "carry" and np.linalg.norm(error) < (0.026 if grasp.adjust_reach else 0.017):
                phase, phase_step = "settle", index
            orientation = tool.q
            if grasp.adjust_reach and phase == "carry" and elapsed > 15 and np.linalg.norm(error) > 0.031:
                # Tilt around the transverse axis when a high goal remains out of reach.
                tilt = np.clip((goal[2] - obj.p[2]) * 1.5, -0.10, 0.15)
                direction = np.arctan2(obj.p[1], obj.p[0])
                rotation = Rotation.from_rotvec(np.array([-np.sin(direction), np.cos(direction), 0.0]) * tilt)
                orientation = (rotation * Rotation.from_quat(tool.q, scalar_first=True)).as_quat(scalar_first=True)
            destination, grip = sapien.Pose(tool.p + error, orientation), -1
            if not grasped and obj.p[2] < 0.12 and elapsed > 4:
                retry += 1
                phase, phase_step = "raise", index
        delta = root_frame_delta(tcp, np.r_[destination.p, destination.q])
        if phase == "settle":
            # Hold the tool still and avoid driving the fingers to the joint limit.
            delta[:] = 0
            width = float(scene.agent.robot.get_qpos()[0, -1].cpu())
            if closed_width is None:
                closed_width = width
            if closed_width > 0.004:
                offset = grasp.hold_offset_m or (0.006, 0.004, 0.008)[min(elapsed // 8, 2)]
                grip = np.clip(2 * (closed_width - offset + 0.01) / 0.05 - 1, -1, 1)
            if initial_width is not None and width < initial_width * 0.35:
                grip = -1
        else:
            closed_width = None
            delta[:3] = np.clip(delta[:3] * 0.60 - 0.25 * movement, -grasp.travel_m, grasp.travel_m)
            delta[3:] *= 0.72
        action = np.r_[normalized_pose_action(delta, low, high, arm.config.rot_lower), grip]
        result = env.step(action.astype(np.float32))
        if bool(result[2]) or bool(result[3]):
            break
    return result
