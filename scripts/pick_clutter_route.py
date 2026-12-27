"""Collect full-horizon, privileged PickClutterYCB teacher trajectories."""

from __future__ import annotations

import numpy as np

from nyssa_bench.engines.maniskill_clutter import (
    clutter_reset_state_sha256,
    evaluate_clutter_placement,
)
from scripts.contact_pose_replay import (
    controller_bounds,
    normalized_pose_action,
    root_frame_delta,
)

TASK_ID = "maniskill_pick_clutter_ycb"
ENV_ID = "PickClutterYCB-v1"
HORIZON = 150
SCENE_SHA256 = "70ec176c7036f326ea7813b77f8c03bea9db5960198498957a49b2895a9ec338"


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


def solve_pick_clutter(env, *, seed, horizon, debug=False, vis=False):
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
            get_actor_obb(actor), approaching=np.array([0, 0, -1]), target_closing=closing, depth=0.018,
        )
        pose = root * scene.agent.build_grasp_pose([0, 0, -1], info["closing"], info["center"])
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
            destination = sapien.Pose(pick.p + [0, 0, 0.073], pick.q)
            grip = 1
            error = root_frame_delta(tcp, np.r_[destination.p, destination.q])
            distance, angle = np.linalg.norm(error[:3]), np.linalg.norm(error[3:])
            if (distance < 0.009 and angle < 0.12) or (elapsed > 12 and distance < 0.021 and angle < 0.45):
                phase, phase_step = "descend", index
            elif elapsed > 16:
                retry += 1
                phase, phase_step = "raise", index
        elif phase == "descend":
            destination, grip = pick, 1
            error = root_frame_delta(tcp, np.r_[pick.p, pick.q])
            if np.linalg.norm(error[:3]) < 0.015 and np.linalg.norm(error[3:]) < 0.19:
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
            if phase == "settle" and np.linalg.norm(goal - obj.p) > 0.025:
                phase, phase_step = "carry", index
            elif phase == "carry" and np.linalg.norm(error) < 0.017:
                phase, phase_step = "settle", index
            destination, grip = sapien.Pose(tool.p + error, tool.q), -1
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
                offset = (0.006, 0.004, 0.008)[min(elapsed // 8, 2)]
                grip = np.clip(2 * (closed_width - offset + 0.01) / 0.05 - 1, -1, 1)
            if initial_width is not None and width < initial_width * 0.35:
                grip = -1
        else:
            closed_width = None
            delta[:3] = np.clip(delta[:3] * 0.60 - 0.25 * movement, -0.040, 0.040)
            delta[3:] *= 0.72
        action = np.r_[normalized_pose_action(delta, low, high, arm.config.rot_lower), grip]
        result = env.step(action.astype(np.float32))
        if bool(result[2]) or bool(result[3]):
            break
    return result
