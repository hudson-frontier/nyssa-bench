"""Plan and replay PushT demonstrations with the pinned ManiSkill PPO actor."""

from pathlib import Path

import numpy as np

from nyssa_bench.policies.identity import file_digest
from scripts.contact_pose_replay import controller_bounds, normalized_pose_action

PROPOSAL_GAINS = (1.0, 1.2)
APPROACH_OFFSETS_DEG = (0, 90, -90, 180, 45, -45, 135, -135)
APPROACH_HEIGHT_GAINS = ((0.025, 1.2), (0.025, 1.0), (0.035, 1.0))
MAX_PLANNING_PROPOSALS = len(PROPOSAL_GAINS) + len(APPROACH_OFFSETS_DEG) * len(APPROACH_HEIGHT_GAINS)
WEIGHTS_SHA256 = "86f00ce334ac3949c63bd0e74db0a25af0743f7f5d2401498edbfe0df2070afe"
WEIGHTS_REVISION = "d674485bbffdd533914e52d272fdda34c0515608"
WEIGHTS_URL = (
    "https://huggingface.co/datasets/haosulab/ManiSkill_Demonstrations/resolve/"
    f"{WEIGHTS_REVISION}/demos/PushT-v1/rl/ppo_pd_ee_delta_pose_ckpt.pt"
)


def load_actor(checkpoint: Path):
    import torch
    from torch import nn

    if file_digest(checkpoint) != WEIGHTS_SHA256:
        raise ValueError(f"PushT expert checkpoint SHA-256 mismatch: {checkpoint}")
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    layers = []
    for inputs, outputs in ((31, 256), (256, 256), (256, 256), (256, 6)):
        if layers:
            layers.append(nn.Tanh())
        layers.append(nn.Linear(inputs, outputs))
    actor = nn.Sequential(*layers)
    prefix = "actor_mean."
    actor.load_state_dict({key[len(prefix):]: value for key, value in weights.items() if key.startswith(prefix)})
    return actor.eval()


class _Approach:
    """Reposition the stick outside the T before handing control to the actor."""

    def __init__(self, env, observation, offset_degrees, contact_height):
        arm = env.unwrapped.agent.controller.controllers["arm"]
        self.low, self.high = controller_bounds(arm)
        self.rotation_scale = arm.config.rot_lower
        extra = observation["extra"]
        obj = extra["obj_pose"][0, :2].cpu().numpy()
        direction = extra["goal_pos"][0, :2].cpu().numpy() - obj
        angle = np.arctan2(direction[1], direction[0]) + np.deg2rad(offset_degrees)
        xy = obj - 0.14 * np.array([np.cos(angle), np.sin(angle)])
        self.above = np.r_[xy, 0.11]
        self.contact = np.r_[xy, contact_height]
        self.phase = "lift"

    def action(self, observation, step):
        if self.phase == "actor" or step > 35:
            return None
        tcp = observation["extra"]["tcp_pose"][0, :3].cpu().numpy()
        target = np.r_[tcp[:2], 0.11]
        if self.phase == "lift" and tcp[2] >= 0.101:
            self.phase = "move"
        if self.phase == "move":
            target = self.above
            if np.linalg.norm(tcp - target) < 0.012:
                self.phase = "lower"
        if self.phase == "lower":
            target = self.contact
            if np.linalg.norm(tcp - target) < 0.010:
                self.phase = "actor"
                return None
        delta = np.clip((target - tcp) * 0.9, -0.05, 0.05)
        return normalized_pose_action(np.r_[delta, 0, 0, 0], self.low, self.high, self.rotation_scale)


def _plan_push_t(env, actor, seed, horizon):
    from mani_skill.utils.common import flatten_state_dict

    proposals = []
    bounds = env.action_space
    direct = [(gain, None, None) for gain in PROPOSAL_GAINS]
    approaches = [
        (gain, angle, height)
        for height, gain in APPROACH_HEIGHT_GAINS for angle in APPROACH_OFFSETS_DEG
    ]
    for gain, angle, height in (*direct, *approaches):
        observation, _ = env.reset(seed=seed)
        reposition = _Approach(env, observation, angle, height) if angle is not None else None
        commands = []
        projections = 0
        for step in range(1, horizon + 1):
            unbounded = reposition.action(observation, step) if reposition is not None else None
            if unbounded is None:
                state = flatten_state_dict(observation, use_torch=True, device="cpu")
                if state.shape != (1, 31):
                    raise ValueError(f"unexpected PushT PPO observation shape: {tuple(state.shape)}")
                unbounded = (actor(state)[0] * gain).numpy()
            if unbounded.shape != (6,) or not np.isfinite(unbounded).all():
                raise ValueError("PushT planner must produce six finite pose commands")
            command = unbounded.clip(bounds.low, bounds.high).astype(np.float32)
            projections += int((command != unbounded).any())
            observation, _, terminated, truncated, info = env.step(command)
            commands.append(command.copy())
            if bool(info["success"]) or bool(terminated) or bool(truncated):
                break
        success = bool(info["success"])
        proposals.append({"gain": gain, "approach_offset_deg": angle, "approach_height_m": height,
                          "steps": len(commands), "success": success,
                          "bounded_projection_steps": projections})
        if success or len(proposals) == 1:
            selected = commands
            selected_proposal = proposals[-1]
        if success:
            break
    return selected, selected_proposal, proposals


def collect_push_t(out, seeds, make_env, horizon, checkpoint, *, save_video=False):
    import torch
    from mani_skill.utils.wrappers.record import RecordEpisode

    actor = load_actor(checkpoint)
    torch.set_num_threads(1)
    env = make_env("PushT-v1", control_mode="pd_ee_delta_pose", render_mode="rgb_array")
    recorder = RecordEpisode(env, output_dir=out / "raw", trajectory_name="source", save_video=save_video,
                             save_on_reset=False, record_reward=False, source_type="rl",
                             source_desc=f"Bounded planning with ManiSkill PushT PPO {WEIGHTS_REVISION}")
    rows = []
    try:
        with torch.inference_mode():
            for seed in seeds:
                # The simulator search is unrecorded. Execute only one selected
                # command sequence after a fresh reset in the source recorder.
                commands, selected, proposals = _plan_push_t(env, actor, seed, horizon)
                recorder.reset(seed=seed)
                first_success = None
                for step, command in enumerate(commands, start=1):
                    _, _, terminated, truncated, info = recorder.step(command)
                    if bool(info["success"]) and first_success is None:
                        first_success = step
                    if bool(terminated) or bool(truncated):
                        break
                recorder.flush_trajectory()
                if save_video:
                    recorder.flush_video()
                rows.append({"seed": seed, "steps": step, "first_success": first_success,
                             "final_success": bool(info["success"]), "selected_gain": selected["gain"],
                             "selected_approach_offset_deg": selected["approach_offset_deg"],
                             "selected_approach_height_m": selected["approach_height_m"],
                             "planning_attempts": proposals, "planning_steps": sum(p["steps"] for p in proposals),
                             "bounded_projection_steps": selected["bounded_projection_steps"]})
                print(f"PushT seed {seed}: success={bool(info['success'])}, steps={step}", flush=True)
    finally:
        recorder.close()
    return out / "raw" / "source.h5", rows
