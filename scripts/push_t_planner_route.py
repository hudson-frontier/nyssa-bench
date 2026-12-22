"""Plan and replay PushT demonstrations with the pinned ManiSkill PPO actor."""

from pathlib import Path

from nyssa_bench.policies.identity import file_digest

PROPOSAL_GAINS = (1.0, 1.2)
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


def _plan_push_t(env, actor, seed, horizon):
    import torch
    from mani_skill.utils.common import flatten_state_dict

    proposals = []
    bounds = env.action_space
    for gain in PROPOSAL_GAINS:
        observation, _ = env.reset(seed=seed)
        commands = []
        projections = 0
        for _ in range(horizon):
            state = flatten_state_dict(observation, use_torch=True, device="cpu")
            if state.shape != (1, 31):
                raise ValueError(f"unexpected PushT PPO observation shape: {tuple(state.shape)}")
            proposed = actor(state)[0] * gain
            if proposed.shape != (6,) or not torch.isfinite(proposed).all():
                raise ValueError("PushT actor must produce six finite pose commands")
            unbounded = proposed.numpy()
            command = unbounded.clip(bounds.low, bounds.high)
            projections += int((command != unbounded).any())
            observation, _, terminated, truncated, info = env.step(command)
            commands.append(command.copy())
            if bool(info["success"]) or bool(terminated) or bool(truncated):
                break
        success = bool(info["success"])
        proposals.append({"gain": gain, "steps": len(commands), "success": success,
                          "bounded_projection_steps": projections})
        if success or gain == PROPOSAL_GAINS[0]:
            selected = commands
            selected_gain = gain
        if success:
            break
    return selected, selected_gain, proposals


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
                commands, gain, proposals = _plan_push_t(env, actor, seed, horizon)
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
                             "final_success": bool(info["success"]), "selected_gain": gain,
                             "planning_attempts": proposals, "planning_steps": sum(p["steps"] for p in proposals),
                             "bounded_projection_steps": next(p["bounded_projection_steps"] for p in proposals
                                                              if p["gain"] == gain)})
                print(f"PushT seed {seed}: success={bool(info['success'])}, steps={step}", flush=True)
    finally:
        recorder.close()
    return out / "raw" / "source.h5", rows
