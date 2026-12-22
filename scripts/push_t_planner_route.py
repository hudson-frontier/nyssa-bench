"""Collect PushT demonstrations with the pinned ManiSkill PPO expert."""

from pathlib import Path

from nyssa_bench.policies.identity import file_digest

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


def collect_push_t(out, seeds, make_env, horizon, checkpoint, *, save_video=False):
    import torch
    from mani_skill.utils.common import flatten_state_dict
    from mani_skill.utils.wrappers.record import RecordEpisode

    actor = load_actor(checkpoint)
    torch.set_num_threads(1)
    env = make_env("PushT-v1", control_mode="pd_ee_delta_pose", render_mode="rgb_array")
    recorder = RecordEpisode(env, output_dir=out / "raw", trajectory_name="source", save_video=save_video,
                             save_on_reset=False, record_reward=False, source_type="rl",
                             source_desc=f"ManiSkill PushT PPO checkpoint {WEIGHTS_REVISION}")
    action_space = env.action_space
    rows = []
    try:
        with torch.inference_mode():
            for seed in seeds:
                observation, _ = recorder.reset(seed=seed)
                first_success = None
                saturated = 0
                for step in range(1, horizon + 1):
                    state = flatten_state_dict(observation, use_torch=True, device="cpu")
                    if state.shape != (1, 31):
                        raise ValueError(f"unexpected PushT PPO observation shape: {tuple(state.shape)}")
                    proposed = actor(state)[0]
                    if proposed.shape != (6,) or not torch.isfinite(proposed).all():
                        raise ValueError("PushT actor must produce six finite pose commands")
                    # The PPO actor emits an unconstrained mean. Project into the documented Box.
                    command = proposed.numpy().clip(action_space.low, action_space.high)
                    saturated += int((command != proposed.numpy()).any())
                    observation, _, terminated, truncated, info = recorder.step(command)
                    if bool(info["success"]) and first_success is None:
                        first_success = step
                    if bool(terminated) or bool(truncated):
                        break
                recorder.flush_trajectory()
                if save_video:
                    recorder.flush_video()
                rows.append({"seed": seed, "steps": step, "first_success": first_success,
                             "final_success": bool(info["success"]), "bounded_projection_steps": saturated})
                print(f"PushT seed {seed}: success={bool(info['success'])}, steps={step}", flush=True)
    finally:
        recorder.close()
    return out / "raw" / "source.h5", rows
