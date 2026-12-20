from __future__ import annotations

import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np

from nyssa_bench.policies.identity import artifact_digests, file_digest


def load_lerobot_policy(path: str | Path | None = None) -> Any:
    policy_path = Path(path or os.getenv("NYSSA_LEROBOT_POLICY_PATH", "checkpoints/lerobot_policy"))
    if not policy_path.is_dir():
        raise RuntimeError(
            f"LeRobot policy path not found: {policy_path}. Set NYSSA_LEROBOT_POLICY=module:factory "
            "or NYSSA_LEROBOT_POLICY_PATH to a trained LeRobot policy directory."
        )
    try:
        installed_version = version("lerobot")
    except PackageNotFoundError as exc:
        raise RuntimeError(
            'LeRobot integration requires: python -m pip install "nyssa-bench[lerobot]"'
        ) from exc
    if installed_version != "0.3.3":
        raise RuntimeError("the native LeRobot loader requires 0.3.3; use a factory for other versions")
    try:
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.act.modeling_act import ACTPolicy
    except ImportError as exc:
        raise RuntimeError(
            'LeRobot integration requires: python -m pip install "nyssa-bench[lerobot]"'
        ) from exc
    config_path = policy_path / "config.json"
    weights = policy_path / "model.safetensors"
    if not config_path.is_file() or not weights.is_file():
        raise ValueError("LeRobot checkpoint requires config.json and model.safetensors")
    config_digest, weights_digest = file_digest(config_path), file_digest(weights)
    config = PreTrainedConfig.from_pretrained(policy_path, local_files_only=True)
    if config.type != "act":
        raise ValueError("the native LeRobot profile supports ACT; use a factory for other policies")
    if not config.input_features or "action" not in config.output_features:
        raise ValueError("ACT configuration must specify input features and an action output")
    # The saved state contains the full visual backbone. Avoid downloading a
    # separate initialization checkpoint and require all model tensors to load.
    config.pretrained_backbone_weights = None
    policy = ACTPolicy.from_pretrained(
        policy_path, config=config, local_files_only=True, strict=True,
    )
    if file_digest(config_path) != config_digest or file_digest(weights) != weights_digest:
        raise ValueError("LeRobot checkpoint files changed while loading")
    return NativeACTPolicy(policy, config_digest, weights_digest)


class NativeACTPolicy:
    """Run the locked ACT checkpoint on explicitly named native features."""

    def __init__(self, policy: Any, config_digest: str, weights_digest: str) -> None:
        self.policy = policy
        self.config = policy.config
        self.config_digest = config_digest
        self.weights_digest = weights_digest
        self.features = {key: tuple(spec.shape) for key, spec in self.config.input_features.items()}
        self.action_shape = tuple(self.config.output_features["action"].shape)
        if len(self.action_shape) != 1 or self.action_shape[0] <= 0:
            raise ValueError("ACT action feature must be a nonempty one-dimensional vector")

    def reset(self) -> None:
        self.policy.reset()

    def select_action(self, observation: dict[str, Any]) -> Any:
        import torch

        raw = observation.get("raw", observation)
        if not isinstance(raw, dict):
            raise ValueError("ACT requires a mapping of named native observation features")
        space = observation.get("action_space")
        if space is not None and tuple(space.get("shape", ())) != self.action_shape:
            raise ValueError("live action dimension does not match the ACT checkpoint")
        batch = {}
        for name, shape in self.features.items():
            if name not in raw:
                raise ValueError(f"ACT observation is missing feature {name!r}")
            value = torch.as_tensor(raw[name], dtype=torch.float32, device=self.config.device)
            if tuple(value.shape) != shape or not torch.isfinite(value).all():
                raise ValueError(f"ACT feature {name!r} requires finite values with shape {shape}")
            if self.config.input_features[name].type.value == "VISUAL" and (
                (value < 0).any() or (value > 1).any()
            ):
                raise ValueError(f"ACT visual feature {name!r} requires CHW pixels scaled to [0, 1]")
            batch[name] = value.unsqueeze(0)
        with torch.inference_mode():
            action = self.policy.select_action(batch)
        if tuple(action.shape) != (1, *self.action_shape) or not torch.isfinite(action).all():
            raise ValueError("ACT output does not match the checkpoint action shape")
        result = action[0].detach().cpu().numpy()
        if space is not None:
            lower, upper = np.asarray(space.get("low")), np.asarray(space.get("high"))
            if lower.shape != self.action_shape or upper.shape != self.action_shape:
                raise ValueError("ACT requires live bounds for every action dimension")
            if np.any(result < lower) or np.any(result > upper):
                raise ValueError("ACT output exceeds the live action bounds")
        return result

    def identity_artifacts(self) -> dict[str, dict[str, Any]]:
        return {
            "checkpoint_sha256": {"format": "nyssa-lerobot-act-checkpoint-v1", "weights_sha256": self.weights_digest},
            "preprocessing_sha256": {
                "format": "nyssa-lerobot-act-preprocessing-v1", "config_sha256": self.config_digest,
                "normalized_by_checkpoint": True, "features": self.features, "action_units": "checkpoint_native",
            },
        }

    def metadata(self) -> dict[str, Any]:
        return {
            "adapter_id": "lerobot", "policy_id": "lerobot_act", "policy_family": "act", "lerobot_version": "0.3.3",
            "checkpoint_id": f"act-{self.weights_digest[:16]}",
            **artifact_digests(self.identity_artifacts()),
            "input_features": self.features, "action_dimension": self.action_shape[0],
            "prediction_horizon": self.config.chunk_size,
            "execution_horizon": self.config.n_action_steps,
        }


def create_lerobot_policy() -> Any:
    return load_lerobot_policy()
