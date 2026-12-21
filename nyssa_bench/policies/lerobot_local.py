"""Local-only LeRobot 0.7.1 pipeline for verified single-episode inference."""

import json
import os
from importlib.metadata import version
from pathlib import Path

import numpy as np

from nyssa_bench.policies.base import Policy
from nyssa_bench.policies.identity import file_digest
from nyssa_bench.policies.loaders import close_model, normalize_action

REQUIRED = {
    "config.json",
    "model.safetensors",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
}


def _validate_processor_files(root, files):
    for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
        config = json.loads((root / name).read_text(encoding="utf-8"))
        steps = config.get("steps")
        if not isinstance(steps, list) or not steps:
            raise ValueError(f"{name} requires saved processor steps")
        for step in steps:
            if not isinstance(step, dict) or not step.get("registry_name") or "class" in step:
                raise ValueError("expected a registered LeRobot processor step")
            if "state_file" not in step:
                continue
            state_file = step["state_file"]
            if (
                not isinstance(state_file, str)
                or Path(state_file).name != state_file
                or "/" in state_file or "\\" in state_file or ":" in state_file
                or not state_file.endswith(".safetensors")
                or state_file not in files
            ):
                raise ValueError("processor state must be a local, verified safetensors file")


def snapshot(root):
    root = Path(root)
    if not root.is_dir():
        raise ValueError("expected local checkpoint directory")
    paths = list(root.rglob("*"))
    if any(p.is_symlink() for p in paths):
        raise ValueError("materialize the checkpoint first")
    return {
        p.relative_to(root).as_posix(): file_digest(p) for p in paths if p.is_file()
    }


def _native(root, kind, device):
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        raise RuntimeError("start with HF_HUB_OFFLINE=1")
    if version("lerobot") != "0.7.1":
        raise RuntimeError("requires LeRobot 0.7.1")
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    cfg.device = device
    if kind == "act":
        cfg.pretrained_backbone_weights = None
    model = (
        get_policy_class(kind)
        .from_pretrained(root, config=cfg, local_files_only=True, strict=True, trust_remote_code=False)
        .eval()
    )
    pre, post = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=str(root),
        preprocessor_overrides={"device_processor": {"device": device}},
        trust_remote_code=False,
    )

    def infer(batch):
        with torch.inference_mode():
            data = {
                k: torch.from_numpy(v.copy()) if isinstance(v, np.ndarray) else v
                for k, v in batch.items()
            }
            return post(model.select_action(pre(data)))

    return (model, pre, post), infer


class LocalCheckpoint(Policy):
    def __init__(
        self, root, *, expected, kind, task_id, robot, device="cpu", loader=_native
    ):
        root = Path(root)
        if kind not in ("act", "smolvla") or not task_id or not robot:
            raise ValueError("invalid checkpoint binding")
        self.files = dict(expected)
        if not REQUIRED <= self.files.keys() or snapshot(root) != self.files:
            raise ValueError("checkpoint manifest mismatch")
        _validate_processor_files(root, self.files)
        if (
            json.loads((root / "config.json").read_text(encoding="utf8"))["type"]
            != kind
        ):
            raise ValueError("wrong policy type")
        self.task_id, self.robot, self.kind = task_id, robot, kind
        self.ready = self.closed = False
        self.parts, self.infer = loader(root, kind, device)
        try:
            if snapshot(root) != self.files:
                raise ValueError("checkpoint changed during load")
            self.config = self.parts[0].config
            self.shape = tuple(self.config.action_feature.shape)
            if len(self.shape) != 1 or self.shape[0] <= 0:
                raise ValueError("expected a flat action")
        except Exception:
            self.close()
            raise

    def reset(self, task=None, seed=None):
        self.ready = False
        if self.closed:
            raise RuntimeError("closed")
        if task is None or (task.task_id, task.robot) != (self.task_id, self.robot):
            raise ValueError("checkpoint task mismatch")
        for obj in self.parts:
            if callable(getattr(obj, "reset", None)):
                obj.reset()
        self.ready = True

    def act(self, observation):
        if not self.ready:
            raise RuntimeError("reset required")
        self.ready = False
        for key, feature in self.config.input_features.items():
            x = observation[key]
            if tuple(x.shape) != (1, *feature.shape):
                raise ValueError("wrong batch shape for " + key)
        if self.kind == "smolvla":
            prompts = observation.get("task")
            if (
                not isinstance(prompts, list)
                or len(prompts) != 1
                or not isinstance(prompts[0], str)
                or not prompts[0].strip()
            ):
                raise ValueError("expected one instruction")
        action = np.asarray(normalize_action(self.infer(observation), preserve_shape=True))
        if (
            action.shape != (1, *self.shape)
            or action.dtype.kind not in "iuf"
            or not np.isfinite(action).all()
        ):
            raise ValueError("malformed decoded action")
        self.ready = True
        return action[0].copy()

    def metadata(self):
        return {
            "adapter_id": "lerobot_local",
            "policy_family": self.kind,
            "checkpoint_id": self.files["model.safetensors"],
            "files": self.files.copy(),
        }

    def close(self):
        if not self.closed:
            self.closed = True
            self.ready = False
            for part in self.parts:
                close_model(part)
            self.parts = ()
            self.infer = None
