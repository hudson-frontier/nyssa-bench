"""Local LeRobot Diffusion Policy for the state-based ManiSkill pilot."""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import numpy as np

from nyssa_bench.baselines.features import flatten_observation
from nyssa_bench.baselines.peg_alignment import (
    PegFeatureLayout,
    geometry_digest,
    peg_insertion_observation,
)
from nyssa_bench.baselines.push_t_features import (
    PUSH_T,
    PUSH_T_LAYOUT,
    STICK_ACTIONS,
    STICK_JOINT_FEATURES,
    PushTHistory,
)
from nyssa_bench.engines.maniskill_seeds import (
    MANISKILL_SEED_SPACE,
    validate_maniskill_seed_schedule,
)
from nyssa_bench.policies.diffusion_policy_adapter import DiffusionPolicyAdapter
from nyssa_bench.policies.identity import artifact_digests, file_digest
from nyssa_bench.runners.lifecycle import LifecycleContext

_SUPPORTED_VERSIONS = {"0.3.3", "0.7.1"}
PREDICTION = 16
EXECUTION = 4
HISTORY = 2
FEATURES = 128
PROPRIOCEPTION = 18
ACTION_SIZE = 7
TASK_IDS = ("maniskill_pick_cube", "maniskill_push_cube", "maniskill_stack_cube")
PEG_TASK = "maniskill_peg_insertion_side"


class _NativeDiffusion:
    action_size = ACTION_SIZE
    state_prefix = PROPRIOCEPTION

    def __init__(self, model: Any, task_id: str) -> None:
        self.model = model
        self.task_id = task_id
        self.previous: np.ndarray | None = None
        self.generator: Any = None
        self.last_plan: dict[str, Any] | None = None

    def reset(self, *, task: Any, seed: int) -> None:
        import torch

        if task.task_id != self.task_id:
            raise ValueError(f"checkpoint for {self.task_id} cannot run {task.task_id}")
        self.previous = None
        self.last_plan = None
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.model.reset()

    def observe(self, observation: dict[str, Any]) -> None:
        self.previous = flatten_observation(observation, FEATURES).astype(np.float32)

    def predict_action(self, observation: dict[str, Any]) -> np.ndarray:
        import torch

        space = observation.get("action_space", {})
        size = self.action_size
        if (space.get("type") != "box" or space.get("shape") != [size]
                or space.get("low") != [-1.0] * size or space.get("high") != [1.0] * size):
            raise ValueError(f"Diffusion Policy requires {size} normalized commands")
        if self.generator is None:
            raise RuntimeError("reset the Diffusion Policy before requesting actions")
        current = flatten_observation(observation, FEATURES).astype(np.float32)
        previous = current if self.previous is None else self.previous
        history = torch.from_numpy(np.stack((previous, current))).unsqueeze(0)
        if not torch.isfinite(history).all():
            raise ValueError("Diffusion Policy observations must be finite")
        started = perf_counter_ns()
        with torch.inference_mode():
            # The pilot configuration requires identity transforms for the
            # two state features and all action dimensions.
            inputs = {
                "observation.state": history[..., :self.state_prefix],
                "observation.environment_state": history[..., self.state_prefix:],
            }
            diffusion = self.model.diffusion
            condition = diffusion._prepare_global_conditioning(inputs)
            sampled = diffusion.conditional_sample(1, global_cond=condition, generator=self.generator)
            planned = sampled.cpu().numpy()
        finished = perf_counter_ns()
        if (planned.shape != (1, PREDICTION, size) or not np.isfinite(planned).all()
                or np.any(np.abs(planned) > 1.0)):
            raise ValueError(f"Diffusion Policy must generate {PREDICTION} finite, bounded {size}-dimensional commands")
        # The first prediction is for the historical observation. LeRobot commits from the current observation.
        committed = planned[0, HISTORY - 1:HISTORY - 1 + EXECUTION].copy()
        self.last_plan = {"started_ns": started, "generated_ns": finished, "actions": planned[0].tolist(),
                          "history": history[0].tolist()}
        return committed


class PegInsertionDiffusion(_NativeDiffusion):
    """Apply the peg geometry representation to each control-step observation."""

    def __init__(
        self, model: Any, task_id: str, *, layout: PegFeatureLayout = "relative-v1",
        training_seeds: tuple[int, ...] = (),
    ) -> None:
        super().__init__(model, task_id)
        self.layout = layout
        self.training_seeds = training_seeds

    def reset(self, *, task: Any, seed: int) -> None:
        validate_maniskill_seed_schedule([seed], training_episode_seeds=self.training_seeds, redact_seeds=True)
        super().reset(task=task, seed=seed)

    def observe(self, observation: dict[str, Any]) -> None:
        super().observe(peg_insertion_observation(observation, layout=self.layout))

    def predict_action(self, observation: dict[str, Any]) -> np.ndarray:
        return super().predict_action(peg_insertion_observation(observation, layout=self.layout))


class PushTDiffusion(_NativeDiffusion):
    """Record history once per executed step, including steps inside a chunk."""

    action_size = STICK_ACTIONS
    state_prefix = STICK_JOINT_FEATURES

    def __init__(self, model: Any, training_seeds: tuple[int, ...]) -> None:
        super().__init__(model, PUSH_T)
        self.training_seeds = training_seeds
        self.history: PushTHistory | None = None

    def reset(self, *, task: Any, seed: int) -> None:
        self.history = None
        validate_maniskill_seed_schedule([seed], training_episode_seeds=self.training_seeds, redact_seeds=True)
        super().reset(task=task, seed=seed)
        self.history = PushTHistory()

    def _encoded(self, observation: dict[str, Any], *, advance: bool) -> dict[str, Any]:
        if self.history is None:
            raise RuntimeError("reset the PushT policy before use")
        return {**observation, "raw": self.history.encode(observation["raw"], advance=advance)}

    def predict_action(self, observation: dict[str, Any]) -> np.ndarray:
        return super().predict_action(self._encoded(observation, advance=False))

    def observe(self, observation: dict[str, Any]) -> None:
        super().observe(self._encoded(observation, advance=True))


class ManiSkillDiffusionPolicy(DiffusionPolicyAdapter):
    """The pilot adapter is also a runner lifecycle hook for control-step observations."""

    component_id = "maniskill_diffusion_v1"

    def __init__(self, model: _NativeDiffusion, identity: dict[str, Any]) -> None:
        super().__init__(model)
        if isinstance(model, PegInsertionDiffusion):
            identity = {
                **identity,
                "preprocessing_sha256": {
                    **identity["preprocessing_sha256"],
                    "peg_geometry": {
                        "layout": model.layout,
                        "sha256": geometry_digest(model.layout),
                        "dimension": FEATURES,
                    },
                },
            }
        if isinstance(model, PushTDiffusion):
            identity = {
                **identity,
                "preprocessing_sha256": {
                    **identity["preprocessing_sha256"],
                    "push_t": {
                        "layout": PUSH_T_LAYOUT, "dimension": FEATURES, "state_prefix": model.state_prefix,
                        "action_dimension": model.action_size, "scipy": version("scipy"),
                        "encoder_sha256": file_digest(Path(PushTHistory.encode.__code__.co_filename)),
                    },
                },
            }
        self.identity = identity
        self.digests = artifact_digests(identity)

    def on_lifecycle(self, context: LifecycleContext, payload: Any) -> None:
        if context.phase == "before_step" and context.branch_kind is None:
            self.model.observe(payload["observation"])

    def control_step_hook(self) -> ManiSkillDiffusionPolicy:
        return self

    def last_action_prediction(self) -> tuple[list[list[float]], int]:
        """Return the complete sample and first executable index for conformance."""
        if self.model.last_plan is None:
            raise ValueError("the diffusion policy has no current prediction")
        return self.model.last_plan["actions"], HISTORY - 1

    def identity_artifacts(self) -> dict[str, Any]:
        return self.identity

    def metadata(self) -> dict[str, Any]:
        return {"adapter_id": "diffusion", "policy_id": "diffusion_policy", "policy_family": "diffusion_policy",
                "policy_version": "0.1.0", "checkpoint_id": f"diffusion-{self.digests['checkpoint_sha256'][:16]}",
                "observation_modalities": ["state_dict"], "action_representation": "pd_ee_delta_pose",
                "action_dimension": getattr(self.model, "action_size", ACTION_SIZE), "device": "cpu",
                "prediction_horizon": PREDICTION, "execution_horizon": EXECUTION,
                "state_semantics": "episode_reset_only", **self.digests}

    def state_restore_capability(self) -> dict[str, Any]:
        return {"supported": False, "fidelity": "episode_reset_only", "exact": False,
                "captures_rng": False, "reason": "observation history and sampler RNG are reset per episode"}


def _peg_checkpoint(model: Any, training: dict[str, Any]) -> PegInsertionDiffusion:
    layout = training.get("layout")
    if (
        training.get("task") != PEG_TASK or layout not in ("contact-v2", "clearance-v3")
        or training.get("geometry_sha256") != geometry_digest(layout)
        or training.get("prediction_type") != model.config.prediction_type
    ):
        raise ValueError("PegInsertionSide checkpoint geometry or prediction type differs from training")
    return PegInsertionDiffusion(model, PEG_TASK, layout=layout, training_seeds=_training_seeds(training, "PegInsertionSide"))


def _training_seeds(training: dict[str, Any], label: str) -> tuple[int, ...]:
    sources = training.get("sources")
    if not isinstance(sources, list) or not sources or any(
        not isinstance(source, dict) or not isinstance(source.get("training_seeds"), list)
        or not source["training_seeds"] for source in sources
    ):
        raise ValueError(f"missing {label} training seed inventory")
    seeds = tuple(seed for source in sources for seed in source["training_seeds"])
    if (
        any(type(seed) is not int or not 0 <= seed < MANISKILL_SEED_SPACE for seed in seeds)
        or len(set(seeds)) != len(seeds) or len(seeds) != training.get("training_demos")
    ):
        raise ValueError(f"inconsistent {label} training seed inventory")
    return seeds


def _push_t_checkpoint(model: Any, training: dict[str, Any]) -> PushTDiffusion:
    if (
        training.get("task") != PUSH_T or training.get("layout") != PUSH_T_LAYOUT
        or training.get("geometry_sha256") != file_digest(Path(PushTHistory.encode.__code__.co_filename))
        or training.get("prediction_type") != model.config.prediction_type
    ):
        raise ValueError("PushT checkpoint geometry or prediction type differs from training")
    return PushTDiffusion(model, _training_seeds(training, "PushT"))


def load_maniskill_diffusion(checkpoint_root: Path, task_id: str) -> ManiSkillDiffusionPolicy:
    """Load a checkpoint verified against the local pilot parity manifest."""
    installed_version = version("lerobot")
    if installed_version not in _SUPPORTED_VERSIONS or task_id not in (*TASK_IDS, PEG_TASK, PUSH_T):
        raise ValueError("the Diffusion Policy pilot requires LeRobot 0.3.3 or 0.7.1 and a supported ManiSkill task")
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    directory = checkpoint_root / task_id
    manifest = json.loads((checkpoint_root / "parity.json").read_text(encoding="utf-8"))
    pinned = manifest["models"][task_id]["sha256"]
    sources = {name: file_digest(directory / name) for name in ("config.json", "model.safetensors", "training.json")}
    if sources != pinned:
        raise ValueError(f"diffusion checkpoint inputs differ from the verified manifest for {task_id}")
    training = json.loads((directory / "training.json").read_bytes())
    model = DiffusionPolicy.from_pretrained(directory, local_files_only=True, strict=True).eval()
    if any(file_digest(directory / name) != digest for name, digest in sources.items()):
        raise ValueError(f"diffusion checkpoint files changed while loading {task_id}")
    config = model.config
    prefix = STICK_JOINT_FEATURES if task_id == PUSH_T else PROPRIOCEPTION
    commands = STICK_ACTIONS if task_id == PUSH_T else ACTION_SIZE
    expected_inputs = {"observation.state": (prefix,), "observation.environment_state": (FEATURES - prefix,)}
    if ((config.n_obs_steps, config.horizon, config.n_action_steps) != (HISTORY, PREDICTION, EXECUTION)
            or {key: tuple(feature.shape) for key, feature in config.input_features.items()} != expected_inputs
            or tuple(config.action_feature.shape) != (commands,) or config.device != "cpu"
            or any(config.normalization_mapping[key].value != "IDENTITY" for key in ("STATE", "ENV", "ACTION"))):
        raise ValueError("unexpected Diffusion Policy checkpoint configuration")
    identity = {
        "checkpoint_sha256": {"task": task_id, "files": sources},
        "preprocessing_sha256": {"version": 1, "task": task_id, "lerobot": installed_version,
                                 "diffusers": version("diffusers"), "torch": version("torch"),
                                 "wrapper_sha256": file_digest(Path(__file__)),
                                 "features_sha256": file_digest(Path(flatten_observation.__code__.co_filename)),
                                 "features": FEATURES, "state_prefix": prefix, "normalization": "identity",
                                 "observation_history": HISTORY, "prediction": PREDICTION, "action_window": [1, 5]},
    }
    if task_id == PEG_TASK:
        native = _peg_checkpoint(model, training)
    elif task_id == PUSH_T:
        native = _push_t_checkpoint(model, training)
    elif "cube_export" in training or "layout" in training or "geometry_sha256" in training:
        from nyssa_bench.baselines.cube_diffusion import cube_checkpoint

        native = cube_checkpoint(model, task_id, training)
        identity["preprocessing_sha256"]["cube_history"] = native.preprocessing()
    else:
        native = _NativeDiffusion(model, task_id)
    return ManiSkillDiffusionPolicy(native, identity)
