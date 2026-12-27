"""Routed LeRobot diffusion checkpoints with the cube BC history transforms."""

import os
import re
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path

from nyssa_bench.baselines.lerobot_diffusion import (
    TASK_IDS,
    ManiSkillDiffusionPolicy,
    _NativeDiffusion,
    _training_seeds,
    load_maniskill_diffusion,
)
from nyssa_bench.baselines.pick_cube_features import PICK, PICK_LAYOUT, PickCubeHistory
from nyssa_bench.baselines.push_cube import PUSH_LAYOUT, PushCubeHistory
from nyssa_bench.baselines.stack_tool_features import (
    LAYOUTS,
    STACK,
    ManipulationHistory,
)
from nyssa_bench.engines.maniskill_seeds import validate_maniskill_seed_schedule
from nyssa_bench.policies.identity import file_digest


def _encoder(task):
    if task == PICK:
        return PICK_LAYOUT, PickCubeHistory()
    if task == STACK:
        return LAYOUTS[STACK], ManipulationHistory(STACK)
    if task == "maniskill_push_cube":
        return PUSH_LAYOUT, PushCubeHistory()
    raise ValueError("expected a supported cube task")


class CubeDiffusion(_NativeDiffusion):
    """Commit history only on the main control-step hook, including cached commands."""

    def __init__(self, model, task_id, excluded, bundle):
        super().__init__(model, task_id)
        self.excluded = tuple(excluded)
        self.bundle = bundle
        self.history = None

    def preprocessing(self):
        layout, encoder = _encoder(self.task_id)
        return {
            "layout": layout, "encoder_sha256": file_digest(Path(encoder.encode.__code__.co_filename)),
            "adapter_sha256": file_digest(Path(__file__)), "scipy": version("scipy"), "numpy": version("numpy"),
        }

    def reset(self, *, task, seed):
        self.history = None
        self.last_plan = None
        validate_maniskill_seed_schedule([seed], training_episode_seeds=self.excluded, redact_seeds=True)
        super().reset(task=task, seed=seed)
        _, self.history = _encoder(self.task_id)

    def _encode(self, observation, *, advance):
        if self.history is None:
            raise RuntimeError("reset the cube diffusion model before use")
        history = self.history if advance else deepcopy(self.history)
        return {**observation, "raw": history.encode(observation["raw"])}

    def predict_action(self, observation):
        return super().predict_action(self._encode(observation, advance=False))

    def observe(self, observation):
        super().observe(self._encode(observation, advance=True))


def cube_checkpoint(model, task_id, training):
    layout, encoder = _encoder(task_id)
    export = training.get("cube_export")
    digest = file_digest(Path(encoder.encode.__code__.co_filename))
    if (
        not isinstance(export, dict) or training.get("task") != task_id or training.get("layout") != layout
        or training.get("geometry_sha256") != digest or export.get("encoder_sha256") != digest
        or training.get("prediction_type") != model.config.prediction_type
        or any(not isinstance(export.get(key), str) or not re.fullmatch("[a-f0-9]{64}", export[key])
               for key in ("bundle_sha256", "reference_sha256", "reader_sha256", "dataset_sha256"))
    ):
        raise ValueError("cube checkpoint differs from its trained history layout")
    seeds = _training_seeds(training, task_id)
    excluded = export.get("excluded_starts")
    if (
        not isinstance(excluded, list) or not all(type(s) is int and s >= 0 for s in excluded)
        or len(excluded) != len(set(excluded)) or not set(seeds) <= set(excluded)
    ):
        raise ValueError("invalid cube training exclusions")
    validate_maniskill_seed_schedule(excluded, redact_seeds=True)
    return CubeDiffusion(model, task_id, excluded, export["bundle_sha256"])


class RoutedCubeDiffusion(ManiSkillDiffusionPolicy):
    """One policy identity for a three-task collection trained on a common bundle."""

    def __init__(self, root: Path):
        policies = {task: load_maniskill_diffusion(root, task) for task in TASK_IDS}
        if not all(isinstance(p.model, CubeDiffusion) for p in policies.values()):
            raise ValueError("cube routing requires history checkpoints")
        self.models = {task: p.model for task, p in policies.items()}
        if len({(m.bundle, m.excluded) for m in self.models.values()}) != 1:
            raise ValueError("cube checkpoints must share their training bundle and exclusions")
        identity = {
            key: {"tasks": {task: p.identity_artifacts()[key] for task, p in policies.items()}}
            for key in ("checkpoint_sha256", "preprocessing_sha256")
        }
        super().__init__(next(iter(self.models.values())), identity)
        self._ready = False

    def metadata(self):
        return {**super().metadata(), "policy_id": "diffusion_action_chunk"}

    def reset(self, task=None, seed=None):
        self._ready = False
        key = getattr(task, "task_id", None)
        if key not in self.models or getattr(task, "engine", None) != "maniskill" or seed is None:
            raise ValueError("expected a seeded ManiSkill cube task")
        self.model = self.models[key]
        self.model.reset(task=task, seed=seed)
        self._ready = True

    def act(self, observation):
        if not self._ready:
            raise RuntimeError("reset the cube diffusion policy before acting")
        return super().act(observation)

    def last_action_prediction(self):
        if not self._ready:
            raise RuntimeError("reset the cube diffusion policy before using predictions")
        return super().last_action_prediction()

    def on_lifecycle(self, context, payload):
        if (
            context.phase == "before_step" and context.branch_kind is None
            and (not self._ready or context.task_id != self.model.task_id)
        ):
            raise RuntimeError("cube history update differs from the active task")
        super().on_lifecycle(context, payload)


def create_policy():
    return RoutedCubeDiffusion(Path(os.environ["NYSSA_CUBE_DIFFUSION_DIR"]))
