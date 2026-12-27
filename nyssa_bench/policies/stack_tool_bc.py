"""Run history-based RoboMimic BC policies from explicit task exports."""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path
from typing import Any, ClassVar

from nyssa_bench.baselines.contact_features import CONTACT_LAYOUTS, ContactHistory
from nyssa_bench.baselines.push_t_features import (
    PUSH_T,
    PUSH_T_LAYOUT,
    STICK_ACTIONS,
    PushTHistory,
)
from nyssa_bench.baselines.stack_tool_features import (
    DIMENSION,
    LAYOUTS,
    ManipulationHistory,
)
from nyssa_bench.policies.identity import file_digest
from nyssa_bench.policies.robomimic_adapter import (
    TaskRoboMimicPolicy,
    _model_feature_dim,
)


def encoder_digest() -> str:
    return file_digest(Path(ManipulationHistory.encode.__code__.co_filename))


class _HistoryRoboMimicPolicy(TaskRoboMimicPolicy):
    """Reset state on every episode and bind the task-specific representation."""

    layouts: dict[str, str]
    history: type[ManipulationHistory | ContactHistory | PushTHistory]
    action_size = 7

    def _encoder_digest(self) -> str:
        return file_digest(Path(self.history.encode.__code__.co_filename))

    def __init__(self, *, checkpoint_dir: str | Path) -> None:
        super().__init__(checkpoint_dir=checkpoint_dir)
        self._history = None
        if not self._manifest_tasks or not self._manifest_tasks <= self.layouts.keys():
            raise ValueError(f"expected a task manifest for {sorted(self.layouts)}")
        self._task_ids = self._manifest_tasks
        manifest = json.loads((self.checkpoint_dir / "task_robomimic_manifest.json").read_bytes())
        if (
            manifest.get("format") != "nyssa-task-robomimic-export-v3" or manifest.get("feature_dim") != DIMENSION
            or self.feature_dim not in (None, DIMENSION)
        ):
            raise ValueError("expected a 128-feature task export")
        for task_id in self._manifest_tasks:
            record = manifest["tasks"][task_id]
            if (
                record.get("feature_layout") != self.layouts[task_id]
                or record.get("features_sha256") != self._encoder_digest()
            ):
                raise ValueError("task layout or feature encoder differs from training")
            if self._action_transforms[task_id] != {
                "format": "nyssa-action-minmax-v1", "shape": [self.action_size],
                "low": [-1.0] * self.action_size, "high": [1.0] * self.action_size,
            }:
                raise ValueError(f"expected {self.action_size} normalized Cartesian commands")

    def prepare_identity(self, tasks: Any) -> None:
        tasks = tuple(tasks)
        if not tasks or any(task.task_id not in self._task_ids for task in tasks):
            raise ValueError("expected a task from the training manifest")
        super().prepare_identity(tasks)
        if any(_model_feature_dim(self._models[t.task_id], override=None) != DIMENSION for t in tasks):
            raise ValueError("expected a 128-feature RoboMimic checkpoint")

    def reset(self, task: Any | None = None, seed: int | None = None) -> None:
        self._history = None
        self.current_task_id = None
        if task is None or getattr(task, "task_id", None) not in self._task_ids:
            raise ValueError("task is absent from the training manifest")
        model = self._model_for_task(task.task_id)
        if _model_feature_dim(model, override=None) != DIMENSION:
            raise ValueError("expected a 128-feature RoboMimic checkpoint")
        super().reset(task=task, seed=seed)
        self._history = self.history(task.task_id)

    def act(self, observation: dict[str, Any]) -> Any:
        if self._history is None or self._history.task_id != self.current_task_id:
            raise RuntimeError("reset the history checkpoint before acting")
        return super().act({**observation, "raw": self._history.encode(observation["raw"])})

    def identity_artifacts(self) -> dict[str, Any]:
        artifacts = super().identity_artifacts()
        preprocessing = artifacts["preprocessing_sha256"]
        preprocessing["task_geometry"] = {
            "layouts": {task: self.layouts[task] for task in preprocessing["tasks"]},
            "dimension": DIMENSION, "encoder_sha256": self._encoder_digest(),
            "adapter_sha256": file_digest(Path(__file__)), "scipy": version("scipy"),
        }
        return artifacts


class StackToolRoboMimicPolicy(_HistoryRoboMimicPolicy):
    """Use the StackCube and PullCubeTool feature layouts."""

    layouts = LAYOUTS
    history = ManipulationHistory


class ContactRoboMimicPolicy(_HistoryRoboMimicPolicy):
    """Use the PlaceSphere and PlugCharger feature layouts."""

    layouts = CONTACT_LAYOUTS
    history = ContactHistory


class PushTRoboMimicPolicy(_HistoryRoboMimicPolicy):
    """Predict six Cartesian commands for the Panda stick without a gripper."""

    layouts: ClassVar[dict[str, str]] = {PUSH_T: PUSH_T_LAYOUT}
    history = PushTHistory
    action_size = STICK_ACTIONS
