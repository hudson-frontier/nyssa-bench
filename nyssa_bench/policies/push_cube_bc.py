"""Task-specific RoboMimic BC adapter for the PushCube history layout."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from nyssa_bench.baselines.push_cube import PUSH_FEATURES, PUSH_LAYOUT, PushCubeHistory
from nyssa_bench.policies.identity import file_digest
from nyssa_bench.policies.robomimic_adapter import (
    TaskRoboMimicPolicy,
    _model_feature_dim,
)

TASK_ID = "maniskill_push_cube"


class PushCubeRoboMimicPolicy(TaskRoboMimicPolicy):
    """Keep observation history separate from the checkpoint's action transform."""

    def __init__(self, *, checkpoint_dir: str | Path | None = None) -> None:
        super().__init__(checkpoint_dir=checkpoint_dir)
        self._history = PushCubeHistory()
        path = self.checkpoint_dir / "task_robomimic_manifest.json"
        if self._manifest_tasks is None or TASK_ID not in self._manifest_tasks:
            raise ValueError("PushCube requires a task manifest with the history layout")
        manifest = json.loads(path.read_bytes())
        task = manifest["tasks"][TASK_ID]
        if task.get("features_sha256") != file_digest(Path(PushCubeHistory.encode.__code__.co_filename)):
            raise ValueError("PushCube requires the encoder used for training")
        if (
            manifest.get("format") != "nyssa-task-robomimic-export-v3"
            or manifest.get("feature_dim") != PUSH_FEATURES
            or task.get("feature_layout") != PUSH_LAYOUT
            or self.feature_dim not in (None, PUSH_FEATURES)
        ):
            raise ValueError("PushCube requires the 128-feature push-history-v1 layout")
        if self._action_transforms[TASK_ID] != {
            "format": "nyssa-action-minmax-v1", "shape": [7], "low": [-1.0] * 7, "high": [1.0] * 7,
        }:
            raise ValueError("PushCube requires seven normalized Cartesian actions")

    def prepare_identity(self, tasks: Any) -> None:
        tasks = tuple(tasks)
        if {task.task_id for task in tasks} != {TASK_ID}:
            raise ValueError("PushCube history requires the PushCube task")
        super().prepare_identity(tasks)
        if _model_feature_dim(self._models[TASK_ID], override=None) != PUSH_FEATURES:
            raise ValueError("PushCube requires a 128-feature checkpoint")

    def reset(self, task: Any | None = None, seed: int | None = None) -> None:
        self._history.reset()
        self.current_task_id = None
        if getattr(task, "task_id", None) != TASK_ID:
            raise ValueError("PushCube history requires the PushCube task")
        self.prepare_identity([task])
        try:
            super().reset(task=task, seed=seed)
        except Exception:
            self.current_task_id = None
            raise

    def act(self, observation: dict[str, Any]) -> Any:
        if self.current_task_id != TASK_ID:
            raise RuntimeError("reset the PushCube policy before acting")
        return super().act({**observation, "raw": self._history.encode(observation["raw"])})

    def identity_artifacts(self) -> dict[str, Any]:
        artifacts = super().identity_artifacts()
        artifacts["preprocessing_sha256"]["push_cube"] = {
            "layout": PUSH_LAYOUT,
            "dimension": PUSH_FEATURES,
            "encoder_sha256": file_digest(Path(PushCubeHistory.encode.__code__.co_filename)),
            "adapter_sha256": file_digest(Path(__file__)),
        }
        return artifacts
