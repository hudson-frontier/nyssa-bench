"""Load a PickCube history checkpoint and reset its observed motion state."""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path
from typing import Any

from nyssa_bench.baselines.pick_cube_features import PICK, PICK_LAYOUT, PickCubeHistory
from nyssa_bench.policies.identity import file_digest
from nyssa_bench.policies.robomimic_adapter import (
    TaskRoboMimicPolicy,
    _model_feature_dim,
)


class PickCubeRoboMimicPolicy(TaskRoboMimicPolicy):
    """Apply the PickCube history layout only to checkpoints trained with it."""

    def __init__(self, *, checkpoint_dir: str | Path) -> None:
        super().__init__(checkpoint_dir=checkpoint_dir)
        self._history: PickCubeHistory | None = None
        if self._manifest_tasks != {PICK}:
            raise ValueError("expected a PickCube task manifest")
        manifest = json.loads((self.checkpoint_dir / "task_robomimic_manifest.json").read_bytes())
        record = manifest["tasks"][PICK]
        if (
            manifest.get("format") != "nyssa-task-robomimic-export-v3" or manifest.get("feature_dim") != 128
            or self.feature_dim not in (None, 128) or record.get("feature_layout") != PICK_LAYOUT
            or record.get("features_sha256") != file_digest(Path(PickCubeHistory.encode.__code__.co_filename))
        ):
            raise ValueError("PickCube requires its 128-feature training layout and encoder")
        if self._action_transforms[PICK] != {
            "format": "nyssa-action-minmax-v1", "shape": [7], "low": [-1.0] * 7, "high": [1.0] * 7,
        }:
            raise ValueError("PickCube requires seven normalized Cartesian actions")

    def prepare_identity(self, tasks: Any) -> None:
        tasks = tuple(tasks)
        if {task.task_id for task in tasks} != {PICK}:
            raise ValueError("PickCube history requires the PickCube task")
        super().prepare_identity(tasks)
        if _model_feature_dim(self._models[PICK], override=None) != 128:
            raise ValueError("PickCube requires a 128-feature checkpoint")

    def reset(self, task: Any | None = None, seed: int | None = None) -> None:
        self._history = None
        self.current_task_id = None
        if getattr(task, "task_id", None) != PICK:
            raise ValueError("PickCube history requires the PickCube task")
        self.prepare_identity([task])
        super().reset(task=task, seed=seed)
        self._history = PickCubeHistory()

    def act(self, observation: dict[str, Any]) -> Any:
        if self._history is None or self.current_task_id != PICK:
            raise RuntimeError("reset the PickCube policy before acting")
        return super().act({**observation, "raw": self._history.encode(observation["raw"])})

    def identity_artifacts(self) -> dict[str, Any]:
        artifacts = super().identity_artifacts()
        artifacts["preprocessing_sha256"]["pick_cube"] = {
            "layout": PICK_LAYOUT, "dimension": 128,
            "encoder_sha256": file_digest(Path(PickCubeHistory.encode.__code__.co_filename)),
            "adapter_sha256": file_digest(Path(__file__)), "scipy": version("scipy"),
        }
        return artifacts
