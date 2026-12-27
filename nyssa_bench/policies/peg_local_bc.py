"""Combine a frozen RoboMimic BC model and a fitted local BC head."""

import json
from pathlib import Path
from typing import Any

import numpy as np

from nyssa_bench.baselines.features import (
    action_space_contract,
    validate_action_space_contract,
)
from nyssa_bench.baselines.peg_alignment import encode_peg, geometry_digest
from nyssa_bench.baselines.peg_local import (
    LOCAL_LAYOUT,
    LOCAL_WIDTH,
    local_digest,
    local_prediction,
)
from nyssa_bench.engines.maniskill_peg import PEG_TASK
from nyssa_bench.policies.identity import file_digest
from nyssa_bench.policies.robomimic_adapter import PegInsertionRoboMimicPolicy


class LocalPegRoboMimicPolicy(PegInsertionRoboMimicPolicy):
    """Use the learned hole-frame model only on a held peg near the opening."""

    def __init__(self, *, checkpoint_dir: str | Path, head: str | Path) -> None:
        self._head = Path(head)
        self._manifest = Path(checkpoint_dir) / "task_robomimic_manifest.json"
        self._manifest_digest = file_digest(self._manifest)
        self._head_digest = file_digest(self._head)
        super().__init__(checkpoint_dir=checkpoint_dir, layout="clearance-v3")
        doc = json.loads(self._manifest.read_bytes())
        local = json.loads(self._head.read_bytes())
        record = doc["tasks"].get(PEG_TASK, {})
        if (
            self._manifest_tasks != {PEG_TASK} or doc.get("format") != "nyssa-task-robomimic-export-v3"
            or record.get("feature_layout") != self.layout or record.get("features_sha256") != geometry_digest(self.layout)
            or local.get("layout") != LOCAL_LAYOUT or local.get("encoder_sha256") != local_digest()
            or local.get("manifest_sha256") != self._manifest_digest
        ):
            raise ValueError("local peg head differs from BC training manifest or geometry")
        if self._action_transforms[PEG_TASK] != {
            "format": "nyssa-action-minmax-v1", "shape": [7], "low": [-1.0] * 7, "high": [1.0] * 7,
        }:
            raise ValueError("local peg policy requires seven normalized pose and gripper commands")
        self._weights = np.asarray(local.get("weights"))
        if (
            self._weights.shape != (LOCAL_WIDTH, 7) or self._weights.dtype.kind not in "fiu"
            or not np.isfinite(self._weights).all()
        ):
            raise ValueError("invalid local peg weights")
        self._check_files()

    def _check_files(self) -> None:
        if file_digest(self._head) != self._head_digest or file_digest(self._manifest) != self._manifest_digest:
            raise ValueError("local peg head or training manifest changed after loading")

    def prepare_identity(self, tasks: Any) -> None:
        self._check_files()
        super().prepare_identity(tasks)

    def identity_artifacts(self) -> dict[str, Any]:
        identity = super().identity_artifacts()
        identity["checkpoint_sha256"]["local_regression"] = self._head_digest
        identity["preprocessing_sha256"]["local_regression"] = {
            "layout": LOCAL_LAYOUT, "implementation": local_digest(), "adapter": file_digest(Path(__file__)),
        }
        return identity

    def reset(self, task: Any | None = None, seed: int | None = None) -> None:
        self.current_task_id = None
        if getattr(task, "task_id", None) != PEG_TASK:
            raise ValueError("local peg policy requires PegInsertionSide")
        self.prepare_identity([task])
        try:
            super().reset(task=task, seed=seed)
        except Exception:
            self.current_task_id = None
            raise

    def act(self, observation: dict[str, Any]) -> Any:
        if self.current_task_id != PEG_TASK:
            raise RuntimeError("reset the local peg policy before acting")
        validate_action_space_contract(action_space_contract(observation), self._action_transforms[PEG_TASK])
        flat = encode_peg(observation["raw"], layout=self.layout)
        command = local_prediction(flat, self._weights)
        if command is None:
            return super().act(observation)
        return command
