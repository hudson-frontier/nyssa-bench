"""A PlugCharger BC policy with a learned goal-frame insertion stage."""

import json
from pathlib import Path

import numpy as np

from nyssa_bench.baselines.charger_local import LAYOUT, WIDTH, encoder_digest, predict
from nyssa_bench.baselines.contact_features import CHARGER
from nyssa_bench.policies.identity import file_digest
from nyssa_bench.policies.stack_tool_bc import ContactRoboMimicPolicy


class LocalChargerRoboMimicPolicy(ContactRoboMimicPolicy):
    def __init__(self, *, checkpoint_dir: str | Path, head: str | Path):
        self._manifest = Path(checkpoint_dir) / "task_robomimic_manifest.json"
        self._manifest_sha = file_digest(self._manifest)
        self._head = Path(head)
        self._head_sha = file_digest(self._head)
        super().__init__(checkpoint_dir=checkpoint_dir)
        local = json.loads(self._head.read_bytes())
        if (
            self._task_ids != {CHARGER} or local.get("layout") != LAYOUT
            or local.get("encoder_sha256") != encoder_digest() or local.get("manifest_sha256") != self._manifest_sha
        ):
            raise ValueError("PlugCharger local model differs from its training manifest or encoder")
        self._weights = np.asarray(local.get("weights"))
        if (
            self._weights.shape != (WIDTH, 7) or self._weights.dtype.kind not in "fiu"
            or not np.isfinite(self._weights).all()
        ):
            raise ValueError("invalid PlugCharger regression weights")
        self._check_files()

    def _check_files(self):
        if file_digest(self._head) != self._head_sha or file_digest(self._manifest) != self._manifest_sha:
            raise ValueError("PlugCharger head or training manifest changed after loading")

    def prepare_identity(self, tasks):
        self._check_files()
        super().prepare_identity(tasks)

    def identity_artifacts(self):
        identity = super().identity_artifacts()
        identity["checkpoint_sha256"]["insertion"] = self._head_sha
        identity["preprocessing_sha256"]["insertion"] = {
            "layout": LAYOUT, "encoder": encoder_digest(), "adapter": file_digest(Path(__file__)),
        }
        return identity

    def reset(self, task=None, seed=None):
        self._history = None
        self.current_task_id = None
        if getattr(task, "task_id", None) != CHARGER or getattr(task, "engine", None) != "maniskill":
            raise ValueError("expected a ManiSkill PlugCharger task")
        self.prepare_identity([task])
        super().reset(task=task, seed=seed)

    def act(self, observation):
        # Keep the BC history current even if the plug later leaves the insertion region.
        action = super().act(observation)
        local = predict(observation["raw"], self._weights)
        return action if local is None else local
