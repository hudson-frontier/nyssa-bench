"""Route the three state-based cube BC checkpoints as one policy."""

import json
import os
from pathlib import Path
from typing import Any

from nyssa_bench.engines.maniskill_seeds import validate_maniskill_seed_schedule
from nyssa_bench.policies.base import Policy
from nyssa_bench.policies.identity import artifact_digests, file_digest
from nyssa_bench.policies.pick_cube_bc import PickCubeRoboMimicPolicy
from nyssa_bench.policies.push_cube_bc import PushCubeRoboMimicPolicy
from nyssa_bench.policies.stack_tool_bc import StackToolRoboMimicPolicy

ROUTES = {
    "maniskill_pick_cube": PickCubeRoboMimicPolicy,
    "maniskill_push_cube": PushCubeRoboMimicPolicy,
    "maniskill_stack_cube": StackToolRoboMimicPolicy,
}
FORMAT = "nyssa-cube-bc-v1"
MANIFEST = "task_robomimic_manifest.json"


def route_files(task: str) -> tuple[str, ...]:
    return (MANIFEST, f"{task}.pth", f"{task}.hdf5", f"configs/{task}_bc.json")


def check_files(root: Path, task: str, hashes: dict[str, str]) -> None:
    if set(hashes) != set(route_files(task)):
        raise ValueError("incomplete cube BC file inventory")
    for name, digest in hashes.items():
        path = root / task / name
        if not path.resolve().is_relative_to(root.resolve()) or not path.is_file() or file_digest(path) != digest:
            raise ValueError("cube BC file differs from the bundle inventory")


class CubeRoboMimicPolicy(Policy):
    """Keep a fixed collection identity even for a single-task conformance probe."""

    def __init__(self, *, root: Path | None = None) -> None:
        self.root = Path(root or os.environ.get("NYSSA_CUBE_BC_DIR", "checkpoints/cube_bc"))
        self._index = self.root / "bundle.json"
        self._digest = file_digest(self._index)
        self._bundle = json.loads(self._index.read_bytes())
        if self._bundle.get("format") != FORMAT or set(self._bundle["tasks"]) != set(ROUTES):
            raise ValueError("expected all three cube BC routes")
        self._policies = {}
        self._current = None
        self._identity = None
        self._excluded = self._bundle["excluded_starts"]
        if not self._excluded or not all(type(seed) is int and seed >= 0 for seed in self._excluded):
            raise ValueError("invalid cube training exclusions")
        validate_maniskill_seed_schedule(self._excluded, redact_seeds=True)
        for task, adapter in ROUTES.items():
            check_files(self.root, task, self._bundle["tasks"][task])
            policy = adapter(checkpoint_dir=self.root / task)
            if policy._manifest_tasks != {task} or not policy._training_seeds[task] <= set(self._excluded):
                raise ValueError("cube BC training tasks or starts differ from the bundle")
            self._policies[task] = policy

    def prepare_identity(self, tasks: Any) -> None:
        from nyssa_bench.core.task import TaskSpec

        selected = {t.task_id for t in tasks}
        if not selected or not selected <= ROUTES.keys():
            raise ValueError("expected a supported cube BC task")
        if file_digest(self._index) != self._digest:
            raise ValueError("cube BC bundle changed after loading")
        for task, policy in self._policies.items():
            hashes = self._bundle["tasks"][task]
            check_files(self.root, task, hashes)
            policy.prepare_identity([TaskSpec.load(task)])
            if policy._checkpoint_records[task]["sha256"] != hashes[f"{task}.pth"]:
                raise ValueError("loaded cube checkpoint differs from the bundle")
        self._identity = artifact_digests(self.identity_artifacts())

    def identity_artifacts(self) -> dict[str, Any]:
        children = {task: policy.identity_artifacts() for task, policy in self._policies.items()}
        return {
            "checkpoint_sha256": {
                "format": FORMAT, "tasks": {task: record["checkpoint_sha256"] for task, record in children.items()},
            },
            "preprocessing_sha256": {
                "format": FORMAT, "router": file_digest(Path(__file__)), "bundle": self._digest,
                "tasks": {task: record["preprocessing_sha256"] for task, record in children.items()},
            },
        }

    def metadata(self) -> dict[str, Any]:
        fields = {
            "adapter_id": "cube_robomimic", "policy_id": "robomimic_bc", "policy_family": "robomimic_bc",
            "policy_version": "0.1.0", "action_dimension": 7, "action_representation": "pd_ee_delta_pose",
            "prediction_horizon": 1, "execution_horizon": 1, "observation_modalities": ["state_dict"],
            "training_seed_counts": {k: len(p._training_seeds[k]) for k, p in self._policies.items()},
        }
        if self._identity:
            fields.update(checkpoint_id=f"cube-bc-{self._identity['checkpoint_sha256'][:16]}", **self._identity)
        return fields

    def reset(self, task: Any | None = None, seed: int | None = None) -> None:
        self._current = None
        key = getattr(task, "task_id", None)
        if key not in self._policies or getattr(task, "engine", None) != "maniskill" or seed is None:
            raise ValueError("expected a seeded ManiSkill cube task")
        validate_maniskill_seed_schedule([seed], training_episode_seeds=self._excluded, redact_seeds=True)
        if self._identity is None:
            self.prepare_identity([task])
        policy = self._policies[key]
        policy.reset(task=task, seed=seed)
        self._current = policy

    def act(self, observation: dict[str, Any]) -> Any:
        if self._current is None:
            raise RuntimeError("reset the cube BC policy before acting")
        return self._current.act(observation)
