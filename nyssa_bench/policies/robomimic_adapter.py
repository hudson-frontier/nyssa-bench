from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from nyssa_bench.baselines.features import (
    denormalize_action_from_unit,
    flatten_observation,
)
from nyssa_bench.baselines.peg_alignment import (
    PegFeatureLayout,
    geometry_digest,
    peg_insertion_observation,
)
from nyssa_bench.baselines.peg_insertion_features import PEG_INSERTION_FEATURES
from nyssa_bench.baselines.robomimic_bc import (
    create_robomimic_policy,
    load_robomimic_checkpoint,
)
from nyssa_bench.engines.maniskill_seeds import maniskill_simulator_seed
from nyssa_bench.policies.base import Policy
from nyssa_bench.policies.identity import artifact_digests, file_digest
from nyssa_bench.policies.loaders import (
    call_model,
    load_callable_from_env,
    normalize_action,
    require_model,
)

DEFAULT_ROBOMIMIC_FEATURE_DIM = 256


class RoboMimicPolicy(Policy):
    def __init__(self, model: Any | None = None) -> None:
        loaded = model if model is not None else load_callable_from_env("NYSSA_ROBOMIMIC_POLICY")
        self.model = require_model(
            loaded if loaded is not None else create_robomimic_policy(),
            policy_name="RoboMimicPolicy",
            env_var="NYSSA_ROBOMIMIC_POLICY",
        )
        self.feature_dim = _feature_dim_override()

    def reset(self, task: Any | None = None, seed: int | None = None) -> None:
        _reset_robomimic_model(self.model)

    def act(self, observation: dict[str, Any]) -> Any:
        return _robomimic_action(self.model, observation, feature_dim=self.feature_dim)


class TaskRoboMimicPolicy(Policy):
    """Task-routed RoboMimic policy for one checkpoint per task."""

    def __init__(self, *, checkpoint_dir: str | Path | None = None) -> None:
        self.checkpoint_dir = Path(checkpoint_dir or os.getenv("NYSSA_TASK_ROBOMIMIC_DIR", "checkpoints/robomimic_by_task"))
        self.feature_dim = _feature_dim_override()
        self.current_task_id: str | None = None
        self._models: dict[str, Any] = {}
        self._checkpoint_records: dict[str, dict[str, str]] = {}
        self._checkpoint_paths: dict[str, Path] = {}
        self._action_transforms, self._training_seeds = _load_task_manifest_metadata(self.checkpoint_dir)
        self._maniskill_training_seeds = {
            task: {maniskill_simulator_seed(seed) for seed in seeds}
            for task, seeds in self._training_seeds.items()
        }

    def reset(self, task: Any | None = None, seed: int | None = None) -> None:
        self.current_task_id = str(getattr(task, "task_id", "")) or None
        if self.current_task_id:
            task_key = _checkpoint_key(self.current_task_id)
            training_seeds = self._training_seeds.get(task_key, set())
            comparison_seed = seed
            if seed is not None and getattr(task, "engine", None) == "maniskill":
                comparison_seed = maniskill_simulator_seed(seed)
                training_seeds = self._maniskill_training_seeds.get(task_key, set())
            if comparison_seed in training_seeds and not _allow_training_seed_evaluation():
                raise RuntimeError(
                    f"Evaluation seed {seed} for task '{task_key}' occurs in the RoboMimic training source. "
                    "Use a held-out run seed, or set NYSSA_ALLOW_TRAINING_SEED_EVAL=1 only for a diagnostic smoke test."
                )
            _reset_robomimic_model(self._model_for_task(self.current_task_id))

    def act(self, observation: dict[str, Any]) -> Any:
        if not self.current_task_id:
            raise RuntimeError("Task-routed RoboMimic policy was used before reset(task=...)")
        task_key = _checkpoint_key(self.current_task_id)
        return _robomimic_action(
            self._model_for_task(self.current_task_id),
            observation,
            feature_dim=self.feature_dim,
            expected_action_contract=self._action_transforms.get(task_key),
        )

    def metadata(self) -> dict[str, Any]:
        metadata = {
            "policy_class": self.__class__.__name__,
            "adapter_id": "task_robomimic",
            "policy_id": "robomimic_bc",
            "policy_family": "robomimic_bc",
            "policy_version": "0.1.0",
            "checkpoint_dir": self.checkpoint_dir.as_posix(),
            "feature_dim_override": self.feature_dim,
            "action_output_space": "normalized_-1_1",
            "action_contract_tasks": sorted(self._action_transforms),
            "training_seed_counts": {task: len(seeds) for task, seeds in sorted(self._training_seeds.items())},
        }
        if self._checkpoint_records:
            hashes = artifact_digests(self.identity_artifacts())
            metadata.update(
                checkpoint_id=f"robomimic-{hashes['checkpoint_sha256'][:16]}",
                identity_kind="checkpoint_collection",
                **hashes,
            )
        return metadata

    def prepare_identity(self, tasks: Any) -> None:
        self._identity_task_keys = {_checkpoint_key(task.task_id) for task in tasks}
        for task in tasks:
            key = _checkpoint_key(task.task_id)
            if key in self._checkpoint_paths:
                path = self._checkpoint_paths[key]
                if file_digest(path) != self._checkpoint_records[key]["sha256"]:
                    raise ValueError(f"RoboMimic checkpoint changed after loading: {path}")
            self._model_for_task(task.task_id)

    def identity_artifacts(self) -> dict[str, Any]:
        keys = sorted(getattr(self, "_identity_task_keys", self._checkpoint_records.keys()))
        return {
            "checkpoint_sha256": {
                "format": "nyssa-task-robomimic-checkpoints-v1",
                "tasks": {key: self._checkpoint_records[key] for key in keys},
            },
            "preprocessing_sha256": {
                "format": "nyssa-task-robomimic-preprocessing-v1",
                "implementation": {
                    "adapter": file_digest(Path(__file__)),
                    "features": file_digest(Path(flatten_observation.__code__.co_filename)),
                },
                "tasks": {
                    key: {
                        "feature_dimension": _model_feature_dim(self._models[key], override=self.feature_dim),
                        "action_transform": self._action_transforms.get(key),
                        "training_episode_seeds": sorted(self._training_seeds.get(key, ())),
                    }
                    for key in keys
                },
            },
        }

    def _model_for_task(self, task_id: str) -> Any:
        key = _checkpoint_key(task_id)
        if key not in self._models:
            path = _find_task_checkpoint(self.checkpoint_dir, key).resolve()
            digest = file_digest(path)
            model = load_robomimic_checkpoint(path)
            if file_digest(path) != digest:
                raise ValueError(f"RoboMimic checkpoint changed while loading: {path}")
            self._checkpoint_records[key] = {"sha256": digest}
            self._checkpoint_paths[key] = path
            self._models[key] = model
        return self._models[key]


class PegInsertionRoboMimicPolicy(TaskRoboMimicPolicy):
    """Use the relative geometry representation of a PegInsertionSide checkpoint."""

    def __init__(
        self, *, checkpoint_dir: str | Path | None = None, layout: PegFeatureLayout = "relative-v1",
    ) -> None:
        super().__init__(checkpoint_dir=checkpoint_dir)
        self.layout = layout

    def prepare_identity(self, tasks: Any) -> None:
        tasks = tuple(tasks)
        if {task.task_id for task in tasks} != {"maniskill_peg_insertion_side"}:
            raise ValueError("the peg insertion checkpoint requires the PegInsertionSide task")
        super().prepare_identity(tasks)
        if any(
            _model_feature_dim(model, override=None) != PEG_INSERTION_FEATURES
            for model in self._models.values()
        ) or self.feature_dim not in (None, PEG_INSERTION_FEATURES):
            raise ValueError("peg insertion requires a 128-feature RoboMimic checkpoint")

    def act(self, observation: dict[str, Any]) -> Any:
        return super().act(peg_insertion_observation(observation, layout=self.layout))

    def identity_artifacts(self) -> dict[str, Any]:
        identity = super().identity_artifacts()
        identity["preprocessing_sha256"]["peg_geometry"] = {
            "layout": self.layout,
            "sha256": geometry_digest(self.layout),
            "dimension": PEG_INSERTION_FEATURES,
        }
        return identity


def _robomimic_action(
    model: Any,
    observation: dict[str, Any],
    *,
    feature_dim: int | None,
    expected_action_contract: dict[str, Any] | None = None,
) -> Any:
    resolved_feature_dim = _model_feature_dim(model, override=feature_dim)
    flat_observation = {"flat": flatten_observation(observation, resolved_feature_dim)}
    action = _call_robomimic_model(model, flat_observation)
    return denormalize_action_from_unit(
        action,
        observation,
        expected_contract=expected_action_contract,
    )


def _feature_dim_override() -> int | None:
    value = os.getenv("NYSSA_ROBOMIMIC_FEATURE_DIM")
    if value is None:
        return None
    feature_dim = int(value)
    if feature_dim <= 0:
        raise ValueError("NYSSA_ROBOMIMIC_FEATURE_DIM must be a positive integer")
    return feature_dim


def _model_feature_dim(model: Any, *, override: int | None) -> int:
    if override is not None:
        return override
    value = getattr(model, "_nyssa_flat_feature_dim", None)
    try:
        feature_dim = int(value)
    except (TypeError, ValueError):
        return DEFAULT_ROBOMIMIC_FEATURE_DIM
    return feature_dim if feature_dim > 0 else DEFAULT_ROBOMIMIC_FEATURE_DIM


def _reset_robomimic_model(model: Any) -> None:
    start_episode = getattr(model, "start_episode", None)
    if callable(start_episode):
        start_episode()
    reset = getattr(model, "reset", None)
    if callable(reset):
        reset()


def _call_robomimic_model(model: Any, observation: dict[str, Any]) -> Any:
    for method_name in ("get_action", "predict_action", "select_action", "act"):
        method = getattr(model, method_name, None)
        if callable(method):
            return normalize_action(method(observation))
    if callable(model):
        return normalize_action(model(observation))
    return call_model(model, observation, ("get_action", "predict_action", "select_action", "act"))


def _checkpoint_key(task_id: str) -> str:
    aliases = {
        "maniskill_pick_cube_joint": "maniskill_pick_cube",
        "maniskill_stack_cube_joint": "maniskill_stack_cube",
        "maniskill_push_cube_joint": "maniskill_push_cube",
    }
    return aliases.get(task_id, task_id.removesuffix("_joint"))


def _find_task_checkpoint(checkpoint_dir: Path, task_key: str) -> Path:
    direct = checkpoint_dir / f"{task_key}.pth"
    if direct.exists():
        return direct

    candidates = _task_checkpoint_candidates(checkpoint_dir, task_key)
    if candidates:
        return _latest_model_epoch(candidates)

    expected = [
        direct,
        checkpoint_dir / "checkpoints" / task_key,
        checkpoint_dir / task_key,
    ]
    expected_text = ", ".join(path.as_posix() for path in expected)
    raise RuntimeError(
        f"RoboMimic checkpoint not found for task '{task_key}' under {checkpoint_dir}. "
        "Set NYSSA_TASK_ROBOMIMIC_DIR to either a directory containing task .pth files "
        "or the output directory from `nyssa export-task-robomimic`. "
        f"Expected one of: {expected_text}."
    )


def _task_checkpoint_candidates(checkpoint_dir: Path, task_key: str) -> list[Path]:
    candidates: list[Path] = []
    candidates.extend(_manifest_checkpoint_candidates(checkpoint_dir, task_key))
    if checkpoint_dir.exists():
        task_token = task_key.lower()
        for path in checkpoint_dir.rglob("*.pth"):
            text = path.as_posix().lower()
            if task_token in text and (path.name.startswith("model_epoch_") or path.stem == task_key):
                candidates.append(path)
    return sorted(set(candidates))


def _manifest_checkpoint_candidates(checkpoint_dir: Path, task_key: str) -> list[Path]:
    manifest_path = checkpoint_dir / "task_robomimic_manifest.json"
    if not manifest_path.exists():
        return []
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    tasks = manifest.get("tasks", {})
    if not isinstance(tasks, dict):
        return []
    task_artifacts = tasks.get(task_key)
    if not isinstance(task_artifacts, dict):
        return []
    config_path_value = task_artifacts.get("config")
    if not config_path_value:
        return []
    config_path = _resolve_manifest_path(checkpoint_dir, str(config_path_value))
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    output_dir = Path(str(config.get("train", {}).get("output_dir", "")))
    if not output_dir.exists():
        return []
    return [path for path in output_dir.rglob("model_epoch_*.pth") if path.is_file()]


def _load_task_manifest_metadata(
    checkpoint_dir: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, set[int]]]:
    manifest_path = checkpoint_dir / "task_robomimic_manifest.json"
    if not manifest_path.exists():
        return {}, {}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read RoboMimic task manifest: {manifest_path}") from exc
    tasks = manifest.get("tasks", {})
    if not isinstance(tasks, dict):
        raise RuntimeError(f"RoboMimic task manifest has invalid tasks mapping: {manifest_path}")
    transforms: dict[str, dict[str, Any]] = {}
    training_seeds: dict[str, set[int]] = {}
    for task_key, artifacts in tasks.items():
        if not isinstance(artifacts, dict):
            continue
        transform = artifacts.get("action_transform")
        if isinstance(transform, dict):
            transforms[str(task_key)] = transform
        seeds = artifacts.get("training_episode_seeds")
        if isinstance(seeds, list):
            try:
                training_seeds[str(task_key)] = {int(seed) for seed in seeds}
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"RoboMimic task manifest has invalid training seeds for task '{task_key}'"
                ) from exc
    return transforms, training_seeds


def _allow_training_seed_evaluation() -> bool:
    return os.getenv("NYSSA_ALLOW_TRAINING_SEED_EVAL", "").strip().lower() in {"1", "true", "yes", "on"}


def _resolve_manifest_path(base_dir: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or path.exists():
        return path
    for candidate in (base_dir / value, base_dir.parent / value):
        if candidate.exists():
            return candidate
    return path


def _latest_model_epoch(candidates: list[Path]) -> Path:
    def key(path: Path) -> tuple[int, float, str]:
        match = re.search(r"model_epoch_(\d+)\.pth$", path.name)
        epoch = int(match.group(1)) if match else -1
        try:
            mtime = path.stat().st_mtime
        except OSError:
            mtime = 0.0
        return epoch, mtime, path.as_posix()

    return max(candidates, key=key)
