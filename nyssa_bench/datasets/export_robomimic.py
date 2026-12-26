from __future__ import annotations

import json
from pathlib import Path

from typing import Any

import numpy as np

from nyssa_bench.baselines.features import (
    action_space_contract,
    flatten_observation,
    normalize_action_to_unit,
    observation_numeric_values,
    validate_action_space_contract,
)
from nyssa_bench.core.episode import EpisodeResult

MIN_OBSERVATION_PAYLOAD_COVERAGE = 0.95
MIN_FEATURE_VARIANCE = 1e-12
MIN_FEATURE_VARIANCE_STEPS = 32


def export_robomimic_hdf5(
    episodes: list[EpisodeResult],
    path: str | Path,
    *,
    feature_dim: int = 256,
) -> Path:
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError(
            'RoboMimic export requires: python -m pip install "nyssa-bench[dataset]"'
        ) from exc

    validate_robomimic_observations(episodes, feature_dim=feature_dim)
    action_contract = validate_robomimic_actions(episodes)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        data = handle.create_group("data")
        data.attrs["env_args"] = json.dumps(
            {
                "env_name": "NyssaFlat-v0",
                "type": 0,
                "env_kwargs": {
                    "description": "Flat low-dimensional NyssaBench export for offline RoboMimic BC training.",
                },
            }
        )
        data.attrs["nyssa_action_transform"] = json.dumps(action_contract)
        total = 0
        for index, episode in enumerate(episodes):
            group = data.create_group(f"demo_{index}")
            observations = [flatten_observation(_without_simulator_state(step.observation), feature_dim) for step in episode.steps]
            actions = [normalize_action_to_unit(step.action, step.observation).reshape(-1) for step in episode.steps]
            rewards = [step.reward for step in episode.steps]
            dones = [bool(step.terminated or step.truncated) for step in episode.steps]
            if dones:
                dones[-1] = True
            group.create_dataset("actions", data=np.asarray(actions, dtype=float))
            group.create_dataset("rewards", data=np.asarray(rewards, dtype=float))
            group.create_dataset("dones", data=np.asarray(dones, dtype=bool))
            obs_group = group.create_group("obs")
            next_obs_group = group.create_group("next_obs")
            obs_array = np.asarray(observations, dtype=float)
            obs_group.create_dataset("flat", data=obs_array)
            if len(obs_array) > 1:
                next_flat = np.vstack([obs_array[1:], obs_array[-1:]])
            else:
                next_flat = obs_array
            next_obs_group.create_dataset("flat", data=next_flat)
            group.attrs["num_samples"] = len(episode.steps)
            group.attrs["task_id"] = episode.task_id
            group.attrs["episode_seed"] = episode.seed
            total += len(episode.steps)
        data.attrs["total"] = total
    return path


def validate_robomimic_actions(
    episodes: list[EpisodeResult],
    *,
    context: str = "RoboMimic dataset",
) -> dict[str, Any]:
    expected: dict[str, Any] | None = None
    step_count = 0
    for episode in episodes:
        for step_index, step in enumerate(episode.steps):
            try:
                current = action_space_contract(step.observation)
                if expected is None:
                    expected = current
                else:
                    validate_action_space_contract(current, expected)
                normalize_action_to_unit(step.action, step.observation)
            except ValueError as exc:
                raise ValueError(
                    f"{context} has an invalid action contract at task={episode.task_id!r}, "
                    f"episode={episode.episode_index}, step={step_index}: {exc}"
                ) from exc
            step_count += 1
    if expected is None or step_count == 0:
        raise ValueError(f"{context} has no actions to export")
    return expected


def validate_robomimic_observations(
    episodes: list[EpisodeResult],
    *,
    feature_dim: int,
    context: str = "RoboMimic dataset",
) -> dict[str, Any]:
    quality = robomimic_observation_quality(episodes, feature_dim=feature_dim)
    total_steps = int(quality["steps"])
    coverage = float(quality["observation_payload_coverage"])
    variance = float(quality["feature_variance_max"])
    if total_steps == 0:
        raise ValueError(f"{context} has no training steps")
    if coverage < MIN_OBSERVATION_PAYLOAD_COVERAGE:
        raise ValueError(
            f"{context} observation payload coverage is {coverage:.4f}; "
            f"at least {MIN_OBSERVATION_PAYLOAD_COVERAGE:.2f} is required. "
            "Use state-aligned rollout episodes with live policy observations, not action-only demonstrations."
        )
    if total_steps >= MIN_FEATURE_VARIANCE_STEPS and variance <= MIN_FEATURE_VARIANCE:
        raise ValueError(
            f"{context} has degenerate observation features; maximum feature variance is {variance:.3e}. "
            "Refusing to export a policy dataset with effectively constant observations."
        )
    return quality


def robomimic_observation_quality(episodes: list[EpisodeResult], *, feature_dim: int) -> dict[str, Any]:
    if feature_dim <= 0:
        raise ValueError("feature_dim must be positive")
    total_steps = 0
    payload_steps = 0
    feature_mean = np.zeros(feature_dim, dtype=float)
    feature_m2 = np.zeros(feature_dim, dtype=float)
    for episode in episodes:
        for step in episode.steps:
            observation = _without_simulator_state(step.observation)
            total_steps += 1
            if observation_numeric_values(observation, max_values=1):
                payload_steps += 1
            features = flatten_observation(observation, feature_dim)
            if not np.all(np.isfinite(features)):
                raise ValueError(
                    f"RoboMimic observation contains non-finite features at "
                    f"task={episode.task_id!r}, episode={episode.episode_index}"
                )
            # Welford's update avoids cancellation for large observation offsets.
            delta = features - feature_mean
            feature_mean += delta / total_steps
            feature_m2 += delta * (features - feature_mean)

    if total_steps:
        variance = np.maximum(feature_m2 / total_steps, 0.0)
        variance_max = float(np.max(variance))
        active_features = int(np.count_nonzero(variance > MIN_FEATURE_VARIANCE))
    else:
        variance_max = 0.0
        active_features = 0
    return {
        "steps": total_steps,
        "steps_with_observation_payload": payload_steps,
        "observation_payload_coverage": payload_steps / total_steps if total_steps else 0.0,
        "feature_dim": feature_dim,
        "active_feature_dimensions": active_features,
        "feature_variance_max": variance_max,
    }


def _without_simulator_state(observation: dict[str, Any]) -> dict[str, Any]:
    raw = observation.get("raw", observation)
    if not isinstance(raw, dict):
        return observation
    filtered_raw = {key: value for key, value in raw.items() if key not in {"env_states", "states", "state"}}
    if "raw" not in observation:
        return filtered_raw
    return {**observation, "raw": filtered_raw}
