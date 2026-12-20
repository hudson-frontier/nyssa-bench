from __future__ import annotations

from typing import Any

from nyssa_bench.core.suite import Suite
from nyssa_bench.policy_tracks.protocol import PolicyTrack, PolicyTrackRegistry


def find_track(registry: PolicyTrackRegistry, track_id: str) -> PolicyTrack:
    track = next((item for item in registry.tracks if item.track_id == track_id), None)
    if track is None:
        raise ValueError(f"unknown policy track {track_id!r}")
    return track


def policy_identity(track: PolicyTrack) -> dict[str, str]:
    return {
        "adapter_id": track.adapter_id,
        "policy_id": track.contract.policy_id,
        "checkpoint_id": track.contract.checkpoint_id,
        "checkpoint_sha256": track.contract.checkpoint_sha256,
        "preprocessing_sha256": track.contract.preprocessing_sha256,
    }


def track_context(track: PolicyTrack, *, diagnostic: bool) -> dict[str, Any]:
    return {
        "format": "nyssa-policy-track-run-v1",
        "track_id": track.track_id,
        "diagnostic": diagnostic,
        "split_id": track.evaluation_split_id,
        "split_sha256": track.evaluation_split_sha256,
        "policy": policy_identity(track),
        "action_contract": {
            "controller": track.contract.action_representation,
            "shape": [track.contract.action_dimension],
            "low": list(track.contract.action_lower_bounds),
            "high": list(track.contract.action_upper_bounds),
        },
    }


def bind_track_run(
    track: PolicyTrack, suite: Suite, *, seed: int, condition: str, diagnostic: bool,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    task_ids = tuple(task.task_id for task in suite.tasks)
    if diagnostic:
        if not set(task_ids) <= set(track.evaluation_task_ids):
            raise ValueError("diagnostic tasks must belong to the policy track")
    elif task_ids != track.evaluation_task_ids:
        raise ValueError("a track run requires the declared task order; use --track-diagnostic for a subset")
    if seed not in track.evaluation_seeds:
        raise ValueError("run seed is not declared by the policy track")
    for task in suite.tasks:
        if task.success.get("control_mode") != track.contract.action_representation:
            raise ValueError(f"task {task.task_id} controller differs from the policy track")
    if condition == "shifted" and track.stressor_config is None:
        raise ValueError("policy track does not declare its shift configuration")
    return track_context(track, diagnostic=diagnostic), track.stressor_config if condition == "shifted" else None
