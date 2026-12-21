"""Versioned, validated JSON exchange for recorded EpisodeResult values."""

import json
from dataclasses import fields, is_dataclass
from typing import Any

from nyssa_bench.core.episode import EpisodeResult, StepRecord
from nyssa_bench.failures.protocol import FailureLedgerRecord
from nyssa_bench.monitors.protocol import MonitorPredictionRecord
from nyssa_bench.recovery.protocol import CounterfactualRecoveryRecord

FORMAT = "nyssa-trajectory-v1"


def _unique(items):
    if len(dict(items)) != len(items):
        raise ValueError("duplicate JSON key")
    return dict(items)


def _number(x):
    return type(x) in (int, float)


def _validate_mapping_keys(value: Any, path: str) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path} contains a non-string mapping key: {key!r}")
            _validate_mapping_keys(item, f"{path}[{key!r}]")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_mapping_keys(item, f"{path}[{index}]")
    elif is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            _validate_mapping_keys(getattr(value, field.name), f"{path}.{field.name}")
    elif callable(getattr(value, "tolist", None)):
        _validate_mapping_keys(value.tolist(), path)


def load_episode(payload: str) -> EpisodeResult:
    data = json.loads(payload, object_pairs_hook=_unique)
    json.dumps(data, allow_nan=False)
    if (
        not isinstance(data, dict)
        or set(data) != {"format", "episode"}
        or data["format"] != FORMAT
    ):
        raise ValueError("invalid trajectory envelope")
    row = data["episode"]
    required = {
        "task_id",
        "episode_index",
        "seed",
        "success",
        "metrics",
        "failure_label",
        "steps",
        "failure_ledger",
    }
    if (
        not isinstance(row, dict)
        or not required <= row.keys()
        or row.keys() - {f.name for f in fields(EpisodeResult)}
    ):
        raise ValueError("invalid episode fields")
    if (
        not isinstance(row["task_id"], str)
        or not row["task_id"].strip()
        or type(row["success"]) is not bool
    ):
        raise ValueError("invalid identity or outcome")
    for key in ("episode_index", "seed", "simulator_seed"):
        if key in row and (type(row[key]) is not int or row[key] < 0):
            raise ValueError(key)
    for key in (
        "failure_label",
        "failure_label_source",
        "replay_path",
        "failure_clip_path",
        "simulator_seed_mapping",
    ):
        if row.get(key) is not None and not isinstance(row[key], str):
            raise ValueError(key)
    for key in (
        "metrics",
        "stressor_context",
        "failure_detector_context",
        "failure_monitor_context",
        "simulator_configuration",
        "outcome_history",
    ):
        if key in row and not isinstance(row[key], dict):
            raise ValueError(key)
    if not all(map(_number, row["metrics"].values())):
        raise ValueError("invalid metric")
    for key in ("steps", "failure_monitor_records", "counterfactual_recovery"):
        if not isinstance(row.get(key, []), list):
            raise TypeError(key)
    steps = []
    for i, s in enumerate(row["steps"]):
        if (
            not isinstance(s, dict)
            or set(s) != {f.name for f in fields(StepRecord)}
            or not isinstance(s["observation"], dict)
            or not isinstance(s["info"], dict)
            or not _number(s["reward"])
            or type(s["terminated"]) is not bool
            or type(s["truncated"]) is not bool
        ):
            raise ValueError(f"invalid transition {i}")
        step = StepRecord(**s)
        if (step.terminated or step.truncated) and i + 1 < len(row["steps"]):
            raise ValueError("step after episode end")
        steps.append(step)
    row["steps"] = steps
    try:
        if row["failure_ledger"] is not None:
            ledger = FailureLedgerRecord.from_dict(row["failure_ledger"])
            if (ledger.task_id, ledger.episode_index, ledger.episode_seed) != (
                row["task_id"],
                row["episode_index"],
                row["seed"],
            ):
                raise ValueError("ledger identity mismatch")
            row["failure_ledger"] = ledger
        for key, cls in (
            ("failure_monitor_records", MonitorPredictionRecord),
            ("counterfactual_recovery", CounterfactualRecoveryRecord),
        ):
            row[key] = [cls.from_dict(item) for item in row.get(key, [])]
    except (TypeError, AttributeError, KeyError) as error:
        raise ValueError("invalid nested record") from error
    return EpisodeResult(**row)


def dump_episode(episode: EpisodeResult) -> str:
    # The common serializer stringifies mapping keys, which can erase collisions.
    _validate_mapping_keys(episode, "episode")
    payload = json.dumps(
        {"format": FORMAT, "episode": episode.to_dict()},
        allow_nan=False,
        sort_keys=True,
    )
    load_episode(payload)
    return payload
