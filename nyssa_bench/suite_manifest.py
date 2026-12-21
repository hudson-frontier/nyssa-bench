"""Self-contained suite interchange separate from YAML lookup."""

import json
from pathlib import PurePosixPath, PureWindowsPath
from urllib.parse import urlsplit

from nyssa_bench.core.suite import Suite
from nyssa_bench.core.task import TaskSpec

FORMAT = "nyssa-suite-v1"


def _unique(items):
    if len(items) != len(dict(items)):
        raise ValueError("duplicate key")
    return dict(items)


def _portable(v):
    if isinstance(v, dict):
        for key, item in v.items():
            if not isinstance(key, str):
                raise TypeError("non-string key")
            _portable(item)
    elif isinstance(v, list):
        for item in v:
            _portable(item)
    elif type(v) not in (str, float, int, bool, type(None)):
        raise ValueError("non-JSON value")


def _text(x):
    return isinstance(x, str) and bool(x.strip())


def _validate_scene_reference(scene: str) -> None:
    reference = scene.strip()
    windows = PureWindowsPath(reference)
    if PurePosixPath(reference).is_absolute() or windows.drive or windows.root or urlsplit(reference).scheme.lower() == "file":
        raise ValueError("task scene must use a portable reference instead of a machine-local path")


def load_suite_manifest(payload: str) -> Suite:
    data = json.loads(payload, object_pairs_hook=_unique)
    json.dumps(data, allow_nan=False)
    if (
        not isinstance(data, dict)
        or set(data) != {"format", "suite_id", "description", "tasks"}
        or data["format"] != FORMAT
    ):
        raise ValueError("invalid suite manifest")
    if (
        not _text(data["suite_id"])
        or not isinstance(data["description"], str)
        or not isinstance(data["tasks"], list)
        or not data["tasks"]
    ):
        raise ValueError("invalid suite metadata")
    tasks = {}
    for row in data["tasks"]:
        required = {"task_id", "engine", "robot", "scene", "description"}
        mappings = {
            "success",
            "randomization",
            "observation",
            "action",
            "goal",
            "experts",
            "ood_splits",
        }
        if (
            not isinstance(row, dict)
            or set(row)
            - (required | mappings | {"objects", "metrics", "failure_labels"})
            or not all(_text(row.get(k)) for k in required)
        ):
            raise ValueError("invalid task fields")
        _validate_scene_reference(row["scene"])
        if any(not isinstance(row.get(k, {}), dict) for k in mappings):
            raise ValueError("invalid task mapping")
        for key, kind in (("objects", dict), ("metrics", str), ("failure_labels", str)):
            items = row.get(key, [])
            if not isinstance(items, list) or any(
                not isinstance(item, kind) for item in items
            ):
                raise ValueError(key)
        task = TaskSpec.from_dict(row)
        if task.task_id in tasks:
            raise ValueError("duplicate task")
        tasks[task.task_id] = task
    return Suite(data["suite_id"], data["description"], tuple(tasks.values()))


def dump_suite_manifest(suite: Suite) -> str:
    data = {
        **suite.to_dict(),
        "format": FORMAT,
        "tasks": [task.to_dict() for task in suite.tasks],
    }
    _portable(data)
    payload = json.dumps(data, sort_keys=True, allow_nan=False)
    load_suite_manifest(payload)
    return payload
