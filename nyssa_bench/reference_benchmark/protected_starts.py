"""Verify the independent evaluator's private reference start schedule."""

import hashlib
import json
from collections.abc import Iterable, Mapping, Set
from pathlib import Path

from nyssa_bench.core.episode import EpisodeResult
from nyssa_bench.engines.maniskill_seeds import validate_maniskill_seed_schedule
from nyssa_bench.reference_benchmark.protocol import ReferenceBenchmarkSpec


def load_protected_starts(
    spec: ReferenceBenchmarkSpec, path: str | Path,
) -> dict[str, frozenset[int]]:
    split = next(split for split in spec.splits if split.partition == "hidden_test")
    dimension = next(item for item in split.dimensions if item.dimension == "initial_states")
    if dimension.status != "committed":
        raise ValueError("protected initial-state schedule commitment is pending")
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != dimension.content_sha256:
        raise ValueError("protected initial-state schedule digest differs from its commitment")
    try:
        payload = json.loads(data)
    except (ValueError, UnicodeError):
        raise ValueError("protected initial-state schedule is not valid JSON") from None
    if (
        not isinstance(payload, dict)
        or set(payload) != {"format", "split_id", "task_seeds"}
        or payload["format"] != "nyssa-protected-initial-states-v1"
        or payload["split_id"] != split.split_id
    ):
        raise ValueError("protected initial-state schedule has an invalid format or split identity")
    task_seeds = payload["task_seeds"]
    task_ids = {task.contract.task_id for task in spec.tasks}
    if not isinstance(task_seeds, dict) or set(task_seeds) != task_ids:
        raise ValueError("protected initial-state schedule must cover every reference task")
    starts = {}
    for task_id, seeds in task_seeds.items():
        if (
            not isinstance(seeds, list)
            or any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(set(seeds)) != len(seeds)
            or len(seeds) < spec.experimental_design.minimum_episodes_per_condition
        ):
            raise ValueError("protected initial-state schedule has invalid or insufficient task seeds")
        starts[task_id] = frozenset(seeds)
    if sum(map(len, starts.values())) != dimension.item_count:
        raise ValueError("protected initial-state schedule size differs from its commitment")
    maniskill_seeds = {
        seed for task in spec.tasks if "maniskill" in task.contract.engine_ids
        for seed in starts[task.contract.task_id]
    }
    try:
        validate_maniskill_seed_schedule(sorted(maniskill_seeds))
    except ValueError:
        raise ValueError("protected schedule aliases distinct ManiSkill starts") from None
    return starts


def require_protected_episodes(
    episodes: Iterable[EpisodeResult], starts: dict[str, frozenset[int]],
) -> None:
    if any(episode.seed not in starts.get(episode.task_id, ()) for episode in episodes):
        raise ValueError("run contains a start outside the committed protected schedule")


def require_complete_protected_starts(
    observed: Mapping[str, Set[int]], expected: Mapping[str, Set[int]], task_ids: Iterable[str],
) -> None:
    if any(observed.get(task_id, set()) != expected[task_id] for task_id in task_ids):
        raise ValueError("run evidence does not cover every committed protected start")
