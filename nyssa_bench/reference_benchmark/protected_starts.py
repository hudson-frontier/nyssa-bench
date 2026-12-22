"""Verify the independent evaluator's private reference start schedule."""

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence, Set
from pathlib import Path

from nyssa_bench.core.episode import EpisodeResult
from nyssa_bench.engines.maniskill_seeds import validate_maniskill_seed_schedule
from nyssa_bench.policies.identity import artifact_bytes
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


def protected_track_run_starts(
    spec: ReferenceBenchmarkSpec,
    path: str | Path,
    *,
    task_ids: Sequence[str],
    split_id: str,
    split_sha256: str,
    run_seeds: Sequence[int],
    run_seed: int,
    minimum_episodes: int,
) -> dict[str, tuple[int, ...]]:
    """Assign an evaluator's committed starts to the declared track runs."""
    split = next(split for split in spec.splits if split.partition == "hidden_test")
    if split.split_id != split_id or hashlib.sha256(
        artifact_bytes(split.model_dump(mode="json"))
    ).hexdigest() != split_sha256:
        raise ValueError("policy track differs from the committed protected split")
    if split.contamination_status != "clean":
        raise ValueError("protected split requires a clean contamination audit")
    return partition_protected_starts(
        load_protected_starts(spec, path), task_ids, run_seeds, run_seed,
        max(minimum_episodes, spec.experimental_design.minimum_episodes_per_condition),
    )


def partition_protected_starts(
    starts: Mapping[str, Set[int]],
    task_ids: Sequence[str],
    run_seeds: Sequence[int],
    run_seed: int,
    minimum_episodes: int,
) -> dict[str, tuple[int, ...]]:
    if not task_ids or not run_seeds or run_seed not in run_seeds:
        raise ValueError("the protected run is outside the declared track")
    if len(set(run_seeds)) != len(run_seeds):
        raise ValueError("protected run identifiers must be distinct")
    if not set(task_ids) <= starts.keys():
        raise ValueError("the policy track contains tasks outside the protected schedule")
    if len({len(starts[task_id]) for task_id in task_ids}) != 1:
        raise ValueError("protected track tasks must have the same number of committed starts")
    block_size, remainder = divmod(len(starts[task_ids[0]]), len(run_seeds))
    if remainder or block_size < minimum_episodes:
        raise ValueError("protected starts cannot fill the declared runs at the required episode count")
    offset = run_seeds.index(run_seed) * block_size
    return {task_id: tuple(sorted(starts[task_id])[offset:offset + block_size]) for task_id in task_ids}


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


def require_paired_initial_observations(
    clean: Iterable[EpisodeResult], shifted: Iterable[EpisodeResult],
    *, mismatch: str = "protected clean and shifted initial observations differ",
) -> None:
    def digests(episodes: Iterable[EpisodeResult]) -> dict[tuple[str, int], str]:
        results = {}
        for ep in episodes:
            digest = ep.initial_observation_sha256
            if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
                raise ValueError("protected run lacks a valid initial observation digest")
            key = (ep.task_id, ep.seed)
            if key in results:
                raise ValueError("protected run repeats an initial observation key")
            results[key] = digest
        return results

    if digests(clean) != digests(shifted):
        raise ValueError(mismatch)
