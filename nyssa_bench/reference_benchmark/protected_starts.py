"""Verify the independent evaluator's private reference start schedule."""

import hashlib
import json
import math
import re
import statistics
from collections.abc import Iterable, Mapping, Sequence, Set
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from nyssa_bench.core.episode import EpisodeResult
from nyssa_bench.core.task import TaskSpec
from nyssa_bench.engines.maniskill_seeds import (
    maniskill_simulator_seed,
    validate_maniskill_seed_schedule,
)
from nyssa_bench.policies.identity import artifact_bytes
from nyssa_bench.reference_benchmark.protocol import (
    BenchmarkSplit,
    ReferenceBenchmarkSpec,
    SplitDimensionCommitment,
)

if TYPE_CHECKING:
    from nyssa_bench.policy_tracks.protocol import PolicyTrackRegistry


def protected_task_spec_digests(
    spec: ReferenceBenchmarkSpec, root: Path, task_ids: Iterable[str],
) -> dict[str, str]:
    """Verify pinned task bytes and return fingerprints of the parsed task definitions."""
    requested = set(task_ids)
    root = root.resolve()
    digests = {}
    for reference in spec.tasks:
        task_id = reference.contract.task_id
        if task_id not in requested:
            continue
        try:
            path = (root / reference.task_spec.path).resolve()
            if not path.is_relative_to(root):
                raise ValueError("protected task spec escapes the evidence root")
            data = path.read_bytes()
        except (OSError, RuntimeError):
            raise ValueError("protected task spec is unavailable") from None
        if hashlib.sha256(data).hexdigest() != reference.task_spec.sha256:
            raise ValueError("protected task spec differs from its commitment")
        try:
            payload = yaml.safe_load(data)
            if not isinstance(payload, dict):
                raise ValueError("expected a task mapping")
            task = TaskSpec.from_dict(payload, source_path=path)
            digest = task.runtime_sha256
        except (TypeError, ValueError, yaml.YAMLError):
            raise ValueError("protected task spec is invalid") from None
        if task.task_id != task_id:
            raise ValueError("protected task spec has an unexpected task ID")
        digests[task_id] = digest
    if digests.keys() != requested:
        raise ValueError("protected tasks are missing from the reference manifest")
    return digests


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
    return _protected_start_inventory(spec, data, split.split_id, dimension.item_count)


def _protected_start_inventory(
    spec: ReferenceBenchmarkSpec, data: bytes, split_id: str, count: int | None,
) -> dict[str, frozenset[int]]:
    task_ids = {task.contract.task_id for task in spec.tasks}
    starts = _read_start_inventory(
        data, split_id, task_ids, count,
        minimum=spec.experimental_design.minimum_episodes_per_condition,
        format_id="nyssa-protected-initial-states-v1",
    )
    maniskill_seeds = {
        seed for task in spec.tasks if "maniskill" in task.contract.engine_ids
        for seed in starts[task.contract.task_id]
    }
    try:
        validate_maniskill_seed_schedule(sorted(maniskill_seeds))
    except ValueError:
        raise ValueError("protected schedule aliases distinct ManiSkill starts") from None
    return starts


def _unique_inventory_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate inventory field")
    return result


def _read_start_inventory(
    data: bytes, split_id: str, task_ids: set[str], count: int | None, *, minimum: int, format_id: str,
) -> dict[str, frozenset[int]]:
    try:
        payload = json.loads(data, object_pairs_hook=_unique_inventory_object)
    except (ValueError, UnicodeError):
        raise ValueError("initial-state inventory is not valid JSON") from None
    if (
        not isinstance(payload, dict)
        or set(payload) != {"format", "split_id", "task_seeds"}
        or payload["format"] != format_id
        or payload["split_id"] != split_id
    ):
        raise ValueError("initial-state inventory has an invalid format or split identity")
    task_seeds = payload["task_seeds"]
    if not isinstance(task_seeds, dict) or set(task_seeds) != task_ids:
        raise ValueError("initial-state inventory must cover every reference task")
    starts = {}
    for task_id, seeds in task_seeds.items():
        if (
            not isinstance(seeds, list)
            or any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(set(seeds)) != len(seeds)
            or len(seeds) < minimum
        ):
            raise ValueError("initial-state inventory has invalid or insufficient task seeds")
        starts[task_id] = frozenset(seeds)
    if count is not None and sum(map(len, starts.values())) != count:
        raise ValueError("initial-state inventory size differs from its commitment")
    return starts


def public_initial_states(
    spec: ReferenceBenchmarkSpec, root: Path, split: BenchmarkSplit,
) -> dict[str, frozenset[int]]:
    """Read a public start inventory, checking its committed bytes and task coverage."""
    dimension = next(item for item in split.dimensions if item.dimension == "initial_states")
    artifact = dimension.public_artifact
    if artifact is None or dimension.status != "committed":
        raise ValueError(f"{split.partition} initial-state inventory is not committed")
    root = root.resolve()
    path = (root / artifact.path).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"{split.partition} initial-state inventory escapes the evidence root")
    try:
        data = path.read_bytes()
    except OSError:
        raise ValueError(f"{split.partition} initial-state inventory is unavailable") from None
    if hashlib.sha256(data).hexdigest() != dimension.content_sha256:
        raise ValueError(f"{split.partition} initial-state inventory digest differs from its commitment")
    return _read_start_inventory(
        data, split.split_id, {task.contract.task_id for task in spec.tasks}, dimension.item_count,
        minimum=1, format_id="nyssa-public-initial-states-v1",
    )


def audit_initial_state_partitions(
    spec: ReferenceBenchmarkSpec, root: Path, protected: Mapping[str, Set[int]],
) -> None:
    """Check per-task split membership and the shared ManiSkill training exclusions."""
    task_engines = {task.contract.task_id: task.contract.engine_ids[0] for task in spec.tasks}
    seen = {task_id: set() for task_id in task_engines}
    training, hidden = set(), set()
    for split in spec.splits:
        if split.partition == "hidden_test":
            starts = protected
        else:
            starts = public_initial_states(spec, root, split)
        for task_id, seeds in starts.items():
            effective = ({maniskill_simulator_seed(seed) for seed in seeds}
                         if task_engines[task_id] == "maniskill" else set(seeds))
            if len(effective) != len(seeds) or effective & seen[task_id]:
                raise ValueError("initial-state partitions overlap or alias for the same task")
            seen[task_id].update(effective)
            if task_engines[task_id] == "maniskill":
                if split.partition == "train":
                    training.update(effective)
                elif split.partition == "hidden_test":
                    hidden.update(effective)
    # Learned-policy provenance compares every training start against every
    # protected task. Reject such a conflict before committing the schedule.
    if training & hidden:
        raise ValueError("ManiSkill training and protected initial-state partitions overlap or alias across tasks")


def verify_private_split_dimension(
    schedule: Path, split_id: str, dimension: SplitDimensionCommitment,
    *, reference: ReferenceBenchmarkSpec | None = None,
) -> set[bytes]:
    """Reopen a sibling private inventory without exposing its path or contents."""
    if dimension.status != "committed":
        raise ValueError("private split inventory has no matching commitment")
    data = _private_inventory_bytes(schedule, dimension.dimension)
    if hashlib.sha256(data).hexdigest() != dimension.content_sha256:
        raise ValueError("private split inventory digest differs from its commitment")
    return _protected_items(data, split_id, dimension.dimension, dimension.item_count, reference)


def _protected_items(
    data: bytes, split_id: str, name: str, count: int | None, reference: ReferenceBenchmarkSpec | None,
) -> set[bytes]:
    entries = _inventory_entries(data, split_id, name, count, private=True)
    if name == "assets" and reference is not None:
        for task in reference.tasks:
            if task.asset_provenance_status != "verified" or task.contract.split_lineage.split_id != split_id:
                continue
            for asset in task.contract.assets:
                row = entries.get(bytes.fromhex(asset.sha256))
                if row is None or any(
                    row.get(field) != getattr(asset, field)
                    for field in ("asset_id", "asset_version", "license_id")
                ):
                    raise ValueError("protected asset inventory differs from a verified task contract")
    return set(entries)


def _private_inventory_bytes(schedule: Path, dimension: str) -> bytes:
    try:
        directory = schedule.resolve().parent
        path = (directory / f"{dimension}.json").resolve()
        if not path.is_relative_to(directory):
            raise ValueError("private split inventory escapes the evaluator directory")
        return path.read_bytes()
    except (OSError, RuntimeError):
        raise ValueError("private split inventory is unavailable") from None


def _entry_identity(item: dict, dimension: str, kind: str) -> bytes:
    # Validate the entire entry even when only a subset defines its identity.
    try:
        encoded = artifact_bytes(item)
    except (TypeError, ValueError, RecursionError):
        raise ValueError(f"{kind} split inventory entries must contain finite JSON values") from None
    if dimension == "assets":
        digest = item.get("sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"{kind} split inventory requires an asset SHA-256")
        return bytes.fromhex(digest)
    if dimension == "demonstrations":
        digest = item.get("recording_sha256")
        group = item.get("trajectory_group")
        if (
            not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or not isinstance(group, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", group)
        ):
            raise ValueError(f"{kind} split inventory requires a recording SHA-256 and trajectory group")
        encoded = artifact_bytes({"recording_sha256": digest, "trajectory_group": group})
    return hashlib.sha256(encoded).digest()


def _inventory_entries(
    data: bytes, split_id: str, dimension: str, count: int | None, *, private: bool,
) -> dict[bytes, dict]:
    kind = "private" if private else "public"
    try:
        payload = json.loads(data, object_pairs_hook=_unique_inventory_object)
    except (ValueError, UnicodeError, RecursionError):
        raise ValueError(f"{kind} split inventory is not valid JSON") from None
    if (
        not isinstance(payload, dict)
        or set(payload) != {"format", "split_id", "dimension", "items"}
        or payload["format"] != f"nyssa-{kind}-split-inventory-v1"
        or payload["split_id"] != split_id
        or payload["dimension"] != dimension
        or not isinstance(payload["items"], list)
    ):
        raise ValueError(f"{kind} split inventory has an invalid format or split identity")
    if not payload["items"] or (count is not None and len(payload["items"]) != count):
        raise ValueError(f"{kind} split inventory size differs from its commitment")
    items = payload["items"]
    if any(not isinstance(item, dict) or not item for item in items):
        raise ValueError(f"{kind} split inventory entries must be non-empty objects")
    unique_items = {_entry_identity(item, dimension, kind): item for item in items}
    if len(unique_items) != len(items):
        raise ValueError(f"{kind} split inventory contains duplicate entries")
    return unique_items


def _public_inventory_entries(root: Path, split_id: str, dimension: SplitDimensionCommitment) -> dict[bytes, dict]:
    """Read a committed public inventory once for both the file and entry checks."""
    artifact = dimension.public_artifact
    if artifact is None or dimension.status != "committed":
        raise ValueError("public split inventory is not committed")
    try:
        root = root.resolve()
        path = (root / artifact.path).resolve()
        if not path.is_relative_to(root):
            raise ValueError("public split inventory escapes the evidence root")
        data = path.read_bytes()
    except (OSError, RuntimeError):
        raise ValueError("public split inventory is unavailable") from None
    if hashlib.sha256(data).hexdigest() != dimension.content_sha256:
        raise ValueError("public split inventory digest differs from its commitment")
    return _inventory_entries(data, split_id, dimension.dimension, dimension.item_count, private=False)


def public_inventory_items(root: Path, split_id: str, dimension: SplitDimensionCommitment) -> set[bytes]:
    return set(_public_inventory_entries(root, split_id, dimension))


def public_training_demonstrations(
    root: Path, split: BenchmarkSplit, starts: Mapping[str, Set[int]],
) -> dict[str, tuple[str, int]]:
    """Bind each accepted trajectory to the attempted start on its own task."""
    dimension = next(item for item in split.dimensions if item.dimension == "demonstrations")
    entries = _public_inventory_entries(root, split.split_id, dimension)
    bindings = {}
    for row in entries.values():
        task, seed = row.get("task_id"), row.get("episode_seed")
        if not isinstance(task, str) or task not in starts or type(seed) is not int or seed not in starts[task]:
            raise ValueError("training demonstration lacks a committed task and start")
        bindings[f"{row['recording_sha256']}/{row['trajectory_group']}"] = (task, seed)
    return bindings


def _check_public_separation(
    spec: ReferenceBenchmarkSpec, root: Path, name: str, private_items: set[bytes],
) -> None:
    seen: set[bytes] = set()
    for split in spec.splits:
        if split.partition == "hidden_test":
            continue
        dimension = next(item for item in split.dimensions if item.dimension == name)
        items = public_inventory_items(root, split.split_id, dimension)
        if private_items & items:
            raise ValueError("protected inventory overlaps a public partition")
        if name == "demonstrations" and seen & items:
            raise ValueError("public partitions share a demonstration")
        seen.update(items)


def protected_start_requirements(
    spec: ReferenceBenchmarkSpec, registry: "PolicyTrackRegistry",
) -> dict[str, int]:
    """Size a shared schedule before disclosing any evaluator inputs."""
    split = next(item for item in spec.splits if item.partition == "hidden_test")
    # The registry requires identical task lists, split identity and run IDs on every track.
    track = registry.tracks[0]
    if track.evaluation_split_id != split.split_id or track.evaluation_split_sha256 != hashlib.sha256(
        artifact_bytes(split.model_dump(mode="json"))
    ).hexdigest():
        raise ValueError("policy registry differs from the reference hidden split")
    design = spec.experimental_design
    # At p=0.5 the Wilson width is z / sqrt(n + z²). Use the continuous
    # upper bound, including for odd sample counts.
    z = statistics.NormalDist().inv_cdf(0.975)
    precision = math.ceil(z**2 * (1 / design.target_success_ci95_width**2 - 1))
    minimum = max(design.minimum_episodes_per_condition, precision)
    counts = {task.contract.task_id: minimum for task in spec.tasks}
    if not set(registry.benchmark_task_subset) <= counts.keys():
        raise ValueError("policy task subset is outside the reference benchmark")
    for task_id in registry.benchmark_task_subset:
        counts[task_id] = len(track.evaluation_seeds) * max(minimum, registry.minimum_episodes_per_task)
    return counts


def build_protected_commitment(
    spec: ReferenceBenchmarkSpec, schedule: Path, evidence_root: Path, *,
    track_registry: "PolicyTrackRegistry | None" = None,
) -> BenchmarkSplit:
    """Produce a path-free commitment for independent contamination review."""
    hidden = [split for split in spec.splits if split.partition == "hidden_test"]
    if len(hidden) != 1:
        raise ValueError("a single protected split is required")
    split = hidden[0]
    dimensions = []
    for dimension in split.dimensions:
        if dimension.dimension == "initial_states":
            try:
                data = schedule.read_bytes()
            except OSError:
                raise ValueError("private initial-state inventory is unavailable") from None
            starts = _protected_start_inventory(spec, data, split.split_id, None)
            audit_initial_state_partitions(spec, evidence_root.resolve(), starts)
            if track_registry is not None:
                requirements = protected_start_requirements(spec, track_registry)
                run_ids = track_registry.tracks[0].evaluation_seeds
                tasks = track_registry.benchmark_task_subset
                partition_protected_starts(starts, tasks, run_ids, run_ids[0], requirements[tasks[0]] // len(run_ids))
                if any(len(starts[task]) < required for task, required in requirements.items()):
                    raise ValueError("protected starts fall below the reference precision target")
            count = sum(map(len, starts.values()))
        else:
            data = _private_inventory_bytes(schedule, dimension.dimension)
            items = _protected_items(data, split.split_id, dimension.dimension, None, spec)
            _check_public_separation(spec, evidence_root, dimension.dimension, items)
            count = len(items)
        commitment = SplitDimensionCommitment(
            dimension=dimension.dimension, item_count=count, content_sha256=hashlib.sha256(data).hexdigest(),
            status="committed",
        )
        if dimension.status == "committed" and dimension != commitment:
            raise ValueError("private inventory differs from an existing commitment")
        dimensions.append(commitment)
    # A new content hash does not certify asset, pose or demonstration separation.
    review_status = split.contamination_status
    if review_status == "clean" and any(item.status == "pending" for item in split.dimensions):
        review_status = "unknown"
    updated = split.model_copy(update={"dimensions": tuple(dimensions), "contamination_status": review_status})
    public_hashes = {
        item.content_sha256 for partition in spec.splits if partition.partition != "hidden_test"
        for item in partition.dimensions
    }
    if public_hashes.intersection(item.content_sha256 for item in dimensions):
        raise ValueError("private inventory collides with another split commitment")
    return updated


def protected_track_run_starts(
    spec: ReferenceBenchmarkSpec,
    path: str | Path,
    *,
    evidence_root: Path,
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
    starts = verified_protected_schedule(spec, path, evidence_root)
    return partition_protected_starts(
        starts, task_ids, run_seeds, run_seed,
        max(minimum_episodes, spec.experimental_design.minimum_episodes_per_condition),
    )


def verified_protected_schedule(
    spec: ReferenceBenchmarkSpec, path: str | Path, evidence_root: Path,
) -> dict[str, frozenset[int]]:
    """Verify all private inventories and public start separation before execution."""
    split = next(split for split in spec.splits if split.partition == "hidden_test")
    if split.contamination_status != "clean":
        raise ValueError("protected split requires a clean contamination audit")
    starts = load_protected_starts(spec, path)
    audit_initial_state_partitions(spec, evidence_root.resolve(), starts)
    for dimension in split.dimensions:
        if dimension.dimension != "initial_states":
            items = verify_private_split_dimension(Path(path), split.split_id, dimension, reference=spec)
            _check_public_separation(spec, evidence_root, dimension.dimension, items)
    return starts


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


def initial_observation_digests(episodes: Iterable[EpisodeResult]) -> dict[tuple[str, int], str]:
    results = {}
    for ep in episodes:
        digest = ep.initial_observation_sha256
        if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError("protected run lacks a valid initial observation digest")
        task_state = ep.initial_task_state_sha256
        if ep.task_id == "maniskill_pick_clutter_ycb" and task_state is None:
            raise ValueError("protected clutter run lacks an initial task-state digest")
        if task_state is not None:
            if not isinstance(task_state, str) or not re.fullmatch(r"[a-f0-9]{64}", task_state):
                raise ValueError("protected run lacks a valid initial task-state digest")
            digest = hashlib.sha256(artifact_bytes({"observation": digest, "task_state": task_state})).hexdigest()
        key = (ep.task_id, ep.seed)
        if key in results:
            raise ValueError("protected run repeats an initial observation key")
        results[key] = digest
    return results


def reset_digests(episodes: Iterable[EpisodeResult]) -> dict[tuple[str, int], str]:
    """Bind initial observations to the simulator settings that affect contact and timing."""
    rows = tuple(episodes)
    observations = initial_observation_digests(rows)
    result = {}
    for ep in rows:
        live = ep.simulator_configuration or {}
        if not isinstance(live, Mapping):
            raise ValueError("invalid simulator configuration at reset")
        key = ep.task_id, ep.seed
        settings = {
            name: live.get(name) for name in (
                "reset_options", "simulation_backend", "control_hz", "horizon_steps", "robot_uid", "controller",
            )
        }
        result[key] = hashlib.sha256(artifact_bytes({
            "observation": observations[key], "simulator_seed": ep.simulator_seed, "settings": settings,
        })).hexdigest()
    return result


def require_paired_initial_observations(
    clean: Iterable[EpisodeResult], shifted: Iterable[EpisodeResult],
) -> None:
    if reset_digests(clean) != reset_digests(shifted):
        raise ValueError("protected clean and shifted initial observations differ or reset settings changed")
