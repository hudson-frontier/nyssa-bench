"""Validate checkpoint-bound training inventories for reference evaluation."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from nyssa_bench.nep import PolicyContract
from nyssa_bench.reference_benchmark.protected_starts import (
    public_initial_states,
    public_training_demonstrations,
)
from nyssa_bench.reference_benchmark.protocol import ReferenceBenchmarkSpec


def verify_training_membership(
    spec: ReferenceBenchmarkSpec, root: Path, payload: Mapping[str, Any],
) -> None:
    """Check validated provenance sources that claim the reference training partition."""
    split = next(item for item in spec.splits if item.partition == "train")
    starts = None
    demonstrations = None
    for source in payload["training_data"]:
        if split.split_id not in source["split_ids"]:
            continue
        if starts is None:
            starts = public_initial_states(spec, root, split)
        tasks = set(source["task_ids"])
        seeds = set(source["episode_seeds"])
        if not tasks <= starts.keys():
            raise ValueError("training source claims tasks outside the reference training inventory")
        # A dataset can combine tasks with different starts. Its flat seed list
        # must cover each named task without borrowing seeds from unrelated tasks.
        if not seeds or any(seeds.isdisjoint(starts[task]) for task in tasks):
            raise ValueError("training source lacks committed starts for a declared task")
        if not seeds <= set().union(*(starts[task] for task in tasks)):
            raise ValueError("training source contains starts outside the committed training inventory")
        if demonstrations is None:
            demonstrations = public_training_demonstrations(root, split, starts)
        claimed = _string_set(source.get("demonstration_ids"), "training demonstration IDs")
        if not claimed <= demonstrations.keys():
            raise ValueError("training source contains uncommitted demonstrations")
        bindings = {demonstrations[key] for key in claimed}
        if {task for task, _ in bindings} != tasks or any(seed not in seeds for _, seed in bindings):
            raise ValueError("training source demonstrations disagree with its declared tasks or starts")


def training_lineage(
    payload: Mapping[str, Any], contract: PolicyContract,
    *, evaluation_splits: set[str], evaluation_assets: set[str],
) -> set[int]:
    """Return training seeds after checking the declared dataset identities."""
    if payload.get("format") != "nyssa-policy-training-provenance-v1":
        raise ValueError("unsupported training provenance format")
    if (
        payload.get("policy_id") != contract.policy_id
        or payload.get("checkpoint_sha256") != contract.checkpoint_sha256
        or payload.get("preprocessing_sha256") != contract.preprocessing_sha256
    ):
        raise ValueError("training and policy contract identities differ")
    sources = payload.get("training_data")
    if not isinstance(sources, list) or not sources:
        raise ValueError("training provenance lacks source datasets")
    declared = {
        (item.dataset_id, item.dataset_version, item.sha256): set(item.split_ids)
        for item in contract.training_data
    }
    observed = {}
    seeds, assets, splits = set(), set(), set()
    for source in sources:
        if not isinstance(source, Mapping):
            raise ValueError("training source must be a mapping")
        key = tuple(source.get(field) for field in ("dataset_id", "dataset_version", "sha256"))
        if any(not isinstance(value, str) or not value.strip() for value in key):
            raise ValueError("training source lacks a dataset identity")
        if key in observed:
            raise ValueError("training source dataset identities must be unique")
        split_ids = _string_set(source.get("split_ids"), "training split IDs")
        observed[key] = split_ids
        splits.update(split_ids)
        seeds.update(_seed_set(source.get("episode_seeds")))
        assets.update(_string_set(source.get("asset_ids"), "training asset IDs"))
        _string_set(source.get("task_ids"), "training task IDs")
        _string_set(source.get("demonstration_ids"), "training demonstration IDs")
    if splits & evaluation_splits:
        raise ValueError("evaluation split occurs in training provenance")
    if assets & evaluation_assets:
        raise ValueError("training and evaluation assets overlap")
    if observed != declared or len(declared) != len(contract.training_data):
        raise ValueError("training sources differ from the NEP policy contract")
    return seeds


def _string_set(value: Any, label: str) -> set[str]:
    if not isinstance(value, list) or not value or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise ValueError(f"{label} must be a non-empty string list")
    if len(value) != len(set(value)):
        raise ValueError(f"{label} must be unique")
    return set(value)


def _seed_set(value: Any) -> set[int]:
    if not isinstance(value, list) or not all(type(item) is int and item >= 0 for item in value):
        raise ValueError("training episode seeds must be a non-negative integer list")
    if len(value) != len(set(value)):
        raise ValueError("training episode seeds must be unique")
    return set(value)
