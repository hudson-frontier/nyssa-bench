"""Bind reference policies to the independent evaluator's split."""

import hashlib
from pathlib import Path
from typing import Any, Mapping

from nyssa_bench.core.suite import Suite
from nyssa_bench.engines.maniskill_seeds import validate_maniskill_seed_schedule
from nyssa_bench.nep import PolicyContract
from nyssa_bench.policies.identity import artifact_bytes
from nyssa_bench.policies.random_policy import RandomPolicy
from nyssa_bench.policies.zero_action_policy import ZeroActionPolicy
from nyssa_bench.reference_benchmark.protected_starts import (
    protected_task_spec_digests,
    verified_protected_schedule,
)
from nyssa_bench.reference_benchmark.protocol import ReferenceBenchmarkSpec
from nyssa_bench.reference_benchmark.training_lineage import (
    training_lineage,
    verify_training_membership,
)

REFERENCE_CONTROL_FORMAT = "nyssa-reference-control-run-v1"
REFERENCE_ORACLE_FORMAT = "nyssa-reference-oracle-run-v1"
REFERENCE_LEARNED_FORMAT = "nyssa-reference-learned-run-v1"
REFERENCE_CONTROLS = {"random": RandomPolicy, "zero_action": ZeroActionPolicy}
NON_LEARNED_FAMILIES = {"random", "scripted", "oracle", "integration_control", "zero_action"}


def reference_control_policy(control: str) -> RandomPolicy | ZeroActionPolicy:
    if control not in REFERENCE_CONTROLS:
        raise ValueError("unsupported reference negative control")
    return REFERENCE_CONTROLS[control]()


def bind_reference_control(
    spec: ReferenceBenchmarkSpec, suite: Suite, *, engine: str, root: Path, schedule: Path, control: str,
) -> tuple[RandomPolicy | ZeroActionPolicy, dict[str, Any], dict[str, tuple[int, ...]]]:
    policy = reference_control_policy(control)
    if control not in spec.experimental_design.required_controls:
        raise ValueError("negative control is outside the reference design")
    binding, starts = _bind_reference_task(spec, suite, engine=engine, root=root, schedule=schedule)
    metadata = policy.metadata()
    return policy, {
        **binding,
        "format": REFERENCE_CONTROL_FORMAT,
        "control": control,
        "policy": {key: metadata[key] for key in (
            "adapter_id", "policy_id", "checkpoint_id", "checkpoint_sha256", "preprocessing_sha256",
        )},
    }, _task_starts(suite, starts)


def bind_reference_oracle(
    spec: ReferenceBenchmarkSpec, suite: Suite, *, engine: str, root: Path, schedule: Path,
    policy: PolicyContract,
) -> tuple[dict[str, Any], dict[str, tuple[int, ...]]]:
    if policy.training_data or (policy.prediction_horizon, policy.execution_horizon) != (1, 1):
        raise ValueError("reference oracles require a single-action policy contract without training data")
    if policy.policy_id in {"random_sanity", *REFERENCE_CONTROLS} or policy.policy_family in REFERENCE_CONTROLS:
        raise ValueError("reference oracle cannot use a negative control contract")
    binding, starts = _bind_reference_task(spec, suite, engine=engine, root=root, schedule=schedule)
    return _bind_reference_policy(binding, policy, REFERENCE_ORACLE_FORMAT), _task_starts(suite, starts)


def bind_reference_learned_policy(
    spec: ReferenceBenchmarkSpec, suite: Suite, *, engine: str, root: Path, schedule: Path,
    policy: PolicyContract, training: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, tuple[int, ...]]]:
    if not policy.training_data or policy.policy_family in NON_LEARNED_FAMILIES:
        raise ValueError("reference learned runs require a learned policy contract with training data")
    binding, starts = _bind_reference_task(spec, suite, engine=engine, root=root, schedule=schedule)
    verify_reference_training(spec, policy, training, starts, root=root)
    return {
        **_bind_reference_policy(binding, policy, REFERENCE_LEARNED_FORMAT),
        "training_provenance_sha256": hashlib.sha256(artifact_bytes(training)).hexdigest(),
    }, _task_starts(suite, starts)


def verify_reference_training(
    spec: ReferenceBenchmarkSpec, policy: PolicyContract, training: Mapping[str, Any],
    protected_starts: dict[str, frozenset[int]] | None, *, root: Path,
) -> None:
    held_out = {split.split_id for split in spec.splits if split.partition != "train"}
    assets = {asset.asset_id for task in spec.tasks for asset in task.contract.assets if asset.split != "train"}
    training_seeds = training_lineage(training, policy, evaluation_splits=held_out, evaluation_assets=assets)
    if protected_starts is not None:
        for task in spec.tasks:
            starts = protected_starts[task.contract.task_id]
            if "maniskill" in task.contract.engine_ids:
                validate_maniskill_seed_schedule(starts, training_episode_seeds=training_seeds, redact_seeds=True)
            elif starts & training_seeds:
                raise ValueError("protected evaluation overlaps the training seed inventory")
    verify_training_membership(spec, root, training)


def _bind_reference_policy(binding: dict[str, Any], policy: PolicyContract, run_format: str) -> dict[str, Any]:
    if policy.action_representation != binding["action_contract"]["controller"]:
        role = "oracle" if run_format == REFERENCE_ORACLE_FORMAT else "learned policy"
        raise ValueError(f"{role} controller differs from the committed task")
    return {
        **binding,
        "format": run_format,
        "policy": {key: getattr(policy, key) for key in (
            "policy_id", "checkpoint_id", "checkpoint_sha256", "preprocessing_sha256",
        )},
        "action_contract": {
            "controller": policy.action_representation,
            "shape": [policy.action_dimension],
            "low": list(policy.action_lower_bounds),
            "high": list(policy.action_upper_bounds),
        },
    }


def _task_starts(suite: Suite, starts: dict[str, frozenset[int]]) -> dict[str, tuple[int, ...]]:
    task_id = suite.tasks[0].task_id
    return {task_id: tuple(sorted(starts[task_id]))}


def _bind_reference_task(
    spec: ReferenceBenchmarkSpec, suite: Suite, *, engine: str, root: Path, schedule: Path,
) -> tuple[dict[str, Any], dict[str, frozenset[int]]]:
    if len(suite.tasks) != 1:
        raise ValueError("reference runs require exactly one task")
    task = suite.tasks[0]
    if protected_task_spec_digests(spec, root, (task.task_id,)) != {task.task_id: task.runtime_sha256}:
        raise ValueError("suite task definition differs from the committed reference")
    reference_task = next(item for item in spec.tasks if item.contract.task_id == task.task_id)
    contract = reference_task.contract
    if engine != task.engine or engine not in contract.engine_ids:
        raise ValueError("run engine differs from the committed task definition")
    split = next(item for item in spec.splits if item.partition == "hidden_test")
    if contract.split_lineage.split_id != split.split_id:
        raise ValueError("task does not bind the protected reference split")
    starts = verified_protected_schedule(spec, schedule, root)
    return {
        "diagnostic": False,
        "split_id": split.split_id,
        "split_sha256": hashlib.sha256(artifact_bytes(split.model_dump(mode="json"))).hexdigest(),
        "action_contract": {"controller": contract.action_representation},
        "robot_uid": contract.robot_id,
        "horizon_steps": contract.horizon_steps,
    }, starts
