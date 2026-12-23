"""Bind reference-only negative controls to the independent evaluator's split."""

import hashlib
from pathlib import Path
from typing import Any

from nyssa_bench.core.suite import Suite
from nyssa_bench.policies.identity import artifact_bytes
from nyssa_bench.policies.random_policy import RandomPolicy
from nyssa_bench.policies.zero_action_policy import ZeroActionPolicy
from nyssa_bench.reference_benchmark.protocol import ReferenceBenchmarkSpec
from nyssa_bench.reference_benchmark.protected_starts import (
    protected_task_spec_digests,
    verified_protected_schedule,
)


REFERENCE_CONTROL_FORMAT = "nyssa-reference-control-run-v1"
REFERENCE_CONTROLS = {"random": RandomPolicy, "zero_action": ZeroActionPolicy}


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
    if len(suite.tasks) != 1:
        raise ValueError("reference controls require exactly one task")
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
    metadata = policy.metadata()
    return policy, {
        "format": REFERENCE_CONTROL_FORMAT,
        "diagnostic": False,
        "control": control,
        "split_id": split.split_id,
        "split_sha256": hashlib.sha256(artifact_bytes(split.model_dump(mode="json"))).hexdigest(),
        "policy": {key: metadata[key] for key in (
            "adapter_id", "policy_id", "checkpoint_id", "checkpoint_sha256", "preprocessing_sha256",
        )},
        "action_contract": {"controller": contract.action_representation},
        "robot_uid": contract.robot_id,
        "horizon_steps": contract.horizon_steps,
    }, {task.task_id: tuple(sorted(starts[task.task_id]))}
