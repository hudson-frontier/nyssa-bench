"""Recheck archived conformance probes before accepting a policy track."""

import math
import re
from collections import Counter
from numbers import Real
from typing import Any

from nyssa_bench.nep import PolicyContract


def _digest(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _matching_bounds(actual: Any, expected: list) -> bool:
    """Use the same absolute tolerance as the live action probe."""
    return isinstance(actual, list) and len(actual) == 2 and all(
        isinstance(side, list) and len(side) == len(target)
        and all(isinstance(x, Real) and not isinstance(x, bool) and math.isclose(x, y, rel_tol=0, abs_tol=1e-8)
                for x, y in zip(side, target, strict=True))
        for side, target in zip(actual, expected, strict=True)
    )


def _check_probe(probe: dict, contract: PolicyContract) -> None:
    width = contract.action_dimension
    shape = [width] if contract.prediction_horizon == 1 else [contract.prediction_horizon, width]
    bounds = [list(contract.action_lower_bounds), list(contract.action_upper_bounds)]
    checks = probe.get("checks")
    window = "committed_action_sha256" in probe
    expected = ["observation_modalities", "action_contract"]
    if window:
        expected.insert(1, "committed_action_window")
    if (
        not isinstance(checks, list) or not all(isinstance(row, dict) for row in checks)
        or [row.get("check_id") for row in checks] != expected
        or any(row.get("status") != "passed" for row in checks)
        or not _digest(probe.get("action_sha256")) or probe.get("action_shape") != shape
    ):
        raise ValueError("invalid conformance probe or action digest")
    modalities = probe.get("modalities")
    if (
        not isinstance(modalities, list) or not all(isinstance(v, str) for v in modalities)
        or not set(contract.observation_modalities) <= set(modalities)
        or checks[0].get("expected") != list(contract.observation_modalities)
        or checks[0].get("observed") != modalities
    ):
        raise ValueError("conformance probe lacks the contracted observations")
    observed = checks[-1].get("observed")
    if (
        checks[-1].get("expected") != {"predicted_shape": shape, "live_shape": [width], "bounds": bounds}
        or not isinstance(observed, dict) or observed.get("predicted_shape") != shape
        or observed.get("live_shape") != [width] or not _matching_bounds(observed.get("live_bounds"), bounds)
        or any(observed.get(name) is not True for name in ("finite", "bounded", "contract_matches_live_bounds"))
    ):
        raise ValueError("conformance probe contradicts the action contract")
    if window:
        observed = checks[1].get("observed")
        if (
            not _digest(probe["committed_action_sha256"]) or contract.prediction_horizon <= 1
            or checks[1].get("expected") != {"length": contract.execution_horizon, "matches_prediction": True}
            or not isinstance(observed, dict) or type(observed.get("start")) is not int
            or not 0 <= observed["start"] <= contract.prediction_horizon - contract.execution_horizon
            or observed.get("shape") != [contract.execution_horizon, width]
        ):
            raise ValueError("invalid committed conformance action window")


def verify_conformance_probes(report: dict, contract: PolicyContract) -> None:
    """Check that the two repeated probes at each seed support the reported verdict."""
    probes, checks = report.get("probes"), report.get("checks")
    if (
        not isinstance(probes, list) or len(probes) != 4 or not all(isinstance(p, dict) for p in probes)
        or not isinstance(checks, list) or not all(isinstance(row, dict) for row in checks)
        or not all(isinstance(row.get("check_id"), str) for row in checks)
        or not all(row.get("status") in ("passed", "not_applicable") for row in checks)
        or report.get("check_status_counts") != dict(Counter(row["status"] for row in checks))
    ):
        raise ValueError("incomplete or contradictory conformance report")
    ids = Counter(row["check_id"] for row in checks)
    for name in ("lifecycle.reset", "lifecycle.act", "lifecycle.close", "engine_task_mapping",
                 "metadata.checkpoint_sha256", "metadata.preprocessing_sha256", "metadata.policy_id",
                 "metadata.checkpoint_id"):
        if ids[name] != 1:
            raise ValueError("missing or duplicate required conformance check")
    for row in checks:
        name = row["check_id"]
        if name != "matched_reset_determinism" and row["status"] != "passed":
            raise ValueError("required conformance check was skipped")
        if name in ("metadata.policy_id", "metadata.checkpoint_id", "metadata.checkpoint_sha256",
                    "metadata.preprocessing_sha256"):
            value = getattr(contract, name[9:])
            if row.get("expected") != value or row.get("observed") != value:
                raise ValueError("conformance metadata differs from the contract")
    for index, probe in enumerate(probes):
        if (
            type(probe.get("seed")) is not int or type(probe.get("repetition")) is not int
            or (probe["seed"], probe["repetition"]) != divmod(index, 2)
        ):
            raise ValueError("conformance probe seeds or repetitions differ")
        _check_probe(probe, contract)
    nested = [row for p in probes for row in p["checks"]]
    probe_ids = {"observation_modalities", "committed_action_window", "action_contract"}
    if nested != [row for row in checks if row["check_id"] in probe_ids]:
        raise ValueError("conformance summary differs from the individual probes")
    reset = [row for row in checks if row["check_id"] == "matched_reset_determinism"]
    if len(reset) != 2 or len({"committed_action_sha256" in p for p in probes}) != 1:
        raise ValueError("inconsistent conformance repetitions")
    for i, row in enumerate(reset):
        first, second = probes[2 * i:2 * i + 2]
        if contract.deterministic_seeding:
            if (
                row["status"] != "passed" or first["action_sha256"] != second["action_sha256"]
                or row.get("expected") != first["action_sha256"] or row.get("observed") != second["action_sha256"]
                or first.get("committed_action_sha256") != second.get("committed_action_sha256")
            ):
                raise ValueError("conformance reset evidence differs from the reported verdict")
        elif row["status"] != "not_applicable":
            raise ValueError("unexpected reset check for a nondeterministic policy")
