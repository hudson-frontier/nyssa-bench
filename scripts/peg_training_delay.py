"""Preserve the distinction between requested and executed PegInsertionSide actions."""

import hashlib
import json
from functools import wraps
from unittest.mock import patch

import numpy as np

from nyssa_bench.stressors import StressorSpec
from nyssa_bench.stressors.builtin import ActionDelayStressor

LEDGER = "peg-requests.json"
DELAY = 2


def validate_delay_plan(plan, root):
    if plan.get("task_id") == "maniskill_peg_insertion_side" and (
        (root / "verified-proposals.json").exists() or (root / "proposals").is_dir()
    ):
        raise ValueError("legacy delayed proposal bundle requires a fresh audit in the current format")
    if "peg_action_delay_steps" not in plan:
        if (root / LEDGER).exists():
            raise ValueError("undeclared PegInsertionSide proposal ledger")
        return False
    value = plan["peg_action_delay_steps"]
    if (
        type(value) is not int or value != DELAY or plan["partition"] != "train"
        or plan["task_id"] != "maniskill_peg_insertion_side" or plan["env_id"] != "PegInsertionSide-v1"
        or plan["source_controller"] != "pd_ee_delta_pose" or plan["target_controller"] != "pd_ee_delta_pose"
    ):
        raise ValueError("two-step delayed proposals require PegInsertionSide Cartesian training")
    return True


def read_requests(root, plan, *, hashes=None):
    if not validate_delay_plan(plan, root):
        if hashes is not None and LEDGER in hashes:
            raise ValueError("undeclared PegInsertionSide proposal ledger")
        return None
    payload = (root / LEDGER).read_bytes()
    if hashes is not None and hashlib.sha256(payload).hexdigest() != hashes.get(LEDGER):
        raise ValueError("PegInsertionSide proposal ledger differs from its audit")
    proposals = json.loads(payload)
    if not isinstance(proposals, dict) or set(proposals) != {str(seed) for seed in plan["seeds"]}:
        raise ValueError("proposal ledger must cover the planned training seeds")
    return proposals


def check_sidecar(document, requests):
    key = "nyssa_peg_action_delay_steps"
    if requests is None:
        if key in document:
            raise ValueError("recording has undeclared delayed actions")
    elif (
        type(document.get(key)) is not int or document[key] != DELAY or document.get("nyssa_partition") != "train"
    ):
        raise ValueError("recording differs from delayed training plan")


def delayed_solver(solve, records):
    @wraps(solve)
    def collect(env, *, seed, **kwargs):
        if str(seed) in records:
            raise ValueError("repeated delayed demonstration seed")
        proposals = records[str(seed)] = []
        delay = ActionDelayStressor()
        delay.reset(StressorSpec("action_delay", 0.5, {"max_delay_steps": 4}, seed=401), seed=seed)
        if delay.applied_parameters["delay_steps"] != DELAY:
            raise ValueError("unexpected PegInsertionSide delay")
        step = env.step

        def apply(command):
            request = np.asarray(command, dtype=np.float32)
            if request.shape != (7,) or not np.isfinite(request).all() or np.abs(request).max() > 1:
                raise ValueError("invalid PegInsertionSide command")
            executed = delay.transform_action(request, observation=None, step_index=len(proposals))
            result = step(executed)
            proposals.append(request.tolist())
            return result

        with patch.object(env, "step", apply):
            return solve(env, seed=seed, **kwargs)

    return collect


def requested_actions(proposals, applied):
    """Check the reset queue and return only requests that reached the actuator."""
    commands = np.asarray(proposals)
    if (
        commands.shape != (len(applied), 7) or commands.dtype.kind not in "iuf"
        or not np.isfinite(commands).all() or np.any(np.abs(commands) > 1)
    ):
        raise ValueError("invalid PegInsertionSide proposal ledger")
    if not np.array_equal(applied[:DELAY], np.zeros_like(applied[:DELAY])) or not np.array_equal(
        applied[DELAY:], commands[:-DELAY],
    ):
        raise ValueError("recorded actions do not match delayed PegInsertionSide requests")
    return commands[:-DELAY].astype(np.float32)
