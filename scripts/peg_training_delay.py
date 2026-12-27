"""Preserve requested and executed Cartesian actions in delayed training bundles."""

import hashlib
import json
from functools import wraps
from unittest.mock import patch

import numpy as np

from nyssa_bench.stressors import StressorSpec
from nyssa_bench.stressors.builtin import ActionDelayStressor

LEDGER = "peg-requests.json"
TOOL_LEDGER = "teacher-requests.json"
DELAY = 2
TOOL_TASKS = {
    "maniskill_stack_cube": "StackCube-v1",
    "maniskill_pull_cube_tool": "PullCubeTool-v1",
    "maniskill_pick_cube": "PickCube-v1",
    "maniskill_place_sphere": "PlaceSphere-v1",
    "maniskill_plug_charger": "PlugCharger-v1",
}


def ledger_name(plan):
    return TOOL_LEDGER if plan.get("task_id") in TOOL_TASKS else LEDGER


def delay_key(plan):
    return "teacher_action_delay_steps" if plan.get("task_id") in TOOL_TASKS else "peg_action_delay_steps"


def validate_delay_plan(plan, root):
    task = plan.get("task_id")
    if (task == "maniskill_peg_insertion_side" or task in TOOL_TASKS) and (
        (root / "verified-proposals.json").exists() or (root / "proposals").is_dir()
    ):
        raise ValueError("legacy delayed proposal bundle requires a fresh audit in the current format")
    key = delay_key(plan)
    if ({"teacher_action_delay_steps", "peg_action_delay_steps"} - {key}) & plan.keys():
        raise ValueError("wrong Cartesian training delay marker for task")
    if key not in plan:
        if any((root / name).exists() for name in (LEDGER, TOOL_LEDGER)):
            raise ValueError("undeclared Cartesian proposal ledger")
        return False
    value = plan[key]
    expected = {**TOOL_TASKS, "maniskill_peg_insertion_side": "PegInsertionSide-v1"}
    if (
        type(value) is not int or value != DELAY or plan["partition"] != "train"
        or task not in expected or plan["env_id"] != expected[task]
        or plan["source_controller"] != "pd_ee_delta_pose" or plan["target_controller"] != "pd_ee_delta_pose"
    ):
        raise ValueError("two-step delayed proposals require supported Cartesian training")
    if any((root / name).exists() for name in {LEDGER, TOOL_LEDGER} - {ledger_name(plan)}):
        raise ValueError("unexpected additional proposal ledger")
    return True


def read_requests(root, plan, *, hashes=None):
    if not validate_delay_plan(plan, root):
        if hashes is not None and {LEDGER, TOOL_LEDGER} & hashes.keys():
            raise ValueError("undeclared Cartesian proposal ledger")
        return None
    name = ledger_name(plan)
    payload = (root / name).read_bytes()
    if hashes is not None and hashlib.sha256(payload).hexdigest() != hashes.get(name):
        raise ValueError("Cartesian proposal ledger differs from its audit")
    proposals = json.loads(payload)
    if not isinstance(proposals, dict) or set(proposals) != {str(seed) for seed in plan["seeds"]}:
        raise ValueError("proposal ledger must cover the planned training seeds")
    return proposals


def check_sidecar(document, requests, plan=None):
    key = "nyssa_" + delay_key(plan or {})
    if ({"nyssa_teacher_action_delay_steps", "nyssa_peg_action_delay_steps"} - {key}) & document.keys():
        raise ValueError("recording has undeclared delayed actions")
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
            raise ValueError("unexpected training delay")
        step = env.step

        def apply(command):
            request = np.asarray(command, dtype=np.float32)
            if request.shape != (7,) or not np.isfinite(request).all() or np.abs(request).max() > 1:
                raise ValueError("invalid Cartesian command")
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
        raise ValueError("invalid Cartesian proposal ledger")
    if not np.array_equal(applied[:DELAY], np.zeros_like(applied[:DELAY])) or not np.array_equal(
        applied[DELAY:], commands[:-DELAY],
    ):
        raise ValueError("recorded actions do not match delayed Cartesian requests")
    return commands[:-DELAY].astype(np.float32)
