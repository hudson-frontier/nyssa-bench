"""Replay one accepted training fixture and two matched negative controls per task."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np

from nyssa_bench.core.task import TaskSpec
from nyssa_bench.engines.maniskill_adapter import ManiSkillEngine
from nyssa_bench.engines.maniskill_clutter import verify_clutter_trace
from nyssa_bench.policies.identity import file_digest
from nyssa_bench.policies.random_policy import RandomPolicy
from nyssa_bench.policies.zero_action_policy import ZeroActionPolicy
from nyssa_bench.recovery.state import state_sha256
from scripts.collect_reference_planner_demos import REFERENCE
from scripts.inventory_reference_training import inventory
from scripts.pick_clutter_route import TASK_ID as CLUTTER


def summarize(success, *, terminated, truncated, horizon):
    if not success or len(success) > horizon or any(type(value) is not bool for value in success):
        raise ValueError("expected a bounded nonempty boolean outcome trace")
    first = success.index(True) if any(success) else None
    stopped = first == len(success) - 1
    return {
        "first_success_step": first, "success_at_any_step": first is not None, "final_success": success[-1],
        "steps": len(success), "horizon": horizon, "terminated": bool(terminated), "truncated": bool(truncated),
        "terminated_on_first_success": bool(stopped and terminated),
        "post_success_steps": len(success) - first - 1 if first is not None else None,
        "post_success_unobserved": stopped and len(success) < horizon,
    }


def _execute(task, seed, *, fixture=None, policy=None, factory=ManiSkillEngine):
    if (fixture is None) == (policy is None):
        raise ValueError("specify one control or recorded demonstration")
    engine = factory()
    try:
        engine.load_task(task)
        observation, info = engine.reset(seed)
        initial = state_sha256(observation)
        scene = info.get("initial_task_state_sha256")
        config = info["simulator_configuration"]
        horizon = task.success["max_steps"]
        if (
            config["robot_uid"] != task.robot or config["controller"] != task.success["control_mode"]
            or config["horizon_steps"] != horizon or config["control_hz"] != 20 or engine.max_steps != horizon
        ):
            raise ValueError("live simulator differs from the reference training task")
        if policy is not None:
            policy.reset(task=task, seed=seed)
        space = observation["action_space"]
        commands, scores, evidence = [], [], []
        length = horizon if fixture is None else len(fixture)
        if not 0 < length <= horizon:
            raise ValueError("invalid fixture length")
        for i in range(length):
            action = np.asarray(policy.act(observation) if policy is not None else fixture[i])
            if (
                list(action.shape) != space["shape"] or not np.isfinite(action).all()
                or np.any(action < space["low"]) or np.any(action > space["high"])
            ):
                raise ValueError("invalid command for the live controller")
            commands.append(action.tolist())
            observation, _, terminated, truncated, result = engine.step(action)
            scores.append(result["success"])
            if task.task_id == CLUTTER:
                evidence.append(result["success_evidence"])
            if terminated or truncated:
                break
        if len(scores) != length:
            raise ValueError("episode stopped before the scheduled command sequence ended")
        summary = summarize(scores, terminated=terminated, truncated=truncated, horizon=horizon)
        if task.task_id == CLUTTER:
            if not scene or len(scores) != horizon or [row["success"] for row in evidence] != scores:
                raise ValueError("invalid clutter scene identity, scoring or horizon")
            verify_clutter_trace(evidence)
        return {
            **summary, "initial_observation_sha256": initial, "initial_task_state_sha256": scene,
            "simulator_seed": info["simulator_seed"], "configuration_sha256": state_sha256(config),
            "actions_sha256": state_sha256(commands), "success_trace": scores,
            "policy": policy.metadata() if policy is not None else None,
        }
    finally:
        engine.close()


def check_bundle(root: Path):
    import h5py

    batch, = inventory(REFERENCE, [root])["batches"]
    task = TaskSpec.load(batch["task_id"])
    demo = min(batch["demonstrations"], key=lambda row: row["episode_seed"])
    seed = demo["episode_seed"]
    path, = (root / "accepted").glob("*.h5")
    if file_digest(path) != demo["recording_sha256"]:
        raise ValueError("accepted fixture changed after inventory")
    with h5py.File(path) as handle:
        group = handle[demo["trajectory_group"]]
        commands = group["actions"][:]
        expected = np.asarray(group["success"]).reshape(-1).tolist()
    rows = {
        "fixture": _execute(task, seed, fixture=commands),
        "zero_action": _execute(task, seed, policy=ZeroActionPolicy()),
        "random": _execute(task, seed, policy=RandomPolicy()),
    }
    for key in ("initial_observation_sha256", "initial_task_state_sha256", "configuration_sha256", "simulator_seed"):
        if len({row[key] for row in rows.values()}) != 1:
            raise ValueError("fixture and controls have different starts or configurations")
    matches = expected == rows["fixture"]["success_trace"]
    passed = matches and rows["fixture"]["final_success"] and not any(
        rows[key]["success_at_any_step"] for key in ("zero_action", "random")
    )
    return {
        "task_id": task.task_id, "seed": seed, "audit_sha256": batch["audit_sha256"],
        "recording_sha256": demo["recording_sha256"], "trajectory_group": demo["trajectory_group"],
        "matches_recorded_trace": matches, "passed": passed, "lanes": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundles", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if version("mani-skill") != "3.0.1":
        parser.error("the fixture check requires ManiSkill 3.0.1")
    if args.out.exists():
        parser.error("output already exists")
    recipe = file_digest(Path(__file__))
    reference = file_digest(REFERENCE)
    results = []
    for bundle in args.bundles:
        result = check_bundle(bundle)
        results.append(result)
        print(result["task_id"], result["passed"], flush=True)
    if recipe != file_digest(Path(__file__)) or reference != file_digest(REFERENCE):
        raise ValueError("fixture recipe or reference changed during replay")
    report = {
        "scope": "training fixtures only", "release_ready": False, "tasks": results,
        "reference_sha256": reference, "recipe_sha256": recipe,
        "packages": {name: version(name) for name in ("mani-skill", "sapien", "torch", "numpy", "gymnasium")},
    }
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    raise SystemExit(0 if all(row["passed"] for row in results) else 2)
