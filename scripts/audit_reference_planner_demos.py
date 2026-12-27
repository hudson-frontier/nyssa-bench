"""Verify paired ManiSkill recordings and export the accepted training episodes."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from nyssa_bench.engines.maniskill_clutter import (
    CLUTTER_PREDICATE,
    STABLE_STEPS,
    clutter_joint_observations,
    clutter_success_predicate,
    verify_clutter_trace,
)
from nyssa_bench.engines.maniskill_seeds import MANISKILL_SEED_SPACE
from nyssa_bench.policies.identity import file_digest
from nyssa_bench.recovery.state import state_sha256
from nyssa_bench.runner import EPISODE_SEED_STRIDE
from scripts import peg_training_delay, pick_clutter_route


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_metadata(path, plan, controller):
    document = read_json(path.with_suffix(".json"))
    recorded_partition = document.get("nyssa_partition")
    if recorded_partition is not None and recorded_partition != plan.get("partition"):
        raise ValueError("recording partition differs from the collection plan")
    info = document["env_info"]
    expected = {"control_mode": controller, "obs_mode": "state_dict", "robot_uids": plan["robot_uid"],
                "sim_backend": "physx_cpu"}
    if (info["env_id"] != plan["env_id"] or info["max_episode_steps"] != plan["horizon_steps"]
        or any(info["env_kwargs"].get(k) != v for k, v in expected.items())):
        raise ValueError(f"recording environment or controller does not match the plan: {path}")
    rows = {}
    ids = set()
    for row in document["episodes"]:
        seed, episode_id = row["episode_seed"], row["episode_id"]
        if row["control_mode"] != controller or seed in rows or episode_id in ids:
            raise ValueError(f"unexpected controller or duplicate episode identity: {path}")
        rows[seed] = row
        ids.add(episode_id)
    return document, rows


def trajectory_outcome(group, row, action_space):
    actions = np.asarray(group["actions"])
    low, high = np.asarray(action_space["low"]), np.asarray(action_space["high"])
    if actions.shape != (row["elapsed_steps"], *action_space["shape"]) or not np.isfinite(actions).all():
        raise ValueError("recorded actions disagree with the live controller contract")
    success = np.asarray(group["success"], dtype=bool).reshape(-1)
    if not len(success) or len(success) != len(actions) or bool(success[-1]) != bool(row["success"]):
        raise ValueError("outcome trace disagrees with the recording sidecar")
    first = int(np.flatnonzero(success)[0]) + 1 if success.any() else None
    bounded = bool(((low - 1e-6 <= actions) & (actions <= high + 1e-6)).all())
    return len(actions), first, bounded


def compare_field(source, replay, steps):
    a, b = np.asarray(source, dtype=float), np.asarray(replay, dtype=float)
    if a.shape != b.shape or a.shape not in ((steps + 1, 3), (steps + 1, 7)):
        raise ValueError("unexpected state trajectory shape")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("non-finite state trajectory")
    distance = np.linalg.norm(a[:, :3] - b[:, :3], axis=1)
    metrics = {"initial_m": float(distance[0]), "max_m": float(distance.max()), "final_m": float(distance[-1])}
    if a.shape[1] == 7:
        qa, qb = a[:, 3:], b[:, 3:]
        norm = np.linalg.norm(qa, axis=1) * np.linalg.norm(qb, axis=1)
        if (norm < 1e-9).any():
            raise ValueError("recorded pose has a zero quaternion")
        similarity = np.abs(np.einsum("ij,ij->i", qa, qb)) / norm
        metrics["max_rotation_rad"] = float(2 * np.arccos(np.clip(similarity, 0, 1)).max())
    return metrics


def validate_train_seeds(plan):
    seeds = plan["seeds"]
    space = MANISKILL_SEED_SPACE
    if plan["partition"] not in {"train", "development"} or plan["simulator_seed_space"] != space:
        raise ValueError("unsupported collection partition or simulator seed space")
    if not seeds or len(set(seeds)) != len(seeds) or any(type(seed) is not int or not 0 <= seed < space for seed in seeds):
        raise ValueError("training plan must contain unique uint32 seeds")
    if plan["partition"] == "train" and any(
           (seed - run * EPISODE_SEED_STRIDE) % space < EPISODE_SEED_STRIDE
           for seed in seeds for run in plan["excluded_evaluation_run_seeds"]):
        raise ValueError("training seeds overlap an evaluation seed block")


def observation_paths(group):
    import h5py

    paths = []
    group.visititems(lambda name, value: paths.append(name) if isinstance(value, h5py.Dataset) else None)
    return paths


def _clutter_traces(root, plan, recordings):
    if (
        plan["task_id"] != pick_clutter_route.TASK_ID or plan["env_id"] != pick_clutter_route.ENV_ID
        or plan.get("success_predicate") != clutter_success_predicate()
        or plan.get("scene_sha256") != pick_clutter_route.SCENE_SHA256
        or plan["horizon_steps"] != pick_clutter_route.HORIZON
        or plan["source_controller"] != "pd_ee_delta_pose" or plan["target_controller"] != "pd_ee_delta_pose"
    ):
        raise ValueError("unexpected PickClutterYCB collection contract")
    traces = read_json(root / "clutter-scoring.json")
    if not isinstance(traces, dict) or set(traces) != set(recordings):
        raise ValueError("missing PickClutterYCB source or replay evidence")
    for role, rows in recordings.items():
        if not isinstance(traces[role], dict) or set(traces[role]) != {str(seed) for seed in rows}:
            raise ValueError("PickClutterYCB scoring traces differ from recordings")
    return traces


def _check_grasp_search(outcome, trace, budget=None):
    if budget is None:
        budget = len(pick_clutter_route.PROPOSALS)
    attempts = outcome.get("planning_attempts")
    if not isinstance(attempts, list) or not 1 <= len(attempts) <= budget:
        raise ValueError("invalid PickClutterYCB planning budget")
    if type(outcome.get("planning_steps")) is not int or outcome["planning_steps"] != len(attempts) * pick_clutter_route.HORIZON:
        raise ValueError("incorrect PickClutterYCB planning step count")
    for i, proposal in enumerate(attempts):
        if (
            not isinstance(proposal, dict) or type(proposal.get("index")) is not int or proposal["index"] != i
            or type(proposal.get("success")) is not bool or (proposal["success"] and i != len(attempts) - 1)
            or type(proposal.get("stable_steps")) is not int
            or not 0 <= proposal["stable_steps"] <= pick_clutter_route.HORIZON
            or proposal["success"] != (proposal["stable_steps"] >= STABLE_STEPS)
            or proposal.get("initial_state_sha256") != trace["initial_state_sha256"]
            or proposal.get("target_id") != trace["target_id"]
        ):
            raise ValueError("invalid PickClutterYCB planning attempt")
        streak = proposal["stable_steps"]
        reasons = (
            {"stable_at_goal"} if proposal["success"] else
            {"stability_window_incomplete"} if streak else {"target_moving", "target_outside_goal"}
        )
        if proposal.get("reason") not in reasons:
            raise ValueError("inconsistent PickClutterYCB planning outcome")
    if not attempts[-1]["success"] and len(attempts) != budget:
        raise ValueError("PickClutterYCB search stopped before a success or the budget")
    chosen = len(attempts) - 1 if attempts[-1]["success"] else 0
    final = trace["steps"][-1]
    if (
        type(outcome.get("selected_proposal")) is not int or outcome["selected_proposal"] != chosen
        or outcome.get("final_success") is not final["success"]
        or any(attempts[chosen].get(key) != final[key] for key in ("success", "reason", "stable_steps"))
    ):
        raise ValueError("selected PickClutterYCB proposal differs from recorded execution")


def _verify_clutter_actors(group, trace):
    """Bind the score to the selected actor's recorded state, including its reset pose."""
    actors = group["env_states/actors"]
    # ManiSkill 3.0.1 prefixes entity names with the single scene index.
    objects = {f"scene-0_{name}": actor[0, :7].tolist() for name, actor in actors.items()
               if name.startswith("set_0_")}
    target = trace["target_id"]
    if target not in objects:
        raise ValueError("PickClutterYCB target missing from recorded actors")
    state = np.asarray(actors[target.removeprefix("scene-0_")])
    goals = np.asarray(actors["goal_site"])
    steps = trace["steps"]
    shape = (len(steps) + 1, 13)
    if (
        state.shape != shape or goals.shape != shape
        or not np.all(goals[:, :3] == trace["goal"])
        or not np.array_equal(state[:, :7], trace["target_pose"])
        or not np.array_equal(state[1:, 7:10], [row["target_velocity_m_s"] for row in steps])
    ):
        raise ValueError("PickClutterYCB target or goal differs from recorded simulator state")
    if state_sha256({
        "predicate": CLUTTER_PREDICATE, "target": target, "goal_position_m": trace["goal"], "objects": objects,
    }) != trace["initial_state_sha256"]:
        raise ValueError("PickClutterYCB reset differs from recorded simulator state")


def _clutter_metrics(traces, seed, source, replay):
    """Recompute both verdicts and compare privileged motion without exporting it as observations."""
    original, repeated = (traces[key][str(seed)] for key in ("source", "replay"))
    for trace, group in ((original, source), (repeated, replay)):
        rows = trace["steps"]
        clutter_joint_observations(group.get("obs"), frames=len(rows) + 1)
        target = verify_clutter_trace(rows)
        if (
            len(rows) != len(group["actions"]) or target != trace["target_id"]
            or trace["goal"] != rows[0]["goal_position_m"]
            or np.shape(trace["tcp_pose"]) != (len(rows) + 1, 7)
            or np.shape(trace["target_pose"]) != (len(rows) + 1, 7)
            or not re.fullmatch("[0-9a-f]{64}", trace["initial_state_sha256"])
            or not np.array_equal([row["success"] for row in rows], np.asarray(group["success"]).reshape(-1))
        ):
            raise ValueError("inconsistent PickClutterYCB scoring evidence")
        _verify_clutter_actors(group, trace)
        if not np.array_equal(np.asarray(trace["target_pose"])[1:, :3], [row["target_position_m"] for row in rows]):
            raise ValueError("PickClutterYCB scoring positions differ from the target trajectory")
    if any(original[key] != repeated[key] for key in ("initial_state_sha256", "target_id", "goal")):
        raise ValueError("PickClutterYCB replay changed the initial scene, target or goal")
    return {
        field: compare_field(original[field], repeated[field], len(source["actions"]))
        for field in ("tcp_pose", "target_pose")
    }


def audit(root: Path) -> dict:
    import h5py

    plan_file = root / "plan.json"
    plan = read_json(plan_file)
    validate_train_seeds(plan)
    proposals = peg_training_delay.read_requests(root, plan)
    delayed = proposals is not None
    recordings_file = root / "recordings.json"
    recordings = read_json(recordings_file)
    source, replay = (root / recordings[role] for role in ("source", "replay"))
    config_file = root / "configuration.json"
    configs = read_json(config_file)
    modes = plan["source_controller"], plan["target_controller"]
    for mode in set(modes):
        config = configs[mode]
        if (config["robot_uid"] != plan["robot_uid"] or config["controller"] != mode
            or config["requested"]["max_episode_steps"] != plan["horizon_steps"] or config["control_hz"] != 20):
            raise ValueError("live configuration disagrees with the collection plan")
    source_doc, source_rows = load_metadata(source, plan, modes[0])
    replay_doc, replay_rows = load_metadata(replay, plan, modes[1])
    for document in (source_doc, replay_doc):
        peg_training_delay.check_sidecar(document, proposals, plan)
    clutter = plan["task_id"] == pick_clutter_route.TASK_ID or plan["env_id"] == pick_clutter_route.ENV_ID
    if clutter:
        traces = _clutter_traces(root, plan, {"source": source_rows, "replay": replay_rows})
        if any(doc.get("nyssa_partition") != plan["partition"] for doc in (source_doc, replay_doc)):
            raise ValueError("PickClutterYCB recordings require explicit partition markers")
    if not set(replay_rows) <= set(source_rows) <= set(plan["seeds"]):
        raise ValueError("recording contains an unplanned seed")
    solver_path = root / "solver-outcomes.json"
    if clutter and not solver_path.is_file():
        raise ValueError("PickClutterYCB requires solver outcomes")
    solver_failures = set()
    if solver_path.is_file():
        outcomes = read_json(solver_path)
        if [outcome["seed"] for outcome in outcomes] != plan["seeds"]:
            raise ValueError("solver outcomes do not cover the planned seeds in order")
        solver_failures = {
            outcome["seed"] for outcome in outcomes
            if outcome.get("status") in {"planner_failed", "planner_error"}
        }
        if clutter:
            search = plan["solver"].get("grasp_search")
            budget = pick_clutter_route.proposal_count(search) if search is not None else None
            for outcome in outcomes:
                if outcome["seed"] in solver_failures:
                    continue
                if budget is not None:
                    _check_grasp_search(outcome, traces["source"][str(outcome["seed"])], budget)
                elif "planning_attempts" in outcome:
                    raise ValueError("undeclared PickClutterYCB search")
    rows = []
    with h5py.File(source) as original, h5py.File(replay) as converted:
        for seed in plan["seeds"]:
            errors = []
            row = {"seed": seed, "exclusions": errors}
            rows.append(row)
            if seed in solver_failures:
                errors.append("upstream planner failed")
            if seed not in source_rows or seed not in replay_rows:
                errors.append("source missing" if seed not in source_rows else "replay missing")
                continue
            src_meta, dst_meta = source_rows[seed], replay_rows[seed]
            src_key, dst_key = f"traj_{src_meta['episode_id']}", f"traj_{dst_meta['episode_id']}"
            src, dst = original[src_key], converted[dst_key]
            src_steps, src_first, src_bounded = trajectory_outcome(src, src_meta, configs[modes[0]]["action_space"])
            dst_steps, dst_first, dst_bounded = trajectory_outcome(dst, dst_meta, configs[modes[1]]["action_space"])
            row.update(source_group=src_key, replay_group=dst_key, source_steps=src_steps, replay_steps=dst_steps,
                       source_success=src_meta["success"], replay_success=dst_meta["success"],
                       source_first_success=src_first, replay_first_success=dst_first,
                       observation_paths=observation_paths(dst["obs"]))
            if not src_meta["success"] or not dst_meta["success"]:
                errors.append("source or replay did not finish successfully")
            if max(src_steps, dst_steps) > plan["horizon_steps"]:
                errors.append("recording exceeds the reference horizon")
            if not src_bounded or not dst_bounded:
                errors.append("recorded action outside the live bounds")
            if src_steps != dst_steps:
                errors.append("unaligned rollout lengths")
                continue
            if modes[0] == modes[1] and not np.array_equal(src["actions"][:], dst["actions"][:]):
                errors.append("same-controller replay changed recorded actions")
            if delayed:
                peg_training_delay.requested_actions(proposals[str(seed)], src["actions"][:])
                if not len(peg_training_delay.requested_actions(proposals[str(seed)], dst["actions"][:])):
                    errors.append("no requested action reached the actuator")
            metrics = row["state_errors"] = {}
            if clutter:
                if src_steps != pick_clutter_route.HORIZON:
                    errors.append("clutter requires the full reference horizon")
                metrics.update(_clutter_metrics(traces, seed, src, dst))
                if not np.array_equal(src["success"][:], dst["success"][:]):
                    errors.append("clutter stability outcomes differ")
            for field in plan["position_fields"]:
                path = f"obs/extra/{field}"
                metrics[field] = compare_field(src[path], dst[path], dst_steps)
            for field, metric in metrics.items():
                if (metric["initial_m"] > plan["initial_tolerance_m"]
                    or metric["max_m"] > plan["position_tolerance_m"]
                    or metric.get("max_rotation_rad", 0) > plan["maximum_rotation_error_rad"]):
                    errors.append(f"{field} pose tolerance exceeded")

    accepted = [row for row in rows if not row["exclusions"]]
    paths = [source, replay, source.with_suffix(".json"), replay.with_suffix(".json"), plan_file, config_file, recordings_file]
    if solver_path.is_file():
        paths.append(solver_path)
    if clutter:
        paths.append(root / "clutter-scoring.json")
    if delayed:
        paths.append(root / peg_training_delay.ledger_name(plan))
    if accepted and plan["partition"] == "train":
        output = root / "accepted" / replay.name
        replay_doc["episodes"] = [replay_rows[row["seed"]] for row in accepted]
        replay_doc.update({key: source_doc[key] for key in ("source_type", "source_desc") if key in source_doc})
        replay_doc["nyssa_partition"] = plan["partition"]
        output.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=root) as temp:
            candidate = Path(temp) / output.name
            with h5py.File(replay) as converted, h5py.File(candidate, "x") as filtered:
                for row in accepted:
                    group = filtered.create_group(row["replay_group"])
                    for key in ("obs", "actions", "success", "terminated", "truncated"):
                        converted.copy(converted[f"{row['replay_group']}/{key}"], group)
            sidecar = candidate.with_suffix(".json")
            sidecar.write_text(json.dumps(replay_doc, indent=2) + "\n", encoding="utf-8")
            candidate.replace(output)
            sidecar.replace(output.with_suffix(".json"))
        paths.extend([output, output.with_suffix(".json")])
    report = {"task_id": plan["task_id"], "partition": plan["partition"], "accepted_count": len(accepted),
              "matched_example_seed": accepted[0]["seed"] if accepted else None, "attempts": rows,
              "sha256": {p.relative_to(root).as_posix(): file_digest(p) for p in paths}}
    (root / "conversion-audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    report = audit(parser.parse_args().bundle)
    print(f"{report['accepted_count']} / {len(report['attempts'])} attempts accepted")
    raise SystemExit(0 if report["accepted_count"] else 2)
