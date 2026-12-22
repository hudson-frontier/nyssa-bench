"""Verify paired ManiSkill recordings and export the accepted training episodes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from nyssa_bench.engines.maniskill_seeds import MANISKILL_SEED_SPACE
from nyssa_bench.policies.identity import file_digest
from nyssa_bench.runner import EPISODE_SEED_STRIDE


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


def audit(root: Path) -> dict:
    import h5py

    plan_file = root / "plan.json"
    plan = read_json(plan_file)
    validate_train_seeds(plan)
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
    if not set(replay_rows) <= set(source_rows) <= set(plan["seeds"]):
        raise ValueError("recording contains an unplanned seed")
    solver_path = root / "solver-outcomes.json"
    solver_failures = set()
    if solver_path.is_file():
        outcomes = read_json(solver_path)
        if [outcome["seed"] for outcome in outcomes] != plan["seeds"]:
            raise ValueError("solver outcomes do not cover the planned seeds in order")
        solver_failures = {
            outcome["seed"] for outcome in outcomes
            if outcome.get("status") in {"planner_failed", "planner_error"}
        }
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
            metrics = row["state_errors"] = {}
            for field in plan["position_fields"]:
                path = f"obs/extra/{field}"
                metric = metrics[field] = compare_field(src[path], dst[path], dst_steps)
                if (metric["initial_m"] > plan["initial_tolerance_m"]
                    or metric["max_m"] > plan["position_tolerance_m"]
                    or metric.get("max_rotation_rad", 0) > plan["maximum_rotation_error_rad"]):
                    errors.append(f"{field} pose tolerance exceeded")

    accepted = [row for row in rows if not row["exclusions"]]
    paths = [source, replay, source.with_suffix(".json"), replay.with_suffix(".json"), plan_file, config_file, recordings_file]
    if solver_path.is_file():
        paths.append(solver_path)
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
