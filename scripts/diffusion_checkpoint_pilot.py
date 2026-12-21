"""Run and audit the state-based Diffusion Policy pilot on matched development starts."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from nyssa_bench.baselines.features import flatten_observation
from nyssa_bench.baselines.lerobot_diffusion import EXECUTION, FEATURES, PREDICTION, TASK_IDS, load_maniskill_diffusion
from nyssa_bench.core.suite import Suite
from nyssa_bench.engines.maniskill_seeds import validate_maniskill_seed_schedule
from nyssa_bench.metrics.success import _wilson_ci
from nyssa_bench.policies.identity import artifact_bytes, file_digest
from nyssa_bench.policy_tracks.artifacts import load_policy_track_registry
from nyssa_bench.policy_tracks.binding import find_track, track_context
from nyssa_bench.policy_tracks.evaluator import _validate_delay_trace
from nyssa_bench.regression.evidence import _episode_from_dict
from nyssa_bench.runner import PolicyRunner, _episode_seed
from nyssa_bench.stressors import StressorConfig
from nyssa_bench.stressors.builtin import ActionDelayStressor
from nyssa_bench.utils.reproducibility import git_info, package_versions
from scripts.pickcube_checkpoint_pilot import _process_peak_rss

RUN_SEED = 515
EPISODES = 3
DELAY = 2


class Trace:
    component_id = "diffusion_pilot_trace"

    def __init__(self, policy):
        self.policy = policy
        self.episodes = {}

    def on_lifecycle(self, context, payload):
        seed = context.episode_seed
        if context.phase == "before_reset":
            self.episodes[seed] = {"plans": {}, "executed_ns": {}}
        elif context.phase == "after_policy":
            self.episodes[seed]["plans"][context.step_index] = self.policy.model.last_plan
        elif context.phase == "after_engine_step":
            self.episodes[seed]["executed_ns"][context.step_index] = perf_counter_ns()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verify_episode(episode, trace, delay):
    plans = {int(step): plan for step, plan in trace["plans"].items()}
    executed = {int(step): stamp for step, stamp in trace["executed_ns"].items()}
    count = len(episode.steps)
    if not count or set(plans) != set(range(0, count, EXECUTION)) or set(executed) != set(range(count)):
        raise ValueError("episode did not replan every four steps or its trace is incomplete")
    if delay and not _validate_delay_trace(episode, delay):
        raise ValueError("episode did not demonstrate an observable delayed action")
    ages = []
    for index, step in enumerate(episode.steps):
        start = index - index % EXECUTION
        plan = plans[start]
        age = index - start
        if (step.info.get("proposed_action_timestamp") != start or step.info.get("proposed_action_age_steps") != age
                or step.info.get("policy_action_chunk_size") != (EXECUTION if age == 0 else 0)
                or not np.array_equal(step.info.get("action_before_stressors"), plan["actions"][1 + age])):
            raise ValueError("executed command order disagrees with the committed model window")
        if age == 0:
            history = np.asarray(plan["history"], dtype=np.float32)
            expected = np.stack([flatten_observation(episode.steps[max(0, start - 1)].observation, FEATURES),
                                 flatten_observation(step.observation, FEATURES)]).astype(np.float32)
            if not np.array_equal(history, expected) or np.asarray(plan["actions"]).shape != (PREDICTION, 7):
                raise ValueError("model history or sampled horizon does not match the live rollout")
        source = index - delay
        if source >= 0:
            generated_at = source - source % EXECUTION
            stamp = plans[generated_at]["generated_ns"]
            if stamp > executed[index]:
                raise ValueError("execution timestamp precedes action generation")
            ages.append({"step": index, "planned_age_steps": source - generated_at, "injected_delay_steps": delay,
                         "generation_to_execution_ms": (executed[index] - stamp) / 1e6})
        if not delay and not np.array_equal(step.action, step.info["action_before_stressors"]):
            raise ValueError("clean executed action differs from its proposal")
    if any(executed[i] >= executed[i + 1] for i in range(count - 1)):
        raise ValueError("execution timestamps must increase within an episode")
    return {"seed": episode.seed, "success": episode.success, "steps": count, "chunks": len(plans),
            "final_chunk_commands": (count - 1) % EXECUTION + 1, "replay": episode.replay_path,
            "generation_ms": [(p["generated_ns"] - p["started_ns"]) / 1e6 for p in plans.values()], "action_ages": ages}


def _run_lane(root, name, policy, suite, track, *, shifted=False, early_stop=None):
    lane = root / name
    trace = Trace(policy)
    started = perf_counter_ns()
    runner = PolicyRunner(policy=policy, engine="maniskill", seed=RUN_SEED, episodes=EPISODES if early_stop is None else 2,
                          max_steps=early_stop, out=lane, capture_replay=True, lifecycle_hooks=(policy, trace),
                          policy_action_horizon=PREDICTION, policy_execution_horizon=EXECUTION,
                          track_context=track_context(track, diagnostic=True),
                          stressor_config=track.stressor_config if shifted else None)
    runner.evaluate(suite)
    write_json(lane / "chunk_trace.json", trace.episodes)
    write_json(lane / "runtime.json", {"wall_seconds": (perf_counter_ns() - started) / 1e9,
                                      "peak_process_rss_bytes": _process_peak_rss()})


def collect(args):
    task = args.task
    policy = load_maniskill_diffusion(args.checkpoints, task)
    training = json.loads(args.training.read_text(encoding="utf-8"))["tasks"][task]
    seeds = [_episode_seed(RUN_SEED, index) for index in range(EPISODES)]
    validate_maniskill_seed_schedule(seeds, training_episode_seeds=training["training_episode_seeds"])
    suite = Suite.load("nyssa_reference_manipulation_v0_1").filter_tasks([task])
    reference = find_track(load_policy_track_registry(args.registry), "diffusion_action_chunk")
    metadata = policy.metadata()
    split = sha256(artifact_bytes({"task": task, "seeds": seeds})).hexdigest()
    track = reference.model_copy(update={"evaluation_split_id": "diffusion-development-515", "evaluation_split_sha256": split,
                                        "evaluation_task_ids": (task,), "evaluation_seeds": (RUN_SEED,),
                                        "contract": reference.contract.model_copy(update={key: metadata[key] for key in
                                            ("policy_id", "checkpoint_id", "checkpoint_sha256", "preprocessing_sha256")})})
    args.out.mkdir(parents=True)
    write_json(args.out / "plan.json", {"task": task, "seeds": seeds, "training_seeds": training["training_episode_seeds"],
                                      "training_manifest_sha256": file_digest(args.training),
                                      "training_hdf5_sha256": file_digest(args.training.parent / f"{task}.hdf5"),
                                      "policy": metadata, "restoration": policy.state_restore_capability(),
                                      "stressor": track.stressor_config, "packages": package_versions(),
                                      "git": git_info(Path.cwd())})
    for name in ("clean", "shifted", "early_stop"):
        print(f"{task}: {name}", flush=True)
        _run_lane(args.out, name, policy, suite, track, shifted=name == "shifted", early_stop=2 if name == "early_stop" else None)
    audit(args.out)


def audit(root):
    plan = json.loads((root / "plan.json").read_text())
    config = StressorConfig.from_dict(plan["stressor"])
    if (len(config.stressors) != 1 or config.stressors[0].stressor_id != "action_delay"
            or ActionDelayStressor().resolve_parameters(config.stressors[0])["delay_steps"] != DELAY):
        raise ValueError("pilot requires the reference two-step action delay")
    report = {"task": plan["task"], "policy": plan["policy"], "conditions": {}}
    initial = {}
    first_plan = {}
    for name in ("clean", "shifted", "early_stop"):
        lane = root / name
        episodes = [_episode_from_dict(json.loads(line)) for line in (lane / "episodes.jsonl").read_text().splitlines()]
        trace = json.loads((lane / "chunk_trace.json").read_text())
        for suffix, field in (("checkpoint", "checkpoint_sha256"), ("preprocessing", "preprocessing_sha256")):
            identity = lane / f"policy_{suffix}_identity.json"
            if file_digest(identity) != plan["policy"][field]:
                raise ValueError(f"{name} does not bind the expected {suffix} identity")
        sample_count = 2 if name == "early_stop" else EPISODES
        if [episode.seed for episode in episodes] != plan["seeds"][:sample_count]:
            raise ValueError("unexpected logical seeds in the pilot")
        runs = []
        for episode in episodes:
            start = episode.steps[0].observation
            if initial.setdefault(episode.seed, start) != start:
                raise ValueError(f"initial observation differs at seed {episode.seed}")
            sampled = trace[str(episode.seed)]["plans"]["0"]["actions"]
            if first_plan.setdefault(episode.seed, sampled) != sampled:
                raise ValueError(f"reset or sampler output differs at seed {episode.seed}")
            applications = episode.stressor_context.get("applications", [])
            if name == "shifted":
                if (episode.stressor_context.get("condition_id") != config.condition_id or len(applications) != 1
                        or applications[0].get("applied_parameters", {}).get("delay_steps") != DELAY
                        or applications[0].get("status") != "applied"):
                    raise ValueError("episode lacks verified two-step stressor application")
            elif applications:
                raise ValueError("clean episode reports applied stressors")
            if not episode.replay_path or not (lane / episode.replay_path).is_file():
                raise ValueError("episode replay is missing")
            row = verify_episode(episode, trace[str(episode.seed)], DELAY if name == "shifted" else 0)
            row["replay_sha256"] = file_digest(lane / episode.replay_path)
            if name == "early_stop" and (row["steps"], row["chunks"], row["final_chunk_commands"]) != (2, 1, 2):
                raise ValueError("two-step horizon did not discard the remaining planned actions")
            runs.append(row)
        successes = sum(row["success"] for row in runs)
        durations = [duration for row in runs for duration in row["generation_ms"]]
        report["conditions"][name] = {"successes": successes, "success_ci95": _wilson_ci(successes, len(runs)),
                                     "generation_latency_ms_p50_p95_max": np.percentile(durations, [50, 95, 100]).tolist(),
                                     "runtime": json.loads((lane / "runtime.json").read_text()),
                                     "episodes": runs, "trace_sha256": file_digest(lane / "chunk_trace.json")}
    write_json(root / "report.json", report)
    print(f"{plan['task']}: verified three matched starts and the control reset", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    run = modes.add_parser("collect")
    run.add_argument("task", choices=TASK_IDS)
    for name in ("out", "checkpoints", "training", "registry"):
        run.add_argument(f"--{name}", required=True, type=Path)
    modes.add_parser("audit").add_argument("bundle", type=Path)
    args = parser.parse_args()
    if args.mode == "collect":
        collect(args)
    else:
        audit(args.bundle)


if __name__ == "__main__":
    main()
