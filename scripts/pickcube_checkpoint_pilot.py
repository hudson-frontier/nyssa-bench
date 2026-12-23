"""Collect and audit a development-only, matched PickCube checkpoint comparison."""

from __future__ import annotations

import argparse
import html
import json
import math
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np

from nyssa_bench.core.suite import Suite
from nyssa_bench.core.episode import EpisodeResult
from nyssa_bench.policies.identity import artifact_bytes, file_digest
from nyssa_bench.policies.robomimic_adapter import TaskRoboMimicPolicy
from nyssa_bench.policy_tracks.artifacts import load_policy_track_registry
from nyssa_bench.policy_tracks.binding import find_track, track_context
from nyssa_bench.regression.evidence import (
    benchmark_validity_available,
    fingerprint_run,
    load_run_evidence,
    native_failure_ledger_available,
    replay_evidence_available,
    run_validity_available,
)
from nyssa_bench.regression.protocol import PolicyCheckpointIdentity, RunArtifactReference
from nyssa_bench.runner import PolicyRunner, _episode_seed


TASK = "maniskill_pick_cube"
SUITE = "nyssa_reference_manipulation_v0_1"
ROLES = ("baseline", "candidate")
CONDITIONS = ("clean", "shifted")
CONTROL_RUN = "identical-clean-control"
RUN_SEED = 512
EPISODES = 10
MAX_STEPS = 80
REPLAY_FPS = 20
ACTION_TOLERANCE = 1e-6
NON_INFERIORITY_MARGIN = 0.10
MAXIMUM_CI_WIDTH = 0.20


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def stage_policy(source: Path, checkpoint: Path, target: Path) -> TaskRoboMimicPolicy:
    target.mkdir()
    copied = target / f"{TASK}.pth"
    shutil.copyfile(checkpoint, copied)
    manifest = json.loads((source / "task_robomimic_manifest.json").read_text(encoding="utf-8"))
    write_json(target / "task_robomimic_manifest.json", {"tasks": {TASK: manifest["tasks"][TASK]}})
    return TaskRoboMimicPolicy(checkpoint_dir=target)


def collect(args: argparse.Namespace) -> None:
    from nyssa_bench.utils.reproducibility import git_info, package_versions

    root = args.out.resolve()
    root.mkdir(parents=True)
    source = args.training.resolve()
    suite = Suite.load(SUITE).filter_tasks([TASK])
    reference = find_track(load_policy_track_registry(args.registry), "robomimic_bc")
    policy_info = {}
    tracks = {}
    for role in ROLES:
        checkpoint = getattr(args, role).resolve()
        directory = root / "inputs" / role
        directory.parent.mkdir(exist_ok=True)
        policy = stage_policy(source, checkpoint, directory)
        policy.prepare_identity(suite.tasks)
        metadata = policy.metadata()
        checkpoint_digest = file_digest(directory / f"{TASK}.pth")
        policy_info[role] = {
            "weights_sha256": checkpoint_digest,
            **{key: metadata[key] for key in ("checkpoint_id", "checkpoint_sha256", "preprocessing_sha256")},
        }
        if file_digest(checkpoint) != checkpoint_digest:
            raise ValueError(f"{role} checkpoint changed during staging")
        tracks[role] = reference.model_copy(update={
            "track_id": "pickcube-development-pilot", "evaluation_task_ids": (TASK,),
            "evaluation_split_id": "pickcube-development-seed-block-512",
            "evaluation_seeds": (RUN_SEED,),
            "evaluation_split_sha256": _split_digest(),
            "contract": reference.contract.model_copy(update={
                key: metadata[key] for key in ("checkpoint_id", "checkpoint_sha256", "preprocessing_sha256")
            }),
        })
    if policy_info["baseline"]["weights_sha256"] == policy_info["candidate"]["weights_sha256"]:
        raise ValueError("the learned checkpoint comparison requires distinct weights")
    inputs = [source / "task_robomimic_manifest.json", source / f"{TASK}.hdf5", source / "configs" / f"{TASK}_bc.json"]
    train_manifest = json.loads(inputs[0].read_text(encoding="utf-8"))
    train_seeds = train_manifest["tasks"][TASK]["training_episode_seeds"]
    if not train_seeds:
        raise ValueError("the training manifest must identify the demonstration seeds")
    from nyssa_bench.engines.maniskill_seeds import validate_maniskill_seed_schedule

    development_seeds = [_episode_seed(RUN_SEED, i) for i in range(EPISODES)]
    validate_maniskill_seed_schedule(development_seeds, training_episode_seeds=train_seeds)
    for path in inputs:
        shutil.copyfile(path, root / "inputs" / path.name)
    plan = {
        "format": "nyssa-pickcube-development-plan-v1",
        "prespecified_at": datetime.now(timezone.utc).isoformat(),
        "task": TASK, "run_seed": RUN_SEED, "episode_seeds": development_seeds,
        "horizon_steps": MAX_STEPS, "video_fps": REPLAY_FPS,
        "success_measure": "final_step", "action_tolerance": ACTION_TOLERANCE,
        "non_inferiority_margin": NON_INFERIORITY_MARGIN, "maximum_ci_width": MAXIMUM_CI_WIDTH,
        "stressor_config": reference.stressor_config,
        "policies": policy_info, "development_split_sha256": _split_digest(),
        "training_episode_seeds": train_seeds,
        "training_inputs_sha256": {path.name: file_digest(root / "inputs" / path.name) for path in inputs},
        "git": git_info(Path(__file__).resolve().parents[1]), "packages": package_versions(),
    }
    write_json(root / "plan.json", plan)
    timings = {}
    for condition in CONDITIONS:
        for role in ROLES:
            print(f"Collecting {role} {condition}", flush=True)
            track = tracks[role]
            name = f"{role}-{condition}"
            policy = TaskRoboMimicPolicy(checkpoint_dir=root / "inputs" / role)
            runner = PolicyRunner(
                policy=policy, engine="maniskill", episodes=EPISODES, seed=RUN_SEED, max_steps=MAX_STEPS,
                out=root / name, capture_replay=True, track_context=track_context(track, diagnostic=True),
                stressor_config=track.stressor_config if condition == "shifted" else None,
            )
            start = time.perf_counter()
            runner.evaluate(suite)
            fingerprint = fingerprint_run(root / name, relative_to=root)
            write_json(root / f"{name}.json", fingerprint)
            timings[name] = {
                "seconds": time.perf_counter() - start,
                "episodes": len(runner.episode_results),
                "process_peak_rss_bytes": _process_peak_rss(),
            }
            write_json(root / "timings.json", timings)
            print(f"{name}: {len(runner.episode_results)} episodes in {timings[name]['seconds']:.1f} s", flush=True)


class _ZeroActionControl(TaskRoboMimicPolicy):
    """Retain the loaded policy identity and explicitly override its actions."""

    def act(self, observation: dict[str, Any]) -> np.ndarray:
        proposed = super().act(observation)
        return np.zeros_like(proposed)

    def metadata(self) -> dict[str, Any]:
        return {**super().metadata(), "diagnostic_action_override": "zeros"}


def collect_controls(root: Path, registry: Path) -> None:
    plan = read_json(root / "plan.json")
    suite = Suite.load(SUITE).filter_tasks([TASK])
    track = find_track(load_policy_track_registry(registry), "robomimic_bc")
    track = track.model_copy(update={
        "track_id": "pickcube-development-pilot", "evaluation_task_ids": (TASK,),
        "evaluation_split_id": "pickcube-development-seed-block-512", "evaluation_seeds": (RUN_SEED,),
        "evaluation_split_sha256": _split_digest(),
        "contract": track.contract.model_copy(update={
            key: plan["policies"]["baseline"][key]
            for key in ("checkpoint_id", "checkpoint_sha256", "preprocessing_sha256")
        }),
    })
    for name, policy_type in ((CONTROL_RUN, TaskRoboMimicPolicy), ("zero-action-control", _ZeroActionControl)):
        out = root / name
        if out.exists():
            raise ValueError(f"control output already exists: {out}")
        runner = PolicyRunner(
            policy=policy_type(checkpoint_dir=root / "inputs" / "baseline"),
            engine="maniskill", episodes=1, seed=RUN_SEED, max_steps=MAX_STEPS,
            out=out, capture_replay=True, track_context=track_context(track, diagnostic=True),
        )
        runner.evaluate(suite)
        write_json(root / f"{name}.json", fingerprint_run(out, relative_to=root))
        print(f"Recorded {name}", flush=True)


def audit(root: Path, *, replay_digests: dict[str, str] | None = None) -> dict[str, Any]:
    from nyssa_bench.engines.maniskill_seeds import maniskill_simulator_seed, validate_maniskill_seed_schedule
    from nyssa_bench.stressors.evidence import validate_applied_shift
    from nyssa_bench.reports.comparison import comparison_contract_hash, load_comparison_contract
    from nyssa_bench.stressors import StressorConfig

    plan = read_json(root / "plan.json")
    seeds = [_episode_seed(RUN_SEED, i) for i in range(EPISODES)]
    if plan.get("format") != "nyssa-pickcube-development-plan-v1" or plan["episode_seeds"] != seeds:
        raise ValueError("pilot plan does not name the expected ten development starts")
    if plan["horizon_steps"] != MAX_STEPS or plan["development_split_sha256"] != _split_digest():
        raise ValueError("pilot plan horizon or split identity differs")
    if (plan["action_tolerance"], plan["non_inferiority_margin"], plan["maximum_ci_width"]) != (
        ACTION_TOLERANCE, NON_INFERIORITY_MARGIN, MAXIMUM_CI_WIDTH,
    ):
        raise ValueError("pilot plan decision rules differ from the fixed development protocol")
    required_inputs = {"task_robomimic_manifest.json", f"{TASK}.hdf5", f"{TASK}_bc.json"}
    if set(plan["training_inputs_sha256"]) != required_inputs:
        raise ValueError("the pilot plan must pin the dataset, configuration and training manifest")
    for filename, digest in plan["training_inputs_sha256"].items():
        if file_digest(root / "inputs" / filename) != digest:
            raise ValueError(f"training input hash mismatch for {filename}")
    training = read_json(root / "inputs" / "task_robomimic_manifest.json")
    training_seeds = training["tasks"][TASK]["training_episode_seeds"]
    if not training_seeds or training_seeds != plan["training_episode_seeds"]:
        raise ValueError("training seeds do not match the pinned training manifest")
    validate_maniskill_seed_schedule(seeds, training_episode_seeds=training_seeds)
    config = StressorConfig.from_dict(plan["stressor_config"])
    from nyssa_bench.stressors.builtin import ActionDelayStressor

    if len(config.stressors) != 1 or config.stressors[0].stressor_id != "action_delay":
        raise ValueError("the PickCube pilot requires exactly one action-delay stressor")
    delay = ActionDelayStressor().resolve_parameters(config.stressors[0])["delay_steps"]
    if delay != 2:
        raise ValueError("the PickCube pilot requires a two-step action delay")
    expected = {(TASK, seed, index) for index, seed in enumerate(seeds)}
    conditions = {}
    for condition in CONDITIONS:
        runs, contract_hashes = {}, set()
        for role in ROLES:
            name = f"{role}-{condition}"
            artifact = read_json(root / f"{name}.json")
            if artifact.get("format") != "nyssa-regression-run-fingerprint-v1":
                raise ValueError(f"unexpected fingerprint format for {name}")
            identity = PolicyCheckpointIdentity.from_dict(artifact["policy_identity"])
            pin = plan["policies"][role]
            weight = root / "inputs" / role / f"{TASK}.pth"
            if identity.policy_name != "robomimic_bc" or any(
                getattr(identity, key) != pin[key]
                for key in ("checkpoint_id", "checkpoint_sha256", "preprocessing_sha256")
            ) or file_digest(weight) != pin["weights_sha256"]:
                raise ValueError(f"checkpoint or preprocessing identity differs for {name}")
            reference = RunArtifactReference.from_dict(artifact["run_reference"])
            if reference.run_dir != name or reference.artifact_binding != "pinned":
                raise ValueError(f"nonportable or unpinned run reference for {name}")
            run = load_run_evidence(reference, identity, spec_root=root)
            files = run.metadata.get("policy_identity_artifacts") or {}
            weights = read_json(run.root / files["checkpoint_sha256"])
            if weights.get("tasks") != {TASK: {"sha256": pin["weights_sha256"]}}:
                raise ValueError(f"loaded checkpoint digest does not match the planned weight file for {name}")
            scope = run.metadata.get("policy_track") or {}
            if (scope.get("diagnostic") is not True or scope.get("split_sha256") != _split_digest()
                or run.metadata.get("engine_name") != "maniskill"
                or run.metadata.get("seed") != RUN_SEED or run.summary.get("public_claim") is not False):
                raise ValueError(f"invalid diagnostic scope for {name}")
            if datetime.fromisoformat(run.metadata["started_at"]) < datetime.fromisoformat(plan["prespecified_at"]):
                raise ValueError(f"{name} started before prespecification")
            keys = {(ep.task_id, ep.seed, ep.episode_index) for ep in run.episodes}
            if keys != expected or len(run.episodes) != len(expected):
                raise ValueError(f"{name} has missing, duplicate, or unexpected pairs")
            for ep in run.episodes:
                if ep.simulator_seed != maniskill_simulator_seed(ep.seed) or not ep.steps:
                    raise ValueError(f"{name} lacks a valid simulator start or action trace")
                configuration = ep.simulator_configuration or {}
                if configuration.get("robot_uid") != "panda" or configuration.get("controller") != "pd_ee_delta_pose":
                    raise ValueError(f"{name} does not use the planned PickCube robot and controller")
                if not replay_evidence_available(run, ep) or not native_failure_ledger_available(ep):
                    raise ValueError(f"{name} lacks pinned replay or failure evidence")
                if replay_digests is not None:
                    replay_key = Path(ep.replay_path).as_posix()
                    replay_digests[f"{name}/{replay_key}"] = run.artifacts_sha256[replay_key]
                if len(ep.steps) > MAX_STEPS or ep.success != bool(ep.steps[-1].info.get("success")):
                    raise ValueError(f"{name} has an invalid horizon or final success outcome")
            if condition == "shifted":
                if run.metadata.get("stressor_config") != config.to_dict():
                    raise ValueError(f"{name} uses a different shift configuration")
                validate_applied_shift(run.episodes, config)
            elif run.metadata.get("stressor_config") or any(ep.stressor_context.get("applications") for ep in run.episodes):
                raise ValueError(f"{name} is not clean")
            contract_hash = comparison_contract_hash(load_comparison_contract(run.root))
            if artifact["comparison_contract_sha256"] != contract_hash:
                raise ValueError(f"{name} comparison contract hash differs from its fingerprint")
            contract_hashes.add(contract_hash)
            runs[role] = run
        if len(contract_hashes) != 1:
            raise ValueError(f"{condition} checkpoints disagree on comparison contracts")
        conditions[condition] = runs

    initial = {}
    simulator_configurations = {}
    report = {"format": "nyssa-pickcube-development-report-v1", "release_ready": False,
              "plan_sha256": file_digest(root / "plan.json"), "conditions": {}}
    for condition, runs in conditions.items():
        pairs = []
        ordered = [sorted(runs[role].episodes, key=lambda ep: ep.episode_index) for role in ROLES]
        for baseline, candidate in zip(*ordered, strict=True):
            for ep in (baseline, candidate):
                # No observation-side shift in this pilot. Action delay must
                # leave the first observed simulator state unchanged.
                previous = initial.setdefault(ep.seed, ep.steps[0].observation)
                if previous != ep.steps[0].observation:
                    raise ValueError(f"initial observation differs at logical seed {ep.seed}")
                if simulator_configurations.setdefault(ep.seed, ep.simulator_configuration) != ep.simulator_configuration:
                    raise ValueError(f"live simulator configuration differs at logical seed {ep.seed}")
            pairs.append(describe_pair(condition, baseline, candidate, plan["action_tolerance"],
                                       delay_steps=delay if condition == "shifted" else 0))
        report["conditions"][condition] = {
            **summarize_pairs(pairs, margin=plan["non_inferiority_margin"], max_width=plan["maximum_ci_width"]),
            "pairs": pairs,
            "evidence_gates": {
                role: {"run_validity": run_validity_available(run),
                       "benchmark_validity": benchmark_validity_available(run)}
                for role, run in runs.items()
            },
        }
    report["control_checks"] = _control_checks(root, conditions["clean"]["baseline"].episodes, plan)
    report["measurements"] = _measurements(root)
    report["matched_pairs"] = sum(len(group["pairs"]) for group in report["conditions"].values())
    verdicts = {group["decision"] for group in report["conditions"].values()}
    controls_ready = all(report["control_checks"][name]["status"] == "verified"
                         for name in (CONTROL_RUN, "zero-action-control"))
    if "fail" in verdicts:
        report["decision"] = "fail"
    elif "inconclusive" in verdicts or not controls_ready:
        report["decision"] = "inconclusive"
    else:
        report["decision"] = "diagnostic_pass"
    return report


def describe_pair(
    condition: str, baseline: EpisodeResult, candidate: EpisodeResult, tolerance: float, *, delay_steps: int = 0,
) -> dict[str, Any]:
    divergence = None
    for index, (left, right) in enumerate(zip(baseline.steps, candidate.steps)):
        left_action, right_action = np.asarray(left.action), np.asarray(right.action)
        if left_action.shape != right_action.shape:
            raise ValueError("paired action vectors have incompatible shapes")
        if not np.allclose(left_action, right_action, atol=tolerance, rtol=0):
            divergence = index
            break
    if divergence is None and len(baseline.steps) != len(candidate.steps):
        divergence = min(len(baseline.steps), len(candidate.steps))
    first_events = [event.onset_step for ep in (baseline, candidate)
                    for event in (ep.failure_ledger.events if ep.failure_ledger else ())]
    cues = [step for step in (divergence, min(first_events, default=None)) if step is not None]
    cue = min(cues, default=0)
    return {
        "case_id": f"{condition}:{baseline.task_id}:{baseline.seed}:{baseline.episode_index}",
        "baseline_success": baseline.success, "candidate_success": candidate.success,
        "first_executed_action_difference": divergence, "first_failure_event": min(first_events, default=None),
        "cue_step": cue,
        **{role: _case_evidence(condition, role, ep, cue, delay_steps)
           for role, ep in zip(ROLES, (baseline, candidate), strict=True)},
    }


def _case_evidence(condition: str, role: str, episode: EpisodeResult, cue: int, delay_steps: int) -> dict[str, Any]:
    step = episode.steps[min(cue, len(episode.steps) - 1)]
    observed_index = min(cue, len(episode.steps) - 1)
    source_index = observed_index - delay_steps
    generated = episode.steps[source_index].info.get("proposed_action_timestamp") if source_index >= 0 else None
    return {
        "replay": f"{role}-{condition}/{episode.replay_path}", "steps": len(episode.steps),
        "observed_step": observed_index, "proposed_action": step.info.get("proposed_action"),
        "executed_action": step.action,
        "executed_action_age_steps": observed_index - generated if isinstance(generated, int) else None,
        "events_at_cue": [event.to_dict() for event in (episode.failure_ledger.events if episode.failure_ledger else ())
                          if event.onset_step <= observed_index <= (event.end_step if event.end_step is not None else event.onset_step)],
    }


def summarize_pairs(pairs: list[dict[str, Any]], *, margin: float, max_width: float) -> dict[str, Any]:
    if len(pairs) != EPISODES:
        raise ValueError("a complete condition requires exactly ten paired starts")
    counts = dict.fromkeys(("both_success", "both_failure", "baseline_only", "candidate_only"), 0)
    table = {(True, True): "both_success", (False, False): "both_failure",
             (True, False): "baseline_only", (False, True): "candidate_only"}
    for row in pairs:
        counts[table[row["baseline_success"], row["candidate_success"]]] += 1
    # Two Bonferroni-adjusted Wilson intervals for the discordant proportions.
    # This avoids a zero-width bootstrap interval when neither checkpoint wins.
    lower_wins, upper_wins = _wilson(counts["candidate_only"], len(pairs))
    lower_losses, upper_losses = _wilson(counts["baseline_only"], len(pairs))
    low, high = lower_wins - upper_losses, upper_wins - lower_losses
    decision = "fail" if high < -margin else "diagnostic_pass" if low >= -margin and high - low <= max_width else "inconclusive"
    return {"outcome_counts": counts, "missing_pairs": 0,
            "paired_success_difference": (counts["candidate_only"] - counts["baseline_only"]) / len(pairs),
            "ci95": [low, high], "method": "Bonferroni-adjusted Wilson discordance intervals",
            "decision": decision}


def _wilson(successes: int, total: int) -> tuple[float, float]:
    z = 2.2414027276
    p = successes / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half_width = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denom
    return max(0.0, center - half_width), min(1.0, center + half_width)


def _control_checks(root: Path, episodes: tuple[EpisodeResult, ...], plan: dict[str, Any]) -> dict[str, Any]:
    baseline = min(episodes, key=lambda ep: ep.episode_index)
    identical = summarize_pairs([
        {"baseline_success": ep.success, "candidate_success": ep.success} for ep in episodes
    ], margin=plan["non_inferiority_margin"], max_width=plan["maximum_ci_width"])
    regressed = summarize_pairs([{"baseline_success": True, "candidate_success": False}] * EPISODES,
                               margin=plan["non_inferiority_margin"], max_width=plan["maximum_ci_width"])
    if regressed["decision"] != "fail":
        raise ValueError("comparison control failed")
    checks = {"identical_outcomes": identical, "synthetic_regression": regressed}
    for name in (CONTROL_RUN, "zero-action-control"):
        path = root / f"{name}.json"
        if not path.is_file():
            checks[name] = {"status": "missing"}
            continue
        payload = read_json(path)
        identity = PolicyCheckpointIdentity.from_dict(payload["policy_identity"])
        reference = RunArtifactReference.from_dict(payload["run_reference"])
        if reference.run_dir != name or reference.artifact_binding != "pinned" or any(
            getattr(identity, key) != plan["policies"]["baseline"][key]
            for key in ("checkpoint_id", "checkpoint_sha256", "preprocessing_sha256")
        ):
            raise ValueError(f"wrong pinned identity for {name}")
        run = load_run_evidence(reference, identity, spec_root=root)
        (ep,) = run.episodes
        override = run.metadata["policy_metadata"].get("diagnostic_action_override")
        expected_override = "zeros" if name == "zero-action-control" else None
        if override != expected_override or run.summary.get("public_claim") is not False:
            raise ValueError(f"invalid diagnostic control metadata for {name}")
        if (ep.task_id, ep.seed, ep.episode_index) != (baseline.task_id, baseline.seed, baseline.episode_index):
            raise ValueError(f"unmatched start for {name}")
        if ep.steps[0].observation != baseline.steps[0].observation or not replay_evidence_available(run, ep):
            raise ValueError(f"{name} requires a matched initial observation and pinned replay")
        pair = describe_pair("clean", baseline, ep, plan["action_tolerance"])
        pair["candidate"]["replay"] = f"{name}/{ep.replay_path}"
        if name == CONTROL_RUN and (pair["first_executed_action_difference"] is not None or ep.success != baseline.success):
            raise ValueError("independently rerun identical checkpoint did not reproduce its trace")
        if name == "zero-action-control" and any(np.any(step.action) for step in ep.steps):
            raise ValueError("zero-action control executed a nonzero command")
        checks[name] = {"status": "verified", **pair}
    return checks


def _measurements(root: Path) -> dict[str, Any]:
    import yaml

    timing_path = root / "timings.json"
    timings = read_json(timing_path) if timing_path.is_file() else {}
    for condition in CONDITIONS:
        for role in ROLES:
            name = f"{role}-{condition}"
            pack = root / name
            row = timings.setdefault(name, {})
            metadata = yaml.safe_load((pack / "run.yaml").read_text(encoding="utf-8"))
            row["run_wall_seconds"] = metadata["wall_time_seconds"]
            row["bytes_per_episode"] = sum(
                path.stat().st_size for path in pack.rglob("*") if path.is_file()
            ) / EPISODES
    return timings


def _process_peak_rss() -> int | None:
    import sys

    if sys.platform != "linux":
        return None
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def render_report(report: dict[str, Any]) -> str:
    sections = []
    for condition, group in report["conditions"].items():
        cases = []
        for pair in group["pairs"]:
            videos = "".join(
                f'<figure><figcaption>{role}</figcaption><video controls preload="none" width="320" '
                f'src="{quote(pair[role]["replay"], safe="/")}#t={(pair[role]["observed_step"] + 1) / REPLAY_FPS:.3f}"></video></figure>'
                for role in ROLES
            )
            cases.append(f"<details><summary>{html.escape(pair['case_id'])}</summary>{videos}"
                         f"<pre>{html.escape(json.dumps(pair, indent=2))}</pre></details>")
        low, high = group["ci95"]
        gates = html.escape(json.dumps(group["evidence_gates"], indent=2))
        sections.append(
            f"<h2>{condition}</h2><p>{group['decision']}. Paired success difference "
            f"{group['paired_success_difference']:+.1%} (95% interval {low:+.1%} to {high:+.1%}).</p>"
            f"<pre>{html.escape(json.dumps(group['outcome_counts']))}</pre>"
            f"<details><summary>Validity gates</summary><pre>{gates}</pre></details>{''.join(cases)}"
        )
    return ("<!doctype html><html lang='en'><meta charset='utf-8'><title>PickCube checkpoint pilot</title>"
            "<h1>PickCube checkpoint development comparison</h1>"
            f"<p>Decision: {report['decision']}. Development evidence only.</p>{''.join(sections)}</html>\n")


def _split_digest() -> str:
    from hashlib import sha256

    return sha256(artifact_bytes({"task": TASK, "run_seed": RUN_SEED, "episodes": EPISODES})).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    run = modes.add_parser("collect")
    for option in ("training", "registry", "baseline", "candidate", "out"):
        run.add_argument(f"--{option}", required=True, type=Path)
    verify = modes.add_parser("audit")
    verify.add_argument("bundle", type=Path)
    controls = modes.add_parser("controls")
    controls.add_argument("bundle", type=Path)
    controls.add_argument("--registry", required=True, type=Path)
    args = parser.parse_args()
    if args.mode == "collect":
        collect(args)
    elif args.mode == "controls":
        collect_controls(args.bundle.resolve(), args.registry)
    else:
        try:
            report = audit(args.bundle.resolve())
        except (ValueError, OSError, TypeError, KeyError) as exc:
            parser.exit(3, f"invalid pilot bundle: {exc}\n")
        write_json(args.bundle / "report.json", report)
        (args.bundle / "report.html").write_text(render_report(report), encoding="utf-8")
        print(f"{report['decision']}: {report['matched_pairs']} matched checkpoint comparisons")
        return {"diagnostic_pass": 0, "fail": 1, "inconclusive": 2}[report["decision"]]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
