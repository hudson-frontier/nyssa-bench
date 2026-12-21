"""Bind recorded commands to verified local Diffusion Policy checkpoints."""

import json
from pathlib import Path

import numpy as np

from nyssa_bench.baselines.features import flatten_observation
from nyssa_bench.baselines.lerobot_diffusion import (
    ACTION_SIZE,
    EXECUTION,
    FEATURES,
    HISTORY,
    PREDICTION,
    TASK_IDS,
    load_maniskill_diffusion,
)
from nyssa_bench.policies.identity import file_digest


def audit_commands(steps, trace):
    n = len(steps)
    plans = trace["plans"]
    times = trace["executed_ns"]
    if (
        not n
        or set(plans) != {str(i) for i in range(0, n, EXECUTION)}
        or set(times) != {str(i) for i in range(n)}
    ):
        raise ValueError("incomplete trace")
    ages = []
    previous = 0
    for i, step in enumerate(steps):
        offset = i % EXECUTION
        start = i - offset
        plan = plans[str(start)]
        now = times[str(i)]
        if type(now) is not int or now < previous:
            raise ValueError("nonmonotonic execution")
        if offset == 0:
            t0, t1 = plan["started_ns"], plan["generated_ns"]
            if (
                type(t0) is not int
                or type(t1) is not int
                or not previous <= t0 <= t1 <= now
            ):
                raise ValueError("invalid generation clock")
            chunk = np.asarray(plan["actions"])
            if (
                chunk.shape != (PREDICTION, ACTION_SIZE)
                or chunk.dtype.kind not in "iuf"
                or not np.isfinite(chunk).all()
                or (chunk > 1).any()
                or (chunk < -1).any()
            ):
                raise ValueError("invalid plan")
            history = np.stack(
                [
                    flatten_observation(steps[max(0, i - j)]["observation"], FEATURES)
                    for j in reversed(range(HISTORY))
                ]
            ).astype(np.float32)
            if not np.isfinite(history).all() or not np.array_equal(
                history, np.asarray(plan["history"], dtype=np.float32)
            ):
                raise ValueError("incorrect history")
        info = step["info"]
        if (
            info["proposed_action_timestamp"] != start
            or info["proposed_action_age_steps"] != offset
            or info.get("policy_action_chunk_size") != (EXECUTION if offset == 0 else 0)
            or not np.array_equal(
                info["action_before_stressors"], chunk[HISTORY - 1 + offset]
            )
        ):
            raise ValueError("command mismatch")
        if i < n - 1 and (step["terminated"] or step["truncated"]):
            raise ValueError("step after termination")
        ages.append(now - plan["generated_ns"])
        previous = now
    return {"steps": n, "discarded": (-n) % EXECUTION, "age_ns": ages}


def audit_bundle(root, task_id):
    root = Path(root)
    if task_id not in TASK_IDS:
        raise ValueError("unsupported task")
    files = {
        k: file_digest(root / task_id / k)
        for k in ("config.json", "model.safetensors", "training.json")
    }
    if (
        files
        != json.loads((root / "parity.json").read_text())["models"][task_id]["sha256"]
    ):
        raise ValueError("checkpoint mismatch")
    result = {}
    bundle = root / ("closed-loop-" + task_id)
    plan = json.loads((bundle / "plan.json").read_text(encoding="utf-8"))
    if plan["task"] != task_id:
        raise ValueError("bundle task mismatch")
    for name in ("clean", "shifted", "early_stop"):
        lane = bundle / name
        checkpoint = lane / "policy_checkpoint_identity.json"
        if json.loads(checkpoint.read_text(encoding="utf-8")) != {
            "task": task_id,
            "files": files,
        } or file_digest(checkpoint) != plan["policy"]["checkpoint_sha256"]:
            raise ValueError("unbound lane")
        if file_digest(lane / "policy_preprocessing_identity.json") != plan["policy"]["preprocessing_sha256"]:
            raise ValueError("unbound lane preprocessing")
        traces = json.loads((lane / "chunk_trace.json").read_text())
        rows = {}
        for line in (lane / "episodes.jsonl").read_text().splitlines():
            episode = json.loads(line)
            seed = str(episode["seed"])
            if seed in rows or episode["task_id"] != task_id:
                raise ValueError("invalid episode identity")
            rows[seed] = audit_commands(episode["steps"], traces[seed])
        if not rows or rows.keys() != traces.keys():
            raise ValueError("unmatched traces")
        result[name] = rows
    return result


def load_audited(root, task_id):
    audit_bundle(root, task_id)
    return load_maniskill_diffusion(Path(root), task_id)
