"""Build pre-onset JSONL examples from recorded policy observations."""

import hashlib
import json
from collections import Counter
from math import isfinite


def _vector(x):
    if isinstance(x, list):
        return bool(x) and all(_vector(v) for v in x)
    return type(x) in (int, bool) or (type(x) is float and isfinite(x))


def export(episodes, stream, *, fields, history, require_full=True, holdout_percent=20):
    if (
        type(history) is not int
        or history < 1
        or type(holdout_percent) is not int
        or not 0 < holdout_percent < 100
        or type(require_full) is not bool
    ):
        raise ValueError("invalid export configuration")
    if isinstance(fields, str):
        raise TypeError("expected observation keys")
    keys = tuple(fields)
    if (
        not keys
        or not all(
            isinstance(k, str)
            and k.strip()
            and k
            not in {
                "action", "info", "reward", "success", "failure_label", "failure_ledger",
                "terminated", "truncated",
            }
            for k in keys
        )
        or len(set(keys)) != len(keys)
    ):
        raise ValueError("invalid observation allowlist")
    counts = Counter()
    seen = set()
    for ep in episodes:
        identity = (ep.task_id, ep.episode_index, ep.seed)
        if identity in seen:
            raise ValueError("duplicate episode")
        seen.add(identity)
        ledger = ep.failure_ledger
        if ledger is None:
            counts["missing_ledger"] += 1
            continue
        if identity != (ledger.task_id, ledger.episode_index, ledger.episode_seed):
            raise ValueError("foreign ledger")
        group = json.dumps([ep.task_id, ep.seed], separators=(",", ":")).encode()
        split = (
            "heldout"
            if int(hashlib.sha256(group).hexdigest(), 16) % 100 < holdout_percent
            else "train"
        )
        windows = []
        exact = []
        for event in ledger.events:
            t = event.onset_step
            if event.temporal_precision != "exact_step":
                counts["imprecise"] += 1
                continue
            if type(t) is not int or not 0 <= t < len(ep.steps):
                raise ValueError("onset outside trace")
            exact.append(event)
        for event in sorted(exact, key=lambda e: e.onset_step):
            t = event.onset_step
            if t == 0 or (require_full and t < history):
                counts["insufficient_history"] += 1
                continue
            start = max(0, t - history)
            if not windows or start >= windows[-1][-1]["step"]:
                windows.append([])
            windows[-1].append(
                {
                    "step": t,
                    "event_id": event.event_id,
                    "category": event.category,
                    "subtype": event.subtype,
                }
            )
        for labels in windows:
            stop = labels[0]["step"]
            start = max(0, stop - history)
            inputs = []
            for step in ep.steps[start:stop]:
                obs = step.to_dict()["observation"]
                if not all(k in obs and _vector(obs[k]) for k in keys):
                    raise ValueError("missing or nonnumeric policy field")
                inputs.append({k: obs[k] for k in keys})
            row = {
                "episode": identity,
                "split": split,
                "start": start,
                "stop_exclusive": stop,
                "inputs": inputs,
                "labels": labels,
            }
            stream.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")
            counts[split] += 1
    return dict(counts)
