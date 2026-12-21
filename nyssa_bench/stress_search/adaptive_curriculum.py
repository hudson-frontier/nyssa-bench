"""Simulation-only, evidence-gated progression through prespecified stress levels."""

import json
from copy import deepcopy
from hashlib import sha256

from nyssa_bench.metrics.success import _wilson_ci
from nyssa_bench.stress_search import StressObservation, StressProposal


def schedule(space, levels, round_seeds, run, *, mastery=0.8, regression=0.5):
    """Evaluate the frontier and every easier level on each fresh seed batch."""
    if (
        any(type(x) not in (int, float) for x in (regression, mastery))
        or not 0 < regression < mastery < 1
    ):
        raise ValueError("expected 0 < regression < mastery < 1")
    points = [space.validate_point(deepcopy(x)) for x in levels]
    axes = [v.variable_id for v in space.variables if v.field == "severity"]
    if not points:
        raise ValueError("missing levels")
    for i, point in enumerate(points):
        space.stressor_specs(point, seed=0)
        if i:
            prev = points[i - 1]
            if point == prev or any(
                point[k] < prev[k] if k in axes else point[k] != prev[k] for k in point
            ):
                raise ValueError("increase severity only, holding parameters fixed")
    rounds = [list(batch) for batch in round_seeds]
    seen = set()
    if not rounds:
        raise ValueError("missing round schedule")
    for batch in rounds:
        if (
            not batch
            or any(type(s) is not int or s < 0 or s in seen for s in batch)
            or len(set(batch)) != len(batch)
        ):
            raise ValueError("invalid or reused seed")
        seen.update(batch)
    current = 0
    log = []
    trials = []
    for index, batch in enumerate(rounds):
        probes = []
        for level in range(current + 1):
            success = valid = 0
            for seed in batch:
                point = points[level]
                identity = json.dumps(
                    [space.sha256, point, index, level, seed],
                    sort_keys=True,
                    allow_nan=False,
                )
                key = "curriculum-" + sha256(identity.encode()).hexdigest()
                p = StressProposal(
                    key,
                    len(trials),
                    deepcopy(point),
                    seed,
                    acquisition={"round": index, "level": level},
                )
                obs = run(deepcopy(p))
                if not isinstance(obs, StressObservation) or obs.proposal_id != key:
                    raise ValueError("unmatched observation")
                obs = StressObservation.from_dict(deepcopy(obs.to_dict()))
                trials.append(
                    {"proposal": p.to_dict(), "observation": obs.to_dict()}
                )
                valid += int(obs.status in ("success", "policy_failure"))
                success += int(obs.status == "success")
            probes.append(
                {
                    "level": level,
                    "valid": valid,
                    "successes": success,
                    "excluded": len(batch) - valid,
                    "ci95": _wilson_ci(success, valid) if valid else None,
                }
            )
        next_level = current
        if any(p["excluded"] for p in probes):
            decision = "incomplete"
        else:
            lost = [p["level"] for p in probes if p["ci95"][1] < regression]
            if lost:
                next_level = min(lost[0], max(0, current - 1))
                decision = "rollback" if next_level < current else "floor"
            elif all(p["ci95"][0] >= mastery for p in probes):
                next_level = min(current + 1, len(points) - 1)
                decision = "advance" if next_level > current else "mastered"
            else:
                decision = "hold"
        log.append(
            {
                "round": index,
                "level": current,
                "seeds": batch,
                "probes": probes,
                "decision": decision,
                "next_level": next_level,
            }
        )
        current = next_level
    return {
        "format": "nyssa-curriculum-v1",
        "space_sha256": space.sha256,
        "levels": points,
        "mastery": mastery,
        "regression": regression,
        "history": log,
        "next_level": current,
        "trials": trials,
    }
