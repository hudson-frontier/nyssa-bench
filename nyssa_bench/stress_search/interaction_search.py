"""Matched four-condition tests for interactions between simulation stressors."""

import json
from copy import deepcopy
from hashlib import sha256
from itertools import combinations, islice

from nyssa_bench.stress_search import StressObservation, StressProposal


def search(space, baseline, edits, seeds, run, *, max_pairs):
    """Change two different stressors at a time. All seeds test the same design."""
    seeds = tuple(seeds)
    if (
        len(seeds) < 2
        or any(type(s) is not int or s < 0 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("need at least two distinct seeds")
    if type(max_pairs) is not int or max_pairs < 1:
        raise ValueError("invalid pair budget")
    base = space.validate_point(deepcopy(baseline))
    changes = deepcopy(edits)
    owners = {v.variable_id: v.stressor_id for v in space.variables}
    if (
        len(changes) < 2
        or not set(changes) <= owners.keys()
        or any(base[k] == v for k, v in changes.items())
    ):
        raise ValueError("expected distinct changes to known variables")
    groups = []
    trials = []
    for a, b in islice(combinations(sorted(changes), 2), max_pairs):
        group = {"variables": [a, b], "seeds": []}
        groups.append(group)
        if owners[a] == owners[b]:
            group["status"] = "same_stressor"
            continue
        try:
            points = [
                space.validate_point({**base, **{k: changes[k] for k in axes}})
                for axes in ((), (a,), (b,), (a, b))
            ]
            if points[1] == base or points[2] == base:
                raise ValueError("ineffective edit")
            for point in points:
                space.stressor_specs(point, seed=seeds[0])
        except ValueError as exc:
            group.update(status="infeasible", reason=str(exc))
            continue
        for seed in seeds:
            outcomes = {}
            for arm, point in zip(
                ("base", "left", "right", "joint"), points, strict=True
            ):
                raw = json.dumps(
                    [space.sha256, a, b, point, seed, arm],
                    sort_keys=True,
                    allow_nan=False,
                )
                key = "interaction-" + sha256(raw.encode()).hexdigest()
                p = StressProposal(
                    key,
                    len(trials),
                    deepcopy(point),
                    seed,
                    acquisition={"arm": arm, "variables": [a, b]},
                )
                obs = run(deepcopy(p))
                if not isinstance(obs, StressObservation) or obs.proposal_id != key:
                    raise ValueError("mismatched observation")
                obs = StressObservation.from_dict(deepcopy(obs.to_dict()))
                outcomes[arm] = obs.status
                trials.append(
                    {"proposal": p.to_dict(), "observation": obs.to_dict()}
                )
            if any(s not in ("success", "policy_failure") for s in outcomes.values()):
                result = "incomplete"
            elif any(outcomes[k] != "success" for k in ("base", "left", "right")):
                result = "control_failed"
            elif outcomes["joint"] == "policy_failure":
                result = "joint_only"
            else:
                result = "no_failure"
            group["seeds"].append(
                {"seed": seed, "outcomes": outcomes, "result": result}
            )
        labels = [r["result"] for r in group["seeds"]]
        hits = labels.count("joint_only")
        group["joint_only_count"] = hits
        group["status"] = (
            "incomplete"
            if "incomplete" in labels
            else "repeated"
            if hits == len(seeds)
            else "mixed"
            if hits
            else "not_observed"
        )
    return {
        "format": "nyssa-interactions-v1",
        "space_sha256": space.sha256,
        "baseline": base,
        "edits": changes,
        "seeds": list(seeds),
        "max_pairs": max_pairs,
        "unexamined": len(changes) * (len(changes) - 1) // 2 - len(groups),
        "groups": groups,
        "trials": trials,
    }
