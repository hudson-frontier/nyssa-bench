"""Matched four-condition tests for interactions between simulation stressors."""

import json
from copy import deepcopy
from hashlib import sha256
from itertools import combinations, islice
from math import log, sqrt

from nyssa_bench.stress_search import StressObservation, StressProposal


def search(space, baseline, edits, seeds, run, *, max_pairs, confirmation_seeds=()):
    """Change two different stressors at a time. All seeds test the same design."""
    seeds = tuple(seeds)
    confirmation_seeds = tuple(confirmation_seeds)
    _validate_seeds(seeds)
    if confirmation_seeds:
        _validate_seeds(confirmation_seeds)
        if set(confirmation_seeds).intersection(seeds):
            raise ValueError("discovery and confirmation seeds must be disjoint")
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
        group["seeds"] = _test_arms(space, group["variables"], points, seeds, run, trials)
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
        if confirmation_seeds and group["status"] == "repeated":
            discovery_ids = tuple(
                trial["proposal"]["proposal_id"] for trial in trials[-4 * len(seeds):]
            )
            rows = _test_arms(
                space, group["variables"], points, confirmation_seeds, run, trials,
                parent_ids=discovery_ids,
            )
            group["confirmation"] = _confirmation(rows)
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
        **({"confirmation_seeds": list(confirmation_seeds)} if confirmation_seeds else {}),
    }


def _validate_seeds(seeds):
    if (
        len(seeds) < 2
        or any(type(seed) is not int or seed < 0 for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("need at least two distinct seeds")


def _test_arms(space, variables, points, seeds, run, trials, *, parent_ids=()):
    rows = []
    for seed in seeds:
        outcomes = {}
        for arm, point in zip(("base", "left", "right", "joint"), points, strict=True):
            raw = json.dumps(
                [space.sha256, *variables, point, seed, arm],
                sort_keys=True,
                allow_nan=False,
            )
            key = "interaction-" + sha256(raw.encode()).hexdigest()
            proposal = StressProposal(
                key,
                len(trials),
                deepcopy(point),
                seed,
                phase="confirmation" if parent_ids else "discovery",
                parent_proposal_ids=parent_ids,
                acquisition={"arm": arm, "variables": variables.copy()},
            )
            obs = run(deepcopy(proposal))
            if not isinstance(obs, StressObservation) or obs.proposal_id != key:
                raise ValueError("mismatched observation")
            obs = StressObservation.from_dict(deepcopy(obs.to_dict()))
            outcomes[arm] = obs.status
            trials.append({"proposal": proposal.to_dict(), "observation": obs.to_dict()})
        if any(status not in ("success", "policy_failure") for status in outcomes.values()):
            result = "incomplete"
        elif any(outcomes[key] != "success" for key in ("base", "left", "right")):
            result = "control_failed"
        elif outcomes["joint"] == "policy_failure":
            result = "joint_only"
        else:
            result = "no_failure"
        rows.append({"seed": seed, "outcomes": outcomes, "result": result})
    return rows


def _confirmation(rows):
    contrasts = []
    for row in rows:
        if row["result"] == "incomplete":
            continue
        failed = {arm: status == "policy_failure" for arm, status in row["outcomes"].items()}
        contrasts.append(failed["joint"] - failed["left"] - failed["right"] + failed["base"])
    if len(contrasts) != len(rows):
        status, effect, interval = "incomplete", None, None
    else:
        status = "repeated" if all(row["result"] == "joint_only" for row in rows) else "not_repeated"
        effect = sum(contrasts) / len(contrasts)
        # Hoeffding interval for the mean of independent seed contrasts in [-2, 2].
        radius = 4 * sqrt(log(40) / (2 * len(contrasts)))
        interval = [max(-2.0, effect - radius), min(2.0, effect + radius)]
    return {
        "status": status,
        "seeds": rows,
        "complete_pairs": len(contrasts),
        "failure_rate_interaction": effect,
        "failure_rate_interaction_ci95": interval,
    }
