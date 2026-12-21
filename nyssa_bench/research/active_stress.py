"""Finite-arm stress discovery with a separate, frozen confirmation round."""

from math import log, sqrt

from nyssa_bench.metrics.success import _wilson_ci


def active_search(
    candidates, discovery_seeds, confirmation_seeds, run, *, threshold=0.5
):
    """run(name, seed) returns a StressObservation for an independently applied trial."""
    names = list(candidates)
    seeds = list(discovery_seeds)
    held = list(confirmation_seeds)
    if (
        not names
        or not all(isinstance(n, str) and n.strip() for n in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("unique named candidates required")
    if (
        len(seeds) < len(names)
        or not held
        or any(type(s) is not int or s < 0 for s in seeds + held)
        or len(set(seeds + held)) != len(seeds + held)
    ):
        raise ValueError(
            "require distinct discovery and confirmation seeds and full exploration"
        )
    if type(threshold) not in (float, int) or not 0 < threshold < 1:
        raise ValueError("invalid threshold")
    counts = {k: 0 for k in names}
    failures = counts.copy()
    attempts = counts.copy()
    records = []

    def trial(name, seed, phase):
        result = run(name, seed)
        if result.status not in (
            "success",
            "policy_failure",
            "unsupported",
            "application_error",
            "invalid",
            "censored",
        ):
            raise ValueError("unknown trial outcome")
        records.append(
            {
                "candidate": name,
                "seed": seed,
                "phase": phase,
                "status": result.status,
                "proposal_id": result.proposal_id,
                "reason": result.reason,
            }
        )
        return result.status

    for i, seed in enumerate(seeds):

        def priority(k, i=i):
            # An unevaluable trial spends budget but does not become a policy failure.
            rate = failures[k] / counts[k] if counts[k] else 0.0
            return rate + sqrt(2 * log(i + 1) / attempts[k])

        key = names[i] if i < len(names) else max(names, key=priority)
        status = trial(key, seed, "discovery")
        attempts[key] += 1
        counts[key] += int(status in ("success", "policy_failure"))
        failures[key] += int(status == "policy_failure")
    valid = [k for k in names if counts[k]]
    winner = (
        max(valid, key=lambda k: (failures[k] / counts[k], counts[k]))
        if valid
        else None
    )
    checks = [trial(winner, s, "confirmation") for s in held] if winner else []
    n = sum(s in ("success", "policy_failure") for s in checks)
    interval = _wilson_ci(checks.count("policy_failure"), n) if n else None
    decision = "inconclusive"
    if n == len(held):
        if interval[0] >= threshold:
            decision = "confirmed"
        elif interval[1] < threshold:
            decision = "below_threshold"
    return {
        "selected": winner,
        "decision": decision,
        "threshold": threshold,
        "attempts": attempts,
        "valid": counts,
        "failures": failures,
        "confirmation_n": n,
        "confirmation_ci95": interval,
        "trials": records,
    }
