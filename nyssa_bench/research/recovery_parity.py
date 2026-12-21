"""Check native continuations before scoring an intervention."""

import math
from collections import Counter


def _same(x, y, tol):
    if type(x) in (int, float) and type(y) in (int, float):
        return math.isfinite(x) and math.isfinite(y) and abs(x - y) <= tol
    if type(x) is not type(y):
        return False
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(_same(x[k], y[k], tol) for k in x)
    if isinstance(x, list):
        return len(x) == len(y) and all(
            _same(a, b, tol) for a, b in zip(x, y, strict=True)
        )
    return x == y


def assess(cases, *, atol=0.0):
    """Map case IDs to (original, restore A, restore B, intervention)."""
    if type(atol) not in (float, int) or not math.isfinite(atol) or atol < 0:
        raise ValueError("invalid tolerance")
    rows = {}
    for key, (base, a, b, treated) in cases.items():
        group = (base, a, b, treated)
        if any(x is None or not x.steps or type(x.success) is not bool for x in group):
            rows[key] = "incomplete"
            continue
        if len({(x.task_id, x.episode_index, x.seed) for x in group}) != 1:
            rows[key] = "identity"
            continue
        if any(
            (x.simulator_seed, x.simulator_seed_mapping, x.simulator_configuration)
            != (base.simulator_seed, base.simulator_seed_mapping, base.simulator_configuration)
            for x in group[1:]
        ):
            rows[key] = "runtime"
            continue
        if any(
            not (x.steps[-1].terminated or x.steps[-1].truncated)
            or any(s.terminated or s.truncated for s in x.steps[:-1])
            for x in group
        ):
            rows[key] = "termination"
            continue

        def trace(x):
            return [s.to_dict() for s in x.steps]

        def outcome(x):
            return [
                x.success,
                x.failure_label,
                x.failure_ledger.to_dict() if x.failure_ledger else None,
            ]

        if any(not _same(outcome(base), outcome(r), 0) for r in (a, b)):
            rows[key] = "events"
        elif any(not _same(trace(base), trace(r), atol) for r in (a, b)):
            rows[key] = "trajectory"
        elif base.success == treated.success:
            rows[key] = "unchanged"
        else:
            rows[key] = "disruption" if base.success else "rescue"
    counts = Counter(rows.values())
    return {
        "cases": rows,
        "eligible": sum(counts[k] for k in ("unchanged", "rescue", "disruption")),
        "rescues": counts["rescue"],
        "disruptions": counts["disruption"],
    }
