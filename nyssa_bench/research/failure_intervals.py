"""Locate observed crossings without assuming monotone policy response."""

import itertools
from math import isfinite

from nyssa_bench.metrics.success import _wilson_ci


def failure_intervals(grid, trials, *, threshold=0.5):
    """Trials are (severity, seed, success). None denotes unusable evidence."""
    grid = list(grid)

    def numeric(x):
        return type(x) in (int, float) and isfinite(x)

    if (
        len(grid) < 2
        or not all(numeric(x) for x in grid)
        or any(b <= a for a, b in itertools.pairwise(grid))
    ):
        raise ValueError("strictly increasing finite grid required")
    if not numeric(threshold) or not 0 < threshold < 1:
        raise ValueError("invalid threshold")
    by_level = {x: {} for x in grid}
    for x, seed, success in trials:
        if (
            not numeric(x)
            or x not in by_level
            or type(seed) is not int
            or seed < 0
            or seed in by_level[x]
            or (success is not None and type(success) is not bool)
        ):
            raise ValueError("invalid or duplicate trial")
        by_level[x][seed] = success
    levels = []
    brackets = []
    last = None
    for i, x in enumerate(grid):
        data = list(by_level[x].values())
        n = len(data) - data.count(None)
        failures = data.count(False)
        interval = _wilson_ci(failures, n) if n else None
        status = "missing" if not n else "uncertain"
        if n and n == len(data):
            if interval[1] < threshold:
                status = "below"
            if interval[0] >= threshold:
                status = "above"
        levels.append(
            {
                "severity": x,
                "n": n,
                "excluded": len(data) - n,
                "failures": failures,
                "ci95": interval,
                "status": status,
            }
        )
        if status in ("above", "below"):
            if last is not None and levels[last]["status"] != status:
                brackets.append(
                    {
                        "start": grid[last],
                        "end": x,
                        "direction": "enter" if status == "above" else "exit",
                        "unresolved": grid[last + 1 : i],
                    }
                )
            last = i
    return {
        "threshold": threshold,
        "levels": levels,
        "brackets": brackets,
        "left_status": levels[0]["status"],
        "right_status": levels[-1]["status"],
    }
