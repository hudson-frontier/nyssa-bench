# Schedule benchmark difficulty with mastery and regression checks

Call `schedule(space, levels, [range(24), range(24, 48), range(48, 72)], run)`. Supply complete points in increasing severity order. Every step raises at least one severity, never reduces another and keeps other parameters fixed. This is a declared ordering, not an assumption that a particular policy always performs worse at higher severity.

The simulation callback receives a StressProposal and returns a matching StressObservation. Use space.stressor_config(proposal), the proposal seed and observation_from_run. Freeze the evaluated model within each round. Each fresh seed batch is shared across the current level and all easier levels. Maximum cost is number of levels times total scheduled seeds. Any missing evidence holds progression. Advance one level when all lower Wilson bounds meet mastery. If an upper bound falls below regression, return to the earliest failed prior level or step back one level. A mastered top level remains under review.

Intervals are pointwise scheduling heuristics. Do not interpret repeated checks as simultaneous confidence guarantees. Use a separate fixed evaluation with fresh seeds for comparisons.

Run `python -m pytest tests/test_adaptive_curriculum.py` for focused checks.
