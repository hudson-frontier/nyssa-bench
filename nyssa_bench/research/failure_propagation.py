"""Descriptive timing across native failure ledgers."""

from collections import Counter, defaultdict
from itertools import combinations


def summarize(episodes, *, max_lag):
    if type(max_lag) is not int or max_lag < 1:
        raise ValueError("positive lag required")
    seen = set()
    missing = ignored = covered = 0
    together = Counter()
    edges = defaultdict(list)
    for ep in episodes:
        key = (ep.task_id, ep.episode_index, ep.seed)
        if key in seen:
            raise ValueError("duplicate episode")
        seen.add(key)
        ledger = ep.failure_ledger
        if ledger is None:
            missing += 1
            continue
        if key != (ledger.task_id, ledger.episode_index, ledger.episode_seed):
            raise ValueError("foreign ledger")
        groups = defaultdict(set)
        for event in ledger.events:
            if event.temporal_precision != "exact_step":
                ignored += 1
                continue
            if type(event.onset_step) is not int or not 0 <= event.onset_step < len(ep.steps):
                raise ValueError("exact onset outside episode trace")
            groups[event.onset_step].add((event.category, event.subtype))
        covered += int(bool(groups))
        concurrent = set()
        recent = {}
        delays = {}
        for step, labels in sorted(groups.items()):
            concurrent.update(combinations(sorted(labels), 2))
            recent = {k: t for k, t in recent.items() if step - t <= max_lag}
            for a, t in recent.items():
                for b in labels:
                    if a != b:
                        delays[a, b] = min(step - t, delays.get((a, b), max_lag))
            recent.update(dict.fromkeys(labels, step))
        together.update(concurrent)
        for pair, delay in delays.items():
            edges[pair].append(delay)
    return {
        "episodes": len(seen),
        "missing_ledgers": missing,
        "with_exact_onsets": covered,
        "ignored_events": ignored,
        "simultaneous": [(a, b, n) for (a, b), n in sorted(together.items())],
        "directed": [
            (a, b, len(lags), sorted(lags)) for (a, b), lags in sorted(edges.items())
        ],
    }
