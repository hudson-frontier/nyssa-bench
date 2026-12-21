"""Episode-disjoint isotonic calibration for horizon failure predictions."""

from bisect import bisect_left
from collections import defaultdict


def evaluate(fit, heldout):
    contracts = set()

    def read(records):
        rows = []
        starts = set()
        seen = set()
        for record in records:
            p, o = record.prediction, record.outcome
            contracts.add((p.monitor_id, p.contract_sha256))
            start = (p.task_id, p.episode_seed)
            starts.add(start)
            key = (start, p.episode_index, p.environment_step)
            if key in seen:
                raise ValueError("duplicate prediction step")
            seen.add(key)
            if o.status != "observed" or p.failure_risk is None:
                continue
            x, y = p.failure_risk, o.failure_within_horizon
            if type(x) not in (float, int) or not 0 <= x <= 1 or type(y) is not bool:
                raise ValueError("invalid risk or label")
            rows.append((x, int(y)))
        if not rows:
            raise ValueError("no observed predictions")
        return rows, starts, len(seen) - len(rows)

    train, a, excluded_train = read(fit)
    test, b, excluded_test = read(heldout)
    if a & b or len(contracts) != 1:
        raise ValueError("overlap or mixed monitor contracts")
    grouped = defaultdict(list)
    for x, y in train:
        grouped[x].append(y)
    blocks = []
    for x, ys in sorted(grouped.items()):
        hits, n = sum(ys), len(ys)
        while blocks and blocks[-1][1] * n > hits * blocks[-1][2]:
            _, prev, count = blocks.pop()
            hits += prev
            n += count
        blocks.append((x, hits, n))
    bounds = [x for x, _, _ in blocks]
    rates = [h / n for _, h, n in blocks]

    def predict(x):
        return rates[min(bisect_left(bounds, x), len(bounds) - 1)]

    return {
        "knots": list(zip(bounds, rates, strict=True)),
        "fit_n": len(train),
        "test_n": len(test),
        "excluded_fit": excluded_train,
        "excluded_test": excluded_test,
        "raw_brier": sum((x - y) ** 2 for x, y in test) / len(test),
        "calibrated_brier": sum((predict(x) - y) ** 2 for x, y in test) / len(test),
    }
