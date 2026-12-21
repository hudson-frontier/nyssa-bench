"""Retrospective policy holdout for paired sim-real study reports."""

from collections import defaultdict

from nyssa_bench.simreal.artifacts import load_sim_real_report


def evaluate(path, *, min_support=2):
    """Leave one whole policy out, stratifying by task, shift and exact severity."""
    if type(min_support) is not int or min_support < 1:
        raise ValueError("invalid minimum support")
    report = load_sim_real_report(path)
    rows = report.get("pairs")
    if (
        report.get("status") != "complete"
        or report.get("errors") != []
        or report.get("unit_of_analysis") != "policy_task_shift_trial"
        or not isinstance(rows, list)
        or not rows
        or not isinstance(report.get("excluded_pairs"), list)
        or type(report.get("pair_count")) is not int
        or len(rows) != report["pair_count"]
    ):
        raise ValueError("expected complete paired study")
    trials = set()
    pairs = set()
    policies = defaultdict(list)
    totals = defaultdict(lambda: [0, 0])
    by_policy = defaultdict(lambda: [0, 0])
    for r in rows:
        if not isinstance(r, dict) or any(
            not isinstance(r.get(k), str) or not r[k].strip() or r[k] != r[k].strip()
            for k in ("trial_id", "pair_id", "task_id", "policy_id", "shift_id")
        ):
            raise ValueError("invalid identity")
        if r["trial_id"] in trials or r["pair_id"] in pairs:
            raise ValueError("duplicate trial or pair")
        trials.add(r["trial_id"])
        pairs.add(r["pair_id"])
        if (
            any(type(r.get(k)) is not bool for k in ("sim_success", "real_success"))
            or type(r.get("severity")) not in (float, int)
            or not 0 <= r["severity"] <= 1
        ):
            raise ValueError("invalid outcome or severity")
        policy = r["policy_id"]
        key = (r["task_id"], r["shift_id"], r["severity"])
        policies[policy].append((key, r))
        for group in (key, (*key, r["sim_success"])):
            for counts in (totals[group], by_policy[policy, group]):
                counts[0] += 1
                counts[1] += int(r["real_success"])
    if len(policies) < 2:
        raise ValueError("need multiple policies")

    def estimate(policy, group):
        n, hits = totals[group]
        removed, positives = by_policy[policy, group]
        return n - removed, (hits - positives + 1) / (n - removed + 2)

    folds = []
    for policy in sorted(policies):
        predictions = []
        errors = []
        for key, row in policies[policy]:
            _, base = estimate(policy, key)
            n, p = estimate(policy, (*key, row["sim_success"]))
            point = {
                "pair_id": row["pair_id"],
                "support": n,
                "prediction": None,
                "baseline": None,
            }
            if n >= min_support:
                point.update(prediction=p, baseline=base)
                y = int(row["real_success"])
                errors.append(((p - y) ** 2, (base - y) ** 2))
            predictions.append(point)
        count = len(errors)
        folds.append(
            {
                "policy_id": policy,
                "train_pairs": len(rows) - len(predictions),
                "test_pairs": len(predictions),
                "scored": count,
                "unsupported": len(predictions) - count,
                "brier": sum(a for a, _ in errors) / count if count else None,
                "baseline_brier": sum(b for _, b in errors) / count if count else None,
                "predictions": predictions,
            }
        )
    return {
        "format": "nyssa-policy-holdout-v1",
        "report_sha256": report["report_sha256"],
        "min_support": min_support,
        "folds": folds,
        "excluded_pairs": report["excluded_pairs"],
        "claim": "retrospective_only",
    }
