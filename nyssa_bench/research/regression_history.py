"""Check a prespecified sequence of native checkpoint decisions."""

import argparse
import json
from pathlib import Path

from nyssa_bench.regression.artifacts import (
    _require_sha256,
    load_regression_report,
    validate_regression_report,
)


def history(manifest, reports):
    """Require ordered (candidate checkpoint, study spec) digest pairs."""
    reports = list(reports)
    if not isinstance(manifest, list) or not manifest or len(manifest) != len(reports):
        raise ValueError("incomplete history")
    seen = set()
    rows = []
    reference = None
    previous = None
    for item, r in zip(manifest, reports, strict=True):
        validate_regression_report(r)
        baseline = r["policies"]["baseline"]["checkpoint_sha256"]
        candidate = r["policies"]["candidate"]["checkpoint_sha256"]
        for value in (baseline, candidate):
            _require_sha256(value, "checkpoint")
        if (
            candidate in seen
            or candidate == baseline
            or item != [candidate, r["spec_sha256"]]
        ):
            raise ValueError("duplicate or unexpected checkpoint or spec")
        seen.add(candidate)
        if not r["rules"] or not r["cells"]:
            raise ValueError("empty study")
        signature = (
            r["policies"]["baseline"],
            r["evidence_requirements"],
            {
                c["cell_id"]: {
                    k: c.get(k)
                    for k in ("condition_kind", "condition_id", "severity_levels")
                }
                for c in r["cells"]
            },
            {
                rule["rule_id"]: {
                    k: v
                    for k, v in rule.items()
                    if k not in ("status", "measurement", "reason")
                }
                for rule in r["rules"]
            },
        )
        if reference is None:
            reference = signature
        if signature != reference:
            raise ValueError("study gates or baseline changed")
        decision = r["decision"]
        rows.append(
            {
                "checkpoint": candidate,
                "report": r["report_sha256"],
                "decision": decision,
                "previous": previous,
                "recovered": previous == "fail" and decision == "pass",
            }
        )
        previous = decision
    states = {row["decision"] for row in rows}
    code = next(
        n
        for state, n in [("invalid", 3), ("fail", 1), ("inconclusive", 2), ("pass", 0)]
        if state in states
    )
    return {"history": rows, "exit_code": code}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("reports", nargs="+")
    args = parser.parse_args(argv)
    try:
        result = history(
            json.loads(args.manifest.read_text(encoding="utf-8")),
            map(load_regression_report, args.reports),
        )
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        result = {"error": str(exc), "exit_code": 3}
    print(json.dumps(result))
    return result["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
