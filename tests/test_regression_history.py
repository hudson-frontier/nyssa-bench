import json

import pytest

from nyssa_bench.regression.artifacts import REGRESSION_REPORT_FORMAT, _sha256
from nyssa_bench.research import regression_history as m


def report(ch, status):
    decision, code = {
        "passed": ("pass", 0),
        "failed": ("fail", 1),
        "inconclusive": ("inconclusive", 2),
        "invalid": ("invalid", 3),
    }[status]
    r = {
        "format": REGRESSION_REPORT_FORMAT,
        "schema_version": 1,
        "study_id": "s",
        "study_version": "1",
        "prespecified_at": "now",
        "spec_sha256": ch * 64,
        "decision": decision,
        "exit_code": code,
        "decision_semantics": {},
        "study_metadata": {},
        "interpretation": "",
        "evidence_requirements": {},
        "policies": {
            "baseline": {"checkpoint_sha256": "a" * 64},
            "candidate": {"checkpoint_sha256": ch * 64},
        },
        "cells": [{"cell_id": "x", "status": "ready"}],
        "rules": [{"rule_id": "r", "status": status}],
        "summary": {
            "cells": 1,
            "rules": 1,
            "cell_status_counts": {"ready": 1},
            "rule_status_counts": {status: 1},
        },
    }
    r["report_sha256"] = _sha256(r)
    return r


@pytest.mark.parametrize(
    "status,code", [("failed", 1), ("passed", 0), ("invalid", 3), ("inconclusive", 2)]
)
def test_gate(status, code):
    rows = [report("b", status), report("c", "passed")]
    plan = [[x * 64, x * 64] for x in "bc"]
    result = m.history(plan, rows)
    assert result["exit_code"] == code
    assert result["history"][1]["recovered"] == (code == 1)
    for bad in [rows[:1], rows[::-1], rows[:1] * 2]:
        with pytest.raises(ValueError):
            m.history(plan, bad)
    rows[1]["study_id"] = "other"
    with pytest.raises(ValueError):
        m.history(plan, rows)


def test_cli(tmp_path):
    plan = tmp_path / "plan.json"
    report_file = tmp_path / "r.json"
    plan.write_text(json.dumps([["b" * 64, "b" * 64]]))
    assert m.main([str(plan), str(report_file)]) == 3
    report_file.write_text(json.dumps(report("b", "passed")))
    assert m.main([str(plan), str(report_file)]) == 0


def test_rejects_a_changed_severity_on_the_same_cell():
    first, second = report("b", "passed"), report("c", "passed")
    for value, severity in ((first, 0.1), (second, 0.8)):
        value["cells"][0]["severity_levels"] = {"noise": severity}
        value.pop("report_sha256")
        value["report_sha256"] = _sha256(value)
    plan = [[x * 64, x * 64] for x in "bc"]
    with pytest.raises(ValueError, match="study gates"):
        m.history(plan, [first, second])
