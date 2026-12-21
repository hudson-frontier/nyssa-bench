import json

import pytest

from nyssa_bench.simreal import policy_holdout as m
from nyssa_bench.simreal.artifacts import write_sim_real_report


def rows():
    return [
        {
            "pair_id": str(i),
            "trial_id": str(i),
            "task_id": "t",
            "policy_id": "a" if i < 2 else "b",
            "shift_id": "clean",
            "severity": 0.0,
            "sim_success": i != 4,
            "real_success": i >= 2 and i != 4,
        }
        for i in range(5)
    ]


def save(root, data, status="complete", excluded_pairs=()):
    r = {
        "format": "nyssa-sim-real-study-report-v1",
        "status": status,
        "errors": [],
        "pairs": data,
        "pair_count": len(data),
        "unit_of_analysis": "policy_task_shift_trial",
        "excluded_pairs": list(excluded_pairs) if isinstance(excluded_pairs, tuple) else excluded_pairs,
        "metrics": {},
    }
    return write_sim_real_report(r, root)["json"]


def test_holdout(tmp_path):
    data = rows()
    a, b = m.evaluate(save(tmp_path, data))["folds"]
    assert a["scored"] == 2 and b["unsupported"] == 1
    assert a["brier"] == 0.75**2 and a["baseline_brier"] == 0.6**2
    data[0]["real_success"] = True
    changed = m.evaluate(save(tmp_path, data))["folds"][0]
    assert a["predictions"] == changed["predictions"] and a["brier"] != changed["brier"]
    assert m.evaluate(save(tmp_path, data), min_support=4)["folds"][0]["brier"] is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("trial_id", "1"),
        ("pair_id", "1"),
        ("real_success", 1),
        ("severity", 2),
        ("policy_id", " a"),
    ],
)
def test_invalid(tmp_path, field, value):
    data = rows()
    data[0][field] = value
    with pytest.raises(ValueError):
        m.evaluate(save(tmp_path, data))


def test_report(tmp_path):
    for data in [[], rows()[:2]]:
        with pytest.raises(ValueError):
            m.evaluate(save(tmp_path, data))
    with pytest.raises(ValueError):
        m.evaluate(save(tmp_path, rows(), "invalid"))
    path = save(tmp_path, rows())
    obj = json.loads(path.read_text())
    obj["pairs"][0]["real_success"] = True
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="hash"):
        m.evaluate(path)


def test_exclusion_evidence_must_be_a_list(tmp_path):
    with pytest.raises(ValueError, match="complete paired study"):
        m.evaluate(save(tmp_path, rows(), excluded_pairs="unknown"))
