import pytest

from nyssa_bench.core.task import TaskSpec
from nyssa_bench.task_equivalence import (
    PARAMETERS,
    SEMANTICS,
    TaskProfile,
    compare_tasks,
)


def profile(engine):
    return TaskProfile(
        TaskSpec("pick", engine, "arm", "lab", "pick"),
        dict.fromkeys(SEMANTICS, "v1"),
        dict.fromkeys(PARAMETERS, 1),
        "fixture.json",
    )


def test_boundary():
    a, b = profile("a"), profile("b")
    b.measured["control_hz"] = 2
    report = compare_tasks(a, b, tolerances=dict.fromkeys(PARAMETERS, 1))
    assert report.compatible and report.deltas["control_hz"] == 1


def test_all_mismatches():
    a, b = profile("a"), profile("a")
    b.semantics.pop("success")
    b.semantics["controller"] = "other"
    b.measured["friction"] = 0
    b.measured.pop("control_hz")
    r = compare_tasks(a, b, tolerances=dict.fromkeys(PARAMETERS, 0))
    assert not r.compatible
    assert set(r.mismatches) == {
        "same engine",
        "semantics.success",
        "semantics.controller",
        "delta.friction",
        "invalid.control_hz",
    }


@pytest.mark.parametrize("bad", [None, True, -1, float("nan"), float("inf"), 10**400])
def test_bad_values(bad):
    a, b = profile("a"), profile("b")
    b.measured["control_hz"] = bad
    assert not compare_tasks(a, b, tolerances=dict.fromkeys(PARAMETERS, 0)).compatible
    with pytest.raises(ValueError):
        compare_tasks(a, b, tolerances=dict.fromkeys(PARAMETERS, bad))


def test_missing_evidence_and_limits():
    a, b = profile("a"), profile("b")
    with pytest.raises(ValueError):
        compare_tasks(a, b, tolerances={})
    b = TaskProfile(b.task, b.semantics, b.measured, " ")
    assert (
        "right.evidence"
        in compare_tasks(a, b, tolerances=dict.fromkeys(PARAMETERS, 0)).mismatches
    )


def test_unrepresentable_integer_measurement_reports_invalid_axis():
    a, b = profile("a"), profile("b")
    a.measured["gravity_m_s2"] = 9.81
    b.measured["gravity_m_s2"] = 10**400
    result = compare_tasks(a, b, tolerances=dict.fromkeys(PARAMETERS, 0))
    assert result.mismatches == ("invalid.gravity_m_s2",)
    assert "gravity_m_s2" not in result.deltas
