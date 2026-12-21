import numpy as np
import pytest

from nyssa_bench.core.episode import EpisodeResult, StepRecord
from nyssa_bench.research import recovery_parity as m


def ep(ok=False):
    return EpisodeResult(
        "task",
        0,
        1,
        ok,
        None,
        {},
        steps=[StepRecord({"o": np.array([0.0])}, [1], 1.0, True, False, {})],
    )


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("action", [2], "trajectory"),
        ("reward", np.nan, "trajectory"),
        ("terminated", False, "termination"),
        ("observation", {}, "trajectory"),
        ("info", {"event": True}, "trajectory"),
    ],
)
def test_reject(field, value, reason):
    r = ep()
    setattr(r.steps[0], field, value)
    result = m.assess({"a": (ep(), ep(), r, ep(True))})
    assert result["eligible"] == 0 and result["cases"]["a"] == reason


def test_effects():
    r = ep()
    r.steps[0].reward += 0.001
    result = m.assess(
        {
            "a": (ep(), r, ep(), ep(True)),
            "b": (ep(True), ep(True), ep(True), ep()),
            "c": (None, None, None, None),
        },
        atol=0.01,
    )
    assert result["eligible"] == 2 and result["rescues"] == result["disruptions"] == 1
    with pytest.raises(ValueError):
        m.assess({}, atol=np.nan)


def test_treatment_with_different_simulator_seed_is_ineligible():
    base, a, b, treated = ep(), ep(), ep(), ep(True)
    for item in (base, a, b, treated):
        item.simulator_seed = 1
    treated.simulator_seed = 2
    result = m.assess({"case": (base, a, b, treated)})
    assert result["cases"] == {"case": "runtime"}
    assert result["eligible"] == result["rescues"] == 0
