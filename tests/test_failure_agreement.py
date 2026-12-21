import numpy as np
import pytest

from nyssa_bench.research import failure_agreement as m
from nyssa_bench.task_equivalence import PARAMETERS, SEMANTICS, TaskProfile, TaskSpec


def profile(engine):
    return TaskProfile(
        TaskSpec("pick", engine, "arm", "scene", "desc"),
        dict.fromkeys(SEMANTICS, "v1"),
        dict.fromkeys(PARAMETERS, 1.0),
        "measured",
    )


def run(a, b, engine="b"):
    return m.compare(
        profile("a"),
        profile(engine),
        a,
        b,
        tolerances=dict.fromkeys(PARAMETERS, 0.0),
        start_atol=0.1,
    )


def test_pairs():
    f = m.Trial((0.0,), False, "drop")
    r = run(
        dict.fromkeys("abcde", f),
        {
            "a": m.Trial((0.1,), False, "slip"),
            "b": m.Trial((0.0,), False),
            "c": m.Trial((1.0,), True),
            "d": m.Trial((0.0,), True),
        },
    )
    assert r["outcome_agreement"] == 2 / 3 and r["label_agreement"] == 0
    assert r["pairs"]["c"] == "unmatched" and r["pairs"]["e"] == "missing_right"
    assert run({}, {})["label_agreement"] is None
    with pytest.raises(ValueError):
        run({}, {}, "a")


@pytest.mark.parametrize("x", [(), (np.nan,), (True,)])
def test_bad(x):
    with pytest.raises(ValueError):
        run({"a": m.Trial(x, True)}, {})
