import numpy as np
import pytest

from nyssa_bench.research import warning_latency as m


@pytest.mark.parametrize("delay,status", [(0, "actionable"), (1, "late"), (2, "late")])
def test_delay(delay, status):
    assert m.score(enumerate([0.5, 0.7, 1]), success=False, onset=2, delay=delay) == (
        status,
        1,
        1 - delay,
    )


def test_gaps():
    assert (
        m.score([(0, 1), (2, 1), (3, None), (4, 1), (5, 1)], success=False, onset=5)[0]
        == "miss"
    )
    assert m.score(enumerate([1, 1]), success=True)[0] == "false_alarm"
    assert m.score([(0, 0)], success=True)[0] == "quiet"
    assert m.score([(0, 1)], success=False)[0] == "excluded"
    assert m.score([(0, 1)], success=False, onset=0)[0] == "excluded"


@pytest.mark.parametrize("samples", [[(1, 0), (1, 1)], [(0, np.nan)], [(0, True)]])
def test_bad(samples):
    with pytest.raises(ValueError):
        m.score(samples, success=True)
