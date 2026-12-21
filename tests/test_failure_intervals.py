import numpy as np
import pytest

from nyssa_bench.research import failure_intervals as m


def test_islands():
    data = [(x, s, x != 2) for x in [0, 2, 3] for s in range(20)]
    r = m.failure_intervals([0, 1, 2, 3], data)
    assert [b["direction"] for b in r["brackets"]] == ["enter", "exit"]
    assert r["brackets"][0]["unresolved"] == [1]
    assert r["levels"][1]["ci95"] is None


def test_uncertain():
    r = m.failure_intervals([0, 1], [(0, 0, True), (1, 0, None)])
    assert r["left_status"] == "uncertain" and r["right_status"] == "missing"
    assert not r["brackets"]


@pytest.mark.parametrize(
    "data", [[(0, 1, True)] * 2, [(0, True, True)], [(1, 2, 1)], [(2, 0, None)]]
)
def test_invalid(data):
    with pytest.raises(ValueError):
        m.failure_intervals([0, 1], data)


@pytest.mark.parametrize("grid", [[1, 0], [0, 0], [np.nan, 1], [0]])
def test_invalid_grid(grid):
    with pytest.raises(ValueError):
        m.failure_intervals(grid, [])
