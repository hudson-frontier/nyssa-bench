from types import SimpleNamespace

import pytest

from nyssa_bench.research import active_stress as m


def run(name, seed):
    return SimpleNamespace(
        status="policy_failure" if name == "hard" else "success",
        proposal_id=str(seed),
        reason=None,
    )


def test_search():
    result = m.active_search(["easy", "hard"], range(20), range(20, 40), run)
    assert result["selected"] == "hard" and result["decision"] == "confirmed"
    assert result["attempts"]["hard"] > result["attempts"]["easy"]
    assert len(result["trials"]) == 40
    assert all(t["candidate"] == "hard" for t in result["trials"][20:])


def test_missing():
    def skip(k, s):
        x = run(k, s)
        if s == 5:
            x.status = "unsupported"
        return x

    r = m.active_search(["hard"], range(5), range(5, 30), skip)
    assert r["confirmation_n"] == 24 and r["decision"] == "inconclusive"
    assert m.active_search(["hard"], [5], [9], skip)["selected"] is None


@pytest.mark.parametrize(
    "seeds,held", [([0, 1], [1]), ([1], [2]), ([True, 2], [3]), ([0, 1], [])]
)
def test_budget(seeds, held):
    with pytest.raises(ValueError):
        m.active_search(["a", "b"], seeds, held, run)
