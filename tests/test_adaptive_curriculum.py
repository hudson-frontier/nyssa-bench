import pytest
from test_stress_search import _observation, _space

from nyssa_bench.stress_search import adaptive_curriculum as m

levels = [{"severity": x, "max_std": 0.2} for x in [0.0, 0.3, 0.9]]


def test_rehearsal():
    def run(p):
        a = p.acquisition
        return _observation(p.proposal_id, not (a["round"] == 2 and a["level"] == 0))

    r = m.schedule(_space(), levels, [range(i, i + 16) for i in (0, 16, 32)], run)
    assert [x["decision"] for x in r["history"]] == ["advance", "advance", "rollback"]
    assert r["next_level"] == 0 and len(r["trials"]) == 96
    assert len({t["proposal"]["proposal_id"] for t in r["trials"]}) == 96


def test_hold():
    def run(p):
        if p.discovery_seed == 0:
            return m.StressObservation(
                p.proposal_id, "censored", None, None, reason="gap"
            )
        return _observation(p.proposal_id, True)

    r = m.schedule(_space(), levels[:1], [range(16), [16], range(17, 33)], run)
    assert [x["decision"] for x in r["history"]] == ["incomplete", "hold", "mastered"]
    assert r["history"][0]["probes"][0]["excluded"] == 1


@pytest.mark.parametrize(
    "seeds", [[], [[]], [[1, 1]], [[1], [1]], [[False]], [[0], [-1]]]
)
def test_reuse(seeds):
    with pytest.raises(ValueError):
        m.schedule(_space(), levels, seeds, None)


@pytest.mark.parametrize(
    "bad",
    [[], levels[::-1], levels[:1] * 2, [levels[0], {"severity": 0.4, "max_std": 0.3}]],
)
def test_order(bad):
    with pytest.raises(ValueError):
        m.schedule(_space(), bad, [[1]], None)


def test_identity():
    with pytest.raises(ValueError):
        m.schedule(_space(), levels, [[1]], lambda p: _observation("wrong", True))


def test_mutated_observation_cannot_advance_curriculum():
    def run(p):
        observation = _observation(p.proposal_id, True)
        observation.application_evidence.clear()
        return observation

    with pytest.raises(ValueError, match="application evidence"):
        m.schedule(_space(), levels, [[1]], run)
