from dataclasses import replace

import pytest
from test_stress_search import _observation, _space

from nyssa_bench.stress_search import failure_discovery as m


def search(run, **kw):
    return m.discover(_space(), run, study_seed=1, budget=5, max_witnesses=1, **kw)


def test_archive():
    def run(p):
        if p.phase == "confirmation" and p.discovery_seed == 10:
            return m.StressObservation(
                p.proposal_id, "unsupported", None, None, reason="missing"
            )
        o = _observation(p.proposal_id, False)
        if p.proposal_index == 1 or p.discovery_seed == 11:
            event = {**o.failure_events[0], "subtype": "different"}
            return replace(o, failure_events=(event,))
        return o

    r = search(run, replay_seeds=[10, 11, 12])
    assert len(r["trials"]) == 8
    a, b = r["archive"]
    assert a["hits"] == 1 and a["recurrence"] == 0.5 and not a["complete"]
    assert b["attempted"] == 0 and b["recurrence"] is None
    assert r == search(run, replay_seeds=[10, 11, 12])
    seed = r["trials"][0]["proposal"]["discovery_seed"]
    with pytest.raises(ValueError, match="overlap"):
        search(run, replay_seeds=[seed])


@pytest.mark.parametrize("role", ["contributing_condition", "candidate_cause"])
def test_context_does_not_spend_replay_budget(role):
    def run(p):
        o = _observation(p.proposal_id, False)
        event = {**o.failure_events[0], "role": role}
        return replace(o, failure_events=(event,))

    result = search(run, replay_seeds=[7])
    assert result["archive"] == [] and len(result["trials"]) == 5
    assert result["trials"][0]["observation"]["failure_events"][0]["role"] == role


def test_no_failure():
    r = search(lambda p: _observation(p.proposal_id, True), replay_seeds=[6])
    assert not r["archive"] and len(r["trials"]) == 5
    assert r["discovery_stop"] == "budget_exhausted"
    with pytest.raises(ValueError):
        search(lambda p: _observation("bad", True), replay_seeds=[6])


@pytest.mark.parametrize("bad", [[], [1, 1], [False], [-1]])
def test_seeds(bad):
    with pytest.raises(ValueError):
        search(None, replay_seeds=bad)
