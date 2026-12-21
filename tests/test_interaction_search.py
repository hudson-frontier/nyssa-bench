import pytest
from test_stress_search import _observation

from nyssa_bench.stress_search import (
    SearchConstraint,
    SearchVariable,
    StressSearchSpace,
)
from nyssa_bench.stress_search import interaction_search as m


def space(cap=2.0):
    return StressSearchSpace(
        "test",
        "mujoco",
        "unit_task",
        tuple(
            SearchVariable(k, k + "_gaussian_noise", "severity", "continuous", 0.0, 1.0)
            for k in ("action", "observation")
        ),
        constraints=(
            SearchConstraint("limit", "sum_le", ("action", "observation"), cap),
        ),
    )


def check(run, cap=2.0, seeds=(1, 2)):
    return m.search(
        space(cap),
        {"action": 0.0, "observation": 0.0},
        {"action": 0.8, "observation": 0.6},
        seeds,
        run,
        max_pairs=1,
    )


def test_match():
    r = check(lambda p: _observation(p.proposal_id, sum(p.point.values()) < 1))
    assert r["groups"][0]["status"] == "repeated"
    assert len({x["proposal"]["proposal_id"] for x in r["trials"]}) == 8
    assert [x["proposal"]["discovery_seed"] for x in r["trials"]] == [1] * 4 + [2] * 4
    assert check(None, 1.0)["groups"][0]["status"] == "infeasible"


def test_controls():
    r = check(lambda p: _observation(p.proposal_id, False))
    assert r["groups"][0]["joint_only_count"] == 0
    assert r["groups"][0]["seeds"][0]["result"] == "control_failed"

    def run(p):
        if p.proposal_index == 0:
            return m.StressObservation(
                p.proposal_id, "unsupported", None, None, reason="fixture"
            )
        return _observation(p.proposal_id, p.acquisition["arm"] != "joint")

    assert check(run)["groups"][0]["status"] == "incomplete"
    with pytest.raises(ValueError):
        check(lambda p: _observation("wrong", True))


def test_mutated_observation_is_rejected_before_scoring():
    def run(p):
        observation = _observation(p.proposal_id, True)
        observation.application_evidence.clear()
        return observation

    with pytest.raises(ValueError, match="application evidence"):
        check(run)


@pytest.mark.parametrize("seeds", [[], [1], [1, 1], [True, 2]])
def test_bad(seeds):
    with pytest.raises(ValueError):
        check(None, seeds=seeds)
