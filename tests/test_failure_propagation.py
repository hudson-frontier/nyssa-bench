from types import SimpleNamespace as NS

import pytest

from nyssa_bench.research import failure_propagation as m


def episode(i, *events):
    return NS(
        task_id="t",
        episode_index=i,
        seed=1,
        steps=[None] * 5,
        failure_ledger=NS(
            task_id="t",
            episode_index=i,
            episode_seed=1,
            events=[
                NS(category="c", subtype=s, onset_step=t, temporal_precision=p)
                for s, t, p in events
            ],
        ),
    )


def test_order():
    e = episode(
        1,
        ("b", 3, "exact_step"),
        ("a", 0, "exact_step"),
        ("a", 2, "exact_step"),
        ("b", 2, "exact_step"),
        ("b", 4, "terminal_only"),
    )
    f = episode(2, ("c", 4, "exact_step"))
    g = episode(3)
    g.failure_ledger = None
    r = m.summarize([e, f, g], max_lag=2)
    assert r["directed"] == [(("c", "a"), ("c", "b"), 1, [1])]
    assert r["simultaneous"] == [(("c", "a"), ("c", "b"), 1)]
    assert r["missing_ledgers"] == r["ignored_events"] == 1
    assert r["with_exact_onsets"] == 2
    with pytest.raises(ValueError):
        m.summarize([e, e], max_lag=1)
    f.seed = 3
    with pytest.raises(ValueError):
        m.summarize([f], max_lag=1)


@pytest.mark.parametrize("lag", [False, 0, -1, 0.2])
def test_bad(lag):
    with pytest.raises(ValueError):
        m.summarize([], max_lag=lag)


def test_out_of_trace_onset():
    with pytest.raises(ValueError, match="outside episode"):
        m.summarize([episode(1, ("a", 5, "exact_step"))], max_lag=2)
