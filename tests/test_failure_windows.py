import io
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from nyssa_bench.core.episode import EpisodeResult, StepRecord
from nyssa_bench.research import failure_windows as m


def episode(i):
    ep = EpisodeResult("pick", i, 2, False, "drop", {})
    ep.steps = [
        StepRecord({"q": np.array([j]), "secret": 4}, 1, 0, False, False, {"hidden": 1})
        for j in range(9)
    ]
    ep.failure_ledger = NS(
        task_id="pick",
        episode_index=i,
        episode_seed=2,
        events=[
            NS(
                temporal_precision="exact_step",
                event_id=str(t),
                category="c",
                subtype="s",
                onset_step=t,
            )
            for t in [4, 3, 8, 1, 0]
        ],
    )
    return ep


def test_merge():
    out = io.StringIO()
    counts = m.export([episode(0), episode(1)], out, fields=["q"], history=3)
    rows = list(map(json.loads, out.getvalue().splitlines()))
    assert len(rows) == 4 and len({r["split"] for r in rows}) == 1
    assert counts["insufficient_history"] == 4
    assert rows[0]["inputs"] == [{"q": [j]} for j in range(3)]
    assert len(rows[0]["labels"]) == 2
    assert "secret" not in out.getvalue() and "hidden" not in out.getvalue()
    out = io.StringIO()
    m.export([episode(0)], out, fields=["q"], history=3, require_full=False)
    assert len(json.loads(out.getvalue().splitlines()[0])["inputs"]) == 1


@pytest.mark.parametrize("fields", [[], ["action"], ["info"], ["missing"], "q", ["q", "q"]])
def test_bad(fields):
    with pytest.raises((TypeError, ValueError)):
        m.export([episode(0)], io.StringIO(), fields=fields, history=2)


def test_imprecise_onset_without_step():
    ep = episode(0)
    ep.failure_ledger.events.append(NS(temporal_precision="terminal_only", onset_step=None))
    counts = m.export([ep], io.StringIO(), fields=["q"], history=3)
    assert counts["imprecise"] == 1
