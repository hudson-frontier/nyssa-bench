import json

import numpy as np
import pytest

from nyssa_bench.core.episode import EpisodeResult, StepRecord
from nyssa_bench.episode_exchange import dump_episode, load_episode
from nyssa_bench.failures.protocol import FailureLedgerRecord


def example():
    ledger = FailureLedgerRecord("pick", 0, 7, "sim", ())
    return EpisodeResult(
        "pick",
        0,
        7,
        False,
        "timeout",
        {"duration": 1},
        steps=[StepRecord({}, np.array([0]), 0, False, True, {})],
        failure_ledger=ledger,
    )


def test_roundtrip():
    e = example()
    assert load_episode(dump_episode(e)).to_dict() == e.to_dict()
    e.steps = []
    e.failure_ledger = None
    assert load_episode(dump_episode(e)) == e


@pytest.mark.parametrize(
    "patch",
    [
        {"seed": 8},
        {"success": 1},
        {"episode_index": True},
        {"task_id": "other"},
        {"metrics": {"x": True}},
        {"steps": [{}]},
        {"failure_ledger": []},
        {"steps": None},
    ],
)
def test_invalid(patch):
    d = json.loads(dump_episode(example()))
    d["episode"].update(patch)
    with pytest.raises(TypeError if patch == {"steps": None} else ValueError):
        load_episode(json.dumps(d))


def test_invalid_step():
    e = example()
    e.steps *= 2
    with pytest.raises(ValueError, match="after"):
        dump_episode(e)
    e.steps[0].reward = np.nan
    with pytest.raises(ValueError):
        dump_episode(e)


def test_duplicates():
    with pytest.raises(ValueError, match="duplicate"):
        load_episode('{"x":0,"x":1}')
