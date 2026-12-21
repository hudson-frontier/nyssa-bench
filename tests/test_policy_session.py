from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from nyssa_bench.policy_session import PolicySession


def test_prefix_and_isolation():
    batch = np.array([[1], [2], [3]])
    p = Mock()
    p.act.return_value = batch
    s = PolicySession(p, [0], [3], 2)
    s.reset(seed=2)
    p.reset.assert_called_once_with(task=None, seed=2)
    s.act({})[0] = 0
    batch[1] = 0
    assert s.act({}).item() == 2
    assert s.act({}).item() == 1
    assert p.act.call_count == 2
    p.reset.side_effect = LookupError
    with pytest.raises(LookupError):
        s.reset()
    with pytest.raises(RuntimeError):
        s.act({})
    s.close()
    s.close()
    p.close.assert_called_once()
    with pytest.raises(RuntimeError):
        s.reset()


@pytest.mark.parametrize(
    "bad", [[], [[1], [4]], True, [np.nan], [np.inf], ["1"], [[[1]]], [1, 2]]
)
def test_invalid(bad):
    s = PolicySession(SimpleNamespace(act=lambda obs: bad), [0], [1])
    s.reset()
    with pytest.raises(ValueError):
        s.act({})
    with pytest.raises(RuntimeError):
        s.act({})


@pytest.mark.parametrize("h", [True, 0, -1, 1.1])
def test_horizon(h):
    with pytest.raises(ValueError):
        PolicySession(Mock(), [0], [1], h)


def test_minimal():
    s = PolicySession(SimpleNamespace(act=lambda obs: [0]), [0], [1])
    s.reset()
    assert s.act({}).tolist() == [0]


def test_zero_argument_reset_discards_the_remaining_chunk():
    class NativePolicy:
        def __init__(self):
            self.episode = 0

        def reset(self):
            self.episode += 1

        def act(self, observation):
            return [[self.episode], [self.episode + 1]]

    session = PolicySession(NativePolicy(), [0], [5], horizon=2)
    session.reset(task=object(), seed=7)
    assert session.act({}).tolist() == [1]
    session.reset(task=object(), seed=8)
    assert session.act({}).tolist() == [2]
    assert session.act({}).tolist() == [3]
