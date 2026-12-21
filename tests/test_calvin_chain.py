import os
from unittest.mock import Mock

import numpy as np
import pytest

from nyssa_bench.engines import calvin_chain as m


def fixture():
    env, oracle = Mock(), Mock()
    raw = {
        "rgb_obs": {
            k: np.zeros((2, 2, 3), np.uint8) for k in ("rgb_static", "rgb_gripper")
        },
        "robot_obs": np.ones(15),
    }
    env.get_info.return_value = {"t": 0}
    env.get_obs.return_value = raw
    env.step.side_effect = [(raw, 0, False, {"t": i}) for i in range(1, 5)]
    e = m.CalvinChain(lambda: (env, oracle, {k: [k] for k in m.GOALS}, (1, 2)))
    e.load_task(m.profile())
    e.reset()
    return e, oracle


def test_order():
    e, oracle = fixture()
    oracle.get_task_info_for_set.side_effect = [{m.GOALS[1]}] + [{k} for k in m.GOALS]
    for i in range(4):
        obs, r, done, _, info = e.step(np.ones(7))
        assert done == (i == 3) and r == float(i > 0)
        if i == 1:
            assert obs["instruction"] == m.GOALS[1]
    assert info["success"] and oracle.get_task_info_for_set.call_args.args[0] == {
        "t": 3
    }
    e.env.reset.assert_called_once()
    with pytest.raises(RuntimeError):
        e.step(np.ones(7))
    e.close()


def test_deadline():
    e, oracle = fixture()
    oracle.get_task_info_for_set.return_value = set()
    e.elapsed = 359
    assert e.step(np.ones(7))[3]


@pytest.mark.parametrize("a", [[0] * 7, [np.inf] * 7, [1] * 8])
def test_bad_action(a):
    e, _ = fixture()
    with pytest.raises(ValueError):
        e.step(a)
    e.env.step.assert_not_called()


@pytest.mark.parametrize("seed", [True, -1, 2**32, 1.5])
def test_lifecycle(seed):
    engine = m.CalvinChain()
    with pytest.raises(RuntimeError):
        engine.step(None)
    with pytest.raises(RuntimeError):
        engine.reset()
    engine.load_task(m.profile())
    with pytest.raises(ValueError):
        engine.reset(seed)
    engine.close()
    engine.close()


def test_live():
    if os.getenv("NYSSA_LIVE_CALVIN_CHAIN") != "1":
        pytest.skip("requires native environment")
    e = m.CalvinChain()
    try:
        e.load_task(m.profile())
        obs, info = e.reset(7)
        assert isinstance(obs, dict) and isinstance(info, dict)
        e.step([0] * 6 + [1])
        assert e.render() is not None
    finally:
        e.close()
