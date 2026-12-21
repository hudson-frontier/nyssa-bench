from unittest.mock import Mock

import numpy as np
import pytest

from nyssa_bench.engines import libero_spatial as m


def setup():
    env = Mock()
    pic = np.zeros((256, 256, 3), dtype=np.uint8)
    pic[0, 0] = 1
    raw = {
        "agentview_image": pic,
        "robot0_eye_in_hand_image": pic,
        "robot0_eef_pos": np.zeros(3),
        "robot0_eef_quat": np.ones(4),
        "robot0_gripper_qpos": np.ones(2),
        "secret": 1,
    }
    env.step.return_value = (raw, 0, False, {})
    env.check_success.return_value = False
    e = m.SpatialEngine(lambda n, i: (env, np.ones(4), "pick"))
    e.load_task(m.spatial_task())
    return e, env


def test_episode():
    e, env = setup()
    obs, info = e.reset(7)
    assert len(info["state_sha256"]) == 64 and env.step.call_count == 10
    assert "secret" not in obs and obs["agentview_image"][-1, -1, 0] == 1
    env.check_success.return_value = True
    assert e.step(m.WAIT)[2:4] == (True, False)
    with pytest.raises(RuntimeError):
        e.step(m.WAIT)
    e.close()
    e.close()
    env.close.assert_called_once()
    assert e.render() is None


@pytest.mark.parametrize("action", [[0], [2] * 7, [-2] * 7, [np.nan] * 7, [True] * 7])
def test_invalid(action):
    e, env = setup()
    e.reset()
    with pytest.raises(ValueError):
        e.step(action)
    assert env.step.call_count == 10


def test_timeout_and_settle():
    e, env = setup()
    e.reset()
    e.t = 219
    assert e.step(m.WAIT)[2:4] == (False, True)
    env.step.return_value = ({}, 0, True, {})
    with pytest.raises(RuntimeError):
        e.reset()
    with pytest.raises(RuntimeError):
        e.step(m.WAIT)


def test_replay():
    x = {"state": [1.0]}
    trace = [x, ([0], x, True, False, True)]
    m.compare_replay(trace, trace)
    with pytest.raises(AssertionError):
        m.compare_replay(trace, [{"state": [2]}, trace[1]])
    with pytest.raises(ValueError):
        m.compare_replay(trace, trace[:1])


def test_native():
    import os

    if os.getenv("NYSSA_LIVE_LIBERO") != "1":
        pytest.skip("set NYSSA_LIVE_LIBERO=1")
    e = m.SpatialEngine()
    try:
        for name in m.TASKS:
            e.load_task(m.spatial_task(name))
            e.reset(7)
            e.step(m.WAIT)
            assert e.render().shape == (256, 256, 3)
    finally:
        e.close()
