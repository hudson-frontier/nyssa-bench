import os
from unittest.mock import Mock

import numpy as np
import pytest

from nyssa_bench.engines import rlbench_reach as m


def fixture(monkeypatch):
    task = Mock()
    task.variation_count.return_value = 3
    obs = Mock(
        front_rgb=np.zeros((128, 128, 3), np.uint8),
        joint_positions=np.zeros(7),
        gripper_open=1,
        task_low_dim_state=[99],
    )
    task.reset.return_value = (["reach red"], obs)
    task.step.return_value = (obs, 1, True)
    monkeypatch.setattr(m, "_task", lambda env: task)
    e = m.ReachTargetEngine(Mock)
    e.load_task(m.profile())
    return e, task


def test_reach(monkeypatch):
    e, _t = fixture(monkeypatch)
    obs, info = e.reset(7)
    assert (
        info["variation"] == 1
        and obs["raw"]["instruction"] == "reach red"
        and "task_low_dim_state" not in obs["raw"]
    )
    assert obs["action_space"]["low"] == [-1.0] * 7 + [0.0]
    assert e.step([0] * 8)[2:4] == (True, False)
    with pytest.raises(RuntimeError):
        e.step([0] * 8)
    env = e.env
    e.close()
    env.shutdown.assert_called_once()


def test_array_reward_is_not_accepted_as_sparse_scalar(monkeypatch):
    e, task = fixture(monkeypatch)
    e.reset()
    raw = task.reset.return_value[1]
    task.step.return_value = (raw, np.array([1]), True)
    with pytest.raises(ValueError, match="sparse reward"):
        e.step([0] * 8)


@pytest.mark.parametrize("bad", [[0] * 7, [np.nan] * 8, [0] * 7 + [0.5], [2] * 8])
def test_invalid(monkeypatch, bad):
    e, t = fixture(monkeypatch)
    e.reset()
    with pytest.raises(ValueError):
        e.step(bad)
    t.step.assert_not_called()


def test_timeout_and_bad_sensor(monkeypatch):
    e, t = fixture(monkeypatch)
    e.reset()
    e.t = 99
    raw = t.reset.return_value[1]
    t.step.return_value = (raw, 0, False)
    assert e.step([0] * 8)[3]
    raw.front_rgb = None
    with pytest.raises(ValueError):
        e.reset()
    assert e.env is None


@pytest.mark.parametrize("seed", [True, -1, 2**32, 1.5])
def test_lifecycle(seed):
    engine = m.ReachTargetEngine()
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
    if os.getenv("NYSSA_LIVE_RLBENCH_REACH") != "1":
        pytest.skip("requires native environment")
    e = m.ReachTargetEngine()
    try:
        e.load_task(m.profile())
        obs, info = e.reset(7)
        assert isinstance(obs, dict) and isinstance(info, dict)
        e.step([0.0] * 7 + [1.0])
        assert e.render().shape == (128, 128, 3)
    finally:
        e.close()
