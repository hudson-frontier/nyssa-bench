import os
from unittest.mock import Mock

import numpy as np
import pytest

from nyssa_bench.engines import humanoid_walk as m


def fixture():
    env = Mock()
    env.action_space.shape = (2,)
    env.action_space.low = np.array([-1, -1])
    env.action_space.high = np.array([1, 1])
    env.action_space.dtype = np.dtype("float32")
    env.action_space.contains.side_effect = lambda v: v.dtype == np.float32 and np.max(np.abs(v)) <= 1
    env.observation_space.shape = (3,)
    env.reset.return_value = (np.zeros(3), {})
    env.render.return_value = np.zeros((4, 4, 3), np.uint8)
    e = m.H1Walk(lambda: env)
    e.load_task(m.profile())
    e.reset(5)
    return e, env


@pytest.mark.parametrize(
    "done,cut,reward,success",
    [(False, True, 1.0, True), (True, False, 0.0, False), (True, True, 0.5, False)],
)
def test_boundaries(done, cut, reward, success):
    e, env = fixture()
    for _ in range(699):
        env.step.return_value = (np.ones(3), 1, False, False, {})
        e.step([1, 0])
    env.step.return_value = (np.ones(3), reward, done, cut, {})
    info = e.step([0, 0])[-1]
    assert (
        info["success"] == success and info["fall"] == done and info["horizon"] == cut
    )
    assert info["return"] == 699 + reward
    assert e.render().shape == (4, 4, 3)
    with pytest.raises(RuntimeError):
        e.step([0, 0])
    e.reset()
    assert e.total == 0
    env.close.assert_called_once()


@pytest.mark.parametrize("bad", [[0], [np.inf, 0], [1.01, 0], [True, True]])
def test_action(bad):
    e, env = fixture()
    with pytest.raises(ValueError):
        e.step(bad)
    env.step.assert_not_called()


def test_invalid_reward():
    e, env = fixture()
    env.step.return_value = (np.ones(3), np.nan, False, False, {})
    with pytest.raises(ValueError):
        e.step([0, 0])


def test_native_action_space_checks_converted_values():
    e, env = fixture()
    env.action_space.dtype = np.dtype("float64")
    env.action_space.contains.side_effect = lambda action: action.dtype == np.float64 and action[0] < 0.5
    env.step.return_value = (np.zeros(3), 0, False, False, {})
    e.step([0.25, 0])
    assert env.step.call_args.args[0].dtype == np.float64
    with pytest.raises(ValueError, match="converted action"):
        e.step([0.75, 0])


@pytest.mark.parametrize("seed", [True, -1, 2**32, 1.5])
def test_lifecycle(seed):
    engine = m.H1Walk()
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
    if os.getenv("NYSSA_LIVE_HUMANOID_WALK") != "1":
        pytest.skip("requires native environment")
    e = m.H1Walk()
    try:
        e.load_task(m.profile())
        obs, info = e.reset(7)
        assert isinstance(obs, dict) and isinstance(info, dict)
        e.step(np.zeros(obs["action_space"]["shape"]))
        assert e.render().ndim == 3
    finally:
        e.close()
