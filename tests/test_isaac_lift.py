from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from nyssa_bench.engines import isaac_lift as m


def sample():
    env = Mock()
    obj = SimpleNamespace(data=SimpleNamespace(root_pos_w=np.array([[0.0, 0.0, 0.05]])))
    core = SimpleNamespace(
        num_envs=1,
        device="cpu",
        step_dt=0.02,
        physics_dt=0.01,
        max_episode_length=250,
        scene=Mock(),
        action_manager=SimpleNamespace(total_action_dim=8),
    )
    core.scene = type("Scene", (dict,), {})(object=obj)
    core.scene.env_origins = np.zeros((1, 3))
    env.unwrapped = core
    raw = {"policy": np.zeros((1, 4))}
    env.reset.return_value = (raw, {})
    env.render.return_value = "frame"
    e = m.IsaacLift(render=True, make=lambda *args: (env, lambda x: x))
    e.load_task(m.lift_task())
    e.reset(7)
    return e, env


@pytest.mark.parametrize(
    "z,done,cut,expected",
    [
        (0.19, False, False, (True, False)),
        (0.05, False, True, (False, True)),
        (0.21, True, False, (True, False)),
        (0.04, False, False, (False, False)),
    ],
)
def test_auto_reset(z, done, cut, expected):
    e, env = sample()

    def step(action):
        assert action.shape == (1, 8)
        env.unwrapped.nyssa_terminal_pose = np.array([[0, 0, z]])
        return (
            {"policy": np.ones((1, 4))},
            np.array([3.0]),
            np.array([done]),
            np.array([cut]),
            {},
        )

    env.step.side_effect = step
    obs, _, term, timeout, info = e.step(np.zeros(8))
    assert (term, timeout) == expected and info["success"] == (z > 0.15 and not done)
    assert bool(obs) == (not (done or cut))
    assert (e.render() is None) == (done or cut)
    if term or timeout:
        with pytest.raises(RuntimeError):
            e.step(np.zeros(8))


@pytest.mark.parametrize("bad", [[1] * 7, [np.nan] * 8, [2] * 8, [[0] * 8]])
def test_actions(bad):
    e, env = sample()
    with pytest.raises(ValueError):
        e.step(bad)
    env.step.assert_not_called()


def test_missing_evidence():
    e, env = sample()
    env.step.return_value = ({}, [1], [False], [True], {})
    with pytest.raises(RuntimeError, match="pre-reset"):
        e.step(np.zeros(8))
    e.close()
    e.close()
    env.close.assert_called_once()


def test_reset_and_nonterminal_steps_expose_independent_action_bounds():
    e, env = sample()
    observation, _ = e.reset(7)
    assert observation["action_space"]["shape"] == [8]
    assert observation["action_space"]["high"] == [1.0] * 8
    observation["action_space"]["low"][0] = 0

    def step(action):
        env.unwrapped.nyssa_terminal_pose = np.array([[0.0, 0.0, 0.05]])
        return {"policy": np.ones((1, 4))}, np.array([0.0]), [False], [False], {}

    env.step.side_effect = step
    next_observation, _, done, timeout, _ = e.step(np.zeros(8))
    assert not done and not timeout
    assert next_observation["action_space"]["low"] == [-1.0] * 8


def test_live():
    import os

    if os.getenv("NYSSA_LIVE_ISAAC") != "1":
        pytest.skip("requires Isaac Lab with cameras")
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(headless=True, enable_cameras=True)
    e = m.IsaacLift(render=True)
    try:
        e.load_task(m.lift_task())
        e.reset(7)
        e.step(np.zeros(8))
        assert e.render() is not None
    finally:
        e.close()
        launcher.app.close()
