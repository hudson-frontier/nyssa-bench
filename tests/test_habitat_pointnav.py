import os
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from nyssa_bench.engines import habitat_pointnav as m


def fixture():
    env = Mock(episode_over=False)
    env.episodes = [SimpleNamespace(scene_id="test", episode_id="2")]
    env.sim.get_agent_state.return_value.position = [0, 0, 0]
    env.sim.previous_step_collided = False
    env.reset.return_value = env.step.return_value = {
        "rgb": np.zeros((3, 3, 3), np.uint8),
        "pointgoal_with_gps_compass": [1, 0],
        "secret": 1,
    }
    env.get_metrics.return_value = {"distance_to_goal": 1, "spl": 0, "success": 0}
    e = m.HabitatPointNav(lambda: env)
    e.load_task(m.profile())
    obs, _ = e.reset()
    assert "secret" not in obs
    return e, env


def test_navigation():
    e, env = fixture()
    env.sim.previous_step_collided = True
    assert e.step("move_forward")[-1]["collision"]
    env.sim.previous_step_collided = False
    env.sim.get_agent_state.return_value.position = [0, 0, -1]
    e.step("move_forward")
    env.get_metrics.return_value = {"distance_to_goal": 0, "spl": 1, "success": 1}
    _, r, done, cut, info = e.step("stop")
    assert (
        r == 1 and done and not cut and info["collisions"] == 1 and info["path_m"] == 1
    )
    with pytest.raises(RuntimeError):
        e.step("stop")
    e.close()
    env.close.assert_called_once()


def test_timeout():
    e, env = fixture()
    env.episode_over = True
    assert e.step("turn_left")[2:4] == (False, True)


def test_reset_rejects_a_native_episode_substitution():
    engine, env = fixture()

    def substitute():
        env.current_episode = SimpleNamespace(scene_id="different", episode_id="2")
        return env.step.return_value

    env.reset.side_effect = substitute
    with pytest.raises(ValueError, match="did not load the selected episode"):
        engine.reset(4)


@pytest.mark.parametrize(
    "bad", [{"distance_to_goal": np.inf}, {"success": 1}, {"spl": 0.1}]
)
def test_metrics(bad):
    e, env = fixture()
    env.get_metrics.return_value.update(bad)
    with pytest.raises(ValueError):
        e.step("move_forward")


def test_invalid():
    e, env = fixture()
    with pytest.raises(ValueError):
        e.step("teleport")
    env.step.assert_not_called()


@pytest.mark.parametrize("seed", [True, -1, 2**32, 1.5])
def test_lifecycle(seed):
    engine = m.HabitatPointNav()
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
    if os.getenv("NYSSA_LIVE_HABITAT_POINTNAV") != "1":
        pytest.skip("requires native environment")
    e = m.HabitatPointNav()
    try:
        e.load_task(m.profile())
        obs, info = e.reset(7)
        assert isinstance(obs, dict) and isinstance(info, dict)
        assert e.step("stop")[2]
    finally:
        e.close()
