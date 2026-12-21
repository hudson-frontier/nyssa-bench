from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from nyssa_bench.engines import genesis_pick as m
from nyssa_bench.engines.genesis_adapter import GenesisEngine


def scene():
    robot = Mock()
    robot.get_joint.side_effect = lambda n: SimpleNamespace(
        dofs_idx_local=[m.JOINTS.index(n)]
    )
    robot.get_dofs_position.return_value = m.HOME.copy()
    cube = Mock()
    cube.get_pos.return_value = np.array(m.START)
    camera = Mock()
    camera.render.return_value = (np.zeros((256, 256, 3), np.uint8),)
    return m.PickCube(Mock(), robot, cube, camera, 1.0, "cpu")


def test_factory(monkeypatch):
    s = scene()
    monkeypatch.setattr(m, "make_scene", lambda task: s)
    e = GenesisEngine()
    e.load_task(m.pick_task())
    obs, info = e.reset(7)
    assert info["reset"] == "fixed" and len(obs["raw"]["joints"]) == 9
    assert obs["action_space"]["shape"] == [8]
    assert obs["action_space"]["low"] == [-1.0] * 8
    assert e.step([0] * 8)[2:4] == (False, False)
    assert s.scene.step.call_count == 2
    s.cube.get_pos.return_value = np.array([0.5, 0, 0.15])
    assert e.step([0] * 7 + [-1])[2:4] == (True, False)
    assert s.robot.control_dofs_position.call_args.args[0][-1] == 0
    assert e.render().shape == (256, 256, 3)
    e.close()
    e.close()
    s.scene.visualizer.destroy.assert_called_once()
    with pytest.raises(RuntimeError):
        e.step([0] * 8)


def test_reloading_releases_the_prior_scene(monkeypatch):
    first, second = scene(), scene()
    factory = Mock(side_effect=[first, second])
    monkeypatch.setattr(m, "make_scene", factory)
    engine = GenesisEngine()
    engine.load_task(m.pick_task())
    engine.load_task(m.pick_task())
    first.scene.visualizer.destroy.assert_called_once()
    second.scene.visualizer.destroy.assert_not_called()
    engine.close()
    assert engine.env is None
    second.scene.visualizer.destroy.assert_called_once()


@pytest.mark.parametrize("a", [[0] * 9, [np.nan] * 8, [-2] * 8, [True] * 8])
def test_invalid(a):
    s = scene()
    s.reset()
    with pytest.raises(ValueError):
        s.step(a)
    s.scene.step.assert_not_called()


def test_timeout():
    s = scene()
    s.reset()
    s.t = 249
    assert s.step(np.zeros(8))[2:4] == (False, True)
    s.cube.get_pos.return_value = np.zeros(3)
    with pytest.raises(ValueError):
        s.reset()


@pytest.mark.parametrize("friction", [False, -1, 0, 0.009, 5.01, np.inf, np.nan])
def test_friction(friction):
    with pytest.raises(ValueError):
        m.pick_task(friction)


def test_live():
    import os

    if os.getenv("NYSSA_LIVE_GENESIS") != "1":
        pytest.skip("set NYSSA_LIVE_GENESIS=1")
    import genesis as gs

    gs.init(backend=gs.cpu, seed=7)
    e = GenesisEngine()
    try:
        e.load_task(m.pick_task())
        e.reset(7)
        e.step(np.zeros(8))
        assert e.render().shape == (256, 256, 3)
    finally:
        e.close()
        gs.destroy()
