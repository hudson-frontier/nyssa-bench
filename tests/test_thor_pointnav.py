import os
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from nyssa_bench.engines import thor_pointnav as m


def point(z):
    return {"x": 0.0, "y": 0.0, "z": z}


def event(z=0.0, ok=True, error="", yaw=0):
    return SimpleNamespace(
        frame=np.zeros((3, 4, 3), np.uint8),
        metadata={
            "agent": {"position": point(z), "rotation": {"y": yaw}},
            "lastActionSuccess": ok,
            "errorMessage": error,
            "actionReturn": [point(0), point(0.25)],
        },
    )


def fixture(monkeypatch):
    env = Mock()
    env.step.return_value = event()
    monkeypatch.setattr(m, "_path", lambda e, a, b: [a, b])
    e = m.ThorPointNav(lambda: env)
    e.load_task(m.profile())
    return e, env


def test_path(monkeypatch):
    e, env = fixture(monkeypatch)
    obs, _ = e.reset(1)
    np.testing.assert_allclose(obs["goal_right_forward_m"], [0, 0.25])
    env.step.return_value = event(ok=False, error="agent collided with wall")
    assert e.step("MoveAhead")[-1]["blocked"]
    env.step.return_value = event(0.25)
    e.step("MoveAhead")
    out = e.step("Stop")
    assert out[2] and out[-1]["spl"] == 1 and out[-1]["path_m"] == 0.25
    with pytest.raises(RuntimeError):
        e.step("Stop")
    e.close()
    env.stop.assert_called_once()


def test_zero_and_early_stop(monkeypatch):
    e, _ = fixture(monkeypatch)
    e.reset(0)
    assert e.step("Stop")[-1]["spl"] == 1
    e.reset(1)
    assert not e.step("Stop")[-1]["success"]


def test_timeout(monkeypatch):
    e, env = fixture(monkeypatch)
    e.reset(1)
    e.t = 199
    env.step.return_value = event(yaw=90)
    obs, _, done, cut, _ = e.step("RotateRight")
    assert cut and not done
    np.testing.assert_allclose(obs["goal_right_forward_m"], [-0.25, 0], atol=1e-9)


@pytest.mark.parametrize("cmd", ["RotateLeft", "MoveAhead"])
def test_error(monkeypatch, cmd):
    e, env = fixture(monkeypatch)
    e.reset(1)
    env.step.return_value = event(ok=False, error="bad parameters")
    with pytest.raises(RuntimeError):
        e.step(cmd)


def test_missing_route(monkeypatch):
    e, env = fixture(monkeypatch)
    monkeypatch.setattr(m, "_path", lambda *args: [])
    with pytest.raises(ValueError):
        e.reset(1)
    env.stop.assert_called_once()


def test_path_uses_native_target_vector():
    env = Mock()
    start, target = point(0), point(1)
    env.step.return_value = SimpleNamespace(
        metadata={"lastActionSuccess": True, "actionReturn": {"corners": [start, target]}}
    )
    assert m._path(env, start, target) == [start, target]
    env.step.assert_called_once_with(
        action="GetShortestPathToPoint", position=start, target=target, allowedError=0.1
    )


def test_navmesh_corners_and_agent_pose_use_different_heights():
    pose = np.array([-1.25, 0.901, -0.5])
    assert m._endpoint_aligned(np.array([-1.25, 0.005, -0.5]), pose)
    assert not m._endpoint_aligned(np.array([-1.5, 0.005, -0.5]), pose)
    assert not m._endpoint_aligned(np.array([-1.25, 3.005, -0.5]), pose)


@pytest.mark.parametrize("seed", [True, -1, 2**32, 1.5])
def test_lifecycle(seed):
    engine = m.ThorPointNav()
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
    if os.getenv("NYSSA_LIVE_THOR_POINTNAV") != "1":
        pytest.skip("requires native environment")
    e = m.ThorPointNav()
    try:
        e.load_task(m.profile())
        obs, info = e.reset(7)
        assert isinstance(obs, dict) and isinstance(info, dict)
        assert e.step("Stop")[2]
    finally:
        e.close()
