import os
from unittest.mock import Mock

import numpy as np
import pytest

from nyssa_bench.engines import simpler_coke as m


def fixture():
    env = Mock()
    env.unwrapped.robot_uid = "google_robot_static"
    env.get_language_instruction.return_value = "pick can"
    raw = {"image": {"overhead_camera": {"rgb": np.zeros((3, 4, 3), np.uint8)}}}
    env.reset.return_value = (raw, {})
    env.step.side_effect = [(raw, 1, True, False, {}), (raw, 0, False, True, {})]
    env.action_space.contains.return_value = True
    e = m.GooglePick(lambda: env)
    e.load_task(m.profile())
    e.reset(3)
    return e, env


def command():
    return {
        "world_vector": [0.01, 0, 0],
        "rot_axangle": [0, 0.02, 0],
        "gripper": [1],
        "terminate_episode": [0],
    }


def test_transient():
    e, env = fixture()
    assert e.step(command())[2:4] == (False, False)
    np.testing.assert_allclose(env.step.call_args.args[0], [0.01, 0, 0, 0, 0.02, 0, 1])
    result = e.step(command())
    assert result[3] and not result[-1]["success"] and result[-1]["ever_success"]
    with pytest.raises(RuntimeError):
        e.step(command())
    e.close()
    env.close.assert_called_once()


def test_stop():
    e, _ = fixture()
    assert e.step({**command(), "terminate_episode": [1]})[2]


@pytest.mark.parametrize(
    "patch",
    [
        {"gripper": [2]},
        {"rot_axangle": [0]},
        {"world_vector": [np.inf] * 3},
        {"world_vector": [1e300, 0, 0]},
        {"terminate_episode": []},
        {"unknown": [0]},
    ],
)
def test_invalid(patch):
    e, env = fixture()
    with pytest.raises(ValueError):
        e.step({**command(), **patch})
    env.step.assert_not_called()


def test_wrong_robot():
    e, env = fixture()
    env.unwrapped.robot_uid = "widowx"
    with pytest.raises(ValueError):
        e.reset()
    assert e.env is None


@pytest.mark.parametrize("seed", [True, -1, 2**32, 1.5])
def test_lifecycle(seed):
    engine = m.GooglePick()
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
    if os.getenv("NYSSA_LIVE_SIMPLER_COKE") != "1":
        pytest.skip("requires native environment")
    e = m.GooglePick()
    try:
        e.load_task(m.profile())
        obs, info = e.reset(7)
        assert isinstance(obs, dict) and isinstance(info, dict)
        e.step(command())
        assert e.render().ndim == 3
    finally:
        e.close()
