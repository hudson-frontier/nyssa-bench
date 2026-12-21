import os
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from nyssa_bench.engines import robotwin_handover as m


def sample():
    e = Mock(take_action_cnt=0, step_lim=3, eval_success=False)
    e.check_success.return_value = False
    e.robot.get_left_arm_jointState.return_value = [0, 1]
    e.robot.get_right_arm_jointState.return_value = [0, 0, 1]
    for side in ("left", "right"):
        joint = Mock()
        joint.child_link.get_name.return_value = side
        setattr(e.robot, side + "_gripper", [(joint, 1, 0)])
    e.get_obs.return_value = {
        "joint_action": {
            "left_arm": [0],
            "right_arm": [0, 0],
            "left_gripper": 0,
            "right_gripper": 1,
        },
        "observation": {"head_camera": {"rgb": np.zeros((2, 2, 3), np.uint8)}},
    }
    e.take_action.side_effect = lambda *a, **k: setattr(
        e, "take_action_cnt", e.take_action_cnt + 1
    )
    h = m.Handover(lambda seed: e)
    h.load_task(m.profile())
    h.reset()
    return h, e


def test_transfer():
    h, e = sample()
    for i, sides in enumerate([["left"], ["left", "right"], ["right"]]):
        e.scene.get_contacts.return_value = [
            NS(points=[1], bodies=[NS(entity=NS(name=n)) for n in ("box", side)])
            for side in sides
        ]
        result = h.step({"left": (i, [1, 0]), "right": (i, [2, 3, 1])})
    assert result[3] and not result[2] and result[-1]["handoff_ticks"] == [1, 2, 3]
    np.testing.assert_array_equal(e.take_action.call_args.args[0], [1, 0, 2, 3, 1])
    with pytest.raises(RuntimeError):
        h.step(None)
    h.close()
    e.close_env.assert_called_once()


@pytest.mark.parametrize(
    "packet", [(1, [0, 1]), (0, [0, 2]), (0, [np.nan, 0]), (0, [1])]
)
def test_reject(packet):
    h, e = sample()
    with pytest.raises(ValueError):
        h.step({"left": packet, "right": (0, [0, 0, 1])})
    e.take_action.assert_not_called()


@pytest.mark.parametrize("action", [None, {"left": (0, [0, 1])},
                                    {"left": (0, [0, 1]), "right": (0, [0, 0, 1]), "other": None},
                                    {"left": 0, "right": (0, [0, 0, 1])}])
def test_rejects_malformed_or_extra_arm_packets(action):
    h, e = sample()
    with pytest.raises(ValueError):
        h.step(action)
    e.take_action.assert_not_called()


@pytest.mark.parametrize("seed", [True, -1, 2**32, 1.5])
def test_lifecycle(seed):
    engine = m.Handover()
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
    if os.getenv("NYSSA_LIVE_ROBOTWIN_HANDOVER") != "1":
        pytest.skip("requires native environment")
    e = m.Handover()
    try:
        e.load_task(m.profile())
        obs, _info = e.reset(7)
        e.step({s: (0, obs[s]) for s in ("left", "right")})
        assert e.render() is not None
    finally:
        e.close()
