from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from nyssa_bench.engines.libero_spatial import spatial_task
from nyssa_bench.policies import openpi_spatial as m


def obs(tick=0):
    return {
        "tick": tick,
        "instruction": "pick",
        "agentview_image": np.zeros((256, 256, 3), np.uint8),
        "robot0_eye_in_hand_image": np.ones((256, 256, 3), np.uint8),
        "robot0_eef_pos": [1, 2, 3],
        "robot0_gripper_qpos": [0, 0],
        "robot0_eef_quat": [0, 0, 0, 1],
    }


@pytest.mark.parametrize(
    "patch",
    [
        {"instruction": ""},
        {"agentview_image": None},
        {"robot0_eye_in_hand_image": np.zeros((3, 4, 3))},
        {"robot0_eef_quat": [0] * 4},
        {"robot0_eef_pos": [np.nan] * 3},
    ],
)
def test_invalid(patch):
    p = sample()
    with pytest.raises(RuntimeError):
        p.act(obs())
    with pytest.raises(ValueError):
        p.reset(replace(spatial_task(), robot="other"))
    p.reset(spatial_task())
    with pytest.raises(ValueError):
        p.act({**obs(), **patch})
    with pytest.raises(RuntimeError):
        p.act(obs())
    p.close()
    with pytest.raises(RuntimeError):
        p.reset(spatial_task())


def test_reset_and_prompt():
    p = sample()
    p.reset(spatial_task())
    p.act(obs())
    assert p.trace[-1]["emitted"] == 1
    with pytest.raises(ValueError):
        p.act({**obs(1), "instruction": "other"})
    p.reset(spatial_task())
    assert not p.queue and not p.trace


def sample(config="pi05_libero"):
    c = Mock()
    c.get_server_metadata.return_value = {"config": config, "revision": "r1"}
    c.infer.return_value = {"actions": np.zeros((10, 7))}
    return m.OpenPISpatial(
        c, config=config, revision="r1", resize=lambda x: x[:224, :224]
    )


@pytest.mark.parametrize("name", ["pi0_libero", "pi05_libero"])
def test_order(name):
    p = sample(name)
    p.reset(spatial_task())
    for tick in range(6):
        p.act(obs(tick))
    assert p.client.infer.call_count == 2
    msg = p.client.infer.call_args.args[0]
    assert (
        msg["observation/wrist_image"].min() == 1
        and msg["observation/image"].max() == 0
    )
    assert msg["observation/state"].shape == (8,)


def test_bad_reply():
    p = sample()
    p.reset(spatial_task())
    p.client.infer.return_value = {"actions": np.zeros((4, 7))}
    with pytest.raises(ValueError):
        p.act(obs())
    p.client.get_server_metadata.return_value = {}
    with pytest.raises(ValueError):
        p.reset(spatial_task())


def test_stale_tick_cannot_consume_a_queued_action():
    p = sample()
    p.reset(spatial_task())
    p.act(obs())
    with pytest.raises(ValueError, match="stale"):
        p.act(obs())
    assert p.trace[-1]["emitted"] == 1
