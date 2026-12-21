from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from nyssa_bench.engines.libero_spatial import spatial_task
from nyssa_bench.policies import openvla_spatial as m


def obs():
    return {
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
        p.act({**obs(), "instruction": "other"})
    p.reset(spatial_task())
    assert not p.queue and not p.trace


def sample(oft=False):
    return m.OpenVLASpatial(
        Mock(return_value=np.zeros((8, 7) if oft else 7)),
        lambda x, size: x[:224, :224],
        revision="r",
        key="libero_spatial",
        oft=oft,
        horizon=4 if oft else 1,
    )


@pytest.mark.parametrize("oft", [True, False])
def test_views(oft):
    p = sample(oft)
    assert p.metadata()["oft"] == oft
    p.reset(spatial_task())
    assert p.act(obs())[-1] == 1
    p.act(obs())
    assert p.predict.call_count == (1 if oft else 2)
    data, prompt = p.predict.call_args.args
    assert ("wrist_image" in data) == oft and prompt == "pick"
    assert data["state"].shape == (8,)
    if oft:
        assert data["wrist_image"].min() == 1


def test_wrong_stats():
    with pytest.raises(ValueError):
        m.OpenVLASpatial(None, None, revision="r", key="libero_goal")
    p = sample()
    p.predict.return_value = [0] * 6 + [2]
    p.reset(spatial_task())
    with pytest.raises(ValueError):
        p.act(obs())


def test_native_rejects_remote_model_id_before_importing_upstream():
    with pytest.raises(ValueError, match="local checkpoint directory"):
        m.OpenVLASpatial.native("openvla/openvla-7b", "r")


def test_bad_resize_does_not_reach_model():
    p = sample()
    p.resize = lambda x, size: x
    p.reset(spatial_task())
    with pytest.raises(ValueError, match="resized"):
        p.act(obs())
    p.predict.assert_not_called()
