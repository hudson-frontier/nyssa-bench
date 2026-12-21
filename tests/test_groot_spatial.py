from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from nyssa_bench.engines.libero_spatial import spatial_task
from nyssa_bench.policies import groot_spatial as m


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


from types import SimpleNamespace


def sample():
    c = Mock()
    p = m.GrootSpatial(c, embodiment="LIBERO_PANDA", revision="spatial-v1")
    c.get_modality_config.return_value = {
        k: SimpleNamespace(
            modality_keys=v, delta_indices=list(range(8)) if k == "action" else [0]
        )
        for k, v in {
            "video": ["wrist_image", "image"],
            "language": [p.language],
            "action": p.axes,
            "state": p.axes,
        }.items()
    }
    c.get_action.return_value = (
        {"action." + k: np.zeros((1, 8, 1)) for k in p.axes},
        {},
    )
    return p


def test_contract():
    p = sample()
    p.reset(spatial_task())
    assert p.act(obs())[-1] == 1
    r = p.client.get_action.call_args.args[0]
    assert r["state.gripper"].shape == (1, 1, 2) and r["video.image"].shape == (
        1,
        1,
        256,
        256,
        3,
    )
    assert r["video.wrist_image"].min() == 1
    p.client.get_modality_config.return_value["state"].delta_indices = [-1, 0]
    with pytest.raises(ValueError):
        p.reset(spatial_task())


def test_bad_actions():
    p = sample()
    p.reset(spatial_task())
    p.client.get_action.return_value[0]["action.x"] = np.zeros((1, 1, 1))
    with pytest.raises(ValueError):
        p.act(obs())
    with pytest.raises(ValueError):
        m.GrootSpatial(Mock(), embodiment="other", revision="v")
