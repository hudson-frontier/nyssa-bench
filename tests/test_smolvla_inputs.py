from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from nyssa_bench.policies import smolvla_inputs as m

task = SimpleNamespace(task_id="pick", robot="arm")


def fixture():
    p = m.SmolInputs(
        Mock(),
        task_id="pick",
        robot="arm",
        state_size=2,
        cameras={
            "observation.images.camera1": "front",
            "observation.images.camera2": "wrist",
        },
    )
    p.reset(task)
    return p, {
        "tick": 0,
        "state": [1, 2],
        "instruction": "pick",
        "frames": {
            name: {"tick": 0, "rgb": np.full((3, 4, 3), v, np.uint8)}
            for name, v in [("wrist", 255), ("front", 0)]
        },
    }


def test_batch():
    p, x = fixture()
    p.act(x)
    data = p.policy.act.call_args.args[0]
    assert data["task"] == ["pick"] and data["observation.images.camera1"].shape == (
        1,
        3,
        3,
        4,
    )
    assert (
        data["observation.images.camera2"].min() == 1
        and data["observation.images.camera1"].max() == 0
    )
    with pytest.raises(ValueError):
        p.act(x)
    p.reset(task)
    p.act(x)
    p.close()
    with pytest.raises(RuntimeError):
        p.reset(task)


@pytest.mark.parametrize(
    "patch", [{"instruction": " "}, {"tick": 1}, {"state": [np.nan, 1]}, {"state": [1]}]
)
def test_bad(patch):
    p, x = fixture()
    with pytest.raises(ValueError):
        p.act({**x, **patch})
    p.policy.act.assert_not_called()


def test_stale():
    p, x = fixture()
    x["frames"]["wrist"]["tick"] = -1
    with pytest.raises(ValueError):
        p.act(x)
    with pytest.raises(ValueError):
        p.reset(SimpleNamespace(task_id="pick", robot="other"))
