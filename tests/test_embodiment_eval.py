from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from nyssa_bench.core.task import TaskSpec
from nyssa_bench.policies import embodiment_eval as m


def binding(robot, n, done=True):
    spec = m.Interface(
        "pick",
        robot,
        (("cam", 2, 3),),
        ("j",),
        (("command", n, "rad"),),
        "open+",
        10,
        "seed",
    )
    engine, policy = Mock(), Mock()
    engine.reset.return_value = ({"cam": np.zeros((2, 3, 3), dtype=np.uint8)}, {})
    engine.interface.return_value = policy.interface.return_value = spec
    engine.step.return_value = (
        engine.reset.return_value[0],
        0,
        done,
        False,
        {"success": True},
    )
    policy.metadata.return_value = {"checkpoint_id": "a" * 64}
    policy.act.return_value = {"command": [0] * n}
    return (
        TaskSpec("pick", "test", robot, "scene", "test"),
        spec,
        lambda: engine,
        lambda: policy,
    )


def run(a, b):
    return m.evaluate([a, b], [0], checkpoint="a" * 64, limit=2)


def test_separate():
    a, b = binding("one", 1), binding("two", 2, False)
    x, y = run(a, b)["profiles"]
    assert x["success_rate"] == 1 and y["success_rate"] is None and y["observed"] == 0
    assert b[2]().step.call_count == 2
    with pytest.raises(ValueError):
        run(a, a)


@pytest.mark.parametrize(
    "change",
    [
        {"hz": 9},
        {"joints": ("k",)},
        {"gripper": "reverse"},
        {"reset": "random"},
        {"actions": (("command", 1, "deg"),)},
        {"cameras": (("other", 2, 3),)},
    ],
)
def test_mismatch(change):
    a = binding("one", 1)
    a[3]().interface.return_value = replace(a[1], **change)
    with pytest.raises(ValueError, match="interface"):
        run(a, binding("two", 1))
    a[2]().step.assert_not_called()
    for f in a[2:]:
        f().close.assert_called_once()


@pytest.mark.parametrize(
    "bad", [{"command": [np.nan]}, {"command": [1, 2]}, {"wrong": [1]}]
)
def test_actions(bad):
    a = binding("one", 1)
    a[3]().act.return_value = bad
    with pytest.raises(ValueError):
        run(a, binding("two", 1))
    a[2]().step.assert_not_called()
    a[3]().close.assert_called_once()


def test_invalid_engine_interface_does_not_open_policy():
    a = binding("one", 1)
    a[2]().interface.return_value = replace(a[1], hz=5)
    factory = Mock(side_effect=AssertionError("must not construct policy"))
    with pytest.raises(ValueError, match="engine interface"):
        run((*a[:3], factory), binding("two", 1))
    factory.assert_not_called()
    a[2]().close.assert_called_once()
