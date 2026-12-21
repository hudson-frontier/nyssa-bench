from unittest.mock import Mock

import pytest

from nyssa_bench.engine_capabilities import EngineCapabilities
from nyssa_bench.engines.mujoco_adapter import MuJoCoEngine


def test_real_unloaded_adapter():
    caps = EngineCapabilities(MuJoCoEngine())
    assert caps.lookup("state_restore").supported is False
    assert caps.lookup("camera").supported is None


def fake():
    e = Mock()
    e.state_restore_capability.return_value = {"supported": True, "captures_rng": False}
    e.failure_signal_capabilities.return_value = {"reward", "info.contact"}
    return e


def test_requirements():
    e = fake()
    c = EngineCapabilities(e, info={"contact": True})
    e.failure_signal_capabilities.assert_called_once_with(info={"contact": True})
    c.register({"rgb": True, "depth": False}, "scene spec")
    assert set(
        c.missing(["rgb", "depth", "unknown", "state_restore", "signal.info.contact"])
    ) == {"depth", "unknown"}
    assert c.lookup("depth").evidence == "scene spec"
    with pytest.raises(TypeError):
        c.missing("depth")


@pytest.mark.parametrize(
    "bad", [{"state_restore": True}, {"bad": 1}, {" ": False}, {"bad": None}]
)
def test_no_partial_update(bad):
    c = EngineCapabilities(fake())
    with pytest.raises(ValueError):
        c.register({"first": True, **bad}, "fixture")
    assert c.lookup("first").supported is None


def test_bad_engine():
    e = fake()
    e.state_restore_capability.return_value = {"supported": "no"}
    with pytest.raises(ValueError):
        EngineCapabilities(e)
