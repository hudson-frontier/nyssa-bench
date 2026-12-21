from unittest.mock import Mock

import numpy as np
import pytest

from nyssa_bench.adapter_checks import ConformanceError, check_adapters


def engine():
    e = Mock()
    e.reset.return_value = ({"x": np.array([0])}, {})
    e.step.return_value = ({}, 0, False, True, {})
    return e


def policy():
    p = Mock()
    p.act.return_value = np.array([1.0])
    return p


def test_stops():
    engines = [engine(), engine()]
    assert check_adapters(Mock(side_effect=engines), policy, None) == 1
    for e in engines:
        e.step.assert_called_once()
        e.close.assert_called_once()


def test_tensor_observation():
    engines = [engine(), engine()]
    for e in engines:
        tensor = Mock()
        tensor.detach.return_value.cpu.return_value.numpy.return_value = np.array([1.0])
        e.reset.return_value = ({"raw": tensor}, {})
    assert check_adapters(Mock(side_effect=engines), policy, None) == 1


@pytest.mark.parametrize("stage", ["act", "step", "reset", "load_task"])
def test_release(stage):
    p, e = policy(), engine()
    getattr(p if stage == "act" else e, stage).side_effect = RuntimeError("oops")
    with pytest.raises(ConformanceError, match=stage.split("_")[0]):
        check_adapters(lambda: e, lambda: p, None)
    p.close.assert_called_once()
    e.close.assert_called_once()


def test_divergence():
    other = engine()
    other.step.return_value = ({}, 1, False, True, {})
    with pytest.raises(ConformanceError, match="run 2 step at step 1.*divergence"):
        check_adapters(Mock(side_effect=[engine(), other]), policy, None)


@pytest.mark.parametrize("key", ["success", "is_success", "success_once"])
def test_transition_outcome_divergence(key):
    first, second = engine(), engine()
    first.step.return_value = ({}, 0, False, True, {key: True})
    second.step.return_value = ({}, 0, False, True, {key: False})
    with pytest.raises(ConformanceError, match="run 2 step at step 1.*divergence"):
        check_adapters(Mock(side_effect=[first, second]), policy, None)


def test_outcomes_are_checked_without_requiring_identical_clock_metadata():
    first, second = engine(), engine()
    first.reset.return_value = ({}, {"success": False, "timestamp": 10})
    second.reset.return_value = ({}, {"success": False, "timestamp": 20})
    first.step.return_value = ({}, 0, False, True, {"success": True, "timestamp": 30})
    second.step.return_value = ({}, 0, False, True, {"success": True, "timestamp": 40})
    assert check_adapters(Mock(side_effect=[first, second]), policy, None) == 1
    second.reset.return_value = ({}, {"success": True, "timestamp": 20})
    with pytest.raises(ConformanceError, match="run 2 reset at step 0.*divergence"):
        check_adapters(Mock(side_effect=[first, second]), policy, None)


@pytest.mark.parametrize("bad", [np.nan, np.inf, None])
def test_actions(bad):
    p = policy()
    p.act.return_value = bad
    with pytest.raises(ConformanceError, match="act"):
        check_adapters(engine, lambda: p, None)


def test_constructor():
    e = engine()
    with pytest.raises(ConformanceError, match="construct policy"):
        check_adapters(lambda: e, Mock(side_effect=RuntimeError), None)
    e.close.assert_called_once()
