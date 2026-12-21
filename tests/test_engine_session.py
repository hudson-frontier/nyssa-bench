from unittest.mock import Mock

import numpy as np
import pytest

from nyssa_bench.engine_session import EngineSession


@pytest.mark.parametrize("flags", [(True, False), (False, True), (True, True)])
def test_guard(flags):
    engine = Mock()
    engine.reset.return_value = ({}, {})
    engine.step.side_effect = [
        ({}, np.float32(1), False, False, {}),
        ({}, 1, *flags, {}),
    ]
    with EngineSession(engine, Mock()) as s:
        with pytest.raises(RuntimeError):
            s.step(0)
        for seed in [True, -1, 1.5]:
            with pytest.raises(ValueError):
                s.reset(seed)
        s.reset(0)
        engine.reset.assert_called_once_with(seed=0)
        s.step(0)
        s.step(0)
        with pytest.raises(RuntimeError):
            s.step(0)
        s.reset()
    s.close()
    engine.close.assert_called_once()
    with pytest.raises(RuntimeError):
        s.reset()


@pytest.mark.parametrize(
    "bad",
    [
        (),
        ({}, True, False, False, {}),
        ({}, float("nan"), False, False, {}),
        ({}, 0, 1, False, {}),
        ([], 0, False, False, {}),
    ],
)
def test_bad_step(bad):
    e = Mock()
    e.reset.side_effect = [None, ({}, {})]
    e.step.return_value = bad
    with EngineSession(e, Mock()) as s:
        with pytest.raises(ValueError):
            s.reset()
        s.reset()
        with pytest.raises(
            TypeError if bad and isinstance(bad[0], list) else ValueError
        ):
            s.step(0)
        with pytest.raises(RuntimeError):
            s.step(0)


def test_load_failure():
    e = Mock()
    e.load_task.side_effect = LookupError
    with pytest.raises(LookupError), EngineSession(e, Mock()):
        pass
    e.close.assert_called_once()


@pytest.mark.parametrize("failure_phase", ["load", "body"])
def test_cleanup_failure_does_not_replace_primary_error(failure_phase):
    engine = Mock()
    engine.close.side_effect = RuntimeError("close failed")
    primary = LookupError("primary failure")
    if failure_phase == "load":
        engine.load_task.side_effect = primary
    with pytest.raises(LookupError) as caught, EngineSession(engine, Mock()):
        raise primary
    assert caught.value is primary
    if hasattr(primary, "add_note"):
        assert any("close failed" in note for note in primary.__notes__)
    engine.close.assert_called_once()
