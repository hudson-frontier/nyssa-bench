from unittest.mock import Mock

import numpy as np
import pytest

from nyssa_bench.engines import robocasa365 as m


def sample(scene=m.TOAST):
    env = Mock(layout_id=1, style_id=1, action_spec=([-1], [1]))
    env.sim.data.ncon = 2
    env.get_ep_meta.return_value = {"lang": "make toast"}
    env._check_success.return_value = False
    raw = {k + "_image": np.zeros((128, 128, 3), np.uint8) for k in m.CAMERAS}
    env.reset.return_value = {**raw, "secret": 1}
    env.step.return_value = (raw, 0, False, {})
    e = m.KitchenEngine(
        Mock(return_value=env), Mock(side_effect=[{"closed": False}, {"closed": True}])
    )
    e.load_task(m.kitchen_task(scene))
    return e, env


@pytest.mark.parametrize("scene", [m.PICK, m.TOAST])
def test_native_outcome(scene):
    e, env = sample(scene)
    obs, _ = e.reset(4)
    assert "secret" not in obs["raw"] and e.make.call_args.kwargs["seed"] == 4
    first = e.step([0])[-1]
    env._check_success.return_value = True
    _, _, term, cut, last = e.step([1])
    assert term and not cut and last["success"]
    assert len(first["timeline"]) == 1 and last["timeline"][-1] == (2, "closed", True)
    with pytest.raises(RuntimeError):
        e.step([0])
    e.reset(4)
    assert not e.timeline
    env.close.assert_called_once()


def test_layout():
    e, env = sample()
    env.layout_id = 2
    with pytest.raises(ValueError):
        e.reset()
    env.close.assert_called_once()


def test_timeout():
    e, _ = sample()
    e.reset()
    e.t = e.max_steps - 1
    assert e.step([0])[2:4] == (False, True)


def test_kitchen_does_not_offer_inherited_partial_state():
    e, _ = sample()
    e.reset()
    assert e.get_state() == {}
    assert not e.state_restore_capability()["supported"]


@pytest.mark.parametrize("a", [[np.nan], [2], [], [True]])
def test_bounds(a):
    e, env = sample()
    e.reset()
    with pytest.raises(ValueError):
        e.step(a)
    env.step.assert_not_called()


@pytest.mark.parametrize("scene", [m.PICK, m.TOAST])
def test_live(scene):
    import os

    if os.getenv("NYSSA_LIVE_ROBOCASA") != "1":
        pytest.skip("opt in with NYSSA_LIVE_ROBOCASA=1")
    e = m.KitchenEngine()
    try:
        e.load_task(m.kitchen_task(scene))
        e.reset(7)
        e.step(np.zeros_like(e.low))
        assert e.render().shape == (128, 128, 3)
    finally:
        e.close()
