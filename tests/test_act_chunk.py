from unittest.mock import Mock

import numpy as np
import pytest

from nyssa_bench.policies import act_chunk as m


@pytest.mark.parametrize("coeff", [0, 0.01, -0.5, 1000])
def test_alignment(coeff):
    p = Mock()
    e = m.ACTEnsemble(p, chunk_size=3, low=[0], high=[100], coefficient=coeff)
    e.reset()
    for t in range(7):
        p.predict_action_chunk.return_value = np.arange(3)[:, None] + 10 * t
        values = [10 * j + t - j for j in range(max(0, t - 2), t + 1)]
        w = -coeff * np.arange(len(values))
        assert e.act({})[0] == pytest.approx(
            np.average(values, weights=np.exp(w - w.max()))
        )
        assert len(e.plans) <= 3
    e.reset()
    assert e.act({})[0] == 60
    e.close()
    with pytest.raises(RuntimeError):
        e.reset()


@pytest.mark.parametrize("bad", [[1], [[2]], [[np.nan]], [[True]], [[[1]]]])
def test_bad(bad):
    p = Mock()
    p.predict_action_chunk.return_value = bad
    e = m.ACTEnsemble(p, chunk_size=1, low=[0], high=[1])
    e.reset()
    with pytest.raises(ValueError):
        e.act({})
    with pytest.raises(RuntimeError):
        e.act({})
