from types import SimpleNamespace as NS

import numpy as np
import pytest

from nyssa_bench.research import risk_calibration as m


def row(seed, x, y, contract="a"):
    return NS(
        prediction=NS(
            task_id="t",
            episode_index=0,
            episode_seed=seed,
            environment_step=0,
            monitor_id="m",
            contract_sha256=contract,
            failure_risk=x,
        ),
        outcome=NS(
            status="observed" if y is not None else "censored", failure_within_horizon=y
        ),
    )


def test_pooled():
    train = [
        row(0, 0.2, True),
        row(1, 0.2, False),
        row(2, 0.4, False),
        row(3, 0.6, True),
        row(4, 0.8, None),
    ]
    r = m.evaluate(train, [row(5, 0, False), row(6, 1, True)])
    assert r["knots"] == [(0.4, 1 / 3), (0.6, 1)]
    assert r["raw_brier"] == 0 and r["calibrated_brier"] == pytest.approx(1 / 18)
    assert r["excluded_fit"] == 1


@pytest.mark.parametrize(
    "test",
    [
        [],
        [row(0, 0.2, True)],
        [row(1, 0.3, False, "b")],
        [row(2, np.nan, True)],
        [row(1, 0.2, None)],
        [row(1, 0.5, True)] * 2,
    ],
)
def test_invalid(test):
    with pytest.raises(ValueError):
        m.evaluate([row(0, 0.1, False)], test)
