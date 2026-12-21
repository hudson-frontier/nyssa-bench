from concurrent.futures import Future, ThreadPoolExecutor
from unittest.mock import Mock

import numpy as np
import pytest

from nyssa_bench.policies import distributed_eval as m

jobs = [m.Episode("task", n, "v1") for n in range(8)]


def worker(c):
    return {"case": c, "metrics": {"score": c.seed}}


def test_order():
    with ThreadPoolExecutor(3) as pool:
        assert [r["case"] for r in m.evaluate(jobs, worker, pool, limit=2)] == jobs
        assert not m.evaluate([], worker, pool)
        with pytest.raises(ValueError):
            m.evaluate(jobs * 2, worker, pool)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {"case": jobs[1], "metrics": {"x": 1}},
        {"case": jobs[0], "metrics": {"x": np.nan}},
    ],
)
def test_invalid(bad):
    with ThreadPoolExecutor(1) as pool, pytest.raises(ValueError):
        m.evaluate(jobs[:1], lambda _: bad, pool)


def test_stalled():
    pool = Mock()
    f = Future()
    pool.submit.return_value = f
    with pytest.raises(TimeoutError):
        m.evaluate(jobs, worker, pool, limit=1, timeout=0.001)
    assert f.cancelled() and pool.submit.call_count == 1


def test_error():
    with ThreadPoolExecutor(1) as pool, pytest.raises(ZeroDivisionError):
        m.evaluate(jobs, lambda _: 1 / 0, pool)
