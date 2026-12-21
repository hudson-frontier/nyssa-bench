import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import pytest

from nyssa_bench.policies import resume_eval as m


def work(c):
    return {"case": c, "metrics": {"score": c.seed}}


def schedule(root, n=7, rev="v1"):
    return m.Schedule(
        root,
        [m.Episode("pick", i, "frozen") for i in range(n)],
        world_size=2,
        batch_size=2,
        revision=rev,
    )


def test_resume(tmp_path):
    s = schedule(tmp_path)

    def fail(c):
        if c.seed == 4:
            raise RuntimeError("interrupted")
        return work(c)

    with ThreadPoolExecutor(2) as pool:
        with pytest.raises(RuntimeError):
            s.run(0, fail, pool, limit=1)
        s = schedule(tmp_path)
        assert s.run(0, work, pool) == 2
        with pytest.raises(ValueError, match="missing"):
            s.collect()
        assert s.run(1, work, pool) == 3
        assert s.run(0, fail, pool) == 0
        assert [r["metrics"]["score"] for r in s.collect()] == list(range(7))
    with pytest.raises(ValueError):
        schedule(tmp_path, rev="v2")
    path = next(tmp_path.glob("rank-*.json"))
    data = json.loads(path.read_bytes())
    data["payload"]["metrics"][0]["score"] = -1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="digest"):
        s.collect()


def test_process(tmp_path):
    s = schedule(tmp_path, 1)
    with ProcessPoolExecutor(1) as pool:
        assert s.run(1, work, pool) == 0
        assert s.run(0, work, pool) == 1
    assert len(s.collect()) == 1


@pytest.mark.parametrize("rank", [-1, 2, True])
def test_rank(tmp_path, rank):
    with pytest.raises(ValueError):
        schedule(tmp_path).run(rank, work, None)


def test_conflict(tmp_path):
    path = tmp_path / "record"
    m._publish(path, b"old")
    with pytest.raises(ValueError):
        m._publish(path, b"new")
    assert path.read_bytes() == b"old"


def test_changed_plan_is_rejected_before_work_or_collection(tmp_path):
    s = schedule(tmp_path)
    (tmp_path / "plan.json").write_text("{}")
    with pytest.raises(ValueError, match="plan changed"):
        s.run(0, work, None)
    with pytest.raises(ValueError, match="plan changed"):
        s.collect()
