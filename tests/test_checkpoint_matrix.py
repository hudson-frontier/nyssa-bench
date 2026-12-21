from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from unittest.mock import Mock

import pytest

from nyssa_bench.core.episode import StepRecord
from nyssa_bench.policies import checkpoint_matrix as m
from nyssa_bench.policies.distributed_eval import evaluate


def setup(root):
    task = m.TaskSpec("pick", "sim", "arm", "scene", "desc")

    def pin(name):
        path = root / name
        path.mkdir()
        for f in m.REQUIRED:
            (path / f).write_text(name)
        return m.Checkpoint(path, "act", m.snapshot(path), "pick", "arm")

    return task, pin("a"), pin("b")


def episode(task, seed, policy):
    return m.EpisodeResult(
        task.task_id,
        0,
        seed,
        policy.win and seed == 1,
        None,
        {},
        steps=[StepRecord({}, [], 0, True, False, {})],
    )


def test_matched(tmp_path, monkeypatch):
    pair = setup(tmp_path)
    models = []

    def factory(root, **kwargs):
        model = Mock(win=root.name == "b")
        models.append(model)
        return model

    monkeypatch.setattr(m, "LocalCheckpoint", factory)
    matrix = m.Matrix([pair], [1, 2], episode)
    with ThreadPoolExecutor(2) as pool:
        rows = evaluate(matrix.jobs, matrix, pool)
    r = matrix.report(reversed(rows))["pick"]
    assert r["wins"] == 1 and r["success_delta"] == 0.5 and r["both_failed"] == 1
    for model in models:
        model.reset.assert_called_once()
        model.close.assert_called_once()
    for bad in (rows[:3], rows * 2):
        with pytest.raises(ValueError):
            matrix.report(bad)
    for row in rows:
        row["metrics"]["success"] = False
    assert matrix.report(rows)["pick"]["win_share_among_discordant_ci95"] is None


@pytest.mark.parametrize("fault", ["seed", "error", "empty"])
def test_cleanup(tmp_path, monkeypatch, fault):
    model = Mock()
    monkeypatch.setattr(m, "LocalCheckpoint", lambda *a, **kw: model)

    def bad(task, seed, policy):
        if fault == "error":
            raise RuntimeError
        ep = episode(task, seed, policy)
        if fault == "seed":
            ep.seed += 1
        else:
            ep.steps = []
        return ep

    matrix = m.Matrix([setup(tmp_path)], [1], bad)
    with pytest.raises((RuntimeError, ValueError)):
        matrix(matrix.jobs[0])
    model.close.assert_called_once()


def test_manifest(tmp_path):
    task, a, b = setup(tmp_path)
    for pair in [(task, a, a), (task, a, replace(b, robot="other"))]:
        with pytest.raises(ValueError):
            m.Matrix([pair], [1], episode)
    with pytest.raises(ValueError):
        m.Matrix([(task, a, b)], [1, 1], episode)
    matrix = m.Matrix([(task, a, b)], [1], episode)
    (a.root / "model.safetensors").write_text("changed")
    with pytest.raises(ValueError, match="manifest"):
        matrix(matrix.jobs[0])


def test_caller_and_rollout_cannot_modify_future_jobs(tmp_path, monkeypatch):
    task, a, b = setup(tmp_path)
    model = Mock(win=False)
    monkeypatch.setattr(m, "LocalCheckpoint", lambda *args, **kwargs: model)
    actions = []

    def rollout(task, seed, policy):
        actions.append(task.action.copy())
        task.action["controller"] = "modified"
        return episode(task, seed, policy)

    matrix = m.Matrix([(task, a, b)], [1, 2], rollout)
    task.action["controller"] = "outside"
    a.files.clear()
    for job in matrix.jobs:
        matrix(job)
    assert actions == [{}] * 4
