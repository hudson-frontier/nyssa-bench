from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from nyssa_bench.policies import lerobot_local as m


def fixture(root):
    for name in m.REQUIRED:
        content = (
            '{"steps":[{"registry_name":"device_processor"}]}'
            if name.startswith("policy_") else '{"type":"act"}'
        )
        (root / name).write_text(content, encoding="utf-8")
    model = Mock()
    model.config.action_feature.shape = (2,)
    model.config.input_features = {"state": SimpleNamespace(shape=(3,))}
    parts = (model, Mock(), Mock())
    infer = Mock(return_value=np.ones((1, 2)))
    return {
        "root": root,
        "expected": m.snapshot(root),
        "kind": "act",
        "task_id": "pick",
        "robot": "arm",
        "loader": lambda *args: (parts, infer),
    }


task = SimpleNamespace(task_id="pick", robot="arm")


@pytest.mark.parametrize("nested", [True, False])
def test_one_axis(tmp_path, nested):
    args = fixture(tmp_path)
    model = args["loader"]()[0][0]
    model.config.action_feature.shape = (1,)
    policy = m.LocalCheckpoint(**args)
    policy.reset(task)
    action = np.array([[0.25]])
    policy.infer.return_value = {"action": action} if nested else action
    result = policy.act({"state": np.ones((1, 3))})
    assert result.shape == (1,) and result[0] == 0.25
    assert type(m.normalize_action(action)) is float
    policy.close()


@pytest.mark.parametrize("value", [0.25, np.ones(1), np.ones((2, 1)), np.array([[np.nan]])])
def test_one_axis_requires_finite_batch(tmp_path, value):
    args = fixture(tmp_path)
    args["loader"]()[0][0].config.action_feature.shape = (1,)
    policy = m.LocalCheckpoint(**args)
    policy.reset(task)
    policy.infer.return_value = value
    with pytest.raises(ValueError, match="malformed"):
        policy.act({"state": np.ones((1, 3))})
    with pytest.raises(RuntimeError, match="reset"):
        policy.act({})
    policy.close()


def test_local(tmp_path):
    args = fixture(tmp_path)
    p = m.LocalCheckpoint(**args)
    p.reset(task)
    for part in p.parts:
        part.reset.assert_called_once()
    assert p.act({"state": np.ones((1, 3))}).shape == (2,)
    p.close()
    with pytest.raises(RuntimeError):
        p.reset(task)


@pytest.mark.parametrize("name", sorted(m.REQUIRED))
def test_modified(tmp_path, name):
    args = fixture(tmp_path)
    (tmp_path / name).write_text("changed")
    with pytest.raises(ValueError):
        m.LocalCheckpoint(**args)


@pytest.mark.parametrize(
    "reply", [np.zeros(2), np.zeros((2, 2)), np.full((1, 2), np.nan)]
)
def test_bad_output(tmp_path, reply):
    p = m.LocalCheckpoint(**fixture(tmp_path))
    p.reset(task)
    p.infer.return_value = reply
    with pytest.raises(ValueError):
        p.act({"state": np.ones((1, 3))})
    with pytest.raises(RuntimeError):
        p.act({})


def test_bad_batch(tmp_path):
    p = m.LocalCheckpoint(**fixture(tmp_path))
    p.reset(task)
    with pytest.raises(ValueError):
        p.act({"state": np.ones((2, 3))})
    p.infer.assert_not_called()


def test_processor_state_must_belong_to_verified_snapshot(tmp_path):
    args = fixture(tmp_path)
    processor = tmp_path / "policy_preprocessor.json"
    processor.write_text(
        '{"steps":[{"registry_name":"normalizer_processor","state_file":"../other.safetensors"}]}',
        encoding="utf-8",
    )
    args["expected"] = m.snapshot(tmp_path)
    with pytest.raises(ValueError, match="local, verified"):
        m.LocalCheckpoint(**args)
