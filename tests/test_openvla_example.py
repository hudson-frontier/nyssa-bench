from importlib import import_module
from unittest.mock import Mock

import numpy as np
import pytest


def test_openvla_example_uses_the_configured_adapter(monkeypatch, tmp_path):
    monkeypatch.delenv("NYSSA_OPENVLA_POLICY", raising=False)
    example = import_module("examples.run_openvla_policy")
    runner = Mock()
    monkeypatch.setattr(example, "PolicyRunner", runner)
    with pytest.raises(RuntimeError, match="NYSSA_OPENVLA_POLICY"):
        example.main()
    runner.assert_not_called()

    factory = tmp_path / "policy.py"
    factory.write_text("def create_policy():\n    return lambda obs: obs['action']\n", encoding="utf-8")
    monkeypatch.setenv("NYSSA_OPENVLA_POLICY", f"{factory}:create_policy")
    example.main()
    policy = runner.call_args.kwargs["policy"]
    np.testing.assert_array_equal(policy.act({"action": [0.1, -0.1]}), [0.1, -0.1])
    runner.return_value.evaluate.assert_called_once()
    assert runner.return_value.evaluate.call_args.args[0].suite_id == "maniskill_smoke_v0"
