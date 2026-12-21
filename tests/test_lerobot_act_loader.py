from __future__ import annotations

import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pytest

from nyssa_bench.baselines import lerobot_bc
from nyssa_bench.policies.lerobot_adapter import LeRobotPolicy


def test_missing_lerobot_extra_has_an_installation_error(tmp_path, monkeypatch):
    def missing(_name):
        raise PackageNotFoundError("lerobot")

    monkeypatch.setattr(lerobot_bc, "version", missing)
    with pytest.raises(RuntimeError, match=r"nyssa-bench\[lerobot\]"):
        lerobot_bc.load_lerobot_policy(tmp_path)


def test_legacy_act_min_max_preserves_constant_action_dimensions():
    bounds = ("MIN_MAX", np.array([3.0, 0.0]), np.array([3.0, 4.0]))
    np.testing.assert_array_equal(lerobot_bc._transform_legacy_act(np.array([3.0, 0.0]), bounds), [-1, -1])
    np.testing.assert_array_equal(lerobot_bc._transform_legacy_act(np.array([1.0, 1.0]), bounds, inverse=True), [3, 4])


def test_native_act_matches_upstream_and_clears_chunk_on_reset(monkeypatch):
    checkpoint = os.environ.get("NYSSA_TEST_ACT_CHECKPOINT")
    if not checkpoint:
        pytest.skip("set NYSSA_TEST_ACT_CHECKPOINT to the pinned native ACT fixture")
    if version("lerobot") != "0.3.3":
        pytest.skip("this comparison needs the upstream LeRobot 0.3.3 policy")

    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    path = Path(checkpoint)
    torch.manual_seed(17)
    monkeypatch.setenv("NYSSA_LEROBOT_POLICY_PATH", str(path))
    monkeypatch.delenv("NYSSA_LEROBOT_POLICY", raising=False)
    adapter = LeRobotPolicy()
    config = PreTrainedConfig.from_pretrained(path, local_files_only=True)
    config.pretrained_backbone_weights = None
    upstream = ACTPolicy.from_pretrained(path, config=config, local_files_only=True, strict=True)
    rng = np.random.default_rng(17)
    raw = {name: rng.random(feature.shape, dtype=np.float32) for name, feature in config.input_features.items()}
    batch = {name: torch.as_tensor(value, device=config.device)[None] for name, value in raw.items()}
    # The first prediction fills ACT's queue. Check the next action, then reset
    # while the queue still has actions and verify that prediction starts over.
    upstream.reset()
    adapter.reset()
    expected = upstream.select_action(batch)[0].cpu().numpy()
    observed = adapter.act({"raw": raw})
    np.testing.assert_allclose(observed, expected, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(adapter.act({"raw": raw}), upstream.select_action(batch)[0].cpu().numpy(), atol=1e-6, rtol=1e-6)
    adapter.reset()
    np.testing.assert_allclose(adapter.act({"raw": raw}), expected, atol=1e-6, rtol=1e-6)
    with pytest.raises(ValueError, match="live action dimension"):
        adapter.act({"raw": raw, "action_space": {"shape": [7]}})
    visual = next(name for name in raw if "images" in name)
    with pytest.raises(ValueError, match="requires finite values with shape"):
        adapter.act({"raw": {**raw, visual: raw[visual].transpose(1, 2, 0)}})
    with pytest.raises(ValueError, match="missing feature"):
        adapter.act({"raw": {name: value for name, value in raw.items() if name != visual}})


def test_legacy_act_on_lerobot_071(monkeypatch):
    checkpoint = os.environ.get("NYSSA_TEST_ACT_CHECKPOINT")
    if not checkpoint or version("lerobot") != "0.7.1":
        pytest.skip("needs LeRobot 0.7.1 and the pinned 0.3.3 ACT checkpoint")

    import torch

    torch.set_num_threads(2)
    monkeypatch.setenv("NYSSA_LEROBOT_POLICY_PATH", checkpoint)
    monkeypatch.delenv("NYSSA_LEROBOT_POLICY", raising=False)
    adapter = LeRobotPolicy()
    metadata = adapter.metadata()
    rng = np.random.default_rng(17)
    raw = {name: rng.random(shape, dtype=np.float32) for name, shape in metadata["input_features"].items()}
    adapter.reset()
    first, second = (adapter.act({"raw": raw}) for _ in range(2))
    assert not np.array_equal(first, second)
    assert first.shape == (14,) and np.isfinite(first).all()
    adapter.reset()
    np.testing.assert_allclose(adapter.act({"raw": raw}), first, atol=1e-6, rtol=1e-6)
    assert metadata["lerobot_version"] == "0.7.1"
    identity = adapter.identity_artifacts()
    assert identity["preprocessing_sha256"]["statistics_sha256"] == identity["checkpoint_sha256"]["weights_sha256"]
