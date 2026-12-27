import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nyssa_bench.baselines.lerobot_diffusion import (
    ManiSkillDiffusionPolicy,
    PushTDiffusion,
    _push_t_checkpoint,
)
from nyssa_bench.baselines.push_t_features import PUSH_T, PUSH_T_LAYOUT, PushTHistory
from nyssa_bench.policies import robomimic_adapter
from nyssa_bench.policies.identity import file_digest
from nyssa_bench.policies.stack_tool_bc import PushTRoboMimicPolicy
from scripts import export_stack_tool_bc, train_peg_diffusion


def _state(x, size=6):
    return {
        "raw": {
            "agent": {"qpos": [0.1] * 7, "qvel": [0.2] * 7},
            "extra": {
                "tcp_pose": [x, 0, 0.01, 0, 1, 0, 0],
                "obj_pose": [0.1, 0, 0.02, 1, 0, 0, 0],
                "goal_pos": [-0.156, -0.1, 0.001],
            },
        },
        "action_space": {"type": "box", "shape": [size], "low": [-1] * size, "high": [1] * size},
    }


def _digest():
    return file_digest(Path(PushTHistory.encode.__code__.co_filename))


def test_push_t_history_only_advances_at_execution():
    pytest.importorskip("scipy")
    encoder = PushTHistory()
    first = encoder.encode(_state(0)["raw"])
    assert first.shape == (128,) and first.dtype == np.float32
    np.testing.assert_allclose(first[:14], [0.035] * 7 + [0.03] * 7)
    current = _state(0.02)["raw"]
    predicted = encoder.encode(current, advance=False)
    current["extra"]["success"] = True
    np.testing.assert_array_equal(predicted, encoder.encode(current))
    assert not np.array_equal(predicted, encoder.encode(current))
    invalid = _state(float("nan"))["raw"]
    with pytest.raises(ValueError, match="finite"):
        encoder.encode(invalid)


def test_push_t_bc_uses_six_outputs_and_clears_history(tmp_path, monkeypatch):
    pytest.importorskip("scipy")
    monkeypatch.delenv("NYSSA_ROBOMIMIC_FEATURE_DIM", raising=False)
    monkeypatch.delenv("NYSSA_ALLOW_TRAINING_SEED_EVAL", raising=False)
    (tmp_path / f"{PUSH_T}.pth").write_bytes(b"example")
    path = tmp_path / "task_robomimic_manifest.json"
    record = {
        "feature_layout": PUSH_T_LAYOUT, "features_sha256": _digest(), "training_episode_count": 1,
        "training_episode_seeds": [17],
        "action_transform": {"shape": [6], "low": [-1] * 6, "high": [1] * 6, "format": "nyssa-action-minmax-v1"},
    }
    manifest = {"tasks": {PUSH_T: record}, "feature_dim": 128, "format": "nyssa-task-robomimic-export-v3"}
    path.write_text(json.dumps(manifest))
    model = SimpleNamespace(_nyssa_flat_feature_dim=128, get_action=lambda obs: [0.25] * 6)
    monkeypatch.setattr(robomimic_adapter, "load_robomimic_checkpoint", lambda _: model)
    policy = PushTRoboMimicPolicy(checkpoint_dir=tmp_path)
    task = SimpleNamespace(task_id=PUSH_T, engine="maniskill")
    policy.prepare_identity([task])
    policy.reset(task, 8)
    np.testing.assert_array_equal(policy.act(_state(0)), [0.25] * 6)
    with pytest.raises(ValueError):
        policy.act(_state(0, size=7))
    with pytest.raises(RuntimeError, match="training source"):
        policy.reset(task, 2**32 + 17)
    with pytest.raises(RuntimeError, match="reset"):
        policy.act(_state(0))
    record["action_transform"].update(shape=[7], low=[-1] * 7, high=[1] * 7)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="6 normalized"):
        PushTRoboMimicPolicy(checkpoint_dir=tmp_path)


def test_push_t_diffusion_requires_the_trained_geometry_and_seeds():
    model = SimpleNamespace(config=SimpleNamespace(prediction_type="sample"))
    data = {
        "task": PUSH_T, "layout": PUSH_T_LAYOUT, "geometry_sha256": _digest(),
        "prediction_type": "sample", "sources": [{"training_seeds": [7, 8]}], "training_demos": 2,
    }
    assert _push_t_checkpoint(model, data).training_seeds == (7, 8)
    for change in ({"task": "maniskill_pick_cube"}, {"layout": "other"}, {"geometry_sha256": "a" * 64},
                   {"prediction_type": "epsilon"}, {"training_demos": 1}, {"sources": [{"training_seeds": [7, 7]}]}):
        with pytest.raises(ValueError, match="PushT"):
            _push_t_checkpoint(model, {**data, **change})


def test_push_t_diffusion_preserves_the_history_and_six_axis_prediction():
    torch = pytest.importorskip("torch")
    pytest.importorskip("scipy")

    class Sampler:
        width = 6

        def _prepare_global_conditioning(self, inputs):
            assert inputs["observation.state"].shape == (1, 2, 14)
            assert inputs["observation.environment_state"].shape == (1, 2, 114)
            return inputs

        def conditional_sample(self, count, *, global_cond, generator):
            return torch.arange(16, dtype=torch.float32).reshape(1, 16, 1).expand(count, 16, self.width) / 16

    sampler = Sampler()
    model = PushTDiffusion(SimpleNamespace(reset=lambda: None, diffusion=sampler), (17,))
    policy = ManiSkillDiffusionPolicy(model, {"checkpoint_sha256": {"model": 1}, "preprocessing_sha256": {}})
    assert policy.metadata()["action_dimension"] == 6
    assert policy.identity_artifacts()["preprocessing_sha256"]["push_t"]["encoder_sha256"] == _digest()
    task = SimpleNamespace(task_id=PUSH_T)
    model.reset(task=task, seed=22)
    model.observe(_state(0))
    committed = model.predict_action(_state(0.02))
    assert committed.shape == (4, 6)
    np.testing.assert_array_equal(committed[:, 0], np.arange(1, 5) / 16)
    plan, index = policy.last_action_prediction()
    assert np.shape(plan) == (16, 6) and index == 1
    model.observe(_state(0.02))
    np.testing.assert_array_equal(model.previous, model.last_plan["history"][1])
    with pytest.raises(ValueError, match="6 normalized"):
        model.predict_action(_state(0, size=7))
    sampler.width = 7
    with pytest.raises(ValueError, match="6-dimensional"):
        model.predict_action(_state(0))
    with pytest.raises(ValueError, match="overlaps the training seed schedule"):
        model.reset(task=task, seed=2**32 + 17)
    with pytest.raises(RuntimeError, match="reset"):
        model.predict_action(_state(0))


def test_push_t_bc_and_diffusion_use_same_observations_and_commands(tmp_path, monkeypatch):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("scipy")
    root = tmp_path / "bundle"
    recording = root / "accepted/input.h5"
    recording.parent.mkdir(parents=True)
    commands = np.arange(18, dtype=np.float32).reshape(3, 6) / 18
    states = [_state(i / 100)["raw"] for i in range(4)]
    with h5py.File(recording, "w") as file:
        row = file.create_group("traj_9")
        row["actions"] = commands
        for part, fields in states[0].items():
            for key in fields:
                row[f"obs/{part}/{key}"] = [state[part][key] for state in states]
    (root / "plan.json").write_text(json.dumps({"task_id": PUSH_T, "partition": "train"}))
    configuration = root / "configuration.json"
    mode = "pd_ee_delta_pose"
    configuration.write_text(json.dumps({mode: {"action_space": _state(0)["action_space"]}}))
    audit = root / "conversion-audit.json"
    audit.write_text(json.dumps({"sha256": {}}))
    batch = {
        "task_id": PUSH_T, "audit_sha256": file_digest(audit),
        "demonstrations": [{
            "recording_sha256": file_digest(recording), "trajectory_group": "traj_9",
            "control_steps": 3, "episode_seed": 75,
        }],
    }
    review = {"accepted": 1, "reference_sha256": "a" * 64, "batches": [batch]}
    for module in (train_peg_diffusion, export_stack_tool_bc):
        monkeypatch.setattr(module, "inventory", lambda *_: review)
    out = tmp_path / "bc"
    export_stack_tool_bc.export([root], out)
    windows, sources = train_peg_diffusion.push_t_windows([root])
    assert sources[0]["training_seeds"] == [75]
    history, labels = windows[0]
    assert history.shape == (3, 2, 128) and labels.shape == (3, 16, 6)
    with h5py.File(out / f"{PUSH_T}.hdf5") as file:
        group = file["data/demo_0"]
        np.testing.assert_array_equal(group["actions"][:], labels[:, 1])
        np.testing.assert_array_equal(group["obs/flat"][:], history[:, 1])
    assert PushTRoboMimicPolicy(checkpoint_dir=out).metadata()["training_seed_counts"] == {PUSH_T: 1}
    configuration.write_text(json.dumps({mode: {"action_space": _state(0, 7)["action_space"]}}))
    with pytest.raises(ValueError, match="6 normalized"):
        train_peg_diffusion.push_t_windows([root])
    with pytest.raises(ValueError, match="6 normalized"):
        export_stack_tool_bc.export([root], tmp_path / "wrong-width")
    assert not (tmp_path / "wrong-width").exists()
