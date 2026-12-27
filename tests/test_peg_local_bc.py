import json
from types import SimpleNamespace

import numpy as np
import pytest

from nyssa_bench.baselines.peg_alignment import encode_peg, geometry_digest
from nyssa_bench.baselines.peg_local import local_inputs, local_labels
from nyssa_bench.engines.maniskill_peg import PEG_TASK
from nyssa_bench.policies import robomimic_adapter
from nyssa_bench.policies.identity import file_digest
from nyssa_bench.policies.peg_local_bc import LocalPegRoboMimicPolicy
from scripts.fit_peg_local import fit


def _observation():
    return {
        "raw": {
            "agent": {"qpos": [0.0] * 7 + [0.02, 0.02], "qvel": [0.0] * 9},
            "extra": {
                "peg_pose": [0.2, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0],
                "tcp_pose": [0.14, 0.0, 0.10, 1.0, 0.0, 0.0, 0.0],
                "box_hole_pose": [0.4, 0.0, 0.10, 1.0, 0.0, 0.0, 0.0],
                "peg_half_size": [0.10, 0.02, 0.02], "box_hole_radius": [0.023],
            },
        },
        "action_space": {"type": "box", "shape": [7], "low": [-1.0] * 7, "high": [1.0] * 7},
    }


def test_local_axes_rotate_commands_and_preserve_gripper():
    obs = _observation()["raw"]
    for key in ("peg_pose", "tcp_pose", "box_hole_pose"):
        x, y, z, *_ = obs["extra"][key]
        obs["extra"][key] = [-y, x, z, 1, 0, 0, 1]
    mask, design, frames = local_inputs(encode_peg(obs, layout="clearance-v3"))
    assert mask.tolist() == [True] and design.shape == (1, 19)
    commands = np.array([[0.2, 0.1, 0, 0.3, 0.4, 0, -1]])
    labels = local_labels(commands, frames)
    np.testing.assert_allclose(labels[0], [0.1, -0.2, 0, 0.4, -0.3, 0, -1], atol=1e-6)
    for start in (0, 3):
        np.testing.assert_allclose(frames[0] @ labels[0, start:start+3], commands[0, start:start+3], atol=1e-6)


def _export(tmp_path, monkeypatch):
    h5py = pytest.importorskip("h5py")
    monkeypatch.delenv("NYSSA_ROBOMIMIC_FEATURE_DIM", raising=False)
    monkeypatch.delenv("NYSSA_ALLOW_TRAINING_SEED_EVAL", raising=False)
    model = SimpleNamespace(_nyssa_flat_feature_dim=128, get_action=lambda obs: [0.25] * 7)
    monkeypatch.setattr(robomimic_adapter, "load_robomimic_checkpoint", lambda _: model)
    (tmp_path / f"{PEG_TASK}.pth").write_bytes(b"base policy")
    path = tmp_path / f"{PEG_TASK}.hdf5"
    with h5py.File(path, "w") as h:
        demo = h.create_group("data/demo_0")
        demo.attrs.update(task_id=PEG_TASK, episode_seed=73)
        demo["actions"] = np.tile([0.1, 0, 0, 0, 0, 0, -1], (74, 1))
        demo["obs/flat"] = np.tile(encode_peg(_observation()["raw"], layout="clearance-v3"), (74, 1))
    manifest = tmp_path / "task_robomimic_manifest.json"
    manifest.write_text(json.dumps({
        "format": "nyssa-task-robomimic-export-v3",
        "tasks": {PEG_TASK: {
            "feature_layout": "clearance-v3", "features_sha256": geometry_digest("clearance-v3"),
            "dataset_sha256": file_digest(path), "training_episode_seeds": [73], "training_episode_count": 1,
            "action_transform": {"format": "nyssa-action-minmax-v1", "shape": [7], "low": [-1] * 7, "high": [1] * 7},
        }},
    }))
    head = tmp_path / "local.json"
    fit(tmp_path, head)
    return head, manifest


def test_peg_fit_and_reset_bind_both_models(tmp_path, monkeypatch):
    head, manifest = _export(tmp_path, monkeypatch)
    assert json.loads(head.read_bytes())["samples"] == 70
    with pytest.raises(FileExistsError):
        fit(tmp_path, head)
    policy = LocalPegRoboMimicPolicy(checkpoint_dir=tmp_path, head=head)
    task = SimpleNamespace(task_id=PEG_TASK, engine="maniskill")
    obs = _observation()
    with pytest.raises(RuntimeError, match="reset"):
        policy.act(obs)
    policy.reset(task, 74)
    np.testing.assert_allclose(policy.act(obs), [0.1, 0, 0, 0, 0, 0, -1], atol=1e-3)
    assert policy.identity_artifacts()["checkpoint_sha256"]["local_regression"] == file_digest(head)
    obs["raw"]["agent"]["qpos"][-2:] = [0, 0]
    np.testing.assert_array_equal(policy.act(obs), np.full(7, 0.25))
    with pytest.raises(ValueError, match="bounds"):
        policy.act({**_observation(), "action_space": {**obs["action_space"], "high": [2] * 7}})
    with pytest.raises(RuntimeError, match="training source"):
        policy.reset(task, 73 + 2**32)
    with pytest.raises(RuntimeError, match="reset"):
        policy.act(_observation())
    manifest.write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        policy.prepare_identity([task])


@pytest.mark.parametrize("key", ["manifest_sha256", "layout", "encoder_sha256", "weights"])
def test_peg_rejects_mismatched_local_head(tmp_path, monkeypatch, key):
    head, _ = _export(tmp_path, monkeypatch)
    payload = json.loads(head.read_bytes())
    payload[key] = [[0.0]] if key == "weights" else "invalid"
    head.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="local peg"):
        LocalPegRoboMimicPolicy(checkpoint_dir=tmp_path, head=head)
    (tmp_path / f"{PEG_TASK}.hdf5").write_bytes(b"replaced")
    with pytest.raises(ValueError, match="unchanged"):
        fit(tmp_path, tmp_path / "other.json")
