import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nyssa_bench.baselines.push_cube import PUSH_LAYOUT, PushCubeHistory
from nyssa_bench.policies import robomimic_adapter
from nyssa_bench.policies.identity import file_digest
from nyssa_bench.policies.push_cube_bc import TASK_ID, PushCubeRoboMimicPolicy
from scripts import export_push_cube_bc


def _observation(z):
    return {
        "raw": {
            "agent": {"qpos": [0.0] * 9, "qvel": [0.0] * 9},
            "extra": {"tcp_pose": [0, 0, z, 0, 1, 0, 0],
                      "obj_pose": [0.068, 0, 0.02, 1, 0, 0, 0], "goal_pos": [0.268, 0, 0]},
        },
        "action_space": {"type": "box", "shape": [7], "low": [-1] * 7, "high": [1] * 7},
    }


def test_history_retains_contact_and_measured_deltas_until_reset():
    state = PushCubeHistory()
    raw = _observation(0.08)["raw"]
    start = state.encode(raw)
    assert start.shape == (128,) and start.dtype == np.float32
    np.testing.assert_array_equal(start[52:61], 0)
    low = _observation(0.024)["raw"]
    low["extra"]["obj_pose"] = np.asarray(low["extra"]["obj_pose"])
    state.encode(low)
    low["extra"]["obj_pose"][0] += 0.02
    low["extra"]["tcp_pose"][2] = 0.04
    rebound = state.encode(low)
    np.testing.assert_allclose(rebound[52:61], [0, 0, 0.72, 1, 0, 0, 0.36, 0, 0], atol=1e-6)
    assert rebound[37] == 1 and rebound[61] == 2.5
    state.reset()
    raw["extra"]["privileged_score"] = 1
    np.testing.assert_array_equal(state.encode(raw), start)


def test_push_quaternion_sign_invariance_and_invalid_frames_leave_no_history():
    a, b = PushCubeHistory(), PushCubeHistory()
    raw = _observation(0.1)["raw"]
    raw["extra"]["tcp_pose"][3:] = [0.5, 0.5, 0.5, 0.5]
    row = a.encode(raw)
    raw["extra"]["tcp_pose"][3:] = [-0.5] * 4
    np.testing.assert_array_equal(row, b.encode(raw))
    np.testing.assert_allclose(row[40:43], np.array([1, 1, -1]) * 2 * np.pi / np.sqrt(3))
    bad = _observation(0.02)["raw"]
    bad["extra"]["tcp_pose"][3:] = [0] * 4
    with pytest.raises(ValueError, match="quaternion"):
        a.encode(bad)
    bad["extra"]["obj_pose"][0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        a.encode(bad)
    np.testing.assert_array_equal(a.encode(raw), b.encode(raw))


def _manifest(tmp_path, monkeypatch, *, layout=PUSH_LAYOUT, dimension=128, actions=7):
    (tmp_path / f"{TASK_ID}.pth").write_bytes(b"fixture")
    monkeypatch.delenv("NYSSA_ROBOMIMIC_FEATURE_DIM", raising=False)
    monkeypatch.delenv("NYSSA_ALLOW_TRAINING_SEED_EVAL", raising=False)
    model = SimpleNamespace(_nyssa_flat_feature_dim=dimension, get_action=lambda x: [0.0] * 7)
    monkeypatch.setattr(robomimic_adapter, "load_robomimic_checkpoint", lambda _: model)
    doc = {"format": "nyssa-task-robomimic-export-v3", "feature_dim": 128, "tasks": {TASK_ID: {
        "training_episode_count": 1, "training_episode_seeds": [71], "feature_layout": layout,
        "features_sha256": file_digest(Path(PushCubeHistory.encode.__code__.co_filename)),
        "action_transform": {"format": "nyssa-action-minmax-v1", "shape": [actions],
                             "low": [-1] * actions, "high": [1] * actions},
    }}}
    (tmp_path / "task_robomimic_manifest.json").write_text(json.dumps(doc))
    return model


def test_policy_pins_history_and_resets_on_each_episode(tmp_path, monkeypatch):
    model = _manifest(tmp_path, monkeypatch)
    seen = []

    def action(x):
        seen.append(x["flat"].copy())
        return [0.1] * 7

    model.get_action = action
    task = SimpleNamespace(task_id=TASK_ID, engine="maniskill")
    adapter = PushCubeRoboMimicPolicy(checkpoint_dir=tmp_path)
    baseline = robomimic_adapter.TaskRoboMimicPolicy(checkpoint_dir=tmp_path)
    for model_adapter in (adapter, baseline):
        model_adapter.prepare_identity([task])
    assert adapter.metadata()["checkpoint_sha256"] == baseline.metadata()["checkpoint_sha256"]
    assert adapter.metadata()["preprocessing_sha256"] != baseline.metadata()["preprocessing_sha256"]
    for seed in (80, 81):
        adapter.reset(task, seed)
        np.testing.assert_allclose(adapter.act(_observation(0.08)), [0.1] * 7)
        adapter.act(_observation(0.02))
    np.testing.assert_array_equal(seen[0], seen[2])
    with pytest.raises(RuntimeError, match="training source"):
        adapter.reset(task, 2**32 + 71)
    with pytest.raises(RuntimeError, match="reset"):
        adapter.act(_observation(0.08))
    with pytest.raises(ValueError, match="PushCube task"):
        adapter.reset(SimpleNamespace(task_id="maniskill_pick_cube"), 82)


@pytest.mark.parametrize("args", [{"layout": "flat"}, {"dimension": 64}, {"actions": 6}])
def test_policy_rejects_wrong_training_contract(tmp_path, monkeypatch, args):
    _manifest(tmp_path, monkeypatch, **args)
    with pytest.raises(ValueError, match="PushCube requires"):
        adapter = PushCubeRoboMimicPolicy(checkpoint_dir=tmp_path)
        adapter.prepare_identity([SimpleNamespace(task_id=TASK_ID)])


def test_history_rejects_changed_encoder_before_model_load(tmp_path, monkeypatch):
    _manifest(tmp_path, monkeypatch)
    path = tmp_path / "task_robomimic_manifest.json"
    doc = json.loads(path.read_bytes())
    doc["tasks"][TASK_ID]["features_sha256"] = "0" * 64
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="encoder used for training"):
        PushCubeRoboMimicPolicy(checkpoint_dir=tmp_path)


def test_push_export_preserves_final_observation_and_resets_history(tmp_path, monkeypatch):
    h5py = pytest.importorskip("h5py")
    source = tmp_path / "accepted/sample.h5"
    source.parent.mkdir()
    actions = np.full((2, 7), 0.25, dtype=np.float32)
    with h5py.File(source, "w") as raw:
        group = raw.create_group("traj_3")
        group["actions"] = actions
        states = [_observation(z)["raw"] for z in (0.08, 0.024, 0.04)]
        for part, fields in states[0].items():
            for key in fields:
                group[f"obs/{part}/{key}"] = [state[part][key] for state in states]
        with pytest.raises(ValueError, match="after each action"):
            export_push_cube_bc.encode_trajectory(group, 1)
        raw.copy("traj_3", "traj_7")
    rows = [{"trajectory_group": f"traj_{seed}", "control_steps": 2, "episode_seed": seed,
             "recording_sha256": file_digest(source)} for seed in (3, 7)]
    batch = {"task_id": TASK_ID, "demonstrations": rows, "audit_sha256": "a" * 64}
    monkeypatch.setattr(export_push_cube_bc, "inventory", lambda *_: {
        "batches": [batch], "reference_sha256": "b" * 64,
    })
    (tmp_path / "configuration.json").write_text(json.dumps({
        "pd_ee_delta_pose": {"action_space": _observation(0.08)["action_space"], "horizon_steps": 80},
    }))
    output = tmp_path / "export"
    export_push_cube_bc.export(tmp_path, output)
    with h5py.File(output / f"{TASK_ID}.hdf5") as data:
        assert data["data"].attrs["total"] == 4
        for i in (0, 1):
            demo = data[f"data/demo_{i}"]
            np.testing.assert_array_equal(demo["actions"][:], actions)
            np.testing.assert_array_equal(demo["obs/flat"][1], demo["next_obs/flat"][0])
            assert demo["obs/flat"][0, 37] == 0 and demo["next_obs/flat"][-1, 37] == 1
    policy = PushCubeRoboMimicPolicy(checkpoint_dir=output)
    assert policy.metadata()["training_seed_counts"] == {TASK_ID: 2}
    with pytest.raises(FileExistsError):
        export_push_cube_bc.export(tmp_path, output)
