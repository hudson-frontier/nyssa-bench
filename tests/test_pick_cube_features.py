import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nyssa_bench.baselines.pick_cube_features import PICK, PICK_LAYOUT, PickCubeHistory
from nyssa_bench.policies import robomimic_adapter
from nyssa_bench.policies.identity import file_digest
from nyssa_bench.policies.pick_cube_bc import PickCubeRoboMimicPolicy


def _raw():
    return {
        "agent": {"qpos": [0] * 9, "qvel": [0] * 9},
        "extra": {
            "tcp_pose": [0, 0, 0.025, 0, 1, 0, 0], "obj_pose": [0, 0, 0.02, 1, 0, 0, 0],
            "goal_pos": [0.1, 0.1, 0.1], "is_grasped": [False],
        },
    }


def test_pick_cube_observation_uses_previous_centering_without_privileged_fields():
    pytest.importorskip("scipy")
    state = PickCubeHistory()
    raw = _raw()
    first = state.encode(raw)
    assert first.shape == (128,) and first.dtype == np.float32
    second = state.encode(raw)
    assert first[66] == 0 and second[66] == 2
    raw["extra"]["success"] = True
    np.testing.assert_array_equal(PickCubeHistory().encode(raw), first)
    raw["extra"]["is_grasped"] = [True]
    assert state.encode(raw)[67] == 2
    raw["extra"]["is_grasped"] = [1]
    with pytest.raises(ValueError, match="boolean"):
        state.encode(raw)


def _setup(tmp_path, monkeypatch):
    (tmp_path / f"{PICK}.pth").write_bytes(b"pick cube")
    monkeypatch.delenv("NYSSA_ROBOMIMIC_FEATURE_DIM", raising=False)
    monkeypatch.delenv("NYSSA_ALLOW_TRAINING_SEED_EVAL", raising=False)
    model = SimpleNamespace(_nyssa_flat_feature_dim=128)
    monkeypatch.setattr(robomimic_adapter, "load_robomimic_checkpoint", lambda _: model)
    path = tmp_path / "task_robomimic_manifest.json"
    path.write_text(json.dumps({
        "format": "nyssa-task-robomimic-export-v3", "feature_dim": 128,
        "tasks": {PICK: {
            "feature_layout": PICK_LAYOUT,
            "features_sha256": file_digest(Path(PickCubeHistory.encode.__code__.co_filename)),
            "action_transform": {"format": "nyssa-action-minmax-v1", "shape": [7], "low": [-1] * 7, "high": [1] * 7},
            "training_episode_count": 1, "training_episode_seeds": [24],
        }},
    }))
    return model, path


@pytest.mark.parametrize("defect", ["layout", "encoder", "transform"])
def test_pick_export_rejects_wrong_encoder_or_action_contract(tmp_path, monkeypatch, defect):
    _, path = _setup(tmp_path, monkeypatch)
    data = json.loads(path.read_bytes())
    record = data["tasks"][PICK]
    if defect == "encoder":
        record["features_sha256"] = "a" * 64
    elif defect == "layout":
        record["feature_layout"] = "stack-history-v1"
    else:
        record["action_transform"]["high"][6] = 0.5
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="PickCube"):
        PickCubeRoboMimicPolicy(checkpoint_dir=tmp_path)


def test_pick_resets_history_and_rejects_training_alias(tmp_path, monkeypatch):
    pytest.importorskip("scipy")
    model, _ = _setup(tmp_path, monkeypatch)
    seen = []

    def get_action(obs):
        seen.append(obs["flat"].copy())
        return [0.5] * 7

    model.get_action = get_action
    policy = PickCubeRoboMimicPolicy(checkpoint_dir=tmp_path)
    task = SimpleNamespace(task_id=PICK, engine="maniskill")
    observation = {"raw": _raw(), "action_space": {"type": "box", "shape": [7], "low": [-1] * 7, "high": [1] * 7}}
    for seed in (27, 28):
        policy.reset(task, seed)
        policy.act(observation)
        policy.act(observation)
    np.testing.assert_array_equal(seen[0], seen[2])
    assert seen[0][66] != seen[1][66]
    with pytest.raises(RuntimeError, match="training source"):
        policy.reset(task, 2**32 + 24)
    with pytest.raises(RuntimeError, match="reset"):
        policy.act(observation)
    with pytest.raises(ValueError, match="PickCube task"):
        policy.reset(SimpleNamespace(task_id="maniskill_pick_cube_joint"), 29)
