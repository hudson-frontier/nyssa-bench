import json
from types import SimpleNamespace

import pytest

from nyssa_bench.policies import robomimic_adapter as adapter

TASK = "maniskill_pick_cube"


def _manifest(root, entry):
    (root / "task_robomimic_manifest.json").write_text(json.dumps({
        "format": "nyssa-task-robomimic-export-v3",
        "tasks": {TASK: {"training_episode_count": 2, "training_episode_seeds": [1, 2],
                         "action_transform": {"shape": [7]}, **entry}},
    }))


@pytest.mark.parametrize("entry", [
    {"training_episode_count": 1}, {"training_episode_count": True}, {"training_episode_seeds": []},
    {"training_episode_seeds": [True]}, {"training_episode_seeds": [-1]}, {"training_episode_seeds": [1, 1]},
    {"training_episode_seeds": [1.25]}, {"training_episode_seeds": "12"}, {"training_episode_seeds": ["1"]},
    {"action_transform": None},
])
def test_reject_inconsistent_manifest_before_loading(tmp_path, entry):
    _manifest(tmp_path, entry)
    with pytest.raises(RuntimeError, match="RoboMimic"):
        adapter.TaskRoboMimicPolicy(checkpoint_dir=tmp_path)


def test_task_directory_or_manifest_must_match_exactly(tmp_path, monkeypatch):
    root = tmp_path / f"parent-{TASK}"
    wrong = root / "checkpoints" / f"{TASK}_extended" / "models"
    wrong.mkdir(parents=True)
    (wrong / "model_epoch_999.pth").write_bytes(b"wrong")
    with pytest.raises(RuntimeError, match="not found"):
        adapter._find_task_checkpoint(root, TASK)
    (root / "config.json").write_text(json.dumps({"train": {"output_dir": str(wrong.parent)}}))
    _manifest(root, {"config": "config.json"})
    with pytest.raises(RuntimeError, match="not found"):
        adapter._find_task_checkpoint(root, TASK)
    correct = root / "checkpoints" / TASK / "models"
    correct.mkdir(parents=True)
    expected = correct / "model_epoch_2.pth"
    expected.write_bytes(b"correct")
    assert adapter._find_task_checkpoint(root, TASK) == expected
    (root / "unlisted.pth").write_bytes(b"unlisted")
    monkeypatch.setattr(adapter, "load_robomimic_checkpoint", lambda path: pytest.fail(f"unexpected load {path}"))
    policy = adapter.TaskRoboMimicPolicy(checkpoint_dir=root)
    with pytest.raises(RuntimeError, match="absent from the task manifest"):
        policy.reset(SimpleNamespace(task_id="unlisted"), seed=4)


def test_manifest_with_repeated_start_still_guards_aliases(tmp_path, monkeypatch):
    _manifest(tmp_path, {"training_episode_count": 3})
    monkeypatch.delenv("NYSSA_ALLOW_TRAINING_SEED_EVAL", raising=False)
    policy = adapter.TaskRoboMimicPolicy(checkpoint_dir=tmp_path)
    with pytest.raises(RuntimeError, match="training source"):
        policy.reset(SimpleNamespace(task_id=TASK, engine="maniskill"), seed=2**32 + 1)


def test_config_only_manifest_cannot_load_unlisted_checkpoint(tmp_path, monkeypatch):
    (tmp_path / "task_robomimic_manifest.json").write_text(json.dumps({"tasks": {TASK: {"config": "task.json"}}}))
    (tmp_path / "unlisted.pth").write_bytes(b"unlisted")
    policy = adapter.TaskRoboMimicPolicy(checkpoint_dir=tmp_path)
    monkeypatch.setattr(adapter, "load_robomimic_checkpoint", lambda path: pytest.fail(f"unexpected load {path}"))
    with pytest.raises(RuntimeError, match="absent from the task manifest"):
        policy.prepare_identity([SimpleNamespace(task_id="unlisted")])
