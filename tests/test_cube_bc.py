import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nyssa_bench.baselines.pick_cube_features import PICK_LAYOUT, PickCubeHistory
from nyssa_bench.baselines.push_cube import PUSH_LAYOUT, PushCubeHistory
from nyssa_bench.baselines.stack_tool_features import (
    LAYOUTS,
    STACK,
    ManipulationHistory,
)
from nyssa_bench.core.registry import make_policy
from nyssa_bench.core.task import TaskSpec
from nyssa_bench.policies import robomimic_adapter
from nyssa_bench.policies.cube_bc import MANIFEST, ROUTES, CubeRoboMimicPolicy
from nyssa_bench.policies.identity import file_digest
from scripts import package_cube_bc as builder
from scripts import package_cube_diffusion, train_cube_diffusion


def _fixture(tmp_path, monkeypatch):
    h5py = pytest.importorskip("h5py")
    exports, folders, batches = {}, [], []
    raw = np.zeros((3, 128), dtype=np.float32)
    labels = np.zeros((2, 7), dtype=np.float32)
    encoders = [(PICK_LAYOUT, PickCubeHistory), (PUSH_LAYOUT, PushCubeHistory), (LAYOUTS[STACK], ManipulationHistory)]
    for i, (task, (layout, history)) in enumerate(zip(ROUTES, encoders, strict=True)):
        folder = tmp_path / task
        exports[task] = folder
        folders.append(folder)
        (folder / "configs").mkdir(parents=True)
        (folder / f"{task}.pth").write_bytes(task.encode())
        audit = folder / "conversion-audit.json"
        audit.write_text(json.dumps({"task": task}))
        config = folder / "configs" / f"{task}_bc.json"
        config.write_text(json.dumps({"train": {"seed": 37}}))
        dataset = folder / f"{task}.hdf5"
        with h5py.File(dataset, "w") as h:
            demo = h.create_group("data/demo_0")
            demo.attrs.update(episode_seed=i, task_id=task)
            demo["actions"] = labels
            demo["obs/flat"] = raw[:-1]
            demo["next_obs/flat"] = raw[1:]
        record = {
            "audit_sha256": file_digest(audit), "reference_sha256": "a" * 64,
            "feature_layout": layout, "features_sha256": file_digest(Path(history.encode.__code__.co_filename)),
            "dataset_sha256": file_digest(dataset), "config_sha256": file_digest(config),
            "training_episode_seeds": [i], "training_episode_count": 1,
            "action_transform": {"format": "nyssa-action-minmax-v1", "shape": [7], "low": [-1] * 7, "high": [1] * 7},
        }
        (folder / MANIFEST).write_text(json.dumps({
            "format": "nyssa-task-robomimic-export-v3", "feature_dim": 128, "tasks": {task: record},
            "observation_quality": {task: {"steps": 2}},
        }))
        batches.append({
            "task_id": task, "audit_sha256": file_digest(audit), "attempted_starts": [i, i + 10],
            "demonstrations": [{"episode_seed": i, "control_steps": 2,
                                "actions_sha256": hashlib.sha256(labels.tobytes()).hexdigest()}],
        })
    monkeypatch.setattr(builder, "inventory", lambda *_: {"batches": batches, "reference_sha256": "a" * 64})
    monkeypatch.setattr(builder, "_observations", lambda _, b, __: [(b["attempted_starts"][0], raw)])
    return exports, folders, tmp_path / "pack"


def _obs():
    return {"raw": {
        "agent": {"qpos": [0] * 7 + [0.02, 0.02], "qvel": [0] * 9},
        "extra": {
            "tcp_pose": [0, 0, 0.025, 0, 1, 0, 0], "obj_pose": [0, 0, 0.02, 1, 0, 0, 0],
            "cubeA_pose": [0, 0, 0.02, 1, 0, 0, 0], "cubeB_pose": [0.1, 0, 0.02, 1, 0, 0, 0],
            "goal_pos": [0.1, 0, 0.02], "is_grasped": [False],
        }},
        "action_space": {"type": "box", "shape": [7], "low": [-1] * 7, "high": [1] * 7},
    }


def test_cube_routing_identity_and_training_exclusions(tmp_path, monkeypatch):
    pytest.importorskip("scipy")
    exports, folders, out = _fixture(tmp_path, monkeypatch)
    builder.package(exports, folders, out)
    seen = []

    def load(path):
        def predict(obs):
            seen.append(obs["flat"].copy())
            return [list(ROUTES).index(path.stem) / 4] * 7

        return SimpleNamespace(_nyssa_flat_feature_dim=128, get_action=predict)

    monkeypatch.setattr(robomimic_adapter, "load_robomimic_checkpoint", load)
    monkeypatch.setenv("NYSSA_CUBE_BC_DIR", str(out))
    monkeypatch.setenv("NYSSA_ALLOW_TRAINING_SEED_EVAL", "1")
    policy = make_policy("cube_robomimic")
    tasks = [TaskSpec.load(key) for key in ROUTES]
    policy.prepare_identity(tasks)
    before = policy.metadata()
    for i in (0, 1, 2, 0):
        policy.prepare_identity([tasks[i]])
        policy.reset(tasks[i], 27)
        np.testing.assert_array_equal(policy.act(_obs()), [i / 4] * 7)
        policy.act(_obs())
        assert policy.metadata() == before
    np.testing.assert_array_equal(seen[0], seen[6])
    assert not np.array_equal(seen[0], seen[1])
    for seed in (1, 12, 2**32 + 11):
        with pytest.raises(ValueError, match="overlaps"):
            policy.reset(tasks[0], seed)
        with pytest.raises(RuntimeError, match="reset"):
            policy.act(_obs())
    with pytest.raises(ValueError, match="cube task"):
        policy.reset(SimpleNamespace(task_id="other"), 27)
    with pytest.raises(FileExistsError):
        builder.package(exports, folders, out)
    (out / "bundle.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        policy.prepare_identity(tasks)


@pytest.mark.parametrize("file", ["bundle", "manifest", "weights", "config", "dataset"])
def test_cube_rejects_modified_artifacts(tmp_path, monkeypatch, file):
    exports, folders, out = _fixture(tmp_path, monkeypatch)
    builder.package(exports, folders, out)
    paths = {
        "manifest": out / STACK / MANIFEST, "weights": out / STACK / f"{STACK}.pth",
        "config": out / STACK / "configs" / f"{STACK}_bc.json", "dataset": out / STACK / f"{STACK}.hdf5",
    }
    if file == "bundle":
        index = out / "bundle.json"
        data = json.loads(index.read_bytes())
        data["excluded_starts"].remove(2)
        index.write_text(json.dumps(data))
    else:
        paths[file].write_bytes(b"modified")
    with pytest.raises(ValueError, match="cube"):
        CubeRoboMimicPolicy(root=out)


def test_cube_recomputes_training_observations_and_stages_atomically(tmp_path, monkeypatch):
    exports, folders, out = _fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(builder, "_observations", lambda _, b, __: [(b["attempted_starts"][0], np.ones((3, 128)))])
    with pytest.raises(ValueError, match="training labels or observations"):
        builder.package(exports, folders, out)
    assert not out.exists()


def test_training_routes_and_diffusion_bundle_use_the_audited_bc_windows(tmp_path, monkeypatch):
    exports, folders, out = _fixture(tmp_path, monkeypatch)
    builder.package(exports, folders, out)
    checkpoints = []
    for task in ROUTES:
        episodes, sources, layout, meta = train_cube_diffusion.read_export(out, task)
        assert meta["excluded_starts"] == [0, 1, 2, 10, 11, 12]
        (history, commands), = episodes
        assert history.shape == (2, 2, 128) and commands.shape == (2, 16, 7)
        root = tmp_path / f"diffusion-{task}"
        route = root / task
        route.mkdir(parents=True)
        training = {
            "task": task, "layout": layout, "geometry_sha256": meta["encoder_sha256"],
            "sources": sources, "cube_export": meta, "training_demos": 1, "windows": 2,
        }
        (route / "training.json").write_text(json.dumps(training))
        (route / "config.json").write_text("{}")
        (route / "model.safetensors").write_bytes(b"fixture")
        hashes = {name: file_digest(route / name) for name in package_cube_diffusion.FILES}
        (root / "parity.json").write_text(json.dumps({"models": {task: {"sha256": hashes}}}))
        checkpoints.append(root)
    package_cube_diffusion.package(out, checkpoints, tmp_path / "combined")
    combined = json.loads((tmp_path / "combined/parity.json").read_bytes())
    assert set(combined["models"]) == set(ROUTES)
    with pytest.raises(FileExistsError):
        package_cube_diffusion.package(out, checkpoints, tmp_path / "combined")
    with pytest.raises(ValueError, match="missing"):
        package_cube_diffusion.package(out, checkpoints[:-1], tmp_path / "incomplete")
    assert not (tmp_path / "incomplete").exists()
    with pytest.raises(ValueError, match="repeated"):
        package_cube_diffusion.package(out, [checkpoints[0]] * 3, tmp_path / "repeated")
    (route / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        package_cube_diffusion.package(out, checkpoints, tmp_path / "changed")
    assert not (tmp_path / "changed").exists()
