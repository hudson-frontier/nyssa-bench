import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nyssa_bench.baselines import charger_local
from nyssa_bench.baselines.contact_features import (
    CHARGER,
    CONTACT_LAYOUTS,
    SPHERE,
    ContactHistory,
)
from nyssa_bench.baselines.stack_tool_features import (
    LAYOUTS,
    PULL,
    STACK,
    ManipulationHistory,
)
from nyssa_bench.policies import robomimic_adapter
from nyssa_bench.policies.charger_local_bc import LocalChargerRoboMimicPolicy
from nyssa_bench.policies.identity import file_digest
from nyssa_bench.policies.stack_tool_bc import (
    ContactRoboMimicPolicy,
    StackToolRoboMimicPolicy,
    encoder_digest,
)
from scripts import export_stack_tool_bc as exporter
from scripts import fit_charger_local


def _state(task, z=0.02):
    extra = {"tcp_pose": [0, 0, z + 0.005, 0, 1, 0, 0]}
    if task == SPHERE:
        extra.update(obj_pose=[0, 0, z, 1, 0, 0, 0], bin_pos=[0.1, 0, 0], is_grasped=[False])
    else:
        a, b = {
            STACK: ("cubeA_pose", "cubeB_pose"),
            PULL: ("tool_pose", "cube_pose"),
            CHARGER: ("charger_pose", "goal_pose"),
        }[task]
        extra[a] = [0, 0, z, 1, 0, 0, 0]
        extra[b] = [0.1, 0, 0.02, 1, 0, 0, 0]
    return {"agent": {"qpos": [0] * 7 + [0.02, 0.02], "qvel": [0] * 9}, "extra": extra}


@pytest.mark.parametrize("task", [STACK, PULL])
def test_geometry_uses_only_observable_state_and_resets(task):
    pytest.importorskip("scipy")
    history = ManipulationHistory(task)
    first = history.encode(_state(task))
    assert first.shape == (128,) and first.dtype == np.float32
    history.encode(_state(task, 0.1))
    last = history.encode(_state(task))
    assert np.array_equal(first, last) == (task == PULL)
    state = _state(task)
    state["extra"]["is_grasped"] = True
    state["extra"]["success"] = True
    np.testing.assert_array_equal(ManipulationHistory(task).encode(state), first)
    state["extra"]["tcp_pose"][3:] = [0] * 4
    with pytest.raises(ValueError, match="quaternion"):
        history.encode(state)
    state = _state(task)
    state["agent"]["qpos"][2] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        history.encode(state)


def _manifest(tmp_path, monkeypatch, layouts=LAYOUTS):
    monkeypatch.delenv("NYSSA_ALLOW_TRAINING_SEED_EVAL", raising=False)
    monkeypatch.delenv("NYSSA_ROBOMIMIC_FEATURE_DIM", raising=False)
    model = SimpleNamespace(_nyssa_flat_feature_dim=128, get_action=lambda obs: [0.2] * 7)
    monkeypatch.setattr(robomimic_adapter, "load_robomimic_checkpoint", lambda _: model)
    tasks = {}
    digest = file_digest(Path(ContactHistory.encode.__code__.co_filename)) if layouts == CONTACT_LAYOUTS else encoder_digest()
    for task, layout in layouts.items():
        (tmp_path / f"{task}.pth").write_bytes(task.encode())
        tasks[task] = {
            "feature_layout": layout, "features_sha256": digest, "training_episode_count": 1,
            "training_episode_seeds": [12],
            "action_transform": {"shape": [7], "low": [-1] * 7, "high": [1] * 7, "format": "nyssa-action-minmax-v1"},
        }
    path = tmp_path / "task_robomimic_manifest.json"
    path.write_text(json.dumps({"training_bundles": [], "tasks": tasks, "feature_dim": 128,
                                "format": "nyssa-task-robomimic-export-v3"}))
    return model, path


@pytest.mark.parametrize("defect", ["width", "hash", "layout", "bounds", "unknown"])
def test_reject_incompatible_task_or_layout(tmp_path, monkeypatch, defect):
    _, path = _manifest(tmp_path, monkeypatch)
    manifest = json.loads(path.read_bytes())
    entry = manifest["tasks"][STACK]
    if defect == "width":
        manifest["feature_dim"] = 64
    elif defect == "hash":
        entry["features_sha256"] = "a" * 64
    elif defect == "layout":
        entry["feature_layout"] = LAYOUTS[PULL]
    elif defect == "bounds":
        entry["action_transform"]["low"][0] = -0.5
    else:
        manifest["tasks"]["maniskill_pick_cube"] = entry
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        StackToolRoboMimicPolicy(checkpoint_dir=tmp_path)


def test_adapter_resets_between_tasks_and_rejects_seed_alias(tmp_path, monkeypatch):
    pytest.importorskip("scipy")
    model, _ = _manifest(tmp_path, monkeypatch)
    seen = []

    def predict(obs):
        seen.append(obs["flat"].copy())
        return [0.2] * 7

    model.get_action = predict
    tasks = [SimpleNamespace(task_id=task, engine="maniskill") for task in (STACK, PULL)]
    policy = StackToolRoboMimicPolicy(checkpoint_dir=tmp_path)
    policy.prepare_identity(tasks)
    space = {"type": "box", "shape": [7], "low": [-1] * 7, "high": [1] * 7}
    before = policy.metadata()
    for task in (*tasks, tasks[0]):
        policy.reset(task, 42)
        for height in (0.02, 0.1):
            action = policy.act({"raw": _state(task.task_id, height), "action_space": space})
            np.testing.assert_allclose(action, [0.2] * 7)
    np.testing.assert_array_equal(seen[0], seen[4])
    assert policy.metadata() == before
    with pytest.raises(RuntimeError, match="training source"):
        policy.reset(tasks[0], 2**32 + 12)
    with pytest.raises(RuntimeError, match="reset"):
        policy.act({})
    model._nyssa_flat_feature_dim = 64
    with pytest.raises(ValueError, match="128-feature"):
        policy.reset(tasks[1], 42)


@pytest.mark.parametrize("task", [SPHERE, CHARGER])
def test_contact_features_reject_invalid_state_and_ignore_success(task):
    pytest.importorskip("scipy")
    raw = _state(task)
    first = ContactHistory(task).encode(raw)
    assert first.dtype == np.float32 and first.shape == (128,)
    raw["extra"]["success"] = True
    np.testing.assert_array_equal(ContactHistory(task).encode(raw), first)
    if task == SPHERE:
        raw["extra"]["is_grasped"] = [1]
        with pytest.raises(ValueError, match="boolean"):
            ContactHistory(task).encode(raw)
    raw = _state(task)
    raw["agent"]["qvel"][0] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        ContactHistory(task).encode(raw)


def test_contact_checkpoint_binds_both_encoders_and_clears_previous_episode(tmp_path, monkeypatch):
    pytest.importorskip("scipy")
    model, path = _manifest(tmp_path, monkeypatch, CONTACT_LAYOUTS)
    seen = []

    def predict(obs):
        seen.append(obs["flat"].copy())
        return [0.1] * 7

    model.get_action = predict
    policy = ContactRoboMimicPolicy(checkpoint_dir=tmp_path)
    tasks = [SimpleNamespace(task_id=key, engine="maniskill") for key in CONTACT_LAYOUTS]
    policy.prepare_identity(tasks)
    artifact = policy.identity_artifacts()["preprocessing_sha256"]["task_geometry"]
    assert artifact["layouts"] == CONTACT_LAYOUTS
    assert artifact["encoder_sha256"] == file_digest(Path(ContactHistory.encode.__code__.co_filename))
    space = {"type": "box", "shape": [7], "low": [-1] * 7, "high": [1] * 7}
    for task in tasks:
        for seed in (23, 24):
            policy.reset(task, seed)
            for z in (0.02, 0.1, 0.02):
                policy.act({"raw": _state(task.task_id, z), "action_space": space})
        np.testing.assert_array_equal(seen[-6], seen[-3])
        assert not np.array_equal(seen[-6], seen[-4])
        with pytest.raises(RuntimeError, match="training source"):
            policy.reset(task, 2**32 + 12)
        with pytest.raises(RuntimeError, match="reset"):
            policy.act({})
    with pytest.raises(ValueError, match="manifest"):
        StackToolRoboMimicPolicy(checkpoint_dir=tmp_path)
    doc = json.loads(path.read_bytes())
    doc["tasks"][CHARGER]["features_sha256"] = encoder_digest()
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="encoder"):
        ContactRoboMimicPolicy(checkpoint_dir=tmp_path)


def test_socket_frame_commands_rotate_with_the_goal_and_ignore_privileged_fields():
    rotation = pytest.importorskip("scipy.spatial.transform").Rotation
    raw = _state(CHARGER, 0.1)
    assert charger_local.insertion_state(raw) is None
    raw["extra"]["goal_pose"][:3] = [0.04, 0, 0.1]
    features, _ = charger_local.insertion_state(raw)
    assert charger_local.design(features).shape == (1, charger_local.WIDTH)
    frame = rotation.from_euler("z", np.pi / 2)
    for key in ("tcp_pose", "goal_pose", "charger_pose"):
        pose = raw["extra"][key]
        raw["extra"][key] = np.r_[frame.apply(pose[:3]), frame.as_quat()[[3, 0, 1, 2]]]
    raw["extra"].update(success=True, is_grasped=True)
    rotated, target = charger_local.insertion_state(raw)
    np.testing.assert_allclose(rotated, features, atol=1e-12)
    command = np.array([0.5, 0, 0, 0, 1, 0, -1])
    world = charger_local.transform_command(command, target)
    np.testing.assert_allclose(world, [0, 0.5, 0, -1, 0, 0, -1], atol=1e-12)
    np.testing.assert_allclose(charger_local.transform_command(world, target.inv()), command, atol=1e-12)
    raw["agent"]["qpos"][0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        charger_local.insertion_state(raw)


def test_charger_head_binds_manifest_and_resets_base_model(tmp_path, monkeypatch):
    pytest.importorskip("scipy")
    _, manifest = _manifest(tmp_path, monkeypatch, CONTACT_LAYOUTS)
    doc = json.loads(manifest.read_bytes())
    del doc["tasks"][SPHERE]
    manifest.write_text(json.dumps(doc))
    head = tmp_path / "head.json"
    weights = np.zeros((charger_local.WIDTH, 7))
    weights[0, 0] = 0.4
    params = {"layout": charger_local.LAYOUT, "encoder_sha256": charger_local.encoder_digest(),
              "manifest_sha256": file_digest(manifest), "weights": weights.tolist()}
    head.write_text(json.dumps(params))
    policy = LocalChargerRoboMimicPolicy(checkpoint_dir=tmp_path, head=head)
    task = SimpleNamespace(task_id=CHARGER, engine="maniskill")
    policy.reset(task, seed=41)
    space = {"type": "box", "shape": [7], "low": [-1] * 7, "high": [1] * 7}
    observation = {"raw": _state(CHARGER, 0.1), "action_space": space}
    np.testing.assert_allclose(policy.act(observation), [0.2] * 7)
    observation["raw"]["extra"]["goal_pose"][:3] = [0.05, 0, 0.1]
    np.testing.assert_allclose(policy.act(observation), [0.4] + [0] * 6)
    assert policy.identity_artifacts()["checkpoint_sha256"]["insertion"] == file_digest(head)
    with pytest.raises(RuntimeError, match="training source"):
        policy.reset(task, seed=2**32 + 12)
    with pytest.raises(RuntimeError, match="reset"):
        policy.act(observation)
    head.write_text(json.dumps({**params, "weights": [[1] * 7]}))
    with pytest.raises(ValueError, match="changed"):
        policy.reset(task, seed=42)
    with pytest.raises(ValueError, match="weights"):
        LocalChargerRoboMimicPolicy(checkpoint_dir=tmp_path, head=head)
    head.write_text(json.dumps({**params, "manifest_sha256": "a" * 64}))
    with pytest.raises(ValueError, match="manifest"):
        LocalChargerRoboMimicPolicy(checkpoint_dir=tmp_path, head=head)


@pytest.mark.parametrize("task", [STACK, PULL, SPHERE, CHARGER])
def test_export_uses_requested_commands_and_ends_at_last_eligible_request(tmp_path, monkeypatch, task):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("scipy")
    bundle = tmp_path / "source"
    recording = bundle / "accepted/input.h5"
    recording.parent.mkdir(parents=True)
    commands = np.array([[v] * 7 for v in (0.25, -0.5, 0.75, 1.0)], dtype=np.float32)
    states = [_state(task, z) for z in (0.02, 0.1, 0.06, 0.06, 0.06)]
    if task == CHARGER:
        states[1]["extra"]["goal_pose"][:3] = [0.05, 0, 0.1]
    with h5py.File(recording, "w") as h:
        demo = h.create_group("traj_2")
        demo["actions"] = np.vstack((np.zeros((2, 7)), commands[:2]))
        for part, fields in states[0].items():
            for key in fields:
                demo[f"obs/{part}/{key}"] = [s[part][key] for s in states]
    mode = "pd_ee_delta_pose"
    (bundle / "plan.json").write_text(json.dumps({
        "partition": "train", "task_id": task, "env_id": {
            STACK: "StackCube-v1", PULL: "PullCubeTool-v1", SPHERE: "PlaceSphere-v1", CHARGER: "PlugCharger-v1",
        }[task],
        "source_controller": mode, "target_controller": mode, "seeds": [73], "teacher_action_delay_steps": 2,
    }))
    (bundle / "configuration.json").write_text(json.dumps({
        mode: {"action_space": {"shape": [7], "low": [-1] * 7, "high": [1] * 7}},
    }))
    ledger = bundle / "teacher-requests.json"
    ledger.write_text(json.dumps({"73": commands.tolist()}))
    audit = bundle / "conversion-audit.json"
    audit.write_text(json.dumps({"sha256": {ledger.name: file_digest(ledger)}}))
    row = {"episode_seed": 73, "trajectory_group": "traj_2", "control_steps": 4, "training_steps": 2,
           "delay_steps": 2, "recording_sha256": file_digest(recording),
           "requested_actions_sha256": hashlib.sha256(commands[:2].tobytes()).hexdigest()}
    review = {"accepted": 1, "reference_sha256": "a" * 64, "batches": [
        {"task_id": task, "audit_sha256": file_digest(audit), "demonstrations": [row]},
    ]}
    monkeypatch.setattr(exporter, "inventory", lambda *_: review)
    out = tmp_path / "export"
    exporter.export([bundle], out)
    with h5py.File(out / f"{task}.hdf5") as result:
        group = result["data/demo_0"]
        np.testing.assert_array_equal(group["actions"][:], commands[:2])
        np.testing.assert_array_equal(group["next_obs/flat"][0], group["obs/flat"][1])
        assert group.attrs["delay_steps"] == 2
    adapter = ContactRoboMimicPolicy if task in CONTACT_LAYOUTS else StackToolRoboMimicPolicy
    assert adapter(checkpoint_dir=out).metadata()["training_seed_counts"] == {task: 1}
    if task == CHARGER:
        monkeypatch.setattr(fit_charger_local, "inventory", lambda *_: review)
        head = tmp_path / "head.json"
        fit_charger_local.fit(out, [bundle], head)
        local = json.loads(head.read_bytes())
        assert local["samples"] == 1
        assert local["manifest_sha256"] == file_digest(out / "task_robomimic_manifest.json")
        proposal = charger_local.predict(states[1], np.asarray(local["weights"]))
        np.testing.assert_allclose(proposal, commands[1], atol=0.01)
        with pytest.raises(FileExistsError):
            fit_charger_local.fit(out, [bundle], head)
        with pytest.raises(ValueError, match="original audited"):
            fit_charger_local.fit(out, [bundle, bundle], tmp_path / "bad.json")
    with pytest.raises(FileExistsError):
        exporter.export([bundle], out)
    ledger.write_text("{}")
    with pytest.raises(ValueError, match="ledger differs"):
        exporter.export([bundle], tmp_path / "changed")
    assert not (tmp_path / "changed").exists()
