from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nyssa_bench.baselines.lerobot_diffusion import PEG_TASK, _peg_checkpoint
from nyssa_bench.baselines.peg_alignment import geometry_digest
from nyssa_bench.baselines.peg_insertion_features import peg_insertion_observation
from nyssa_bench.policies.identity import file_digest
from scripts.collect_reference_planner_demos import write_json
from scripts.train_peg_diffusion import read_batch, training_windows


def test_windows_keep_history_and_action_indices_within_the_episode():
    observations = np.arange(5)
    actions = np.arange(5) + 20
    history, targets = training_windows(observations, actions)
    np.testing.assert_array_equal(history, [[0, 0], [0, 1], [1, 2], [2, 3], [3, 4]])
    np.testing.assert_array_equal(targets[:, 1], actions)
    np.testing.assert_array_equal(targets[0, :5], [20, 20, 21, 22, 23])
    np.testing.assert_array_equal(targets[-1], [23] + [24] * 15)
    with pytest.raises(ValueError, match="per command"):
        training_windows(observations[:-1], actions)


def test_clearance_checkpoint_requires_the_extended_encoder_digest():
    model = SimpleNamespace(config=SimpleNamespace(prediction_type="sample"))
    training = {**_training(), "layout": "clearance-v3"}
    with pytest.raises(ValueError, match="geometry"):
        _peg_checkpoint(model, training)
    training["geometry_sha256"] = geometry_digest("clearance-v3")
    assert _peg_checkpoint(model, training).layout == "clearance-v3"


def _training():
    return {
        "task": PEG_TASK, "layout": "contact-v2", "prediction_type": "sample",
        "geometry_sha256": file_digest(Path(peg_insertion_observation.__code__.co_filename)),
        "sources": [{"training_seeds": [13, 14]}], "training_demos": 2,
    }


def test_checkpoint_rejects_training_seed_alias_before_reset():
    model = SimpleNamespace(config=SimpleNamespace(prediction_type="sample"))
    adapter = _peg_checkpoint(model, _training())
    assert adapter.layout == "contact-v2"
    with pytest.raises(ValueError, match="overlaps the training seed schedule"):
        adapter.reset(task=SimpleNamespace(task_id=PEG_TASK), seed=2**32 + 13)


@pytest.mark.parametrize("change", [
    {"layout": "relative-v1"}, {"task": "maniskill_stack_cube"}, {"geometry_sha256": "0" * 64},
    {"prediction_type": "epsilon"}, {"sources": []}, {"sources": [{"training_seeds": [13, 13]}]},
    {"training_demos": 3},
])
def test_checkpoint_rejects_inconsistent_training_identity(change):
    model = SimpleNamespace(config=SimpleNamespace(prediction_type="sample"))
    with pytest.raises(ValueError, match="PegInsertionSide"):
        _peg_checkpoint(model, {**_training(), **change})


def test_training_accepts_only_audited_replays(tmp_path):
    h5py = pytest.importorskip("h5py")
    mode = "pd_ee_delta_pose"
    plan = {
        "partition": "train", "task_id": PEG_TASK, "env_id": "PegInsertionSide-v1",
        "robot_uid": "panda_wristcam", "target_controller": mode, "horizon_steps": 200,
        "simulator_seed_space": 2**32, "seeds": [7], "excluded_evaluation_run_seeds": [],
    }
    write_json(tmp_path / "plan.json", plan)
    write_json(tmp_path / "configuration.json", {mode: {
        "control_hz": 20, "controller": mode, "robot_uid": plan["robot_uid"],
        "action_space": {"shape": [7], "low": [-1.0] * 7, "high": [1.0] * 7},
    }})
    recording = tmp_path / "accepted/recording.h5"
    recording.parent.mkdir()
    write_json(recording.with_suffix(".json"), {
        "nyssa_partition": "train",
        "env_info": {
            "env_id": plan["env_id"], "max_episode_steps": 200,
            "env_kwargs": {"control_mode": mode, "obs_mode": "state_dict", "sim_backend": "physx_cpu",
                           "robot_uids": plan["robot_uid"]},
        },
        "episodes": [{"episode_id": 2, "episode_seed": 7, "success": True, "elapsed_steps": 1, "control_mode": mode}],
    })
    with h5py.File(recording, "w") as handle:
        group = handle.create_group("traj_2")
        group["actions"] = np.ones((1, 7))
        group["success"] = [True]
        for key in ("qpos", "qvel"):
            group[f"obs/agent/{key}"] = np.zeros((2, 9))
        for key in ("peg_pose", "tcp_pose", "box_hole_pose"):
            group[f"obs/extra/{key}"] = np.tile([0, 0, 0, 1, 0, 0, 0], (2, 1))
        group["obs/extra/peg_half_size"] = np.tile([0.1, 0.02, 0.02], (2, 1))
        group["obs/extra/box_hole_radius"] = [0.025, 0.025]
    hashes = {path.relative_to(tmp_path).as_posix(): file_digest(path)
              for path in tmp_path.rglob("*") if path.is_file()}
    audit = {"partition": "train", "task_id": PEG_TASK, "accepted_count": 1, "sha256": hashes,
             "attempts": [{"seed": 7, "exclusions": [], "replay_group": "traj_2"}]}
    write_json(tmp_path / "conversion-audit.json", audit)
    episodes, source = read_batch(tmp_path)
    assert source["training_seeds"] == [7]
    assert episodes[0][0].shape == (1, 2, 128)
    assert episodes[0][1].shape == (1, 16, 7)
    recording.with_suffix(".json").write_text("{}")
    with pytest.raises(ValueError, match="differs from its audit"):
        read_batch(tmp_path)
    write_json(tmp_path / "plan.json", {**plan, "partition": "development"})
    with pytest.raises(ValueError, match="training bundle"):
        read_batch(tmp_path)
