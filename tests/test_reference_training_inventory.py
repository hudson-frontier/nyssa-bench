import json
from pathlib import Path

import numpy as np
import pytest

from nyssa_bench.policies.identity import file_digest
from scripts.collect_reference_planner_demos import write_json
from scripts.inventory_reference_training import inventory
from scripts.prepare_reference_training import prepare

REFERENCE = Path(__file__).resolve().parents[1] / "configs/reference/nyssa_reference_v0_1.json"
TASK = "maniskill_peg_insertion_side"


def _bundle(root, *, marker="train", horizon=200, seed=7, maximum=1.0, extra_group=False):
    h5py = pytest.importorskip("h5py")
    task = next(row for row in json.loads(REFERENCE.read_bytes())["tasks"] if row["contract"]["task_id"] == TASK)
    mode = "pd_ee_delta_pose"
    plan = {
        "partition": "train", "task_id": TASK, "env_id": "PegInsertionSide-v1",
        "robot_uid": "panda_wristcam", "target_controller": mode, "horizon_steps": 200,
        "simulator_seed_space": 2**32, "seeds": [seed], "excluded_evaluation_run_seeds": [],
        "assets": task["contract"]["assets"], "reference_task": task["task_spec"],
        "reference_sha256": file_digest(REFERENCE),
    }
    write_json(root / "plan.json", plan)
    write_json(root / "configuration.json", {mode: {
        "control_hz": 20, "controller": mode, "robot_uid": plan["robot_uid"],
        "action_space": {"shape": [7], "low": [-1.0] * 7, "high": [1.0] * 7},
    }})
    write_json(root / "recordings.json", {"source": "raw/source.h5", "replay": "raw/replay.h5"})
    (root / "raw").mkdir()
    for name in ("source", "replay"):
        (root / "raw" / f"{name}.h5").write_bytes(b"pinned input")
        write_json(root / "raw" / f"{name}.json", {})
    recording = root / "accepted/sample.h5"
    recording.parent.mkdir()
    write_json(recording.with_suffix(".json"), {
        "nyssa_partition": marker,
        "env_info": {
            "env_id": plan["env_id"], "max_episode_steps": horizon,
            "env_kwargs": {"control_mode": mode, "obs_mode": "state_dict", "sim_backend": "physx_cpu",
                           "robot_uids": plan["robot_uid"]},
        },
        "episodes": [{"episode_id": 2, "episode_seed": seed, "success": True, "elapsed_steps": 1, "control_mode": mode}],
    })
    with h5py.File(recording, "w") as handle:
        group = handle.create_group("traj_2")
        group["actions"] = np.full((1, 7), maximum)
        group["success"] = [True]
        if extra_group:
            handle.create_group("traj_4")
    hashes = {p.relative_to(root).as_posix(): file_digest(p) for p in root.rglob("*") if p.is_file()}
    write_json(root / "conversion-audit.json", {
        "partition": "train", "task_id": TASK, "accepted_count": 1, "sha256": hashes,
        "attempts": [{"seed": seed, "exclusions": [], "replay_group": "traj_2"}],
    })


def test_inventory_does_not_promote_pending_reference_assets(tmp_path):
    _bundle(tmp_path)
    result = inventory(REFERENCE, [tmp_path])
    assert not result["release_ready"]
    assert result["accepted"] == result["attempts"] == 1
    assert len(result["missing_tasks"]) == 11
    batch, = result["batches"]
    assert batch["requires_asset_review"]
    assert batch["reference_assets"][0]["split"] == "hidden_test"
    assert batch["demonstrations"][0]["episode_seed"] == 7
    assert str(tmp_path) not in json.dumps(result)
    with pytest.raises(ValueError, match="repeat"):
        inventory(REFERENCE, [tmp_path, tmp_path])


@pytest.mark.parametrize("params,reason", [
    ({"marker": None}, "explicit train"), ({"marker": "development"}, "partition"),
    ({"horizon": 50}, "controller"), ({"maximum": 1.2}, "bounded"), ({"extra_group": True}, "groups"),
])
def test_inventory_rejects_mislabeled_inputs_with_updated_hashes(tmp_path, params, reason):
    _bundle(tmp_path, **params)
    with pytest.raises(ValueError, match=reason):
        inventory(REFERENCE, [tmp_path])


def test_inventory_rechecks_pinned_files(tmp_path):
    _bundle(tmp_path)
    (tmp_path / "accepted/sample.h5").write_bytes(b"modified")
    with pytest.raises(ValueError, match="differs from the audit"):
        inventory(REFERENCE, [tmp_path])


def test_inventory_rejects_unpinned_source(tmp_path):
    _bundle(tmp_path)
    path = tmp_path / "conversion-audit.json"
    audit = json.loads(path.read_bytes())
    del audit["sha256"]["raw/source.h5"]
    write_json(path, audit)
    with pytest.raises(ValueError, match="source and replay"):
        inventory(REFERENCE, [tmp_path])


def test_review_includes_failed_attempts_but_only_accepted_trajectories(tmp_path):
    _bundle(tmp_path)
    plan = tmp_path / "plan.json"
    write_json(plan, {**json.loads(plan.read_bytes()), "seeds": [7, 8]})
    path = tmp_path / "conversion-audit.json"
    audit = json.loads(path.read_bytes())
    audit["attempts"].append({"seed": 8, "exclusions": ["failed"]})
    audit["sha256"]["plan.json"] = file_digest(plan)
    write_json(path, audit)
    out = tmp_path / "draft"
    result = prepare(REFERENCE, [tmp_path], out)
    assert result["release_ready"] is False
    assert len(result["missing_tasks"]) == 11
    assert result["pending_asset_audits"] == [file_digest(path)]
    assert result["inventory_sha256"] == file_digest(out / "sources.json")
    assert json.loads((out / "review.json").read_bytes()) == result
    assert result["dimensions"]["initial_states"]["item_count"] == 2
    assert result["dimensions"]["demonstrations"]["item_count"] == 1
    for name, row in result["dimensions"].items():
        assert row["content_sha256"] == file_digest(out / f"{name}.json")
    states = json.loads((out / "initial_states.json").read_bytes())
    assert states["task_seeds"] == {TASK: [7, 8]}
    demos = json.loads((out / "demonstrations.json").read_bytes())
    assert demos["items"] == [{
        "task_id": TASK, "recording_sha256": file_digest(tmp_path / "accepted/sample.h5"),
        "trajectory_group": "traj_2", "episode_seed": 7,
    }]
    assert states["split_id"] == demos["split_id"] == result["split_id"]
    assert all(str(tmp_path) not in p.read_text() for p in out.iterdir())
    with pytest.raises(FileExistsError):
        prepare(REFERENCE, [tmp_path], out)


def test_review_rejects_unverified_inputs_before_publishing_any_files(tmp_path):
    _bundle(tmp_path)
    (tmp_path / "accepted/sample.h5").write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs from the audit"):
        prepare(REFERENCE, [tmp_path], tmp_path / "draft")
    assert not (tmp_path / "draft").exists()
