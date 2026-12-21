from pathlib import Path

import numpy as np
import pytest

from nyssa_bench.engines.maniskill_seeds import MANISKILL_SEED_SPACE
from nyssa_bench.runner import EPISODE_SEED_STRIDE
from scripts.audit_reference_planner_demos import (
    compare_field,
    load_metadata,
    validate_train_seeds,
)
from scripts.collect_reference_planner_demos import write_json


def test_train_seed_audit_rejects_mapped_overlap():
    plan = {"partition": "train", "simulator_seed_space": MANISKILL_SEED_SPACE,
            "excluded_evaluation_run_seeds": [10000], "seeds": [201]}
    validate_train_seeds(plan)
    plan["seeds"] = [(10000 * EPISODE_SEED_STRIDE + 1234) % MANISKILL_SEED_SPACE]
    with pytest.raises(ValueError, match="overlap"):
        validate_train_seeds(plan)


def test_recording_rejects_joint_controller_as_pose_replay(tmp_path: Path):
    plan = {"env_id": "PushCube-v1", "horizon_steps": 80, "robot_uid": "panda"}
    path = tmp_path / "source.h5"
    write_json(path.with_suffix(".json"), {"env_info": {
        "env_id": "PushCube-v1", "max_episode_steps": 80, "env_kwargs": {
            "control_mode": "pd_joint_pos", "obs_mode": "state_dict", "robot_uids": "panda",
            "sim_backend": "physx_cpu",
        },
    }, "episodes": []})
    with pytest.raises(ValueError, match="controller does not match"):
        load_metadata(path, plan, "pd_ee_delta_pose")


def test_pose_audit_treats_quaternion_sign_as_the_same_rotation():
    source = np.array([[0, 0, 0, 1, 0, 0, 0], [1, 2, 3, 0, 0, 0, 1]])
    replay = source.copy()
    replay[:, 3:] *= -1
    replay[1, 1] += 1
    assert compare_field(source, replay, 1) == {"initial_m": 0, "max_m": 1, "final_m": 1, "max_rotation_rad": 0}
