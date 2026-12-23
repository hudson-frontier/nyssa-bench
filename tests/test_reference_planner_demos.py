from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nyssa_bench.datasets.import_maniskill import import_maniskill_demos
from nyssa_bench.engines.maniskill_seeds import MANISKILL_SEED_SPACE
from nyssa_bench.runner import EPISODE_SEED_STRIDE
from scripts.audit_reference_planner_demos import (
    compare_field,
    load_metadata,
    validate_train_seeds,
)
from scripts.collect_reference_planner_demos import write_json
from scripts.contact_pose_replay import normalized_pose_action, root_frame_delta
from scripts.panda_planner_route import PlannerHorizonReached, PlannerStepBudget, bound_conversion
from scripts.peg_insertion_route import _axial_correction, _can_advance, _transverse_correction


def test_train_seed_audit_rejects_mapped_overlap():
    plan = {"partition": "train", "simulator_seed_space": MANISKILL_SEED_SPACE,
            "excluded_evaluation_run_seeds": [10000], "seeds": [201]}
    validate_train_seeds(plan)
    plan["seeds"] = [(10000 * EPISODE_SEED_STRIDE + 1234) % MANISKILL_SEED_SPACE]
    with pytest.raises(ValueError, match="overlap"):
        validate_train_seeds(plan)
    plan["partition"] = "development"
    validate_train_seeds(plan)


@pytest.mark.parametrize(
    ("head_at_hole", "rotation_error", "expected"),
    [
        ([-0.089, -0.004, 0.001], [0.01, 0.0, 0.0], True),
        ([-0.095, -0.004, 0.001], [0.01, 0.0, 0.0], False),
        ([-0.081, 0.007, 0.001], [0.01, 0.0, 0.0], False),
        ([-0.081, 0.001, -0.007], [0.01, 0.0, 0.0], False),
        ([-0.081, 0.001, 0.001], [0.06, 0.0, 0.0], False),
    ],
)
def test_peg_insertion_advances_only_in_the_aligned_corridor(head_at_hole, rotation_error, expected):
    assert bool(_can_advance(head_at_hole, rotation_error, 0.08)) == expected


@pytest.mark.parametrize(
    ("head_at_hole", "previous", "expected"),
    [
        ([-0.096, 0.0, 0.0], 0.010, 0.01096),
        ([-0.096, 0.007, 0.0], 0.010, 0.009),
        ([-0.140, 0.0, 0.0], 0.024, 0.025),
        ([-0.050, 0.0, 0.0], 0.001, 0.0),
    ],
)
def test_peg_insertion_compensates_centered_axial_lag_within_its_limit(head_at_hole, previous, expected):
    assert _axial_correction(head_at_hole, 0.08, previous) == pytest.approx(expected)


def test_peg_insertion_corrects_transverse_drift_only_during_nearby_axial_stalls():
    previous = np.array([0.0, -0.0119])
    assert _transverse_correction([-0.090, 0.010, 0.009], 0.08, previous) is previous
    assert _transverse_correction([-0.130, 0.010, 0.009], 0.08, previous) is previous
    actual = _transverse_correction([-0.108, -0.010, 0.009], 0.08, previous)
    assert actual == pytest.approx([0.0004, -0.012])


@pytest.mark.skipif(find_spec("h5py") is None, reason="dataset extra is unavailable")
def test_development_recording_does_not_enter_demo_import(tmp_path):
    (tmp_path / "source.h5").touch()
    write_json(tmp_path / "source.json", {"nyssa_partition": "development"})
    with pytest.raises(ValueError, match="development planner recordings"):
        import_maniskill_demos(tmp_path, tmp_path / "training")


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


def test_planner_budget_rejects_commands_before_an_extra_step():
    actions = []
    budget = PlannerStepBudget(lambda action: actions.append(action) or action, 2)
    assert budget("first") == "first"
    assert budget("last") == "last"
    with pytest.raises(PlannerHorizonReached):
        budget("overflow")
    assert actions == ["first", "last"]
    assert budget.last == "last"


def test_controller_conversion_keeps_only_reference_steps():
    actions = []

    def step(action):
        actions.append(action)
        return None, 0, False, action == 2, {"success": False, "action": action}

    target = SimpleNamespace(step=step)

    def convert(_, commands, source, target_env):
        for command in commands:
            target_env.step(command)

    replay = bound_conversion(convert, 2)
    assert replay("pd_ee_delta_pose", [1, 2, 3], None, target) == {"success": False, "action": 2}
    assert actions == [1, 2]
    assert target.step is step


def test_cartesian_rotation_inverts_maniskill_signed_scaling():
    delta = np.array([0.05, -0.05, 0.0, 0.01, -0.02, 0.04])
    action = normalized_pose_action(delta, np.full(3, -0.1), np.full(3, 0.1), -0.1)
    np.testing.assert_allclose(action, [0.5, -0.5, 0, -0.1, 0.2, -0.4], atol=1e-12)
    saturated = normalized_pose_action(delta * 20, np.full(3, -0.1), np.full(3, 0.1), -0.1)
    np.testing.assert_allclose(saturated[:3], [1, -1, 0])
    assert np.linalg.norm(saturated[3:]) == pytest.approx(1)


def test_cartesian_pose_delta_uses_root_aligned_xyz_euler():
    rotation = pytest.importorskip("scipy.spatial.transform").Rotation
    orientation = rotation.from_euler("x", 1.2)
    delta = rotation.from_euler("XYZ", [0.07, 0.04, -0.06])
    current = np.r_[[0.1, 0.2, 0.3], orientation.as_quat(scalar_first=True)]
    desired = np.r_[[0.2, 0.2, 0.3], (delta * orientation).as_quat(scalar_first=True)]
    np.testing.assert_allclose(
        root_frame_delta(current, desired), [0.1, 0, 0, 0.07, 0.04, -0.06],
        atol=1e-12,
    )
