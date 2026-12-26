from types import SimpleNamespace

import numpy as np
import pytest

from nyssa_bench.baselines.lerobot_diffusion import (
    ManiSkillDiffusionPolicy,
    PegInsertionDiffusion,
)
from nyssa_bench.baselines.peg_alignment import encode_peg, geometry_digest
from nyssa_bench.baselines.peg_insertion_features import (
    PEG_INSERTION_FEATURES,
    peg_insertion_features,
    peg_insertion_observation,
)
from nyssa_bench.policies import robomimic_adapter


def _observation():
    return {
        "raw": {
            "agent": {"qpos": [0.0] * 9, "qvel": [0.0] * 9},
            "extra": {
                "peg_pose": [0.2, 0.0, 0.02, 1.0, 0.0, 0.0, 0.0],
                "tcp_pose": [0.1, 0.0, 0.07, 1.0, 0.0, 0.0, 0.0],
                "box_hole_pose": [0.35, 0.0, 0.10, 1.0, 0.0, 0.0, 0.0],
                "peg_half_size": [0.10, 0.02, 0.02],
                "box_hole_radius": [0.025],
            },
        },
        "action_space": {"type": "box", "shape": [7], "low": [-1.0] * 7, "high": [1.0] * 7},
    }


def test_relative_geometry_and_quaternion_sign_invariance():
    observation = _observation()
    features = peg_insertion_observation(observation)["raw"]
    assert features.shape == (PEG_INSERTION_FEATURES,)
    np.testing.assert_allclose(features[18:21], [0.48, 0.0, -0.60], atol=1e-6)
    np.testing.assert_allclose(features[30:33], [-0.60, 0.0, -0.96], atol=1e-6)
    fields = observation["raw"]["extra"]
    for name in ("peg_pose", "tcp_pose", "box_hole_pose"):
        fields[name][3:] = [-value for value in fields[name][3:]]
    np.testing.assert_array_equal(peg_insertion_features(observation["raw"]), features)
    fields["peg_pose"][3:] = [0.0] * 4
    with pytest.raises(ValueError, match="nonzero quaternion"):
        peg_insertion_features(observation["raw"])


def test_peg_policy_binds_features_and_rejects_other_tasks(tmp_path, monkeypatch):
    task = SimpleNamespace(task_id="maniskill_peg_insertion_side")
    (tmp_path / f"{task.task_id}.pth").write_bytes(b"known checkpoint")
    monkeypatch.delenv("NYSSA_ROBOMIMIC_FEATURE_DIM", raising=False)
    monkeypatch.setattr(
        robomimic_adapter, "load_robomimic_checkpoint",
        lambda _: SimpleNamespace(_nyssa_flat_feature_dim=128),
    )
    baseline = robomimic_adapter.TaskRoboMimicPolicy(checkpoint_dir=tmp_path)
    peg = robomimic_adapter.PegInsertionRoboMimicPolicy(checkpoint_dir=tmp_path)
    baseline.prepare_identity([task])
    peg.prepare_identity([task])
    assert peg.metadata()["checkpoint_sha256"] == baseline.metadata()["checkpoint_sha256"]
    assert peg.metadata()["preprocessing_sha256"] != baseline.metadata()["preprocessing_sha256"]
    contact = robomimic_adapter.PegInsertionRoboMimicPolicy(checkpoint_dir=tmp_path, layout="contact-v2")
    contact.prepare_identity([task])
    assert contact.metadata()["checkpoint_sha256"] == peg.metadata()["checkpoint_sha256"]
    assert contact.metadata()["preprocessing_sha256"] != peg.metadata()["preprocessing_sha256"]
    clearance = robomimic_adapter.PegInsertionRoboMimicPolicy(checkpoint_dir=tmp_path, layout="clearance-v3")
    clearance.prepare_identity([task])
    assert clearance.metadata()["checkpoint_sha256"] == contact.metadata()["checkpoint_sha256"]
    assert clearance.metadata()["preprocessing_sha256"] != contact.metadata()["preprocessing_sha256"]
    with pytest.raises(ValueError, match="requires the PegInsertionSide task"):
        peg.prepare_identity([SimpleNamespace(task_id="maniskill_pick_cube")])


def test_contact_features_encode_lift_finger_width_and_head_error():
    observation = _observation()
    raw = observation["raw"]
    raw["agent"]["qpos"][-2:] = [0.02, 0.02]
    raw["extra"]["peg_pose"][2] = 0.06
    features = peg_insertion_features(raw, layout="contact-v2")
    np.testing.assert_allclose(features[18:21], [0.56, 0, -0.14], atol=1e-6)
    np.testing.assert_allclose(features[24:27], [-0.8, 0, -0.64], atol=1e-6)
    np.testing.assert_allclose(features[75:81], [0.5, 0.48, 0, 1, 0.8, 1.2], atol=1e-6)
    raw["agent"]["qpos"][-2:] = [0.04, 0.04]
    assert peg_insertion_features(raw, layout="contact-v2")[78] == 0
    with pytest.raises(ValueError, match="layout"):
        peg_insertion_features(raw, layout="unknown")


def test_clearance_encodes_entry_and_shaft_only_during_a_nearby_grasp():
    raw = _observation()["raw"]
    raw["agent"]["qpos"][-2:] = [0.02, 0.02]
    raw["extra"]["peg_pose"][2] = 0.1
    raw["extra"]["peg_pose"][1] = 0.005
    contacts = encode_peg(raw, layout="contact-v2")
    features = encode_peg(raw, layout="clearance-v3")
    np.testing.assert_array_equal(features[:81], contacts[:81])
    np.testing.assert_allclose(features[81:93], [1.2, 1.92, 0.5, 0, 0.5, 0, 0, 0, 0, 0.5, 0, 1], atol=1e-6)
    assert not np.any(features[93:])
    raw["extra"]["box_hole_pose"][0] = 0.75
    assert not np.any(encode_peg(raw, layout="clearance-v3")[81:])
    raw["extra"]["box_hole_pose"][0] = 0.35
    raw["agent"]["qpos"][-2:] = [0.04, 0.04]
    assert not np.any(encode_peg(raw, layout="clearance-v3")[81:])


def test_clearance_projection_changes_with_tilt_and_stays_bounded():
    raw = _observation()["raw"]
    raw["agent"]["qpos"][-2:] = [0.02, 0.02]
    raw["extra"]["peg_pose"] = [0.20, 0, 0.10, np.cos(0.025), 0, 0, np.sin(0.025)]
    features = encode_peg(raw, layout="clearance-v3")
    assert 0 < features[85] < features[83] and features[87] > 0
    raw["extra"]["peg_pose"][3:] = [0, 0, 0, 1]
    raw["extra"]["box_hole_pose"][0] = 0.2
    raw["extra"]["box_hole_pose"][1] = 0.2
    features = encode_peg(raw, layout="clearance-v3")
    assert features[92] == 1 and np.max(np.abs(features[81:])) == 2
    assert geometry_digest("clearance-v3") != geometry_digest("contact-v2")


def test_diffusion_history_and_identity_use_the_checkpoint_layout():
    task = "maniskill_peg_insertion_side"
    identity = {"checkpoint_sha256": {"task": task}, "preprocessing_sha256": {"features": 128}}
    model = PegInsertionDiffusion(None, task, layout="contact-v2")
    contact = ManiSkillDiffusionPolicy(model, identity)
    relative = ManiSkillDiffusionPolicy(PegInsertionDiffusion(None, task), identity)
    assert contact.metadata()["checkpoint_sha256"] == relative.metadata()["checkpoint_sha256"]
    assert contact.metadata()["preprocessing_sha256"] != relative.metadata()["preprocessing_sha256"]
    assert "peg_geometry" not in identity["preprocessing_sha256"]
    observation = _observation()
    model.observe(observation)
    np.testing.assert_array_equal(model.previous, peg_insertion_features(observation["raw"], layout="contact-v2"))
    clearance = PegInsertionDiffusion(None, task, layout="clearance-v3")
    clearance.observe(observation)
    np.testing.assert_array_equal(clearance.previous, encode_peg(observation["raw"], layout="clearance-v3"))
    updated = ManiSkillDiffusionPolicy(clearance, identity)
    assert updated.metadata()["preprocessing_sha256"] != contact.metadata()["preprocessing_sha256"]
