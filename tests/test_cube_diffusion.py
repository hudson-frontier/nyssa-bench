from types import SimpleNamespace

import numpy as np
import pytest

from nyssa_bench.baselines import cube_diffusion as cube
from nyssa_bench.baselines.lerobot_diffusion import TASK_IDS, ManiSkillDiffusionPolicy
from nyssa_bench.runners.lifecycle import LifecycleContext
from scripts.package_cube_diffusion import _same_source


def _obs(z):
    return {
        "raw": {
            "agent": {"qpos": [0.0] * 9, "qvel": [0.0] * 9},
            "extra": {
                "tcp_pose": [0, 0, z, 0, 1, 0, 0], "goal_pos": [0.1, 0.0, 0.02],
                "obj_pose": [0, 0, 0.02, 1, 0, 0, 0], "is_grasped": [False],
                "cubeA_pose": [0, 0, 0.02, 1, 0, 0, 0], "cubeB_pose": [0.1, 0, 0.02, 1, 0, 0, 0],
            },
        },
        "action_space": {"type": "box", "shape": [7], "low": [-1] * 7, "high": [1] * 7},
    }


class _Sampler:
    def _prepare_global_conditioning(self, inputs):
        assert inputs["observation.state"].shape == (1, 2, 18)
        assert inputs["observation.environment_state"].shape == (1, 2, 110)
        return inputs

    def conditional_sample(self, count, *, global_cond, generator):
        import torch

        return torch.rand((count, 16, 7), generator=generator)


def _model():
    return SimpleNamespace(config=SimpleNamespace(prediction_type="sample"), reset=lambda: None, diffusion=_Sampler())


def _policy(task_id, bundle="a" * 64):
    model = cube.CubeDiffusion(_model(), task_id, (7, 10), bundle)
    return ManiSkillDiffusionPolicy(model, {
        "checkpoint_sha256": {"task": task_id}, "preprocessing_sha256": {"history": model.preprocessing()},
    })


def test_cube_route_observes_each_executed_step_and_resets(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    monkeypatch.setattr(cube, "load_maniskill_diffusion", lambda root, task: _policy(task))
    policy = cube.RoutedCubeDiffusion(tmp_path)
    before = policy.metadata()
    assert before["policy_id"] == "diffusion_action_chunk"
    assert before["policy_family"] == "diffusion_policy"
    outputs = {}
    for name in (*TASK_IDS, TASK_IDS[0]):
        task = SimpleNamespace(task_id=name, engine="maniskill")
        policy.reset(task, 21)
        first = policy.act(_obs(0.025))
        if name in outputs:
            np.testing.assert_array_equal(first, outputs[name])
        outputs[name] = first
        assert first.shape == (4, 7)
        full, start = policy.last_action_prediction()
        np.testing.assert_array_equal(first, full[start:start + 4])
        _, reference = cube._encoder(name)
        for step, z in enumerate((0.025, 0.04, 0.06, 0.08)):
            obs = _obs(z)
            policy.on_lifecycle(LifecycleContext(name, 0, 21, "before_step", step), {"observation": obs})
            expected = reference.encode(obs["raw"])
            np.testing.assert_array_equal(policy.model.previous, expected)
        policy.on_lifecycle(LifecycleContext(name, 0, 21, "before_step", 4, "branch"), {"observation": _obs(0.3)})
        policy.act(_obs(0.09))
        np.testing.assert_array_equal(policy.model.last_plan["history"][0], expected)
        np.testing.assert_array_equal(policy.model.last_plan["history"][1], reference.encode(_obs(0.09)["raw"]))
        assert policy.metadata() == before
    with pytest.raises(ValueError, match="overlaps"):
        policy.reset(task, 2**32 + 10)
    with pytest.raises(RuntimeError, match="reset"):
        policy.act(_obs(0.02))
    with pytest.raises(RuntimeError, match="reset"):
        policy.last_action_prediction()
    with pytest.raises(ValueError, match="seeded"):
        policy.reset(SimpleNamespace(task_id="other", engine="maniskill"), 21)


def test_cube_route_rejects_mixed_bundles(monkeypatch, tmp_path):
    pytest.importorskip("scipy")
    monkeypatch.setattr(cube, "load_maniskill_diffusion", lambda _, task: _policy(
        task, "b" * 64 if task == TASK_IDS[0] else "a" * 64,
    ))
    with pytest.raises(ValueError, match="share"):
        cube.RoutedCubeDiffusion(tmp_path)


def test_cube_trainer_requires_same_source_without_assuming_sorted_export():
    assert _same_source([{"training_seeds": [2, 1], "audit_sha256": ["a"]}], [1, 2], ["a"])
    for malformed in (None, [], [{}], [{"training_seeds": [1, 1], "audit_sha256": ["a"]}],
                      [{"training_seeds": [True, 2], "audit_sha256": ["a"]}]):
        assert not _same_source(malformed, [1, 2], ["a"])


@pytest.mark.parametrize("task", TASK_IDS)
def test_cube_checkpoint_checks_layout_and_disjoint_exclusions(task):
    pytest.importorskip("scipy")
    p = _policy(task).model.preprocessing()
    meta = {k: "a" * 64 for k in ("bundle_sha256", "dataset_sha256", "reference_sha256", "reader_sha256")}
    meta.update(excluded_starts=[3, 4], encoder_sha256=p["encoder_sha256"])
    data = {
        "geometry_sha256": p["encoder_sha256"], "task": task, "prediction_type": "sample",
        "layout": p["layout"], "sources": [{"training_seeds": [3]}], "training_demos": 1, "cube_export": meta,
    }
    assert cube.cube_checkpoint(_model(), task, data).excluded == (3, 4)
    for changed in ({"layout": "wrong"}, {"geometry_sha256": "b" * 64}, {"prediction_type": "epsilon"},
                    {"cube_export": {**meta, "excluded_starts": [4]}}, {"cube_export": {**meta, "bundle_sha256": ""}}):
        with pytest.raises(ValueError):
            cube.cube_checkpoint(_model(), task, {**data, **changed})
