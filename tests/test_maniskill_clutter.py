from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nyssa_bench.core.episode import EpisodeResult, StepRecord
from nyssa_bench.core.task import TaskSpec
from nyssa_bench.engines.maniskill_adapter import ManiSkillEngine
from nyssa_bench.engines.maniskill_clutter import (
    DISTANCE_METRES,
    SPEED_METRES_PER_SECOND,
    STABLE_STEPS,
    evaluate_clutter_placement,
    verify_clutter_trace,
)
from nyssa_bench.reference_benchmark.evaluator import _verify_clutter_episode
from nyssa_bench.replay.video import write_episode_video
from scripts import verify_clutter_action_replay as replay_check
from scripts.verify_clutter_action_replay import _check_commands
from scripts.verify_clutter_fixture import verify_trace


def _example():
    target = SimpleNamespace(
        _objs=[SimpleNamespace(name="selected")],
        pose=SimpleNamespace(p=[0, 0, 0.04]),
        linear_velocity=[0, 0, 0],
    )
    return SimpleNamespace(target_object=target, goal_pos=[0, 0, 0.4])


def test_only_stable_placement_of_the_selected_object_counts():
    env = _example()
    result = evaluate_clutter_placement(env)
    env.other_object = SimpleNamespace(pose=SimpleNamespace(p=env.goal_pos))
    result = evaluate_clutter_placement(env, result)
    assert not result["success"] and result["stable_steps"] == 0
    assert result["reason"] == "target_outside_goal"

    for position, velocity in (([0.036, 0, 0.4], [0, 0, 0]), (env.goal_pos, [0, 0, 0.051])):
        env.target_object.pose.p = position
        env.target_object.linear_velocity = velocity
        result = evaluate_clutter_placement(env, result)
        assert not result["success"] and result["stable_steps"] == 0

    env.target_object.pose.p = env.goal_pos
    env.target_object.linear_velocity = [0, 0, 0]
    for step in range(1, STABLE_STEPS + 1):
        result = evaluate_clutter_placement(env, result)
        assert result["success"] == (step == STABLE_STEPS)
    env.target_object.pose.p = [0, 0, 0.04]
    assert not evaluate_clutter_placement(env, result)["success"]


def test_missing_or_changed_clutter_target_is_unscorable():
    env = _example()
    result = evaluate_clutter_placement(env)
    env.target_object._objs[0].name = "another"
    with pytest.raises(ValueError, match="target changed"):
        evaluate_clutter_placement(env, result)
    del env.goal_pos
    with pytest.raises(ValueError, match="unscorable"):
        evaluate_clutter_placement(env)


def test_diagnostic_trace_rejects_unearned_placement():
    env = _example()
    env.target_object._objs[0].name = "scene-0_set_0_002_master_chef_can"
    state = evaluate_clutter_placement(env)
    rows = [evaluate_clutter_placement(env, state)]
    env.target_object.pose.p = env.goal_pos
    for _ in range(STABLE_STEPS):
        rows.append(evaluate_clutter_placement(env, rows[-1]))
    env.target_object.pose.p = [0, 0, 0.04]
    rows.append(evaluate_clutter_placement(env, rows[-1]))

    assert verify_trace(rows) == env.target_object._objs[0].name
    rows[-1]["success"] = True
    with pytest.raises(ValueError, match="scoring outcome"):
        verify_trace(rows)


def test_action_replay_distinguishes_a_stable_prefix_from_final_placement():
    report = {"task": replay_check.TASK_ID, "scene_sha256": replay_check.SCENE_SHA256, "seed": 4, "steps": 76}
    with pytest.raises(ValueError, match="complete 150-step horizon"):
        replay_check._check_pair(report, report, allow_partial=False)
    assert replay_check._check_pair(report, report, allow_partial=True) == 76
    full = {**report, "steps": 150}
    with pytest.raises(ValueError, match="initial scene"):
        replay_check._check_pair(full, full, allow_partial=True)
    full["initial_task_state_sha256"] = "a" * 64
    assert replay_check._check_pair(full, full, allow_partial=False) == 150
    for change in ({"initial_task_state_sha256": "b" * 64}, {"steps": 150.0}, {"seed": 4.0}, {"success": True}):
        with pytest.raises(ValueError):
            replay_check._check_pair(full, {**full, **change}, allow_partial=False)


def test_action_replay_uses_full_scoring_trace_and_valid_commands():
    env = _example()
    previous = evaluate_clutter_placement(env)
    rows = []
    for _ in range(3):
        previous = evaluate_clutter_placement(env, previous)
        rows.append(previous)
    env.target_object.pose.p = env.goal_pos
    for _ in range(STABLE_STEPS):
        previous = evaluate_clutter_placement(env, previous)
        rows.append(previous)
    assert verify_trace(rows, expected_streaks=None) == "selected"
    _check_commands([{"action": [0.0] * 7}], zero=True)
    with pytest.raises(ValueError, match="nonzero command"):
        _check_commands([{"action": [0.01] * 7}], zero=True)
    with pytest.raises(ValueError, match="invalid Cartesian control command"):
        _check_commands([{"action": [float("nan")] * 7}], zero=False)
    rows[-1]["stable_steps"] += 1
    with pytest.raises(ValueError, match="scoring outcome"):
        verify_trace(rows, expected_streaks=None)


@pytest.mark.parametrize("defect", [
    "missing", "target_id", "goal_position_m", "target_velocity_m_s", "distance_m", "stable_steps", "verdict",
    "observation", "action_metadata", "privileged", "short", "transient",
])
def test_reference_clutter_recomputes_every_step_even_on_final_failure(defect):
    env = _example()
    previous = evaluate_clutter_placement(env)
    episode = EpisodeResult("maniskill_pick_clutter_ycb", 0, 42, False, "timeout", {})
    for index in range(150):
        env.target_object.pose.p = env.goal_pos if index < STABLE_STEPS else [0, 0, 0.04]
        previous = evaluate_clutter_placement(env, previous)
        info = {"success": previous["success"], "success_evidence": previous}
        raw = {"agent": {"qpos": [[0.0] * 9], "qvel": [[0.0] * 9]}, "extra": {}}
        obs = {"raw": raw, "action_space": {"type": "box", "shape": [7], "low": [-1] * 7, "high": [1] * 7}}
        episode.steps.append(StepRecord(obs, [0.0] * 7, 0.0, False, index == 149, info))
    assert episode.steps[STABLE_STEPS - 1].info["success"]
    assert not episode.steps[-1].info["success"]
    _verify_clutter_episode(episode)
    info = episode.steps[2].info
    if defect == "missing":
        del info["success_evidence"]
    elif defect == "verdict":
        info["success"] = True
    elif defect == "observation":
        episode.steps[2].observation["target_id"] = "selected"
    elif defect == "action_metadata":
        episode.steps[2].observation["action_space"]["target_id"] = "selected"
    elif defect == "privileged":
        episode.steps[2].observation["raw"]["extra"]["goal"] = [1, 1, 1]
    elif defect == "short":
        episode.steps.pop()
    elif defect == "transient":
        episode.success = True
    else:
        info["success_evidence"][defect] = {
            "target_id": "other", "goal_position_m": [1, 1, 1], "target_velocity_m_s": [0, 0, 0.2],
            "distance_m": 0.1, "stable_steps": True,
        }[defect]
    with pytest.raises(ValueError):
        _verify_clutter_episode(episode)


def test_recorded_placement_includes_boundaries_and_resets_after_motion():
    env = _example()
    env.goal_pos = [0, 0, 0]
    env.target_object.pose.p = [DISTANCE_METRES, 0, 0]
    env.target_object.linear_velocity = [0, SPEED_METRES_PER_SECOND, 0]
    previous = evaluate_clutter_placement(env)
    rows = []
    for _ in range(STABLE_STEPS):
        previous = evaluate_clutter_placement(env, previous)
        rows.append(previous)
    assert rows[-1]["success"]
    env.target_object.linear_velocity = [0, SPEED_METRES_PER_SECOND + 1e-6, 0]
    rows.append(evaluate_clutter_placement(env, rows[-1]))
    assert rows[-1]["reason"] == "target_moving" and rows[-1]["stable_steps"] == 0
    assert verify_clutter_trace(rows) == "selected"
    rows[-1]["target_velocity_m_s"] = [float("nan"), 0, 0]
    with pytest.raises(ValueError, match="invalid target_velocity"):
        verify_clutter_trace(rows)


def test_native_clutter_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("mani_skill")
    from mani_skill.utils.assets import DATA_SOURCES, is_data_source_downloaded
    from sapien import Pose

    if not is_data_source_downloaded("ycb"):
        pytest.skip("install the official ManiSkill YCB object assets")

    # This one-scene diagnostic uses real YCB meshes, not the unavailable train split.
    fixture = tmp_path / "ycb_train_5k.json.gz"
    actors = [
        {"model_id": "002_master_chef_can", "pose": [0, -0.13, 0.08, 1, 0, 0, 0], "rep_pts": [[0, 0, 0]]},
        {"model_id": "005_tomato_soup_can", "pose": [0, 0.13, 0.05, 1, 0, 0, 0], "rep_pts": None},
    ]
    fixture.write_bytes(gzip.compress(json.dumps([{"actors": actors}]).encode(), mtime=0))
    print(f"diagnostic fixture sha256={hashlib.sha256(fixture.read_bytes()).hexdigest()}")
    from mani_skill.envs.tasks.tabletop.pick_clutter_ycb import PickClutterYCBEnv

    monkeypatch.setattr(PickClutterYCBEnv, "DEFAULT_EPISODE_JSON", str(fixture))
    source = DATA_SOURCES["pick_clutter_ycb_configs"]
    monkeypatch.setattr(source, "output_dir", tmp_path.parent)
    monkeypatch.setattr(source, "target_path", tmp_path.name)
    monkeypatch.setenv("NYSSA_MANISKILL_SIM_BACKEND", "physx_cpu")
    monkeypatch.setenv("NYSSA_MANISKILL_RENDER_BACKEND", "cpu")
    monkeypatch.setenv("NYSSA_MANISKILL_MAX_EPISODE_STEPS", "7")
    engine = ManiSkillEngine()
    try:
        engine.load_task(TaskSpec.load("maniskill_pick_clutter_ycb"))
        obs, reset = engine.reset(10_000_000_000)
        assert len(reset["initial_task_state_sha256"]) == 64
        assert "initial_task_state_sha256" not in obs
        _, repeat_reset = engine.reset(10_000_000_000)
        assert repeat_reset["initial_task_state_sha256"] == reset["initial_task_state_sha256"]
        env = engine.env.unwrapped
        action = np.zeros(obs["action_space"]["shape"], dtype=np.float32)
        evidence = []
        frames = []

        def record(result):
            evidence.append(result["success_evidence"])
            frames.append(engine.render())

        obs, _, terminated, _, info = engine.step(action)
        assert not info["success"] and not terminated
        assert "success_evidence" not in obs
        record(info)

        # Place the selected body at the goal from simulator state. This is a
        # predicate fixture, not an attempt to solve the task with a policy.
        for step in range(STABLE_STEPS):
            env.target_object.set_pose(Pose(p=env.goal_pos[0].tolist()))
            env.target_object.set_linear_velocity([0, 0, 9.81 / env.control_freq])
            _, _, terminated, _, info = engine.step(action)
            assert info["success"] == (step == STABLE_STEPS - 1)
            assert not terminated
            record(info)
        env.target_object.set_pose(Pose(p=[0, -0.13, 0.08]))
        _, _, terminated, truncated, info = engine.step(action)
        assert truncated and not terminated and not info["success"]
        assert info["success_evidence"]["reason"] == "target_outside_goal"
        record(info)
        output = Path(os.environ.get("NYSSA_CLUTTER_FIXTURE_OUTPUT", str(tmp_path)))
        output.mkdir(parents=True, exist_ok=True)
        if output != tmp_path:
            shutil.copyfile(fixture, output / fixture.name)
        video = write_episode_video(frames, output, "clutter-predicate-diagnostic", 0, fps=4)
        assert video is not None
        (output / "scoring.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    finally:
        engine.close()
