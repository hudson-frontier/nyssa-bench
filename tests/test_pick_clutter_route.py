from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from nyssa_bench.datasets.import_maniskill import ENV_TO_TASK_ID
from nyssa_bench.engines.maniskill_clutter import (
    CLUTTER_PREDICATE,
    clutter_success_predicate,
    evaluate_clutter_placement,
)
from nyssa_bench.recovery.state import state_sha256
from scripts.audit_reference_planner_demos import _clutter_metrics, _clutter_traces
from scripts.collect_reference_planner_demos import (
    NATIVE_CARTESIAN_ROUTES,
    ROUTES,
    write_json,
)
from scripts.pick_clutter_route import (
    ENV_ID,
    HORIZON,
    SCENE_SHA256,
    TASK_ID,
    solve_pick_clutter,
)


def _fixture():
    target = SimpleNamespace(
        _objs=[SimpleNamespace(name="scene-0_set_0_can")], pose=SimpleNamespace(p=[0.0, 0.0, 0.4]),
        linear_velocity=[0.0, 0.0, 0.0],
    )
    scene = SimpleNamespace(target_object=target, goal_pos=[0.0, 0.0, 0.4])
    previous = evaluate_clutter_placement(scene)
    rows = []
    for _ in range(HORIZON):
        previous = evaluate_clutter_placement(scene, previous)
        rows.append(previous)
    pose = [0.0, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0]
    actor = target._objs[0].name
    initial = state_sha256({"predicate": CLUTTER_PREDICATE, "target": actor, "goal_position_m": scene.goal_pos,
                            "objects": {actor: pose}})
    trace = {"initial_state_sha256": initial, "target_id": actor, "goal": scene.goal_pos, "steps": rows,
             "target_pose": [pose.copy() for _ in range(HORIZON + 1)], "tcp_pose": [pose.copy() for _ in range(HORIZON + 1)]}
    group = {"actions": np.zeros((HORIZON, 7)), "success": np.array([row["success"] for row in rows])}
    state = np.tile(pose + [0.0] * 6, (HORIZON + 1, 1))
    group["env_states/actors"] = {"set_0_can": state, "goal_site": state.copy()}
    return {"source": {"7": trace}, "replay": {"7": deepcopy(trace)}}, group


def test_clutter_distinguishes_recorded_motion_from_policy_observations():
    assert NATIVE_CARTESIAN_ROUTES[TASK_ID] is solve_pick_clutter
    assert ROUTES[TASK_ID] == (ENV_ID, ())
    assert ENV_TO_TASK_ID[ENV_ID] == TASK_ID
    traces, group = _fixture()
    metrics = _clutter_metrics(traces, 7, group, group)
    assert metrics["target_pose"]["max_m"] == 0
    assert metrics["tcp_pose"]["max_rotation_rad"] == 0
    traces["replay"]["7"]["tcp_pose"][3][1] += 0.02
    assert _clutter_metrics(traces, 7, group, group)["tcp_pose"]["max_m"] == pytest.approx(0.02)


@pytest.mark.parametrize("defect", [
    "scene", "target", "streak", "velocity", "position", "outcome", "goal",
    "actor_velocity", "actor_start", "goal_site", "missing_actor", "missing_orientation",
])
def test_clutter_recomputes_source_and_replay_evidence(defect):
    traces, group = _fixture()
    changed = traces["replay"]["7"]
    replay = deepcopy(group)
    if defect == "scene":
        changed["initial_state_sha256"] = "b" * 64
    elif defect == "target":
        changed["target_id"] = "other"
    elif defect == "streak":
        changed["steps"][8]["stable_steps"] = 1
    elif defect == "velocity":
        changed["steps"][8]["target_velocity_m_s"][0] = 0.2
    elif defect == "position":
        changed["target_pose"][8][0] = 0.25
    elif defect == "outcome":
        replay["success"][-1] = False
    elif defect == "actor_velocity":
        replay["env_states/actors"]["set_0_can"][100, 8] = 0.2
    elif defect == "actor_start":
        replay["env_states/actors"]["set_0_can"][0, 0] = 0.2
    elif defect == "goal_site":
        replay["env_states/actors"]["goal_site"][-1, 2] = 0.1
    elif defect == "missing_actor":
        del replay["env_states/actors"]["set_0_can"]
    elif defect == "missing_orientation":
        for role in ("source", "replay"):
            traces[role]["7"]["tcp_pose"] = [pose[:3] for pose in traces[role]["7"]["tcp_pose"]]
    else:
        changed["goal"] = [0.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        _clutter_metrics(traces, 7, group, replay)


def test_clutter_contract_requires_complete_scoring_and_full_horizon(tmp_path):
    traces, _ = _fixture()
    plan = {"task_id": TASK_ID, "env_id": ENV_ID, "scene_sha256": SCENE_SHA256,
            "horizon_steps": HORIZON, "success_predicate": clutter_success_predicate(),
            "source_controller": "pd_ee_delta_pose", "target_controller": "pd_ee_delta_pose"}
    recordings = {"source": {7: {}}, "replay": {7: {}}}
    write_json(tmp_path / "clutter-scoring.json", traces)
    assert _clutter_traces(tmp_path, plan, recordings) == traces
    for update in ({"horizon_steps": 76}, {"scene_sha256": "0" * 64}, {"success_predicate": {}}):
        with pytest.raises(ValueError, match="contract"):
            _clutter_traces(tmp_path, {**plan, **update}, recordings)
    del traces["replay"]["7"]
    write_json(tmp_path / "clutter-scoring.json", traces)
    with pytest.raises(ValueError, match="traces differ"):
        _clutter_traces(tmp_path, plan, recordings)
