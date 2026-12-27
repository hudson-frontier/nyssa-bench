import json
from types import SimpleNamespace

import numpy as np
import pytest

from nyssa_bench.datasets.import_maniskill import import_maniskill_demos
from nyssa_bench.policies.identity import file_digest
from scripts.peg_training_delay import (
    LEDGER,
    TOOL_LEDGER,
    check_sidecar,
    delayed_solver,
    read_requests,
    requested_actions,
    validate_delay_plan,
)


def _plan():
    return {"partition": "train", "task_id": "maniskill_peg_insertion_side", "env_id": "PegInsertionSide-v1",
            "source_controller": "pd_ee_delta_pose", "target_controller": "pd_ee_delta_pose",
            "peg_action_delay_steps": 2, "seeds": [4]}


def test_recording_resets_queue_and_excludes_pending_requests():
    actual, requests = [], {}
    env = SimpleNamespace(step=actual.append)

    def solve(env, *, seed):
        for i in range(5):
            env.step(np.full(7, (seed + i) / 10, dtype=np.float32))
        return seed

    collect = delayed_solver(solve, requests)
    for seed in (4, 5):
        assert collect(env, seed=seed) == seed
        executed = np.stack(actual[-5:])
        np.testing.assert_array_equal(executed[:2], 0)
        labels = requested_actions(requests[str(seed)], executed)
        np.testing.assert_array_equal(labels, executed[2:])
        assert labels.shape == (3, 7) and len(requests[str(seed)]) == 5
        assert env.step == actual.append
    with pytest.raises(ValueError, match="repeated"):
        collect(env, seed=4)


@pytest.mark.parametrize("defect", ["first", "queue", "missing", "unapplied", "nan", "width"])
def test_queue_rejects_mismatched_commands_and_invalid_tail(defect):
    proposals = np.ones((6, 7))
    applied = np.ones_like(proposals)
    applied[:2] = 0
    if defect == "first":
        applied[0, 1] = 0.25
    elif defect == "queue":
        applied[3, 4] = 0.5
    elif defect == "missing":
        proposals = proposals[:-1]
    elif defect == "unapplied":
        proposals[-1, 3] = 1.5
    elif defect == "nan":
        proposals[-1, 2] = np.nan
    else:
        proposals = proposals[:, :6]
    with pytest.raises(ValueError, match="Cartesian"):
        requested_actions(proposals.tolist(), applied)


@pytest.mark.parametrize("change", [
    {"partition": "development"}, {"task_id": "maniskill_push_cube"}, {"env_id": "Other-v1"},
    {"source_controller": "pd_joint_pos"}, {"peg_action_delay_steps": 1}, {"peg_action_delay_steps": 2.0},
])
def test_delayed_commands_are_restricted_to_the_training_recipe(tmp_path, change):
    with pytest.raises(ValueError, match="Cartesian training"):
        validate_delay_plan({**_plan(), **change}, tmp_path)


def test_ledger_requires_declared_delay_matching_sidecars_and_pinned_bytes(tmp_path):
    path = tmp_path / LEDGER
    path.write_text(json.dumps({"4": [[0] * 7]}))
    hashes = {LEDGER: file_digest(path)}
    plan = _plan()
    records = read_requests(tmp_path, plan, hashes=hashes)
    check_sidecar({"nyssa_peg_action_delay_steps": 2, "nyssa_partition": "train"}, records)
    with pytest.raises(ValueError, match="recording differs"):
        check_sidecar({}, records)
    with pytest.raises(ValueError, match="undeclared"):
        check_sidecar({"nyssa_peg_action_delay_steps": 2}, None)
    with pytest.raises(ValueError, match="undeclared"):
        read_requests(tmp_path, {})
    with pytest.raises(ValueError, match="audit"):
        read_requests(tmp_path, plan, hashes={})
    path.write_text("{}")
    with pytest.raises(ValueError, match="audit"):
        read_requests(tmp_path, plan, hashes=hashes)
    with pytest.raises(ValueError, match="planned training seeds"):
        read_requests(tmp_path, plan)


@pytest.mark.parametrize("marker", ["nyssa_peg_action_delay_steps", "nyssa_teacher_action_delay_steps"])
def test_generic_import_cannot_mislabel_executed_actions(tmp_path, marker):
    pytest.importorskip("h5py")
    (tmp_path / "recording.h5").touch()
    (tmp_path / "recording.json").write_text(json.dumps({marker: 2}))
    with pytest.raises(ValueError, match="proposal-aware"):
        import_maniskill_demos(tmp_path, tmp_path / "out")


def test_legacy_peg_ledger_never_defaults_to_clean_training(tmp_path):
    plan = _plan()
    del plan["peg_action_delay_steps"]
    (tmp_path / "verified-proposals.json").write_text("{}")
    with pytest.raises(ValueError, match="legacy delayed"):
        read_requests(tmp_path, plan)


@pytest.mark.parametrize(("task", "env"), [
    ("maniskill_stack_cube", "StackCube-v1"), ("maniskill_pull_cube_tool", "PullCubeTool-v1"),
    ("maniskill_pick_cube", "PickCube-v1"),
    ("maniskill_place_sphere", "PlaceSphere-v1"), ("maniskill_plug_charger", "PlugCharger-v1"),
])
def test_new_tasks_use_their_own_delay_marker_and_pinned_ledger(tmp_path, task, env):
    plan = {**_plan(), "task_id": task, "env_id": env}
    with pytest.raises(ValueError, match="wrong Cartesian"):
        validate_delay_plan(plan, tmp_path)
    plan["teacher_action_delay_steps"] = plan.pop("peg_action_delay_steps")
    ledger = tmp_path / TOOL_LEDGER
    ledger.write_text(json.dumps({"4": [[0] * 7] * 3}))
    hashes = {TOOL_LEDGER: file_digest(ledger)}
    requests = read_requests(tmp_path, plan, hashes=hashes)
    sidecar = {"nyssa_teacher_action_delay_steps": 2, "nyssa_partition": "train"}
    check_sidecar(sidecar, requests, plan)
    with pytest.raises(ValueError, match="undeclared"):
        check_sidecar(sidecar, None, plan)
    with pytest.raises(ValueError, match="undeclared"):
        check_sidecar(sidecar, requests, _plan())
    with pytest.raises(ValueError, match="Cartesian training"):
        validate_delay_plan({**plan, "env_id": "PegInsertionSide-v1"}, tmp_path)
    with pytest.raises(ValueError, match="Cartesian training"):
        validate_delay_plan({**plan, "partition": "development"}, tmp_path)
    ledger.write_text("{}")
    with pytest.raises(ValueError, match="ledger differs"):
        read_requests(tmp_path, plan, hashes=hashes)
    (tmp_path / LEDGER).write_text("{}")
    with pytest.raises(ValueError, match="additional proposal"):
        read_requests(tmp_path, plan)
