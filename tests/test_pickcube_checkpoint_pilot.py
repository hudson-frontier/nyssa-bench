from types import SimpleNamespace

import pytest

from nyssa_bench.core.episode import StepRecord
from scripts.pickcube_checkpoint_pilot import describe_pair, summarize_pairs


def test_ten_ties_cannot_pass_precision_gate():
    rows = [{"baseline_success": False, "candidate_success": False}] * 10
    result = summarize_pairs(rows, margin=0.10, max_width=0.20)
    assert result["outcome_counts"]["both_failure"] == 10
    assert result["paired_success_difference"] == 0
    assert result["decision"] == "inconclusive"
    assert result["ci95"][0] < 0 < result["ci95"][1]
    with pytest.raises(ValueError, match="exactly ten"):
        summarize_pairs(rows[:-1], margin=0.10, max_width=0.20)


def test_deliberate_regression_fails():
    rows = [{"baseline_success": True, "candidate_success": False}] * 10
    assert summarize_pairs(rows, margin=0.10, max_width=0.20)["decision"] == "fail"


def test_replay_cues_on_executed_divergence_after_delay():
    def episode(last):
        return SimpleNamespace(
            task_id="maniskill_pick_cube", seed=512000000, episode_index=0,
            success=False, failure_ledger=None, replay_path="videos/demo.mp4",
            steps=[StepRecord({}, [value], 0, False, False, {
                "proposed_action": [last], "proposed_action_timestamp": index,
            }) for index, value in enumerate((0.0, 0.0, last))],
        )

    baseline = episode(0.25)
    candidate = episode(0.5)
    pair = describe_pair("shifted", baseline, candidate, 1e-6, delay_steps=2)
    assert pair["first_executed_action_difference"] == 2
    assert pair["cue_step"] == 2
    assert pair["candidate"]["executed_action_age_steps"] == 2
    assert describe_pair("shifted", baseline, baseline, 1e-6)["first_executed_action_difference"] is None
