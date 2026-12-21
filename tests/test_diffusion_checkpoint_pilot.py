import numpy as np
import pytest

from nyssa_bench.core.episode import EpisodeResult, StepRecord
from scripts.diffusion_checkpoint_pilot import verify_episode


def episode_and_trace(delay):
    episode = EpisodeResult("maniskill_pick_cube", 0, 515000000, False, None, {})
    plans, executed_ns, proposals = {}, {}, []
    for index in range(6):
        start = index - index % 4
        age = index - start
        if age == 0:
            plans[start] = {"started_ns": start * 10, "generated_ns": start * 10 + 1,
                            "actions": (np.arange(112).reshape(16, 7) / 112 + start / 100).tolist(),
                            "history": [[max(0, start - 1)] + [0] * 127, [start] + [0] * 127]}
        proposed = plans[start]["actions"][1 + age]
        proposals.append(proposed)
        action = proposals[index - delay] if index >= delay else [0.0] * 7
        episode.steps.append(StepRecord({"raw": [index]}, action, 0, False, index == 5, {
            "proposed_action_timestamp": start, "proposed_action_age_steps": age,
            "policy_action_chunk_size": 4 if age == 0 else 0, "action_before_stressors": proposed,
        }))
        executed_ns[index] = index * 10 + 2
    return episode, {"plans": plans, "executed_ns": executed_ns}


@pytest.mark.parametrize("delay", [0, 2])
def test_audit_checks_commit_window_and_a_partial_last_chunk(delay):
    episode, trace = episode_and_trace(delay)
    result = verify_episode(episode, trace, delay)
    assert result["chunks"] == 2
    assert result["final_chunk_commands"] == 2
    assert [step["planned_age_steps"] for step in result["action_ages"]] == [i % 4 for i in range(6 - delay)]
    assert all(step["injected_delay_steps"] == delay for step in result["action_ages"])
    trace["plans"][4]["history"][0][0] = 0
    with pytest.raises(ValueError, match="model history"):
        verify_episode(episode, trace, delay)


def test_audit_rejects_warmup_and_wrong_delayed_command():
    episode, trace = episode_and_trace(2)
    episode.steps[3].action = episode.steps[3].info["action_before_stressors"]
    with pytest.raises(ValueError, match="declared 2-step delay"):
        verify_episode(episode, trace, 2)
