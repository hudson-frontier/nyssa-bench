"""Validate stressor evidence shared by policy tracks and the reference audit."""

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from nyssa_bench.core.episode import EpisodeResult
from nyssa_bench.stressors.builtin import ActionDelayStressor
from nyssa_bench.stressors.protocol import StressorConfig


def validate_applied_shift(episodes: Iterable[EpisodeResult], config: StressorConfig) -> None:
    specs = [spec.to_dict() for spec in config.stressors]
    delay = None
    if len(specs) == 1 and config.stressors[0].stressor_id == "action_delay":
        delay = ActionDelayStressor().resolve_parameters(config.stressors[0])
    elif any(spec.stressor_id == "action_delay" for spec in config.stressors):
        raise ValueError("delay audit requires action_delay as the only shift")
    replayed = False
    for episode in episodes:
        context = episode.stressor_context
        applications = context.get("applications", [])
        if (
            context.get("condition_id") != config.condition_id
            or not isinstance(applications, list)
            or len(applications) != len(specs)
            or any(
                not isinstance(app, Mapping)
                or app.get("status") != "applied"
                or app.get("stressor_id") != spec["stressor_id"]
                or app.get("requested") != spec
                for app, spec in zip(applications, specs)
            )
        ):
            raise ValueError(f"episode {episode.task_id}/{episode.episode_index} lacks matching applied shift evidence")
        if delay is not None:
            if applications[0].get("applied_parameters") != delay:
                raise ValueError("episode reports different applied action delay parameters")
            replayed |= validate_delay_trace(episode, delay["delay_steps"])
    if delay is not None and not replayed:
        raise ValueError("shifted run contains no distinguishable delayed command after warm-up")


def validate_delay_trace(episode: EpisodeResult, delay_steps: int) -> bool:
    replayed = False
    proposed = []
    for index, step in enumerate(episode.steps):
        before = _numeric_action(step.info.get("action_before_stressors"))
        executed = _numeric_action(step.action)
        proposed.append(before)
        expected = np.zeros_like(before) if index < delay_steps else proposed[index - delay_steps]
        if before.shape != executed.shape or not np.array_equal(executed, expected):
            raise ValueError(
                f"executed action does not match the declared {delay_steps}-step delay "
                f"for {episode.task_id}/{episode.episode_index} at step {index}"
            )
        if index >= delay_steps and not np.array_equal(executed, before):
            replayed = True
    if not proposed:
        raise ValueError(f"episode {episode.task_id}/{episode.episode_index} lacks an action delay trace")
    return replayed


def _numeric_action(value: Any) -> np.ndarray:
    action = np.asarray(value)
    if not action.size or action.dtype.kind not in "iuf" or not np.isfinite(action).all():
        raise ValueError("action delay trace must contain finite numeric actions")
    return action
