"""Check ManiSkill 3.0.1 PegInsertionSide post-action verdicts."""

from typing import Any

import numpy as np

from nyssa_bench.core.episode import EpisodeResult

PEG_TASK = "maniskill_peg_insertion_side"


def _numbers(value: Any, count: int) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if array.size != count or array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError("PegInsertionSide requires finite hole-frame measurements")
    return array.reshape(count)


def peg_radius(raw: Any) -> float:
    extra = raw.get("extra") if isinstance(raw, dict) else None
    if not isinstance(extra, dict):
        raise ValueError("missing PegInsertionSide hole geometry")
    radius = float(_numbers(extra.get("box_hole_radius"), 1)[0])
    if radius <= 0:
        raise ValueError("invalid PegInsertionSide hole radius")
    return radius


def verify_peg_step(info: dict[str, Any], radius: float) -> None:
    """Use the simulator's component-wise bounds and native float precision."""
    position = _numbers(info.get("peg_head_pos_at_hole"), 3)
    x, y, z = position
    # The live comparison is performed by the float32 simulator, including
    # at the inclusive -15 mm boundary. Serialized values round-trip as floats.
    expected = bool(x >= float(np.float32(-0.015)) and abs(y) <= radius and abs(z) <= radius)
    if info.get("success") is not expected:
        raise ValueError("PegInsertionSide verdict differs from the post-action head position")


def verify_peg_episode(episode: EpisodeResult, *, observation_noise: bool) -> None:
    """Keep the fixed hole radius independent of any policy observation noise."""
    radius = None
    for step in episode.steps:
        recorded = step.info.get("peg_hole_radius_m")
        if recorded is None and observation_noise:
            raise ValueError("missing unperturbed PegInsertionSide radius")
        if recorded is None:
            current = peg_radius(step.observation.get("raw"))
        else:
            current = float(_numbers(recorded, 1)[0])
            if not observation_noise and current != peg_radius(step.observation.get("raw")):
                raise ValueError("PegInsertionSide radius differs from the observation")
        if current <= 0 or (radius is not None and current != radius):
            raise ValueError("invalid or changing PegInsertionSide hole radius")
        radius = current
        verify_peg_step(step.info, radius)
    if not episode.steps or episode.success is not episode.steps[-1].info["success"]:
        raise ValueError("PegInsertionSide outcome differs from the final verdict")
