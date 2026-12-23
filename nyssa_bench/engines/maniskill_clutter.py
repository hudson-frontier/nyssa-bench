from __future__ import annotations

from typing import Any

import numpy as np

from nyssa_bench.recovery.state import state_sha256

CLUTTER_PREDICATE = "nyssa-maniskill-clutter-placement-v1"
DISTANCE_METRES = 0.035
SPEED_METRES_PER_SECOND = 0.05
STABLE_STEPS = 5


def clutter_reset_state_sha256(environment: Any, placement: dict[str, Any]) -> str:
    """Bind privileged task identity without adding it to the policy observation."""
    actors = environment.all_objects._objs
    positions = environment.all_objects.pose.raw_pose.detach().cpu().numpy()
    if positions.shape != (len(actors), 7) or not np.isfinite(positions).all():
        raise ValueError("PickClutterYCB requires finite initial poses for all scene objects")
    names = [actor.name for actor in actors]
    if len(names) != len(set(names)) or placement["target_id"] not in names:
        raise ValueError("PickClutterYCB requires distinct object identities and a selected target")
    return state_sha256({
        "predicate": CLUTTER_PREDICATE,
        "target": placement["target_id"],
        "goal_position_m": placement["goal_position_m"],
        "objects": dict(zip(names, positions.tolist(), strict=True)),
    })


def evaluate_clutter_placement(
    environment: Any,
    previous: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score the selected object in the simulator's world frame."""
    try:
        target = environment.target_object
        (entity,) = target._objs
        target_id = entity.name
        position = _world_vector(target.pose.p)
        goal = _world_vector(environment.goal_pos)
        velocity = _world_vector(target.linear_velocity)
        if not isinstance(target_id, str) or not target_id:
            raise ValueError("missing target identity")
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("PickClutterYCB is unscorable without one identified target, goal and velocity") from exc
    if previous is not None and target_id != previous["target_id"]:
        raise ValueError("PickClutterYCB target changed within the episode")

    distance = float(np.linalg.norm(position - goal))
    speed = float(np.linalg.norm(velocity))
    within_goal = distance <= DISTANCE_METRES and speed <= SPEED_METRES_PER_SECOND
    streak = 0
    if previous is not None and within_goal:
        streak = previous["stable_steps"] + 1
    success = streak >= STABLE_STEPS
    if success:
        reason = "stable_at_goal"
    elif distance > DISTANCE_METRES:
        reason = "target_outside_goal"
    elif speed > SPEED_METRES_PER_SECOND:
        reason = "target_moving"
    else:
        reason = "stability_window_incomplete"
    return {
        "predicate": CLUTTER_PREDICATE,
        "privilege": "simulator_state",
        "coordinate_frame": "world",
        "target_id": target_id,
        "target_position_m": position.tolist(),
        "goal_position_m": goal.tolist(),
        "target_velocity_m_s": velocity.tolist(),
        "distance_m": distance,
        "speed_m_s": speed,
        "stable_steps": streak,
        "success": success,
        "reason": reason,
    }


def _world_vector(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    vector = np.asarray(value, dtype=float)
    if vector.shape == (1, 3):
        vector = vector[0]
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError("expected one finite world-space 3-vector")
    return vector
