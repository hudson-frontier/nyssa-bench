from __future__ import annotations

import math
from typing import Any

import numpy as np

from nyssa_bench.recovery.state import state_sha256

CLUTTER_PREDICATE = "nyssa-maniskill-clutter-placement-v1"
DISTANCE_METRES = 0.035
SPEED_METRES_PER_SECOND = 0.05
STABLE_STEPS = 5
CLUTTER_HORIZON = 150


def clutter_joint_observations(raw: Any, *, frames: int) -> dict[str, np.ndarray]:
    """Read only the two joint streams from the pinned state_dict observation."""
    if not hasattr(raw, "keys") or set(raw.keys()) != {"agent", "extra"}:
        raise ValueError("PickClutterYCB requires the native joint observation")
    agent, extra = raw["agent"], raw["extra"]
    if (
        not hasattr(agent, "keys") or set(agent.keys()) != {"qpos", "qvel"}
        or not hasattr(extra, "keys") or len(extra) != 0
    ):
        raise ValueError("PickClutterYCB policy observations must contain only joint positions and velocities")
    streams = {}
    for name in ("qpos", "qvel"):
        values = np.asarray(agent[name])
        if values.shape != (frames, 9) or values.dtype.kind not in "fiu" or not np.isfinite(values).all():
            raise ValueError("PickClutterYCB requires nine finite joint values per frame")
        streams[name] = values
    return streams


def clutter_success_predicate() -> dict[str, Any]:
    """Declare the placement rule used by the reference simulator."""
    return {
        "engine_env_id": "PickClutterYCB-v1",
        "predicate": CLUTTER_PREDICATE,
        "target": "simulator_selected_object",
        "coordinate_frame": "world",
        "maximum_distance_m": DISTANCE_METRES,
        "maximum_speed_m_s": SPEED_METRES_PER_SECOND,
        "consecutive_control_steps": STABLE_STEPS,
        "score_at": "final_step",
        "terminate_on_success": False,
    }


def _trace_vector(row: dict[str, Any], key: str) -> list[float]:
    values = row.get(key)
    if not isinstance(values, list) or len(values) != 3 or any(
        type(value) not in (int, float) or not math.isfinite(value) for value in values
    ):
        raise ValueError(f"invalid {key} in scoring trace")
    return values


def verify_clutter_trace(rows: list[dict[str, Any]]) -> str:
    """Recompute all post-action placement verdicts, excluding the reset observation."""
    if not rows or not all(isinstance(row, dict) for row in rows):
        raise ValueError("missing PickClutterYCB scoring evidence")
    target = rows[0].get("target_id")
    if not isinstance(target, str) or not target.strip():
        raise ValueError("missing target in scoring trace")
    goal = _trace_vector(rows[0], "goal_position_m")
    streak = 0
    for step, row in enumerate(rows):
        if (
            row.get("predicate") != CLUTTER_PREDICATE
            or row.get("privilege") != "simulator_state"
            or row.get("coordinate_frame") != "world"
            or row.get("target_id") != target
            or _trace_vector(row, "goal_position_m") != goal
        ):
            raise ValueError(f"scoring identity differs at step {step}")
        distance = math.dist(_trace_vector(row, "target_position_m"), goal)
        speed = math.hypot(*_trace_vector(row, "target_velocity_m_s"))
        if distance > DISTANCE_METRES:
            streak, reason = 0, "target_outside_goal"
        elif speed > SPEED_METRES_PER_SECOND:
            streak, reason = 0, "target_moving"
        else:
            streak += 1
            reason = "stable_at_goal" if streak >= STABLE_STEPS else "stability_window_incomplete"
        for key, value in (("distance_m", distance), ("speed_m_s", speed)):
            if type(row.get(key)) not in (float, int) or not math.isfinite(value) or not math.isclose(
                row[key], value, rel_tol=1e-9, abs_tol=1e-12
            ):
                raise ValueError(f"{key} differs at step {step}")
        if (
            type(row.get("stable_steps")) is not int
            or row["stable_steps"] != streak
            or row.get("success") is not (streak >= STABLE_STEPS)
            or row.get("reason") != reason
        ):
            raise ValueError(f"scoring outcome differs at step {step}")
    return target


def clutter_reset_state_sha256(environment: Any, placement: dict[str, Any]) -> str:
    """Bind privileged task identity without adding it to the policy observation."""
    actors = environment.all_objects._objs
    poses = environment.all_objects.pose.raw_pose.detach().cpu().numpy()
    if poses.shape != (len(actors), 7) or not np.isfinite(poses).all():
        raise ValueError("PickClutterYCB requires finite initial poses for all scene objects")
    names = [actor.name for actor in actors]
    if len(names) != len(set(names)) or placement["target_id"] not in names:
        raise ValueError("PickClutterYCB requires distinct object identities and a selected target")
    return state_sha256({
        "predicate": CLUTTER_PREDICATE,
        "target": placement["target_id"],
        "goal_position_m": placement["goal_position_m"],
        "objects": dict(zip(names, poses.tolist(), strict=True)),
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
