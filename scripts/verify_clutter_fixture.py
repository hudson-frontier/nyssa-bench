"""Verify the seven scored steps and replay frames of the PickClutterYCB diagnostic."""

import argparse
import json
import math
from pathlib import Path

from nyssa_bench.engines.maniskill_clutter import (
    CLUTTER_PREDICATE,
    DISTANCE_METRES,
    SPEED_METRES_PER_SECOND,
    STABLE_STEPS,
)
from nyssa_bench.policies.identity import file_digest

SCENE_SHA256 = "a47b99fccffa8f2cac965556afb89459225579abaf8c9530f05bc2cd20231315"
REPLAY = Path("videos/clutter-predicate-diagnostic_episode_000000.mp4")
EXPECTED_STREAKS = (0, *range(1, STABLE_STEPS + 1), 0)


def _vector(row, key):
    values = row[key]
    if not isinstance(values, list) or len(values) != 3 or any(
        type(value) not in (int, float) or not math.isfinite(value) for value in values
    ):
        raise ValueError(f"invalid {key} in scoring trace")
    return values


def verify_trace(rows, *, expected_streaks=EXPECTED_STREAKS):
    if not isinstance(rows, list) or not rows or (
        expected_streaks is not None and len(rows) != len(expected_streaks)
    ):
        raise ValueError("unexpected number of scoring steps")
    target = rows[0]["target_id"]
    goal = _vector(rows[0], "goal_position_m")
    if not isinstance(target, str) or not target or (
        expected_streaks is not None and not target.endswith("_002_master_chef_can")
    ):
        raise ValueError("unexpected target in diagnostic scene")

    streak = 0
    for step, row in enumerate(rows):
        if (
            row["predicate"] != CLUTTER_PREDICATE
            or row["privilege"] != "simulator_state"
            or row["coordinate_frame"] != "world"
            or row["target_id"] != target
            or _vector(row, "goal_position_m") != goal
        ):
            raise ValueError(f"scoring identity differs at step {step}")
        distance = math.dist(_vector(row, "target_position_m"), goal)
        speed = math.hypot(*_vector(row, "target_velocity_m_s"))
        if distance > DISTANCE_METRES:
            streak, reason = 0, "target_outside_goal"
        elif speed > SPEED_METRES_PER_SECOND:
            streak, reason = 0, "target_moving"
        else:
            streak += 1
            reason = "stable_at_goal" if streak >= STABLE_STEPS else "stability_window_incomplete"
        for key, value in (("distance_m", distance), ("speed_m_s", speed)):
            if type(row[key]) not in (float, int) or not math.isclose(
                row[key], value, rel_tol=1e-9, abs_tol=1e-12
            ):
                raise ValueError(f"{key} differs at step {step}")
        if (
            type(row["stable_steps"]) is not int
            or row["stable_steps"] != streak
            or (expected_streaks is not None and streak != expected_streaks[step])
            or row["success"] is not (streak >= STABLE_STEPS)
            or row["reason"] != reason
        ):
            raise ValueError(f"scoring outcome differs at step {step}")
    return target


def verify(root):
    import imageio.v2 as imageio

    if file_digest(root / "ycb_train_5k.json.gz") != SCENE_SHA256:
        raise ValueError("unexpected diagnostic scene")
    trace = root / "scoring.json"
    replay = root / REPLAY
    trace_sha256 = file_digest(trace)
    replay_sha256 = file_digest(replay)
    rows = json.loads(trace.read_bytes())
    target = verify_trace(rows)

    with imageio.get_reader(replay, format="FFMPEG") as video:
        frames = video.count_frames()
        if frames != len(rows):
            raise ValueError(f"expected {len(rows)} replay frames, decoded {frames}")
        for step in range(frames):
            frame = video.get_data(step)
            if frame.ndim != 3 or not frame.size or frame.shape[-1] != 3:
                raise ValueError(f"invalid RGB frame {step}")
    if file_digest(trace) != trace_sha256 or file_digest(replay) != replay_sha256:
        raise ValueError("diagnostic files changed during verification")
    return {
        "predicate": CLUTTER_PREDICATE,
        "target_id": target,
        "decoded_frames": frames,
        "success_frame": STABLE_STEPS,
        "drop_frame": STABLE_STEPS + 1,
        "final_success": rows[-1]["success"],
        "trace_sha256": trace_sha256,
        "replay_sha256": replay_sha256,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    args = parser.parse_args()
    try:
        result = verify(args.fixture)
    except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError) as exc:
        parser.exit(1, f"invalid clutter diagnostic: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
