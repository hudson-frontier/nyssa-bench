"""Verify the seven scored steps and replay frames of the PickClutterYCB diagnostic."""

import argparse
import json
from pathlib import Path

from nyssa_bench.engines.maniskill_clutter import (
    CLUTTER_PREDICATE,
    STABLE_STEPS,
    verify_clutter_trace,
)
from nyssa_bench.policies.identity import file_digest

SCENE_SHA256 = "a47b99fccffa8f2cac965556afb89459225579abaf8c9530f05bc2cd20231315"
REPLAY = Path("videos/clutter-predicate-diagnostic_episode_000000.mp4")
EXPECTED_STREAKS = (0, *range(1, STABLE_STEPS + 1), 0)


def verify_trace(rows, *, expected_streaks=EXPECTED_STREAKS):
    if not isinstance(rows, list) or not rows or (
        expected_streaks is not None and len(rows) != len(expected_streaks)
    ):
        raise ValueError("unexpected number of scoring steps")
    target = verify_clutter_trace(rows)
    if expected_streaks is not None:
        if not target.endswith("_002_master_chef_can"):
            raise ValueError("unexpected target in diagnostic scene")
        if tuple(row["stable_steps"] for row in rows) != tuple(expected_streaks):
            raise ValueError("scoring outcome differs from diagnostic streaks")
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
