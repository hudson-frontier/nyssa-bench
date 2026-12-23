"""Verify the paired positive and zero-action PickClutterYCB replay evidence."""

import argparse
import json
import math
from pathlib import Path

from nyssa_bench.policies.identity import file_digest
from scripts.verify_clutter_fixture import verify_trace


SCENE_SHA256 = "70ec176c7036f326ea7813b77f8c03bea9db5960198498957a49b2895a9ec338"
TASK_ID = "maniskill_pick_clutter_ycb"
HORIZON = 150


def _read(root, relative):
    return json.loads((root / relative).read_bytes())


def _verify_record(root, report, content_names):
    video = report["video"]
    expected = set(content_names) | {video}
    if set(report["sha256"]) != expected or video in content_names:
        raise ValueError("replay report must pin the action, scoring, and video artifacts")
    for name, digest in report["sha256"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or file_digest(path) != digest:
            raise ValueError("clutter replay artifact digest differs")
    return root / video


def _check_commands(rows, *, zero):
    for step, row in enumerate(rows):
        command = row["action"]
        if not isinstance(command, list) or len(command) != 7 or any(
            type(value) not in (float, int) or not math.isfinite(value) or abs(value) > 1
            for value in command
        ):
            raise ValueError(f"invalid Cartesian control command at step {step}")
        if zero and any(command):
            raise ValueError(f"zero-action replay contains a nonzero command at step {step}")


def _decode(video, expected_frames):
    import imageio.v2 as imageio

    with imageio.get_reader(video, format="FFMPEG") as reader:
        count = 0
        for frame in reader.iter_data():
            if frame.ndim != 3 or not frame.size or frame.shape[-1] != 3:
                raise ValueError("clutter video contains an invalid RGB frame")
            count += 1
    if count != expected_frames:
        raise ValueError("clutter video frame count differs from its action trace")


def verify(root):
    root = Path(root).resolve()
    success = _read(root, "verification.json")
    control = _read(root, "zero-control-verification.json")
    for report in (success, control):
        if report["task"] != TASK_ID or report["scene_sha256"] != SCENE_SHA256:
            raise ValueError("unexpected PickClutterYCB task or scene identity")
    steps = success["steps"]
    if success["seed"] != control["seed"] or type(steps) is not int or not 0 < steps <= HORIZON or control["steps"] != steps:
        raise ValueError("clutter replays must have the same start and step count")
    success_video = _verify_record(root, success, ("source.json", "scoring.json"))
    control_video = _verify_record(root, control, ("zero-control.json",))
    source = _read(root, "source.json")
    replay = _read(root, "scoring.json")
    negative = _read(root, "zero-control.json")
    if any(not isinstance(rows, list) or len(rows) != steps for rows in (source, replay, negative)):
        raise ValueError("clutter replay trace length differs from its report")
    _check_commands(source, zero=False)
    _check_commands(negative, zero=True)
    source_scores = [row["scoring"] for row in source]
    negative_scores = [row["scoring"] for row in negative]
    target = verify_trace(source_scores, expected_streaks=None)
    if verify_trace(replay, expected_streaks=None) != target or verify_trace(negative_scores, expected_streaks=None) != target:
        raise ValueError("clutter replays used different targets")
    if replay[0]["goal_position_m"] != negative_scores[0]["goal_position_m"]:
        raise ValueError("clutter replays used different goal positions")
    for original, repeated in zip(source_scores, replay, strict=True):
        if any(original[key] != repeated[key] for key in ("goal_position_m", "success", "stable_steps")):
            raise ValueError("clutter action replay disagrees with the source score")
        for key in ("target_position_m", "target_velocity_m_s"):
            if any(abs(a - b) > 1e-6 for a, b in zip(original[key], repeated[key], strict=True)):
                raise ValueError("clutter action replay disagrees with the source motion")
    if not replay[-1]["success"] or any(row["success"] for row in negative_scores):
        raise ValueError("clutter result does not contain the expected positive and negative outcomes")
    # These recordings include the reset frame and a frame after each action.
    _decode(success_video, steps + 1)
    _decode(control_video, steps + 1)
    return {"task": TASK_ID, "seed": success["seed"], "target": target, "steps": steps,
            "positive_success": True, "zero_action_success": False,
            "positive_video_sha256": file_digest(success_video), "negative_video_sha256": file_digest(control_video)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.fixture), indent=2))
    except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError) as exc:
        parser.exit(1, f"invalid clutter action replay: {exc}\n")


if __name__ == "__main__":
    main()
