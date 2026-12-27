"""Verify the paired positive and zero-action PickClutterYCB replay evidence."""

import argparse
import json
import math
import re
from pathlib import Path

from nyssa_bench.engines.maniskill_clutter import CLUTTER_HORIZON
from nyssa_bench.policies.identity import file_digest
from scripts.verify_clutter_fixture import verify_trace

SCENE_SHA256 = "70ec176c7036f326ea7813b77f8c03bea9db5960198498957a49b2895a9ec338"
TASK_ID = "maniskill_pick_clutter_ycb"
HORIZON = CLUTTER_HORIZON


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


def _check_pair(success, control, *, allow_partial):
    for report in (success, control):
        if report["task"] != TASK_ID or report["scene_sha256"] != SCENE_SHA256:
            raise ValueError("unexpected PickClutterYCB task or scene identity")
        if type(report["seed"]) is not int or report["seed"] < 0 or type(report["steps"]) is not int:
            raise ValueError("expected integer replay start and step count")
    steps = success["steps"]
    if success["seed"] != control["seed"] or not 0 < steps <= HORIZON or control["steps"] != steps:
        raise ValueError("clutter replays must have the same start and step count")
    if steps != HORIZON and not allow_partial:
        raise ValueError("final placement requires the complete 150-step horizon")
    scene = success.get("initial_task_state_sha256")
    needs_scene = steps == HORIZON or any("initial_task_state_sha256" in row for row in (success, control))
    if needs_scene and (
        not isinstance(scene, str) or not re.fullmatch("[0-9a-f]{64}", scene)
        or scene != control.get("initial_task_state_sha256")
    ):
        raise ValueError("clutter replays require the same initial scene digest")
    if success.get("success", True) is not True or control.get("success", False) is not False:
        raise ValueError("clutter reports contradict their expected outcomes")
    return steps


def verify(root, *, allow_partial=False):
    root = Path(root).resolve()
    success = _read(root, "verification.json")
    control = _read(root, "zero-control-verification.json")
    steps = _check_pair(success, control, allow_partial=allow_partial)
    success_video = _verify_record(root, success, ("source.json", "scoring.json"))
    control_video = _verify_record(root, control, ("zero-control.json",))
    if success["sha256"][success["video"]] == control["sha256"][control["video"]]:
        raise ValueError("positive and negative controls cannot reuse the same video")
    source = _read(root, "source.json")
    replay = _read(root, "scoring.json")
    negative = _read(root, "zero-control.json")
    if any(not isinstance(rows, list) or len(rows) != steps for rows in (source, replay, negative)):
        raise ValueError("clutter replay trace length differs from its report")
    _check_commands(source, zero=False)
    _check_commands(negative, zero=True)
    if not any(any(row["action"]) for row in source):
        raise ValueError("positive replay is identical to the zero-action control")
    if any(
        row.get("terminated") is not False or row.get("truncated") is not (index == HORIZON)
        for index, row in enumerate(source, start=1)
    ):
        raise ValueError("source termination differs from the clutter horizon")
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
            "full_horizon": steps == HORIZON, "release_ready": False,
            "positive_success": True if steps == HORIZON else None,
            "zero_action_success": False if steps == HORIZON else None,
            "first_stable_step": next(i for i, row in enumerate(replay, 1) if row["success"]),
            "positive_video_sha256": file_digest(success_video), "negative_video_sha256": file_digest(control_video)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--allow-partial", action="store_true", help="inspect an earlier diagnostic without a final verdict")
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.fixture, allow_partial=args.allow_partial), indent=2))
    except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError) as exc:
        parser.exit(1, f"invalid clutter action replay: {exc}\n")


if __name__ == "__main__":
    main()
