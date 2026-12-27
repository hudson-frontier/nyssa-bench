"""Synthetic RLDS records and a local producer boundary, with no external data access."""

import json
from pathlib import Path

import numpy as np

from scripts.lerobot_v3_fixture.verify_roundtrip import bytes_digest, source_frame


def records():
    """Only generated fixtures are eligible for this structural conversion."""
    output = []
    for episode, count in enumerate((3, 2)):
        episode_id = f"synthetic-{episode}"
        steps = []
        for i in range(count):
            frame = source_frame(episode, i)
            action = frame["action"].tolist()
            proposed = [action[0] + 0.5, action[1]]
            steps.append({
                "is_first": i == 0, "is_last": i == count - 1, "is_terminal": False,
                "frame_id": f"{episode_id}-{i}", "timestamp": frame["timestamp"],
                "language_instruction": frame["task"], "action": action,
                "proposed_action": proposed, "rejected_action": proposed.copy(),
                "observation": {
                    "state": frame["observation.state"].tolist(),
                    "wrist": frame["observation.images.wrist"].tolist(),
                },
            })
        output.append({
            "episode_metadata": {
                "episode_id": episode_id, "split": ("train", "held_out")[episode],
                "native_control_mode": "joint_delta_gripper",
            },
            "steps": steps,
        })
    return output


def convert(rows, reader, revision):
    """Consume the producer's decoded steps, cross-checking every field before writing."""
    expected = records()
    if rows != expected:
        raise ValueError("unexpected synthetic RLDS source")
    converted = []
    for row, original in zip(rows, expected, strict=True):
        meta = original["episode_metadata"]
        (identity, steps), = reader(
            "nyssa-synthetic", revision, meta["split"], [row], max_episodes=1,
        )
        if (
            identity.native_id != meta["episode_id"] or identity.source_split != meta["split"]
            or identity.source_id != "nyssa-synthetic" or identity.revision != revision
            or json.dumps(list(steps), sort_keys=True) != json.dumps(original["steps"], sort_keys=True)
        ):
            raise ValueError("RLDS producer changed identity, timing, boundaries or payload")
        frames = []
        for step in steps:
            frame = {
                "observation.state": np.asarray(step["observation"]["state"], dtype=np.float32),
                "observation.images.wrist": np.asarray(step["observation"]["wrist"], dtype=np.uint8),
                "action": np.asarray(step["action"], dtype=np.float32),
                "task": step["language_instruction"], "timestamp": step["timestamp"],
            }
            command = {k: step[k] for k in ("frame_id", "proposed_action", "rejected_action")}
            frames.append((frame, {**command, "executed_action": step["action"]}))
        converted.append((identity.native_id, identity.source_split, frames))
    return converted


def produce(root):
    from hudson_data import rlds

    revision = bytes_digest(Path(source_frame.__code__.co_filename))
    script = Path(rlds.__file__)
    producer_digest = bytes_digest(script)
    path = root / "synthetic-rlds.json"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(records(), stream, sort_keys=True, allow_nan=False)
    frames = convert(json.loads(path.read_bytes()), rlds.validated_records, revision)
    if producer_digest != bytes_digest(script):
        raise ValueError("RLDS producer changed during conversion")
    return frames, {
        "reader": "hudson_data.rlds.validated_records", "reader_sha256": producer_digest,
        "converter_sha256": bytes_digest(Path(__file__)), "source_sha256": bytes_digest(path),
        "source_revision_sha256": revision, "scope": "generated synthetic RLDS only",
    }
