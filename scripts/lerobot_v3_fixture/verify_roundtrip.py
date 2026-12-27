"""Round-trip a synthetic offline fixture with the upstream LeRobot v3 loader."""

import argparse
import json
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np

REPO_ID = "nyssa-local/synthetic-manipulation"
FPS = 20
FEATURES = {
    "observation.state": {"dtype": "float32", "shape": (2,), "names": ["joint_position", "joint_velocity"]},
    "observation.images.wrist": {"dtype": "image", "shape": (16, 16, 3), "names": ["height", "width", "channels"]},
    "action": {"dtype": "float32", "shape": (2,), "names": ["joint_delta", "gripper"]},
}


def source_frame(episode, frame):
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    image[:, :, episode] = 16 + frame * 20
    instruction = ("Move the synthetic cube", "Release the synthetic cube")[episode]
    state = np.asarray([episode / 4, frame / 8], dtype=np.float32)
    executed = np.asarray([frame / 8, (-1) ** episode / 4], dtype=np.float32)
    return {"observation.state": state, "observation.images.wrist": image, "action": executed,
            "task": instruction, "timestamp": frame / FPS}


def bytes_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main(root: Path, *, hudson_rlds: bool = False):
    from lerobot.datasets.lerobot_dataset import CODEBASE_VERSION, LeRobotDataset

    if version("lerobot") not in {"0.4.3", "0.7.1"} or CODEBASE_VERSION != "v3.0":
        raise ValueError("expected LeRobotDataset v3 with LeRobot 0.7.1 or 0.4.3")
    root.mkdir(parents=True, exist_ok=True)
    output = root / "native-dataset-v3"
    producer = None
    if hudson_rlds:
        from scripts.lerobot_v3_fixture.synthetic_rlds import produce

        converted, producer = produce(root)
    dataset = LeRobotDataset.create(repo_id=REPO_ID, fps=FPS, root=output, robot_type="nyssa_synthetic",
                                    features=FEATURES, use_videos=False)
    counts = [3, 2]
    sidecar = {"format": "nyssa-synthetic-lerobot-handoff-v1", "source_revision_sha256": bytes_digest(Path(__file__)),
               "license": "CC0-1.0", "scope": "offline_fixture", "camera_id": "wrist",
               "timestamp_unit": "seconds", "action_units": ["radian", "normalized"],
               "calibration": "uncalibrated_synthetic", "missing_modalities": ["depth"],
               "episodes": []}
    for episode, count in enumerate(counts):
        if hudson_rlds:
            episode_id, partition, frames = converted[episode]
        else:
            episode_id = f"synthetic-{episode}"
            partition = "train" if episode == 0 else "held_out"
        rows = []
        for index in range(count):
            if hudson_rlds:
                frame, command = frames[index]
            else:
                frame = source_frame(episode, index)
                action = frame["action"].tolist()
                command = {"frame_id": f"synthetic-{episode}-{index}", "proposed_action": [action[0] + 0.5, action[1]],
                           "rejected_action": [action[0] + 0.5, action[1]], "executed_action": action}
            rows.append(command)
            frame.pop("timestamp")  # Native v3 derives the timestamp from frame index and FPS.
            dataset.add_frame(frame)
        dataset.save_episode()
        sidecar["episodes"].append({"episode_id": episode_id, "partition": partition, "frames": rows,
                                    "training_exclusion": "held_out_split" if partition == "held_out" else None})
    dataset.finalize()
    if producer is not None:
        sidecar["rlds"] = producer
    sidecar["dataset_sha256"] = {p.relative_to(output).as_posix(): bytes_digest(p) for p in sorted(output.rglob("*")) if p.is_file()}
    handoff = root / "synthetic-hand-off.json"
    handoff.write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")

    loaded = LeRobotDataset(REPO_ID, root=output)
    assert len(loaded) == sum(counts) and loaded.num_episodes == len(counts)
    fields = []
    for episode, count in enumerate(counts):
        for index in range(count):
            global_index = sum(counts[:episode]) + index
            sample = loaded[global_index]
            expected = source_frame(episode, index)
            assert int(sample["episode_index"]) == episode and int(sample["frame_index"]) == index
            assert sample["task"] == expected["task"]
            timestamp_error = abs(float(sample["timestamp"]) - expected["timestamp"])
            assert timestamp_error < 1e-7
            np.testing.assert_array_equal(sample["action"].numpy(), expected["action"])
            np.testing.assert_array_equal(sample["observation.state"].numpy(), expected["observation.state"])
            image = sample["observation.images.wrist"].numpy().transpose(1, 2, 0)
            np.testing.assert_array_equal(np.rint(image * 255).astype(np.uint8), expected["observation.images.wrist"])
            rows = sidecar["episodes"][episode]["frames"]
            assert rows[index]["executed_action"] == sample["action"].tolist()
            assert rows[index]["rejected_action"] != rows[index]["executed_action"]
            fields.append({"frame_id": rows[index]["frame_id"], "timestamp_error_seconds": timestamp_error})
    assert sidecar["episodes"][1]["training_exclusion"] == "held_out_split"
    assert all(bytes_digest(output / path) == digest for path, digest in sidecar["dataset_sha256"].items())
    report = {"format": CODEBASE_VERSION, "lerobot": version("lerobot"), "fps": FPS,
              "episode_lengths": counts, "frames": fields, "training_excluded": ["synthetic-1"],
              "scope": "synthetic offline producer/loader round-trip", "sidecar_sha256": bytes_digest(handoff)}
    if producer is not None:
        report["rlds"] = producer
    (root / "roundtrip-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"LeRobot {version('lerobot')} {CODEBASE_VERSION}: verified {len(fields)} frames in {len(counts)} episodes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hudson-rlds", action="store_true", help="pass generated records through Hudson Data")
    args = parser.parse_args()
    main(args.out.resolve(), hudson_rlds=args.hudson_rlds)
