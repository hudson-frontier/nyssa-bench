"""Verify the synthetic LeRobot handoff in Nyssa's existing offline exports."""

import argparse
import json
from pathlib import Path

import numpy as np

from nyssa_bench.core.episode import EpisodeResult, StepRecord
from nyssa_bench.datasets.export_parquet import export_parquet
from nyssa_bench.datasets.export_robomimic import export_robomimic_hdf5
from nyssa_bench.failures import failure_ledger_from_episode_dict
from scripts.lerobot_v3_fixture.verify_roundtrip import (
    REPO_ID,
    bytes_digest,
    source_frame,
)


def validate_handoff(native, source, serialized_digest, expected_digest):
    if serialized_digest != expected_digest:
        raise ValueError("offline handoff checksum changed")
    if source.get("license") != "CC0-1.0" or source.get("scope") != "offline_fixture":
        raise ValueError("missing synthetic offline fixture permission")
    expected = {
        "format": "nyssa-synthetic-lerobot-handoff-v1",
        "source_revision_sha256": bytes_digest(Path(source_frame.__code__.co_filename)),
        "camera_id": "wrist", "timestamp_unit": "seconds", "action_units": ["radian", "normalized"],
        "calibration": "uncalibrated_synthetic", "missing_modalities": ["depth"],
    }
    if any(source.get(key) != value for key, value in expected.items()):
        raise ValueError("synthetic source revision or modality metadata differs")
    if "rlds" in source:
        from scripts.lerobot_v3_fixture import synthetic_rlds

        producer = source["rlds"]
        original = native.parent / "synthetic-rlds.json"
        reader_digest = producer.get("reader_sha256") if isinstance(producer, dict) else None
        if (
            not isinstance(producer, dict) or producer.get("scope") != "generated synthetic RLDS only"
            or producer.get("reader") != "hudson_data.rlds.validated_records"
            or not isinstance(reader_digest, str) or len(reader_digest) != 64
            or any(char not in "0123456789abcdef" for char in reader_digest)
            or producer.get("source_revision_sha256") != expected["source_revision_sha256"]
            or producer.get("converter_sha256") != bytes_digest(Path(synthetic_rlds.__file__))
            or original.is_symlink() or not original.is_file()
            or bytes_digest(original) != producer.get("source_sha256")
            or json.loads(original.read_bytes()) != synthetic_rlds.records()
        ):
            raise ValueError("synthetic RLDS source or conversion identity differs")
    files = source.get("dataset_sha256")
    if native.is_symlink() or not isinstance(files, dict) or not files:
        raise ValueError("missing native dataset inventory")
    observed = {}
    for path in native.rglob("*"):
        if path.is_symlink():
            raise ValueError("native dataset inventory cannot contain symlinks")
        if path.is_file():
            observed[path.relative_to(native).as_posix()] = bytes_digest(path)
    if files != observed:
        raise ValueError("native dataset integrity check failed")
    episodes = source.get("episodes")
    if not isinstance(episodes, list) or len(episodes) != 2:
        raise ValueError("unexpected synthetic episode inventory")
    for index, (row, count) in enumerate(zip(episodes, (3, 2), strict=True)):
        if (
            not isinstance(row, dict) or row.get("episode_id") != f"synthetic-{index}"
            or row.get("partition") != ("train", "held_out")[index]
            or "training_exclusion" not in row
            or row["training_exclusion"] != (None, "held_out_split")[index]
        ):
            raise ValueError("invalid synthetic episode identity or training exclusion")
        frames = row.get("frames")
        if not isinstance(frames, list) or len(frames) != count:
            raise ValueError("unexpected synthetic frame count")
        for frame_index, frame in enumerate(frames):
            executed = source_frame(index, frame_index)["action"].tolist()
            rejected = [executed[0] + 0.5, executed[1]]
            if (
                not isinstance(frame, dict) or frame.get("frame_id") != f"synthetic-{index}-{frame_index}"
                or frame.get("executed_action") != executed
                or frame.get("rejected_action") != rejected or frame.get("proposed_action") != rejected
                or any(type(x) not in (int, float) for name in ("executed_action", "rejected_action", "proposed_action")
                       for x in frame[name])
            ):
                raise ValueError("synthetic frame identity or command provenance differs")


def _native_episode_rows(native, source):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(REPO_ID, root=native)
    if dataset.num_episodes != len(source["episodes"]) or len(dataset) != 5:
        raise ValueError("native dataset episode or frame count differs")
    offset = 0
    for index, row in enumerate(source["episodes"]):
        steps = []
        for frame_index, commands in enumerate(row["frames"]):
            sample = dataset[offset]
            expected = source_frame(index, frame_index)
            if (
                int(sample["episode_index"]) != index or int(sample["frame_index"]) != frame_index
                or sample["task"] != expected["task"]
                or not abs(float(sample["timestamp"]) - expected["timestamp"]) < 1e-7
            ):
                raise ValueError("native frame identity, language or timestamp differs")
            observation = sample["observation.state"].numpy()
            action = sample["action"].numpy()
            np.testing.assert_array_equal(observation, expected["observation.state"])
            np.testing.assert_array_equal(action, commands["executed_action"])
            image = sample["observation.images.wrist"].numpy().transpose(1, 2, 0)
            np.testing.assert_array_equal(np.rint(image * 255), expected["observation.images.wrist"])
            info = {key: value for key, value in commands.items() if key != "executed_action"}
            steps.append(StepRecord(
                {"raw": observation.tolist(), "action_space": {"type": "box", "shape": [2],
                                                              "low": [-1.0, -1.0], "high": [1.0, 1.0]}},
                action.tolist(), 0.0, False, frame_index == len(row["frames"]) - 1, info,
            ))
            offset += 1
        episode = EpisodeResult(row["episode_id"], index, index, False, "timeout", {}, steps=steps)
        episode.failure_ledger = failure_ledger_from_episode_dict(episode.to_dict(), engine_name="synthetic")
        yield episode


def main(root: Path):
    import h5py
    import pyarrow.parquet as pq

    native = root / "native-dataset-v3"
    handoff = root / "synthetic-hand-off.json"
    source = json.loads(handoff.read_text(encoding="utf-8"))
    report = json.loads((root / "roundtrip-report.json").read_text(encoding="utf-8"))
    expected = report["sidecar_sha256"]
    if report.get("rlds") != source.get("rlds"):
        raise ValueError("synthetic RLDS evidence differs from the report")
    validate_handoff(native, source, bytes_digest(handoff), expected)
    altered = dict(source["dataset_sha256"])
    altered[next(iter(altered))] = "0" * 64
    negatives = [
        (source, "0" * 64, "checksum changed"),
        ({**source, "license": None}, expected, "permission"),
        ({**source, "dataset_sha256": altered}, expected, "integrity"),
    ]
    for candidate, digest, message in negatives:
        try:
            validate_handoff(native, candidate, digest, expected)
        except ValueError as error:
            if message not in str(error):
                raise
        else:
            raise AssertionError(f"unexpectedly accepted {message}")
    episodes = list(_native_episode_rows(native, source))
    validate_handoff(native, source, bytes_digest(handoff), expected)

    parquet = export_parquet(episodes, root / "compatibility.parquet")
    table = pq.read_table(parquet)
    observed = [(row["task_id"], row["episode_index"], row["step_index"], row["action"]) for row in table.to_pylist()]
    if observed != [
        (episode.task_id, episode.episode_index, step_index, step.action)
        for episode in episodes for step_index, step in enumerate(episode.steps)
    ]:
        raise ValueError("Parquet episode identity or action differs")
    eligible = [episode for episode, row in zip(episodes, source["episodes"], strict=True)
                if row.get("partition") == "train" and row.get("training_exclusion") is None]
    if [episode.task_id for episode in eligible] != ["synthetic-0"]:
        raise ValueError("held-out episode cannot enter training")
    hdf5 = export_robomimic_hdf5(eligible, root / "training-only.hdf5", feature_dim=2)
    with h5py.File(hdf5) as dataset:
        (demo,) = dataset["data"].values()
        if demo.attrs["task_id"] != eligible[0].task_id or demo.attrs["episode_seed"] != eligible[0].seed:
            raise ValueError("RoboMimic episode identity differs")
        np.testing.assert_array_equal(demo["actions"][:], [step.action for step in eligible[0].steps])
        np.testing.assert_array_equal(demo["obs/flat"][:], [step.observation["raw"] for step in eligible[0].steps])
    ledgers = [episode.failure_ledger.to_dict() for episode in episodes]
    side = root / "nyssa-evidence-sidecar.json"
    side.write_text(json.dumps({"failure_ledgers": ledgers, "excluded_episodes": ["synthetic-1"],
                               "offline_only": True}, indent=2) + "\n", encoding="utf-8")
    reopened = json.loads(side.read_text(encoding="utf-8"))
    if [failure_ledger_from_episode_dict({"failure_ledger": row}).to_dict() for row in
            reopened["failure_ledgers"]] != ledgers:
        raise ValueError("failure ledger differs")
    report["nyssa_compatibility"] = {"parquet_rows": table.num_rows, "robomimic_episodes": len(eligible),
                                     "failure_ledgers": len(ledgers), "evidence_sidecar_sha256": bytes_digest(side),
                                     "rejected_cases": [message for _, _, message in negatives]}
    (root / "compatibility-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Read Nyssa Parquet; verified training-only RoboMimic HDF5 and two failure ledgers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out.resolve())
