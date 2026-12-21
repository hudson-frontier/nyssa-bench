"""Verify the synthetic LeRobot handoff in Nyssa's existing offline exports."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq

from nyssa_bench.core.episode import EpisodeResult, StepRecord
from nyssa_bench.datasets.export_parquet import export_parquet
from nyssa_bench.datasets.export_robomimic import export_robomimic_hdf5
from nyssa_bench.failures import failure_ledger_from_episode_dict

from scripts.lerobot_v3_fixture.verify_roundtrip import bytes_digest, source_frame


def validate_handoff(native, source, serialized_digest, expected_digest):
    if serialized_digest != expected_digest:
        raise ValueError("offline handoff checksum changed")
    if source.get("license") != "CC0-1.0" or source.get("scope") != "offline_fixture":
        raise ValueError("missing synthetic offline fixture permission")
    for relative, digest in source["dataset_sha256"].items():
        path = (native / relative).resolve()
        if not path.is_relative_to(native) or bytes_digest(path) != digest:
            raise ValueError("native dataset integrity check failed")


def main(root: Path):
    native = root / "native-dataset-v3"
    handoff = root / "synthetic-hand-off.json"
    source = json.loads(handoff.read_text(encoding="utf-8"))
    report = json.loads((root / "roundtrip-report.json").read_text(encoding="utf-8"))
    expected = report["sidecar_sha256"]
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
            assert message in str(error)
        else:
            raise AssertionError(f"unexpectedly accepted {message}")
    episodes = []
    for index, row in enumerate(source["episodes"]):
        steps = []
        for frame_index, commands in enumerate(row["frames"]):
            observation = source_frame(index, frame_index)["observation.state"].tolist()
            actions = dict(commands)
            action = actions.pop("executed_action")
            steps.append(StepRecord({"raw": observation, "action_space": {"type": "box", "shape": [2],
                                     "low": [-1.0, -1.0], "high": [1.0, 1.0]}}, action, 0.0, False,
                                    frame_index == len(row["frames"]) - 1, actions))
        episode = EpisodeResult(row["episode_id"], index, index, False, "timeout", {}, steps=steps)
        episode.failure_ledger = failure_ledger_from_episode_dict(episode.to_dict(), engine_name="synthetic")
        episodes.append(episode)

    parquet = export_parquet(episodes, root / "compatibility.parquet")
    table = pq.read_table(parquet)
    assert table.num_rows == 5
    assert [(row["episode_index"], row["step_index"], row["action"]) for row in table.to_pylist()] == [
        (episode.episode_index, step_index, step.action) for episode in episodes for step_index, step in enumerate(episode.steps)
    ]
    eligible = [episode for episode, row in zip(episodes, source["episodes"], strict=True)
                if row.get("partition") == "train" and row.get("training_exclusion") is None]
    assert [episode.task_id for episode in eligible] == ["synthetic-0"]
    hdf5 = export_robomimic_hdf5(eligible, root / "training-only.hdf5", feature_dim=2)
    with h5py.File(hdf5) as dataset:
        (demo,) = dataset["data"].values()
        np.testing.assert_array_equal(demo["actions"][:], [step.action for step in eligible[0].steps])
    ledgers = [episode.failure_ledger.to_dict() for episode in episodes]
    side = root / "nyssa-evidence-sidecar.json"
    side.write_text(json.dumps({"failure_ledgers": ledgers, "excluded_episodes": ["synthetic-1"],
                               "offline_only": True}, indent=2) + "\n", encoding="utf-8")
    assert [failure_ledger_from_episode_dict({"failure_ledger": row}).to_dict() for row in
            json.loads(side.read_text())["failure_ledgers"]] == ledgers
    report["nyssa_compatibility"] = {"parquet_rows": table.num_rows, "robomimic_episodes": len(eligible),
                                     "failure_ledgers": len(ledgers), "evidence_sidecar_sha256": bytes_digest(side),
                                     "rejected_cases": [message for _, _, message in negatives]}
    (root / "compatibility-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Read Nyssa Parquet; verified training-only RoboMimic HDF5 and two failure ledgers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out.resolve())
