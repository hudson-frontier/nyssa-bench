import json
from pathlib import Path

import pytest

from scripts.lerobot_v3_fixture.verify_nyssa_formats import validate_handoff
from scripts.lerobot_v3_fixture.verify_roundtrip import bytes_digest, source_frame


def _fixture(root):
    native = root / "native"
    native.mkdir()
    payload = native / "part.parquet"
    payload.write_bytes(b"synthetic test shard")
    source = {"license": "CC0-1.0", "scope": "offline_fixture", "dataset_sha256": {
        "part.parquet": bytes_digest(payload),
    }, "episodes": []}
    source.update(format="nyssa-synthetic-lerobot-handoff-v1", camera_id="wrist",
                  timestamp_unit="seconds", action_units=["radian", "normalized"],
                  calibration="uncalibrated_synthetic", missing_modalities=["depth"],
                  source_revision_sha256=bytes_digest(Path(source_frame.__code__.co_filename)))
    for index, length in enumerate((3, 2)):
        frames = []
        for step in range(length):
            action = source_frame(index, step)["action"].tolist()
            proposed = [action[0] + 0.5, action[1]]
            frames.append({"frame_id": f"synthetic-{index}-{step}", "executed_action": action,
                           "proposed_action": proposed.copy(), "rejected_action": proposed.copy()})
        source["episodes"].append({"episode_id": f"synthetic-{index}", "frames": frames,
                                   "partition": "held_out" if index else "train",
                                   "training_exclusion": "held_out_split" if index else None})
    return native, source


def _validate(root, native, source):
    side = root / "handoff.json"
    side.write_text(json.dumps(source))
    digest = bytes_digest(side)
    validate_handoff(native, source, digest, digest)


@pytest.mark.parametrize("field", [
    "camera_id", "source_revision_sha256", "calibration", "missing_modalities", "action_units", "timestamp_unit",
])
def test_synthetic_fixture_rejects_changed_source_or_modality(tmp_path, field):
    native, source = _fixture(tmp_path)
    del source[field]
    with pytest.raises(ValueError, match="metadata"):
        _validate(tmp_path, native, source)


@pytest.mark.parametrize("change", ["extra", "omitted", "empty", "different", "missing", "escape"])
def test_require_complete_native_inventory(tmp_path, change):
    native, source = _fixture(tmp_path)
    _validate(tmp_path, native, source)
    files = source["dataset_sha256"]
    if change == "extra":
        (native / "extra.parquet").write_bytes(b"undeclared")
    elif change == "omitted":
        files["omitted.parquet"] = "0" * 64
    elif change == "empty":
        files.clear()
    elif change == "different":
        (native / "part.parquet").write_bytes(b"changed")
    elif change == "missing":
        (native / "part.parquet").unlink()
    else:
        files["../part.parquet"] = files.pop("part.parquet")
    with pytest.raises(ValueError, match="inventory|integrity"):
        _validate(tmp_path, native, source)


@pytest.mark.parametrize("change", ["held_out", "exclusion", "frame", "swap", "proposed", "rejected", "executed", "bool"])
def test_rehashed_handoff_cannot_change_exclusions_or_action_provenance(tmp_path, change):
    native, source = _fixture(tmp_path)
    held = source["episodes"][1]
    if change == "held_out":
        held.update(partition="train", training_exclusion=None)
    elif change == "exclusion":
        del held["training_exclusion"]
    elif change == "frame":
        held["frames"].pop()
    elif change == "swap":
        held["frames"].reverse()
    elif change == "bool":
        held["frames"][0]["executed_action"][0] = False
    else:
        held["frames"][0][f"{change}_action"][0] = 0.875
    with pytest.raises(ValueError, match="exclusion|frame"):
        _validate(tmp_path, native, source)
