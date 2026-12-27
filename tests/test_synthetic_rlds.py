import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.lerobot_v3_fixture import synthetic_rlds
from scripts.lerobot_v3_fixture.synthetic_rlds import convert, records
from scripts.lerobot_v3_fixture.verify_nyssa_formats import validate_handoff
from scripts.lerobot_v3_fixture.verify_roundtrip import bytes_digest, source_frame


def _reader(source, revision, split, rows, *, max_episodes):
    assert max_episodes == 1 and len(rows) == 1
    row, = rows
    yield SimpleNamespace(
        source_id=source, revision=revision, native_id=row["episode_metadata"]["episode_id"], source_split=split,
    ), tuple(row["steps"])


def test_producer_preserves_recorded_commands_and_boundaries():
    source = records()
    output = convert(source, _reader, "fixture-revision")
    assert [(key, split, len(frames)) for key, split, frames in output] == [
        ("synthetic-0", "train", 3), ("synthetic-1", "held_out", 2),
    ]
    for i, (_, _, frames) in enumerate(output):
        for j, (frame, command) in enumerate(frames):
            expected = source_frame(i, j)
            for field in expected:
                np.testing.assert_array_equal(frame[field], expected[field])
            assert command["frame_id"] == f"synthetic-{i}-{j}"
            assert command["proposed_action"] == command["rejected_action"] != command["executed_action"]
            assert command["executed_action"] == expected["action"].tolist()


@pytest.mark.parametrize("defect", [
    "split", "revision", "identity", "missing", "extra", "action", "boundary", "language", "timing", "image",
])
def test_producer_rejects_changed_decoded_records(defect):
    def changed(*args, **kwargs):
        (episode, steps), = _reader(*args, **kwargs)
        if defect == "split":
            episode.source_split = "validation"
        elif defect == "revision":
            episode.revision = "other"
        elif defect == "identity":
            episode.native_id = "other"
        elif defect == "missing":
            steps = steps[:-1]
        elif defect == "extra":
            yield episode, steps
        elif defect == "action":
            steps[0]["action"] = steps[0]["proposed_action"]
        elif defect == "boundary":
            steps[-1]["is_terminal"] = True
        elif defect == "language":
            steps[0]["language_instruction"] = "changed"
        elif defect == "timing":
            steps[-1]["timestamp"] += 0.001
        else:
            steps[0]["observation"]["wrist"][0][0][0] = 0
        yield episode, steps

    with pytest.raises(ValueError):
        convert(records(), changed, "fixture-revision")


def test_producer_only_accepts_the_generated_fixture():
    raw = records()
    raw[1]["episode_metadata"]["split"] = "train"
    with pytest.raises(ValueError, match="synthetic RLDS source"):
        convert(raw, _reader, "fixture-revision")


@pytest.mark.parametrize("field", ["reader", "reader_sha256", "source_sha256", "converter_sha256", "scope", "payload"])
def test_rlds_identity_rechecked_by_consumer(tmp_path, field):
    path = tmp_path / "synthetic-rlds.json"
    path.write_text(json.dumps(records()))
    revision = bytes_digest(Path(source_frame.__code__.co_filename))
    producer = {
        "reader": "hudson_data.rlds.validated_records", "reader_sha256": "a" * 64,
        "scope": "generated synthetic RLDS only", "source_revision_sha256": revision,
        "converter_sha256": bytes_digest(Path(synthetic_rlds.__file__)), "source_sha256": bytes_digest(path),
    }
    source = {
        "license": "CC0-1.0", "scope": "offline_fixture", "format": "nyssa-synthetic-lerobot-handoff-v1",
        "source_revision_sha256": revision, "camera_id": "wrist", "timestamp_unit": "seconds",
        "action_units": ["radian", "normalized"], "calibration": "uncalibrated_synthetic",
        "missing_modalities": ["depth"], "rlds": producer,
    }
    if field == "payload":
        path.write_text("[]")
        producer["source_sha256"] = bytes_digest(path)
    else:
        producer[field] = "invalid"
    with pytest.raises(ValueError, match="RLDS source"):
        validate_handoff(tmp_path / "native", source, "pinned", "pinned")
