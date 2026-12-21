import json
import os
from zipfile import ZipFile

import pytest

from nyssa_bench.policies.identity import file_digest
from scripts import package_diffusion_pilot as pilot


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")
    return path


def _fixture(tmp_path, monkeypatch):
    task = pilot.TASK_IDS[0]
    monkeypatch.setattr(pilot, "TASK_IDS", (task,))
    audits = []
    monkeypatch.setattr(pilot, "audit_bundle", lambda root, task: audits.append(task))
    checkpoints, replays, data = (tmp_path / name for name in ("models", "replays", "data"))
    _write(checkpoints / "parity.json", {})
    for name in ("config.json", "model.safetensors", "training.json"):
        _write(checkpoints / task / name, {})
    training = _write(data / "train.json", {"tasks": {task: {"training_episode_seeds": [1]}}})
    hdf5 = _write(data / f"{task}.hdf5", {})
    lock = _write(tmp_path / "uv.lock", {})
    run = replays / task
    _write(
        run / "plan.json",
        {
            "task": task,
            "training_manifest_sha256": file_digest(training),
            "training_hdf5_sha256": file_digest(hdf5),
            "training_seeds": [1],
            "seeds": [2],
            "policy": {},
        },
    )
    conditions = {}
    for name in pilot._LANES:
        lane = run / name
        for file in pilot._LANE_FILES:
            _write(lane / file, {})
        replay = _write(lane / "videos/episode.mp4", {})
        _write(lane / "episodes.jsonl", {"seed": 2, "replay_path": "videos/episode.mp4"})
        conditions[name] = {
            "trace_sha256": file_digest(lane / "chunk_trace.json"),
            "episodes": [{"seed": 2, "replay": "videos/episode.mp4", "replay_sha256": file_digest(replay)}],
        }
    _write(run / "report.json", {"task": task, "policy": {}, "conditions": conditions})
    return (checkpoints, replays, training, lock, tmp_path / "package.zip"), run, audits


def test_portable_package(tmp_path, monkeypatch):
    args, _, audits = _fixture(tmp_path, monkeypatch)
    pilot.package(*args)
    with ZipFile(args[-1]) as archive:
        files = json.loads(archive.read("manifest.json"))["files_sha256"]
        assert set(archive.namelist()) == files.keys() | {"manifest.json"}
        assert sum(name.endswith(".mp4") for name in files) == 3
        assert all(not name.endswith(".hdf5") for name in files)
    assert audits == list(pilot.TASK_IDS)
    with pytest.raises(FileExistsError):
        pilot.package(*args)
    duplicate = tmp_path / "duplicate.zip"
    pilot.package(*args[:-1], duplicate)
    assert file_digest(duplicate) == file_digest(args[-1])


def test_competing_publisher_keeps_its_archive(tmp_path, monkeypatch):
    args, _, _ = _fixture(tmp_path, monkeypatch)
    output = args[-1]

    def competing_publish(*args):
        output.write_bytes(b"other publisher")

    monkeypatch.setattr(pilot, "audit_bundle", competing_publish)
    with pytest.raises(FileExistsError):
        pilot.package(*args)
    assert output.read_bytes() == b"other publisher"


@pytest.mark.skipif(os.name != "nt", reason="Windows uses non-replacing rename")
def test_windows_publishes_on_a_filesystem_without_hardlinks(tmp_path, monkeypatch):
    args, _, _ = _fixture(tmp_path, monkeypatch)

    def forbidden(*args, **kwargs):
        raise AssertionError("hard links are unavailable")

    monkeypatch.setattr(type(args[-1]), "hardlink_to", forbidden)
    pilot.package(*args)
    with ZipFile(args[-1]) as archive:
        assert archive.testzip() is None


def test_changed_replay_never_publishes_incomplete_archive(tmp_path, monkeypatch):
    args, run, _ = _fixture(tmp_path, monkeypatch)
    _write(run / "clean/videos/episode.mp4", {"changed": True})
    with pytest.raises(ValueError, match="replay checksum mismatch"):
        pilot.package(*args)
    assert not args[-1].exists()


@pytest.mark.parametrize("path", ["../outside.mp4", "videos/../outside.mp4", "C:/video.mp4"])
def test_out_of_tree_video_is_invalid(path):
    with pytest.raises(ValueError, match="within the videos directory"):
        pilot._replay_path(path)
