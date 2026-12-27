import json
from pathlib import Path

import numpy as np
import pytest

from nyssa_bench.baselines.peg_alignment import geometry_digest
from nyssa_bench.policies.identity import file_digest
from scripts import export_peg_bc as bc


def _data(tmp_path, monkeypatch):
    bundles = [tmp_path / "clean", tmp_path / "delayed"]
    batches, sources, inputs = [], {}, {}
    for start, folder in enumerate(bundles, 1):
        recording = folder / "accepted/source.h5"
        recording.parent.mkdir(parents=True)
        recording.write_bytes(folder.name.encode())
        digest = file_digest(recording)
        batches.append({"task_id": bc.PEG_TASK, "audit_sha256": digest, "demonstrations": [{"episode_seed": start}]})
        sources[folder] = {"audit_sha256": digest, "recording_sha256": digest, "training_seeds": [start]}
        if start == 2:
            sources[folder].update(delay_steps=2, requests_sha256="b" * 64)
        states = np.arange(3 * 128, dtype=np.float32).reshape(3, 128) + start
        actions = np.full((2, 7), start * 0.2, dtype=np.float32)
        inputs[folder] = (states, actions)

    def read(folder, *, layout):
        assert layout == "clearance-v3"
        return [inputs[folder]], sources[folder]

    monkeypatch.setattr(bc, "read_trajectories", read)
    monkeypatch.setattr(bc, "inventory", lambda *_: {"batches": batches, "accepted": 2, "reference_sha256": "c" * 64})
    return bundles, sources, inputs


def test_export_preserves_inputs_and_real_successor_within_each_trajectory(tmp_path, monkeypatch):
    h5py = pytest.importorskip("h5py")
    bundles, sources, inputs = _data(tmp_path, monkeypatch)
    output = tmp_path / "output"
    bc.export(bundles, output)
    manifest = json.loads((output / "task_robomimic_manifest.json").read_bytes())
    task = manifest["tasks"][bc.PEG_TASK]
    assert task["features_sha256"] == geometry_digest("clearance-v3")
    assert task["training_episode_seeds"] == [1, 2]
    assert manifest["training_bundles"] == list(sources.values())
    assert file_digest(Path(task["config"])) == task["config_sha256"]
    assert file_digest(Path(task["hdf5"])) == task["dataset_sha256"]
    recipe = json.loads(Path(task["config"]).read_bytes())
    assert Path(recipe["train"]["data"]) == Path(task["hdf5"]).resolve()
    with h5py.File(task["hdf5"]) as h:
        assert h["data"].attrs["total"] == 4
        for i, bundle in enumerate(bundles):
            demo = h[f"data/demo_{i}"]
            states, actions = inputs[bundle]
            np.testing.assert_array_equal(demo["obs/flat"][:], states[:-1])
            np.testing.assert_array_equal(demo["next_obs/flat"][:], states[1:])
            np.testing.assert_array_equal(demo["actions"][:], actions)
            np.testing.assert_array_equal(demo["dones"][:], [False, True])
            assert demo.attrs["delay_steps"] == 2 * i
    with pytest.raises(FileExistsError):
        bc.export(bundles, output)


@pytest.mark.parametrize("change", ["starts", "actions", "file", "duplicate"])
def test_rejects_invalid_inputs_without_publishing_partial_export(tmp_path, monkeypatch, change):
    pytest.importorskip("h5py")
    bundles, sources, inputs = _data(tmp_path, monkeypatch)
    if change == "starts":
        sources[bundles[1]]["training_seeds"] = [1]
    elif change == "actions":
        inputs[bundles[1]][1][0, 0] = 1.2
    elif change == "file":
        (bundles[1] / "accepted/source.h5").write_bytes(b"changed")
    else:
        bundles[1] = bundles[0]
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="PegInsertionSide"):
        bc.export(bundles, output)
    assert not output.exists()
