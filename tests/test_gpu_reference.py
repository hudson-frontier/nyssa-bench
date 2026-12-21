import hashlib
import subprocess
from types import SimpleNamespace

import pytest

from scripts import gpu_reference as gpu


@pytest.fixture
def task(tmp_path):
    path = tmp_path / "task"
    path.write_bytes(b"spec")
    return SimpleNamespace(task_id="pick", source_path=path)


def report():
    device = {
        "is_cuda": True,
        "is_cpu": False,
        "cuda_index": 0,
        "name": "gpu",
        "can_render": True,
    }
    config = {
        "simulation_backend": "physx_cuda",
        "render_backend": "sapien_cuda",
        "runtime_devices": {
            "gpu_physics_enabled": True,
            "physics": device,
            "renderer": device.copy(),
        },
    }
    return {
        "format": "nyssa-maniskill-reference-runtime-v1",
        "packages": {"mani-skill": "3.0.1"},
        "logical_seed": gpu.SEED,
        "render_required": True,
        "tasks": [
            {
                "task_id": "pick",
                "task_sha256": hashlib.sha256(b"spec").hexdigest(),
                "status": "passed",
                "simulator_seed": 1410065408,
                "render_shape": [16, 16, 3],
                "configuration": config,
            }
        ],
    }


def test_live_readback(task):
    data = report()
    assert gpu.verify(data, task)["status"] == "passed"
    data["tasks"][0]["configuration"]["runtime_devices"]["renderer"]["can_render"] = (
        False
    )
    with pytest.raises(ValueError, match="rendering"):
        gpu.verify(data, task)


@pytest.mark.parametrize(
    "key,value",
    [
        ("task_id", "wrong"),
        ("task_sha256", "bad"),
        ("status", "unknown"),
        ("simulator_seed", gpu.SEED),
        ("render_shape", [0, 2, 3]),
        ("configuration", {}),
    ],
)
def test_bad_row(task, key, value):
    data = report()
    data["tasks"][0][key] = value
    with pytest.raises(ValueError):
        gpu.verify(data, task)


@pytest.mark.parametrize("timeout", [False, True])
def test_native_failure(task, monkeypatch, timeout):
    def run(cmd, **kwargs):
        if timeout:
            raise subprocess.TimeoutExpired(cmd, 1)
        return SimpleNamespace(returncode=-11)

    monkeypatch.setattr(subprocess, "run", run)
    assert gpu.probe(task, 1)["status"] == "blocked"
