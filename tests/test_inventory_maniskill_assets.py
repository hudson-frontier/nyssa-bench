import hashlib
import json
from zipfile import ZipFile

import pytest

from scripts.inventory_maniskill_assets import (
    locked_wheel,
    partnet_sources,
    robot_files,
    verify_file,
)


def test_locked_archive_rejects_equal_length_replacement(tmp_path):
    wheel = tmp_path / "input.whl"
    wheel.write_bytes(b"abc")
    lock = tmp_path / "uv.lock"
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    lock.write_text(
        '[[package]]\nname = "mani-skill"\nversion = "3.0.1"\n'
        '[[package.wheels]]\nurl = "https://example.org/mani_skill-3.0.1-py3-none-any.whl"\n'
        f'hash = "sha256:{digest}"\nsize = 3\n'
    )
    assert locked_wheel(lock, wheel)["size"] == 3
    wheel.write_bytes(b"xyz")
    with pytest.raises(ValueError, match="lockfile"):
        locked_wheel(lock, wheel)
    lock.write_text(lock.read_text().replace("3.0.1", "3.0.0"))
    with pytest.raises(ValueError, match="one pinned"):
        locked_wheel(lock, wheel)


def test_installed_mesh_is_verified_against_the_locked_member(tmp_path):
    prefix = "mani_skill/assets/robots/panda/"
    mesh = prefix + "models/arm.glb"
    with ZipFile(tmp_path / "input.whl", "w") as archive:
        archive.writestr(prefix + "panda_v3.urdf", '<robot><mesh filename="models/arm.glb"/></robot>')
        archive.writestr(mesh, b"geometry")
    with ZipFile(tmp_path / "input.whl") as archive:
        names = robot_files(archive, "panda_wristcam")
        assert mesh in names and prefix + "panda_v3.srdf" in names
        assert "mani_skill/agents/robots/panda/panda.py" in names
        with pytest.raises(ValueError, match="installed file"):
            verify_file(archive, tmp_path, mesh)
        local = tmp_path / mesh
        local.parent.mkdir(parents=True)
        local.write_bytes(b"geometry")
        assert verify_file(archive, tmp_path, mesh) == hashlib.sha256(local.read_bytes()).hexdigest()
        local.write_bytes(b"modified")
        with pytest.raises(ValueError, match="installed file"):
            verify_file(archive, tmp_path, mesh)


@pytest.mark.parametrize("filename", ["", "/outside.glb", "../outside.glb", "C:/test.glb", r"..\outside.glb"])
def test_rejects_nonlocal_mesh_references(tmp_path, filename):
    with ZipFile(tmp_path / "input.whl", "w") as archive:
        archive.writestr("mani_skill/assets/robots/fetch/fetch.urdf", f'<robot><mesh filename="{filename}"/></robot>')
    with ZipFile(tmp_path / "input.whl") as archive, pytest.raises(ValueError, match="mesh reference"):
        robot_files(archive, "fetch")


def test_cabinet_download_group_is_larger_than_drawer_sampling_pool(tmp_path):
    with ZipFile(tmp_path / "input.whl", "w") as archive:
        for category, ids in (("cabinet_drawer", ("1", "2")), ("cabinet_door", ("2", "3")), ("faucet", ("4",))):
            archive.writestr(f"mani_skill/assets/partnet_mobility/meta/info_{category}_train.json",
                             json.dumps(dict.fromkeys(ids)))
    with ZipFile(tmp_path / "input.whl") as archive:
        _, drawer, required = partnet_sources(archive, "OpenCabinetDrawer-v1")
        _, door, door_required = partnet_sources(archive, "OpenCabinetDoor-v1")
        _, faucet, faucet_required = partnet_sources(archive, "TurnFaucet-v1")
    assert drawer == ["partnet_mobility/1", "partnet_mobility/2"]
    assert required == sorted(set(drawer + door)) and len(required) == 3
    assert door_required == door == ["partnet_mobility/2", "partnet_mobility/3"]
    assert faucet_required == faucet == ["partnet_mobility/4"]
