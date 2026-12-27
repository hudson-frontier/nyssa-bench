"""Compare installed task and robot files to the locked ManiSkill wheel, offline."""

import argparse
import hashlib
import json
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from nyssa_bench.policies.identity import artifact_bytes, file_digest
from nyssa_bench.reference_benchmark import load_reference_benchmark

VERSION = "3.0.1"
ROBOTS = {
    "panda": ("panda/panda", "panda/panda_v2"),
    "panda_wristcam": ("panda/panda_wristcam", "panda/panda_v3"),
    "panda_stick": ("panda/panda_stick", "panda/panda_stick"),
    "fetch": ("fetch/fetch", "fetch/fetch"),
}
PARTNET = {
    "OpenCabinetDrawer-v1": "cabinet_drawer",
    "OpenCabinetDoor-v1": "cabinet_door",
    "TurnFaucet-v1": "faucet",
}


def locked_wheel(lock: Path, wheel: Path) -> dict:
    packages = tomllib.loads(lock.read_text(encoding="utf-8"))["package"]
    candidates = [
        row for package in packages
        if package["name"] == "mani-skill" and package["version"] == VERSION
        for row in package["wheels"] if row["url"].endswith(f"/mani_skill-{VERSION}-py3-none-any.whl")
    ]
    if len(candidates) != 1:
        raise ValueError("expected one pinned ManiSkill wheel in the lockfile")
    row = candidates[0]
    if wheel.stat().st_size != row["size"] or f"sha256:{file_digest(wheel)}" != row["hash"]:
        raise ValueError("ManiSkill wheel differs from the repository lockfile")
    return row


def robot_files(archive: ZipFile, robot: str) -> set[str]:
    module, stem = ROBOTS[robot]
    urdf = PurePosixPath(f"mani_skill/assets/robots/{stem}.urdf")
    robot_xml = ET.fromstring(archive.read(str(urdf)))
    names = {str(urdf), str(urdf.with_suffix(".srdf")), f"mani_skill/agents/robots/{module}.py"}
    if robot.startswith("panda"):
        names.add("mani_skill/agents/robots/panda/panda.py")
    for mesh in robot_xml.iter("mesh"):
        filename = mesh.get("filename", "")
        path = PurePosixPath(filename)
        if not path.parts or path.is_absolute() or ".." in path.parts or "\\" in filename or ":" in filename:
            raise ValueError("unexpected robot mesh reference")
        names.add(str(urdf.parent / path))
    return names


def verify_file(archive: ZipFile, installed: Path, name: str) -> str:
    expected = hashlib.sha256(archive.read(name)).hexdigest()
    path = (installed / name).resolve()
    if not path.is_relative_to(installed) or not path.is_file() or file_digest(path) != expected:
        raise ValueError(f"installed file differs from the pinned wheel: {name}")
    return expected


def partnet_sources(archive: ZipFile, env: str) -> tuple[set[str], list[str], list[str]]:
    folder = "mani_skill/assets/partnet_mobility/meta"
    meta = f"{folder}/info_{PARTNET[env]}_train.json"
    names = {meta, "mani_skill/utils/building/articulations/partnet_mobility.py"}
    ids = set(json.loads(archive.read(meta)))
    sample_ids = sorted(f"partnet_mobility/{key}" for key in ids)
    if env == "OpenCabinetDrawer-v1":
        # The registered cabinet download group also requires door models.
        door = f"{folder}/info_cabinet_door_train.json"
        names.add(door)
        ids.update(json.loads(archive.read(door)))
    return names, sample_ids, sorted(f"partnet_mobility/{key}" for key in ids)


def inventory(wheel: Path, installed: Path, root: Path) -> dict:
    """Inventory packaged inputs only. No assertion about redistribution or evaluation splits."""
    installed = installed.resolve()
    source = locked_wheel(root / "uv.lock", wheel)
    reference = root / "configs/reference/nyssa_reference_v0_1.json"
    reference_hash = file_digest(reference)
    spec = load_reference_benchmark(reference)
    files, tasks = {}, {}
    models = set()
    with ZipFile(wheel) as archive:
        for entry in spec.tasks:
            contract = entry.contract
            task = contract.task_id
            env = contract.success_predicate["engine_env_id"]
            names = robot_files(archive, contract.robot_id)
            names.update({
                "mani_skill/utils/assets/data.py",
                "mani_skill/agents/base_agent.py",
                "mani_skill/utils/building/actors/common.py",
                "mani_skill/utils/building/urdf_loader.py",
                f"mani_skill-{VERSION}.dist-info/licenses/LICENSE",
                f"mani_skill-{VERSION}.dist-info/licenses/LICENSE-3RD-PARTY",
            })
            if env in ("OpenCabinetDrawer-v1", "OpenCabinetDoor-v1"):
                names.add("mani_skill/envs/tasks/mobile_manipulation/open_cabinet_drawer.py")
            else:
                names.update({
                    f"mani_skill/envs/tasks/tabletop/{task.removeprefix('maniskill_')}.py",
                    "mani_skill/utils/scene_builder/table/scene_builder.py",
                    "mani_skill/utils/scene_builder/table/assets/table.glb",
                })
            external = []
            sample_ids = []
            if env in PARTNET:
                partnet, sample_ids, external = partnet_sources(archive, env)
                names.update(partnet)
                models.update(external)
            elif env == "PickClutterYCB-v1":
                names.add("mani_skill/utils/building/actors/ycb.py")
                external = ["pick_clutter_ycb_configs", "ycb"]
            for name in sorted(names - files.keys()):
                files[name] = verify_file(archive, installed, name)
            content = {name: files[name] for name in sorted(names)}
            tasks[task] = {
                "env_id": env, "robot_id": contract.robot_id, "files": sorted(names),
                "packaged_files_sha256": hashlib.sha256(artifact_bytes(content)).hexdigest(),
                "external_sources_to_review": external, "partnet_sampling_pool": sample_ids,
            }
    if locked_wheel(root / "uv.lock", wheel) != source:
        raise ValueError("ManiSkill wheel pin changed during verification")
    if file_digest(reference) != reference_hash:
        raise ValueError("reference changed during verification")
    return {
        "scope": "installed ManiSkill inputs for provenance review", "release_ready": False,
        "license_review": "pending", "external_assets_verified": False,
        "reference_sha256": reference_hash, "wheel": source, "files": files, "tasks": tasks,
        "distinct_partnet_models": len(models),
    }


if __name__ == "__main__":
    from importlib.metadata import distribution

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    dist = distribution("mani-skill")
    if dist.version != VERSION:
        parser.error("install the pinned ManiSkill version before inventory")
    report = inventory(args.wheel, Path(dist.locate_file("")), args.repo_root)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, sort_keys=True, allow_nan=False)
        output.write("\n")
