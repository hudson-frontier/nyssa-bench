"""Package verified checkpoint and replay evidence for the three-task Diffusion pilot."""

import argparse
import json
import os
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from nyssa_bench.baselines.lerobot_diffusion import TASK_IDS
from nyssa_bench.engines.maniskill_seeds import validate_maniskill_seed_schedule
from nyssa_bench.policies.diffusion_trace import audit_bundle
from nyssa_bench.policies.identity import file_digest

_LANES = ("clean", "shifted", "early_stop")
_LANE_FILES = (
    "episodes.jsonl",
    "chunk_trace.json",
    "policy_checkpoint_identity.json",
    "policy_preprocessing_identity.json",
    "replay_manifest.json",
    "runtime.json",
    "package_versions.json",
)


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _replay_path(value):
    path = PurePosixPath(value)
    if (
        len(path.parts) != 2
        or path.parts[0] != "videos"
        or path.suffix != ".mp4"
        or "\\" in value
        or ":" in value
    ):
        raise ValueError("replay must be an MP4 within the videos directory")
    return path


def package(checkpoints, replays, training, lock, output):
    """Build the archive after checking source lineage and replay checksums."""
    checkpoints, replays, training, lock, output = map(
        Path, (checkpoints, replays, training, lock, output)
    )
    training_manifest = _read_json(training)
    training_digest = file_digest(training)
    members = {}

    with TemporaryDirectory() as temporary:
        staged = Path(temporary)

        def stage(source_root, source_name, archive_name):
            source = source_root / source_name
            if not source.resolve().is_relative_to(source_root.resolve()) or not source.is_file():
                raise ValueError(f"missing or out-of-tree pilot file {source_name}")
            destination = staged / archive_name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with source.open("rb") as reader, destination.open("xb") as writer:
                copyfileobj(reader, writer, length=1024 * 1024)
            members[destination.relative_to(staged).as_posix()] = file_digest(destination)

        stage(checkpoints, "parity.json", "parity.json")
        stage(training.parent, training.name, "lineage/training-manifest.json")
        if members["lineage/training-manifest.json"] != training_digest:
            raise ValueError("training manifest changed during packaging")
        stage(lock.parent, lock.name, "lineage/uv.lock")
        for task in TASK_IDS:
            for name in ("config.json", "model.safetensors", "training.json"):
                stage(checkpoints, f"{task}/{name}", f"{task}/{name}")
            source = replays / task
            prefix = f"closed-loop-{task}"
            for name in ("plan.json", "report.json"):
                stage(source, name, f"{prefix}/{name}")
            plan = _read_json(staged / prefix / "plan.json")
            report = _read_json(staged / prefix / "report.json")
            expected_seeds = training_manifest["tasks"][task]["training_episode_seeds"]
            if (
                plan["training_manifest_sha256"] != training_digest
                or plan["training_hdf5_sha256"] != file_digest(training.parent / f"{task}.hdf5")
                or plan["training_seeds"] != expected_seeds
                or report["task"] != task
                or report["policy"] != plan["policy"]
            ):
                raise ValueError(f"training or report lineage mismatch for {task}")
            validate_maniskill_seed_schedule(plan["seeds"], training_episode_seeds=expected_seeds)
            for lane in _LANES:
                target = f"{prefix}/{lane}"
                for name in _LANE_FILES:
                    stage(source, f"{lane}/{name}", f"{target}/{name}")
                expected = report["conditions"][lane]
                episodes = [
                    json.loads(line)
                    for line in (staged / target / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
                ]
                if (
                    members[f"{target}/chunk_trace.json"] != expected["trace_sha256"]
                    or [record["seed"] for record in expected["episodes"]]
                    != [episode["seed"] for episode in episodes]
                ):
                    raise ValueError(f"replay report mismatch for {task}/{lane}")
                for episode, record in zip(episodes, expected["episodes"], strict=True):
                    replay = _replay_path(episode["replay_path"]).as_posix()
                    if replay != record["replay"]:
                        raise ValueError(f"replay identity mismatch for {task}/{lane}")
                    stage(source, f"{lane}/{replay}", f"{target}/{replay}")
                    if members[f"{target}/{replay}"] != record["replay_sha256"]:
                        raise ValueError(f"replay checksum mismatch for {task}/{lane}/{replay}")
            audit_bundle(staged, task)

        manifest = {
            "format": "nyssa-diffusion-pilot-evidence-v1",
            "scope": "development simulator diagnostics",
            "lineage_note": "uv.lock is the NyssaBench verifier lock. Recorded run packages are in each plan.",
            "files_sha256": dict(sorted(members.items())),
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as archive_dir:
            packed = Path(archive_dir) / "pilot.zip"
            with ZipFile(packed, "w", compression=ZIP_DEFLATED) as archive:
                archive.writestr(
                    ZipInfo("manifest.json"),
                    json.dumps(manifest, indent=2) + "\n",
                    compress_type=ZIP_DEFLATED,
                )
                for name in sorted(members):
                    entry = ZipInfo(name)
                    entry.compress_type = ZIP_DEFLATED
                    with (staged / name).open("rb") as reader, archive.open(entry, "w") as writer:
                        copyfileobj(reader, writer, length=1024 * 1024)
            if os.name == "nt":
                # Windows rename fails if another publisher has claimed the path.
                packed.rename(output)
            else:
                output.hardlink_to(packed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("checkpoints", "replays", "training", "lock", "out"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    args = parser.parse_args()
    package(args.checkpoints, args.replays, args.training, args.lock, args.out)


if __name__ == "__main__":
    main()
