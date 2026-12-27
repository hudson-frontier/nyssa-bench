"""Combine three independently trained cube routes with a verified common BC export."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from nyssa_bench.baselines.cube_diffusion import _encoder
from nyssa_bench.policies.cube_bc import MANIFEST, ROUTES, CubeRoboMimicPolicy
from nyssa_bench.policies.identity import file_digest
from scripts.collect_reference_planner_demos import write_json

FILES = ("training.json", "model.safetensors", "config.json")


def package(bundle: Path, checkpoints: list[Path], output: Path):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    index = bundle / "bundle.json"
    digest = file_digest(index)
    source = json.loads(index.read_bytes())
    CubeRoboMimicPolicy(root=bundle)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        root = Path(temp) / "routes"
        models = {}
        for folder in checkpoints:
            routes = json.loads((folder / "parity.json").read_bytes())["models"]
            if len(routes) != 1:
                raise ValueError("expected a single diffusion task per checkpoint")
            task, = routes
            if task not in ROUTES or task in models:
                raise ValueError("unexpected or repeated cube checkpoint")
            target = root / task
            target.mkdir(parents=True)
            hashes = routes[task]["sha256"]
            if set(hashes) != set(FILES):
                raise ValueError("incomplete cube checkpoint")
            for name in FILES:
                shutil.copyfile(folder / task / name, target / name)
                if file_digest(target / name) != hashes[name]:
                    raise ValueError("cube checkpoint differs from its training digest")
            training = json.loads((target / "training.json").read_bytes())
            export = training.get("cube_export")
            doc = json.loads((bundle / task / MANIFEST).read_bytes())
            record = doc["tasks"][task]
            layout, encoder = _encoder(task)
            if (
                not isinstance(export, dict) or training.get("task") != task or training.get("layout") != layout
                or training.get("geometry_sha256") != file_digest(Path(encoder.encode.__code__.co_filename))
                or export.get("encoder_sha256") != record["features_sha256"]
                or export.get("bundle_sha256") != digest or export.get("excluded_starts") != source["excluded_starts"]
                or export.get("reference_sha256") != source["reference_sha256"]
                or export.get("dataset_sha256") != record["dataset_sha256"]
                or training.get("training_demos") != record["training_episode_count"]
                or training.get("windows") != doc["observation_quality"][task]["steps"]
                or not _same_source(training.get("sources"), record["training_episode_seeds"], doc["sources"])
            ):
                raise ValueError("cube diffusion training differs from the BC bundle")
            models[task] = {"sha256": hashes}
        if models.keys() != ROUTES.keys() or file_digest(index) != digest:
            raise ValueError("missing cube route or changed bundle")
        write_json(root / "parity.json", {"models": models})
        root.rename(output)


def _same_source(sources, seeds, audits):
    if not isinstance(sources, list) or len(sources) != 1 or not isinstance(sources[0], dict):
        return False
    actual = sources[0].get("training_seeds")
    return (
        isinstance(actual, list) and all(type(s) is int for s in actual)
        and sorted(actual) == sorted(seeds) and sources[0].get("audit_sha256") == audits
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("checkpoints", nargs=3, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    package(args.bundle, args.checkpoints, args.out)
