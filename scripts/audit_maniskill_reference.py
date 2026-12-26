from __future__ import annotations

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from importlib.metadata import version
from pathlib import Path

import numpy as np

from nyssa_bench.core.suite import Suite
from nyssa_bench.engines.maniskill_adapter import ManiSkillEngine, _resolve_env_id

PARTNET_URDF_NAMES = ("mobility_cvx.urdf", "mobility_fixed.urdf")


def _partnet_problem(directory: Path) -> str | None:
    # The pinned loader selects the first path that exists, even if it is broken.
    selected = next((directory / name for name in PARTNET_URDF_NAMES if (directory / name).exists()), None)
    try:
        if selected is None or not selected.is_file() or selected.stat().st_size == 0:
            return "missing ManiSkill-processed URDF"
        root = directory.resolve()
        if not selected.resolve().is_relative_to(root):
            return "processed URDF outside the model directory"
        robot = ET.parse(selected).getroot()
        if robot.tag != "robot" or not robot.findall("link") or not robot.findall("joint"):
            return "invalid PartNet articulation"
        for mesh in robot.iter("mesh"):
            filename = mesh.get("filename", "").strip()
            if not filename or Path(filename).is_absolute():
                return "invalid PartNet mesh reference"
            path = (root / filename).resolve()
            if not path.is_relative_to(root):
                return "PartNet mesh outside the model directory"
            if not path.is_file() or path.stat().st_size == 0:
                return "missing or empty PartNet mesh"
    except (ET.ParseError, LookupError, OSError, RuntimeError, ValueError):
        return "unreadable ManiSkill-processed URDF or mesh"
    return None


def missing_registered_assets(env_id, catalog, registered_envs):
    """Return absent or incomplete sources for the pinned ManiSkill task."""
    if env_id == "OpenCabinetDoor-v1":
        # ManiSkill 3.0.1 omits asset_download_ids for this task. The loader
        # samples from the model list in the environment's TRAIN_JSON.
        model_file = registered_envs[env_id].cls.TRAIN_JSON
        model_ids = json.loads(model_file.read_text(encoding="utf-8"))
        source_ids = (f"partnet_mobility/{model_id}" for model_id in model_ids)
    elif env_id in catalog.DATA_GROUPS:
        source_ids = catalog.expand_data_group_into_individual_data_source_ids(env_id)
    else:
        return []
    missing = []
    for asset_id in sorted(source_ids):
        source = catalog.DATA_SOURCES[asset_id]
        row = {
            "id": asset_id,
            "url": source.url,
            "sha256": source.checksum,
        }
        if not catalog.is_data_source_downloaded(asset_id):
            missing.append(row)
        elif asset_id.startswith("partnet_mobility/"):
            directory = source.output_dir / source.target_path
            reason = _partnet_problem(directory)
            if reason is not None:
                missing.append({**row, "reason": reason})
    return missing


def audit_tasks(suite, catalog, registry, seed, render, factory=ManiSkillEngine):
    rows = []
    for task in suite.tasks:
        row = {
            "task_id": task.task_id,
            "declared_robot": task.robot,
            "status": "blocked",
        }
        engine = None
        try:
            row["stage"] = "identity"
            if task.source_path is not None:
                row["task_sha256"] = hashlib.sha256(
                    task.source_path.read_bytes()
                ).hexdigest()
            row["stage"] = "assets"
            env_id = _resolve_env_id(task, "maniskill")
            missing = missing_registered_assets(env_id, catalog, registry)
            if missing:
                row["missing_assets"] = missing
                raise FileNotFoundError(
                    f"{len(missing)} registered ManiSkill assets are unavailable"
                )
            row["stage"] = "load"
            engine = factory()
            engine.load_task(task)
            row["stage"] = "reset"
            observation, info = engine.reset(seed)
            row["configuration"] = info["simulator_configuration"]
            row["simulator_seed"] = info["simulator_seed"]
            row["stage"] = "action_space"
            space = observation["action_space"]
            action = ((np.array(space["low"]) + np.array(space["high"])) / 2).astype(
                space["dtype"]
            )
            row["stage"] = "step"
            _, reward, terminated, truncated, step_info = engine.step(action)
            row.update(
                reward=reward,
                success=step_info["success"],
                terminated=terminated,
                truncated=truncated,
            )
            if render:
                row["stage"] = "render"
                frame = engine.render()
                if hasattr(frame, "detach"):
                    frame = frame.detach().cpu().numpy()
                frame = np.asarray(frame)
                if frame.ndim not in (3, 4) or frame.shape[-1] != 3 or not frame.size:
                    raise ValueError(f"expected RGB frame, received {frame.shape}")
                row["render_shape"] = list(frame.shape)
            row["status"] = "passed"
        except (
            ValueError,
            RuntimeError,
            OSError,
            AssertionError,
            TypeError,
            ImportError,
            KeyError,
        ) as exc:
            row["reason"] = f"{type(exc).__name__}: {exc}"
        finally:
            try:
                if engine is not None:
                    engine.close()
            except Exception as exc:
                row["status"] = "blocked"
                if "reason" not in row:
                    row["stage"] = "cleanup"
                row.setdefault("reason", "engine cleanup failed")
                row["cleanup_error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
        print(f"{task.task_id}: {row['status']} {row.get('reason', '')}", flush=True)

    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit the live ManiSkill reference task contracts."
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=10_000_000_000)
    parser.add_argument(
        "--task", action="append", help="Limit the audit to a task ID. May be repeated."
    )
    parser.add_argument(
        "--render", action="store_true", help="Require an RGB frame for each task."
    )
    args = parser.parse_args()
    if version("mani-skill") != "3.0.1":
        parser.error("the reference audit requires ManiSkill 3.0.1")

    import mani_skill.envs  # noqa: F401
    from mani_skill.utils.assets import data
    from mani_skill.utils.registration import REGISTERED_ENVS

    suite = Suite.load("nyssa_reference_manipulation_v0_1").filter_tasks(args.task)
    rows = audit_tasks(suite, data, REGISTERED_ENVS, args.seed, args.render)
    report = {
        "format": "nyssa-maniskill-reference-runtime-v1",
        "packages": {
            name: version(name)
            for name in ("mani-skill", "sapien", "torch", "gymnasium", "numpy")
        },
        "logical_seed": args.seed,
        "render_required": args.render,
        "tasks": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return int(any(row["status"] != "passed" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
