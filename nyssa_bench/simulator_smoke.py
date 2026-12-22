from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import traceback
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from nyssa_bench.core.registry import make_engine
from nyssa_bench.core.suite import Suite
from nyssa_bench.core.task import TaskSpec
from nyssa_bench.engines.maniskill_runtime import ManiSkillDeviceError, require_maniskill_gpu_configuration
from nyssa_bench.recovery.state import state_sha256
from nyssa_bench.nep import result_pack_pipeline_manifest, write_nep_manifest
from nyssa_bench.runner import PolicyRunner
from nyssa_bench.stressors import StressorConfig, StressorSpec
from nyssa_bench.utils.reproducibility import package_versions
from nyssa_bench.version import __version__


TASKS = {
    "mujoco": ("mujoco_control_v0", "mujoco_inverted_pendulum"),
    "maniskill": ("maniskill_smoke_v0", "maniskill_pick_cube"),
}

_PROBE_OUTPUT_LIMIT = 8_192
_MANISKILL_RESTORE_ATOL = 1e-6
_MANISKILL_GPU_RESTORE_SETTLE_STEPS = 5


def run_simulator_smoke(
    engine_name: str,
    out_dir: str | Path,
    *,
    restore_repeats: int = 3,
    capture_replay: bool | None = None,
    require_maniskill_gpu: bool = False,
) -> dict[str, Any]:
    if engine_name not in TASKS:
        raise ValueError(f"unsupported simulator smoke engine: {engine_name}")
    if restore_repeats < 2:
        raise ValueError("simulator smoke requires at least two restore repeats")
    if require_maniskill_gpu and (engine_name != "maniskill" or capture_replay is False):
        raise ValueError("GPU verification requires the ManiSkill smoke with replay capture")
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    suite_id, task_id = TASKS[engine_name]
    task = TaskSpec.load(task_id)
    restore_checks = []
    engine = make_engine(engine_name)
    try:
        engine.load_task(task)
        capability = engine.state_restore_capability()
        if not bool(capability.get("supported")):
            raise RuntimeError(
                f"{engine_name} does not provide smoke-test state restoration"
            )
        for attempt in range(restore_repeats):
            observation, reset_info = engine.reset(seed=attempt)
            configuration = reset_info.get("simulator_configuration")
            if require_maniskill_gpu:
                require_maniskill_gpu_configuration(configuration)
            action = _zero_action(observation)
            if not _action_within_bounds(action, observation):
                raise RuntimeError(f"{engine_name} restore probe action is outside the live bounds")
            settle_steps = (
                _MANISKILL_GPU_RESTORE_SETTLE_STEPS
                if engine_name == "maniskill" and isinstance(configuration, Mapping)
                and configuration.get("simulation_backend") == "physx_cuda"
                else 0
            )
            # GPU contact transients at reset are not serialized in ManiSkill's state dict.
            for _ in range(settle_steps):
                _, _, terminated, truncated, _ = engine.step(action)
                if terminated or truncated:
                    raise RuntimeError(f"{engine_name} restore probe ended during contact settling")
            snapshot = engine.get_state()
            snapshot_hash = state_sha256(snapshot)
            original_step = engine.step(action)
            original_state = engine.get_state()
            restored_observation = engine.set_state(snapshot)
            restored_state = engine.get_state()
            atol = _MANISKILL_RESTORE_ATOL if engine_name == "maniskill" else 0.0
            if not _same_restore_state(snapshot, restored_state, atol=atol):
                raise RuntimeError(
                    f"{engine_name} state changed after restore on attempt {attempt}"
                )
            replayed_step = engine.step(action)
            if (not _same_restore_state(original_state, engine.get_state(), atol=atol)
                or not _same_numeric_tree(original_step[0], replayed_step[0], atol=atol)
                or original_step[2:4] != replayed_step[2:4]
                or original_step[4].get("success") != replayed_step[4].get("success")
                or not np.isclose(original_step[1], replayed_step[1], rtol=0, atol=atol)):
                raise RuntimeError(f"{engine_name} continuation changed after restore on attempt {attempt}")
            restore_checks.append(
                {
                    "attempt": attempt,
                    "seed": attempt,
                    "state_sha256": snapshot_hash,
                    "reset_info_keys": sorted(str(key) for key in reset_info),
                    "restored_observation": restored_observation is not None,
                    "continuation_matches": True,
                    "physical_state_atol": atol,
                    "settle_steps": settle_steps,
                    **({"simulator_configuration": configuration} if configuration is not None else {}),
                    "action_shape": list(np.asarray(action).shape),
                    "action_within_bounds": _action_within_bounds(
                        action, observation
                    ),
                }
            )
    finally:
        engine.close()

    suite = Suite.load(suite_id).filter_tasks([task_id])
    replay = engine_name == "maniskill" if capture_replay is None else capture_replay
    stressor = StressorSpec(
        stressor_id="action_gaussian_noise",
        severity=0.25,
        parameters={"max_std": 0.05},
        seed=17,
    )
    run_dir = out_dir / "result_pack"
    runner = PolicyRunner(
        policy="random",
        engine=engine_name,
        episodes=2,
        seed=7,
        out=run_dir,
        max_steps=2,
        capture_replay=replay,
        stressor_config=StressorConfig(
            condition_id="installed-simulator-smoke",
            stressors=(stressor,),
        ),
    )
    report = runner.evaluate(suite)
    configurations = [episode.simulator_configuration for episode in runner.episode_results]
    if require_maniskill_gpu:
        for configuration in configurations:
            require_maniskill_gpu_configuration(configuration)
    episode_seeds = [episode.seed for episode in runner.episode_results]
    if len(episode_seeds) != len(set(episode_seeds)):
        raise RuntimeError("simulator smoke episode seeds are not disjoint")
    if not all(
        episode.metrics.get("stressor_applied_count", 0.0) >= 1.0
        for episode in runner.episode_results
    ):
        raise RuntimeError("simulator smoke stressor was not applied to every episode")
    required_artifacts = [
        "run.yaml",
        "config.yaml",
        "environment.json",
        "package_versions.json",
        "metrics.json",
        "episodes.json",
        "dataset_manifest.json",
        "stressor_manifest.json",
        "failure_ledger.json",
        "report.html",
    ]
    missing = [name for name in required_artifacts if not (run_dir / name).is_file()]
    if missing:
        raise RuntimeError(
            "simulator smoke result pack is incomplete: " + ", ".join(missing)
        )
    nep_manifest = result_pack_pipeline_manifest(engine_name, run_dir)
    write_nep_manifest(nep_manifest, run_dir / "nep_manifest.json")
    required_artifacts.append("nep_manifest.json")
    replay_count = len(list((run_dir / "videos").glob("*.mp4")))
    decoded_replays = 0
    if replay:
        if replay_count != len(runner.episode_results):
            raise RuntimeError("simulator smoke did not produce one replay per episode")
        decoded_replays = _verify_replay_frames(run_dir, [episode.replay_path for episode in runner.episode_results])
    runtime = _runtime_capabilities()
    return {
        "format": "nyssa-simulator-ci-smoke-v1",
        "status": "passed",
        "engine": engine_name,
        "task_id": task_id,
        "nyssa_bench_version": __version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "rendering": runtime["rendering"],
        "accelerator": runtime["accelerator"],
        "host_capabilities": runtime["host_capabilities"],
        "package_versions": package_versions(),
        "state_restore_capability": capability,
        "restore_checks": restore_checks,
        "episode_simulator_configurations": configurations,
        "result_pack": run_dir.as_posix(),
        "episode_seeds": episode_seeds,
        "stressor_id": stressor.stressor_id,
        "stressor_condition_id": "installed-simulator-smoke",
        "episodes": len(runner.episode_results),
        "replay_requested": replay,
        "replay_count": replay_count,
        "decoded_replay_count": decoded_replays,
        "benchmark_tier": report.summary.get("benchmark_tier"),
        "public_claim": report.summary.get("public_claim"),
        "validation_status": (
            report.summary.get("public_claim_validation") or {}
        ).get("status"),
        "required_artifacts": required_artifacts,
        "nep": {
            "version": nep_manifest.nep_version,
            "content_sha256": nep_manifest.content_sha256,
            "claim_tier": nep_manifest.claim.requested_tier,
        },
    }


def _same_restore_state(before: Any, after: Any, *, atol: float) -> bool:
    if atol == 0:
        return state_sha256(before) == state_sha256(after)
    if before.keys() != after.keys():
        return False
    return all(
        _same_numeric_tree(before[key], after[key], atol=atol) if key == "raw"
        else state_sha256(before[key]) == state_sha256(after[key])
        for key in before
    )


def _same_numeric_tree(before: Any, after: Any, *, atol: float) -> bool:
    if isinstance(before, Mapping) and isinstance(after, Mapping):
        return before.keys() == after.keys() and all(
            _same_numeric_tree(before[key], after[key], atol=atol) for key in before
        )
    if hasattr(before, "detach") and hasattr(after, "detach"):
        before, after = before.detach().cpu().numpy(), after.detach().cpu().numpy()
    if isinstance(before, np.ndarray) and isinstance(after, np.ndarray):
        return (before.dtype == after.dtype and before.shape == after.shape
                and bool(np.allclose(before, after, rtol=0, atol=atol)))
    return state_sha256(before) == state_sha256(after)


def _verify_replay_frames(run_dir: Path, paths: list[str | None]) -> int:
    import imageio.v2 as imageio

    if None in paths or len(set(paths)) != len(paths):
        raise RuntimeError("simulator smoke requires distinct replay paths for all episodes")
    for relative in paths:
        assert relative is not None
        path = run_dir / relative
        if path.parent != run_dir / "videos" or path.suffix != ".mp4":
            raise RuntimeError(f"unexpected simulator smoke replay path: {relative}")
        with imageio.get_reader(path, format="FFMPEG") as reader:
            frames = iter(reader)
            first = next(frames, None)
            if first is None or not first.size:
                raise RuntimeError(f"simulator smoke replay has no decodable frame: {relative}")
    return len(paths)


def _zero_action(observation: dict[str, Any]) -> np.ndarray:
    action_space = observation.get("action_space", {})
    shape = action_space.get("shape") if isinstance(action_space, dict) else None
    if not isinstance(shape, (list, tuple)) or not shape:
        raise RuntimeError("simulator smoke observation has no action shape contract")
    return np.zeros(tuple(int(value) for value in shape), dtype=np.float32)


def _action_within_bounds(action: Any, observation: dict[str, Any]) -> bool:
    contract = observation.get("action_space", {})
    if not isinstance(contract, dict):
        return False
    values = np.asarray(action, dtype=float)
    low = np.asarray(contract.get("low"), dtype=float)
    high = np.asarray(contract.get("high"), dtype=float)
    return bool(
        values.shape == low.shape == high.shape
        and np.isfinite(values).all()
        and (values >= low).all()
        and (values <= high).all()
    )


def _write_diagnostic(out_dir: Path, payload: dict[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "simulator_smoke.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _runtime_capabilities() -> dict[str, Any]:
    return {
        "rendering": {
            "MUJOCO_GL": os.getenv("MUJOCO_GL"),
            "PYOPENGL_PLATFORM": os.getenv("PYOPENGL_PLATFORM"),
            "DISPLAY": os.getenv("DISPLAY"),
            "VK_ICD_FILENAMES": os.getenv("VK_ICD_FILENAMES"),
            "NYSSA_MANISKILL_SIM_BACKEND": os.getenv("NYSSA_MANISKILL_SIM_BACKEND"),
            "NYSSA_MANISKILL_RENDER_BACKEND": os.getenv("NYSSA_MANISKILL_RENDER_BACKEND"),
        },
        "accelerator": _torch_accelerator(),
        "host_capabilities": {
            "nvidia_smi": _run_host_probe(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version",
                    "--format=csv,noheader",
                ]
            ),
            "vulkaninfo": _run_host_probe(["vulkaninfo", "--summary"]),
        },
    }


def _torch_accelerator() -> dict[str, Any]:
    try:
        import torch
    except Exception as exc:
        return {
            "available": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }

    result: dict[str, Any] = {
        "available": True,
        "torch_version": str(torch.__version__),
        "compiled_cuda": torch.version.cuda,
    }
    try:
        cuda_available = bool(torch.cuda.is_available())
        result["cuda_available"] = cuda_available
        if cuda_available:
            result["devices"] = [
                {
                    "index": index,
                    "name": torch.cuda.get_device_name(index),
                    "capability": list(torch.cuda.get_device_capability(index)),
                }
                for index in range(torch.cuda.device_count())
            ]
    except Exception as exc:
        result.update(
            {
                "cuda_available": False,
                "cuda_error_type": type(exc).__name__,
                "cuda_error": str(exc),
            }
        )
    return result


def _run_host_probe(command: list[str]) -> dict[str, Any]:
    executable = shutil.which(command[0])
    if executable is None:
        return {"available": False, "command": command[0]}
    try:
        completed = subprocess.run(
            [executable, *command[1:]],
            capture_output=True,
            check=False,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "available": True,
            "command": command[0],
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    return {
        "available": True,
        "command": command[0],
        "returncode": completed.returncode,
        "stdout": _bounded_probe_output(completed.stdout),
        "stderr": _bounded_probe_output(completed.stderr),
    }


def _bounded_probe_output(value: str) -> str:
    value = value.strip()
    if len(value) <= _PROBE_OUTPUT_LIMIT:
        return value
    return value[:_PROBE_OUTPUT_LIMIT] + "\n...[truncated]"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run an installed NyssaBench simulator integration smoke."
    )
    parser.add_argument("--engine", choices=sorted(TASKS), required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--restore-repeats", type=int, default=3)
    parser.add_argument("--capture-replay", action="store_true")
    parser.add_argument("--require-maniskill-gpu", action="store_true")
    args = parser.parse_args(argv)
    out_dir = Path(args.out).resolve()
    try:
        payload = run_simulator_smoke(
            args.engine,
            out_dir,
            restore_repeats=args.restore_repeats,
            capture_replay=args.capture_replay or None,
            require_maniskill_gpu=args.require_maniskill_gpu,
        )
    except Exception as exc:
        runtime = _runtime_capabilities()
        _write_diagnostic(
            out_dir,
            {
                "format": "nyssa-simulator-ci-smoke-v1",
                "status": "failed",
                "engine": args.engine,
                "error_type": type(exc).__name__,
                "error": str(exc),
                **({"simulator_configuration": exc.configuration} if isinstance(exc, ManiSkillDeviceError) else {}),
                "traceback": traceback.format_exc(),
                "package_versions": package_versions(),
                "rendering": runtime["rendering"],
                "accelerator": runtime["accelerator"],
                "host_capabilities": runtime["host_capabilities"],
            },
        )
        raise
    path = _write_diagnostic(out_dir, payload)
    print(f"simulator_smoke: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
