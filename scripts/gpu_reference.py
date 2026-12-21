"""Run each reference task in its own GPU process and retain all failures."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

from nyssa_bench.core.suite import Suite
from nyssa_bench.engines.maniskill_runtime import require_maniskill_gpu_configuration
from nyssa_bench.engines.maniskill_seeds import maniskill_simulator_seed

SEED = 10_000_000_000


def verify(report, task):
    if (
        report["format"] != "nyssa-maniskill-reference-runtime-v1"
        or report["packages"]["mani-skill"] != "3.0.1"
        or report["logical_seed"] != SEED
        or report["render_required"] is not True
    ):
        raise ValueError("unexpected runtime contract")
    (row,) = report["tasks"]
    if (
        row["task_id"] != task.task_id
        or row["task_sha256"]
        != hashlib.sha256(task.source_path.read_bytes()).hexdigest()
    ):
        raise ValueError("task identity mismatch")
    if row["status"] == "blocked":
        return row
    if row["status"] != "passed":
        raise ValueError("invalid worker status")
    if row["simulator_seed"] != maniskill_simulator_seed(SEED):
        raise ValueError("unexpected simulator seed")
    shape = row["render_shape"]
    if (
        len(shape) not in (3, 4)
        or shape[-1] != 3
        or not all(type(n) is int and n > 0 for n in shape)
    ):
        raise ValueError("invalid RGB frame")
    require_maniskill_gpu_configuration(row["configuration"])
    return row


def probe(task, timeout):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "runtime.json"
        try:
            process = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.audit_maniskill_reference",
                    "--render",
                    "--task",
                    task.task_id,
                    "--seed",
                    str(SEED),
                    "--out",
                    str(path),
                ],
                env={
                    **os.environ,
                    "NYSSA_MANISKILL_SIM_BACKEND": "physx_cuda",
                    "NYSSA_MANISKILL_RENDER_BACKEND": "sapien_cuda",
                },
                timeout=timeout,
                check=False,
                stdin=subprocess.DEVNULL,
            )
            if not path.is_file():
                raise ValueError(f"worker exited {process.returncode} without a report")
            report = json.loads(path.read_text(encoding="utf8"))
            row = verify(report, task)
            if process.returncode and row["status"] == "passed":
                raise ValueError(
                    f"worker exited {process.returncode} after reporting success"
                )
            return {**row, "packages": report["packages"]}
        except (
            OSError,
            subprocess.TimeoutExpired,
            ValueError,
            KeyError,
            TypeError,
        ) as exc:
            return {"task_id": task.task_id, "status": "blocked", "reason": str(exc)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("timeout must be positive")
    if (
        platform.system() != "Linux"
        or "microsoft" in platform.release().lower()
        or os.getenv("WSL_DISTRO_NAME")
    ):
        parser.error("GPU audit requires native Linux")
    tasks = Suite.load("nyssa_reference_manipulation_v0_1").tasks
    if len({task.task_id for task in tasks}) != 12 or len(tasks) != 12:
        parser.error("expected twelve distinct tasks")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as output:
        rows = []
        for task in tasks:
            rows.append(probe(task, args.timeout))
            print(json.dumps(rows[-1]), file=output, flush=True)
    return int(any(row["status"] != "passed" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
