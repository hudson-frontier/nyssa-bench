"""Restartable, deterministic simulation shards on a shared filesystem."""

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from nyssa_bench.policies.distributed_eval import Episode, _execute, evaluate
from nyssa_bench.policies.identity import artifact_bytes


def _digest(obj):
    return hashlib.sha256(artifact_bytes(obj)).hexdigest()


def _publish(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        except OSError:
            tmp.close()
            name.unlink(missing_ok=True)
            raise
    try:
        try:
            if os.name == "nt":
                # Windows rename fails if the destination already exists.
                os.rename(name, path)
            else:
                os.link(name, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError("conflicting run or result") from None
    finally:
        name.unlink(missing_ok=True)


class Schedule:
    """Assign one process per rank, with one executor per process."""

    def __init__(self, root, cases, *, world_size, batch_size, revision):
        self.root = Path(root)
        self.jobs = tuple(cases)
        if (
            any(type(x) is not int or x < 1 for x in (world_size, batch_size))
            or not isinstance(revision, str)
            or not revision.strip()
        ):
            raise ValueError("invalid schedule")
        if (
            not self.jobs
            or any(
                not isinstance(c, Episode)
                or type(c.seed) is not int
                or c.seed < 0
                or not all(
                    isinstance(s, str) and s.strip() for s in (c.task_id, c.checkpoint)
                )
                for c in self.jobs
            )
            or len(set(self.jobs)) != len(self.jobs)
        ):
            raise ValueError("invalid or duplicate episode")
        self.size = world_size
        self.width = batch_size
        plan = {
            "format": "nyssa-shards-v1",
            "world_size": world_size,
            "batch_size": batch_size,
            "revision": revision,
            "jobs": [asdict(c) for c in self.jobs],
        }
        self.digest = _digest(plan)
        self.root.mkdir(parents=True, exist_ok=True)
        self._plan_bytes = artifact_bytes(plan)
        _publish(self.root / "plan.json", self._plan_bytes)

    def _verify_plan(self):
        try:
            observed = (self.root / "plan.json").read_bytes()
        except FileNotFoundError as exc:
            raise ValueError("missing schedule plan") from exc
        if observed != self._plan_bytes:
            raise ValueError("schedule plan changed")

    def _batches(self, rank):
        if type(rank) is not int or not 0 <= rank < self.size:
            raise ValueError("bad rank")
        jobs = self.jobs[rank :: self.size]
        for i in range(0, len(jobs), self.width):
            yield self.root / f"rank-{rank}-offset-{i}.json", jobs[i : i + self.width]

    def _load(self, path, batch):
        raw = json.loads(path.read_bytes())
        if not isinstance(raw, dict) or set(raw) != {"sha256", "payload"}:
            raise ValueError("bad batch")
        payload = raw["payload"]
        if (
            not isinstance(payload, dict)
            or raw["sha256"] != _digest(payload)
            or payload.get("plan") != self.digest
            or payload.get("batch") != path.name
        ):
            raise ValueError("invalid batch digest or identity")
        metrics = payload.get("metrics")
        if not isinstance(metrics, list) or len(metrics) != len(batch):
            raise ValueError("invalid result count")
        return [
            _execute(lambda case, m=m: {"case": case, "metrics": m}, job)
            for job, m in zip(batch, metrics, strict=True)
        ]

    def run(self, rank, worker, executor, *, limit=4, timeout=300):
        self._verify_plan()
        completed = 0
        for path, batch in self._batches(rank):
            if path.exists():
                self._load(path, batch)
                continue
            rows = evaluate(batch, worker, executor, limit=limit, timeout=timeout)
            self._verify_plan()
            payload = {
                "plan": self.digest,
                "batch": path.name,
                "metrics": [row["metrics"] for row in rows],
            }
            _publish(
                path, artifact_bytes({"sha256": _digest(payload), "payload": payload})
            )
            completed += len(rows)
        return completed

    def collect(self):
        self._verify_plan()
        results = {}
        for rank in range(self.size):
            for path, batch in self._batches(rank):
                if not path.exists():
                    raise ValueError(f"missing {path.name}")
                for row in self._load(path, batch):
                    results[row["case"]] = row
        return [results[job] for job in self.jobs]
