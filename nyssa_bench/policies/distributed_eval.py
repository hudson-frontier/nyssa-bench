"""Deterministic collection of independent evaluation jobs."""

import json
from concurrent.futures import FIRST_COMPLETED, wait
from dataclasses import dataclass


@dataclass(frozen=True)
class Episode:
    task_id: str
    seed: int
    checkpoint: str


def _execute(worker, case):
    result = worker(case)
    if (
        not isinstance(result, dict)
        or set(result) != {"case", "metrics"}
        or result["case"] != case
    ):
        raise ValueError("worker identity mismatch")
    metrics = result["metrics"]
    if (
        not isinstance(metrics, dict)
        or not metrics
        or any(
            not isinstance(k, str) or type(v) not in (bool, int, float)
            for k, v in metrics.items()
        )
    ):
        raise ValueError("invalid metrics")
    json.dumps(metrics, allow_nan=False)
    return {"case": case, "metrics": metrics.copy()}


def evaluate(cases, worker, executor, *, limit=4, timeout=300):
    """The caller owns the executor. Timeout bounds the no-progress interval."""
    jobs = list(cases)
    if (
        type(limit) is not int
        or limit < 1
        or type(timeout) not in (int, float)
        or not 0 < timeout < float("inf")
    ):
        raise ValueError("invalid scheduling limits")
    for c in jobs:
        if (
            not isinstance(c, Episode)
            or type(c.seed) is not int
            or c.seed < 0
            or not all(
                isinstance(s, str) and s.strip() for s in (c.task_id, c.checkpoint)
            )
        ):
            raise ValueError("invalid episode")
    if len(set(jobs)) != len(jobs):
        raise ValueError("duplicate episode")
    results = [None] * len(jobs)
    pending = {}
    offset = 0
    try:
        while offset < len(jobs) or pending:
            while offset < len(jobs) and len(pending) < limit:
                future = executor.submit(_execute, worker, jobs[offset])
                if future in pending:
                    raise RuntimeError("executor reused an active future")
                pending[future] = offset
                offset += 1
            done, _ = wait(pending, timeout=timeout, return_when=FIRST_COMPLETED)
            if not done:
                raise TimeoutError("no episode completed before timeout")
            for future in done:
                i = pending.pop(future)
                result = future.result()
                if result["case"] != jobs[i]:
                    raise ValueError("mismatched result")
                results[i] = result
    finally:
        for future in pending:
            future.cancel()
    return results
