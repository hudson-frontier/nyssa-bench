# Resume distributed simulation shards after interrupted evaluation

Use a fresh shared directory supporting atomic hard links on POSIX or non-replacing rename on Windows and one coordinator per rank. All ranks must use the same ordered distributed_eval.Episode list and a revision identifying the simulator, code, policy configuration and assets.

```python
from concurrent.futures import ProcessPoolExecutor
from nyssa_bench.policies.resume_eval import Schedule

def run_rank(root, jobs, rank, worker, revision):
    plan = Schedule(root, jobs, world_size=4, batch_size=16, revision=revision)
    with ProcessPoolExecutor(4) as pool:
        return plan.run(rank, worker, pool, limit=4)
```

Launch ranks 0 through 3 independently. Restart failed ranks with the same arguments. After all exit successfully, construct the same Schedule and call collect() once. Each batch publishes one file after all its jobs succeed. Interrupted batches may execute again. Use only idempotent simulation jobs, never live hardware. Run one coordinator per rank to avoid redundant execution. A timeout bounds scheduler inactivity, not worker lifetime. Digests detect accidental corruption on trusted storage. A changed plan needs a fresh directory.

Run `python -m pytest tests/test_resume_eval.py` for focused checks.
