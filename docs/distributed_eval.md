# Distribute independent evaluation episodes with deterministic collection

Supply a concurrent.futures executor. Use ProcessPoolExecutor for local processes or an MPICommExecutor from mpi4py.futures across hosts. Install identical code and assets on all ranks. Each worker constructs and closes its own engine and policy. Assign GPU affinity through the launcher.

```python
from nyssa_bench.policies.distributed_eval import Episode, evaluate
from mpi4py.futures import MPICommExecutor
from mpi4py import MPI

def worker(case):
    return {"case": case, "metrics": run_episode(case)}

if __name__ == "__main__":
    with MPICommExecutor(MPI.COMM_WORLD, root=0) as pool:
        if pool is not None:
            rows = evaluate([Episode("pick", i, revision) for i in range(20)], worker, pool)
```

Launch an importable script with mpiexec. Results preserve manifest order. Failures cancel queued work where supported. Running jobs need worker-side deadlines. The scheduler never retries episodes automatically.



Run `python -m pytest tests/test_distributed_eval.py` for integration contract tests. These tests do not qualify pretrained model performance.
