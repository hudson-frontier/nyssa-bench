# Benchmark pinned pretrained checkpoints on matched task and seed schedules

Use materialized ACT or SmolVLA directories with complete, independently pinned file manifests. Set HF_HUB_OFFLINE=1 and install the native LeRobot version required by lerobot_local. Supply TaskSpec objects and a top-level rollout function returning a complete EpisodeResult. Each call receives a fresh reset policy. Seed the simulator and any stochastic sampling inside the worker and close the engine in a finally block.

```python
from concurrent.futures import ProcessPoolExecutor
from nyssa_bench.policies.checkpoint_matrix import Checkpoint, Matrix
from nyssa_bench.policies.distributed_eval import evaluate

def compare(task, left_root, left_files, right_root, right_files, rollout):
    a = Checkpoint(left_root, "act", left_files, task.task_id, task.robot)
    b = Checkpoint(right_root, "smolvla", right_files, task.task_id, task.robot)
    matrix = Matrix([(task, a, b)], range(100), rollout)
    with ProcessPoolExecutor(2) as pool:
        rows = evaluate(matrix.jobs, matrix, pool, limit=2)
    return matrix.report(rows)
```

Pass additional task triples for a multi-task run. Assign devices through the launcher. Loading per episode prioritizes isolation and adds overhead. Retain the exact task specs, seeds, processor manifests, raw rows and simulator settings. A shared seed requires a simulator that reproduces starts. A win is candidate-only success. The Wilson interval estimates the candidate share among discordant pairs under independent starts. It is undefined for all ties and does not bound the success rate difference. Tests use controlled rollout doubles and local manifest checks, with no pretrained accuracy claim.

Run `python -m pytest tests/test_checkpoint_matrix.py` for focused checks.
