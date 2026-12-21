# Load pinned local LeRobot checkpoints with native processors

Use a separate LeRobot 0.4.4 environment for ACT and SmolVLA. The existing 0.3.3 diffusion lane remains unchanged. Set HF_HUB_OFFLINE=1 before starting Python. Materialize trusted files including processors and statistics. Cache tokenizer and backbone dependencies separately and pin their revisions. Compare the directory against a manifest exported from a trusted snapshot, stored outside the model directory.

```python
from nyssa_bench.policies.lerobot_local import LocalCheckpoint
policy = LocalCheckpoint(root, expected=manifest, kind="act", task_id=task.task_id, robot=task.robot)
policy.reset(task, seed=7)
action = policy.act(batch)
```

Supply batched inputs matching config.input_features. SmolVLA also requires a one-element task list. The model owns action queues. Use native processor pipelines for normalization and decoding. Set simulation transforms before and after the policy as required by the task. Reset clears queues but does not seed global sampling or enable branching.

[Upstream revision for huggingface/lerobot](https://github.com/huggingface/lerobot/tree/8fff0fde7c79f23a93d845d1a50e985de01f8b8a)

Run `python -m pytest tests/test_lerobot_local.py` for integration contract tests. These tests do not qualify pretrained model performance.
