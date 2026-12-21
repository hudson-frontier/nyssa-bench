# Load pinned local LeRobot checkpoints with native processors

Use the LeRobot 0.7.1 environment for ACT and SmolVLA. Set `HF_HUB_OFFLINE=1` before starting Python. Materialize the trusted checkpoint, saved processors, and local safetensors statistics. Cache any SmolVLA tokenizer and backbone dependencies separately and pin their revisions. Store the trusted manifest outside the model directory.

```python
from nyssa_bench.policies.lerobot_local import LocalCheckpoint
policy = LocalCheckpoint(root, expected=manifest, kind="act", task_id=task.task_id, robot=task.robot)
policy.reset(task, seed=7)
action = policy.act(batch)
```

Supply batched inputs matching config.input_features. SmolVLA also requires a one-element task list. The model owns action queues. Use native processor pipelines for normalization and decoding. Set simulation transforms before and after the policy as required by the task. Reset clears queues but does not seed global sampling or enable branching.

[LeRobot 0.7.1](https://github.com/huggingface/lerobot/tree/v0.7.1)

Run `python -m pytest tests/test_lerobot_local.py` for integration contract tests. These tests do not qualify pretrained model performance.
