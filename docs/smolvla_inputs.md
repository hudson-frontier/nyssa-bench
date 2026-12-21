# Prepare named RGB and state inputs for SmolVLA

Wrap a LeRobot SmolVLA policy pipeline with an explicit observation mapping. Use the checkpoint feature names and the embodiment it was trained on. The downstream pipeline owns tokenization, normalization and action decoding.

```python
from nyssa_bench.policies.smolvla_inputs import SmolInputs
adapter = SmolInputs(policy, task_id=task.task_id, robot=task.robot,
    cameras={"observation.images.camera1":"front", "observation.images.camera2":"wrist"},
    state_size=8)
adapter.reset(task, seed=7)
action = adapter.act({"tick":0, "instruction":prompt, "state":state,
    "frames":{"front":{"tick":0,"rgb":front}, "wrist":{"tick":0,"rgb":wrist}}})
```

Supply capture ticks from the sensor stream. Each episode starts at zero. Unsynchronized frames invalidate the episode. Inputs are batched CHW float32 in [0,1]. Set state_size and camera keys from the actual model config. This adapter does not infer task compatibility from a model name.

[Upstream revision for huggingface/lerobot](https://github.com/huggingface/lerobot/tree/8fff0fde7c79f23a93d845d1a50e985de01f8b8a)

Run `python -m pytest tests/test_smolvla_inputs.py` for integration contract tests. These tests do not qualify pretrained model performance.
