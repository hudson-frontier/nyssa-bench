# Execute ACT predictions with bounded temporal ensembling

Use a decoded ACT predictor that supplies predict_action_chunk(observation) with shape (chunk_size, action_dim) every control tick. Remove the batch axis and apply the checkpoint postprocessor first. Disable the native action queue and temporal ensembling to avoid double smoothing.

```python
from nyssa_bench.policies.act_chunk import ACTEnsemble
policy = ACTEnsemble(predictor, chunk_size=100, low=low, high=high)
policy.reset(task=task, seed=7)
command = policy.act(observation)
```

The adapter aligns predictions for the current tick before applying exponential weights. Positive coefficients favor older predictions. A zero coefficient averages all available predictions. Use whole episodes only.

[Upstream revision for huggingface/lerobot](https://github.com/huggingface/lerobot/tree/8fff0fde7c79f23a93d845d1a50e985de01f8b8a)

Run `python -m pytest tests/test_act_chunk.py` for integration contract tests. These tests do not qualify pretrained model performance.
