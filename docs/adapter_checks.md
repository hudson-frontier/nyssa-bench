# Run repeatable engine and policy conformance probes

Use fresh factories and a deterministic policy for this strict smoke test.

```python
from nyssa_bench.adapter_checks import check_adapters
from nyssa_bench.core.registry import make_engine, make_policy
count = check_adapters(lambda: make_engine(task.engine),
                       lambda: make_policy("random"), task, seed=7, steps=8)
```

The probe checks exact reset observations, actions, observations, rewards and stop flags. Info must be a dictionary but may include variable timing. Use small fixtures because snapshots remain in memory. A divergence identifies the first observed difference and does not diagnose its cause. This supplements the existing policy conformance checks.

Run `python -m pytest tests/test_adapter_checks.py` from the repository root.
