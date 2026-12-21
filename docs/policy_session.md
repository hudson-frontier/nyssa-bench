# Add a policy SDK for bounded action chunks and episode resets

Wrap a continuous policy with explicit per-axis limits. The adapter may return a vector or a time-major matrix. Each call consumes one action. The entire prediction must be valid, even beyond the executed prefix.

```python
from nyssa_bench.policy_session import PolicySession
session = PolicySession(policy, low=[-1, -1], high=[1, 1], horizon=4)
try:
    session.reset(task=task, seed=7)
    action = session.act(observation)
finally:
    session.close()
```

Reset at every episode boundary and after errors. Hooks may accept `task`, `seed`, both, or no arguments. Use an act-only adapter for stateless inference. Commands retain their original values.

Run `python -m pytest tests/test_policy_session.py` from the repository root.
