# Expose engine capabilities with explicit evidence and unknown states

Build a fresh registry after loading and resetting a task. A snapshot describes only that configuration.

```python
from nyssa_bench.engine_capabilities import EngineCapabilities
caps = EngineCapabilities(engine)
caps.register({"camera.wrist": True}, "verified in scene configuration")
missing = caps.missing(["state_restore", "camera.wrist", "signal.reward"])
```

Unknown and explicitly unsupported requirements both appear in missing. Passing info includes signals observed on that transition only. Restoration support does not establish exact replay. Inspect the recorded fidelity and test continuation separately.

Run `python -m pytest tests/test_engine_capabilities.py` from the repository root.
