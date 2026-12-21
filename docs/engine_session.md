# Add a checked simulator session SDK for NyssaEngine

The context owns the engine. Supply a compatible TaskSpec and an action in the native controller format.

```python
from nyssa_bench.engine_session import EngineSession
with EngineSession(engine, task) as session:
    observation, info = session.reset(seed=0)
    transition = session.step(policy.act(observation))
```

Reset after either terminal flag or a failed transition. The wrapper checks the outer Gymnasium contract. Sensor contents and controller limits remain task specific.

If setup or the context body fails, the context attempts to close the engine and raises the original error. Python 3.11 and later include a note if cleanup also fails.

Run `python -m pytest tests/test_engine_session.py` from the repository root.
