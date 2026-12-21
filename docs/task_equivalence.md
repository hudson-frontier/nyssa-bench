# Gate cross simulator comparisons on matched task contracts

Use one TaskProfile per configured simulator for a single-object manipulation comparison. Bind the task to versioned semantic identifiers and measurements taken from the live scene. Reference the source artifact in evidence.

```python
from nyssa_bench.task_equivalence import TaskProfile, compare_tasks
left = TaskProfile(task_a, semantics_a, measurements_a, "run-a/scene.json")
right = TaskProfile(task_b, semantics_b, measurements_b, "run-b/scene.json")
report = compare_tasks(left, right, tolerances={
    "control_hz": 0, "horizon_seconds": 0, "gravity_m_s2": 0.01,
    "object_mass_kg": 0.001, "friction": 0.01,
})
```

The example limits are illustrative. Prespecify limits before viewing results. `SEMANTICS` lists required identifiers. Include scene geometry, sensor transforms and other task-specific constraints as additional keys. Numeric axes use finite, nonnegative magnitudes within the floating-point range and inclusive absolute tolerances. Compatibility applies to the supplied declarations. Inspect the live evidence separately to establish physics equivalence.

Run `python -m pytest tests/test_task_equivalence.py` from the repository root.
