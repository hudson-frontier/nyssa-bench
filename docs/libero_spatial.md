# Add an experimental LIBERO Spatial engine and replay checks

Experimental implementation for #156. Target upstream [source revision](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01) in an isolated environment.

Install the linked LIBERO revision with its requirements, BDDL assets and trusted initial states. Configure LIBERO paths and offscreen rendering. Use a dedicated environment without the Plus fork. Set NYSSA_LIVE_LIBERO=1 for the two-task native parity probe with three fixed actions and absolute tolerance 1e-6.

```python
from nyssa_bench.engines.libero_spatial import SpatialEngine, spatial_task, WAIT
engine = SpatialEngine()
try:
    engine.load_task(spatial_task(state=0))
    obs, provenance = engine.reset(seed=7)
    transition = engine.step(WAIT)
finally:
    engine.close()
```

The two bowl tasks use an explicit state index, ten settling actions and 220 policy steps. The seed controls simulator randomness separately. Both RGB views rotate 180 degrees following OpenPI. Quaternions stay in native xyzw order. Supply seven normalized OSC pose and gripper values, with -1 for the open gripper.

Use compare_replay with independent native and wrapped traces after aligning image orientation. Choose an absolute tolerance before running. Store the returned state and prompt digests with the trace.

Run `python -m pytest tests/test_libero_spatial.py` for fixture checks. Native execution is opt-in. No restoration, benchmark parity or hardware claim follows from fixture results.
