# Evaluate AI2-THOR point goals against a navigation path

Experimental implementation for #214. Use the [AI2-THOR 5.0.0 release](https://github.com/allenai/ai2thor/tree/f0825767cd50d69f666c7f282e54abfe58f1e917) and its matching Unity build in an isolated environment.

Install AI2-THOR and its matching Unity runtime. Cache the FloorPlan1 build and enable a graphics display before testing. The default agent uses 25 cm grid moves and 90 degree turns. Seed indexes the sorted reachable points. The controller supplies a NavMesh shortest path. Its floor-level endpoints must match the agent and target planar positions within 10 cm. The height difference at either endpoint is limited to one metre. The stop check uses the three-dimensional agent and target positions.

The simulator uses metres with Y up and yaw zero facing positive Z. The policy sees RGB and a right/forward goal vector. MoveAhead, RotateLeft and RotateRight are native commands. Stop is evaluated locally within a 10 cm radius. Unknown command failures invalidate the episode. Blocked movement preserves its error string. SPL uses traveled displacement and the reference path. Immediate successful stop at a zero-length goal scores one.

```python
from nyssa_bench.engines.thor_pointnav import ThorPointNav, profile
engine = ThorPointNav()
try:
    engine.load_task(profile())
    observation, metadata = engine.reset(seed=7)
    transition = engine.step(policy.act(observation))
finally:
    engine.close()
```

Set NYSSA_LIVE_THOR_POINTNAV=1 for the native smoke test. This Python profile is opt-in. An exception during a transition requires reset. Use a separate process per simulator and follow the upstream asset license.

Run `python -m pytest tests/test_thor_pointnav.py` for fixture checks. Native execution is opt-in. No restoration, benchmark parity or hardware claim follows from fixture results.
