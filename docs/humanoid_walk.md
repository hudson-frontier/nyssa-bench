# Track native HumanoidBench H1 walking outcomes

Experimental implementation for #212. Target upstream [source revision](https://github.com/carlosferrazza/humanoid-bench/tree/cb1189039151c8aadaaa987b442da54383c87fab) in an isolated environment.

Install the pinned HumanoidBench checkout with MuJoCo, dm_control and the compatible Gymnasium release. Configure EGL or a supported OpenGL display. The agent receives the native flat position and velocity vector plus the normalized position controller bounds. Zero action is a smoke baseline.

Track cumulative undiscounted return. This profile uses the upstream Walk success_bar of 700 as an inclusive per-episode threshold at the boundary. Native termination records a fall and truncation records a horizon. They can coincide. A surviving episode can still miss the threshold. Report actual return and duration alongside this profile decision.

```python
from nyssa_bench.engines.humanoid_walk import H1Walk, profile
engine = H1Walk()
try:
    engine.load_task(profile())
    observation, metadata = engine.reset(seed=7)
    transition = engine.step(policy.act(observation))
finally:
    engine.close()
```

Set NYSSA_LIVE_HUMANOID_WALK=1 for the native smoke test. This Python profile is opt-in. An exception during a transition requires reset. Use a separate process per simulator and follow the upstream asset license.

Run `python -m pytest tests/test_humanoid_walk.py` for fixture checks. Native execution is opt-in. No restoration, benchmark parity or hardware claim follows from fixture results.
