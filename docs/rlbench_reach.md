# Add a language conditioned RLBench ReachTarget profile

Experimental implementation for #209. Target upstream [source revision](https://github.com/stepjam/RLBench/tree/02720bba4c73fe02eb75df946b8791b806028a9d) in an isolated environment.

Install PyRep and the CoppeliaSim release required by the pinned RLBench checkout. Enable a headless display. Run each environment in its own process. Seed modulo variation count selects the target. The scoped NumPy seed does not guarantee identical simulator physics. Only the first instruction, front RGB, arm positions and gripper state are exposed.

Supply seven joint velocities in radians per second within the conservative profile limit of �1 and a discrete gripper flag (1 opens). The sparse reward determines success. Native termination without reward is a failure. The profile times out after 100 steps.

```python
from nyssa_bench.engines.rlbench_reach import ReachTargetEngine, profile
engine = ReachTargetEngine()
try:
    engine.load_task(profile())
    observation, metadata = engine.reset(seed=7)
    transition = engine.step(policy.act(observation))
finally:
    engine.close()
```

Set NYSSA_LIVE_RLBENCH_REACH=1 for the native smoke test. This Python profile is opt-in. An exception during a transition requires reset. Use a separate process per simulator and follow the upstream asset license.

Run `python -m pytest tests/test_rlbench_reach.py` for fixture checks. Native execution is opt-in. No restoration, benchmark parity or hardware claim follows from fixture results.
