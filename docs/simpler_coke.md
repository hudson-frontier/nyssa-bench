# Map SIMPLER Google Robot coke can evaluation

Experimental implementation for #211. Target upstream [source revision](https://github.com/simpler-env/SimplerEnv/tree/eddb5690749a1e34267807c0f7b5eede323918d7) in an isolated environment.

Use SIMPLER's pinned ManiSkill2 real-to-sim environment, Google Robot assets and Vulkan renderer. This single-task profile consumes overhead RGB and the live instruction. Supply already transformed Google Robot commands at the native 3 Hz rate. world_vector is XYZ displacement in metres and rot_axangle is a rotation vector in radians. The one-element gripper command is relative closedness, positive to close. terminate_episode is a one-element policy stop signal.

Following the native evaluator, execute the current action even when stop is requested. Native done is current task success and can subsequently revert. Stop or truncation ends evaluation. Use the last success for scoring and ever_success for diagnostics. No real-world transfer conclusion follows from this profile.

```python
from nyssa_bench.engines.simpler_coke import GooglePick, profile
engine = GooglePick()
try:
    engine.load_task(profile())
    observation, metadata = engine.reset(seed=7)
    transition = engine.step(policy.act(observation))
finally:
    engine.close()
```

Set NYSSA_LIVE_SIMPLER_COKE=1 for the native smoke test. This Python profile is opt-in. An exception during a transition requires reset. Use a separate process per simulator and follow the upstream asset license.

Run `python -m pytest tests/test_simpler_coke.py` for fixture checks. Native execution is opt-in. No restoration, benchmark parity or hardware claim follows from fixture results.
