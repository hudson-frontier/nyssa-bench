# Validate synchronized RoboTwin 2.0 block handovers

Experimental implementation for #208. Target upstream [source revision](https://github.com/RoboTwin-Platform/RoboTwin/tree/11702113eb0ef07d57222e2de88770d020b925c5) in an isolated environment.

Use RoboTwin 2.0 with SAPIEN, the upstream assets and a resolved dual-arm evaluation configuration. Set NYSSA_ROBOTWIN_CONFIG to its JSON kwargs for setup_demo, including both embodiment configs, joint data and head RGB. Run from the simulator checkout. Supply each side as (observation tick, joint positions followed by a normalized gripper). The policy must provide both sides in one mapping. The native planner enforces joint limits.

Diagnostic contact evidence requires distinct gripper link names. Left-only, simultaneous and right-only sampled contacts indicate a possible transfer. Contacts between control samples can be missed. Only native placement scores success. Use the current joint positions as a hold baseline.

```python
from nyssa_bench.engines.robotwin_handover import Handover, profile
engine = Handover()
try:
    engine.load_task(profile())
    observation, metadata = engine.reset(seed=7)
    transition = engine.step(policy.act(observation))
finally:
    engine.close()
```

Set NYSSA_LIVE_ROBOTWIN_HANDOVER=1 for the native smoke test. This Python profile is opt-in. An exception during a transition requires reset. Use a separate process per simulator and follow the upstream asset license.

Run `python -m pytest tests/test_robotwin_handover.py` for fixture checks. Native execution is opt-in. No restoration, benchmark parity or hardware claim follows from fixture results.
