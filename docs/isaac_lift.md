# Bridge single environment Isaac Lab Franka cube lifts

Experimental implementation for #161. Target upstream [source revision](https://github.com/isaac-sim/IsaacLab/tree/3c6e67bb5c7ada942a6d1884ab69338f57596f77) in an isolated environment.

Use the linked Isaac Lab v2.3.0 installation with its compatible Isaac Sim, Franka and DexCube USD assets. Install NyssaBench in the same interpreter. Set NYSSA_LIVE_ISAAC=1 and run the test in a dedicated process with a supported GPU.

```python
from isaaclab.app import AppLauncher
launcher = AppLauncher(headless=True, enable_cameras=True)
from nyssa_bench.engines.isaac_lift import IsaacLift, lift_task
engine = IsaacLift(render=True)
try:
    engine.load_task(lift_task())
    obs, metadata = engine.reset(7)
    result = engine.step([0.0] * 7 + [1.0])
finally:
    engine.close()
    launcher.app.close()
```

One vector slot, 100 Hz physics and 50 Hz control. Seven bounded joint offsets use native scale 0.5 from the default pose. Positive gripper commands open the fingers. The adapter scores a 10 cm center rise from the observed initial pose, independently of the native dense reward. Native termination vetoes success. Timeout can coincide with a successful final lift.

A passive termination term copies the pose before automatic resets. After an automatic reset the terminal observation is empty and render returns None. Record the last valid frame separately. Physics device comes from the runtime. Confirm rendering device, asset geometry, friction and reset pose before any cross-engine comparison.

Run `python -m pytest tests/test_isaac_lift.py` for fixture checks. Native execution is opt-in. No restoration, benchmark parity or hardware claim follows from fixture results.
