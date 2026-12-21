# Build a headless Genesis Franka cube scene

Experimental implementation for #161. Target upstream [source revision](https://github.com/Genesis-Embodied-AI/genesis-world/tree/45dd0401dea769c3308b36ffb1c521fc71d2b1fc) in an isolated environment.

Install genesis-world==0.3.3, compatible PyTorch and headless OpenGL with the bundled Panda MJCF. Run NYSSA_LIVE_GENESIS=1 in an isolated test process. Genesis initialization belongs to the application.

```python
import genesis as gs
from nyssa_bench.engines.genesis_adapter import GenesisEngine
from nyssa_bench.engines.genesis_pick import pick_task
gs.init(backend=gs.cpu, seed=7)
engine = GenesisEngine()
try:
    engine.load_task(pick_task(friction=1.0))
    observation, scene = engine.reset(7)
    result = engine.step([0.0] * 8)
    frame = engine.render()
finally:
    engine.close()
    gs.destroy()
```

The scene has a 5 cm cube on a plane, 100 Hz physics, 50 Hz control and a 256 pixel camera. The first seven normalized offsets scale by 0.5 radians around the Franka reference pose. A negative final command closes both fingers. Success is a 10 cm center rise within 250 control steps. The fixed reset records the requested seed without reseeding a shared runtime. Both the cube and plane use the requested friction in the supported range 0.01 to 5. Repeat with friction 0.5 to probe sensitivity.

The cube asset, dynamics, fixed start and controller gains differ from Isaac Lab. Treat the profiles as unmatched until measured equivalence checks pass. Record the graphics device independently from the physics device.

Run `python -m pytest tests/test_genesis_pick.py` for fixture checks. Native execution is opt-in. No restoration, benchmark parity or hardware claim follows from fixture results.
