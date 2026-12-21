# Evaluate Habitat PointNav with explicit stop and path evidence

Experimental implementation for #213. Target upstream [source revision](https://github.com/facebookresearch/habitat-lab/tree/0fb6f43ffe806a8088a171b036336c093bcf604e) in an isolated environment.

Install Habitat-Lab, its matching Habitat-Sim and the Habitat test scenes and PointNav episodes in the configured data directory. This profile selects a sorted scene and episode pair using the seed. Request stop, move_forward, turn_left or turn_right. The upstream PointNav config supplies movement and turn increments. The policy receives RGB and the native polar GPS compass goal only.

World coordinates are metres, Y up with local forward along negative Z. The adapter sums actual 3D displacements, counts forward collisions and reads native geodesic distance, success and SPL. Stop ends the attempt even if unsuccessful. An episode limit without stop truncates. Pose evidence stays outside policy input.

```python
from nyssa_bench.engines.habitat_pointnav import HabitatPointNav, profile
engine = HabitatPointNav()
try:
    engine.load_task(profile())
    observation, metadata = engine.reset(seed=7)
    transition = engine.step(policy.act(observation))
finally:
    engine.close()
```

Set NYSSA_LIVE_HABITAT_POINTNAV=1 for the native smoke test. This Python profile is opt-in. An exception during a transition requires reset. Use a separate process per simulator and follow the upstream asset license.

Run `python -m pytest tests/test_habitat_pointnav.py` for fixture checks. Native execution is opt-in. No restoration, benchmark parity or hardware claim follows from fixture results.
