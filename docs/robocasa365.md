# Map two RoboCasa365 tasks and capture subgoal timelines

Experimental implementation for #160. Target upstream [source revision](https://github.com/robocasa/robocasa/tree/8471065f52d088a0070d310c0d6ed599d099089e) in an isolated environment.

Install RoboCasa365 and its compatible robosuite in the linked checkout. Follow upstream asset download and macro setup before enabling offscreen rendering. Set NYSSA_LIVE_ROBOCASA=1 to exercise both scenes.

```python
from nyssa_bench.engines.robocasa365 import KitchenEngine, kitchen_task, TOAST
engine = KitchenEngine()
try:
    engine.load_task(kitchen_task(TOAST, layout=1, style=1))
    obs, scene = engine.reset(7)
    obs, reward, done, timeout, evidence = engine.step(policy.act(obs))
finally:
    engine.close()
```

PandaOmron uses its native flat composite action and bounds. PickPlaceCounterToCabinet allows 500 steps and PrepareToast allows 1500. The two 128 pixel RGB views retain the native orientation. Save render() after reset and each step for left camera replay. Score only the native success predicate. Diagnostic timeline entries record first observation and changes, including regressions. Contact count is the instantaneous MuJoCo count.

For a layout comparison rerun the same policy and seed with an alternate compatible layout. Check actual objects and poses independently before pairing. Keep asset revisions in the experiment record. Reset creates a fresh environment. Restoration is disabled.

Run `python -m pytest tests/test_robocasa365.py` for fixture checks. Native execution is opt-in. No restoration, benchmark parity or hardware claim follows from fixture results.
