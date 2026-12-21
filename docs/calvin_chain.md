# Score ordered CALVIN drawer and light sequences

Experimental implementation for #210. Target upstream [source revision](https://github.com/mees/calvin/tree/fa03f01f19c65920e18cf37398a9ce859274af76) in an isolated environment.

Install calvin_env and calvin_agent with the upstream validation data. Set NYSSA_CALVIN_ROOT to the checkout and NYSSA_CALVIN_DATA to the directory containing validation. This fixed-start experiment uses three native annotations. The seed is recorded only. A policy receives static and gripper RGB, 15 robot values and the current instruction. Pass six normalized relative motion values and a gripper command of -1 or +1.

The transition oracle compares against the last completed subtask. Each skill has a separate 360-step budget. Reset policy memory when goal_changed is true while keeping the scene intact. Report completed prefix length separately from full success. This short chain is outside the official five-task evaluation.

```python
from nyssa_bench.engines.calvin_chain import CalvinChain, profile
engine = CalvinChain()
try:
    engine.load_task(profile())
    observation, metadata = engine.reset(seed=7)
    transition = engine.step(policy.act(observation))
finally:
    engine.close()
```

Set NYSSA_LIVE_CALVIN_CHAIN=1 for the native smoke test. This Python profile is opt-in. An exception during a transition requires reset. Use a separate process per simulator and follow the upstream asset license.

Run `python -m pytest tests/test_calvin_chain.py` for fixture checks. Native execution is opt-in. No restoration, benchmark parity or hardware claim follows from fixture results.
