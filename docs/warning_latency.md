# Score sustained failure warnings after control delay

Call `score([(0, .6), (1, .9)], success=False, onset=3, delay=1)` with one episode and its first exact failure step. It returns the decision, alarm step and usable lead in control steps. A lead of zero is late. Pass None for unknown outcomes or missing risk. The scorer stops at the first alarm or onset. Report excluded episodes separately and choose thresholds on independent runs.

Run `python -m pytest tests/test_warning_latency.py` for focused checks.
