# Check continuous checkpoint history against native regression decisions

Run `python -m nyssa_bench.research.regression_history plan.json first.json second.json` after generating native regression reports. Commit a trusted ordered JSON array of [candidate checkpoint SHA256, study spec SHA256] pairs before evaluation. Pin comparable cells and starts in those specs. The command checks the baseline, rule definitions, cell IDs and condition kinds, then preserves the whole history. A later pass records recovery after a failure without clearing the earlier gate. Exit priority is invalid (3), failed (1), inconclusive (2), then all passed (0).

Run `python -m pytest tests/test_regression_history.py` for focused checks.
