# Fit and evaluate held-out isotonic failure risk calibration

Use `evaluate(fit_records, heldout_records)` on validated MonitorPredictionRecord sequences from one policy, horizon and monitor contract. Keep each task and seed in one split. Tied risks are pooled before adjacent violations. Knots give inclusive upper bounds with constant extrapolation at the ends. Brier scores weight observed predictions equally, so longer runs contribute more. Report counts and both scores even when calibration hurts.

Run `python -m pytest tests/test_risk_calibration.py` for focused checks.
