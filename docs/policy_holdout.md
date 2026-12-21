# Predict hardware success for held-out policies from paired simulation evidence

Run `evaluate("sim_real_study.json", min_support=2)` on a complete report produced by write_sim_real_report. Use distinct physical trial IDs and a stable policy ID covering every trial of a checkpoint. Aliases can invalidate the holdout. Do not combine unrelated robots or synthetic and prospective evidence.

For each policy, subtract all its counts before estimating the hardware success probability. Match task, shift and exact severity. The baseline uses those predictors alone and the second estimate also conditions on simulated success. Both use one prior success and one prior failure. Support counts training trials in the conditional group. When below the threshold, the pair remains visible with null estimates. Both Brier scores use the same supported pairs and weight each trial equally. Lower is better. Inspect unsupported counts before comparing policies. This retrospective diagnostic cannot establish prospective hardware performance.

Run `python -m pytest tests/test_policy_holdout.py` for focused checks.
