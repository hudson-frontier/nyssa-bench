# Compare paired failure labels across simulator profiles

Call `compare(left_profile, right_profile, left_trials, right_trials, tolerances=limits, start_atol=0.01)` with TaskProfiles and dictionaries keyed by a shared start ID. Each Trial uses the same normalized coordinates, frame and component ordering. Resolve angle wrapping, symmetry and label taxonomy before pairing. Matching seeds alone do not establish pose equivalence. Failure label agreement is conditional on joint failure and two available labels. Empty denominators return None.

Run `python -m pytest tests/test_failure_agreement.py` for focused checks.
