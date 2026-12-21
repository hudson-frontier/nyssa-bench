# Gate paired recovery effects on continuation replay parity

Pass `assess({"snapshot-1": (original, restored_a, restored_b, treated)}, atol=1e-6)` four complete EpisodeResult continuations from one branch point. Record the snapshot and restore provenance separately. Only the two untreated reruns must reproduce the reference trace. Tolerance applies to numeric step fields including info. Ledger events must match exactly when present. Missing ledgers on all three runs limit verification to recorded transitions and outcomes. Counts are conditional on replay eligibility.

Run `python -m pytest tests/test_recovery_parity.py` for focused checks.
