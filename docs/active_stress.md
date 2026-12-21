# Allocate adaptive stress trials with independent confirmation

Use active_search(["delay", "noise"], range(40), range(40, 80), run) from nyssa_bench.research.active_stress. Bind each name to a frozen StressProposal and return the native StressObservation for its actual application. Verify the intervention before reporting a policy outcome.

One discovery trial runs per seed. Upper confidence exploration prioritizes candidates with frequent failures or few attempts. Ties follow input order. Freeze the empirical winner before evaluating fresh seeds. Only a complete confirmation round whose 95% Wilson lower bound reaches the threshold is confirmed. Discovery rates are selection biased. Use independent starts and compare against an equal-cost baseline before reporting efficiency.

Run `python -m pytest tests/test_active_stress.py` for focused checks.
