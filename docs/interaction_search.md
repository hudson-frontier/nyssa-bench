# Generate and verify adversarial disturbance pairs with matched controls

Use `search(space, baseline, edits, [11, 12, 13], run, max_pairs=10)` with one full baseline point and a mapping from variable IDs to alternative values. Each pair uses different registered stressors. Sorted variable pairs consume the budget even when infeasible. Every feasible pair costs four simulations per seed. Each callback receives a StressProposal. Apply space.stressor_config(proposal), reset the simulation with proposal.discovery_seed and return a matching StressObservation from observation_from_run.

Only a failed joint run with all three controls successful counts. Repeated means that pattern occurred on every tested seed. Incomplete evidence takes precedence. The test measures outcome interactions at the supplied values. It does not identify a physical cause or require the same failure subtype. Freeze selected points and collect fresh confirmation data before benchmark use.

Run `python -m pytest tests/test_interaction_search.py` for focused checks.
