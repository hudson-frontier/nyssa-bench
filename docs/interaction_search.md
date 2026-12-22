# Generate and verify adversarial disturbance pairs with matched controls

Use `search(space, baseline, edits, [11, 12, 13], run, max_pairs=10)` with one full baseline point and a mapping from variable IDs to alternative values. Each pair uses different registered stressors. Sorted variable pairs consume the budget even when infeasible. Every feasible pair costs four simulations per seed. Each callback receives a StressProposal. Apply space.stressor_config(proposal), reset the simulation with proposal.discovery_seed and return a matching StressObservation from observation_from_run.

Only a failed joint run with all three controls successful counts. Repeated
means that pattern occurred on every tested seed. Incomplete evidence takes
precedence. The test measures outcome interactions at the supplied values.

Prespecify disjoint held-out starts with `confirmation_seeds=[21, 22, 23]`.
For a repeated discovery pair, the same four conditions run on every held-out
seed. Each proposal retains links to its discovery records. The held-out
estimate averages the within-seed contrast `joint − left − right + base` in
binary failure outcomes. Its conservative 95% Hoeffding interval assumes
independent seed contrasts and can stay wide on a small sample. If any arm is
missing or unsupported, the result is incomplete and carries no estimate.
Use the effect, uncertainty, application evidence, and replay for promotion
decisions.

Run `python -m pytest tests/test_interaction_search.py` for focused checks.
