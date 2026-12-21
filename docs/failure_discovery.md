# Discover and replay distinct failure signatures under fixed budgets

Call `discover(space, run, study_seed=7, budget=60, replay_seeds=range(100,110), max_witnesses=4)` with a native StressSearchSpace. The callback receives a StressProposal. Run an isolated simulation using space.stressor_config(proposal) and proposal.discovery_seed, then return observation_from_run for that run. Freeze task, model and simulator configuration across calls.

The default adaptive boundary sampler uses numeric variables. Use sampler="random" for categorical spaces. Each observed role, category and subtype retains its first proposal. Several signatures can share one replay budget. The maximum trial count is budget plus max_witnesses times the number of replay seeds. Replays never update discovery. Check complete and valid before interpreting recurrence. Unsupported replays and unreplayed signatures remain visible. A recurring symptom is not causal evidence.

Contributing conditions and candidate causes remain in trial records only. Applying a disturbance alone cannot create a new failure signature or consume a replay slot.

Run `python -m pytest tests/test_failure_discovery.py` for focused checks.
