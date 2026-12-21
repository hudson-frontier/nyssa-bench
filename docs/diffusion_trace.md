# Audit four-command execution against ManiSkill diffusion plans

Set NYSSA_TRACE_ROOT to the local pilot folder containing parity.json, checkpoint directories and closed-loop bundles. audit_bundle(root, task_id) reads those files without modifying them. load_audited also loads the original pilot checkpoint with LeRobot 0.3.3 or 0.7.1. Register the returned policy as a lifecycle hook as in scripts/diffusion_checkpoint_pilot.py.

The audit binds each lane to the checkpoint and preprocessing hashes and the seed order in its plan. It checks the two observations, 16 planned actions, four committed commands, and any discarded commands at the episode boundary. It verifies executed commands against clean proposals and the two-step delay, and requires both early-stop controls to execute exactly two commands. Age is measured from plan generation to the recorded simulator step completion. Use the pilot script to verify replay files.



Run `python -m pytest tests/test_diffusion_trace.py` for integration contract tests. These tests do not qualify pretrained model performance.
