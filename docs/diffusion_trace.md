# Audit four-command execution against ManiSkill diffusion plans

Set NYSSA_TRACE_ROOT to the local pilot folder containing parity.json, checkpoint directories and closed-loop bundles. audit_bundle(root, task_id) reads those files without modifying them. load_audited additionally calls the current LeRobot 0.3.3 loader. Register the returned policy as a lifecycle hook as in scripts/diffusion_checkpoint_pilot.py.

The audit checks the two observations, 16 planned actions, four committed commands and discarded prefix remainder. Age is measured from generation to the recorded simulator step completion. Commands are compared before stressors. Use the existing pilot script separately to qualify injected delays and replay files.



Run `python -m pytest tests/test_diffusion_trace.py` for integration contract tests. These tests do not qualify pretrained model performance.
