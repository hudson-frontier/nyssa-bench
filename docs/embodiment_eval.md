# Evaluate a pinned policy across separate robot interfaces

Call `evaluate([(task_a, spec_a, engine_a, policy_a), (task_b, spec_b, engine_b, policy_b)], range(20), checkpoint=digest, limit=200)`. Factories construct fresh Nyssa simulation engines and policies. The policy loader must verify the weights and return their SHA256 in metadata()["checkpoint_id"]. The evaluator compares that declaration across profiles. Never use this runner for physical actuation.

Supply independent interface adapters. engine.interface(reset_info) describes the actual initialized robot. policy.interface() describes the decoder. Both must equal the expected Interface. Cameras use (observation key, height, width) for HWC uint8 RGB. Actions use (name, length, unit) for named vectors. Declare the ordered joints, gripper convention, reset protocol and measured control rate. Use an empty joint tuple for Cartesian control. Specify success_key explicitly for cumulative success. Native adapters remain responsible for frame transformations and bounds. A local step limit produces an unscored row. Equal seeds across different robots do not imply comparable starts. No pooled score or hardware claim is produced.

Run `python -m pytest tests/test_embodiment_eval.py` for focused checks.
