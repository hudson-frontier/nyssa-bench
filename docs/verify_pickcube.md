# Reproduce the PickCube development decision

Use an approved copy of the complete #153 bundle, including its original report, inputs, control packs and videos. Obtain the expected report SHA-256 through a separate trusted channel. Use a NyssaBench checkout containing the verifier and install its video extra. Record the verifier revision with the receipt.

```bash
python -m scripts.verify_pickcube /path/to/bundle \
  --report-sha256 4a4c4691b967589a4324fe8c3cad7a45c3e5a0ce7e833301492937c44e1e631b
```

The digest above identifies the retained pilot only. The verifier reads the original report, recomputes the native audit, compares the complete JSON contents, and opens each distinct MP4 at the recorded post-action frame. Frame zero is the reset image. Output is a compact JSON receipt. It leaves the report untouched. A missing dependency, altered report, mismatched audit or unreadable cue is invalid (exit 3). Other exit codes preserve the decision, including an inconclusive result (2), regression (1) or diagnostic pass (0).

## Development result

Rechecked locally on Windows and Python 3.13.12. All 20 comparisons reproduced, with 40 distinct review frames decoded. Both controls were verified. The deliberate regression was detected. The table reports candidate minus baseline success rates.

| Condition | Matched pairs | Both failed | Both succeeded | Baseline only | Candidate only | Difference | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Clean | 10 | 10 | 0 | 0 | 0 | 0 | −0.3344 to 0.3344 |
| Two-step action delay | 10 | 10 | 0 | 0 | 0 | 0 | −0.3344 to 0.3344 |

Both comparisons are inconclusive. Tied failures do not demonstrate equivalence. No protected starts were evaluated. The raw bundle is not redistributed here. A separate evaluator should record the commit, environment, trusted digest, exit code and receipt from their own copy before closing #153.
