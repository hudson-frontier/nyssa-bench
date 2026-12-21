# Verify a private policy regression offline

Keep the prespecified regression study, baseline and candidate result packs, and
`regression_report.json` in the authorized workspace. Use relative pack paths
to move the inputs together. Run the gate with the recorded interpreter and
dependency lock, then give an independent reviewer the same verified inputs.

```bash
nyssa regression-gate private/study.yaml --out private/review
nyssa regression-verify private/study.yaml private/review/regression_report.json
```

The verifier checks the recorded report, re-evaluates the local evidence, and
compares the report digest. It preserves the gate's exit codes for verified
pass, fail, inconclusive, and invalid outcomes. A changed report, different
study, or missing required pack exits with code 3. Verification prints the
digest and decision, or a generic failure message. Result packs from local and
remote policy adapters use the same verification command.

Use this step on a private downstream runner after placing the study, result
packs, and recorded report in the checkout or an authorized mount. Install the
pinned NyssaBench runtime in a preceding step and use the downstream team's
retention policy for private evidence.

```yaml
- name: Verify private regression evidence
  run: nyssa regression-verify private/study.yaml private/review/regression_report.json
```

The report includes the rule decisions, paired changes, uncertainty, coverage,
replay references where required, and evidence hashes. Keep complete reports
inside the review workspace when they contain restricted run metadata.

See [Policy regression gates](policy_regression_gates.md) for the study schema and
decision rules.
