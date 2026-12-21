# Hardware trial admission

Use the [hardware calibration audit](hardware_calibration.md) with the frozen study and the original real-evidence manifests. A trial must carry a timezone-aware recording instant at or after first_trial_not_before. The draft currently uses 2027-01-01 00:00 UTC. Equivalent UTC offsets are accepted. Preserve original timestamps when importing recordings.

The trial policy ID and checkpoint digest must match the condition and its frozen policy contract. An invalid recovery assignment cannot consume a trial ID or fill a coverage slot. Keep excluded attempts in the study records. The audit reports missing coverage until valid trial packages are present.

The draft still needs independent preregistration and 360 real packages. Unit fixtures exercise eligibility only. They are unsuitable for performance claims.
