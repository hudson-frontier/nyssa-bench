# Protected policy evaluation

Run the [policy track audit](policy_tracks.md) against the released reference and registry in the evaluator environment. A matching split digest proves identity only. Release evaluation must select the protected hidden-test partition. Training, validation and public-test splits remain suitable for development only.

The registry must preserve both reference minima. The current design specifies 100 episodes per condition and at least two learned families. Within each run, every episode for a task must have a distinct seed. The result checks also inspect paired runs, training overlap, conformance and replay artifacts. A candidate reference remains missing evidence. Never publish protected starts in a diagnostic report.
