# Trace temporal failure chains from episode evidence

Run `summarize(episodes, max_lag=10)` on one run of EpisodeResult objects at a fixed control frequency. Nodes are category and subtype. Directed rows contain source, target, episode count and sorted minimum positive lags per episode within the inclusive limit. Simultaneous rows count unordered pairs separately. Both may occur in one episode. Timing alone cannot establish causal propagation. Inspect missing ledgers and excluded imprecise events before comparing runs.

Run `python -m pytest tests/test_failure_propagation.py` for focused checks.
