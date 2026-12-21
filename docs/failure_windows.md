# Export failure windows with episode-safe dataset splits

Call `export(episodes, stream, fields=["qpos"], history=8)` on a single run with zero-based event steps, using a temporary text stream. Publish only after successful completion. Audit the numeric policy fields before allowing them. No action, reward or simulator info is copied. Overlapping histories form one example with inputs ending before the first retained onset and all grouped events in labels. Set require_full=False to clip short histories. Split assignment groups task and seed across episode indices. Check split sizes separately, especially for small datasets.

Run `python -m pytest tests/test_failure_windows.py` for focused checks.
