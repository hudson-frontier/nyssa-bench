# Measure VLA action changes under paired activation patches

Use `patch_effect(model, layer, forward, clean, corrupt, tokens=[2], units=[0, 4])` with PyTorch in eval mode. Supply a stateless callable producing one flat continuous action. Align token semantics and action units beforehand. The layer must emit a floating batch of one with token and feature axes, optionally first in a plain tuple. Use exclusive access during the four passes. A positive reduction means movement toward the donor action. It does not establish better task performance.

Run `python -m pytest tests/test_activation_patch.py` for focused checks.
