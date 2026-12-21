# Measure VLA action changes under paired activation patches

Use `patch_effect(model, layer, forward, clean, corrupt, tokens=[2], units=[0, 4])` with PyTorch in eval mode. Supply a stateless callable producing one flat continuous action. Align token semantics and action units beforehand. The layer must emit a floating batch of one with token and feature axes, optionally first in a plain tuple. Use exclusive access while both unmodified runs are repeated and the patched run is checked against its unmodified recipient. A positive reduction measures movement toward the donor action.

Run `python -m pytest tests/test_activation_patch.py` for focused checks.
