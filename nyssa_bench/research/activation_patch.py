"""Paired activation patch for deterministic continuous action policies."""


def patch_effect(model, layer, forward, clean, corrupt, *, tokens, units):
    import torch

    tokens, units = tuple(tokens), tuple(units)
    for ids in (tokens, units):
        if (
            not ids
            or any(type(i) is not int or i < 0 for i in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("expected distinct nonnegative indices")
    if any(mod.training for mod in model.modules()) or layer not in model.modules():
        raise ValueError("choose a layer of an eval model")

    def check(x, rank):
        if (
            not torch.is_tensor(x)
            or not x.is_floating_point()
            or x.ndim != rank
            or not x.numel()
            or not torch.isfinite(x).all()
        ):
            raise ValueError("invalid tensor")

    def run(data, donor=None):
        captures = []

        def hook(module, args, out):
            hidden = out[0] if type(out) is tuple and out else out
            check(hidden, 3)
            if (
                captures
                or hidden.size(0) != 1
                or max(tokens) >= hidden.size(1)
                or max(units) >= hidden.size(2)
            ):
                raise ValueError("expected one aligned layer call")
            captures.append(hidden.clone())
            if donor is None:
                return None
            if (hidden.shape, hidden.dtype, hidden.device) != (
                donor.shape,
                donor.dtype,
                donor.device,
            ):
                raise ValueError("unaligned activations")
            updated = hidden.clone()
            for token in tokens:
                updated[0, token, list(units)] = donor[0, token, list(units)]
            return (updated, *out[1:]) if type(out) is tuple else updated

        handle = layer.register_forward_hook(hook)
        try:
            action = forward(data)
            check(action, 1)
            if not captures:
                raise ValueError("missing layer")
            return action.clone(), captures[0]
        finally:
            handle.remove()

    with torch.inference_mode():
        target, source = run(clean)
        repeated_target, repeated_source = run(clean)
        if not torch.equal(target, repeated_target) or not torch.equal(source, repeated_source):
            raise ValueError("unstable donor")
        baseline, h = run(corrupt)
        repeat, h2 = run(corrupt)
        if not torch.equal(baseline, repeat) or not torch.equal(h, h2):
            raise ValueError("unstable recipient")
        patched, patched_input = run(corrupt, source)
        if not torch.equal(h, patched_input):
            raise ValueError("recipient changed before patch")

        def distance(x):
            if (x.shape, x.dtype, x.device) != (target.shape, target.dtype, target.device):
                raise ValueError("action mismatch")
            value = torch.linalg.vector_norm(x.double() - target.double())
            if not torch.isfinite(value):
                raise ValueError("distance overflow")
            return value.item()

        before, after = distance(baseline), distance(patched)
        return {"baseline_l2": before, "patched_l2": after, "reduction": before - after}
