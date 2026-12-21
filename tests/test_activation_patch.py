import pytest

from nyssa_bench.research import activation_patch as m


@pytest.mark.parametrize("bad", [[], [0, 0], [-1], [2], [True]])
def test_indices(bad):
    t = pytest.importorskip("torch")
    layer = t.nn.Identity().eval()
    x = t.ones(1, 2, 2)
    with pytest.raises(ValueError):
        m.patch_effect(
            layer, layer, lambda a: layer(a).flatten(), x, x, tokens=bad, units=[0]
        )
    assert not layer._forward_hooks


def test_tuple_and_cleanup():
    t = pytest.importorskip("torch")

    class Layer(t.nn.Module):
        def forward(self, x):
            return x, 2

    layer = Layer().eval()
    x = t.tensor([[[3.0, 4.0], [0.0, 0.0]]])
    y = t.zeros_like(x)

    def action(z):
        h, k = layer(z)
        return h.flatten() * k

    def patch(f):
        return m.patch_effect(layer, layer, f, x, y, tokens=[0], units=[0])

    assert patch(action) == {"baseline_l2": 10, "patched_l2": 8, "reduction": 2}
    assert not y.any()
    with pytest.raises(ValueError):
        patch(lambda z: action(z) + action(z))
    with pytest.raises(RuntimeError):
        patch(lambda z: action(z).view(7))
    counter = iter(range(5))
    with pytest.raises(ValueError):
        patch(lambda z: action(z) + next(counter))
    assert not layer._forward_hooks
