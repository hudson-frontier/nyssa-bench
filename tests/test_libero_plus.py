from dataclasses import replace

import numpy as np
import pytest

from nyssa_bench.engines import libero_plus as m

x = m.Trial("native", 7, "start", "rgb", "pick", True, 10,
            checkpoint_sha256="a" * 64, preprocessing_sha256="b" * 64, wrist_image="c" * 64)
y = replace(x, condition="view", image="new", success=False, steps=220)


def test_paired():
    r = m.paired_report(
        [x, replace(x, seed=0)], [replace(y, seed=0, success=True), y], "view"
    )
    assert r["success_delta"] == -0.5 and r["pairs"][1]["failure_step"] == 220
    assert np.allclose(r["bootstrap95"], [-1, 0])
    z = replace(x, condition="language", prompt="lift")
    assert m.paired_report([x], [z], "language")["success_delta"] == 0


@pytest.mark.parametrize("change", [{"prompt": "changed"}, {"image": "rgb"}, {"wrist_image": "d" * 64}])
def test_unsupported(change):
    r = m.paired_report([x], [replace(y, **change)], "view")
    assert r["unsupported"] == [7] and r["success_delta"] is None


@pytest.mark.parametrize(
    "rows",
    [
        [y, y],
        [],
        [replace(y, state="bad")],
        [replace(y, seed=99)],
        [replace(y, steps=0)],
        [replace(y, success=1)],
        [replace(y, checkpoint_sha256="d" * 64)],
        [replace(y, preprocessing_sha256=None)],
    ],
)
def test_rejected(rows):
    with pytest.raises(ValueError):
        m.paired_report([x], rows, "view")


def test_live():
    import os
    import types

    if os.getenv("NYSSA_LIVE_PLUS") != "1":
        pytest.skip("set NYSSA_LIVE_PLUS=1 with Spatial bridge installed")
    for name in ("view", "language"):
        assert (
            m.capture(
                name, 7, types.SimpleNamespace(act=lambda obs: [0] * 6 + [-1]),
                checkpoint_sha256="a" * 64, preprocessing_sha256="b" * 64,
            ).condition
            == name
        )
