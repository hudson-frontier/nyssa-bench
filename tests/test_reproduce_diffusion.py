import json

import numpy as np
import pytest

from scripts import reproduce_diffusion as m


@pytest.mark.parametrize(
    "x",
    [
        np.zeros((4, 7)),
        np.zeros((16, 1)),
        np.full((16, 7), np.nan),
        np.full((16, 7), True),
    ],
)
def test_invalid(x):
    with pytest.raises(ValueError):
        m._error(np.zeros((16, 7)), x)


def test_all_timesteps():
    a = np.zeros((16, 7))
    b = a.copy()
    b[-1, -1] = 0.01
    assert m._error(a, b) == 0.01


def test_inputs(tmp_path, monkeypatch):
    pins = tmp_path / "diffusion_pilot_inputs.json"
    monkeypatch.setattr(m, "__file__", str(tmp_path / "verify.py"))
    src = tmp_path / "input"
    src.write_bytes(b"expected")
    pins.write_text(json.dumps({"input": m.file_digest(src)}))
    m._verify_inputs(tmp_path)
    src.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        m._verify_inputs(tmp_path)


def test_wrong_scheduler():
    with pytest.raises(ValueError, match="architecture"):
        m._check_config({"noise_scheduler_type": "DDPM"})


def test_history_order_and_reset(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    original = torch.Generator().manual_seed(42)
    plans = {
        str(i * 4): {
            "history": i,
            "actions": torch.randn((16, 7), generator=original).tolist(),
        }
        for i in range(3)
    }
    task = m.TASK_IDS[0]
    for lane in ("clean", "shifted", "early_stop"):
        path = tmp_path / ("closed-loop-" + task) / lane
        path.mkdir(parents=True)
        (path / "chunk_trace.json").write_text(
            json.dumps({"42": {"plans": dict(reversed(list(plans.items())))}})
        )
    monkeypatch.setattr(m, "audit_bundle", lambda *_: None)
    monkeypatch.setattr(
        m,
        "_predictor",
        lambda _: lambda history, g: torch.randn((16, 7), generator=g).numpy(),
    )
    assert all(r["max_abs_error"] == 0 for r in m.reproduce(tmp_path, task).values())
