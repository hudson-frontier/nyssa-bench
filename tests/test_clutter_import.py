import json

import numpy as np
import pytest

from nyssa_bench.datasets.import_maniskill import import_maniskill_demos
from nyssa_bench.engines.maniskill_clutter import CLUTTER_HORIZON as HORIZON


def _example(tmp_path, *, final=False):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "PickClutterYCB-v1.h5"
    with h5py.File(path, "w") as f:
        f.attrs["env_id"] = "PickClutterYCB-v1"
        g = f.create_group("traj_0")
        g["actions"] = np.zeros((HORIZON, 7), dtype=np.float32)
        g["success"] = [i == 40 or (i == HORIZON - 1 and final) for i in range(HORIZON)]
        g.create_group("obs/extra")
        g["obs/agent/qpos"] = np.zeros((HORIZON + 1, 9))
        g["obs/agent/qvel"] = np.ones((HORIZON + 1, 9))
        g["env_states/actors/goal_site"] = np.full((HORIZON + 1, 13), 1234.0)
        g["states/target"] = np.zeros((HORIZON + 1, 3))
    return path


@pytest.mark.parametrize("final", [True, False])
def test_clutter_import_preserves_joints_and_final_verdict(tmp_path, final):
    _example(tmp_path, final=final)
    out = tmp_path / "output"
    import_maniskill_demos(tmp_path, out)
    episode, = json.loads((out / "episodes.json").read_bytes())
    assert episode["success"] is final
    assert episode["steps"][40]["info"]["success"] is True
    for step in episode["steps"]:
        assert step["observation"]["raw"] == {"agent": {"qpos": [0] * 9, "qvel": [1] * 9}, "extra": {}}


@pytest.mark.parametrize("defect", [
    "extra", "missing", "nonfinite", "width", "frames", "absent_score", "scalar", "binary", "short",
    "sidecar", "conflicting_env", "early_end", "action_width", "unbounded",
])
def test_clutter_import_rejects_ambiguous_evidence(tmp_path, defect):
    h5py = pytest.importorskip("h5py")
    path = _example(tmp_path)
    with h5py.File(path, "a") as f:
        g = f["traj_0"]
        if defect == "extra":
            g["obs/extra/target_pose"] = np.zeros((HORIZON + 1, 7))
        elif defect == "missing":
            del g["obs"]
        elif defect == "nonfinite":
            g["obs/agent/qvel"][149, 0] = np.nan
        elif defect in ("width", "frames"):
            del g["obs/agent/qpos"]
            g["obs/agent/qpos"] = np.zeros((HORIZON + 1, 10) if defect == "width" else (HORIZON, 9))
        elif defect in ("scalar", "binary", "absent_score"):
            del g["success"]
            if defect == "scalar":
                g["success"] = True
            elif defect == "binary":
                g["success"] = np.full(HORIZON, 2)
        elif defect == "early_end":
            g["truncated"] = np.arange(HORIZON) == 19
        elif defect == "unbounded":
            g["actions"][10, 0] = 1.2
        elif defect == "action_width":
            del g["actions"]
            g["actions"] = np.zeros((HORIZON, 6))
        elif defect == "short":
            del g["actions"]
            g["actions"] = np.zeros((70, 7))
        elif defect == "sidecar":
            path.with_suffix(".json").write_text(json.dumps({"episodes": [{"episode_id": 0, "success": True}]}))
        else:
            g.attrs["env_id"] = "PickCube-v1"
    out = tmp_path / "output"
    with pytest.raises(ValueError, match="PickClutterYCB"):
        import_maniskill_demos(tmp_path, out)
    assert not out.exists()
