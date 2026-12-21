import hashlib
import json

import pytest

from scripts import verify_pickcube as m


def bundle(root, monkeypatch):
    monkeypatch.setattr(m, "EPISODES", 1)
    conditions = {}
    digests = {}
    for c in m.CONDITIONS:
        pair = {}
        for role in m.ROLES:
            path = root / f"{role}-{c}" / "videos" / "test.mp4"
            path.parent.mkdir(parents=True)
            path.touch()
            replay = path.relative_to(root).as_posix()
            digests[replay] = hashlib.sha256(b"").hexdigest()
            pair[role] = {
                "replay": replay,
                "steps": 3,
                "observed_step": 1,
            }
        conditions[c] = {"pairs": [pair]}
    report = {
        "decision": "inconclusive",
        "matched_pairs": 2,
        "conditions": conditions,
        "release_ready": False,
        "plan_sha256": "a" * 64,
    }
    def audit(_, *, replay_digests):
        replay_digests.update(digests)
        return report

    monkeypatch.setattr(m, "audit", audit)
    calls = []
    monkeypatch.setattr(m, "_frame", lambda path, index: calls.append(index))
    data = json.dumps(report).encode()
    (root / "report.json").write_bytes(data)
    return report, hashlib.sha256(data).hexdigest(), calls


def test_read_only(tmp_path, monkeypatch):
    _, digest, calls = bundle(tmp_path, monkeypatch)
    path = tmp_path / "report.json"
    before = path.stat().st_mtime_ns
    assert m.main([str(tmp_path), "--report-sha256", digest]) == 2
    assert calls == [2] * 4 and path.stat().st_mtime_ns == before
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


def test_changed_decision(tmp_path, monkeypatch):
    report, digest, calls = bundle(tmp_path, monkeypatch)
    report["decision"] = "diagnostic_pass"
    with pytest.raises(ValueError, match="fresh audit"):
        m.verify(tmp_path, digest)
    assert not calls
    with pytest.raises(SystemExit) as exc:
        m.main([str(tmp_path), "--report-sha256", "0" * 64])
    assert exc.value.code == 3


@pytest.mark.parametrize(
    "fault", ["missing", "undecodable", "modified", "changed_video", "before_decode"]
)
def test_bad_replay(tmp_path, monkeypatch, fault):
    report, digest, _ = bundle(tmp_path, monkeypatch)
    if fault == "missing":
        (
            tmp_path / report["conditions"]["clean"]["pairs"][0]["baseline"]["replay"]
        ).unlink()
    elif fault == "undecodable":

        def broken(*args):
            raise IndexError("no frame")

        monkeypatch.setattr(m, "_frame", broken)
    elif fault == "modified":
        monkeypatch.setattr(
            m, "_frame", lambda *_: (tmp_path / "report.json").write_bytes(b"changed")
        )
    elif fault == "before_decode":
        first = report["conditions"]["clean"]["pairs"][0]["baseline"]["replay"]
        (tmp_path / first).write_bytes(b"changed before decoding")
    else:
        monkeypatch.setattr(m, "_frame", lambda path, _: path.write_bytes(b"changed"))
    with pytest.raises(SystemExit) as exc:
        m.main([str(tmp_path), "--report-sha256", digest])
    assert exc.value.code == 3
