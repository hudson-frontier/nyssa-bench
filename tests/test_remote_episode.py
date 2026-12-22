import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from unittest.mock import Mock

import numpy as np
import pytest

from nyssa_bench import PolicyRunner, Suite
from nyssa_bench.policies.base import Policy
from nyssa_bench.policies import remote_episode as m


def reply(msg, timeout):
    return {**msg, "ok": True, "actions": [[0.0, 1.0], [1.0, 0.0]]}


def policy(transport=reply, clock=m.perf_counter_ns):
    return m.RemoteEpisode(
        transport,
        revision="v",
        modalities=["x"],
        action_dim=2,
        chunk_size=2,
        clock=clock,
    )


def test_sessions():
    send = Mock(side_effect=reply)
    a, b = policy(send), policy(send)
    for p in (a, b):
        p.reset()
    assert a.session != b.session
    a.act({"x": 1, "private": 0})
    assert send.call_args.args[0]["payload"] == {"x": 1}
    assert a.act({})[0] == 1
    assert send.call_count == 3
    old = a.session
    a.reset()
    assert a.session != old and not a.pending
    a.close()
    with pytest.raises(RuntimeError):
        a.reset()


@pytest.mark.parametrize(
    "patch",
    [
        {"session": "stale"},
        {"seq": 0},
        {"seq": 2},
        {"seq": True},
        {"contract": {}},
        {"actions": [[0]]},
        {"actions": [[0, 0], [2, 0]]},
        {"actions": [[np.nan, 0], [1, 0]]},
    ],
)
def test_reject(patch):
    p = policy(
        lambda msg, t: {**reply(msg, t), **(patch if msg["op"] == "infer" else {})}
    )
    p.reset()
    with pytest.raises(ValueError):
        p.act({"x": 0})
    with pytest.raises(RuntimeError):
        p.act({"x": 0})


def test_deadlines():
    now = [0]
    p = policy(clock=lambda: now[0])
    p.reset()
    p.act({"x": 1})
    now[0] = 2_000_000_000
    with pytest.raises(TimeoutError):
        p.act({})
    p.exchange = Mock(side_effect=ConnectionError)
    with pytest.raises(ConnectionError):
        p.reset()
    with pytest.raises(RuntimeError):
        p.act({})


def test_action_space_mismatch_discards_chunk_before_use():
    send = Mock(side_effect=reply)
    p = policy(send)
    p.reset()
    p.act({"x": 1})
    wrong_space = {"type": "box", "shape": [2], "low": [-2, -1], "high": [1, 1]}
    with pytest.raises(ValueError, match="negotiated normalized box"):
        p.act({"action_space": wrong_space})
    assert not p.pending and send.call_count == 2


def test_timing_metadata_preserves_episodes_without_session_ids():
    p = policy()
    for seed in (1, 2):
        p.reset(seed=seed)
        p.act({"x": {"private": "sample payload"}})
        p.act({})
    p.close()
    metadata = p.metadata()
    traces = metadata["remote_timing"]["episodes"]
    assert [row["seed"] for row in traces] == [1, 2]
    for row in traces:
        reset, inference = row["requests"]
        assert [reset["op"], inference["op"]] == ["reset", "infer"]
        assert reset["received_ns"] <= inference["observed_ns"] <= inference["sent_ns"]
        assert inference["sent_ns"] <= inference["received_ns"] <= inference["emitted_ns"][0]
        assert len(inference["emitted_ns"]) == 2
    serialized = json.dumps(metadata)
    assert "session" not in serialized and "sample payload" not in serialized
    traces.clear()
    assert len(p.metadata()["remote_timing"]["episodes"]) == 2


@pytest.mark.parametrize("body", [b'{"ok":false,"ok":true}', b'{"value":NaN}'])
def test_transport_rejects_ambiguous_json(body):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.handle_request)
        thread.start()
        try:
            exchange = m.endpoint(f"http://127.0.0.1:{server.server_port}/act")
            with pytest.raises(ValueError):
                exchange({}, 2)
        finally:
            thread.join()


def test_loopback():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            msg = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(reply(msg, 1)).encode())

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            p = policy(m.endpoint(f"http://127.0.0.1:{server.server_port}/act"))
            p.reset()
            assert p.act({"x": np.ones(2)}).tolist() == [0, 1]
        finally:
            server.shutdown()
            thread.join()


def test_mujoco_local_and_remote_trajectories_match(tmp_path):
    pytest.importorskip("mujoco")
    pytest.importorskip("gymnasium")

    def action(raw):
        return np.tanh(np.asarray(raw[:2]) * 0.2).tolist()

    class Local(Policy):
        def act(self, observation):
            return action(observation["raw"])

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            msg = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            response = {key: msg[key] for key in ("session", "seq", "op", "contract")}
            response["ok"] = True
            if msg["op"] == "infer":
                response["actions"] = [action(msg["payload"]["raw"])]
            data = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    def evaluate(model, label):
        suite = Suite.load("mujoco_control_v0").filter_tasks(["mujoco_reacher"])
        directory = tmp_path / label
        runner = PolicyRunner(
            policy=model, engine="mujoco", episodes=3, seed=7, max_steps=20,
            out=directory, capture_replay=False,
        )
        runner.evaluate(suite)
        return (
            json.loads((directory / "episodes.json").read_bytes()),
            runner.run_metadata["policy_metadata"],
        )

    local, _ = evaluate(Local(), "local")
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            model = m.RemoteEpisode(
                m.endpoint(f"http://127.0.0.1:{server.server_port}/act"),
                revision="reacher-fixture-v1", modalities=["raw"], action_dim=2, chunk_size=1,
            )
            remote, metadata = evaluate(model, "remote")
        finally:
            server.shutdown()
            thread.join()

    timing = metadata["remote_timing"]["episodes"]
    for left, right, trace in zip(local, remote, timing, strict=True):
        assert left["seed"] == right["seed"] == trace["seed"]
        assert left["success"] == right["success"]
        assert len(left["steps"]) == len(right["steps"]) == 20
        assert sum(row["op"] == "infer" for row in trace["requests"]) == 20
        for a, b in zip(left["steps"], right["steps"], strict=True):
            for field in ("observation", "action", "reward", "terminated", "truncated"):
                assert a[field] == b[field]
