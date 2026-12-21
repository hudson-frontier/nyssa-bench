import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from unittest.mock import Mock

import numpy as np
import pytest

from nyssa_bench.policies import remote_episode as m


def reply(msg, timeout):
    return {**msg, "ok": True, "actions": [[0.0, 1.0], [1.0, 0.0]]}


def policy(transport=reply, clock=m.monotonic_ns):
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
