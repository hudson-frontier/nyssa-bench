"""One acknowledged episode per synchronous JSON inference client."""

import json
from collections import deque
from copy import deepcopy
from http.client import HTTPConnection, HTTPSConnection
from time import perf_counter_ns
from urllib.parse import urlsplit
from uuid import uuid4

import numpy as np

from nyssa_bench.policies.base import Policy


def _encode(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError("expected JSON or NumPy values")


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON reply field")
    return result


def _reject_constant(value):
    raise ValueError(f"nonfinite JSON reply value {value}")


def endpoint(url):
    parsed = urlsplit(url)
    if (
        not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.fragment
        or parsed.query
    ):
        raise ValueError("invalid inference URL")
    if parsed.scheme == "https":
        connection = HTTPSConnection
    elif parsed.scheme == "http" and parsed.hostname in (
        "localhost",
        "127.0.0.1",
        "::1",
    ):
        connection = HTTPConnection
    else:
        raise ValueError("HTTPS required outside loopback")

    def exchange(message, timeout):
        body = json.dumps(message, default=_encode, allow_nan=False).encode()
        conn = connection(parsed.hostname, parsed.port, timeout=timeout)
        try:
            conn.request(
                "POST", parsed.path or "/", body, {"Content-Type": "application/json"}
            )
            response = conn.getresponse()
            if response.status != 200:
                raise ConnectionError(f"HTTP {response.status}")
            payload = response.read(1048577)
            if len(payload) > 1048576:
                raise ValueError("oversized reply")
            return json.loads(
                payload, object_pairs_hook=_unique_object, parse_constant=_reject_constant
            )
        finally:
            conn.close()

    return exchange


class RemoteEpisode(Policy):
    def __init__(
        self,
        exchange,
        *,
        revision,
        modalities,
        action_dim,
        chunk_size,
        timeout=2.0,
        clock=perf_counter_ns,
    ):
        if (
            not isinstance(revision, str)
            or not revision.strip()
            or not isinstance(modalities, (tuple, list))
            or not modalities
            or not all(isinstance(k, str) and k.strip() for k in modalities)
            or len(set(modalities)) != len(modalities)
        ):
            raise ValueError("invalid contract")
        if (
            any(type(x) is not int or x < 1 for x in (action_dim, chunk_size))
            or type(timeout) not in (int, float)
            or not 0 < timeout < 3600
        ):
            raise ValueError("invalid limits")
        self.contract = {
            "revision": revision,
            "modalities": list(modalities),
            "action_dim": action_dim,
            "chunk_size": chunk_size,
            "schema": "normalized_box_v1",
            "restore": False,
        }
        self.timeout, self.exchange, self.clock = timeout, exchange, clock
        self.pending = deque()
        self.ready = self.closed = False
        self.trace = []
        self._episode_traces = []
        self._episode = None

    def _call(self, op, payload):
        started = self.clock()
        header = {"session": self.session, "seq": self.seq, "op": op}
        self.seq += 1
        reply = self.exchange(
            {
                **header,
                "contract": json.loads(json.dumps(self.contract)),
                "payload": payload,
            },
            self.timeout,
        )
        received = self.clock()
        if received - started >= self.timeout * 1e9:
            raise TimeoutError("late reply")
        if (
            not isinstance(reply, dict)
            or type(reply.get("seq")) is not int
            or any(reply.get(k) != v for k, v in header.items())
        ):
            raise ValueError("stale or unexpected reply")
        if reply.get("ok") is not True:
            raise RuntimeError("server rejected request")
        if json.dumps(reply.get("contract"), sort_keys=True) != json.dumps(
            self.contract, sort_keys=True
        ):
            raise ValueError("contract mismatch")
        self.trace.append(
            {**header, "sent_ns": started, "received_ns": received, "emitted_ns": []}
        )
        return reply

    def reset(self, task=None, seed=None):
        if self.closed:
            raise RuntimeError("closed")
        self.ready = False
        self.pending.clear()
        self._finish_episode()
        self._episode = {"task_id": getattr(task, "task_id", None), "seed": seed}
        self.session = uuid4().hex
        self.seq = 0
        self._call("reset", self._episode.copy())
        self.ready = True

    def act(self, observation):
        if not self.ready:
            raise RuntimeError("reset required")
        self.ready = False
        captured = self.clock()
        if "action_space" in observation:
            self._check_action_space(observation["action_space"])
        if not self.pending:
            inputs = {k: observation[k] for k in self.contract["modalities"]}
            reply = self._call("infer", inputs)
            a = np.asarray(reply["actions"])
            if (
                a.shape != (self.contract["chunk_size"], self.contract["action_dim"])
                or a.dtype.kind not in "iuf"
                or not np.isfinite(a).all()
                or (a > 1).any()
                or (a < -1).any()
            ):
                raise ValueError("invalid action reply")
            self.trace[-1]["observed_ns"] = captured
            self.pending.extend(a.copy())
        now = self.clock()
        if now - self.trace[-1]["sent_ns"] >= self.timeout * 1e9:
            self.pending.clear()
            raise TimeoutError("expired action")
        self.trace[-1]["emitted_ns"].append(now)
        self.ready = True
        return self.pending.popleft().copy()

    def _check_action_space(self, space):
        dimension = self.contract["action_dim"]
        if (
            not isinstance(space, dict)
            or space.get("type") != "box"
            or space.get("shape") not in ([dimension], (dimension,))
            or np.asarray(space.get("low")).shape != (dimension,)
            or np.asarray(space.get("high")).shape != (dimension,)
            or not np.all(np.asarray(space["low"]) == -1)
            or not np.all(np.asarray(space["high"]) == 1)
        ):
            self.pending.clear()
            raise ValueError("remote actions require the negotiated normalized box")

    def _finish_episode(self):
        if self._episode is not None:
            self._episode_traces.append(self._timing_record())
            self._episode = None
        self.trace.clear()

    def _timing_record(self):
        return {
            **self._episode,
            "requests": [
                {key: deepcopy(value) for key, value in row.items() if key != "session"}
                for row in self.trace
            ],
        }

    def metadata(self):
        episodes = deepcopy(self._episode_traces)
        if self._episode is not None:
            episodes.append(self._timing_record())
        return {
            "policy_class": type(self).__name__,
            "remote_contract": deepcopy(self.contract),
            "remote_timing": {"clock": "local_monotonic_ns", "episodes": episodes},
        }

    def close(self):
        self.pending.clear()
        self._finish_episode()
        self.ready = False
        self.closed = True
