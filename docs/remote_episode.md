# Isolate remote inference requests with deadlines and reset acknowledgements

Use a dedicated server implementing this JSON protocol. Stock model clients need a server-side bridge. The server must isolate sessions, acknowledge resets and expire unused state. It must validate and echo session, integer seq, op and contract on each reply with ok=true. Reset carries task_id and seed. Inference carries only selected modalities and returns actions shaped (chunk_size, action_dim) in [-1,1].

```python
from nyssa_bench import PolicyRunner, Suite
from nyssa_bench.policies.remote_episode import RemoteEpisode, endpoint

suite = Suite.load("mujoco_control_v0").filter_tasks(["mujoco_reacher"])
policy = RemoteEpisode(
    endpoint("http://127.0.0.1:8000/act"),
    revision="reacher-fixture-v1",
    modalities=["raw"],
    action_dim=2,
    chunk_size=4,
)
PolicyRunner(policy=policy, engine="mujoco", episodes=2, seed=7,
             out="runs/remote-reacher", capture_replay=False).evaluate(suite)
```

Use HTTPS outside loopback with an authenticated transport appropriate to the deployment. A failed request requires an acknowledged new session. Use one synchronous caller per instance. The socket timeout applies per blocking operation. The monotonic deadline rejects late replies and expired queued commands before use. The adapter checks declared action bounds against the negotiated normalized box whenever the observation supplies an action space. Leave the runner's action horizon at its default of one because the adapter owns its chunk queue. Opaque remote policies support whole-episode evaluation.

`run.yaml` preserves the negotiated contract and successful request timings
for each episode under `policy_metadata`. The timings use the local monotonic
clock and cover observation receipt, request, reply and action emission.
The recorded fields exclude session IDs, endpoint URLs, and request payloads.
Apply the run's evidence retention policy before sharing observations or replays.

Run `python -m pytest tests/test_remote_episode.py` for integration contract
tests. With the MuJoCo extra, the test suite runs the same synthetic policy
locally and through a loopback HTTP server on three matched 20-step Reacher
episodes. It compares observations, actions, rewards and termination at every
step, and checks the saved timing report. This verifies transport parity for
the fixture. Private model endpoints need a separate validation run.
