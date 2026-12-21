# Isolate remote inference requests with deadlines and reset acknowledgements

Use a dedicated server implementing this JSON protocol. Stock model clients need a server-side bridge. The server must isolate sessions, acknowledge resets and expire unused state. It must validate and echo session, integer seq, op and contract on each reply with ok=true. Reset carries task_id and seed. Inference carries only selected modalities and returns actions shaped (chunk_size, action_dim) in [-1,1].

```python
from nyssa_bench.policies.remote_episode import RemoteEpisode, endpoint
policy = RemoteEpisode(endpoint("http://127.0.0.1:8000/act"),
    revision=revision, modalities=["state"], action_dim=7, chunk_size=4)
policy.reset(task, seed=7)
action = policy.act(observation)
```

Use HTTPS outside loopback with an authenticated transport appropriate to the deployment. No automatic retries. A failure requires an acknowledged new session. One synchronous caller per instance. The socket timeout applies per blocking operation. The monotonic deadline rejects late replies and expired queued commands before use. Timestamps cover local observation receipt and action emission, not sensor acquisition, network-only latency or physical execution.



Run `python -m pytest tests/test_remote_episode.py` for integration contract tests. These tests do not qualify pretrained model performance.
