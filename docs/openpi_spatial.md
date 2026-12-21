# Connect OpenPI pi0 and pi0.5 clients to Spatial observations

Run the pinned OpenPI server with the LIBERO weights and matching normalization assets. Configure the server metadata to include config and revision. Servers missing these fields are rejected. Use an isolated client per episode stream. The stock client reset is a no-op, so this adapter assumes a stateless server.

```python
from openpi_client.websocket_client_policy import WebsocketClientPolicy
from nyssa_bench.policies.openpi_spatial import OpenPISpatial
policy = OpenPISpatial(WebsocketClientPolicy(host="localhost", port=8000),
                       config="pi05_libero", revision=revision)
```

Use pi0_libero for the original model. Both receive padded 224 pixel views and an eight-value proprioceptive vector. The first five commands execute without a second gripper conversion.

Use SpatialEngine with 256-pixel RGB images already rotated 180 degrees. Call `reset(task, seed)` at each episode boundary and pass one observation per step, beginning at tick zero. Stale observations cannot consume queued commands. Record the checkpoint revision, model license, and training overlap. The trace measures client inference time including transport and decoding.

[Upstream revision for Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479)

Run `python -m pytest tests/test_openpi_spatial.py` for integration contract tests. These tests do not qualify pretrained model performance.
