# Map GR00T N1.7 LIBERO Panda server modalities

Start the pinned GR00T N1.7 server on a GPU host using a LIBERO Spatial checkpoint, LIBERO_PANDA tag and --use-sim-policy-wrapper. Do not substitute the LIBERO 10-Long checkpoint. Independently verify the deployment revision and tag. The client validates the server modalities but cannot attest the server weights.

```python
from gr00t.policy.server_client import PolicyClient
from nyssa_bench.policies.groot_spatial import GrootSpatial
policy = GrootSpatial(PolicyClient(host="localhost", strict=False),
                      embodiment="LIBERO_PANDA", revision=revision)
```

This profile accepts single-frame state and video. The upstream client delegates shape checks to the server's simulation wrapper and the adapter. The roll, pitch and yaw keys carry native axis-angle components. The gripper is binarized and inverted once. Use a dedicated server session.

Use the existing SpatialEngine with 256 pixel RGB images already rotated 180 degrees. Call reset(task, seed) at each episode boundary and act(observation) once per step. Whole episodes only. Record an immutable checkpoint revision and keep model licensing and training overlap in the experiment record. The trace measures client time through decoding, including transport when applicable.

[Upstream revision for NVIDIA/Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T/tree/83485ee431d67abd90f3d7032e917df368bef05f)

Run `python -m pytest tests/test_groot_spatial.py` for integration contract tests. These tests do not qualify pretrained model performance.
