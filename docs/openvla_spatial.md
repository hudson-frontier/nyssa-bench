# Adapt OpenVLA and OpenVLA-OFT to LIBERO Spatial

Run one upstream checkout per interpreter. The two projects share the experiments namespace. Install the corresponding LIBERO evaluation dependencies and select a trusted local Spatial checkpoint. Use the official regression head and proprioception projector for OFT.

```python
from nyssa_bench.policies.openvla_spatial import OpenVLASpatial
policy = OpenVLASpatial.native(checkpoint, revision, oft=True, horizon=4)
```

For the original OpenVLA set oft=False and horizon=1. The adapter reuses native resizing, prompt generation and normalization statistics. It does not flip already aligned frames again. The gripper is binarized and inverted once after prediction. Revision is a caller declaration. Verify checkpoint provenance independently.

Use the existing SpatialEngine with 256 pixel RGB images already rotated 180 degrees. Call reset(task, seed) at each episode boundary and act(observation) once per step. Whole episodes only. Record an immutable checkpoint revision and keep model licensing and training overlap in the experiment record. The trace measures client time through decoding, including transport when applicable.

[Upstream revision for openvla/openvla](https://github.com/openvla/openvla/tree/c8f03f48af692657d3060c19588038c7220e9af9) � [Upstream revision for moojink/openvla-oft](https://github.com/moojink/openvla-oft/tree/e4287e94541f459edc4feabc4e181f537cd569a8)

Run `python -m pytest tests/test_openvla_spatial.py` for integration contract tests. These tests do not qualify pretrained model performance.
