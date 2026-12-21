# Exchange versioned trajectories with validated failure ledgers

Transfer the existing EpisodeResult.to_dict representation inside a nyssa-trajectory-v1 JSON envelope.

```python
from nyssa_bench.episode_exchange import dump_episode, load_episode
payload = dump_episode(episode)
restored = load_episode(payload)
```

The reader validates task, index and episode seed against the ledger. Monitor and recovery records use their native decoders. Partial and empty traces are allowed. Use JSON-compatible observations and actions with string mapping keys. The exporter rejects non-string keys before the common serializer can collapse distinct keys into one. Array dtypes, arbitrary Python objects and referenced files are outside the JSON format. This API is separate from NEP publication and simulator state replay.

Run `python -m pytest tests/test_episode_exchange.py` from the repository root.
