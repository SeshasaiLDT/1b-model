# 1B Generalist MoE

Random initialization, 24 layers, 8 experts/layer, top-2 routing, 4096 context, 32768 vocabulary. Target: 190735 optimizer steps × 262144 tokens = 50000035840 tokens, one non-repeating pass. Checkpoint every 500 steps and graceful CTRL+C/SIGTERM.

See [training guide](docs/training.md) for commands and outstanding production gates. This is a single-device reference implementation; GPU throughput and correctness tests must be validated before full training.
