# Benchmark & Planner Receipts

Store only verified receipts here. All DGX Spark runs used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`). RTX 5090 runs used a 450 W power limit (default 600 W). The other RTX cards had no clock or power limit configured. Receipts:

- Planner receipts (`tensorfold-native plan`) verifying VRAM, KV pool, and bitrate targets per card tier
- End-to-end server speed receipts (`code`, `prose`, `structured`, plain + drafted)
- KL / greedy-parity verification records against the full-precision reference

Unverified probes or runs without independent checks must not be committed here.
