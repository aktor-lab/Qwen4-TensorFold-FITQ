# Benchmark & Planner Receipts

Store only verified receipts here. All DGX Spark runs used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`). RTX 5090 runs used a 450 W power limit (default 600 W). The other RTX cards had no clock or power limit configured. Receipts:

- Planner receipts (`tensorfold-native plan`) verifying VRAM, KV pool, and bitrate targets per card tier
- End-to-end server speed receipts (`code`, `prose`, `structured`, plain + drafted)
- KL / greedy-parity verification records against the full-precision reference

## Active Pin `526fd92a0` Receipts (2026-12-08)

- [RTX PRO 6000 (`sm_120`, 188 SMs, stock `600 W / 3,090 MHz`) qualify (`sm_120` BF16 GDN prefill pipeline)](rtxpro6000-fitq-rc-526fd92a0-qualify-20261208/README.md)

## Previous Pin `34263ee0d` Receipts (2026-12-08)

- [RTX PRO 6000 (`sm_120`, 188 SMs, stock `600 W / 3,090 MHz`) qualify](rtxpro6000-fitq-rc-34263ee0d-qualify-20261208/README.md)
- [DGX Spark GB10 (`sm_121a`, 48 SMs, `2,200 MHz` GPU clock limit) qualify](gb10-fitq-rc-34263ee0d-qualify-20261208/README.md) *(unchanged 48-SM `fn_gdn_chain_tpr_short_kh48_bf16` kernel on `526fd92a0`)*
- [RTX PRO 4500 (`sm_120`, 82 SMs, stock `200 W / 3,090 MHz`) confirm](rtxpro4500-fitq-rc-34263ee0d-confirm-20261208/README.md)
- [RTX 5090 (`sm_120`, 170 SMs, `450 W` power limit) confirm](rtx5090-fitq-rc-34263ee0d-confirm-20261208/README.md)

Unverified probes or runs without independent checks must not be committed here.
