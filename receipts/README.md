# Benchmark & Planner Receipts

Store only verified receipts here. Earlier DGX Spark speed runs used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`); the `ce031fa2f` DGX Spark GB10 vision gate ran at `3,003 MHz` unthrottled. RTX 5090 runs used a `450.00 W` power limit (`600 W` default, max SM `3,105 MHz`). The other RTX cards had no clock or power limit configured. Receipts:

- Planner receipts (`tensorfold-native plan`) verifying VRAM, KV pool, and bitrate targets per card tier
- End-to-end server speed receipts (`code`, `prose`, `structured`, plain + drafted)
- KL / greedy-parity verification records against the full-precision reference

## Active Pin `ce031fa2f` Receipts (2026-12-09)

- [Dual-arch Blackwell FITQ `--vision` gate (`sm_120` RTX 5090 `450 W` cap + `sm_121` DGX Spark GB10 `3,003 MHz` unthrottled; single & multi-image HTTP 200, plain & DFlash2, `640/640` `KL=0.0` text parity, `262,144` live auto-window headroom)](blackwell-fitq-vision-ce031fa2f-dualarch-20261209/README.md)

## Previous Pin `526fd92a0` Receipts (2026-12-08)

- [RTX PRO 6000 (`sm_120`, 188 SMs, stock `600 W / 3,090 MHz`) qualify (`sm_120` BF16 GDN prefill pipeline)](rtxpro6000-fitq-rc-526fd92a0-qualify-20261208/README.md)

## Previous Pin `34263ee0d` Receipts (2026-12-08)

- [RTX PRO 6000 (`sm_120`, 188 SMs, stock `600 W / 3,090 MHz`) qualify](rtxpro6000-fitq-rc-34263ee0d-qualify-20261208/README.md)
- [DGX Spark GB10 (`sm_121a`, 48 SMs, `2,200 MHz` GPU clock limit) qualify](gb10-fitq-rc-34263ee0d-qualify-20261208/README.md) *(unchanged 48-SM `fn_gdn_chain_tpr_short_kh48_bf16` kernel on `526fd92a0`)*
- [RTX PRO 4500 (`sm_120`, 82 SMs, stock `200 W / 3,090 MHz`) confirm](rtxpro4500-fitq-rc-34263ee0d-confirm-20261208/README.md)
- [RTX 5090 (`sm_120`, 170 SMs, `450 W` power limit) confirm](rtx5090-fitq-rc-34263ee0d-confirm-20261208/README.md)
- [4-tier Blackwell high-context & multi-user presets (`262,144` FP8 KV, up to `4.19M–4.72M` capacity, `256K -> 1M` audit)](blackwell-fitq-high-context-presets-34263ee0d-20261208/README.md) *(identical KV/VRAM budget on active pin `ce031fa2f`)*

Unverified probes or runs without independent checks must not be committed here.
