# Benchmark & Planner Receipts

Store only verified receipts here. Earlier DGX Spark speed runs used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`); the `ce031fa2f` DGX Spark GB10 vision gate ran at `3,003 MHz` unthrottled. RTX 5090 runs used a `450.00 W` power limit (`600 W` default, max SM `3,105 MHz`). The other RTX cards had no clock or power limit configured. Receipts:

- Planner receipts (`tensorfold-native plan`) verifying VRAM, KV pool, and bitrate targets per card tier
- End-to-end server speed receipts (`code`, `prose`, `structured`, plain + drafted)
- KL / greedy-parity verification records against the full-precision reference

## Active Pin `3accfe344` Receipts (2026-12-12)

- [RTX 4090 (Ada, manual sm_89 build): 3.50 and 4.00 bpw, single-stream AVP-1 receipts and reproduction steps](rtx4090-ada-fitq-3accfe344-20261213/README.md)
- [TensorFold `3accfe344` Windows build fixes, `req_max_proposed` suffix telemetry & WebP DLL discovery (`fn_int4.cu` `BYTE_IDENTICAL` cubins on `sm_120a` & `sm_121a`, `0` `ptxas` spills on `fitq_dplan.cu`, `6/6` Zig host + Windows cross-compile/port tests PASS; Linux-only server decode on RTX 5090 `450 W` power limit (disclosed) with prior `v1.0.2` `4067a980` pack + pinned `DFlash2-FITQ-6.00bpw` `47406efe`: `--parallel 1` `req_max_proposed=127` / `6,284.92 tok/s` copy vs `--parallel 2` `31` / `2,856.15` exact greedy token identity (`token_sha256` match), JPEG+WebP `--vision` HTTP 200, 8/8 4-workload (4 Plain + 4 DFlash2) exact greedy token identity (`token_sha256` match); no Windows speed claim and no speed claim for newer `v1.0.3` `1197886d` pack)](blackwell-fitq-windows-suffix-3accfe344-20261212/README.md)

## Previous Pin `8eb4bb5cd` Receipts (2026-12-12)

- [TensorFold `8eb4bb5cd` dual-arch `plain8_u1` PDL 2-half overlap + `NW=8` + 32-row quarter-block wave-fill qualification (`0` `ptxas` spills / `0 B` stack across `6` entries on both `sm_120a` & `sm_121a`, `8/8` / `1,024/1,024` exact `KL=0.0` in all three setups: stock RTX PRO 6000 96 GB pinned `v1.0.3` `4.00 bpw` `1197886d` + `DFlash2-FITQ-6.00bpw` `47406efe` `c=1/4/8` ABBA, `16,404`/`32,757` long-ctx HTTP 200 & `20/20` `c=4` soak `219.742 tok/s`; prior-pack `4067a980` `sm_120` `plain c=1` `+1.36%..+1.56%` `4/4` non-overlapping; DGX Spark GB10 `2,200 MHz` cap `stock: false` prior pack `4067a980` + prior drafter `d93c0dcd` `plain c=1` `code +2.663%` & `df2_hybrid c=1` neutral/positive)](blackwell-fitq-plain8-u1-pdl-qtr-8eb4bb5cd-20261212/README.md)

## Previous Pin `1b61bf0da` Receipts (2026-12-11)

- [FITQ v1.0.3 4.00 bpw (`1197886d`, HF commit `7502ea330f95`, `39.96 GB`, `17.01 GiB` GPU residency): paired 84-doc Gate-1 KL `0.023415 -> 0.021874` (`-6.58%`, `95.33%` top-1, `63` HC flips), 96-conv `-10.00%` vs prior `4067a980` / `-35.50%` vs NVFP4 `85d2c8607e`, dual-arch `sm_120` stock RTX PRO 4500 & `sm_121` GB10 (`3,003 MHz` unthrottled) exact `KL=0.0` text (`4/4`) + `--vision` HTTP 200 parity](fitq-4p00-1197886d-refresh-20261211/README.md)
- [Controlled 16 GB RTX 5060 Ti cold-vs-warm mapped-PLE verification (64K/128K/256K across 4.00 & 3.00 bpw) & `TF_FLASHNEXT_CHUNK=512` + `TENSORFOLD_MEMORY_RESERVE_GIB=0.75` for `rtx-16gb-quality` on live `1b61bf0da` (`1.72×` faster cold TTFT `7.22 s` 11.3K / `26.30 s` 46.3K, `2,029 MiB` active free VRAM, `KL=0.0`, withdraws prior warm-cache `+15.5%` GB10 prose claim)](rtx5060ti-16gb-fitq-cold-warm-chunk512-20261211/README.md)
- [TensorFold `1b61bf0da` dual-arch `widecopy-127` verification (host-only Zig, `0` `.cu`/`.cuh` diffs, `0` `ptxas` spills / `0 B` stack, exact `KL=0.0` across 4 Blackwell GPUs: DGX Spark GB10 `2,200 MHz` cap `stock: false` verbatim copy `+51.92%` to `977.03 tok/s` / 171.7K `+41.31%` to `788.54 tok/s`; RTX 5090 `450 W` cap `+26.29%`..`+98.0%` copy & 128K decode `+87.2%`; stock RTX PRO 4500 `+40.38%` verbatim copy / `+55.57%` thinking copy; stock RTX PRO 6000 128K copy `+3.13%` E2E & multi-slot guard neutral)](blackwell-fitq-dualarch-widecopy-127-20261211/README.md)

## Previous Pin `c2211054` Receipts (2026-12-10)

- [TensorFold `c2211054` dual-arch release qualification (`sm_120` `qmmf` prefill + strictly opt-in Phase 2 Cold-Expert Offload: stock RTX PRO 4500 32 GB `640/640` `KL=0.0`, `4K +0.92%` / `16K +0.72%` prefill, neutral decode, `6.3K` retrieval & soak PASS, `12/12` offload `KL=0.0` non-regression `24 GB DF2 +1.47%` / `16 GB DF2 +2.23%` / `16 GB plain +0.31%` with Phase 1 async DMA defaults; DGX Spark GB10 `2,200 MHz` cap `stock: false` `640/640` `KL=0.0`, `sm_121` offload refusal `rc=1`, 24-cell ABBA non-regression PASS; `0` `ptxas` spills / `0 B` stack on `sm_120a` & `sm_121a`)](blackwell-fitq-rc-c2211054-qmmf-offload-p2-20261210/README.md)

## Previous Pin `b2e11b03e` Receipts (2026-12-09 – 2026-12-10)

- [16 GB RTX 5060 Ti (PCIe Gen 5 x8, stock clocks) vs DGX Spark GB10 (`2,200 MHz` cap, `stock: false`) on live `b2e11b03e` + FITQ 4.00 bpw (`4067a980`) + DFlash2 (`47406efe`) — historical; see 2026-12-11 errata & controlled cold-vs-warm receipt above](rtx5060ti-16gb-fitq-4p00-offload-vs-gb10-20261210/README.md)
- [TensorFold `b2e11b03e` 4-commit release stack (fused HC prefill + `c=1` confidence-pruned DFlash2 tree verify + GB10 `sm_121` `c>=2` adaptive decode calibration: DGX Spark GB10 `2,200 MHz` cap `stock: false` `640/640` `KL=0.0`, `c=1` `code` `152.01 tok/s` `+8.32%` / `c=1` mean `+5.94%`, `c=4` `+2.71%` 4/4 ABOVE, `c=8` `+1.77%`, `4K` `+9.74%` / `32K` `+12.50%` prefill, `16K` NIAH & `c=8` soak PASS; stock RTX PRO 4500 32 GB `200 W / 3,090 MHz` `640/640` `KL=0.0`, `c=1` `conv +14.13%` / `structured +9.90%`, `c=8` `code 1,049.19 tok/s` `+11.82%`, `4K` `+2.39%` / `16K` `+2.31%` prefill, `16K` NIAH & `c=8` soak `32/32` PASS, Phase 1 Offload+DFlash2 `320/320` `KL=0.0` `-6,795 MiB` VRAM, `--vision` HTTP 200; `0` new `ptxas` spills, `17/17` Zig tests)](blackwell-fitq-rc-b2e11b03e-tree-hc-adaptive-20261209/README.md)

## Previous Pin `79c3dcb57` Receipts (2026-12-09)

- [TensorFold `79c3dcb57` combined 6-commit release stack (`fn_attn_fused8` dual-arch prefill `+11.14%` 4K / `+8.95%` 16K on stock RTX PRO 4500 32 GB & `+4.39%` 4K / `+4.28%` 16K on GB10 `2,200 MHz` cap `stock: false`; Phase 1 `sm_120` Cold-Expert Offload + DFlash2 `320/320` exact `KL=0.0` `-6,959 MiB` VRAM, `sm_121` offload refusal `48/48` PASS; opt-in Tier-2 B2 GDN `fp8_scaled + FP32_MASK=32767` strictly OFF by default; `--vision` HTTP 200; 32 GB host-RAM floor audit)](blackwell-fitq-rc-79c3dcb57-offload-fused8-fp8s-20261209/README.md)
- [16 GB RTX 5060 Ti FITQ 3.00 bpw (`df298e22`) + Phase 1 Cold-Expert Offload + DFlash2 (`47406efe`) 64K / 128K / 256K verification (`191.47 / 175.61 / 168.10 tok/s` code, `256K` NIAH PASS `252,888` tok, exact `KL=0.0`, `>= 32 GB` system RAM + `TF_FLASHNEXT_PLE_HOLD=mapped`)](rtx5060ti-16gb-fitq-3p00-offload-dflash2-20261209/README.md)

## Previous Pin `cabb6ad1e` Receipts (2026-12-09)

- [FITQ 6.00 bpw high-bit floor refresh (`ab93977e`, HF commit `231c96d0`: paired 48-doc KL `0.015959` `-6.28%` vs `7f11e5a3`, `3 -> 1` HC flips, `0` `t2..t3p5` experts, MTP `packed4`, `--vision omit`; dual-arch live serve + DFlash2 exact parity `sm_120` 96 GB `381.70 tok/s` & `sm_121` GB10 `135.67 tok/s`) & 32 GB desktop auto-window preset verification (`rtx-32gb` `auto x 1`, `6.14 GiB` headroom, `KL=0`)](fitq-6p00-ab93977e-refresh-20261209/README.md)
- [DGX Spark GB10 (`sm_121`, `2,200 MHz` GPU clock limit `nvidia-smi -lgc 0,2200`, `stock: false`) `TF_DFLASH2_SUFFIX=1` matcher tuning verification (`0/2,024` greedy mismatches × `7` arms `KL=0.0`, `0%` OFF-path overhead, `+20.43%` `structured_json_repeat` `635.50 tok/s`, `+13.18%` `structured`, `+15.57%` `code_edit_rename` `556.20 tok/s`, `+1.18%` `cold_conv` recovery vs old ON)](gb10-fitq-suffix-tune-cabb6ad1e-20261209/README.md)

## Previous Pin `ce031fa2f` Receipts (2026-12-09)

- [Dual-arch Blackwell FITQ `--vision` gate (`sm_120` RTX 5090 `450 W` cap + `sm_121` DGX Spark GB10 `3,003 MHz` unthrottled; single & multi-image HTTP 200, plain & DFlash2, `640/640` `KL=0.0` text parity, `262,144` live auto-window headroom)](blackwell-fitq-vision-ce031fa2f-dualarch-20261209/README.md)

## Previous Pin `526fd92a0` Receipts (2026-12-08)

- [RTX PRO 6000 (`sm_120`, 188 SMs, stock `600 W / 3,090 MHz`) qualify (`sm_120` BF16 GDN prefill pipeline)](rtxpro6000-fitq-rc-526fd92a0-qualify-20261208/README.md)

## Previous Pin `34263ee0d` Receipts (2026-12-08)

- [RTX PRO 6000 (`sm_120`, 188 SMs, stock `600 W / 3,090 MHz`) qualify](rtxpro6000-fitq-rc-34263ee0d-qualify-20261208/README.md)
- [DGX Spark GB10 (`sm_121a`, 48 SMs, `2,200 MHz` GPU clock limit) qualify](gb10-fitq-rc-34263ee0d-qualify-20261208/README.md) *(unchanged 48-SM `fn_gdn_chain_tpr_short_kh48_bf16` kernel on `526fd92a0`)*
- [RTX PRO 4500 (`sm_120`, 82 SMs, stock `200 W / 3,090 MHz`) confirm](rtxpro4500-fitq-rc-34263ee0d-confirm-20261208/README.md)
- [RTX 5090 (`sm_120`, 170 SMs, `450 W` power limit) confirm](rtx5090-fitq-rc-34263ee0d-confirm-20261208/README.md)
- [4-tier Blackwell high-context & multi-user presets (`262,144` FP8 KV, up to `4.19M–4.72M` capacity, `256K -> 1M` audit)](blackwell-fitq-high-context-presets-34263ee0d-20261208/README.md) *(identical KV/VRAM budget on active pin `3accfe344`)*

Unverified probes or runs without independent checks must not be committed here.
