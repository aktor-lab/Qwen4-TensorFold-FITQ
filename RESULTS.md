# Qwen4-35B-A3B FITQ on TensorFold — Results

**Collaborators:** **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**, equal co-authors.

Public engine pin: [`aktor-lab/TensorFold`](https://github.com/aktor-lab/TensorFold/tree/qwen4-fitq) `qwen4-fitq` @ [`3accfe344`](https://github.com/aktor-lab/TensorFold/commit/3accfe344afd72063d806594301e9d293e14a0a8) ([`ENGINE_PIN.json`](ENGINE_PIN.json)). `3accfe344` lands 3 commits atop previous pin `8eb4bb5cd` (`b7826e404`: `__restrict__` qualifier match on 21 `fn_int4.cu` instantiations with `BYTE_IDENTICAL` cubins on `sm_120a`/`sm_121a`; `e08353d02`: portable single-rank Windows Zig 0.17 `sys` APIs + `req_max_proposed` in `TF_DFLASH2_SUFFIX_LOG=1`; `3accfe344`: WebP decoder DLL discovery + `docs/WINDOWS.md`; `0` `ptxas` spills on `fitq_dplan.cu`; `6/6` Zig host + Windows cross-compile/port tests PASS; Linux-only server-decode verification on RTX 5090 `450 W` power limit (disclosed) with prior `v1.0.2` `4067a980` pack + pinned DFlash2 `47406efe`, no Windows speed claim and no speed claim for newer `v1.0.3` `1197886d` pack) ([release receipt](receipts/blackwell-fitq-windows-suffix-3accfe344-20261212/README.md)). Previous pin `8eb4bb5cd` lands atop previous pin `1b61bf0da` (`fitq_dec.cu`, `fitq_t8_u1.cuh`, `fitq_rf.zig`; `0` `ptxas` spills / `0 B` stack across `6` kernel entries on both `sm_120a` and `sm_121a`): enables PDL 2-half overlap, `NW=8`, and zero-atomic 32-row quarter-block wave-fill (`tf_fitq_dec_plain8_u1_qtr`) on `plain8_u1` — verified `8/8` (`1,024/1,024` tokens) exact `KL=0.0` across stock RTX PRO 6000 96 GB (`sm_120`, pinned `v1.0.3` `4.00 bpw` `1197886d` + `DFlash2-FITQ-6.00bpw` `47406efe` `c=1/4/8` ABBA, `16,404`/`32,757` long-ctx HTTP 200, `20/20` `c=4` soak `219.742 tok/s`; plus prior-pack `4067a980` `plain c=1` `+1.36%..+1.56%` `4/4` non-overlapping) and DGX Spark GB10 (`sm_121`, `2,200 MHz` operating SM clock cap disclosed, `stock: false`, prior pack `4067a980` + prior drafter `d93c0dcd`: `plain c=1` `code +2.663%`, `df2_hybrid c=1` neutral/positive) ([release receipt](receipts/blackwell-fitq-plain8-u1-pdl-qtr-8eb4bb5cd-20261212/README.md)). Previous pin `1b61bf0da` (byte-identical git tree `1c6818d2d375b2882f7fe44100a86b63f0ed6aa6` to the measured candidate) lands atop previous pin `c2211054` as a host-only Zig change (`0` `.cu`/`.cuh` diffs, `0` `ptxas` spills / `0 B` stack on both `sm_120a` and `sm_121a`): unified dual-arch `widecopy-127` widens lone-stream suffix copy windows up to `127` drafted tokens (`128` rows) on `sm_120 >= 80 SMs` single-slot and `sm_121` DGX Spark 16-slot via a lazy shared `Wide` buffer (`~0.25 GiB`), guarded by `full_copy_streak >= 1`, `{31, 63, 127}` buckets, and `observeTime` guard — verified `0` parity mismatches (`KL=0.0`) across DGX Spark GB10 (`+51.92%` verbatim copy to `977.03 tok/s`, `+41.31%` 171.7K copy to `788.54 tok/s`), RTX 5090 (`+26.29%`..`+98.0%` copy, 128K decode `+87.2%`), RTX PRO 4500 (`+40.38%` verbatim copy, `+55.57%` thinking copy), and RTX PRO 6000 (128K copy `+3.13%` E2E & multi-slot guard neutral) ([release receipt](receipts/blackwell-fitq-dualarch-widecopy-127-20261211/README.md)). Previous pin `c2211054` lands atop previous pin `b2e11b03e`: `sm_120` `qmmf` prefill acceleration (`4K +0.92%` / `16K +0.72%`, `M<=64` decode untouched) and strictly opt-in Phase 2 Cold-Expert Offload (`TF_FITQ_EXPERT_DPLAN=false`, `TF_FITQ_OFFLOAD_RATE_GUARD=false` by default; prior art `ashhart/TensorFold` `#1445`/`#1446`), preserving Phase 1 async DMA defaults with `12/12` per-workload `KL=0.0` non-regression across all three offload tiers (`24 GB DF2 +1.47%`, `16 GB DF2 +2.23%`, `16 GB plain +0.31%`), `640/640` `KL=0.0` dual-arch parity, clean `sm_121` offload refusal (`rc=1`), 24-cell `sm_121` ABBA non-regression PASS (`sm_121` path unchanged; headline GB10 speeds stay verified `b2e11b03e` numbers), and `0` `ptxas` spills / `0 B` stack on both `sm_120a` and `sm_121a` ([release receipt](receipts/blackwell-fitq-rc-c2211054-qmmf-offload-p2-20261210/README.md)). Previous pin `b2e11b03e` landed 4 commits atop previous pin `79c3dcb57`: fused plain8 `hc_up` + `hc_dense_mix_d2048` and exact-MMA N=4 inject tail prefill (`+9.74%` 4K / `+12.50%` 32K on DGX Spark GB10 `2,200 MHz` cap `stock: false`; `+2.39%` 4K / `+2.31%` 16K on stock RTX PRO 4500 32 GB), `c=1` confidence-pruned DFlash2 tree verify enabled on `sm_121` (`152.01 tok/s` `code` `+8.32%` / `+5.94%` `c=1` mean on GB10), and pure-Zig `sm_121`-gated `c>=2` adaptive decode calibration (`+2.71%` `c=4` 4/4 ABOVE, `+1.77%` `c=8`), with `640/640` `KL=0.0` parity on both arches, `17/17` Zig tests, `0` new `ptxas` spills, Phase 1 Offload+DFlash2 `320/320` `KL=0.0` (`-6,795 MiB` VRAM), and `--vision` HTTP 200 ([release receipt](receipts/blackwell-fitq-rc-b2e11b03e-tree-hc-adaptive-20261209/README.md)). Previous pin `79c3dcb57` landed 6 commits atop previous pin `cabb6ad1`: dual-arch `fn_attn_fused8` prefill (`+11.14%` 4K / `+8.95%` 16K on stock RTX PRO 4500 32 GB; `+4.39%` 4K / `+4.28%` 16K on DGX Spark GB10 `2,200 MHz` cap `stock: false`), Phase 1 `sm_120` Cold-Expert Offload (16 GB RTX 5060 Ti `64K` `191.5 tok/s` / `128K` `175.6 tok/s` / `256K` `168.1 tok/s` code with DFlash2, `256K` NIAH PASS, exact `KL=0.0`, `>= 32 GB` system RAM floor; `sm_121` offload refusal `48/48` PASS), and opt-in Tier-2 B2 GDN `fp8_scaled + FP32_MASK=32767` (strictly OFF by default; `1.56×` smaller state, B2 KL PASS 4/4) ([release receipt](receipts/blackwell-fitq-rc-79c3dcb57-offload-fused8-fp8s-20261209/README.md), [16 GB receipt](receipts/rtx5060ti-16gb-fitq-3p00-offload-dflash2-20261209/README.md)). Previous pin `ce031fa2` adds native FITQ `--vision` support (`sm_120` + `sm_121`, parameterized `hidden = 2048` vision/media/auto-window path and early FITQ header vision-tower probe) atop `526fd92a`, verified on RTX 5090 (`sm_120`, `450.00 W` cap vs `600 W` default, max SM `3,105 MHz`) and DGX Spark GB10 (`sm_121`, `3,003 MHz` unthrottled; earlier GB10 speed receipts used a `2,200 MHz` clock limit) with single & multi-image HTTP 200 (plain & DFlash2 byte-identical, `1.72x`–`1.98x` faster), `640/640` `KL=0.0` text parity, `262,144` live auto-window headroom, `68/68` + `18/18` host unit tests PASS, and `0` spills / `0 B` stack across `sm_120a` and `sm_121a` ([receipt](receipts/blackwell-fitq-vision-ce031fa2f-dualarch-20261209/README.md)). Previous pin `526fd92a` generalizes the BF16 GDN prefill pipeline (`fn_gdn_chain_tpr_short_kh_bf16`) to `sm_120 >= 64 SMs` atop `34263ee0`, release-qualified on RTX PRO 6000 (`sm_120`, 188 SMs, stock `600 W / 3,090 MHz`) with `+14.29%` 4K prefill (`26,230.1 tok/s`, `-12.50%` TTFT), `+11.41%` 32K prefill (`24,730.3 tok/s`, `-10.24%` TTFT), `-10.6%` `128K` retrieval wall (`5.27 s`, `6/6` exact), `512/512` `c=64` soak (`1,115.28 tok/s`), `640/640` exact parity (`KL=0.0`), `0` graph failures, and `0` spills / `0 B` stack across `16` touched kernels (48-SM DGX Spark `sm_121` stays on the exact unchanged `fn_gdn_chain_tpr_short_kh48_bf16` kernel from `34263ee0`; 82-SM RTX PRO 4500 `sm_120` stock `200 W` was pre-verified on this kernel at `-6.33%` 4K / `-6.30%` 16K TTFT, `640/640` `KL=0`). Previous pin `34263ee0` lands 10 commits atop `0eb16f75` (including external contributions by `@Droptops` PRs #1–#3: k=256 BF16 HCN upmix & `(8192, 256)` QMMF prompt, zero-spin BF16 HC kernels, lossless 2-band DFlash2 drafter LM head; strict `sms > 112` `sm_120` gating for `policy=rowcost, skip_ingest=true, plain_streams=9`; and opt-in default-OFF `TF_DFLASH2_SUFFIX=1` and `TF_FLASHNEXT_GDN_STATE_DTYPE=fp16_scaled`), release-qualified across RTX PRO 6000 (`sm_120`, 188 SMs, stock `600 W / 3,090 MHz`), DGX Spark GB10 (`sm_121a`, 48 SMs, `2,200 MHz` GPU clock limit `nvidia-smi -lgc 0,2200`, not stock clocks), RTX PRO 4500 (`sm_120`, 82 SMs, stock `200 W / 3,090 MHz`), and RTX 5090 (`sm_120`, 170 SMs, `450 W` power limit disclosed, not stock `600 W`) with exact greedy parity (`KL=0.0`), `0` spills / `0 B` stack across `102` kernels on both `sm_120a` and `sm_121`, and `0` graph failures. Previous pin `0eb16f75` was dual-arch release-qualified on RTX PRO 6000 (`sm_120`, stock `600 W / 3,090 MHz`, vs `376c1fd8`) and DGX Spark GB10 (`sm_121a`, `2,200 MHz` GPU clock limit `nvidia-smi -lgc 0,2200`, not stock clocks, vs `ff17165d`) atop `ff17165d`. `ff17165d` was dual-arch release-qualified atop `376c1fd8`. `376c1fd8` stacks B11 (`c=1` HC fusion + MoE `u1` inline rotations + fused `.qwen4_moe` router) on top of `251bf834`. `251bf834` stacks B10 (64-lane `round_streams`/`attn_lanes`/`PleLanes` + `vm10MaxRows=64`, VRAM-fitted multi-stream prefill chunk up to `8192`, DFlash2 default `plain_streams=5`) and B8 (48 KiB `promptCompact direct_w3` prefill on 99 KiB Blackwell GPUs) on top of `b17dea4a`. `b17dea4a` stacks B5 batched GDN 64-lane `LanesP` staging (`b9b3ce2b`) and B6 `qmmf` `sm_120` narrow8/half32 retiling, grouped shared gate+up, and side-stream HC inject overlap (`b17dea4a`) on top of `0892d1ae`. `0892d1ae` is the `qwen4-fitq` branch head `eac0408d` plus two commits, `15cae87e` and `0892d1ae`, the QSA parity fix. The earlier pin `76055ac6` is `dd2cfe0a` plus a loader change that lets a pack load without the optional `fitq_stats.json`, with greedy output identical to `dd2cfe0a`. `dd2cfe0a` is `e8d655b38` plus DFlash2 verify-graph buckets, with 192/192 parity requests (15,360 greedy IDs) reproduced against its parent.

Verified server receipts only. Earlier DGX Spark speed runs used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`); the `ce031fa2f` GB10 vision gate ran at `3,003 MHz` unthrottled. RTX 5090 runs used a `450.00 W` power limit (`600 W` default, max SM `3,105 MHz`). The other RTX cards had no clock or power limit configured. Each row links to its full receipt with raw files.

## Release gate on active pin `3accfe344` (Windows build fixes, `req_max_proposed` suffix telemetry & WebP DLL discovery, Linux-verified exact greedy token identity)

| Hardware | Weights | Gate Result | Power / Clocks | Receipt |
|---|---|---|---|---|
| RTX 5090 (`sm_120`, 32 GB, 170 SMs) | Prior `v1.0.2` `4.00 bpw` (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) + `TF_DFLASH2_SUFFIX=1` | `fn_int4.cu` `BYTE_IDENTICAL` cubins (`sm_120a` & `sm_121a`), `0` `ptxas` spills (`fitq_dplan.cu`), `6/6` Zig host + Windows cross-compile/port tests PASS, `--parallel 1` `req_max_proposed=127` (`6,284.92 tok/s` copy) vs `--parallel 2` `31` (`2,856.15 tok/s` copy) exact greedy token identity (`token_sha256` match), JPEG+WebP `--vision` HTTP 200, 8/8 4-workload (4 Plain + 4 DFlash2: `prose`/`code`/`conv`/`structured`) exact greedy token identity (`token_sha256` match) (Linux-only server decode; no Windows speed claim; no speed claim for newer `v1.0.3` `1197886d` pack) | `450 W` power limit (disclosed) (`110` samples, peak `26.06 GiB`, `328.56 W`, `48.0 °C`) | [receipt](receipts/blackwell-fitq-windows-suffix-3accfe344-20261212/README.md) |

## Release gate on previous pin `8eb4bb5cd` (preserved in `3accfe344`, `plain8_u1` PDL 2-half overlap + `NW=8` + 32-row quarter-block wave-fill, `KL=0.0`)

| GPU | Pack + drafter | Gate result | Clocks / power | Receipt |
| --- | --- | --- | --- | --- |
| RTX PRO 6000 (`sm_120`, 96 GB, 188 SMs) | **Pinned `FITQ v1.0.3 4.00 bpw` (`1197886d…`)** + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) + `TF_DFLASH2_SUFFIX=1` | `8/8` (`1,024/1,024` tok) exact `KL=0.0`, `c=1/4/8` ABBA non-regressing (`prose`/`code`/`conv` per-workload), `16,404` & `32,757` long-context HTTP 200, `20/20` `c=4` soak (`219.742 tok/s`), `6` `ptxas` entries `0` spills / `0 B` stack | stock `600.00 W / 3,090 MHz` | [receipt](receipts/blackwell-fitq-plain8-u1-pdl-qtr-8eb4bb5cd-20261212/README.md) |
| RTX PRO 6000 (`sm_120`, 96 GB, 188 SMs) | Prior `4.00 bpw` (`4067a980…`) + external BF16 `RadixArk/Qwen4-35B-A3B-Dflash2` + `TF_DFLASH2_SUFFIX=1` | `8/8` (`1,024/1,024` tok) exact `KL=0.0`, `plain c=1` **`+1.36%..+1.56%`** (`4/4` non-overlapping: `prose 229.32`, `code 229.47`, `conv 229.53`, `structured 229.04 tok/s`), `df2_hybrid c=1` neutral/positive | stock `600.0 W / 3,090 MHz` | [receipt](receipts/blackwell-fitq-plain8-u1-pdl-qtr-8eb4bb5cd-20261212/README.md) |
| DGX Spark GB10 (`sm_121`, 121 GiB, 48 SMs) | Prior `4.00 bpw` (`4067a980…`) + prior `6.00 bpw` drafter (`d93c0dcd…`) + `TF_DFLASH2_SUFFIX=1` | `8/8` (`1,024/1,024` tok) exact `KL=0.0`, `plain c=1` `code` **`+2.663%`** (`64.878 tok/s`, non-overlapping), `df2_hybrid c=1` neutral/positive (`prose 119.50`, `code 145.40`, `conv 107.53`, `structured 107.39 tok/s`), `6` `ptxas` entries `0` spills / `0 B` stack | `2,200 MHz` operating SM clock cap disclosed (`stock: false`) | [receipt](receipts/blackwell-fitq-plain8-u1-pdl-qtr-8eb4bb5cd-20261212/README.md) |

## Release gate on previous pin `1b61bf0da` (preserved in `8eb4bb5cd`, dual-arch `widecopy-127`, host-only Zig, `KL=0.0`)

| GPU | Pack + drafter | Gate result | Clocks / power | Receipt |
| --- | --- | --- | --- | --- |
| RTX PRO 4500 (`sm_120`, 32 GB) & DGX Spark GB10 (`sm_121`, 121 GiB) | **4.00 bpw v1.0.3 (`1197886d…`, `weights_sha256` `c051d7cb…`, HF `7502ea330f95`, `39.96 GB`, `17.01 GiB` GPU)** + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) + `TF_DFLASH2_SUFFIX=1` | Paired 84-doc Gate-1 KL `0.023415 -> 0.021874` (`-6.58%`, `95.33%` top-1, `63` HC flips), 96-conv `-10.00%` vs prior `4067a980` / `-35.50%` vs NVFP4 `85d2c8607e`; Gate 2 `13/13` `meta.source_files` & `212/212` `tf-fitq-admit` PASS; Gate 1 `4/4` exact `KL=0.0` text parity + `--vision` HTTP 200 byte-identical across plain/DFlash2 and cross-arch *(earlier `4.00 bpw` speed rows below were measured on prior pack `4067a980`)* | stock `200 W / 3,090 MHz` (`sm_120`) / `3,003 MHz` unthrottled (`sm_121`) | [receipt](receipts/fitq-4p00-1197886d-refresh-20261211/README.md) |
| DGX Spark GB10 (`sm_121`, 48 SMs, 16 slots) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) + `TF_DFLASH2_SUFFIX=1` | `0/8` exact `KL=0.0`, `verbatim_copy_code` **`+51.92%`** (`977.03 tok/s`), `copy_112k` (171.7K) **`+41.31%`** (`788.54 tok/s`), `thinking_copy` **`+16.77%`**, `light_edit` **`+16.13%`**, prose/code/conv `-0.29%` & `c=4` `-0.13%` neutral, `0` `ptxas` spills | `2,200 MHz` GPU clock limit disclosed (`stock: false`) | [receipt](receipts/blackwell-fitq-dualarch-widecopy-127-20261211/README.md) |
| RTX 5090 (`sm_120`, 32 GB, 170 SMs) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) + `TF_DFLASH2_SUFFIX=1` | `0/15` ABBA & `0/40` 3-way exact `KL=0.0`, ABBA `verbatim_copy_code` **`+26.29%`** (`2,575.66`), `thinking_verbatim_copy` **`+27.62%`**, 3-way decode `fcopy` **`+91.8%`** (`5,747.3`) / `hcopy` **`+98.0%`** (`6,038.9`) / 128K `hcopy` **`+87.2%`** decode (`+9.2%` E2E), `0` `ptxas` spills | `450.00 W` power limit disclosed (`600 W` default) | [receipt](receipts/blackwell-fitq-dualarch-widecopy-127-20261211/README.md) |
| RTX PRO 4500 (`sm_120`, 32 GB, 82 SMs) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) + `TF_DFLASH2_SUFFIX=1` | `0/15` exact `KL=0.0`, `verbatim_copy_code` **`+40.38%`** (`1,931.34`), `light_edit` **`+21.02%`**, `thinking_short_copy` **`+46.48%`** (`1,895.03`), `thinking_verbatim_copy` **`+55.57%`** (`2,586.73`), `0` `ptxas` spills | stock `200 W / 3,090 MHz` | [receipt](receipts/blackwell-fitq-dualarch-widecopy-127-20261211/README.md) |
| RTX PRO 6000 (`sm_120`, 96 GB, 188 SMs) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) + `TF_DFLASH2_SUFFIX=1` | `0/15` exact `KL=0.0`, `copy_128k` (`slots=1`) **`+3.13%`** E2E (`270.87`), multi-slot guard (`slots=4/8`) neutral (`structured` `+13.79%`), `0` `ptxas` spills | stock `600 W / 3,090 MHz` | [receipt](receipts/blackwell-fitq-dualarch-widecopy-127-20261211/README.md) |
| RTX 5060 Ti (`sm_120`, 16 GB, PCIe Gen 5 x8, `31.16 GiB` RAM) | 4.00 bpw (`4067a980…`) & 3.00 bpw (`df298e22…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) + Phase 1 Offload | Controlled `POSIX_FADV_DONTNEED` cold / warm mapped-PLE: `rtx-16gb-quality` (4.00 bpw 128K `L=128`, **`CHUNK=512` + `0.75 GiB` res**) **`1.72×`** faster cold TTFT (`7.22 s` 11.3K / `26.30 s` 46.3K), **`116.35` / `84.02`** cold (`145.94` / `98.45` warm) tok/s, `2,029 MiB` active free VRAM, `MemAvailable >= 2.13 GiB`, `4/4` `KL=0.0`; `rtx-16gb` (3.00 bpw 128K `L=160`) **`170.19` / `135.13`** cold (`199.04` / `142.65` warm) tok/s, `64K` `157.13`/`125.72` cold (`221.49`/`152.41` warm), `256K` `136.30`/`107.23` cold (`160.42`/`120.05` warm), `100%` `KL=0.0` | stock clocks (`stock: true`) | [receipt](receipts/rtx5060ti-16gb-fitq-cold-warm-chunk512-20261211/README.md) |

## Release gate on previous pin `c2211054` (preserved in `1b61bf0da`, `sm_120` `qmmf` prefill + strictly opt-in Phase 2 Cold-Expert Offload)

| GPU | Pack + drafter | Gate result | Clocks / power | Receipt |
| --- | --- | --- | --- | --- |
| RTX PRO 4500 (`sm_120`, 32 GB, 82 SMs) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) + `TF_DFLASH2_SUFFIX=1` | Full-VRAM `640/640` exact `KL=0.0`, `4K` `+0.92%` / `16K` `+0.72%` prefill, neutral/non-regressing decode (`M<=64` untouched), `6.3K` retrieval & soak PASS; Offload (`TF_FITQ_EXPERT_DPLAN=false`, `TF_FITQ_OFFLOAD_RATE_GUARD=false`) `12/12` `KL=0.0` non-regression (`24 GB DF2 +1.47%`, `16 GB DF2 +2.23%`, `16 GB plain +0.31%`), `0` `ptxas` spills | stock clocks | [receipt](receipts/blackwell-fitq-rc-c2211054-qmmf-offload-p2-20261210/README.md) |
| DGX Spark GB10 (`sm_121`, 48 SMs) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) + `TF_DFLASH2_SUFFIX=1` | `640/640` exact `KL=0.0`, `TF_FITQ_EXPERT_OFFLOAD=1` cleanly refused (`rc=1`, `sm_120`-only gate), 24-cell cold paired ABBA non-regression PASS (mean `-0.34%` decode / `+3.71%` prefill; `sm_121` path unchanged; headline GB10 speeds stay verified `b2e11b03e` numbers), `0` `ptxas` spills | `2,200 MHz` GPU clock limit disclosed (`stock: false`) | [receipt](receipts/blackwell-fitq-rc-c2211054-qmmf-offload-p2-20261210/README.md) |

## Release gate on previous pin `b2e11b03e` (preserved in `c2211054`, fused HC prefill, `c=1` confidence-pruned DFlash2 tree verify, GB10 `sm_121` `c>=2` adaptive calibration)

| GPU | Pack + drafter | Gate result | Clocks / power | Receipt |
| --- | --- | --- | --- | --- |
| DGX Spark GB10 (`sm_121`, 48 SMs) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) + `TF_DFLASH2_SUFFIX=1` | `640/640` exact `KL=0.0`, `c=1` **`152.01` `code` (`+8.32%`) / `105.75` `prose` (`+9.08%`) / `101.95` `conv` (`+10.83%`) / `166.33` `structured` (`-0.57%`)** (mean `+5.94%`, 3/4 ABOVE), `c=4` **`+2.71%`** (4/4 ABOVE), `c=8` **`+1.77%`**, `4K` **`+9.74%`** (`4,566.2 tok/s`) & `32K` **`+12.50%`** (`5,802.5 tok/s`) prefill, `16K` NIAH PASS, `16/16` `c=8` soak PASS, `17/17` Zig tests, `0` new spills | `2,200 MHz` GPU clock limit disclosed (`stock: false`) | [receipt](receipts/blackwell-fitq-rc-b2e11b03e-tree-hc-adaptive-20261209/README.md) |
| RTX PRO 4500 (`sm_120`, 32 GB, 82 SMs) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) + `TF_DFLASH2_SUFFIX=1` | `640/640` exact `KL=0.0`, `c=1` `conv +14.13%` / `structured +9.90%`, `c=4` `conv +14.76%`, `c=8` `prose +9.27%` / **`code 1,049.19 tok/s` (`+11.82%`)** / `structured +8.01%`, `4K` `+2.39%` (`12,575.3 tok/s`) & `16K` `+2.31%` (`12,721.3 tok/s`) prefill, `16K` NIAH PASS (`17,091` tok), `32/32` `c=8` soak, Phase 1 Offload+DFlash2 `320/320` `KL=0.0` (`-6,795 MiB` VRAM, `85.12%` hit), `--vision` HTTP 200 in `0.351 s`, `0` new spills | stock `200.0 W / 3,090 MHz` | [receipt](receipts/blackwell-fitq-rc-b2e11b03e-tree-hc-adaptive-20261209/README.md) |
| RTX 5060 Ti (`sm_120`, 16 GB, PCIe Gen 5 x8, 32 GB RAM) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) + Phase 1 Offload (`rtx-16gb-quality`) | Historical 2026-12-10 run (exact cross-arch `KL=0.0`; see 2026-12-11 errata & controlled cold-vs-warm row on `1b61bf0da` above withdrawing the prior warm-cache GB10 prose comparison) | stock clocks (`stock: true`) | [receipt](receipts/rtx5060ti-16gb-fitq-4p00-offload-vs-gb10-20261210/README.md) |

## Release gate on previous pin `79c3dcb57` (dual-arch `fn_attn_fused8` prefill, Phase 1 `sm_120` Cold-Expert Offload + 16 GB 128K/256K DFlash2, opt-in Tier-2 B2 GDN `fp8_scaled`)

| GPU | Pack + drafter | Gate result | Clocks / power | Receipt |
| --- | --- | --- | --- | --- |
| RTX PRO 4500 (`sm_120`, 32 GB) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) | `640/640` default `KL=0.0`, cold ABBA prefill **`+11.14%` 4K** (`11,968.4 tok/s`) & **`+8.95%` 16K** (`11,856.1 tok/s`), `32/32` `c=8` soak, `16K` NIAH PASS (`16,890` tok), opt-in B2 `fp8_scaled + FP32_MASK=32767` PASS (`8/8` `c=8`, `462.81` agg tok/s), Phase 1 Offload+DFlash2 `320/320` exact `KL=0.0` (`-6,959 MiB` VRAM, `84.48%` hit), `--vision` HTTP 200 in `0.753 s`, `0` new spills / `0 B` stack | stock `200.0 W / 3,090 MHz` | [receipt](receipts/blackwell-fitq-rc-79c3dcb57-offload-fused8-fp8s-20261209/README.md) |
| DGX Spark GB10 (`sm_121`, 48 SMs) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) | `640/640` exact `KL=0.0`, **`+4.39%` 4K** (`5,183.95 tok/s`) / **`+4.28%` 16K** (`5,356.93 tok/s`) prefill ABBA, non-regressing DF2 decode, `16K` NIAH PASS, `16/16` `c=8` soak OK, `sm_121` offload refusal `48/48` PASS, `0` new spills / `0 B` stack | `2,200 MHz` GPU clock limit (`nvidia-smi -lgc 0,2200`, `stock: false`) | [receipt](receipts/blackwell-fitq-rc-79c3dcb57-offload-fused8-fp8s-20261209/README.md) |
| RTX 5060 Ti (`sm_120`, 16 GB, `31.16 GiB` RAM) | 3.00 bpw (`df298e22…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) + Phase 1 Offload | `64K` `L=176` **`191.47/130.58 tok/s`** (`2.25×`/`1.51×`, `2,551 MiB` free), `128K` `L=160` **`175.61/122.33 tok/s`** (`1.89×`/`1.27×`, `3,409 MiB` free, default `rtx-16gb`), `256K` `L=128` **`168.10/122.25 tok/s`** (`2.06×`/`1.45×`, `4,969 MiB` free, `256K` NIAH PASS `252,888` tok, `62.05 tok/s` plain), exact `KL=0.0`, `>= 32 GB` RAM floor + `TF_FLASHNEXT_PLE_HOLD=mapped` (cherry-picked verbatim from `542121f63` into `79c3dcb57`) | stock clocks (`stock: true`) | [receipt](receipts/rtx5060ti-16gb-fitq-3p00-offload-dflash2-20261209/README.md) |

### Opt-in Tier-2 B2 GDN state compression (`TF_FLASHNEXT_GDN_STATE_DTYPE=fp8_scaled TF_FLASHNEXT_GDN_STATE_FP32_MASK=32767`)

Strictly **OFF by default** (default remains exact `fp32`, `KL=0.0`). When opted in, cuts 30-layer GDN state by `1.56×` (`61,440 -> 39,360 KiB`), passes strict B2 KL 4/4 on canonical & held-out slices (`prose 0.0191 / 0.0179`), and delivers RTX PRO 6000 `c=32 +6.17%` / `c=64 +9.09%` stream and DGX Spark GB10 (`2,200 MHz` cap, `stock: false`) `c=32 +14.68%` / `c=64 +18.35%` stream ([receipt](receipts/blackwell-fitq-rc-79c3dcb57-offload-fused8-fp8s-20261209/README.md)).

## Release gate on previous pin `cabb6ad1` (host-only `TF_DFLASH2_SUFFIX=1` matcher tuning)

| GPU | Pack + drafter | Gate result | Clocks / power | Receipt |
| --- | --- | --- | --- | --- |
| DGX Spark GB10 (`sm_121`, 48 SMs) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) | `0/2,024` greedy mismatches × `7` arms (`KL=0.0`), Tier-2 exact PASS, `0%` OFF-path overhead (`+0.51%` all), `+20.43%` `structured_json_repeat` (`635.50 tok/s`, `+5.24%` vs `ce031fa2` ON), `+13.18%` `structured`, `+15.57%` `code_edit_rename` (`556.20 tok/s`), `+1.18%` `cold_conv` recovery vs `ce031fa2` ON, `9/9` unit tests PASS, `0` CUDA kernel edits | `2,200 MHz` GPU clock limit (`nvidia-smi -lgc 0,2200`, `stock: false`, max boost `3,003 MHz`) | [receipt](receipts/gb10-fitq-suffix-tune-cabb6ad1e-20261209/README.md) |
| RTX PRO 6000 (`sm_120`, 96 GB) & DGX Spark GB10 (`sm_121`) | **6.00 bpw (`ab93977e…`, HF `231c96d0`)** + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) | Paired 48-doc KL `0.015959` (`-6.28%` vs prior `7f11e5a3`, `95.82%` top-1, `99.92%` top-5, `3 -> 1` HC flips, `0` `t2..t3p5`, MTP `packed4`, `--vision omit`); dual-arch live serve + DFlash2 exact greedy parity: `sm_120` 96 GB `381.70 tok/s`, `sm_121` GB10 `135.67 tok/s` | stock (`sm_120` 96 GB) / GB10 (`sm_121`) | [receipt](receipts/fitq-6p00-ab93977e-refresh-20261209/README.md) |

## Release gate on previous pin `ce031fa2` (FITQ `--vision` dual-arch `sm_120` + `sm_121`, preserved in active pin `c2211054`)

| Card | Tier | Result | Clocks | Receipt |
|---|---|---|---|---|
| RTX 5090 (`sm_120`, 170 SMs) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) + `--vision` | Single & multi-image HTTP 200 (plain `0.593 s` / `0.756 s`, DFlash2 `0.344 s` byte-identical `1.72x` faster), `640/640` exact text parity (`KL=0.0`, plain `225.89` / DFlash2 `462.28 tok/s`), `262,144` live auto-window (`8.13` / `7.68 GiB` free at `--parallel 2`), `0` spills / `0 B` stack | `450.00 W` power limit (`600 W` default, max SM `3,105 MHz`) | [receipt](receipts/blackwell-fitq-vision-ce031fa2f-dualarch-20261209/README.md) |
| DGX Spark GB10 (`sm_121`, 48 SMs) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) + `--vision` | Single & multi-image HTTP 200 (plain `2.338 s` / `2.703 s`, DFlash2 `1.179 s` byte-identical `1.98x` faster), `640/640` exact text parity (`KL=0.0`, plain `61.14` / DFlash2 `138.29 tok/s`), `262,144` live auto-window (`61.49` / `32.17 GiB` free at `--parallel 4`), `0` spills / `0 B` stack | `3,003 MHz` unthrottled (earlier GB10 speed receipts used `2,200 MHz` limit) | [receipt](receipts/blackwell-fitq-vision-ce031fa2f-dualarch-20261209/README.md) |

## RTX PRO 6000 (`sm_120`, 188 SMs, stock `600 W / 3,090 MHz`) · 4.00 bpw · TensorFold `526fd92a` (preserved in active pin `c2211054`; binary `23eb8a91…`), FITQ-6 drafter (`47406efe…`)

Cold nonce-seeded ABBA vs `34263ee0` (`24/24` / `640/640` exact greedy parity `KL=0.0`, `16` touched kernels `0` spills / `0 B` stack), greedy (`T=0`), `--context 8192 --parallel 8 --no-thinking --prompt-cache-gib 0`, 1,024-token prompts, pinned `4.00 bpw` (`4067a980…`) and FITQ-6 DFlash2 drafter (`47406efe…`). Stream decode tok/s (mean of `B1`/`B2` arms). Values are **prose / code / conv / structured**. [Receipt](receipts/rtxpro6000-fitq-rc-526fd92a0-qualify-20261208/README.md).

| Mode | c=1 | c=4 | c=8 |
|---|---|---|---|
| Plain | 233.2 / 233.2 / 233.2 / 233.2 (`-0.03% / -0.04% / -0.03% / +0.13%`) | 742.8 / 726.9 / 748.6 / 759.9 (`+1.09% / -2.64% / +0.09% / +1.25%`) | 1,262.5 / 1,259.5 / 1,277.2 / 1,278.0 (`-0.50% / +1.82% / +0.64% / -1.96%`) |
| FITQ-6 DFlash2 | **307.2** (`+3.63%`, `above`) / **523.0** (`+2.33%`) / **430.7** (`+7.79%`) / **449.0** (`+6.73%`, `above`) | 711.9 (`-0.04%`) / 986.1 (`-1.97%`) / 818.6 (`+0.50%`) / 955.1 (`+2.25%`) (neutral `-0.63%`, `0` below) | 1,134.2 (`-1.19%`) / **1,506.3** (`+3.27%`) / **1,264.1** (`+2.90%`, `above`) / 1,480.2 (`-1.75%`) (`+1.81%`, `0` below) |

- **Prefill TTFT (`c=1 plain`, `4.00` bpw):** `4K` `178.47 -> 156.16 ms` (**`-12.50%`**, `26,230.1 tok/s`, **`+14.29%`**), `32K` `1,476.24 -> 1,325.02 ms` (**`-10.24%`**, `24,730.3 tok/s`, **`+11.41%`**), exact IDs PASS.
- **Retrieval & Soak (`4.00` bpw):** `32K`/`128K` retrieval **`6/6` exact** (`32K` `1.50 -> 1.36 s` [`-9.3%`], `128K` `5.89 -> 5.27 s` [**`-10.6%` wall**]); `c=64` soak **`512/512`** (`1,115.28 tok/s` mean, `0` errors, `0` graph failures).

## Release gate on previous pin `526fd92a`

| Card | Tier | Result | Clocks | Receipt |
|---|---|---|---|---|
| RTX PRO 6000 (`sm_120`, 188 SMs) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) | `24/24` / `640/640` exact (`KL=0`), `4K`/`32K` prefill `26,230.1 (-12.50% TTFT) / 24,730.3 tok/s (-10.24% TTFT)`, `6/6` `32K`/`128K` retrieval exact (`32K` `1.36 s`, `128K` `5.27 s` `-10.6%`), `df2_c1` `prose 307.2 (+3.63% above) / code 523.0 (+2.33%) / conv 430.7 (+7.79%) / structured 449.0 (+6.73% above)`, `df2_c4` neutral (`-0.63%`, `0` below), `df2_c8` `+1.81%` (`0` below), `512/512` `c=64` soak (`1,115.28 tok/s`), `0` graph failures, `16` kernels `0` spills / `0 B` stack | stock `600 W / 3,090 MHz` | [receipt](receipts/rtxpro6000-fitq-rc-526fd92a0-qualify-20261208/README.md) |

*48-SM DGX Spark (`sm_121`) stays on the exact unchanged `fn_gdn_chain_tpr_short_kh48_bf16` kernel from `34263ee0`; 82-SM RTX PRO 4500 (`sm_120`, stock `200 W`) was pre-verified on this kernel (`-6.33%` 4K / `-6.30%` 16K TTFT, `640/640` `KL=0`).*

## RTX PRO 6000 (`sm_120`, 188 SMs, stock `600 W / 3,090 MHz`) · 4.00 bpw · previous pin TensorFold `34263ee0` (binary `11d2c4a3…`), FITQ-6 drafter (`47406efe…`)

Cold nonce-seeded ABBA vs `0eb16f75` (`640/640` + `512/512` exact greedy parity `KL=0.0`, automatic `policy=rowcost, skip_ingest=true, plain_streams=9`), greedy (`T=0`), `--context 8192 --parallel 8 --no-thinking --prompt-cache-gib 0`, 1,024-token prompts, pinned `4.00 bpw` (`4067a980…`) and FITQ-6 DFlash2 drafter (`47406efe…`). Stream decode tok/s (mean of `B1`/`B2` arms). Values are **prose / code / conv / structured**. [Receipt](receipts/rtxpro6000-fitq-rc-34263ee0d-qualify-20261208/README.md).

| Mode | c=1 | c=4 | c=8 |
|---|---|---|---|
| Plain | 233.1 / 233.0 / 233.1 / 233.1 (`+0.15% / +0.05% / +0.08% / +0.20%`) | 741.9 / 743.4 / 744.5 / 745.4 (`-0.12% / -0.04% / -0.84% / -0.22%`) | 1,248.6 / 1,259.7 / 1,279.0 / 1,264.2 (`-1.35% / +0.01% / -0.03% / +0.07%`) |
| FITQ-6 DFlash2 | **302.4** (`+6.01%`) / **544.2** (`+9.16%`) / **407.0** (`+8.46%`) / **441.0** (`+5.12%`) | **723.0** (`+3.98%`) / **1,051.1** (`+12.37%`) / **814.5** (`+1.04%`) / **960.2** (`+6.55%`) | **1,107.5** (`+0.51%`) / **1,535.8** (`+5.46%`) / **1,256.4** (`+1.37%`) / **1,484.8** (`+5.15%`) |

- **Prefill TTFT (`c=1 plain`, `4.00` bpw):** `4K` `183.44 -> 179.89 ms` (**`-1.93%`**, `22,769.9 tok/s`, **`+1.97%`**), `32K` `1,506.77 -> 1,484.80 ms` (**`-1.46%`**, `22,068.9 tok/s`, **`+1.48%`**), exact IDs PASS.
- **Retrieval & Soak (`4.00` bpw):** `32K`/`128K` retrieval **`6/6` exact** (`32K` `1.50 s`, `128K` `5.89 s`); `c=64` soak **`512/512`** (`1,092.18 tok/s` mean, `0` errors, `0` graph failures).

## DGX Spark GB10 (`sm_121a`, 48 SMs, `2,200 MHz` GPU clock limit) · 4.00 bpw · TensorFold `34263ee0` (binary `94b9cb1a…`), FITQ-6 drafter (`47406efe…`)

Cold nonce-seeded ABBA vs `0eb16f75` (`640/640` + `512/512` exact greedy parity `KL=0.0`, `policy=legacy, skip_ingest=false`), greedy (`T=0`), `2,200 MHz` GPU clock limit (`nvidia-smi -lgc 0,2200`, max SM `3,003 MHz`, `stock: false` — not stock clocks), pinned `4.00 bpw` (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`). Stream decode tok/s (mean of `B1`/`B2` arms). Values are **prose / code / conv / structured**. [Receipt](receipts/gb10-fitq-rc-34263ee0d-qualify-20261208/README.md).

| Mode | c=1 | c=8 |
|---|---|---|
| Plain (default MTP) | **58.4** (`+3.50%`) / **59.8** (`+4.67%`) / **58.6** (`+4.54%`) / **63.0** (`+4.68%`) | 174.1 (`-1.26%`) / 167.9 (`+0.69%`) / 170.0 (`-0.30%`) / 180.8 (`+0.45%`) |
| FITQ-6 DFlash2 | **95.5** (`+3.48%`) / **121.2** (`+9.10%`) / **110.4** (`+9.12%`) / **136.7** (`+8.15%`) | **347.5** (`+4.24%`) / **426.9** (`+2.11%`) / 319.7 (`-1.89%` stream, `+0.91%` E2E; final-HEAD confirm `+6.13%` 4/4 above) / **468.1** (`+6.88%`) |

- **4K Prefill TTFT:** `864.16 -> 800.96 ms` (**`-7.31%` TTFT / `+7.89%` throughput**, `exact = true`: `prose -7.89%`, `code -7.03%`, `conv -7.23%`, `structured -8.89%`).
- **Retrieval & Soak:** `4/4` DF2 + `4/4` plain retrieval exact; `48/48` `c=8` soak clean (`0` errors).

## RTX PRO 4500 (`sm_120`, 82 SMs, stock `200 W / 3,090 MHz`) & RTX 5090 (`sm_120`, 170 SMs, `450 W` cap) · 4.00 bpw · TensorFold `34263ee0`

- **RTX PRO 4500 (`sm_120`, 82 SMs, stock `200 W / 3,090 MHz`, `policy=legacy, skip_ingest=false, plain_streams=5`, [Receipt](receipts/rtxpro4500-fitq-rc-34263ee0d-confirm-20261208/README.md)):** `640/640` exact parity (`KL=0`), `0/0` `c=8` graph captures; vs `0eb16f75`: `c=1 8K` (`prose +8.82% / code +10.57% / conv +6.09%`), `c=1 4K` (`prose +9.03% / code +22.30% / conv -6.98%` inside `10.37%` A-drift), `c=4 8K` (`prose -0.61% / code +2.97% / conv +5.02%`), `c=8 4K` (`prose +8.10% / code +7.18% / conv -3.07%` inside `11.37%` A-drift).
- **RTX 5090 (`sm_120`, 170 SMs, `450 W` power limit `nvidia-smi -pl 450`, not stock `600 W`, `policy=rowcost, skip_ingest=true, plain_streams=9`, [Receipt](receipts/rtx5090-fitq-rc-34263ee0d-confirm-20261208/README.md)):** `640/640` exact parity (`KL=0`), `0/24` regressions; vs `0eb16f75`: `c=8 4K` (`prose 606.6 [+0.87%] / code 686.4 [+14.17%] / conv 630.5 [+5.13%] / structured 670.9 [+13.64%]`), `c=8 8K` (`prose 346.2 [-1.06%] / code 374.6 [+6.48%] / conv 362.4 [+2.99%] / structured 367.5 [+5.17%]`), `c=1 8K` (`prose 301.6 [+3.13%] / code 385.9 [+0.41%] / conv 345.6 [+0.84%] / structured 407.9 [+1.11%]`).

## Release gates on previous pin `34263ee0`

| Card | Tier | Result | Clocks | Receipt |
|---|---|---|---|---|
| RTX PRO 6000 (`sm_120`, 188 SMs) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) | `640/640` + `512/512` exact (`KL=0`), `policy=rowcost, skip_ingest=true, plain_streams=9`, `df2_c1` `code 544.2 (+9.16%) / prose 302.4 (+6.01%)`, `df2_c4` `code 1,051.1 (+12.37%)`, `df2_c8` `code 1,535.8 (+5.46%)`, `4K`/`32K` prefill `22,769.9 (-1.93% TTFT) / 22,068.9 tok/s (-1.46% TTFT)`, `6/6` `32K`/`128K` retrieval exact, `512/512` `c=64` soak (`1,092.18 tok/s`), `0` spills / `0 B` stack across `102` kernels | stock `600 W / 3,090 MHz` | [receipt](receipts/rtxpro6000-fitq-rc-34263ee0d-qualify-20261208/README.md) |
| DGX Spark GB10 (`sm_121a`, 48 SMs) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) | `640/640` + `512/512` exact (`KL=0`), `policy=legacy, skip_ingest=false`, `df2_c1` `code 121.2 (+9.10%) / prose 95.5 (+3.48%) / conv 110.4 (+9.12%) / structured 136.7 (+8.15%)`, `df2_c8` `prose 347.5 / code 426.9 / structured 468.1` + final-HEAD `df2_c8__conv +6.13%` (4/4 above), `plain_c1 +4.24%`, `4K` prefill `-7.31%` TTFT (`+7.89%`), `4/4` retrieval exact, `48/48` `c=8` soak clean, `0` spills / `0 B` stack across `102` kernels | `2,200 MHz` GPU clock limit (`nvidia-smi -lgc 0,2200`, not stock clocks) | [receipt](receipts/gb10-fitq-rc-34263ee0d-qualify-20261208/README.md) |
| RTX PRO 4500 (`sm_120`, 82 SMs) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) | `640/640` exact (`KL=0`), `policy=legacy, skip_ingest=false, plain_streams=5`, `0/0` `c=8` graph captures, `c=1 8K +8.49%`, `c=1 4K +8.12%`, `c=4 8K +2.46%`, `c=8 4K +4.07%` | stock `200 W / 3,090 MHz` | [receipt](receipts/rtxpro4500-fitq-rc-34263ee0d-confirm-20261208/README.md) |
| RTX 5090 (`sm_120`, 170 SMs) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) | `640/640` exact (`KL=0`), `0/24` regressions, `c=8 4K` `code +14.17% / conv +5.13% / prose +0.87% / structured +13.64%`, `c=8 8K +2.81%`, `c=1 8K +1.33%` | `450 W` power limit (`nvidia-smi -pl 450`, not stock `600 W`) | [receipt](receipts/rtx5090-fitq-rc-34263ee0d-confirm-20261208/README.md) |

## Optional / Opt-in Flags

- **`TF_DFLASH2_SUFFIX=1` (exact `KL = 0.0`; ON by default in `tools/start.sh` for both serving and `--bench`, explicit `TF_DFLASH2_SUFFIX=0` opt-out for isolated ablations, opt-in `0` in raw `tensorfold-native`):** Serving-only in-RAM hybrid suffix-draft fallback for DFlash2 (`+5.8%` general E2E, higher on copy-paste/code editing, `0%` overhead when OFF).
- **`TF_FLASHNEXT_GDN_STATE_DTYPE=fp16_scaled` (opt-in lossy, strictly OFF by default):** Per-head-row E8M0-scaled FP16 GDN recurrent state (default path stays exact `KL = 0.0`; measured `KL = 0.0145`, `+5.3%..+6.9%` on DGX Spark GB10 at `c=8..64`). Excluded from default tables and the preview banner.

## 4-Tier Blackwell High-Context & Multi-User Capacity (`262,144` FP8 KV)

Measured live on TensorFold `34263ee0` (identical KV/VRAM budget on active pin `c2211054`, `--kv-cache fp8` dynamic per-stream `kv8` window, prefix caching ON; [Receipt](receipts/blackwell-fitq-high-context-presets-34263ee0d-20261208/README.md)):

| Tier / GPU | Pack + drafter | Verified preset / capacity | Headroom & prompt cache | Footprint & retrieval |
|---|---|---|---|---|
| **96 GB** RTX PRO 6000 (`sm_120`, stock `600 W`) | `4.00 bpw` + FITQ-6 DFlash2 | **`262,144 × 16`** (**`4.19M`** KV, default) / `× 18` (**`4.72M`** max clean) | `12.3 GiB` (`p=16`) / `5.0 GiB` (`p=18`) incl. `3.0 GiB` reserve, `8.0 GiB` host prompt cache (`p=4/8` keeps `16.0–26.5 GiB` device prompt cache) | `24,934 MiB` boot (`72,315 MiB` free); `33,030 MiB` post-136K needle (`p=4`); **136K needle PASS in `6.41 s`** |
| **96 GB** RTX PRO 6000 (`sm_120`, stock `600 W`) | `6.00 bpw` + FITQ-6 DFlash2 | **`262,144 × 14`** (**`3.67M`** KV, `rtx-pro-6000-quality`) / `× 16` (**`4.19M`** max clean) | `11.4 GiB` (`p=14`) / `4.1 GiB` (`p=16`) incl. `3.0 GiB` reserve, `8.0 GiB` host prompt cache (`p=4/8` keeps `16.0–22.5 GiB` device prompt cache) | `33,262 MiB` boot (`63,987 MiB` free); `33,912 MiB` active (`p=4`), greedy `2/2` exact |
| **121 GiB** DGX Spark GB10 (`sm_121`, `2,200 MHz` cap disclosed) | `4.00 bpw` + FITQ-6 DFlash2 | **`262,144 × 16`** (**`4.19M`** KV, default, `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9`) | `~18.8 GiB` OS/PLE headroom, `1.2 GiB` host prompt cache (`p=4/8` keeps `16.0–22.6 GiB` device prompt cache) | `51,041 MiB` boot (`73,566 MiB` avail); `59,272 MiB` post-136K needle (`p=4`); **136K needle PASS in `27.95 s`** |
| **121 GiB** DGX Spark GB10 (`sm_121`, `2,200 MHz` cap disclosed) | `5.00 bpw` + FITQ-6 DFlash2 | **`262,144 × 14`** (**`3.67M`** KV, max clean, `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9`) | `~22.0 GiB` OS/PLE headroom, `4.4 GiB` host prompt cache (`p=4` keeps `20.5 GiB` device prompt cache) | `55,325 MiB` boot (`69,283 MiB` avail), greedy sanity PASS |
| **32 GB** Blackwell (`sm_120`, desktop ~`2.98 GiB` compositor) | `4.00 bpw` / `5.00 bpw` + FITQ-6 DFlash2 | **`auto (262,144) × 1`** (`rtx-32gb`, `6.14 GiB` headroom; headless can pass `-- --parallel 2` or explicit `262,144 × 2`) / **`auto (~171K–200K) × 1`** (`rtx-32gb-quality`) | `0.9 GiB` host prompt cache (`0 MiB` device staging); desktop `auto` with `--parallel 2` is refused (`7.14 GiB` left vs `7.30 GiB` needed) | `4.00 bpw` `auto × 1`: `25,085 / 32,623 MiB` (`95.44 tok/s`, `2/2` acc, exact `KL=0`); `5.00 bpw` `auto × 1`: `28,153 MiB` (`87.54 tok/s`, `KL=0`) ([receipt](receipts/fitq-6p00-ab93977e-refresh-20261209/README.md)) |
| **16 GB** Blackwell (`sm_120`, stock clocks) | `3.00 bpw` text-only (`--no-drafts`) | **`16,384 × 1`** (`rtx-16gb`, `TF_FLASHNEXT_CHUNK=128`) | Default `1.0 GiB` reserve, `1.1 GiB` host prompt cache (`--no-drafts` mandatory to skip `+0.86 GiB` MTP) | `14,554 MiB` (`1,297 MiB` free / `16,311 MiB`), greedy `2/2` exact |

## RTX PRO 6000 (`sm_120`, stock `600 W / 3,090 MHz`) · 4.00 bpw · previous pin TensorFold `0eb16f75` (binary `73fadcca…`), FITQ-6 drafter (`47406efe…`)

Cold nonce-seeded ABBA vs `376c1fd8` (`24/24` requests / `640/640` tokens exact greedy parity `KL=0.0`, `23/24` cells strictly `above`, `1/24` `overlap`, `0/24` `below`), greedy (`T=0`), `--context 8192 --parallel 8 --no-thinking --prompt-cache-gib 0`, 1,024-token prompts, pinned `4.00 bpw` (`4067a980…`) and FITQ-6 DFlash2 drafter (`47406efe…`). Stream decode tok/s (mean of `B1`/`B2` arms). Values are **prose / code / conv / structured**. [Receipt](receipts/rtxpro6000-fitq-rc-0eb16f752-qualify-20261208/README.md).

| Mode | c=1 | c=4 | c=8 |
|---|---|---|---|
| Plain | 232.9 / 232.8 / 232.7 / 232.8 (`232.8` primary mean, `+22.48%`) | 744.2 / 748.7 / 749.7 / 748.8 (`747.5` primary mean, `+21.14%`) | 1,136.5 / 1,259.2 / 1,278.4 / 1,262.3 (`1,224.7` primary mean, `+11.32%`) |
| FITQ-6 DFlash2 | 291.6 / **457.5** / 377.1 / 408.5 (`375.4` primary mean, `+45.15%`) | 665.4 / **1,016.7** / 800.4 / 938.8 (`827.5` primary mean, `+24.43%`) | 1,062.9 / **1,445.9** / 1,239.5 / 1,448.9 (`1,249.5` primary mean, `+23.98%`) |

- **Prefill TTFT (`c=1 plain`, `4.00` bpw):** `4K` `205.25 -> 184.57 ms` (**`-10.08%`**, `22,192.0 tok/s`, **`+11.21%`**), `32K` `1,657.74 -> 1,509.49 ms` (**`-8.94%`**, `21,708.0 tok/s`, **`+9.82%`**), exact IDs PASS.
- **Retrieval & Soak (`4.00` bpw):** `32K`/`128K` retrieval **`6/6` exact** (`128K` in `5.96–5.99 s`); `c=64` soak **`512/512`** (`1,114.25 tok/s` mean, `0` errors, `0` graph failures).

## DGX Spark GB10 (`sm_121a`, `2,200 MHz` GPU clock limit) · 4.00 bpw · previous pin TensorFold `0eb16f75` (binary `8e0c57a2…`), FITQ-6 drafter (`47406efe…`)

Cold nonce-seeded ABBA vs `ff17165d` (`24/24` / `640/640` Stage 1 exact parity `KL=0.0`, `20/20` ABBA cells bit-exact with `0/20` below), greedy (`T=0`), `2,200 MHz` GPU clock limit (`nvidia-smi -lgc 0,2200`, max SM `3,003 MHz`, `stock: false` — not stock clocks), pinned `4.00 bpw` (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`). Stream decode tok/s (mean of `B1`/`B2` arms). Values are **prose / code / conv / structured**. [Receipt](receipts/gb10-fitq-rc-0eb16f752-qualify-20261208/README.md).

| Mode | c=1 | c=8 |
|---|---|---|
| Plain (default MTP) | 57.0 / 59.7 / 58.9 / 61.1 (`58.5` primary mean, `+5.82%`) | 171.8 / 180.1 / 169.2 / 177.8 (`173.7` primary mean, `+0.66%`) |
| FITQ-6 DFlash2 | 93.1 / **131.6** / 101.0 / 136.1 (`108.6` primary mean, `+4.35%`) | 335.4 / **357.6** / 331.7 / 454.5 (`341.5` primary mean, `+1.47%`) |

- **4K Prefill TTFT:** `969.08 -> 855.22 ms` (**`-11.75%` TTFT / `+13.31%` throughput**, `4/4` bit-exact).
- **Retrieval & Soak:** `4/4` factual retrieval exact (`df2 == plain`); `48/48` `c=8` soak clean (`0` errors).
- **Runtime preset (`TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9`):** On `0eb16f752` (`4.00 bpw` + `DFlash2-FITQ-6.00bpw`, `2,200 MHz` GPU clock limit `nvidia-smi -lgc 0,2200`, not stock clocks), keeping DFlash2 active through `c=8` at `4K` context delivers **`+23.94%`** primary mean / **`+25.79%`** median (`prose +17.10%` `232.3`, `code +25.09%` `247.9`, `conv +29.70%` `253.7`, `structured +42.43%` `283.2` tok/s; E2E `+10.78%..+25.55%`), `512/512` exact greedy parity (`KL=0`), and `0` `c=1`/`c=4`/`c=16` regressions ([Receipt](receipts/gb10-fitq-df2-plain-streams9-0eb16f752-20261208/README.md)). On `526fd92a` (and `34263ee0`, preserved in active pin `c2211054`), `>112`-SM `sm_120` cards (RTX PRO 6000, RTX 5090) also default to `plain_streams=9` automatically in-engine.

## Release gates on previous pin `0eb16f75`

| Card | Tier | Result | Clocks | Receipt |
|---|---|---|---|---|
| RTX PRO 6000 (`sm_120`) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) | `24/24` / `640/640` tok exact (`KL=0`), `23/24` cold ABBA cells strictly `above` / `1` `overlap` / `0` `below` (`df2_c1` `+45.15%`, `df2_c8` `+23.98%`, `plain_c1` `+22.48%`, `plain_c8` `+11.32%`), `4K`/`32K` TTFT `-10.08% / -8.94%` (`22,192 / 21,708 tok/s`), `6/6` `32K`/`128K` retrieval exact (`128K` in `5.96–5.99 s`), `512/512` `c=64` soak (`1,114.25 tok/s`, `0` errors), `0` new spills across `584` kernel entries | stock `600 W / 3,090 MHz` | [receipt](receipts/rtxpro6000-fitq-rc-0eb16f752-qualify-20261208/README.md) |
| DGX Spark GB10 (`sm_121a`) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) | `24/24` / `640/640` Stage 1 exact (`KL=0`), `20/20` ABBA cells bit-exact / `0/20` below (`plain_c1` `+5.82%`, `df2_c1` `+4.35%`, `df2_c8` `+1.47%`, `plain_c8` `+0.66%`, `4K` prefill `-11.75%` TTFT / `+13.31%`), `4/4` retrieval exact, `48/48` `c=8` soak clean, `0` new spills across `586` kernel entries | `2,200 MHz` GPU clock limit (`nvidia-smi -lgc 0,2200`, not stock clocks) | [receipt](receipts/gb10-fitq-rc-0eb16f752-qualify-20261208/README.md) |
| DGX Spark GB10 (`sm_121a`, `PLAIN_STREAMS=9` preset) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) | `512/512` exact greedy parity (`KL=0`), cold ABBA `c=8` at `4K`: **`+23.94%`** primary mean / **`+25.79%`** median (`prose +17.10%` `232.3`, `code +25.09%` `247.9`, `conv +29.70%` `253.7`, `structured +42.43%` `283.2` tok/s; E2E `+10.78%..+25.55%`), `0` `c=1`/`c=4`/`c=16` regressions, `0` spills across `52` kernels | `2,200 MHz` GPU clock limit (`nvidia-smi -lgc 0,2200`, not stock clocks) | [receipt](receipts/gb10-fitq-df2-plain-streams9-0eb16f752-20261208/README.md) |

## RTX PRO 6000 (`sm_120`, stock `600 W / 3,090 MHz`) · 4.00 bpw · TensorFold `ff17165d` (binary `0004a02c…`, previous pin), FITQ-6 drafter (`47406efe…`)

Cold nonce-seeded ABBA vs `376c1fd8` (`24/24` requests / `640/640` tokens exact greedy parity `KL=0.0`, `24/24` cells strictly `above`), greedy (`T=0`), `--context 8192 --parallel 8 --no-thinking --prompt-cache-gib 0`, 1,024-token prompts, pinned `4.00 bpw` (`4067a980…`) and FITQ-6 DFlash2 drafter (`47406efe…`). Stream decode tok/s (mean of `B1`/`B2` arms). Values are **prose / code / conv / structured**. [Receipt](receipts/rtxpro6000-fitq-rc-ff17165dc-qualify-20261208/README.md).

| Mode | c=1 | c=4 | c=8 |
|---|---|---|---|
| Plain | 220.7 / 220.9 / 221.0 / 220.9 (`220.8` primary mean, `+16.10%`) | 705.4 / 716.3 / 707.3 / 710.5 (`709.7` primary mean, `+14.76%`) | 1,210.1 / 1,215.1 / 1,218.4 / 1,204.5 (`1,214.5` primary mean, `+10.39%`) |
| FITQ-6 DFlash2 | 264.5 / **509.5** / 387.2 / 411.8 (`+40.01%` primary mean) | 651.8 / **1,016.7** / 750.3 / 920.6 (`+19.70%` primary mean) | 1,112.8 / **1,627.4** / 1,254.5 / 1,429.4 (`1,331.6` primary mean, `+27.52%`) |

- **Prefill TTFT (`c=1 plain`, `4.00` bpw):** neutral vs `376c1fd8` — `4K` `205.17 -> 204.10 ms` (`-0.52%`, `20,069 tok/s`), `32K` `1,651.05 -> 1,654.73 ms` (`+0.22%`, `19,803 tok/s`), exact IDs PASS.
- **Retrieval & Soak (`4.00` bpw):** `32K`/`128K` retrieval **`6/6` exact** (`128K` in `6.5 s`); `c=64` soak **`512/512`** (`1,011.49 tok/s` mean, `0` errors, `0` graph failures).

## DGX Spark GB10 (`sm_121a`, `2,200 MHz` GPU clock limit) · 5.00 bpw (`33846eb9…`) · TensorFold `ff17165d` (binary `36bd0667…`), FITQ-6 drafter (`47406efe…`)

Cold nonce-seeded ABBA vs `376c1fd8` (`24/24` / `640/640` Stage 1 exact parity `KL=0.0` on `4.00 bpw` `4067a980…`, `16/16` ABBA cells bit-exact with `0/16` below on `5.00 bpw` `33846eb9…`), greedy (`T=0`), `2,200 MHz` GPU clock limit (`nvidia-smi -lgc 300,2200`, max SM `3,003 MHz`, not stock clocks). Stream decode tok/s (mean of `B1`/`B2` arms). Values are **prose / code / conv / structured**. Warm-`A2` deltas are listed alongside raw ABBA because `A1` on `df2` was the first NVMe read of the `44.17 GB` pack into OS page cache. [Receipt](receipts/gb10-fitq-rc-ff17165dc-qualify-20261208/README.md).

| Mode | c=1 | c=8 |
|---|---|---|
| Plain (default MTP) | 52.1 / 48.9 / 49.9 / 57.4 (`50.3` primary mean, `+3.57%`) | 142.3 / 131.1 / 132.1 / 129.8 (`135.1` primary mean, `+2.51%`) |
| FITQ-6 DFlash2 | 70.0 / **96.4** / 66.1 / 157.4 (warm-A2 `+20.46%` / raw `+70.79%`) | 243.7 / **284.2** / 256.9 / 414.1 (`261.6` primary mean, warm-A2 `+9.61%`) |

- **Retrieval & Soak:** `4/4` factual retrieval exact (`df2 == plain`); `48/48` `c=8` soak clean (`0` errors).

## Release gates on previous pin `ff17165d`

| Card | Tier | Result | Clocks | Receipt |
|---|---|---|---|---|
| RTX PRO 6000 (`sm_120`) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) | `24/24` / `640/640` tok exact (`KL=0`), `24/24` cold ABBA cells strictly `above` (`df2_c1` `+40.01%`, `df2_c8` `+27.52%`, `plain_c1` `+16.10%`, `plain_c8` `+10.39%`), `4K`/`32K` TTFT neutral (`-0.52% / +0.22%`), `6/6` `32K`/`128K` retrieval exact, `512/512` `c=64` soak (`1,011.49 tok/s`, `0` errors), `0` spills across `476` kernel entries | stock `600 W / 3,090 MHz` | [receipt](receipts/rtxpro6000-fitq-rc-ff17165dc-qualify-20261208/README.md) |
| DGX Spark GB10 (`sm_121a`) | Stage 1 `4.00 bpw` (`4067a980…`); Stages 2–4 `5.00 bpw` (`33846eb9…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) | `24/24` / `640/640` Stage 1 exact (`KL=0`, `0` errors on default MTP & DF2), `16/16` ABBA cells bit-exact / `0/16` below (`df2_c1` warm-A2 `+20.46%` / raw `+70.79%`, `df2_c8` warm-A2 `+9.61%`, `plain_c1` `+3.57%`, `plain_c8` `+2.51%`), `4/4` retrieval exact, `48/48` `c=8` soak clean, `0` spills across `108` `flashnext_hc.cu` kernels | `2,200 MHz` GPU clock limit (`nvidia-smi -lgc 300,2200`, not stock clocks) | [receipt](receipts/gb10-fitq-rc-ff17165dc-qualify-20261208/README.md) |

## RTX PRO 6000 (`sm_120`, stock `600 W / 3,090 MHz`) · 4.00 bpw & 6.00 bpw · TensorFold `376c1fd8` (binary `7c73583c…`, previous pin), FITQ-6 drafter (`47406efe…`)

Interleaved ABBA vs `b17dea4a` (`0/1,940` exact greedy parity across `139,008` tok, `KL=0.0`), greedy (`T=0`), `--context 8192 --parallel 64 --no-thinking --prompt-cache-gib 0`, 1,024-token prompts, pinned `4.00 bpw` (`4067a980…`) and `6.00 bpw` (`7f11e5a3…`). Stream decode tok/s (mean of `B1`/`B2` arms). Values are **prose / code / conv / structured**. [Receipt](receipts/rtxpro6000-fitq-b11-376c1fd8d-qualify-20261207/README.md).

**4.00 bpw (`4067a980…`):**

| Mode | c=1 | c=8 | c=16 | c=32 | c=64 |
|---|---|---|---|---|---|
| Plain | 188.6 / 189.6 / 189.7 / 189.8 | 1,106.9 / 1,136.1 / 1,081.6 / 1,150.1 | 1,220.5 / **1,312.6** / 1,120.2 / 1,169.2 | 1,049.1 / 1,029.6 / 1,035.0 / 1,051.9 | 976.9 / 1,015.4 / **1,023.5** / 954.6 |
| FITQ-6 DFlash2 | 185.8 / **306.2** / 216.0 / 284.2 | 862.4 / 1,011.0 / 998.0 / 1,066.8 | 749.3 / 868.1 / 877.3 / 1,056.2 | 700.0 / 728.4 / 701.3 / 828.3 | 730.0 / 765.0 / 695.3 / 751.0 |

- **Prefill TTFT (`c=1 plain`, `4.00` bpw):** `4K` `333.0 -> 205.4 ms` (**`-38.3%`**, `19,939 tok/s`), `32K` `2,716.5 -> 1,664.7 ms` (**`-38.7%`**, `19,684 tok/s`).
- **Retrieval & Soak (`4.00` bpw):** `32K`/`128K` retrieval **`6/6` exact** (`128K` in `6.5 s`, down from `10.5 s`); `c=64` soak **`512/512`** (`1,005.9 tok/s` mean, `0` errors, `0` graph failures).

**6.00 bpw (`7f11e5a3…`):**

| Mode | c=1 | c=8 | c=16 | c=32 | c=64 |
|---|---|---|---|---|---|
| Plain | 178.0 / 179.3 / 179.4 / 179.5 | 1,016.4 / **1,086.1** / 1,039.0 / 1,047.6 | **1,111.5** / **1,100.8** / 897.4 / 1,051.6 | 889.9 / 880.3 / 902.4 / 967.1 | 974.5 / 926.1 / 959.7 / 960.0 |
| FITQ-6 DFlash2 | 185.0 / **298.8** / 220.0 / 252.8 | 807.0 / 943.4 / 894.9 / 949.0 | 782.9 / 954.1 / 824.7 / 938.1 | 726.4 / 790.0 / 748.1 / 791.8 | 708.9 / 773.5 / 688.1 / 789.4 |

## DGX Spark GB10 (`sm_121a`, `2,200 MHz` GPU clock limit) · 4.00 bpw `out-r4096` (`60d1a7fe…`) · TensorFold `376c1fd8` (binary `17762482…`), FITQ-6 drafter (`47406efe…`)

Interleaved ABBA vs `b17dea4a` (`0/34,464` exact greedy parity, `KL=0.0`), greedy (`T=0`), `--parallel 64 --no-thinking --prompt-cache-gib 0` (`--context 4096` plain / `--context 2048` dflash2), ~1,024-token prompts, `2,200 MHz` GPU clock limit (`nvidia-smi -lgc 300,2200`, max SM `3,003 MHz`, not stock clocks). Measured with the `39.61 GB` `4.00 bpw` `out-r4096` pack (`60d1a7fe…`) and pinned `DFlash2-FITQ-6.00bpw` drafter (`47406efe…`), identical on baseline and candidate. Values are **prose / code / conv / structured**. [Receipt](receipts/gb10-fitq-b11-376c1fd8d-qualify-20261207/README.md).

| Mode | c=1 | c=8 | c=32 | c=64 |
|---|---|---|---|---|
| Plain | 54.8 / 54.8 / 54.8 / 54.8 | 250.5 / 295.8 / **323.5** / 301.9 (`+69..117%`) | 245.5 / **250.8** / 238.1 / 246.6 (`+65..70%`) | 179.5 / **179.8** / 160.9 / 176.5 (`+71..76%`) |
| FITQ-6 DFlash2 | 67.5 / **83.6** / 68.2 / 80.1 | 246.7 / 247.9 / **309.9** / 300.5 (`+69..104%`) | 201.3 / 211.7 / 218.8 / **225.5** (`+49..65%`) | 156.9 / 155.8 / 151.5 / **161.5** (`+71..119%`) |

- **Prefill TTFT (`c=1 plain`):** `~4K` `1,042.7 -> 703.2 ms` (**`-32.6%`**, `4,448 tok/s`), `~32K` `8,376.8 -> 5,636.2 ms` (**`-32.7%`**, `4,411 tok/s`).
- **Soak:** `c=32` plain soak **`128/128`** at `247.3 tok/s` mean (`0` errors, `0` graph failures).

## Release gates on previous pin `376c1fd8`

| Card | Tier | Result | Clocks | Receipt |
|---|---|---|---|---|
| RTX PRO 6000 (`sm_120`) | 4.00 bpw & 6.00 bpw | `1,940/1,940` streams / `139,008` tok exact (`KL=0`), `4K`/`32K` TTFT `-38.3% / -38.7%`, `6/6` `32K`/`128K` retrieval exact (`128K` in `6.5 s`), `512/512` `c=64` soak (`1,005.9 tok/s`, `0` errors, `0` graph failures), `80/80` ABBA cells mean `+45.28%` | stock `600 W / 3,090 MHz` | [receipt](receipts/rtxpro6000-fitq-b11-376c1fd8d-qualify-20261207/README.md) |
| DGX Spark GB10 (`sm_121a`) | 4.00 bpw `out-r4096` (`60d1a7fe…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) | `34,464/34,464` tok exact (`KL=0`, `c=1/8/32/64`, plain & DF2), `~4K`/`~32K` TTFT `-32.6% / -32.7%`, `128/128` `c=32` soak (`247.3 tok/s`, `0` errors), `0` new `ptxas -v` spills across `94` kernels, `0` graph failures | `2,200 MHz` GPU clock limit (`nvidia-smi -lgc 300,2200`) | [receipt](receipts/gb10-fitq-b11-376c1fd8d-qualify-20261207/README.md) |

## RTX PRO 6000 (`sm_120`, stock `600 W / 3,090 MHz`) · 4.00 bpw · TensorFold `251bf834` (binary `aa70fab3…`), FITQ-6 drafter (`47406efe…`)

Interleaved cold ABBA vs `b17dea4a` (`0/716` exact greedy parity across `53,504` tok, `KL=0.0`), greedy (`T=0`), `--context 8192 --parallel 64 --no-thinking --prompt-cache-gib 0`, 1,024-token prompts, pinned `4.00 bpw` (`4067a980…`). Stream decode tok/s (mean of `B1`/`B2` arms). Values are **prose / code / conv / structured**. [Receipt](receipts/rtxpro6000-fitq-b8-b10-251bf834c-qualify-20261207/README.md).

| Mode | c=1 | c=8 | c=16 | c=64 |
|---|---|---|---|---|
| Plain | 161.9 / 164.2 / 164.1 / 164.1 | 991.0 / 1,015.7 / 973.4 / 1,034.2 | 1,126.6 / **1,197.6** / 1,144.5 / 1,052.5 | 932.2 / **1,015.8** / 929.6 / 1,005.7 |
| FITQ-6 DFlash2 | 171.4 / 247.3 / 195.8 / **255.6** | 783.4 / 951.1 / 898.3 / 855.5 | 814.3 / 925.2 / 884.3 / 947.2 | 707.7 / 719.3 / 719.4 / 768.1 |

- **Prefill TTFT (`c=1 plain`):** `4K` `332.4 -> 208.3 ms` (**`-37.3%`**, `19,661 tok/s`), `32K` `2,715.3 -> 1,697.8 ms` (**`-37.5%`**, `19,300 tok/s`).
- **Retrieval & Soak:** `32K`/`128K` retrieval **`6/6` exact** (`128K` in `6.7 s`, down from `10.5 s`); `c=64` soak **`512/512`** (`937.3 tok/s` mean, `0` errors, `0` graph failures).

## DGX Spark GB10 (`sm_121a`, `2,200 MHz` GPU clock limit) · 4.00 bpw `out-r4096` (`60d1a7fe…`) · TensorFold `251bf834` (binary `e08f8cb4…`), RadixArk BF16 drafter (`50dd263e…`)

Interleaved cold ABBA vs `b17dea4a` (`0/18,080` exact greedy parity, `KL=0.0`), greedy (`T=0`), `--context 8192 --parallel 32 --no-thinking --prompt-cache-gib 0`, ~1,024-token prompts, `2,200 MHz` GPU clock limit (`nvidia-smi -lgc 300,2200`, not stock clocks). Measured with the `39.61 GB` `4.00 bpw` `out-r4096` pack (`60d1a7fe…`) and public RadixArk BF16 DFlash2 drafter (`50dd263e…`, `790 MB`), identical on baseline and candidate. Values are **prose / code / conv / structured**. [Receipt](receipts/gb10-fitq-b8-b10-251bf834c-qualify-20261207/README.md).

| Mode | c=1 | c=8 | c=32 |
|---|---|---|---|
| Plain | 55.0 / 54.8 / 55.6 / 54.9 | 260.8 / 289.5 / **316.8** / 294.9 (`+73..112%`) | 244.2 / **245.2** / 229.0 / 234.8 (`+60..65%`) |
| BF16 DFlash2 | 63.7 / **79.6** / 64.7 / 75.6 | 210.1 / 249.6 / 245.0 / **291.5** (`+50..93%`) | 193.9 / 195.0 / 203.4 / **215.6** (`+45..55%`) |

- **Prefill TTFT (`c=1 plain`):** `~4K` `1,043.7 -> 735.8 ms` (**`-29.5%`**, `4,251 tok/s`), `~32K` `8,295.0 -> 5,942.6 ms` (**`-28.4%`**, `4,184 tok/s`).
- **Soak:** `c=32` plain soak **`128/128`** at `236.2 tok/s` mean (`0` errors, `0` graph failures).

## Release gates on previous pin `251bf834`

| Card | Tier | Result | Clocks | Receipt |
|---|---|---|---|---|
| RTX PRO 6000 (`sm_120`) | 4.00 bpw | `716/716` streams / `53,504` tok exact (`KL=0`), `4K`/`32K` TTFT `-37.3% / -37.5%`, `6/6` `32K`/`128K` retrieval exact (`128K` in `6.7 s`), `512/512` `c=64` soak (`937.3 tok/s`, `0` errors, `0` graph failures), `0` new `ptxas -v` spills | stock `600 W / 3,090 MHz` | [receipt](receipts/rtxpro6000-fitq-b8-b10-251bf834c-qualify-20261207/README.md) |
| DGX Spark GB10 (`sm_121a`) | 4.00 bpw `out-r4096` (`60d1a7fe…`) + RadixArk BF16 drafter (`50dd263e…`) | `18,080/18,080` tok exact (`KL=0`, `c=1/8/32`, plain & DF2), `~4K`/`~32K` TTFT `-29.5% / -28.4%`, `128/128` `c=32` soak (`236.2 tok/s`, `0` errors), `0` new `ptxas -v` spills, `0` graph failures | `2,200 MHz` GPU clock limit (`nvidia-smi -lgc 300,2200`) | [receipt](receipts/gb10-fitq-b8-b10-251bf834c-qualify-20261207/README.md) |

## RTX PRO 6000 (`sm_120`, stock `600 W / 3,090 MHz`) · 6.00 bpw & 4.00 bpw · TensorFold `b17dea4a` (binary `39a8ea52…`, historical baseline), FITQ-6 drafter (`47406efe…`)

Interleaved cold ABBA vs `0892d1ae` (`80/80` cells mean `+7.26%`), greedy (`T=0`), `--context 8192 --parallel 64 --no-thinking --prompt-cache-gib 0`, 1,024-token prompts. Stream decode tok/s (mean of `B1`/`B2` arms). Values are **prose / code / conv / structured**. [Receipt](receipts/rtxpro6000-fitq-b5-b6-b17dea4a8-qualify-20261207/README.md).

**6.00 bpw (`7f11e5a3…`):**

| Mode | c=1 | c=8 | c=16 | c=32 | c=64 |
|---|---|---|---|---|---|
| Plain | 173.7 / 175.2 / 175.0 / 175.3 | 625.9 / 660.3 / 648.4 / 641.8 | 772.4 / **802.2** / 796.1 / 797.0 | 637.6 / 663.5 / 680.7 / 660.3 | 627.2 / 624.6 / 630.2 / 617.9 |
| FITQ-6 DFlash2 | 188.2 / **260.7** / 235.0 / 257.5 | 547.2 / 600.3 / 606.7 / 636.2 | 639.3 / 731.2 / 694.1 / 705.2 | 543.4 / 578.9 / 587.8 / 567.7 | 515.4 / 552.6 / 540.1 / 570.6 |

**4.00 bpw (`4067a980…`):**

| Mode | c=1 | c=8 | c=16 | c=32 | c=64 |
|---|---|---|---|---|---|
| Plain | 162.6 / 164.0 / 163.7 / 163.8 | 577.9 / 596.2 / 585.0 / 591.2 | 703.7 / **734.4** / 714.3 / 726.7 | 552.4 / 591.1 / 583.9 / 552.5 | 554.3 / 559.4 / 561.1 / 560.0 |
| FITQ-6 DFlash2 | 188.9 / **257.0** / 212.7 / 227.8 | 504.1 / 579.2 / 537.1 / 564.2 | 585.0 / 661.0 / 598.0 / 674.5 | 498.2 / 495.3 / 506.8 / 517.9 | 494.3 / 497.3 / 478.4 / 507.9 |

## Release gates on previous pin `b17dea4a`

| Card | Tier | Result | Clocks | Receipt |
|---|---|---|---|---|
| RTX PRO 6000 (`sm_120`) | 4.00 bpw & 6.00 bpw | `1,968/1,968` streams / `141,312` tok exact (`KL=0`), `6/6` 32K/128K retrieval exact, `768/768` `c=32/64` `LanesP` soak (`0` errors, `0` graph failures) | stock `600 W / 3,090 MHz` | [receipt](receipts/rtxpro6000-fitq-b5-b6-b17dea4a8-qualify-20261207/README.md) |
| DGX Spark GB10 (`sm_121a`) | 5.00 bpw | `168/168` streams / `34,816` tok exact (`KL=0`, `c=1/16/64`, plain & DF2), `84/84` DF2 == plain, `0` new `ptxas -v` spills across `+13` new kernels, `0` graph failures (`-2,860` nodes at `c=64`) | `2,200 MHz` GPU clock limit (`nvidia-smi -lgc 300,2200`) | [receipt](receipts/gb10-fitq-b5-b6-b17dea4a8-parity-20261207/README.md) |

## 4.00 bpw r4096 (`weights_sha256 670a2ce5…`, KL 0.03695 vs BF16) · TensorFold `private lab engine @ e8d655b38`

Greedy, 400 output tokens, `--calibrate-prompts`, prompt cache off. Values are code / prose / structured.

| Card | Mode | 8K c=1 decode tok/s | 8K c=4 agg decode | 8K c=8 agg decode | 128K c=1 decode | 128K prefill tok/s | Peak VRAM | Parity | Receipt |
|---|---|---|---|---|---|---|---|---|---|
| RTX PRO 6000 (`sm_120`, RTX PRO 6000 box) | plain | 149.6 / 148.7 / 148.5 | 296.8 / 295.9 / 296.4 | **361.8 / 362.7 / 363.3** | 144.7 / 144.8 / 144.6 | 11,722–11,735 | 22.2 GB (8K×8) / 25.8 GB (128K) | int-ID 7/7 | [receipt](receipts/qwen4-35b-a3b-fitq-4p0-rtxpro6000-sm120.md) |
| RTX PRO 6000 (`sm_120`, RTX PRO 6000 box) | DFlash2 | **242.4 / 191.6 / 205.0** | 310.4 / 302.3 / 295.4 | 355.9 / 338.0 / 335.1 | **232.8 / 195.5 / 229.0** | 11,696–11,718 | 26.0 GB (8K×8) / 27.2 GB (128K) | int-ID = plain 7/7 | [receipt](receipts/qwen4-35b-a3b-fitq-4p0-rtxpro6000-sm120.md) |
| DGX Spark GB10 (`sm_121`, DGX Spark #2) | plain | 53.6 / 53.7 / 53.8 | — | 87.4 / 86.9 / 86.9 (E2E agg) | 39.2 / 41.3 / 50.1 | 2,806–2,821 | 22.67 + 1.79 GiB (128K) | text 6/6 | [receipt](receipts/qwen4-35b-a3b-fitq-4p0-gb10-n2-d8eedb.md) |
| DGX Spark GB10 (`sm_121`, DGX Spark #2) | DFlash2 | 76.5 / 65.7 / 62.7 | — | 90.6 / 85.4 / 83.5 (E2E agg) | 73.5 / 63.9 / 67.8 | — | 23.52 + 1.95 GiB (128K) | text = plain 6/6 | [receipt](receipts/qwen4-35b-a3b-fitq-4p0-gb10-n2-d8eedb.md) |

GB10 c=4/c=8 figures are the harness's end-to-end aggregate, which includes prefill. The internal run receipt predates `median_agg_decode_tok_s`.

**Serving recipe:** On TensorFold `526fd92a` (and `34263ee0`), `>112`-SM `sm_120` cards (RTX PRO 6000, RTX 5090) automatically select `policy=rowcost, skip_ingest=true, plain_streams=9` in-engine ([526fd92a PRO 6000 receipt](receipts/rtxpro6000-fitq-rc-526fd92a0-qualify-20261208/README.md), [34263ee0 PRO 6000 receipt](receipts/rtxpro6000-fitq-rc-34263ee0d-qualify-20261208/README.md), [RTX 5090 receipt](receipts/rtx5090-fitq-rc-34263ee0d-confirm-20261208/README.md)), while 82-SM RTX PRO 4500 stays at `policy=legacy, skip_ingest=false, plain_streams=5` ([PRO 4500 receipt](receipts/rtxpro4500-fitq-rc-34263ee0d-confirm-20261208/README.md)). DGX Spark (`sm_121`) sets `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9` in presets to keep DFlash2 active through `c=8` at `4K` context (`prose +17.10%` `232.3`, `code +25.09%` `247.9`, `conv +29.70%` `253.7`, `structured +42.43%` `283.2` tok/s, `512/512` `KL=0`, `2,200 MHz` GPU clock cap disclosed; [receipt](receipts/gb10-fitq-df2-plain-streams9-0eb16f752-20261208/README.md)).

Other receipts: see [`receipts/`](receipts/) (internal run GB10 profile, internal run 24 GB/Spark tier, internal run 6.00 bpw on DGX Spark #4).

## All tiers on DGX Spark GB10 (`sm_121`) · TensorFold `e8d655b38`, RadixArk BF16 DFlash2 drafter

8K calibrated prompts, greedy, 400 output tokens (3.50 bpw: 200), prompt cache off. Values are code / prose / structured.

| Tier | Plain c=1 | DFlash2 c=1 | Plain c=8 agg decode | DFlash2 c=8 agg decode | 128K c=1 code plain / DFlash2 | Card-resident | Receipt |
|---|---|---|---|---|---|---|---|
| 6.00 bpw r4096 (`7f11e5a3…`) | 49.8 / 49.4 / 49.2 | 68.0 / 61.5 / 67.2 | 90.9 / 93.1 / 93.0 | 95.0 / 92.4 / 91.9 | 47.3 / 73.2 | 25.30 GiB | [receipt](receipts/gb10-n6-fitq-6p00-r4096-20261205/README.md) |
| [5.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-5.00bpw) r4096 + MTP (prior `33846eb9…`) | 51.5 / 51.4 / 51.2 | 75.3 / 57.9 / 66.2 | 91.8 / 90.8 / 91.2 | 95.6 / 90.0 / 88.8 | — | 21.35 GiB | [receipt](receipts/gb10-n5-fitq-5p00-r4096-mtp-serve-20261204/README.md) |
| 4.00 bpw r4096 (`4067a980…`) | 53.6 / 53.7 / 53.8 | 76.5 / 65.7 / 62.7 | 87.4 / 86.9 / 86.9 (E2E) | 90.6 / 85.4 / 83.5 (E2E) | 39.2 / 73.5 | 17.05 GiB | [receipt](receipts/qwen4-35b-a3b-fitq-4p0-gb10-n2-d8eedb.md) |
| 3.50 bpw r4096 + MTP (`b82032ef…`) | 57.0 / — / 56.7 | 77.7 / — / 66.4 | — | — | — | 15.12 GiB | [receipt](receipts/gb10-n6-fitq-3p50-42d29304-20261204/README.md) |

## 6.00 bpw (`7f11e5a3…`), plain vs FITQ-6 DFlash2 drafter (`47406efe…`) · TensorFold `0892d1ae` (binary `f6ebf6bb…`), GB10

DGX Spark GB10 (`sm_121`) with a 2,200 MHz GPU clock limit. Greedy, 8,192-token context, calibrated prompts, 256 output tokens, 3 reps, c=1, median stream decode tok/s, mean of two cold runs per mode. Cells are plain / DFlash2.

| Workload | Plain c=1 | DFlash2 c=1 |
|---|---:|---:|
| Code | 49.38 | **74.00** |
| Prose | 49.12 | **60.27** |
| Conversation | 49.10 | **63.11** |
| Structured | 49.14 | **58.22** |

Strict parity on the same pack: 234/234 streams (93,600 integer output IDs), DFlash2 equal to plain. [Receipt](receipts/gb10-n1-cell1-speed-20261206/README.md). Gates on other cards: see the [Release gate](README.md#release-gate) table.

## 5.00 bpw refresh (`547bafe7…`) serve gates vs prior `33846eb9…` · TensorFold `251bf834c`

Paired quality and dual-card serve gates for the refreshed [`aktor-lab/Qwen4-35B-A3B-FITQ-5.00bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-5.00bpw) (`547bafe7…`, `44,168,142,016` B, HF commit `2fe37549…`). [Receipt](receipts/fitq-5p00-547bafe7-refresh-20261208/README.md).

- **RTX PRO 6000 (`sm_120`, stock `600 W / 3,090 MHz`, HF-pinned `DFlash2-FITQ-6.00bpw` `47406efe`):** `8/8` clean loads, `0` CUDA graph capture failures, peak VRAM `31,160 MiB`, `72/72` streams / `10,240/10,240` tokens exact greedy parity (`DF2 == plain`). Quick ABBA vs prior `33846eb9`: plain `c=1` `-3.30%..-5.30%` (`prose 172.80 -> 166.27`, `code 173.99 -> 168.16`, `conv 173.88 -> 168.14`, `structured 176.56 -> 167.20` tok/s, reflecting elimination of `t2`/`t2p5` experts), plain `c=8` iso-speed (`+0.48%` mean); DFlash2 `c=1` still `+12.5%..+53.3%` faster than plain (`prose -1.78%`, `code -18.97%` at `318.1 -> 257.8` on single-prompt acceptance shift `2.71 -> 2.22` tok/rnd, `conv -8.94%`, `structured +0.78%`), `c=8` `+1.08%` mean.
- **DGX Spark GB10 (`sm_121a`, `2,200 MHz` GPU clock limit `nvidia-smi -lgc 300,2200`, drafter `d93c0dcd`):** `10/10` clean loads, `0` graph failures, `640/640` tokens exact greedy parity (`DF2 == plain`). Quick ABBA vs prior `33846eb9`: plain `c=1` `+0.68%` (`50.75 -> 51.10` tok/s), plain `c=8` E2E `-0.44%`; DFlash2 `c=1` `+0.50%` mean stream / `+0.73%` E2E (`prose +13.88%`, `code +8.40%`, `conv +1.38%`, `structured -15.85%`), `c=8` `+8.42%` stream / `+1.01%` E2E (`prose +4.59%`, `code +5.83%`, `conv +32.87%`, `structured -5.04%`).

## 5.00 bpw (prior `33846eb9…`), plain vs FITQ-6 DFlash2 drafter (`47406efe…`) · TensorFold `dd2cfe0a` (binary `b7919e54…`), GB10

Matched cold A1 plain → B1 DFlash2 → B2 DFlash2 → A2 plain, exactly 8,192 input IDs, 400 greedy output IDs, prompt cache off, DGX Spark with a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`). Aggregate decode tok/s, median of 4 samples per cell. Released as [`aktor-lab/Qwen4-35B-A3B-FITQ-5.00bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-5.00bpw).

| Streams | Plain code / prose / structured | DFlash2 code / prose / structured | DFlash2 vs plain |
|---:|---|---|---|
| 1 | 52.13 / 52.11 / 52.18 | **90.84 / 57.76 / 71.14** | +74.3 % / +10.9 % / +36.3 % |
| 4 | 85.61 / 87.25 / 85.88 | **101.20 / 88.72 / 92.10** | +18.2 % / +1.7 % / +7.2 % |
| 8 | 100.20 / 101.68 / 99.46 | 111.72 / 98.50 / 100.84 | +11.5 % / −3.1 % / +1.4 % |

Strict parity: B1, B2 and A2 equal A1 on **234/234** streams (93,600 integer output IDs); 128-ID panel DFlash2 = plain 48/48. Conversation was not speed-tested. [Receipt](receipts/fitq-5p00-strict-parity-dd2cfe0a-20261205/README.md)

## 5.00 bpw (prior `33846eb9…`) on RTX 5090 32 GB (`sm_120`) · TensorFold `dd2cfe0a` (binary `5632eedc…`), FITQ-6 drafter (`47406efe…`)

Stock clocks, power limit 450 W (default 600 W), calibrated 8K prompts (8,207–8,285 tokens), 256 greedy output tokens, 3 reps, prompt cache off, `--context 16384 --parallel 8`. Decode tok/s summed over streams at c>1. Values are code / prose / conv / structured.

| Mode | c=1 decode | c=4 decode | c=8 decode | 8K prefill c=1 (code), TTFT | Peak VRAM 16K×8 | Parity | Receipt |
|---|---|---|---|---|---|---|---|
| Plain | 182.0 / 180.5 / 181.1 / 181.2 | 285.0 / 281.3 / 280.1 / 281.4 | **320.4 / 316.5 / 314.2 / 316.9** | 13,457 tok/s, 0.61 s | 26,932 MiB | int-ID 7/7 | [RTX 5090](receipts/rtx5090-fitq-5p00-dd2cfe0a-20261205/README.md) |
| DFlash2 | **262.4 / 215.1 / 234.2 / 247.7** | **313.3 / 289.8 / 290.7 / 286.4** | 315.8 / 307.0 / 306.8 / 308.5 | 13,202 tok/s, 0.63 s | 28,516 MiB | int-ID = plain 7/7 | [RTX 5090](receipts/rtx5090-fitq-5p00-dd2cfe0a-20261205/README.md) |

Largest context: 262,144 × 1 with the drafter (engine window cap). 258K-token prompt, 1 rep: decode 297.1 / 203.3 / 216.3 / 284.3 tok/s, prefill 12,829–12,863 tok/s, TTFT 20.1 s, peak 30,074 MiB.

## FITQ-6 DFlash2 drafter (`drafter.fitq` `47406efe…`) vs BF16 drafter · TensorFold `dd2cfe0a`, GB10

Matched cold ABBA, exactly 8,192 input IDs, pooled code / prose / structured, every greedy integer ID equal to the plain target.

| Target | BF16 c=1 | FITQ-6 c=1 | Δ c=1 (95 % CI) | Δ c=4 / c=8 | Output tokens | Receipt |
|---|---:|---:|---|---|---:|---|
| 4.00 bpw | 69.58 | **75.17** | **+7.76 %** (+3.47 to +9.01) | +2.72 % / +1.56 % | 128 | [receipt](receipts/gb10-n2-dflash2-fitq-6bpw-self-quant-20261204/README.md) |
| 5.00 bpw | 68.25 | 71.37 | +4.58 % (+4.16 to +6.83) † | +0.82 % / +0.84 % | 400 | Internal run |
| 6.00 bpw | 66.57 | 69.66 | +4.54 % (+3.43 to +5.45) † | +1.16 % / +0.41 % | 128 | Internal run |

† Measured with an earlier, independently produced t6 build of the same RadixArk drafter; on the 4.00 bpw target the two t6 builds measured +7.62 % and +7.76 % on the same host, binary and target. The released drafter needs its sibling `config.json` beside `drafter.fitq`.

## RTX 5060 Ti 16 GB (`sm_120`, stock clocks) · 3.00 bpw (`df298e22…`, text-only) · TensorFold `376c1fd8`

Verified 16 GB text serve (`13.15 GiB` card-resident trunk + `20.8 GB` host-backed `int8row` PLE, greedy `temperature=0`, `--parallel 1 --no-thinking --prompt-cache-gib 0 --no-drafts`, default `1.0 GiB` reserve). [Receipt](receipts/fitq-3p00-df298e22-16gb-serve-20261208/README.md).

| Test | Prompt Tokens | Completion Tokens | Client TTFT (s) | Client Decode (tok/s) | Server Decode (tok/s) | VRAM (`used / total`) |
|---|---:|---:|---:|---:|---:|---|
| Short greedy (8K, `TF_FLASHNEXT_CHUNK=256`) | 44 | 107 | 0.0561 | **92.51** | 92.6 | 14,578 / 16,311 MiB (1,273 MiB free) |
| 6.5K greedy (8K, `TF_FLASHNEXT_CHUNK=256`) | 6,508 | 80 | 1.7733 | **90.56** | 90.6 | 14,578 / 16,311 MiB (1,273 MiB free) |
| 16K context ceiling (`TF_FLASHNEXT_CHUNK=128`) | — | — | — | PASS (HTTP 200) | — | 14,484 / 16,311 MiB (1,367 MiB free) |

`32K` context and `parallel=4/8` do not fit under the default `1.0 GiB` reserve without offload; with Phase 1 Cold-Expert Offload on `79c3dcb57` (preserved in active pin `c2211054`, `>= 32 GB` system RAM + `TF_FLASHNEXT_PLE_HOLD=mapped`), `64K` / `128K` / `256K` all fit with DFlash2 enabled ([receipt](receipts/rtx5060ti-16gb-fitq-3p00-offload-dflash2-20261209/README.md)). The 16 GB preset serves text-only by default for VRAM headroom (FITQ `--vision` is supported on pinned TensorFold `1b61bf0da`).

## Quality vs BF16 (`fitq eval`, corpus v1: built-in held-out 6-domain set, 32 × 2048, A8, identical token IDs)

| File | Forward KL mean | Top-1 / top-5 | HC flips (p ≥ 0.9) | PPL FITQ vs BF16 | Size | Receipt |
|---|---|---|---|---|---|---|
| [3.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-3.00bpw) r4096 (`file df298e22…`, 16 GB text-only) | 0.09213 | 90.04 % / 99.19 % | 86 (0.259 %) | 3.801 vs 3.810 | 35.82 GB | [receipt](receipts/fitq-3p00-df298e22-16gb-serve-20261208/README.md) |
| [3.50 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-3.50bpw) r4096 + MTP (`a944210c…`, fitq 42d29304) | 0.05186 | 92.76 % / 99.58 % | 44 | 3.799 vs 3.809 | 37.93 GB | [receipt](receipts/gb10-n6-fitq-3p50-42d29304-20261204/README.md) |
| [5.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-5.00bpw) r4096 + MTP (`file 547bafe7…`) | 0.01922\* | 95.40 % / 99.91 % | 4 (0.024 %) | 3.548 vs 3.549 | 44.17 GB | [receipt](receipts/fitq-5p00-547bafe7-refresh-20261208/README.md) |
| [4.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw) r4096 (`670a2ce5…`) | 0.03695 | 93.97 % / 99.71 % | 25 | 3.807 vs 3.813 | 40.01 GB | [receipt](receipts/qwen4-35b-a3b-fitq-4p0-gb10-n2-d8eedb.md) |
| [6.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-6.00bpw) r4096 96gb (`file 7f11e5a3…`) | **0.02479** | **95.03 % / 99.87 %** | **8** | 3.808 vs 3.804 | 48.43 GB | [receipt](receipts/qwen4-35b-a3b-fitq-6p0-96gb-kl-gb10-n4.md), [receipt](receipts/gb10-n6-fitq-6p00-r4096-20261205/README.md) |

*\*`547bafe7` was measured on a paired 48-doc (32,005-token) panel where it beat prior `5.00 bpw` `33846eb9` by `-14.99%` (`0.02260 -> 0.01922`, `10 -> 4` HC flips) — not directly comparable to the earlier single-pack corpus v1 panel used for the `6.00`, `4.00`, `3.50`, and `3.00` rows.*

Multilingual is the weakest domain at every tier (on corpus v1: KL `0.069` / `0.105` / `0.143` / `0.249` at `6.00` / `4.00` / `3.50` / `3.00` bpw, `3.50` bpw multilingual top-1 `83.6 %`, `3.00` bpw `78.0 %`; on the paired 48-doc panel for `5.00` bpw `547bafe7`: KL `0.04755` vs `0.05412` on prior `33846eb9`). Note: `3.00 bpw` is a low-bit 16 GB budget tier below `3.50`/`4.00 bpw`; `fitq eval` measures language transformer weights and excludes host-backed `int8row` PLE and `int8` vision encoder error.
