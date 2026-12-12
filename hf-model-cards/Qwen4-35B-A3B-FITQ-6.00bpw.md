---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
library_name: tensorfold
pipeline_tag: text-generation
tags:
  - fitq
  - tensorfold
  - qwen4
  - moe
  - dflash2
  - quantized
---
![Qwen4-35B-A3B TensorFold FITQ](preview-banner.png)

# Qwen4-35B-A3B · FITQ 6.00 bpw (TensorFold)

**[Recipes & receipts: aktor-lab/Qwen4-TensorFold-FITQ](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ)** · **[Engine: aktor-lab/TensorFold @ qwen4-fitq](https://github.com/aktor-lab/TensorFold/tree/qwen4-fitq)** · **[All models: huggingface.co/aktor-lab](https://huggingface.co/aktor-lab)**

By **Lasse (`Maxrio9` / [@lasse_ai](https://x.com/lasse_ai))** and **Niklas Lenz (`Nipale-ai` / [@niklaslenz_ai](https://x.com/niklaslenz_ai))**, equal co-authors. Apache-2.0.

FITQ (trellis) 6.00 bpw quantization of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) for NVIDIA Blackwell (`sm_120` RTX PRO 6000 / RTX PRO 4500 / RTX 50-series, `sm_121` DGX Spark), served by TensorFold at the pinned commit [`ce031fa2`](https://github.com/aktor-lab/TensorFold/commit/ce031fa2f7de1328e130b5156f2ced8bc6040b49).

The highest-quality tier (`ab93977e`, HF commit [`231c96d0`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-6.00bpw/commit/231c96d0c8096793e25ccf2b3d9be1762e03e382)): paired 48-doc (`32,005`-token) Corpus v1 forward KL **0.015959** vs BF16 (**`-6.28%`** vs prior 6.00 bpw `7f11e5a3`, Wilcoxon `p=0.00052`, `36/48` improved), **95.82 %** top-1, **99.92 %** top-5, only **1** high-confidence flip (vs `3`), `0` `t2`/`t2p5`/`t3`/`t3p5` experts, MTP `packed4` included, and `--vision omit` (text-only). Dual-arch live serve + DFlash2 (`47406efe`) exact greedy parity: **`sm_120` 96 GB `381.70 tok/s`**, **`sm_121` GB10 `135.67 tok/s`** ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/fitq-6p00-ab93977e-refresh-20261209/README.md)).

**Best for:** 96 GB cards (RTX PRO 6000) and DGX Spark when quality comes first. It also runs on 32 GB cards at explicit context limits: RTX 5090 with drafts at a 147,456-token window, RTX PRO 4500 at 8,192 tokens, one request at a time, without drafts (launch lines below). Pair it with [`aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw) for speculative decoding.

## Files

| File | Value |
|---|---|
| `model.fitq` | 48,405,986,688 B (48.41 GB) |
| SHA-256 | `ab93977e99ff6c23d72870518f6e7d9d669607d13331fc0020acbfe5474a867d` |
| Payload digest | `weights_sha256` `93aa23ca780592c069bfb0e34974b13e40db57db70e56453d79b8200e7a63ea6` |
| Pack | r4096: every Hadamard input block ≤ 4,096, accepted by TensorFold unchanged (`0` `t2`/`t2p5`/`t3`/`t3p5` experts, `--vision omit` text-only) |
| Card-resident (text trunk) | 25.29 GiB (admitted with `--card-cap 96` and `--card-cap 32`) |
| MTP | `packed4` included; use the DFlash2 drafter for fastest decode |
| Companion files | `config.json`, `tokenizer.json`, `chat_template.jinja`, `tokenizer_config.json` |
| Release gate (`3accfe344`, active pin — Windows build fixes, `req_max_proposed` suffix telemetry & WebP DLL discovery) | Atop `8eb4bb5cd` (`b7826e404` `fn_int4.cu` `__restrict__` match with **`BYTE_IDENTICAL`** cubins on `sm_120a` & `sm_121a`; `e08353d02` portable single-rank Windows Zig 0.17 `sys` APIs + `req_max_proposed` in `TF_DFLASH2_SUFFIX_LOG=1`; `3accfe344` WebP DLL discovery + `docs/WINDOWS.md`; `0` `ptxas` spills on `fitq_dplan.cu`; `6/6` Zig host + Windows cross-compile/port tests PASS): **Linux-only server decode** on RTX 5090 (`450 W` power limit (disclosed), prior `v1.0.2` `4.00 bpw` pack `4067a980` + pinned `DFlash2-FITQ-6.00bpw` `47406efe`, no speed claim for newer `v1.0.3` `1197886d` pack): `--parallel 1` `req_max_proposed=127` (`6,284.92 tok/s` copy) vs `--parallel 2` `31` (`2,856.15 tok/s` copy) exact greedy token identity (`token_sha256` match), JPEG+WebP `--vision` HTTP 200, 8/8 4-workload (4 Plain + 4 DFlash2) exact greedy token identity (`token_sha256` match); Windows verified by cross-compilation & host tests only (no Windows speed claim) ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/blackwell-fitq-windows-suffix-3accfe344-20261212/README.md)) |
| Release gate (`8eb4bb5cd`, previous pin — `plain8_u1` PDL 2-half overlap + `NW=8` + 32-row quarter-block wave-fill) | Atop `1b61bf0da` (`fitq_dec.cu`, `fitq_t8_u1.cuh`, `fitq_rf.zig`; `0` `ptxas` spills / `0 B` stack across `6` entries on `sm_120a` & `sm_121a`): `8/8` (`1,024/1,024` tokens) exact `KL=0.0` across stock RTX PRO 6000 96 GB (`sm_120`, pinned `v1.0.3` `4.00 bpw` `1197886d` + `DFlash2-FITQ-6.00bpw` `47406efe` `c=1/4/8` ABBA, `16,404`/`32,757` long-ctx HTTP 200, `20/20` `c=4` soak `219.742 tok/s`; plus prior-pack `4067a980` `plain c=1` `+1.36%..+1.56%` `4/4` non-overlapping) and DGX Spark GB10 (`sm_121`, `2,200 MHz` operating SM clock cap disclosed, `stock: false`, prior pack `4067a980` + prior drafter `d93c0dcd`: `plain c=1` `code +2.663%`, `df2_hybrid c=1` neutral/positive) ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/blackwell-fitq-plain8-u1-pdl-qtr-8eb4bb5cd-20261212/README.md)) |
| Release gate (`1b61bf0da`, previous pin — dual-arch `widecopy-127`, host-only Zig, `KL=0.0`) | Atop `c2211054` (`0` `.cu`/`.cuh` diffs, `0` `ptxas` spills / `0 B` stack on `sm_120a` & `sm_121a`; byte-identical git tree `1c6818d2d375b2882f7fe44100a86b63f0ed6aa6` to measured candidate): widens lone-stream suffix copy windows up to `127` drafted tokens (`128` rows) on `sm_120 >= 80 SMs` single-slot and `sm_121` DGX Spark 16-slot via lazy shared `Wide` buffer (`~0.25 GiB`), guarded by `full_copy_streak >= 1`, `{31, 63, 127}` buckets, and `observeTime` guard — `0` parity mismatches (`KL=0.0`) across DGX Spark GB10 (`2,200 MHz` cap `stock: false`, verbatim copy `+51.92%` to `977.03 tok/s`, 171.7K `+41.31%` to `788.54`), RTX 5090 (`450 W` cap, `+26.29%..+98.0%` copy, 128K decode `+87.2%`), stock RTX PRO 4500 (`+40.38%` copy, `+55.57%` thinking copy), and stock RTX PRO 6000 (128K copy `+3.13%` E2E & multi-slot guard neutral) ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/blackwell-fitq-dualarch-widecopy-127-20261211/README.md)) |
| Release gate (`c2211054`, previous pin — `sm_120` `qmmf` prefill + strictly opt-in Phase 2 Cold-Expert Offload, preserved in active pin `3accfe344`) | Atop `b2e11b03e` (`0` `ptxas` spills / `0 B` stack on `sm_120a` & `sm_121a`; prior art `ashhart/TensorFold` `#1445`/`#1446`): stock RTX PRO 4500 32 GB (`sm_120`) `640/640` exact `KL=0.0`, `4K +0.92%` / `16K +0.72%` prefill, neutral/non-regressing decode (`M<=64` untouched), `6.3K` retrieval & soak PASS, and `12/12` Cold-Expert Offload `KL=0.0` non-regression (`24 GB DF2 +1.47%`, `16 GB DF2 +2.23%`, `16 GB plain +0.31%`) with Phase 1 async DMA defaults (`TF_FITQ_EXPERT_DPLAN=false`, `TF_FITQ_OFFLOAD_RATE_GUARD=false`); DGX Spark GB10 (`sm_121`, `2,200 MHz` cap, `stock: false`) `640/640` exact `KL=0.0`, `TF_FITQ_EXPERT_OFFLOAD=1` refused (`rc=1`, `sm_120`-only gate), 24-cell ABBA non-regression PASS (`sm_121` path unchanged; headline speeds stay verified `b2e11b03e` numbers) ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/blackwell-fitq-rc-c2211054-qmmf-offload-p2-20261210/README.md)) |
| Release gate (`b2e11b03e`, previous pin — fused HC prefill, `c=1` confidence-pruned DFlash2 tree verify, GB10 `sm_121` `c>=2` adaptive calibration) | 4 commits atop `79c3dcb57`: DGX Spark GB10 (`sm_121`, `2,200 MHz` GPU clock limit disclosed, `stock: false`, `4.00 bpw` + `DFlash2-FITQ-6.00bpw` + `TF_DFLASH2_SUFFIX=1`) `640/640` exact `KL=0.0`, `c=1` **`152.01` `code` (`+8.32%`) / `105.75` `prose` (`+9.08%`) / `101.95` `conv` (`+10.83%`) / `166.33` `structured` (`-0.57%`)** (mean `+5.94%`, 3/4 ABOVE), `c=4` **`+2.71%`** (4/4 ABOVE), `c=8` **`+1.77%`**, `4K` **`+9.74%`** (`4,566.2 tok/s`) / `32K` **`+12.50%`** (`5,802.5 tok/s`) prefill, `16K` NIAH & `c=8` soak PASS; stock RTX PRO 4500 32 GB (`sm_120`, 82 SMs, `200 W / 3,090 MHz`) `640/640` `KL=0.0`, `c=1` `conv +14.13%` / `structured +9.90%`, `c=8` **`code 1,049.19 tok/s` (`+11.82%`)**, `4K` `+2.39%` / `16K` `+2.31%` prefill, `16K` NIAH & `c=8` soak `32/32` PASS, Phase 1 Offload+DFlash2 `320/320` `KL=0.0` (`-6,795 MiB` VRAM), `--vision` HTTP 200 in `0.351 s`; `17/17` Zig tests, `0` new `ptxas` spills ([release receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/blackwell-fitq-rc-b2e11b03e-tree-hc-adaptive-20261209/README.md)) |
| Release gate (`79c3dcb57`, previous pin — dual-arch `fn_attn_fused8` prefill, Phase 1 `sm_120` Cold-Expert Offload + 16 GB 128K/256K DFlash2, opt-in Tier-2 B2 GDN `fp8_scaled`) | 6 commits atop `cabb6ad1`: stock RTX PRO 4500 32 GB (`200.0 W / 3,090 MHz`) `640/640` `KL=0.0`, **`+11.14%` 4K** / **`+8.95%` 16K** prefill ABBA, `32/32` `c=8` soak, `16K` NIAH PASS, Phase 1 Offload+DFlash2 `320/320` `KL=0.0` (`-6,959 MiB` VRAM), `--vision` HTTP 200; DGX Spark GB10 (`2,200 MHz` cap `nvidia-smi -lgc 0,2200`, `stock: false`) `640/640` `KL=0.0`, **`+4.39%` 4K** / **`+4.28%` 16K** prefill, `16K` NIAH PASS, `sm_121` offload refusal `48/48` PASS; 16 GB RTX 5060 Ti (`31.16 GiB` RAM, 3.00 bpw + DFlash2 + Offload) `64K` `191.5 tok/s` / `128K` `175.6 tok/s` (default `rtx-16gb`) / `256K` `168.1 tok/s` code + `256K` NIAH PASS (`>= 32 GB` RAM + `TF_FLASHNEXT_PLE_HOLD=mapped`; `rtx-16gb-no-offload` for 16 GB RAM hosts); opt-in Tier-2 B2 GDN `fp8_scaled + FP32_MASK=32767` strictly OFF by default (`1.56x` smaller state, B2 KL PASS 4/4); `0` new spills / `0 B` stack ([release receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/blackwell-fitq-rc-79c3dcb57-offload-fused8-fp8s-20261209/README.md), [16 GB receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtx5060ti-16gb-fitq-3p00-offload-dflash2-20261209/README.md)) |
| Release gate (`cabb6ad1`, previous pin — host-only `TF_DFLASH2_SUFFIX=1` matcher tuning, preserved in active pin `3accfe344`) | Host-only `zig/src/families/flashnext/drafts.zig` tuning (`WAYS=16`, `DEFAULT_MIN_MATCH=6`, `DEFAULT_MAX_MATCH=128`, 5-bucket `>=48` prior `q=0.985`, `0` CUDA kernel edits, `9/9` unit tests PASS) on DGX Spark GB10 (`sm_121`, `2,200 MHz` GPU clock limit `nvidia-smi -lgc 0,2200`, `stock: false`, 4.00 bpw `4067a980` + pinned `DFlash2-FITQ-6.00bpw` `47406efe`): `0/2,024` greedy mismatches × `7` arms (`KL=0.0`), Tier-2 exact PASS, `0%` OFF-path overhead (`+0.51%` all), `+20.43%` `structured_json_repeat` (`635.50 tok/s`, `+5.24%` vs `ce031fa2` ON), `+13.18%` `structured`, `+15.57%` `code_edit_rename` (`556.20 tok/s`), `+1.18%` `cold_conv` recovery vs `ce031fa2` ON ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-fitq-suffix-tune-cabb6ad1e-20261209/README.md)) |
| Release gate (`ce031fa2`, previous pin — FITQ `--vision`, preserved in active pin `3accfe344`) | Dual-arch FITQ `--vision` support (`sm_120` + `sm_121`, `4.00 bpw` + FITQ-6 DFlash2): RTX 5090 (`450.00 W` cap vs `600 W` default, max SM `3,105 MHz`) & DGX Spark GB10 (`3,003 MHz` unthrottled; earlier GB10 speed receipts used `2,200 MHz` limit) — single & multi-image HTTP 200 (plain & DFlash2 byte-identical, `1.72x`–`1.98x` faster), `640/640` `KL=0.0` text parity, `262,144` live auto-window headroom, `0` spills / `0 B` stack ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/blackwell-fitq-vision-ce031fa2f-dualarch-20261209/README.md)). 7 Blackwell auto-headroom presets (`context = auto` up to `262,144` against `TENSORFOLD_MEMORY_RESERVE_GIB`, default `TF_DFLASH2_SUFFIX=1` in `tools/start.sh` (serving and `--bench`, explicit `TF_DFLASH2_SUFFIX=0` opt-out); [presets receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/blackwell-fitq-high-context-presets-34263ee0d-20261208/README.md)) |
| Release gate (`526fd92a`, previous pin) | `sm_120 >= 64 SMs` BF16 GDN prefill pipeline (`4.00 bpw` + pinned `DFlash2-FITQ-6.00bpw`, `16` touched kernels `0` spills / `0 B` stack): RTX PRO 6000 (`sm_120`, 188 SMs, stock `600 W / 3,090 MHz`: `24/24` / `640/640` exact `KL=0`, `4K` prefill `26,230.1 tok/s` `-12.50%` TTFT / `+14.29%`, `32K` prefill `24,730.3 tok/s` `-10.24%` TTFT / `+11.41%`, `6/6` `32K`/`128K` retrieval exact [`128K` `5.27 s` `-10.6%`], `df2_c1` `prose 307.2 (+3.63% above) / code 523.0 (+2.33%) / conv 430.7 (+7.79%) / structured 449.0 (+6.73% above)`, `df2_c4` neutral `-0.63%`, `df2_c8` `+1.81%`, `0` below, `512/512` `c=64` soak `1,115.3 tok/s`, `0` graph failures; [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtxpro6000-fitq-rc-526fd92a0-qualify-20261208/README.md)); 48-SM DGX Spark (`sm_121`) stays on the exact unchanged `fn_gdn_chain_tpr_short_kh48_bf16` kernel from `34263ee0`; 82-SM RTX PRO 4500 (`sm_120`, stock `200 W`) pre-verified on this kernel (`-6.33%` 4K / `-6.30%` 16K TTFT, `640/640` `KL=0`) |
| Release gate (`34263ee0`, previous pin) | Tri-GPU + RTX 5090 release qualify (`4.00 bpw` + pinned `DFlash2-FITQ-6.00bpw`, including `@Droptops` PRs #1–#3, `0` spills / `0 B` stack across `102` kernels): RTX PRO 6000 (`sm_120`, 188 SMs, stock `600 W / 3,090 MHz`, `policy=rowcost, skip_ingest=true, plain_streams=9`: `640/640` + `512/512` exact `KL=0`, `df2_c1` `code 544.2 / prose 302.4 / conv 407.0 / structured 441.0`, `df2_c8` `code 1,535.8`, `4K` prefill `22,769.9 tok/s`, `c=64` soak `1,092.2 tok/s`; [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtxpro6000-fitq-rc-34263ee0d-qualify-20261208/README.md)), DGX Spark GB10 (`sm_121a`, 48 SMs, `2,200 MHz` GPU clock limit `nvidia-smi -lgc 0,2200`, not stock clocks: `640/640` + `512/512` exact `KL=0`, `df2_c1` `code 121.2 / prose 95.5 / conv 110.4 / structured 136.7`, `4K` prefill `-7.31%` TTFT; [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-fitq-rc-34263ee0d-qualify-20261208/README.md)), RTX PRO 4500 (`sm_120`, 82 SMs, stock `200 W / 3,090 MHz`, `policy=legacy, skip_ingest=false, plain_streams=5`: `640/640` `KL=0`, `0/0` `c=8` graph captures; [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtxpro4500-fitq-rc-34263ee0d-confirm-20261208/README.md)), and RTX 5090 (`sm_120`, 170 SMs, `450 W` power limit disclosed, not stock `600 W`: `640/640` `KL=0`, `0/24` regressions, `c=8 4K` `code +14.17%`; [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtx5090-fitq-rc-34263ee0d-confirm-20261208/README.md)) |
| Release gate (`0eb16f75`, previous pin) | Dual-arch release qualify on RTX PRO 6000 (`sm_120`, stock `600 W / 3,090 MHz`, `4.00 bpw` + pinned `DFlash2-FITQ-6.00bpw`, vs `376c1fd8`: `24/24` / `640/640` tok exact `KL=0`, `23/24` cold ABBA cells strictly `above` / `0` `below`, `df2_c1` `+45.15%` `code 457.5`, `df2_c8` `+23.98%` `code 1,445.9`, `4K` prefill `22,192 tok/s`, `c=64` soak `1,114.25 tok/s`; [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtxpro6000-fitq-rc-0eb16f752-qualify-20261208/README.md)) and DGX Spark GB10 (`sm_121a`, `2,200 MHz` GPU clock limit `nvidia-smi -lgc 0,2200`, not stock clocks, `4.00 bpw` + pinned `DFlash2-FITQ-6.00bpw`, vs `ff17165d`: `24/24` / `640/640` exact `KL=0`, `20/20` ABBA cells bit-exact / `0/20` below, `df2_c1` `code 131.6`, `4K` prefill `+13.31%`; [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-fitq-rc-0eb16f752-qualify-20261208/README.md)); DGX Spark GB10 `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9` preset (`0eb16f752`, `4.00 bpw` + `DFlash2-FITQ-6.00bpw`, `2,200 MHz` GPU clock limit): `512/512` exact (`KL=0`), `c=8` at `4K` **`+23.94%`** primary mean / **`+25.79%`** median (`prose +17.10%` `232.3`, `code +25.09%` `247.9`, `conv +29.70%` `253.7`, `structured +42.43%` `283.2` tok/s; E2E `+10.78%..+25.55%`), `0` `c=1`/`c=4`/`c=16` regressions ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-fitq-df2-plain-streams9-0eb16f752-20261208/README.md)) |
| Release gate (`ff17165d`, previous pin) | Dual-arch release qualify on RTX PRO 6000 (`sm_120`, stock `600 W / 3,090 MHz`, `4.00 bpw` + pinned `DFlash2-FITQ-6.00bpw`: `24/24` / `640/640` tok exact `KL=0`, `24/24` cold ABBA cells strictly `above`, `df2_c1` `code 509.5`, `df2_c8` `code 1,627.4`; [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtxpro6000-fitq-rc-ff17165dc-qualify-20261208/README.md)) and DGX Spark GB10 (`sm_121a`, `2,200 MHz` GPU clock limit `nvidia-smi -lgc 300,2200`, not stock clocks; Stage 1 `4.00 bpw` `24/24` / `640/640` exact, Stages 2–4 `5.00 bpw` `33846eb9` `16/16` ABBA cells bit-exact / `0/16` below; [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-fitq-rc-ff17165dc-qualify-20261208/README.md)) |
| Release gate (`376c1fd8`, previous pin — 6.00 bpw sweep) | RTX PRO 6000 (`sm_120`, stock `600 W / 3,090 MHz`), 6.00 & 4.00 bpw: `1,940/1,940` streams / `139,008` tok exact (`KL=0`), `80/80` ABBA cells mean `+45.28%`, `0` graph failures ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtxpro6000-fitq-b11-376c1fd8d-qualify-20261207/README.md)); DGX Spark GB10 (`sm_121a`, `2,200 MHz` GPU clock limit `nvidia-smi -lgc 300,2200`, 4.00 bpw `out-r4096` + pinned `DFlash2-FITQ-6.00bpw`): `34,464/34,464` tok exact (`KL=0`), `0` new `ptxas -v` spills ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-fitq-b11-376c1fd8d-qualify-20261207/README.md)) |
| Release gate (`b17dea4a`, previous 6.00 bpw baseline) | RTX PRO 6000 (`sm_120`, stock `600 W / 3,090 MHz`), 6.00 & 4.00 bpw: `1,968/1,968` streams / `141,312` tok exact (`KL=0`), `80/80` ABBA cells mean `+7.26%`, `0` graph failures ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtxpro6000-fitq-b5-b6-b17dea4a8-qualify-20261207/README.md)) |
| Release gate (`0892d1ae`, previous pin) | Strict 400-token streams, DFlash2 vs plain, exact token IDs, TensorFold `0892d1ae`: DGX Spark 234/234 ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-n1-cell1-speed-20261206/README.md)), RTX PRO 6000 234/234 ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtxpro6000-fitq-6p00-0892d1ae-cell2-20261206/README.md)), RTX 5090 at 147,456 tokens 234/234 ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtx5090-fitq-6p00-0892d1ae-cell3-20261206/README.md)), RTX PRO 4500 plain decode 10/10 streams identical to `76055ac6` ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtxpro4500-cell6-speed-20261206/README.md)). See the [recipes README](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ#release-gate) |
| Gates | `fitq verify` PASS (32,196 tensors, all payload hashes OK), quantizer settings kept private, TensorFold admit 205 groups / 0 refused, greedy parity plain = DFlash2 6/6, solo = c=6 concurrent 6/6 ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-n6-fitq-6p00-r4096-20261205/README.md)) |

## Accuracy vs BF16 (all tiers)

`fitq eval` against the local BF16 checkpoint with identical token IDs on both sides. **Corpus v1**: the FITQ built-in 6-domain held-out set (chat, code, math, multilingual, structured, tools), 32 × 2,048 = 65,504 predictions, A8 activation route. The 4.00 and 6.00 bpw evals share the byte-identical token stream (`ids_sha256 ac6f8078…`); 3.50 bpw used the same default set and settings. The refreshed 5.00 bpw (`547bafe7`) row marked `*` was evaluated on a separate paired 48-doc panel (see note below).

| Tier | Size | Forward KL | Top-1 | Top-5 | HC flips (p ≥ 0.9) | PPL FITQ vs BF16 | Card-resident | Receipt |
|---|---:|---:|---:|---:|---:|---|---:|---|
| **6.00 bpw** + MTP | **48.41 GB** | **0.01596\*** | **95.82 %** | **99.92 %** | **1 (0.006 %)** | **3.544 vs 3.550** | **25.29 GiB** | [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/fitq-6p00-ab93977e-refresh-20261209/README.md) |
| [5.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-5.00bpw) + MTP | 44.17 GB | 0.01922\* | 95.40 % | 99.91 % | 4 (0.024 %) | 3.548 vs 3.549 | 21.35 GiB | [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/fitq-5p00-547bafe7-refresh-20261208/README.md) |
| [4.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw) (v1.0.3) | 39.96 GB | 0.021874† | 95.33 % | — | 63 | — | 17.01 GiB | [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/fitq-4p00-1197886d-refresh-20261211/README.md) |
| [3.50 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-3.50bpw) + MTP | 37.93 GB | 0.05186 | 92.76 % | 99.58 % | 44 (0.133 %) | 3.799 vs 3.809 | 15.12 GiB | [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-n6-fitq-3p50-42d29304-20261204/README.md) |
| [3.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-3.00bpw) (16 GB text-only) | 35.82 GB | 0.09213 | 90.04 % | 99.19 % | 86 (0.259 %) | 3.801 vs 3.810 | 13.15 GiB | [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/fitq-3p00-df298e22-16gb-serve-20261208/README.md) |

*\*Paired 48-doc (32,005-token) Corpus v1 `fitq eval-compare` panels (separate from the earlier single-pack 4.00 / 3.50 / 3.00 rows): `ab93977e` beat prior `6.00 bpw` `7f11e5a3` (legacy Corpus v1 KL `0.02479`) by `-6.28%` (`0.017029 -> 0.015959`, Wilcoxon `p=0.00052`, `36/48` improved, `3 -> 1` HC flips, `0` `t2`/`t2p5`/`t3`/`t3p5` experts, MTP `packed4` included, `--vision omit` text-only); `547bafe7` beat prior `5.00 bpw` `33846eb9` by `-14.99%` (`0.02260 -> 0.01922`, `10 -> 4` HC flips).*

Multilingual is the weakest domain at every tier (on corpus v1: KL 0.069 / 0.105 / 0.143 / 0.249 at 6.00 / 4.00 / 3.50 / 3.00 bpw, 3.50 bpw multilingual top-1 83.6 %, 3.00 bpw 78.0 %; on the paired 48-doc panel for 5.00 bpw `547bafe7`: KL 0.04755 vs 0.05412 on prior `33846eb9`). Perplexity stays within ±0.3 % of BF16 for every tier. Note: `3.00 bpw` is a low-bit 16 GB budget tier served text-only by default for VRAM headroom (FITQ `--vision` is supported on pinned TensorFold `3accfe344`).

## Speed

All DGX Spark runs used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`). RTX 5090 runs used a 450 W power limit (default 600 W). The other RTX cards had no clock or power limit configured. Greedy, FP8 KV, prompt cache off, calibrated 8K prompts, 400 output tokens unless noted. Cells are **code / prose / structured** tok/s. "DFlash2" in the first two tables is the RadixArk BF16 drafter.

### RTX PRO 6000 Blackwell 96 GB (`sm_120`), prior 6.00 bpw (`7f11e5a3…`), measured on TensorFold `376c1fd8` ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtxpro6000-fitq-b11-376c1fd8d-qualify-20261207/README.md))

Stock `600 W / 3,090 MHz` clocks, greedy (`T=0`), `--context 8192 --parallel 64 --no-thinking --prompt-cache-gib 0`, 1,024-token prompts, FITQ-6 DFlash2 drafter (`47406efe…`). Stream decode tok/s (mean of `B1`/`B2` arms). Cells are **prose / code / conv / structured**.

| Mode | c=1 | c=8 | c=16 | c=32 | c=64 |
|---|---|---|---|---|---|
| Plain | 178.0 / 179.3 / 179.4 / 179.5 | 1,016.4 / **1,086.1** / 1,039.0 / 1,047.6 | **1,111.5** / **1,100.8** / 897.4 / 1,051.6 | 889.9 / 880.3 / 902.4 / 967.1 | 974.5 / 926.1 / 959.7 / 960.0 |
| FITQ-6 DFlash2 | 185.0 / **298.8** / 220.0 / 252.8 | 807.0 / 943.4 / 894.9 / 949.0 | 782.9 / 954.1 / 824.7 / 938.1 | 726.4 / 790.0 / 748.1 / 791.8 | 708.9 / 773.5 / 688.1 / 789.4 |

### RTX PRO 6000 Blackwell 96 GB (`sm_120`), 4.00 bpw (historical `e8d655b38`, BF16 drafter, [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/qwen4-35b-a3b-fitq-4p0-rtxpro6000-sm120.md))

| Mode | c=1 decode | c=4 aggregate | c=8 aggregate | 128K c=1 decode | Peak VRAM (8K×8 / 128K×1) |
|---|---|---|---|---|---|
| Plain | 149.6 / 148.7 / 148.5 | 296.8 / 295.9 / 296.4 | **361.8 / 362.7 / 363.3** | 144.7 / 144.8 / 144.6 | 22.2 GB / 25.8 GB |
| DFlash2 | **242.4 / 191.6 / 205.0** | 310.4 / 302.3 / 295.4 | 355.9 / 338.0 / 335.1 | **232.8 / 195.5 / 229.0** | 26.0 GB / 27.2 GB |

### DGX Spark GB10, 121 GiB unified (`sm_121`)

| Tier | Plain c=1 | DFlash2 c=1 | Plain c=8 agg | DFlash2 c=8 agg | 128K c=1 code plain / DFlash2 |
|---|---|---|---|---|---|
| 6.00 bpw ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-n6-fitq-6p00-r4096-20261205/README.md)) | 49.8 / 49.4 / 49.2 | 68.0 / 61.5 / 67.2 | 90.9 / 93.1 / 93.0 | 95.0 / 92.4 / 91.9 | 47.3 / 73.2 |
| [5.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-5.00bpw) (prior `33846eb9`, [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-n5-fitq-5p00-r4096-mtp-serve-20261204/README.md)) | 51.5 / 51.4 / 51.2 | 75.3 / 57.9 / 66.2 | 91.8 / 90.8 / 91.2 | 95.6 / 90.0 / 88.8 | not measured |
| 4.00 bpw ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/qwen4-35b-a3b-fitq-4p0-gb10-n2-d8eedb.md)) | 53.6 / 53.7 / 53.8 | 76.5 / 65.7 / 62.7 | 87.4 / 86.9 / 86.9 ¹ | 90.6 / 85.4 / 83.5 ¹ | 39.2 / 73.5 |
| [3.50 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-3.50bpw) ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-n6-fitq-3p50-42d29304-20261204/README.md)) ² | 57.0 / — / 56.7 | 77.7 / — / 66.4 | — | — | not measured |

¹ End-to-end aggregate including prefill. ² 200 output tokens; c=8 cells at that length are prefill-dominated and omitted.

### 6.00 bpw on DGX Spark GB10 (`sm_121`), TensorFold `0892d1ae`, per workload

2,200 MHz GPU clock limit (`nvidia-smi -lgc`). Prior 6.00 bpw `model.fitq` (`7f11e5a3…`), the FITQ-6 drafter (`47406efe…`), greedy decoding, 8,192-token context, calibrated prompts, 256 output tokens, 3 reps, c=1, median stream decode tok/s, mean of two cold runs per mode. DFlash2 output equals plain output token for token on the strict panel (234/234), so these are lossless ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-n1-cell1-speed-20261206/README.md)).

| Workload | Plain c=1 | DFlash2 c=1 |
|---|---:|---:|
| Code | 49.38 | **74.00** |
| Prose | 49.12 | **60.27** |
| Conversation | 49.10 | **63.11** |
| Structured | 49.14 | **58.22** |

RTX PRO 6000 6.00 bpw speeds (TensorFold `376c1fd8`) are published above; 6.00 bpw speed numbers are not yet published for the RTX 5090 or RTX PRO 4500. The 6.00 bpw row in the table above was measured on an earlier engine commit.

### FITQ-6 DFlash2 drafter vs BF16 drafter (DGX Spark, engine `dd2cfe0a`)

Matched cold A1→B1→B2→A2 runs, exactly 8,192 input IDs, pooled over code / prose / structured; every greedy integer token ID matched the plain target.

| Target | BF16 drafter c=1 | **FITQ-6 drafter c=1** | Δ c=1 (95 % CI) | Δ c=4 / c=8 |
|---|---:|---:|---|---|
| 4.00 bpw ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-n2-dflash2-fitq-6bpw-self-quant-20261204/README.md), 128 out) | 69.58 | **75.17** | **+7.76 %** (+3.47 to +9.01) | +2.72 % / +1.56 % |
| 5.00 bpw (400 out) † | 68.25 | 71.37 | +4.58 % (+4.16 to +6.83) | +0.82 % / +0.84 % |
| 6.00 bpw (128 out) † | 66.57 | 69.66 | +4.54 % (+3.43 to +5.45) | +1.16 % / +0.41 % |

† Measured with an earlier, independently produced t6 build of the same RadixArk drafter. On the 4.00 bpw target the two t6 builds measured +7.62 % and +7.76 % on the same host, binary and target.

**Serving recipe:** On TensorFold `526fd92a` (and `34263ee0`), `>112`-SM `sm_120` cards (RTX PRO 6000, RTX 5090) automatically select `policy=rowcost, skip_ingest=true, plain_streams=9` in-engine ([526fd92a PRO 6000 receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtxpro6000-fitq-rc-526fd92a0-qualify-20261208/README.md), [34263ee0 PRO 6000 receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtxpro6000-fitq-rc-34263ee0d-qualify-20261208/README.md), [RTX 5090 receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtx5090-fitq-rc-34263ee0d-confirm-20261208/README.md)), while 82-SM RTX PRO 4500 stays at `policy=legacy, skip_ingest=false, plain_streams=5` ([PRO 4500 receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtxpro4500-fitq-rc-34263ee0d-confirm-20261208/README.md)). DGX Spark (`sm_121`) sets `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9` in presets to keep DFlash2 active through `c=8` at `4K` context ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-fitq-df2-plain-streams9-0eb16f752-20261208/README.md)). DFlash2 output is bit-identical to plain greedy decode on every tier.

## Which file for which card

| Memory | Pick | Why |
|---|---|---|
| **96 GB** (RTX PRO 6000 Blackwell) | **6.00 bpw** for quality, **4.00 bpw** for peak batched speed; + FITQ-6 drafter | 6.00 bpw (measured on `376c1fd8`): 25.30 GiB card-resident, 298.8 tok/s c=1 code (DFlash2), 1,111.5 tok/s c=16 plain (prose) / 1,100.8 (code), and 1,086.1 tok/s c=8 plain (code). 4.00 bpw (`526fd92a`, stock `600 W / 3,090 MHz`): 26,230.1 tok/s 4K prefill (`-12.50%` TTFT), 24,730.3 tok/s 32K prefill (`-10.24%` TTFT), `128K` retrieval `5.27 s`, 1,115.3 tok/s `c=64` soak; `34263ee0` matched-suite decode: 544.2 tok/s c=1 code / 302.4 prose (DFlash2), 1,535.8 tok/s c=8 code (DFlash2), 233.1 tok/s c=1 plain |
| **128 GB unified** (DGX Spark GB10) | **4.00 bpw + FITQ-6 drafter** (152.0 tok/s c=1 code / 105.8 prose on `b2e11b03e`, `2,200 MHz` cap) or **6.00 bpw** for quality | Every tier fits at 128K; decode is bandwidth-bound, so fewer bits decode faster |
| **32 GB** (RTX 5090, RTX PRO 4500) | **[5.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-5.00bpw)** + FITQ-6 drafter, or 6.00 bpw at the limits below | 5.00 bpw admitted with `--card-cap 32` at 21.35 GiB card-resident. 6.00 bpw is 25.30 GiB card-resident: RTX 5090 with drafts at a 147,456-token window, RTX PRO 4500 at 8,192 tokens, one request at a time, without drafts |
| **24 GB** | **[4.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw)** or **[3.50 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-3.50bpw)** | 3.50 bpw admitted with `--card-cap 24` at 15.12 GiB card-resident (16.69 GiB loaded) |
| **16 GB** (RTX 5060 Ti, RTX 5070 Ti) | **[3.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-3.00bpw)** (text-only, `--parallel 1 --no-drafts`) | 13.15 GiB card-resident; verified on RTX 5060 Ti 16 GB at 8K (`TF_FLASHNEXT_CHUNK=256`, `92.51` / `90.56 tok/s`) and 16K (`TF_FLASHNEXT_CHUNK=128`) |

6.00 bpw was served on a physical RTX 5090 and a physical RTX PRO 4500 (see Release gate). The remaining 32 GB and 24 GB rows rest on TensorFold's admission check and the device footprint measured on larger cards; they have not yet been served on a physical 32 GB or 24 GB card.

## Companion files (required)

TensorFold loads a model **folder**, not a bare `.fitq` file. Keep these files together:

- **Target repos:** `model.fitq`, `config.json`, **`tokenizer.json`**, **`chat_template.jinja`**, **`tokenizer_config.json`**. Without `tokenizer.json` the server refuses the folder (`UnsupportedModel`).
- **Drafter repo:** `drafter.fitq` **plus its sibling `config.json`** in the same directory. TensorFold reads the drafter architecture from `<dir>/config.json`; without it the load fails with `FileNotFound`.

Verify with `sha256sum -c` against the `.sha256` file shipped in each repo.

## Quick start

Everything below lives side by side in one working folder: the `TensorFold` checkout, the recipe repo (`Qwen4-TensorFold-FITQ`), `xgrammar` and the weights folders. Run every command from that folder.

Prerequisites on `PATH`: `zig` 0.17.0, `uv` (for `aktor-verify`) and the `hf` command from the `huggingface_hub` CLI (for example `pip install -U "huggingface_hub[cli]"`).

```sh
mkdir qwen4-fitq && cd qwen4-fitq

# 0. Zig 0.17.0, if you don't have it (x86_64 RTX cards and aarch64 DGX Spark)
curl -LO https://ziglang.org/download/0.17.0/zig-$(uname -m)-linux-0.17.0.tar.xz
tar xf zig-$(uname -m)-linux-0.17.0.tar.xz && export PATH="$PWD/zig-$(uname -m)-linux-0.17.0:$PATH"

# Engine (pinned): Zig 0.17.0 + CUDA 13.x; -Dsm=120 for RTX PRO 6000 / RTX 50-series, -Dsm=121 for DGX Spark
# -Dnvcc must be the nvcc of a CUDA 13 install; check it with `<path>/nvcc --version` and change the path if /usr/local/cuda points to another CUDA version.
git clone -b qwen4-fitq https://github.com/aktor-lab/TensorFold
git -C TensorFold checkout 3accfe344afd72063d806594301e9d293e14a0a8
git clone https://github.com/aktor-lab/Qwen4-TensorFold-FITQ   # recipes and aktor-verify manifests
(cd TensorFold && zig build native -Doptimize=safe -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=120 -p out)   # RTX PRO 6000 / RTX PRO 4500 / RTX 50-series
(cd TensorFold && zig build native -Doptimize=safe -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -p out)   # DGX Spark (GB10)

# Grammar library for structured output and forced tool calls (without it they return HTTP 400), into TensorFold/out/native/lib; same -Dsm as above.
git clone --branch v0.2.8 --recurse-submodules https://github.com/mlc-ai/xgrammar
(cd TensorFold && zig build grammar -Doptimize=safe -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=120 -Dxgrammar="$PWD/../xgrammar" -p out)   # RTX PRO 6000 / RTX PRO 4500 / RTX 50-series
(cd TensorFold && zig build grammar -Doptimize=safe -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -Dxgrammar="$PWD/../xgrammar" -p out)   # DGX Spark (GB10)

# Weights + drafter
hf download aktor-lab/Qwen4-35B-A3B-FITQ-6.00bpw --local-dir Qwen4-35B-A3B-FITQ-6.00bpw
hf download aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --local-dir Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw
```

Launch lines (OpenAI-compatible server on `127.0.0.1:8000`):

```sh
# RTX PRO 6000 (sm_120, 188 SMs): PLAIN_STREAMS=9 is also the automatic in-engine default on >112-SM sm_120 cards
TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9 ./TensorFold/out/native/bin/tensorfold-native serve Qwen4-35B-A3B-FITQ-6.00bpw --backend cuda --drafter Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --context 132096 --parallel 4 --kv-cache fp8 --host 127.0.0.1 --port 8000

# DGX Spark (sm_121): 8 slots x 16K (PLAIN_STREAMS=9 keeps DFlash2 active through c=8)
TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9 ./TensorFold/out/native/bin/tensorfold-native serve Qwen4-35B-A3B-FITQ-6.00bpw --backend cuda --drafter Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --context 16384 --parallel 8 --kv-cache fp8 --host 127.0.0.1 --port 8000

# RTX 5090 (32 GB, 170 SMs): drafts on, 147,456-token window, one request at a time
./TensorFold/out/native/bin/tensorfold-native serve Qwen4-35B-A3B-FITQ-6.00bpw --backend cuda --drafter Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --context 147456 --parallel 1 --kv-cache fp8 --host 127.0.0.1 --port 8000

# RTX PRO 4500 (32 GB, 82 SMs): 8,192-token window, one request at a time, no drafter
./TensorFold/out/native/bin/tensorfold-native serve Qwen4-35B-A3B-FITQ-6.00bpw --backend cuda --drafter off --context 8192 --parallel 1 --kv-cache fp8 --host 127.0.0.1 --port 8000
```

Add `--no-thinking` to disable the reasoning preamble. On TensorFold `526fd92a` (and `34263ee0`), `>112`-SM `sm_120` cards (RTX PRO 6000, RTX 5090) automatically select `policy=rowcost, skip_ingest=true, plain_streams=9` in-engine, while 82-SM RTX PRO 4500 stays at `policy=legacy, skip_ingest=false, plain_streams=5`. On DGX Spark (`sm_121`), `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9` keeps DFlash2 active through `c=8`.

### Optional / Opt-in Flags (Default OFF)

- **`TF_DFLASH2_SUFFIX=1` (exact `KL = 0.0`, default OFF):** Serving-only in-RAM hybrid suffix-draft fallback for DFlash2.
- **`TF_FLASHNEXT_GDN_STATE_DTYPE=fp16_scaled` (opt-in lossy, default OFF):** Per-head-row E8M0-scaled FP16 GDN recurrent state (default serving path stays exact `KL = 0.0`; measured `KL = 0.0145`, `+5.3%..+6.9%` on DGX Spark GB10 at `c=8..64`).

### Sampling parameters

What the pinned engine (`3accfe344`) takes on the Linux CUDA backend, read from its source:

- **`presence_penalty`, `frequency_penalty`:** send `0` or leave them out. This backend applies no penalties, so any nonzero value, including the `presence_penalty: 1.5` of the base model card's sampling values, is refused with HTTP 400. The engine checks the range -2 to 2 first, but on this backend only `0` passes.
- **`temperature`, `top_p`, `top_k`, `min_p`, `seed`:** accepted per request. `temperature: 0` decodes greedily, `top_k: 0` turns top-k off and `min_p` must be between 0 and 1.
- **`repetition_penalty`:** the chat and completion routes do not read it, so it has no effect.
- **The Qwen cards' values for non-thinking chat**, as the engine records them: send `temperature: 0.7`, `top_p: 0.8`, `top_k: 20` and no presence penalty. Sending the three values per request works too, or start the server with `--instruct-sampling temperature=0.7,top_p=0.8,top_k=20` (not listed in `serve --help`): thinking-off requests that send no sampling fields then use those values.
- **Fields you leave out** take their defaults from the model folder's `generation_config.json`. The 4.00 and 5.00 bpw repos ship `temperature: 1.0`, `top_p: 0.95`, `top_k: 20`, so a request without `temperature` is sampled: send `temperature: 0` for greedy. The serve flags `--temperature`, `--top-p`, `--top-k` and `--min-p` override these defaults.

## Credits & license

**Lasse (`Maxrio9` / [@lasse_ai](https://x.com/lasse_ai))** and **Niklas Lenz (`Nipale-ai` / [@niklaslenz_ai](https://x.com/niklaslenz_ai))** are equal co-authors of these quantizations, recipes, receipts and the TensorFold Qwen4 FITQ engine work.

- License: **Apache-2.0**. Base model: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B). Drafter source: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (its publisher states no licence; checked 2026-12-06).
- FITQ format and converter by Morrowmake, https://github.com/Morrowmake/fitq
- Engine: [TensorFold](https://github.com/ashhart/TensorFold) (Apache-2.0). FITQ support in the engine builds on Morrowmake's FITQ patch series (see the NOTICE file in the recipes repo). The Qwen4 work on top, the branch [`aktor-lab/TensorFold@qwen4-fitq`](https://github.com/aktor-lab/TensorFold/tree/qwen4-fitq), is by **Lasse (`Maxrio9` / [@lasse_ai](https://x.com/lasse_ai))** and **Niklas Lenz (`Nipale-ai` / [@niklaslenz_ai](https://x.com/niklaslenz_ai))**, credited equally, with external contributions by **`@Droptops`** (PRs #1–#3 landed in `34263ee0`).
- Full receipts, raw JSON and harness scripts: [github.com/aktor-lab/Qwen4-TensorFold-FITQ](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ).
