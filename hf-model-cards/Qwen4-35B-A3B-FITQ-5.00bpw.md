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

# Qwen4-35B-A3B · FITQ 5.00 bpw (TensorFold)

**[Recipes & receipts: aktor-lab/Qwen4-TensorFold-FITQ](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ)** · **[Engine: aktor-lab/TensorFold @ qwen4-fitq](https://github.com/aktor-lab/TensorFold/tree/qwen4-fitq)** · **[All models: huggingface.co/aktor-lab](https://huggingface.co/aktor-lab)**

By **Lasse (`Maxrio9` / [@lasse_ai](https://x.com/lasse_ai))** and **Niklas Lenz (`Nipale-ai` / [@niklaslenz_ai](https://x.com/niklaslenz_ai))**, equal co-authors. Apache-2.0.

FITQ (trellis) 5.00 bpw quantization of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) for NVIDIA Blackwell (`sm_120` RTX PRO 6000 / RTX PRO 4500 / RTX 50-series, `sm_121` DGX Spark), served by TensorFold at the pinned commit [`ce031fa2`](https://github.com/aktor-lab/TensorFold/commit/ce031fa2f7de1328e130b5156f2ced8bc6040b49).

The balanced tier, sized for 32 GB cards: 21.35 GiB of GPU-resident weights. With the FITQ-6 DFlash2 drafter, greedy output equals plain greedy decode on **156/156** 400-token streams (two drafter runs, 78 each), and a repeat plain run equals the first on 78/78 ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/fitq-5p00-strict-parity-dd2cfe0a-20261205/README.md)).

**Best for:** 32 GB cards (RTX 5090, RTX PRO 4500) and DGX Spark. Pair it with [`aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw) for speculative decoding.

## Files

This repo holds 15 files. TensorFold loads the folder, so download all of them.

| File | Value |
|---|---|
| `model.fitq` | 44,168,142,016 B (44.17 GB) |
| SHA-256 | `547bafe7a4d1104b020cd1391afa3641352a9fcb81c9441ff85cd4de6db8095f` |
| `weights_sha256` | `cd7c85d603a5301e91c1233421ae32a065bca438dd082e40e3ade90b193bcca0` |
| `fitq verify` | PASS (`32,672/32,672` payload hashes, `193,320,832` finite FP16 scales, `0` `t2`/`t2p5` experts vs `111 + 697` in prior `33846eb9`; [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/fitq-5p00-547bafe7-refresh-20261208/README.md)) |
| Model folder | `model.fitq`, `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, `tiktoken.model`, `chat_template.jinja`, `tokenization_qwen4.py`, `encoding_qwen4.py`, `qwen4_detector.py`, `processing_qwen4.py`, `preprocessor_config.json`, `processor_config.json`, `video_preprocessor_config.json`, `LICENSE` |
| `fitq_stats.json` | not shipped; the pinned engine `79c3dcb57` treats it as optional |
| Pack | r4096: every Hadamard input block ≤ 4,096, accepted by TensorFold unchanged |
| Card-resident (text trunk) | 21.35 GiB, admitted by `tf-fitq-admit --card-cap 32` (212 groups, 0 refused; TensorFold `e8d655b3` tool, [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-n5-fitq-5p00-r4096-mtp-serve-20261204/README.md)) |
| MTP | packed4 MTP head kept (528 packed t4 + 13 exact). It serves exactly but is slower than plain decode on TensorFold, so use the DFlash2 drafter |
| Engine | [`aktor-lab/TensorFold@c2211054`](https://github.com/aktor-lab/TensorFold/commit/3accfe344afd72063d806594301e9d293e14a0a8) (`qwen4-fitq` branch) |
| Release gate (`3accfe344`, active pin — Windows build fixes, `req_max_proposed` suffix telemetry & WebP DLL discovery) | Atop `8eb4bb5cd` (`b7826e404` `fn_int4.cu` `__restrict__` match with **`BYTE_IDENTICAL`** cubins on `sm_120a` & `sm_121a`; `e08353d02` portable single-rank Windows Zig 0.17 `sys` APIs + `req_max_proposed` in `TF_DFLASH2_SUFFIX_LOG=1`; `3accfe344` WebP DLL discovery + `docs/WINDOWS.md`; `0` `ptxas` spills on `fitq_dplan.cu`; `6/6` Zig host + Windows cross-compile/port tests PASS): **Linux-only server decode** on RTX 5090 (`450 W` power limit (disclosed), prior `v1.0.2` `4.00 bpw` pack `4067a980` + pinned `DFlash2-FITQ-6.00bpw` `47406efe`, no speed claim for newer `v1.0.3` `1197886d` pack): `--parallel 1` `req_max_proposed=127` (`6,284.92 tok/s` copy) vs `--parallel 2` `31` (`2,856.15 tok/s` copy) exact greedy token identity (`token_sha256` match), JPEG+WebP `--vision` HTTP 200, 8/8 4-workload (4 Plain + 4 DFlash2) exact greedy token identity (`token_sha256` match); Windows verified by cross-compilation & host tests only (no Windows speed claim) ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/blackwell-fitq-windows-suffix-3accfe344-20261212/README.md)) |
| Release gate (`8eb4bb5cd`, previous pin — `plain8_u1` PDL 2-half overlap + `NW=8` + 32-row quarter-block wave-fill) | Atop `1b61bf0da` (`fitq_dec.cu`, `fitq_t8_u1.cuh`, `fitq_rf.zig`; `0` `ptxas` spills / `0 B` stack across `6` entries on `sm_120a` & `sm_121a`): `8/8` (`1,024/1,024` tokens) exact `KL=0.0` across stock RTX PRO 6000 96 GB (`sm_120`, pinned `v1.0.3` `4.00 bpw` `1197886d` + `DFlash2-FITQ-6.00bpw` `47406efe` `c=1/4/8` ABBA, `16,404`/`32,757` long-ctx HTTP 200, `20/20` `c=4` soak `219.742 tok/s`; plus prior-pack `4067a980` `plain c=1` `+1.36%..+1.56%` `4/4` non-overlapping) and DGX Spark GB10 (`sm_121`, `2,200 MHz` operating SM clock cap disclosed, `stock: false`, prior pack `4067a980` + prior drafter `d93c0dcd`: `plain c=1` `code +2.663%`, `df2_hybrid c=1` neutral/positive) ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/blackwell-fitq-plain8-u1-pdl-qtr-8eb4bb5cd-20261212/README.md)) |
| Release gate (`1b61bf0da`, previous pin — dual-arch `widecopy-127`, host-only Zig, `KL=0.0`) | Atop `c2211054` (`0` `.cu`/`.cuh` diffs, `0` `ptxas` spills / `0 B` stack on `sm_120a` & `sm_121a`; byte-identical git tree `1c6818d2d375b2882f7fe44100a86b63f0ed6aa6` to measured candidate): widens lone-stream suffix copy windows up to `127` drafted tokens (`128` rows) on `sm_120 >= 80 SMs` single-slot and `sm_121` DGX Spark 16-slot via lazy shared `Wide` buffer (`~0.25 GiB`), guarded by `full_copy_streak >= 1`, `{31, 63, 127}` buckets, and `observeTime` guard — `0` parity mismatches (`KL=0.0`) across DGX Spark GB10 (`2,200 MHz` cap `stock: false`, verbatim copy `+51.92%` to `977.03 tok/s`, 171.7K `+41.31%` to `788.54`), RTX 5090 (`450 W` cap, `+26.29%..+98.0%` copy, 128K decode `+87.2%`), stock RTX PRO 4500 (`+40.38%` copy, `+55.57%` thinking copy), and stock RTX PRO 6000 (128K copy `+3.13%` E2E & multi-slot guard neutral) ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/blackwell-fitq-dualarch-widecopy-127-20261211/README.md)) |
| Release gate (`c2211054`, previous pin — `sm_120` `qmmf` prefill + strictly opt-in Phase 2 Cold-Expert Offload, preserved in active pin `3accfe344`) | Atop `b2e11b03e` (`0` `ptxas` spills / `0 B` stack on `sm_120a` & `sm_121a`; prior art `ashhart/TensorFold` `#1445`/`#1446`): stock RTX PRO 4500 32 GB (`sm_120`) `640/640` exact `KL=0.0`, `4K +0.92%` / `16K +0.72%` prefill, neutral/non-regressing decode (`M<=64` untouched), `6.3K` retrieval & soak PASS, and `12/12` Cold-Expert Offload `KL=0.0` non-regression (`24 GB DF2 +1.47%`, `16 GB DF2 +2.23%`, `16 GB plain +0.31%`) with Phase 1 async DMA defaults (`TF_FITQ_EXPERT_DPLAN=false`, `TF_FITQ_OFFLOAD_RATE_GUARD=false`); DGX Spark GB10 (`sm_121`, `2,200 MHz` cap, `stock: false`) `640/640` exact `KL=0.0`, `TF_FITQ_EXPERT_OFFLOAD=1` refused (`rc=1`, `sm_120`-only gate), 24-cell ABBA non-regression PASS (`sm_121` path unchanged; headline speeds stay verified `b2e11b03e` numbers) ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/blackwell-fitq-rc-c2211054-qmmf-offload-p2-20261210/README.md)) |
| Release gate (`b2e11b03e`, previous pin — fused HC prefill, `c=1` confidence-pruned DFlash2 tree verify, GB10 `sm_121` `c>=2` adaptive calibration) | 4 commits atop `79c3dcb57`: DGX Spark GB10 (`sm_121`, `2,200 MHz` GPU clock limit disclosed, `stock: false`, `4.00 bpw` + `DFlash2-FITQ-6.00bpw` + `TF_DFLASH2_SUFFIX=1`) `640/640` exact `KL=0.0`, `c=1` **`152.01` `code` (`+8.32%`) / `105.75` `prose` (`+9.08%`) / `101.95` `conv` (`+10.83%`) / `166.33` `structured` (`-0.57%`)** (mean `+5.94%`, 3/4 ABOVE), `c=4` **`+2.71%`** (4/4 ABOVE), `c=8` **`+1.77%`**, `4K` **`+9.74%`** (`4,566.2 tok/s`) / `32K` **`+12.50%`** (`5,802.5 tok/s`) prefill, `16K` NIAH & `c=8` soak PASS; stock RTX PRO 4500 32 GB (`sm_120`, 82 SMs, `200 W / 3,090 MHz`) `640/640` `KL=0.0`, `c=1` `conv +14.13%` / `structured +9.90%`, `c=8` **`code 1,049.19 tok/s` (`+11.82%`)**, `4K` `+2.39%` / `16K` `+2.31%` prefill, `16K` NIAH & `c=8` soak `32/32` PASS, Phase 1 Offload+DFlash2 `320/320` `KL=0.0` (`-6,795 MiB` VRAM), `--vision` HTTP 200 in `0.351 s`; `17/17` Zig tests, `0` new `ptxas` spills ([release receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/blackwell-fitq-rc-b2e11b03e-tree-hc-adaptive-20261209/README.md)) |
| Release gate (`79c3dcb57`, previous pin — dual-arch `fn_attn_fused8` prefill, Phase 1 `sm_120` Cold-Expert Offload + 16 GB 128K/256K DFlash2, opt-in Tier-2 B2 GDN `fp8_scaled`) | 6 commits atop `cabb6ad1`: stock RTX PRO 4500 32 GB (`200.0 W / 3,090 MHz`) `640/640` `KL=0.0`, **`+11.14%` 4K** / **`+8.95%` 16K** prefill ABBA, `32/32` `c=8` soak, `16K` NIAH PASS, Phase 1 Offload+DFlash2 `320/320` `KL=0.0` (`-6,959 MiB` VRAM), `--vision` HTTP 200; DGX Spark GB10 (`2,200 MHz` cap `nvidia-smi -lgc 0,2200`, `stock: false`) `640/640` `KL=0.0`, **`+4.39%` 4K** / **`+4.28%` 16K** prefill, `16K` NIAH PASS, `sm_121` offload refusal `48/48` PASS; 16 GB RTX 5060 Ti (`31.16 GiB` RAM, 3.00 bpw + DFlash2 + Offload) `64K` `191.5 tok/s` / `128K` `175.6 tok/s` (default `rtx-16gb`) / `256K` `168.1 tok/s` code + `256K` NIAH PASS (`>= 32 GB` RAM + `TF_FLASHNEXT_PLE_HOLD=mapped`; `rtx-16gb-no-offload` for 16 GB RAM hosts); opt-in Tier-2 B2 GDN `fp8_scaled + FP32_MASK=32767` strictly OFF by default (`1.56x` smaller state, B2 KL PASS 4/4); `0` new spills / `0 B` stack ([release receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/blackwell-fitq-rc-79c3dcb57-offload-fused8-fp8s-20261209/README.md), [16 GB receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtx5060ti-16gb-fitq-3p00-offload-dflash2-20261209/README.md)) |
| Release gate (`cabb6ad1`, previous pin — host-only `TF_DFLASH2_SUFFIX=1` matcher tuning, preserved in active pin `3accfe344`) | Host-only `zig/src/families/flashnext/drafts.zig` tuning (`WAYS=16`, `DEFAULT_MIN_MATCH=6`, `DEFAULT_MAX_MATCH=128`, 5-bucket `>=48` prior `q=0.985`, `0` CUDA kernel edits, `9/9` unit tests PASS) on DGX Spark GB10 (`sm_121`, `2,200 MHz` GPU clock limit `nvidia-smi -lgc 0,2200`, `stock: false`, 4.00 bpw `4067a980` + pinned `DFlash2-FITQ-6.00bpw` `47406efe`): `0/2,024` greedy mismatches × `7` arms (`KL=0.0`), Tier-2 exact PASS, `0%` OFF-path overhead (`+0.51%` all), `+20.43%` `structured_json_repeat` (`635.50 tok/s`, `+5.24%` vs `ce031fa2` ON), `+13.18%` `structured`, `+15.57%` `code_edit_rename` (`556.20 tok/s`), `+1.18%` `cold_conv` recovery vs `ce031fa2` ON ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-fitq-suffix-tune-cabb6ad1e-20261209/README.md)) |
| Release gate (`ce031fa2`, previous pin — FITQ `--vision`, preserved in active pin `3accfe344`) | Dual-arch FITQ `--vision` support (`sm_120` + `sm_121`, `4.00 bpw` + FITQ-6 DFlash2): RTX 5090 (`450.00 W` cap vs `600 W` default, max SM `3,105 MHz`) & DGX Spark GB10 (`3,003 MHz` unthrottled; earlier GB10 speed receipts used `2,200 MHz` limit) — single & multi-image HTTP 200 (plain & DFlash2 byte-identical, `1.72x`–`1.98x` faster), `640/640` `KL=0.0` text parity, `262,144` live auto-window headroom, `0` spills / `0 B` stack ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/blackwell-fitq-vision-ce031fa2f-dualarch-20261209/README.md)). 7 Blackwell auto-headroom presets (`context = auto` up to `262,144` against `TENSORFOLD_MEMORY_RESERVE_GIB`, default `TF_DFLASH2_SUFFIX=1` in `tools/start.sh` (serving and `--bench`, explicit `TF_DFLASH2_SUFFIX=0` opt-out); [presets receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/blackwell-fitq-high-context-presets-34263ee0d-20261208/README.md)) |
| Release gate (`526fd92a`, previous pin) | `sm_120 >= 64 SMs` BF16 GDN prefill pipeline (`4.00 bpw` + pinned `DFlash2-FITQ-6.00bpw`, `16` touched kernels `0` spills / `0 B` stack): RTX PRO 6000 (`sm_120`, 188 SMs, stock `600 W / 3,090 MHz`: `24/24` / `640/640` exact `KL=0`, `4K` prefill `26,230.1 tok/s` `-12.50%` TTFT / `+14.29%`, `32K` prefill `24,730.3 tok/s` `-10.24%` TTFT / `+11.41%`, `6/6` `32K`/`128K` retrieval exact [`128K` `5.27 s` `-10.6%`], `df2_c1` `prose 307.2 (+3.63% above) / code 523.0 (+2.33%) / conv 430.7 (+7.79%) / structured 449.0 (+6.73% above)`, `df2_c4` neutral `-0.63%`, `df2_c8` `+1.81%`, `0` below, `512/512` `c=64` soak `1,115.3 tok/s`, `0` graph failures; [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtxpro6000-fitq-rc-526fd92a0-qualify-20261208/README.md)); 48-SM DGX Spark (`sm_121`) stays on the exact unchanged `fn_gdn_chain_tpr_short_kh48_bf16` kernel from `34263ee0`; 82-SM RTX PRO 4500 (`sm_120`, stock `200 W`) pre-verified on this kernel (`-6.33%` 4K / `-6.30%` 16K TTFT, `640/640` `KL=0`) |
| Release gate (`34263ee0`, previous pin) | Tri-GPU + RTX 5090 release qualify (`4.00 bpw` + pinned `DFlash2-FITQ-6.00bpw`, including `@Droptops` PRs #1–#3, `0` spills / `0 B` stack across `102` kernels): RTX PRO 6000 (`sm_120`, 188 SMs, stock `600 W / 3,090 MHz`, `policy=rowcost, skip_ingest=true, plain_streams=9`: `640/640` + `512/512` exact `KL=0`, `df2_c1` `code 544.2 / prose 302.4`, `df2_c8` `code 1,535.8`, `4K` prefill `22,769.9 tok/s`, `c=64` soak `1,092.2 tok/s`; [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtxpro6000-fitq-rc-34263ee0d-qualify-20261208/README.md)), DGX Spark GB10 (`sm_121a`, 48 SMs, `2,200 MHz` GPU clock limit `nvidia-smi -lgc 0,2200`, not stock clocks: `640/640` + `512/512` exact `KL=0`, `df2_c1` `code 121.2 / prose 95.5`, `4K` prefill `-7.31%` TTFT; [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-fitq-rc-34263ee0d-qualify-20261208/README.md)), RTX PRO 4500 (`sm_120`, 82 SMs, stock `200 W / 3,090 MHz`, `policy=legacy, skip_ingest=false, plain_streams=5`: `640/640` `KL=0`, `0/0` `c=8` graph captures; [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtxpro4500-fitq-rc-34263ee0d-confirm-20261208/README.md)), and RTX 5090 (`sm_120`, 170 SMs, `450 W` power limit disclosed, not stock `600 W`: `640/640` `KL=0`, `0/24` regressions, `c=8 4K` `code +14.17%`; [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtx5090-fitq-rc-34263ee0d-confirm-20261208/README.md)) |
| Release gate (`0eb16f75`, previous pin) | RTX PRO 6000 (`sm_120`, stock `600 W / 3,090 MHz`, `4.00 bpw` + pinned `DFlash2-FITQ-6.00bpw`, vs `376c1fd8`): `24/24` / `640/640` tok exact (`KL=0`), `23/24` cold ABBA cells strictly `above` / `0` `below` (`df2_c1` `+45.15%` `code 457.5`, `df2_c8` `+23.98%` `code 1,445.9`, `4K` prefill `22,192 tok/s`, `c=64` soak `1,114.25 tok/s`; [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtxpro6000-fitq-rc-0eb16f752-qualify-20261208/README.md)); DGX Spark GB10 (`sm_121a`, `2,200 MHz` GPU clock limit `nvidia-smi -lgc 0,2200`, not stock clocks, `4.00 bpw` + pinned `DFlash2-FITQ-6.00bpw`, vs `ff17165d`): `24/24` / `640/640` tok exact (`KL=0`), `20/20` ABBA cells bit-exact / `0/20` below (`plain_c1` `+5.82%` `58.5`, `df2_c1` `+4.35%` `code 131.6`, `4K` prefill `-11.75%` TTFT / `+13.31%`), `4/4` retrieval exact, `48/48` `c=8` soak clean ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-fitq-rc-0eb16f752-qualify-20261208/README.md)); DGX Spark GB10 `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9` preset (`0eb16f752`, `4.00 bpw` + `DFlash2-FITQ-6.00bpw`, `2,200 MHz` GPU clock limit): `512/512` exact (`KL=0`), `c=8` at `4K` **`+23.94%`** primary mean / **`+25.79%`** median (`prose +17.10%` `232.3`, `code +25.09%` `247.9`, `conv +29.70%` `253.7`, `structured +42.43%` `283.2` tok/s; E2E `+10.78%..+25.55%`), `0` `c=1`/`c=4`/`c=16` regressions ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-fitq-df2-plain-streams9-0eb16f752-20261208/README.md)) |
| Release gate (`ff17165d`, previous pin — `5.00 bpw` GB10 reference) | DGX Spark GB10 (`sm_121a`, `2,200 MHz` GPU clock limit `nvidia-smi -lgc 300,2200`, not stock clocks; `5.00 bpw` `33846eb9` + pinned `DFlash2-FITQ-6.00bpw`): `16/16` ABBA cells bit-exact / `0/16` below (`df2_c1` warm-A2 `+20.46%` / raw `+70.79%` `prose 70.0 / code 96.4 / conv 66.1 / structured 157.4`, `df2_c8` warm-A2 `+9.61%` `261.6` primary mean / `code 284.2`, `plain_c1` `+3.57%` `50.3`, `plain_c8` `+2.51%` `135.1`), `4/4` retrieval exact, `48/48` `c=8` soak clean, `0` spills across `108` `flashnext_hc.cu` kernels ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-fitq-rc-ff17165dc-qualify-20261208/README.md)); RTX PRO 6000 (`sm_120`, stock `600 W / 3,090 MHz`, `4.00 bpw` + pinned `DFlash2-FITQ-6.00bpw`): `24/24` / `640/640` tok exact (`KL=0`), `24/24` cold ABBA cells strictly `above` (`df2_c1` `code 509.5`, `df2_c8` `code 1,627.4`) ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtxpro6000-fitq-rc-ff17165dc-qualify-20261208/README.md)) |
| Release gate (`376c1fd8`, previous pin) | Engine verified on RTX PRO 6000 (`sm_120`, stock `600 W / 3,090 MHz`, 4.00 & 6.00 bpw, `1,940/1,940` streams `KL=0`, `4K`/`32K` TTFT `-38.3% / -38.7%`; [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtxpro6000-fitq-b11-376c1fd8d-qualify-20261207/README.md)) and DGX Spark GB10 (`sm_121a`, `2,200 MHz` GPU clock limit `nvidia-smi -lgc 300,2200`, 4.00 bpw `out-r4096` + pinned `DFlash2-FITQ-6.00bpw`, `34,464/34,464` tok `KL=0`; [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-fitq-b11-376c1fd8d-qualify-20261207/README.md)) |
| Release gate (`251bf834c`, `547bafe7` refresh) | RTX PRO 6000 (`sm_120`, stock `600 W / 3,090 MHz`, HF-pinned FITQ-6 drafter `47406efe`): `8/8` clean loads, `0` graph failures, peak VRAM `31,160 MiB`, `72/72` streams / `10,240/10,240` tok exact (`DF2 == plain`); DGX Spark GB10 (`sm_121a`, `2,200 MHz` GPU clock limit `nvidia-smi -lgc 300,2200`, drafter `d93c0dcd`): `10/10` clean loads, `0` graph failures, `640/640` tok exact (`DF2 == plain`) ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/fitq-5p00-547bafe7-refresh-20261208/README.md)) |
| Release gate (`b17dea4a`, prior `33846eb9` GB10 parity) | DGX Spark GB10 (`sm_121a`, `2,200 MHz` GPU clock limit `nvidia-smi -lgc 300,2200`): `168/168` streams / `34,816` tok exact (`KL=0`, `c=1/16/64`, plain & FITQ-6 DFlash2), `84/84` DF2 == plain, `0` new `ptxas -v` spills across `+13` new kernels, `0` graph failures (`-2,860` decode graph nodes at `c=64`) ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-fitq-b5-b6-b17dea4a8-parity-20261207/README.md)) |

Check the download with `sha256sum model.fitq` against the value above.

## Accuracy vs BF16, per domain

Paired `fitq eval-compare` of this `model.fitq` (`547bafe7…`) against the prior `5.00 bpw` pack (`33846eb9…`) and the BF16 checkpoint across **48 held-out documents (`32,005` scored tokens)**, `A8` activation route, BF16 reference execution ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/fitq-5p00-547bafe7-refresh-20261208/README.md)).

| Domain | Prior `33846eb9` KL | Refreshed `547bafe7` KL | Pooled Δ | Win / Loss (docs) |
|---|---:|---:|---:|---:|
| Chat (conversation) | 0.01522 | **0.01212** | **-20.35 %** | 8/0 |
| Code | 0.00925 | **0.00684** | **-26.10 %** | 6/2 |
| Math | 0.01017 | **0.00915** | **-9.99 %** | 4/4 |
| Structured | 0.02913 | **0.02284** | **-21.59 %** | 5/3 |
| Tools | 0.02350 | 0.02366 | +0.69 % pooled / **-21.72 %** macro | 4/4 |
| Multilingual | 0.05412 | **0.04755** (weakest domain, as at every tier) | **-12.15 %** | 7/1 |

Over all six domains (`32,005` scored tokens): pooled forward KL **`0.019215`** (vs `0.022604` on prior `33846eb9`, **`-14.99 %`**, 95% CI `[-20.41%, -9.18%]`, Wilcoxon `W=310.0, p=0.00378`, `34/48` improved), macro forward KL `0.022373` (`-17.63 %`), top-1 agreement **95.40 %** (`+0.51 pp`), top-5 **99.91 %** (`+0.03 pp`), high-confidence flips (p ≥ 0.9) **4 (0.024 %)** (down from 10 / 0.061 %, `-60 %`), perplexity **3.5483** vs **3.5488** for BF16 (`-0.014 %`).

Other tiers for comparison (`6.00`, `4.00`, `3.50`, and `3.00` bpw on the earlier single-pack corpus v1 panel; `5.00` bpw `547bafe7` on the paired 48-doc panel):

| Tier | Size | Forward KL | Top-1 | Top-5 | Card-resident | Receipt |
|---|---:|---:|---:|---:|---:|---|
| [6.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-6.00bpw) + MTP | 48.41 GB | 0.01596\* | 95.82 % | 99.92 % | 25.29 GiB | [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/fitq-6p00-ab93977e-refresh-20261209/README.md) |
| **5.00 bpw (this repo)** | **44.17 GB** | **0.01922\*** | **95.40 %** | **99.91 %** | **21.35 GiB** | [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/fitq-5p00-547bafe7-refresh-20261208/README.md) |
| [4.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw) (v1.0.3) | 39.96 GB | 0.021874† | 95.33 % | — | 17.01 GiB | [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/fitq-4p00-1197886d-refresh-20261211/README.md) |
| [3.50 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-3.50bpw) | 37.93 GB | 0.05186 | 92.76 % | 99.58 % | 15.12 GiB | [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-n6-fitq-3p50-42d29304-20261204/README.md) |
| [3.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-3.00bpw) (16 GB text-only) | 35.82 GB | 0.09213 | 90.04 % | 99.19 % | 13.15 GiB | [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/fitq-3p00-df298e22-16gb-serve-20261208/README.md) |

*\*`547bafe7` was measured on a paired 48-doc (32,005-token) panel where it beat prior `5.00 bpw` `33846eb9` by `-14.99%` (`0.02260 -> 0.01922`, `10 -> 4` HC flips) — not directly comparable to the earlier single-pack corpus v1 panel used for the `6.00`, `4.00`, `3.50`, and `3.00` rows. `3.00 bpw` is a low-bit 16 GB budget tier served text-only by default for VRAM headroom (FITQ `--vision` is supported on pinned TensorFold `3accfe344`).*

## Speed on DGX Spark GB10 (`sm_121a`), previous pin TensorFold `ff17165d` (prior `33846eb9` pack + pinned `DFlash2-FITQ-6.00bpw`), per workload

DGX Spark GB10 (`sm_121a`) with a **`2,200 MHz` GPU clock limit** (`nvidia-smi -lgc 300,2200`, max SM `3,003 MHz`, not stock clocks), greedy (`T=0`), lossless (`16/16` ABBA cells bit-exact, `0/16` below; `4/4` factual retrieval exact; `48/48` `c=8` soak clean). Stream decode tok/s (mean of `B1`/`B2` arms) on `5.00 bpw` (`33846eb9…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`), TensorFold `ff17165d` ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-fitq-rc-ff17165dc-qualify-20261208/README.md)).

| Mode | c=1 (`prose / code / conv / structured`) | c=8 (`prose / code / conv / structured`) |
|---|---|---|
| Plain (default MTP) | 52.1 / 48.9 / 49.9 / 57.4 (`50.3` primary mean, `+3.57%`) | 142.3 / 131.1 / 132.1 / 129.8 (`135.1` primary mean, `+2.51%`) |
| FITQ-6 DFlash2 | 70.0 / **96.4** / 66.1 / 157.4 (warm-A2 `+20.46%` / raw `+70.79%`) | 243.7 / **284.2** / 256.9 / 414.1 (`261.6` primary mean, warm-A2 `+9.61%`) |

## Serve gates for refreshed `547bafe7` (RTX PRO 6000 & DGX Spark GB10, TensorFold `251bf834c`)

Quick ABBA serve gates comparing this refreshed `model.fitq` (`547bafe7…`) against prior `33846eb9…` on identical TensorFold `251bf834c` ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/fitq-5p00-547bafe7-refresh-20261208/README.md)):

- **RTX PRO 6000 Blackwell (`sm_120`, stock `600 W / 3,090 MHz`, HF-pinned FITQ-6 drafter `47406efe`):** `8/8` clean loads, `0` CUDA graph capture failures, peak VRAM `31,160 MiB`, `72/72` streams / `10,240/10,240` tokens exact greedy parity (`DF2 == plain`). Plain (`--drafter off`) `c=1`: `-3.30%..-5.30%` vs prior `33846eb9` (`prose 172.80 -> 166.27`, `code 173.99 -> 168.16`, `conv 173.88 -> 168.14`, `structured 176.56 -> 167.20` tok/s, reflecting elimination of `t2`/`t2p5` experts); plain `c=8` iso-speed (`+0.48%` mean). DFlash2 `c=1` remains `+12.5%..+53.3%` faster than plain; vs prior `33846eb9`, `prose -1.78%`, `code -18.97%` (`318.1 -> 257.8`, single-prompt greedy acceptance shift `2.71 -> 2.22` tok/rnd), `conv -8.94%`, `structured +0.78%`; `c=8` `+1.08%` mean.
- **DGX Spark GB10 (`sm_121a`, `2,200 MHz` GPU clock limit via `nvidia-smi -lgc 300,2200`, max SM `3,003 MHz`, not stock clocks; drafter `d93c0dcd`):** `10/10` clean loads, `0` graph failures, `640/640` tokens exact greedy parity (`DF2 == plain`). Plain `c=1` `+0.68%` (`50.75 -> 51.10` tok/s), plain `c=8` E2E `-0.44%`; DFlash2 `c=1` `+0.50%` mean stream / `+0.73%` E2E (`prose +13.88%`, `code +8.40%`, `conv +1.38%`, `structured -15.85%`), `c=8` `+8.42%` stream / `+1.01%` E2E (`prose +4.59%`, `code +5.83%`, `conv +32.87%`, `structured -5.04%`).

## Speed on RTX 5090 32 GB (`sm_120`, historical prior `33846eb9`), per workload

All DGX Spark runs used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`). RTX 5090 runs used a 450 W power limit (default 600 W). The other RTX cards had no clock or power limit configured.

Physical RTX 5090 (32,607 MiB), stock clocks, power limit 450 W (default 600 W), greedy, FP8 KV, prompt cache off. Calibrated 8K prompts (8,207–8,285 tokens), 256 output tokens, 3 reps per cell, server `--context 16384 --parallel 8`. Decode-stage tok/s, summed over streams at c>1. Measured on the prior `5.00 bpw` pack (`33846eb9…`), the FITQ-6 DFlash2 drafter (`47406efe…`) and TensorFold **`dd2cfe0a`** (binary `5632eedc…`) ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtx5090-fitq-5p00-dd2cfe0a-20261205/README.md)).

| Workload | Plain c=1 | DFlash2 c=1 | Plain c=4 | DFlash2 c=4 | Plain c=8 | DFlash2 c=8 |
|---|---:|---:|---:|---:|---:|---:|
| Code | 182.0 | **262.4** | 285.0 | **313.3** | **320.4** | 315.8 |
| Prose | 180.5 | **215.1** | 281.3 | **289.8** | **316.5** | 307.0 |
| Conversation | 181.1 | **234.2** | 280.1 | **290.7** | **314.2** | 306.8 |
| Structured | 181.2 | **247.7** | 281.4 | **286.4** | **316.9** | 308.5 |

- **Parity:** DFlash2 = plain on 7/7 prompts (integer token IDs, up to 128 tokens); repeat and concurrent vs solo 7/7. The 400-token strict check was run on DGX Spark (below), not on this card.
- **Largest context:** `--context 262144 --parallel 1` with the drafter loads (262,144 is the engine's window cap for this model). A 258K-token prompt was served at a peak of **30,074 MiB** on the whole GPU, 20.1 s TTFT; decode with the drafter 297.1 / 203.3 / 216.3 / 284.3 tok/s (code / prose / conv / structured, 1 rep).
- **Peak VRAM** at 16K × 8: 26,932 MiB plain, 28,516 MiB with the drafter. The launch line below (32K × 2 with the drafter) peaked at 25,662 MiB.
- At 8 streams plain decode is faster than DFlash2 on every workload (−1.4 % to −3.0 %).

## Speed and parity on DGX Spark (historical prior `33846eb9`), per workload

DGX Spark GB10 (`sm_121`) with a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`), greedy, FP8 KV, prompt cache off, exactly 8,192 input IDs and 400 output IDs per request. Aggregate decode tok/s, median of 4 samples per cell, from matched cold runs (plain → DFlash2 → DFlash2 → plain). Measured on the prior `5.00 bpw` pack (`33846eb9…`), the FITQ-6 DFlash2 drafter (`47406efe…`) and TensorFold `dd2cfe0a` (binary `b7919e54…`); the earlier pin `76055ac6` added only a loader change on top of `dd2cfe0a` ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/fitq-5p00-strict-parity-dd2cfe0a-20261205/README.md)).

| Workload | Plain c=1 | DFlash2 c=1 | Plain c=4 agg | DFlash2 c=4 agg | Plain c=8 agg | DFlash2 c=8 agg |
|---|---:|---:|---:|---:|---:|---:|
| Code | 52.13 | **90.84** | 85.61 | **101.20** | 100.20 | **111.72** |
| Prose | 52.11 | **57.76** | 87.25 | **88.72** | **101.68** | 98.50 |
| Structured | 52.18 | **71.14** | 85.88 | **92.10** | 99.46 | **100.84** |

Conversation (multi-turn chat) was not speed-tested; its quality is the Chat row above.

The drafter gain depends strongly on the workload: at c=1 it is +74 % on code, +36 % on structured output and +11 % on prose. At 8 streams prose decodes faster without drafts.

**Exact parity:** in the same runs, all 234 streams of the two DFlash2 arms and the second plain arm (93,600 output IDs) equal the first plain arm token for token. A separate 128-token panel at c=1/4/8 gave DFlash2 = plain on 48/48 requests, and concurrent output equal to solo output.

The 5.00 bpw tier has not been speed-tested on an RTX PRO 4500 yet; RTX PRO 6000 serve-gate results for `547bafe7` are reported above.

**Serving recipe:** On TensorFold `526fd92a` (and `34263ee0`), `>112`-SM `sm_120` cards (RTX PRO 6000, RTX 5090) automatically select `policy=rowcost, skip_ingest=true, plain_streams=9` in-engine ([526fd92a PRO 6000 receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtxpro6000-fitq-rc-526fd92a0-qualify-20261208/README.md), [34263ee0 PRO 6000 receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtxpro6000-fitq-rc-34263ee0d-qualify-20261208/README.md), [RTX 5090 receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtx5090-fitq-rc-34263ee0d-confirm-20261208/README.md)), while 82-SM RTX PRO 4500 stays at `policy=legacy, skip_ingest=false, plain_streams=5` ([PRO 4500 receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtxpro4500-fitq-rc-34263ee0d-confirm-20261208/README.md)). DGX Spark (`sm_121`) sets `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9` in presets to keep DFlash2 active through `c=8` at `4K` context ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-fitq-df2-plain-streams9-0eb16f752-20261208/README.md)).

## Which card

| Memory | Fit |
|---|---|
| **32 GB** (RTX 5090, RTX PRO 4500) | Served on a physical RTX 5090 up to a 262,144-token context (peak 30,074 MiB); the launch line below (32K context, 2 slots) peaked at 25,662 MiB |
| **128 GB unified** (DGX Spark GB10) | Measured above at 8 slots × 16K context: peak server memory 21.4 GiB, at least 66.7 GiB still available. 128K context was not measured on this tier |
| **96 GB** (RTX PRO 6000 Blackwell) | Serve-gated on `547bafe7` (`8/8` clean loads, `0` graph failures, `31,160 MiB` peak VRAM, `72/72` exact parity; [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/fitq-5p00-547bafe7-refresh-20261208/README.md)); for full throughput cards see [4.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw) (`526fd92a` / `34263ee0`) and [6.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-6.00bpw) (`376c1fd8`) |

The RTX PRO 4500 (also 32 GB) has not been tested with 5.00 bpw; the fit there rests on the RTX 5090 footprint and TensorFold's admission check.

## Quick start

Everything below lives side by side in one working folder: the `TensorFold` checkout, the recipe repo (`Qwen4-TensorFold-FITQ`), `xgrammar` and the weights folders. Run every command from that folder.

Prerequisites on `PATH`: `zig` 0.17.0, `uv` (for `aktor-verify`) and the `hf` command from the `huggingface_hub` CLI (for example `pip install -U "huggingface_hub[cli]"`).

```sh
mkdir qwen4-fitq && cd qwen4-fitq

# 0. Zig 0.17.0, if you don't have it (x86_64 RTX cards and aarch64 DGX Spark)
curl -LO https://ziglang.org/download/0.17.0/zig-$(uname -m)-linux-0.17.0.tar.xz
tar xf zig-$(uname -m)-linux-0.17.0.tar.xz && export PATH="$PWD/zig-$(uname -m)-linux-0.17.0:$PATH"

# 1. Engine (pinned): Zig 0.17.0 + CUDA 13.x. Run the build line for your card.
# -Dnvcc must be the nvcc of a CUDA 13 install; check it with `<path>/nvcc --version` and change the path if /usr/local/cuda points to another CUDA version.
git clone -b qwen4-fitq https://github.com/aktor-lab/TensorFold
git -C TensorFold checkout 3accfe344afd72063d806594301e9d293e14a0a8
git clone https://github.com/aktor-lab/Qwen4-TensorFold-FITQ   # recipes and aktor-verify manifests
(cd TensorFold && zig build native -Doptimize=safe -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=120 -p out)   # RTX PRO 6000 / RTX PRO 4500 / RTX 50-series
(cd TensorFold && zig build native -Doptimize=safe -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -p out)   # DGX Spark (GB10)

# Grammar library for structured output and forced tool calls (without it they return HTTP 400), into TensorFold/out/native/lib.
git clone --branch v0.2.8 --recurse-submodules https://github.com/mlc-ai/xgrammar
(cd TensorFold && zig build grammar -Doptimize=safe -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=120 -Dxgrammar="$PWD/../xgrammar" -p out)   # RTX PRO 6000 / RTX PRO 4500 / RTX 50-series
(cd TensorFold && zig build grammar -Doptimize=safe -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -Dxgrammar="$PWD/../xgrammar" -p out)   # DGX Spark (GB10)

# 2. Weights + drafter
hf download aktor-lab/Qwen4-35B-A3B-FITQ-5.00bpw --local-dir Qwen4-35B-A3B-FITQ-5.00bpw
hf download aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --local-dir Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw
```

Launch (OpenAI-compatible server on `127.0.0.1:8000`):

```sh
# 32 GB (sm_120): 5.00 bpw + drafter (170-SM RTX 5090 defaults to plain_streams=9 / rowcost; 82-SM RTX PRO 4500 defaults to plain_streams=5 / legacy)
./TensorFold/out/native/bin/tensorfold-native serve Qwen4-35B-A3B-FITQ-5.00bpw --backend cuda --drafter Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --context 32768 --parallel 2 --kv-cache fp8 --host 127.0.0.1 --port 8000

# DGX Spark (sm_121): 5.00 bpw + drafter (PLAIN_STREAMS=9 keeps DFlash2 active through c=8)
TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9 ./TensorFold/out/native/bin/tensorfold-native serve Qwen4-35B-A3B-FITQ-5.00bpw --backend cuda --drafter Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --context 32768 --parallel 8 --kv-cache fp8 --host 127.0.0.1 --port 8000
```

Add `--no-thinking` to disable the reasoning preamble. On TensorFold `526fd92a` (and `34263ee0`), `>112`-SM `sm_120` cards (RTX PRO 6000, RTX 5090) automatically select `policy=rowcost, skip_ingest=true, plain_streams=9` in-engine, while 82-SM RTX PRO 4500 stays at `policy=legacy, skip_ingest=false, plain_streams=5`. On DGX Spark (`sm_121`), `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9` keeps DFlash2 active through `c=8`.

### Optional / Opt-in Flags (Default OFF)

- **`TF_DFLASH2_SUFFIX=1` (exact `KL = 0.0`, default OFF):** Serving-only in-RAM hybrid suffix-draft fallback for DFlash2.
- **`TF_FLASHNEXT_GDN_STATE_DTYPE=fp16_scaled` (opt-in lossy, default OFF):** Per-head-row E8M0-scaled FP16 GDN recurrent state (default serving path stays exact `KL = 0.0`; measured `KL = 0.0145`, `+5.3%..+6.9%` on DGX Spark GB10 at `c=8..64`).

Hosts with little system RAM (e.g. 32 GB): prefix the launch command with `TF_FLASHNEXT_PLE_HOLD=mapped`. By default (`TF_FLASHNEXT_PLE_HOLD` unset) a single-process server always copies the 20.8 GB PLE n-gram table into anonymous memory, however much `/dev/shm` has free; only a multi-rank server (`--tp 2`) shares it through `/dev/shm`; `mapped` reads the same bytes from the page cache ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/fitq-optional-stats-rtxpro4500-sm120-20261205/README.md)).

The drafter folder needs `drafter.fitq` and its sibling `config.json`; without `config.json` the load fails with `FileNotFound`.

### Sampling parameters

What the pinned engine (`3accfe344`) takes on the Linux CUDA backend, read from its source:

- **`presence_penalty`, `frequency_penalty`:** send `0` or leave them out. This backend applies no penalties, so any nonzero value, including the `presence_penalty: 1.5` of the base model card's sampling values, is refused with HTTP 400. The engine checks the range -2 to 2 first, but on this backend only `0` passes.
- **`temperature`, `top_p`, `top_k`, `min_p`, `seed`:** accepted per request. `temperature: 0` decodes greedily, `top_k: 0` turns top-k off and `min_p` must be between 0 and 1.
- **`repetition_penalty`:** the chat and completion routes do not read it, so it has no effect.
- **The Qwen cards' values for non-thinking chat**, as the engine records them: send `temperature: 0.7`, `top_p: 0.8`, `top_k: 20` and no presence penalty. Sending the three values per request works too, or start the server with `--instruct-sampling temperature=0.7,top_p=0.8,top_k=20` (not listed in `serve --help`): thinking-off requests that send no sampling fields then use those values.
- **Fields you leave out** take their defaults from the model folder's `generation_config.json`. The 4.00 and 5.00 bpw repos ship `temperature: 1.0`, `top_p: 0.95`, `top_k: 20`, so a request without `temperature` is sampled: send `temperature: 0` for greedy. The serve flags `--temperature`, `--top-p`, `--top-k` and `--min-p` override these defaults.

### Verify your setup

With the server running, [aktor-verify](https://github.com/aktor-lab/aktor-verify) measures it locally and checks `model.fitq` against the SHA-256 above (`verified` on a match). The recipe manifest comes from the recipes repo cloned in the first step. Open a second terminal in the same working folder:

```sh
uvx --from git+https://github.com/aktor-lab/aktor-verify@v0.1.6 aktor-verify \
  --url http://127.0.0.1:8000/v1 --recipe ./Qwen4-TensorFold-FITQ/aktor/qwen4-fitq-5.00bpw.aktor.json \
  --engine-version 3accfe34 --weights Qwen4-35B-A3B-FITQ-5.00bpw/model.fitq --yes
```

The 5.00 bpw manifest has no expected range or reference values yet (neither DGX Spark nor RTX), so the run reports its numbers, the sanity checks and the weights check without a range check.

## Credits & license

**Lasse (`Maxrio9` / [@lasse_ai](https://x.com/lasse_ai))** and **Niklas Lenz (`Nipale-ai` / [@niklaslenz_ai](https://x.com/niklaslenz_ai))** are equal co-authors of these quantizations, recipes, receipts and the TensorFold Qwen4 FITQ engine work.

- License: **Apache-2.0**. Base model: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B). Drafter source: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (its publisher states no licence; checked 2026-12-06).
- FITQ format and converter by Morrowmake, https://github.com/Morrowmake/fitq
- Engine: [TensorFold](https://github.com/ashhart/TensorFold) (Apache-2.0). FITQ support in the engine builds on Morrowmake's FITQ patch series (see the NOTICE file in the recipes repo). The Qwen4 work on top, the branch [`aktor-lab/TensorFold@qwen4-fitq`](https://github.com/aktor-lab/TensorFold/tree/qwen4-fitq), is by **Lasse (`Maxrio9` / [@lasse_ai](https://x.com/lasse_ai))** and **Niklas Lenz (`Nipale-ai` / [@niklaslenz_ai](https://x.com/niklaslenz_ai))**, credited equally, with external contributions by **`@Droptops`** (PRs #1–#3 landed in `34263ee0`).
- Full receipts, raw JSON and harness scripts: [github.com/aktor-lab/Qwen4-TensorFold-FITQ](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ).
