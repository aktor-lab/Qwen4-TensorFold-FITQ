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

# Qwen4-35B-A3B · FITQ 3.00 bpw (TensorFold)

**[Recipes & receipts: aktor-lab/Qwen4-TensorFold-FITQ](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ)** · **[Engine: aktor-lab/TensorFold @ qwen4-fitq](https://github.com/aktor-lab/TensorFold/tree/qwen4-fitq)** · **[All models: huggingface.co/aktor-lab](https://huggingface.co/aktor-lab)**

By **Lasse (`Maxrio9` / [@lasse_ai](https://x.com/lasse_ai))** and **Niklas Lenz (`Nipale-ai` / [@niklaslenz_ai](https://x.com/niklaslenz_ai))**, equal co-authors. Apache-2.0.

FITQ (trellis) 3.00 bpw quantization of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) for 16 GB NVIDIA Blackwell GPUs (`sm_120` RTX 5060 Ti / RTX 5070 Ti), served **text-only** by TensorFold at the pinned commit [`ce031fa2`](https://github.com/aktor-lab/TensorFold/commit/ce031fa2f7de1328e130b5156f2ced8bc6040b49) (16 GB serve receipt below measured on `376c1fd8d`).

The 16 GB budget tier: **13.15 GiB** (`13.145 GiB`) card-resident text weights + **20.8 GB** host-backed `int8row` PLE, verified on an RTX 5060 Ti 16 GB (`sm_120`, stock clocks) at **92.51 tok/s** (short greedy) and **90.56 tok/s** (6.5K greedy) at `8K` context (`14,578 / 16,311 MiB` VRAM, `1,273 MiB` free), with a `16K` context ceiling (`14,484 / 16,311 MiB` VRAM). Forward KL **0.092133** nats/token vs BF16, **90.04 %** top-1, **99.19 %** top-5, PPL 3.801 vs 3.810 ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/fitq-3p00-df298e22-16gb-serve-20261208/README.md)).

**Best for:** 16 GB Blackwell cards (`--preset rtx-16gb` speed default: 128K + FITQ-6 DFlash2 with Cold-Expert Offload at controlled `170.19`/`135.13` cold, `199.04`/`142.65` warm tok/s, `>= 32 GB` system RAM; or `--preset rtx-16gb-no-offload` for 16 GB RAM hosts at `16K` `--no-drafts`). For higher quality on 16 GB cards (`>= 32 GB` RAM), use [4.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw) with `--preset rtx-16gb-quality` (`CHUNK=512` + `0.75 GiB` res: **`1.72×` faster cold TTFT**, `116.35`/`84.02` cold, `145.94`/`98.45` warm tok/s; [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtx5060ti-16gb-fitq-cold-warm-chunk512-20261211/README.md)) — multilingual is notably weaker at 3.00 bpw (KL `0.248597`, top-1 `78.04%`).

> **Important disclosures (read before serving):**
> 1. **Provenance:** `model.fitq` SHA-256 `df298e22776cac6b178872786564c80300b58b57398c94fdc6f43a6e0cf7fe62` (`35.82 GB` / `35,815,336,640` B), `r4096` (every Hadamard input block ≤ 4,096), `13.15 GiB` card-resident trunk + `20.8 GB` host-backed `int8row` PLE.
> 2. **Eval scope & low-bit tier:** `fitq eval` measures language transformer weights and excludes `int8row` PLE table quantization error and `int8` vision encoder error; `3.00 bpw` is a low-bit 16 GB budget tier below `3.50` / `4.00 bpw`.
> 3. **Verified 16 GB flags (TensorFold `376c1fd8d`):** `--context 8192 --parallel 1 --no-drafts` with `TF_FLASHNEXT_CHUNK=256`; `16K` ceiling with `TF_FLASHNEXT_CHUNK=128 --context 16384 --parallel 1 --no-drafts`. `parallel=4/8` and `32K` do not fit under the default `1.0 GiB` reserve; `MTP` / speculative drafts are off.
> 4. **Vision note:** FITQ `--vision` is supported on pinned TensorFold `3accfe344` (single & multi-image HTTP 200, plain & DFlash2, `640/640` `KL=0.0` text parity, `262,144` live auto-window headroom; [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/blackwell-fitq-vision-ce031fa2f-dualarch-20261209/README.md)). On 16 GB cards, the `rtx-16gb` preset serves text-only by default to preserve VRAM headroom.

## Files

| File | Value |
|---|---|
| `model.fitq` | 35,815,336,640 B (35.82 GB) |
| SHA-256 | `df298e22776cac6b178872786564c80300b58b57398c94fdc6f43a6e0cf7fe62` |
| Payload digest | `weights_sha256` `ad07130bfd367d20646af05d5cfd60818d92c66aa282ae54a32dce8c410638fe` |
| Pack | `r4096`: every Hadamard input block ≤ 4,096 (83 hyper-connection read-out tensors capped from 8,192 to 4,096), accepted by TensorFold unchanged |
| Card-resident (text trunk) | 13.15 GiB (`13.145 GiB`) text GPU weights + 20.8 GB (`20,800,471,040` B) host-backed `int8row` PLE + `int8` vision weights embedded |
| Companion files | `config.json`, `tokenizer.json`, `chat_template.jinja`, `tokenizer_config.json`, `tiktoken.model`, `generation_config.json` |
| Verification | `fitq verify --write-sha256` PASS across all 33,166 tensors (`33,166` payload hashes verified, `194,287,600` FP16 scales finite, `0` errors) |
| Release gate (`3accfe344`, active pin — Windows build fixes, `req_max_proposed` suffix telemetry & WebP DLL discovery) | Atop `8eb4bb5cd` (`b7826e404` `fn_int4.cu` `__restrict__` match with **`BYTE_IDENTICAL`** cubins on `sm_120a` & `sm_121a`; `e08353d02` portable single-rank Windows Zig 0.17 `sys` APIs + `req_max_proposed` in `TF_DFLASH2_SUFFIX_LOG=1`; `3accfe344` WebP DLL discovery + `docs/WINDOWS.md`; `0` `ptxas` spills on `fitq_dplan.cu`; `6/6` Zig host + Windows cross-compile/port tests PASS): **Linux-only server decode** on RTX 5090 (`450 W` power limit (disclosed), prior `v1.0.2` `4.00 bpw` pack `4067a980` + pinned `DFlash2-FITQ-6.00bpw` `47406efe`, no speed claim for newer `v1.0.3` `1197886d` pack): `--parallel 1` `req_max_proposed=127` (`6,284.92 tok/s` copy) vs `--parallel 2` `31` (`2,856.15 tok/s` copy) exact greedy token identity (`token_sha256` match), JPEG+WebP `--vision` HTTP 200, 8/8 4-workload (4 Plain + 4 DFlash2) exact greedy token identity (`token_sha256` match); Windows verified by cross-compilation & host tests only (no Windows speed claim) ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/blackwell-fitq-windows-suffix-3accfe344-20261212/README.md)) |
| Release gate (`8eb4bb5cd`, previous pin — `plain8_u1` PDL 2-half overlap + `NW=8` + 32-row quarter-block wave-fill) | Atop `1b61bf0da` (`fitq_dec.cu`, `fitq_t8_u1.cuh`, `fitq_rf.zig`; `0` `ptxas` spills / `0 B` stack across `6` entries on `sm_120a` & `sm_121a`): `8/8` (`1,024/1,024` tokens) exact `KL=0.0` across stock RTX PRO 6000 96 GB (`sm_120`, pinned `v1.0.3` `4.00 bpw` `1197886d` + `DFlash2-FITQ-6.00bpw` `47406efe` `c=1/4/8` ABBA, `16,404`/`32,757` long-ctx HTTP 200, `20/20` `c=4` soak `219.742 tok/s`; plus prior-pack `4067a980` `plain c=1` `+1.36%..+1.56%` `4/4` non-overlapping) and DGX Spark GB10 (`sm_121`, `2,200 MHz` operating SM clock cap disclosed, `stock: false`, prior pack `4067a980` + prior drafter `d93c0dcd`: `plain c=1` `code +2.663%`, `df2_hybrid c=1` neutral/positive) ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/blackwell-fitq-plain8-u1-pdl-qtr-8eb4bb5cd-20261212/README.md)) |
| Release gate (`1b61bf0da`, previous pin — dual-arch `widecopy-127`, host-only Zig, `KL=0.0`) | Atop `c2211054` (`0` `.cu`/`.cuh` diffs, `0` `ptxas` spills / `0 B` stack on `sm_120a` & `sm_121a`; byte-identical git tree `1c6818d2d375b2882f7fe44100a86b63f0ed6aa6` to measured candidate): widens lone-stream suffix copy windows up to `127` drafted tokens (`128` rows) on `sm_120 >= 80 SMs` single-slot and `sm_121` DGX Spark 16-slot via lazy shared `Wide` buffer (`~0.25 GiB`), guarded by `full_copy_streak >= 1`, `{31, 63, 127}` buckets, and `observeTime` guard — `0` parity mismatches (`KL=0.0`) across DGX Spark GB10 (`2,200 MHz` cap `stock: false`, verbatim copy `+51.92%` to `977.03 tok/s`, 171.7K `+41.31%` to `788.54`), RTX 5090 (`450 W` cap, `+26.29%..+98.0%` copy, 128K decode `+87.2%`), stock RTX PRO 4500 (`+40.38%` copy, `+55.57%` thinking copy), and stock RTX PRO 6000 (128K copy `+3.13%` E2E & multi-slot guard neutral) ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/blackwell-fitq-dualarch-widecopy-127-20261211/README.md)) |
| Release gate (`c2211054`, previous pin — `sm_120` `qmmf` prefill + strictly opt-in Phase 2 Cold-Expert Offload, preserved in active pin `3accfe344`) | Atop `b2e11b03e` (`0` `ptxas` spills / `0 B` stack on `sm_120a` & `sm_121a`; prior art `ashhart/TensorFold` `#1445`/`#1446`): stock RTX PRO 4500 32 GB (`sm_120`) `640/640` exact `KL=0.0`, `4K +0.92%` / `16K +0.72%` prefill, neutral/non-regressing decode (`M<=64` untouched), `6.3K` retrieval & soak PASS, and `12/12` Cold-Expert Offload `KL=0.0` non-regression (`24 GB DF2 +1.47%`, `16 GB DF2 +2.23%`, `16 GB plain +0.31%`) with Phase 1 async DMA defaults (`TF_FITQ_EXPERT_DPLAN=false`, `TF_FITQ_OFFLOAD_RATE_GUARD=false`); DGX Spark GB10 (`sm_121`, `2,200 MHz` cap, `stock: false`) `640/640` exact `KL=0.0`, `TF_FITQ_EXPERT_OFFLOAD=1` refused (`rc=1`, `sm_120`-only gate), 24-cell ABBA non-regression PASS (`sm_121` path unchanged; headline speeds stay verified `b2e11b03e` numbers) ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/blackwell-fitq-rc-c2211054-qmmf-offload-p2-20261210/README.md)) |
| Release gate (`b2e11b03e`, previous pin — fused HC prefill, `c=1` confidence-pruned DFlash2 tree verify, GB10 `sm_121` `c>=2` adaptive calibration) | 4 commits atop `79c3dcb57`: DGX Spark GB10 (`sm_121`, `2,200 MHz` GPU clock limit disclosed, `stock: false`, `4.00 bpw` + `DFlash2-FITQ-6.00bpw` + `TF_DFLASH2_SUFFIX=1`) `640/640` exact `KL=0.0`, `c=1` **`152.01` `code` (`+8.32%`) / `105.75` `prose` (`+9.08%`) / `101.95` `conv` (`+10.83%`) / `166.33` `structured` (`-0.57%`)** (mean `+5.94%`, 3/4 ABOVE), `c=4` **`+2.71%`** (4/4 ABOVE), `c=8` **`+1.77%`**, `4K` **`+9.74%`** (`4,566.2 tok/s`) / `32K` **`+12.50%`** (`5,802.5 tok/s`) prefill, `16K` NIAH & `c=8` soak PASS; stock RTX PRO 4500 32 GB (`sm_120`, 82 SMs, `200 W / 3,090 MHz`) `640/640` `KL=0.0`, `c=1` `conv +14.13%` / `structured +9.90%`, `c=8` **`code 1,049.19 tok/s` (`+11.82%`)**, `4K` `+2.39%` / `16K` `+2.31%` prefill, `16K` NIAH & `c=8` soak `32/32` PASS, Phase 1 Offload+DFlash2 `320/320` `KL=0.0` (`-6,795 MiB` VRAM), `--vision` HTTP 200 in `0.351 s`; `17/17` Zig tests, `0` new `ptxas` spills ([release receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/blackwell-fitq-rc-b2e11b03e-tree-hc-adaptive-20261209/README.md)) |
| 16 GB Offload + DFlash2 (`1b61bf0da`, controlled cold/warm mapped-PLE) | RTX 5060 Ti 16 GB (`sm_120`, stock clocks, `31.16 GiB` RAM, default `1.0 GiB` reserve): `64K` `L=176` **`157.13`/`125.72`** cold (`221.49`/`152.41` warm, `2,319 MiB` min free), `128K` `L=160` **`170.19`/`135.13`** cold (`199.04`/`142.65` warm, `3,177 MiB` min free, default `rtx-16gb`), `128K` `L=168` (`0.5 GiB` res) **`184.42`/`144.09`** cold (`211.51`/`147.59` warm), `256K` `L=128` **`136.30`/`107.23`** cold (`160.42`/`120.05` warm, `4,737 MiB` min free, `256K` NIAH PASS `252,888` tok), exact `KL=0.0`, requires **`>= 32 GB` system RAM** (`+ TF_FLASHNEXT_PLE_HOLD=mapped`); on 16 GB RAM hosts use `--preset rtx-16gb-no-offload` ([controlled cold/warm receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtx5060ti-16gb-fitq-cold-warm-chunk512-20261211/README.md)) |
| 16 GB serve gate (`376c1fd8d`, all-on-card) | RTX 5060 Ti 16 GB (`sm_120`, stock clocks): 8K text serve PASS (`14,578 / 16,311 MiB` VRAM, `92.51` / `90.56 tok/s`), 16K context ceiling PASS (`14,484 / 16,311 MiB` VRAM) ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/fitq-3p00-df298e22-16gb-serve-20261208/README.md)); FITQ `--vision` is supported on pinned TensorFold `3accfe344` |

## Accuracy vs BF16

### 3.00 bpw per-domain breakdown

`fitq eval` against the local BF16 checkpoint on the 6-domain held-out set (`32 rows × 2,048 tok = 65,504` predictions, `A8` activation route, BF16 reference). Measures language transformer weights and excludes host-backed `int8row` PLE and `int8` vision encoder error.

| Domain | Tokens | Forward KL (mean) | Top-1 | HC flips (p ≥ 0.90) | dPPL |
|---|---:|---:|---:|---:|---:|
| `chat` | 12,282 | 0.090512 | 88.75 % | 0.331 % (16) | +0.63 % |
| `code` | 12,282 | 0.052636 | 94.64 % | 0.200 % (16) | −0.09 % |
| `math` | 10,235 | 0.054154 | 93.51 % | 0.176 % (11) | +0.18 % |
| `multilingual` (weakest domain) | 10,235 | 0.248597 | 78.04 % | 0.986 % (27) | −3.39 % |
| `structured` | 10,235 | 0.079606 | 89.32 % | 0.141 % (6) | +0.69 % |
| `tools` | 10,235 | 0.035516 | 95.33 % | 0.140 % (10) | +0.43 % |
| **Overall** | **65,504** | **0.092133** | **90.04 %** | **0.2589 % (86)** | **−0.23 % (3.801 vs 3.810)** |

### All tiers for comparison

`fitq eval` against the local BF16 checkpoint with identical token IDs on both sides. **Corpus v1**: the FITQ built-in 6-domain held-out set (chat, code, math, multilingual, structured, tools), 32 × 2,048 = 65,504 predictions, A8 activation route. The refreshed 5.00 bpw (`547bafe7`) row marked `*` was evaluated on a separate paired 48-doc panel (see note below).

| Tier | Size | Forward KL | Top-1 | Top-5 | HC flips (p ≥ 0.9) | PPL FITQ vs BF16 | Card-resident | Receipt |
|---|---:|---:|---:|---:|---:|---|---:|---|
| [6.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-6.00bpw) + MTP | 48.41 GB | 0.01596\* | 95.82 % | 99.92 % | 1 (0.006 %) | 3.544 vs 3.550 | 25.29 GiB | [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/fitq-6p00-ab93977e-refresh-20261209/README.md) |
| [5.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-5.00bpw) + MTP | 44.17 GB | 0.01922\* | 95.40 % | 99.91 % | 4 (0.024 %) | 3.548 vs 3.549 | 21.35 GiB | [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/fitq-5p00-547bafe7-refresh-20261208/README.md) |
| [4.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw) (v1.0.3) | 39.96 GB | 0.021874† | 95.33 % | — | 63 | — | 17.01 GiB | [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/fitq-4p00-1197886d-refresh-20261211/README.md) |
| [3.50 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-3.50bpw) + MTP | 37.93 GB | 0.05186 | 92.76 % | 99.58 % | 44 (0.133 %) | 3.799 vs 3.809 | 15.12 GiB | [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-n6-fitq-3p50-42d29304-20261204/README.md) |
| **3.00 bpw (this repo)** | **35.82 GB** | **0.09213** | **90.04 %** | **99.19 %** | **86 (0.259 %)** | **3.801 vs 3.810** | **13.15 GiB** | [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/fitq-3p00-df298e22-16gb-serve-20261208/README.md) |

*\*`547bafe7` was measured on a paired 48-doc (32,005-token) panel where it beat prior `5.00 bpw` `33846eb9` by `-14.99%` (`0.02260 -> 0.01922`, `10 -> 4` HC flips) — not directly comparable to the earlier single-pack corpus v1 panel used for the `6.00`, `4.00`, `3.50`, and `3.00` rows.*

## 16 GB Speed & Residency (RTX 5060 Ti 16 GB, TensorFold `376c1fd8d`)

Physical NVIDIA GeForce RTX 5060 Ti 16 GB (`16,311 MiB`, `sm_120`, stock clocks), greedy (`temperature=0`), `--parallel 1 --no-thinking --prompt-cache-gib 0 --no-drafts`, default `1.0 GiB` reserve ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/fitq-3p00-df298e22-16gb-serve-20261208/README.md)):

| Test | Prompt Tokens | Completion Tokens | Client TTFT (s) | Client Decode (tok/s) | Server Decode (tok/s) | VRAM (`used / total`) |
|---|---:|---:|---:|---:|---:|---|
| Short greedy (8K, `CHUNK=256`) | 44 | 107 | 0.0561 | **92.51** | 92.6 | 14,578 / 16,311 MiB (1,273 MiB free) |
| 6.5K greedy (8K, `CHUNK=256`) | 6,508 | 80 | 1.7733 | **90.56** | 90.6 | 14,578 / 16,311 MiB (1,273 MiB free) |
| 16K context ceiling (`CHUNK=128`) | — | — | — | PASS (HTTP 200) | — | 14,484 / 16,311 MiB (1,367 MiB free) |

- Warm startup: `19.8 s` at `8K` (`21.53 s` at `16K`), with the `20.8 GB` host-backed `int8row` PLE table mapped onto the card in `463 ms`.
- `32K` context and `parallel=4/8` do not fit on 16 GB under the default `1.0 GiB` reserve.

## Which file for which card

| Memory | Pick | Why |
|---|---|---|
| **96 GB** (RTX PRO 6000 Blackwell) | [6.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-6.00bpw) for quality, [4.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw) for peak speed; + [FITQ-6 drafter](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw) | Both fit 128K context with tens of GB to spare |
| **128 GB unified** (DGX Spark GB10) | [4.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw) or [6.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-6.00bpw) + FITQ-6 drafter | Every tier fits at 128K |
| **32 GB** (RTX 5090, RTX PRO 4500) | [5.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-5.00bpw) + FITQ-6 drafter | 21.35 GiB card-resident; served on physical RTX 5090 |
| **24 GB** | [4.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw) or [3.50 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-3.50bpw) | 3.50 bpw is 15.12 GiB card-resident (admitted with `--card-cap 24`) |
| **16 GB** (RTX 5060 Ti, RTX 5070 Ti) | **3.00 bpw (this repo, `rtx-16gb` speed default)** or [4.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw) (`rtx-16gb-quality`) with Cold-Expert Offload + FITQ-6 drafter (`>= 32 GB` RAM) | `3.00 bpw` `rtx-16gb`: 128K `170.19`/`135.13` cold (`199.04`/`142.65` warm) tok/s (`rtx-16gb-no-offload` 16K `--no-drafts` on 16 GB RAM hosts); `4.00 bpw` `rtx-16gb-quality` (`CHUNK=512` + `0.75 GiB` res): **`1.72×` faster cold TTFT**, `116.35`/`84.02` cold (`145.94`/`98.45` warm) tok/s ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtx5060ti-16gb-fitq-cold-warm-chunk512-20261211/README.md)) |

## Companion files (required)

TensorFold loads a model **folder**, not a bare `.fitq` file. Keep `model.fitq`, `config.json`, **`tokenizer.json`**, **`chat_template.jinja`**, **`tokenizer_config.json`**, `tiktoken.model` and `generation_config.json` together. Without `tokenizer.json` the server refuses the folder (`UnsupportedModel`). Verify with `sha256sum -c` against the `.sha256` file shipped in the repo.

## Quick start

Everything below lives side by side in one working folder: the `TensorFold` checkout, the recipe repo (`Qwen4-TensorFold-FITQ`), `xgrammar` and the weights folder. Run every command from that folder.

Prerequisites on `PATH`: `zig` 0.17.0, `uv` (for `aktor-verify`) and the `hf` command from the `huggingface_hub` CLI (for example `pip install -U "huggingface_hub[cli]"`).

```sh
mkdir qwen4-fitq && cd qwen4-fitq

# 0. Zig 0.17.0, if you don't have it
curl -LO https://ziglang.org/download/0.17.0/zig-$(uname -m)-linux-0.17.0.tar.xz
tar xf zig-$(uname -m)-linux-0.17.0.tar.xz && export PATH="$PWD/zig-$(uname -m)-linux-0.17.0:$PATH"

# 1. Engine (pinned): Zig 0.17.0 + CUDA 13.x (-Dsm=120 for RTX 50-series)
git clone -b qwen4-fitq https://github.com/aktor-lab/TensorFold
git -C TensorFold checkout 3accfe344afd72063d806594301e9d293e14a0a8
git clone https://github.com/aktor-lab/Qwen4-TensorFold-FITQ   # recipes and aktor-verify manifests
(cd TensorFold && zig build native -Doptimize=safe -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=120 -p out)

# Grammar library for structured output and forced tool calls (without it they return HTTP 400)
git clone --branch v0.2.8 --recurse-submodules https://github.com/mlc-ai/xgrammar
(cd TensorFold && zig build grammar -Doptimize=safe -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=120 -Dxgrammar="$PWD/../xgrammar" -p out)

# 2. Weights
hf download aktor-lab/Qwen4-35B-A3B-FITQ-3.00bpw --local-dir Qwen4-35B-A3B-FITQ-3.00bpw
```

Verified 16 GB launch commands (text-only OpenAI-compatible server on `127.0.0.1:8000`; 16 GB preset omits `--vision` by default for VRAM headroom, while FITQ `--vision` is supported on pinned TensorFold `3accfe344`):

```sh
# 16 GB — 8K context (verified on RTX 5060 Ti 16 GB: 14,578 / 16,311 MiB VRAM, 92.51 / 90.56 tok/s)
TF_FLASHNEXT_CHUNK=256 ./TensorFold/out/native/bin/tensorfold-native serve Qwen4-35B-A3B-FITQ-3.00bpw --backend cuda --context 8192 --parallel 1 --no-thinking --prompt-cache-gib 0 --no-update-check --no-drafts --host 127.0.0.1 --port 8000

# 16 GB — 16K context ceiling (verified on RTX 5060 Ti 16 GB: 14,484 / 16,311 MiB VRAM)
TF_FLASHNEXT_CHUNK=128 ./TensorFold/out/native/bin/tensorfold-native serve Qwen4-35B-A3B-FITQ-3.00bpw --backend cuda --context 16384 --parallel 1 --no-thinking --prompt-cache-gib 0 --no-update-check --no-drafts --host 127.0.0.1 --port 8000
```

Hosts with `< 48 GiB` system RAM (e.g. 32 GB): prefix the command with `TF_FLASHNEXT_PLE_HOLD=mapped` so the `20.8 GB` host-backed PLE n-gram table is read from the page cache instead of copied into anonymous RAM.

### Optional / Opt-in Flags (Default OFF)

- **`TF_DFLASH2_SUFFIX=1` (exact `KL = 0.0`, default OFF):** Serving-only in-RAM hybrid suffix-draft fallback for DFlash2 (on cards running with a drafter; 16 GB uses `--no-drafts`).
- **`TF_FLASHNEXT_GDN_STATE_DTYPE=fp16_scaled` (opt-in lossy, default OFF):** Per-head-row E8M0-scaled FP16 GDN recurrent state (default serving path stays exact `KL = 0.0`; measured `KL = 0.0145`, `+5.3%..+6.9%` on DGX Spark GB10 at `c=8..64`).

### Verify your setup (`aktor-verify`)

With the server running, open a second terminal in the same working folder:

```sh
uvx --from git+https://github.com/aktor-lab/aktor-verify@v0.1.6 aktor-verify \
  --url http://127.0.0.1:8000/v1 --recipe ./Qwen4-TensorFold-FITQ/aktor/qwen4-fitq-3.00bpw.aktor.json \
  --engine-version 3accfe34 --weights Qwen4-35B-A3B-FITQ-3.00bpw/model.fitq --yes
```

### Sampling parameters

What the pinned engine (`3accfe344`) takes on the Linux CUDA backend, read from its source:

- **`presence_penalty`, `frequency_penalty`:** send `0` or leave them out. Any nonzero value (including `presence_penalty: 1.5`) is refused with HTTP 400.
- **`temperature`, `top_p`, `top_k`, `min_p`, `seed`:** accepted per request. `temperature: 0` decodes greedily, `top_k: 0` turns top-k off and `min_p` must be between 0 and 1.
- **`repetition_penalty`:** the chat and completion routes do not read it, so it has no effect.
- **Fields you leave out** take their defaults from `generation_config.json`; send `temperature: 0` for greedy.

## Credits & license

**Lasse (`Maxrio9` / [@lasse_ai](https://x.com/lasse_ai))** and **Niklas Lenz (`Nipale-ai` / [@niklaslenz_ai](https://x.com/niklaslenz_ai))** are equal co-authors of these quantizations, recipes, receipts and the TensorFold Qwen4 FITQ engine work.

- License: **Apache-2.0**. Base model: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B).
- FITQ format and converter by Morrowmake, https://github.com/Morrowmake/fitq
- Engine: [TensorFold](https://github.com/ashhart/TensorFold) (Apache-2.0). FITQ support in the engine builds on Morrowmake's FITQ patch series (see the NOTICE file in the recipes repo). The Qwen4 work on top, the branch [`aktor-lab/TensorFold@qwen4-fitq`](https://github.com/aktor-lab/TensorFold/tree/qwen4-fitq), is by **Lasse (`Maxrio9` / [@lasse_ai](https://x.com/lasse_ai))** and **Niklas Lenz (`Nipale-ai` / [@niklaslenz_ai](https://x.com/niklaslenz_ai))**, credited equally, with external contributions by **`@Droptops`** (PRs #1–#3 landed in `34263ee0`).
- Full receipts, raw JSON and harness scripts: [github.com/aktor-lab/Qwen4-TensorFold-FITQ](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ).
