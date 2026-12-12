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

# Qwen4-35B-A3B · FITQ 3.50 bpw (TensorFold)

**[Recipes & receipts: aktor-lab/Qwen4-TensorFold-FITQ](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ)** · **[Engine: aktor-lab/TensorFold @ qwen4-fitq](https://github.com/aktor-lab/TensorFold/tree/qwen4-fitq)** · **[All models: huggingface.co/aktor-lab](https://huggingface.co/aktor-lab)**

By **Lasse (`Maxrio9` / [@lasse_ai](https://x.com/lasse_ai))** and **Niklas Lenz (`Nipale-ai` / [@niklaslenz_ai](https://x.com/niklaslenz_ai))**, equal co-authors. Apache-2.0.

FITQ (trellis) 3.50 bpw quantization of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) for NVIDIA Blackwell (`sm_120` RTX PRO 6000 / RTX 50-series, `sm_121` DGX Spark), served by TensorFold.

The compact tier for 24 GB cards: forward KL **0.05186** nats/token vs BF16, **92.76 %** top-1, 99.58 % top-5, PPL 3.799 vs 3.809. **Multilingual is notably weaker** (KL 0.143, top-1 83.6 %); prefer 4.00 bpw or higher for multilingual workloads.

**Best for:** 24 GB cards; the fastest plain decode on DGX Spark (57.0 tok/s c=1). Pair it with [`aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw) for speculative decoding.

## Files

| File | Value |
|---|---|
| `model.fitq` | 37,932,645,504 B (37.93 GB) |
| SHA-256 | `b82032efdfbb195ee48647ccc03bdf4b3c00f684dea5819f9f9fe09b99805aba` |
| Payload digest | `weights_sha256` `a944210c315f319dabe068d7b6d80094049fdb3068baeb55ed62b91841467df0` |
| Pack | r4096: every Hadamard input block ≤ 4,096, accepted by TensorFold unchanged |
| Card-resident (text trunk) | 15.12 GiB (admitted with `--card-cap 24`, 212 groups / 0 refused) |
| MTP | 541 MTP tensors kept. They serve exactly but are slower than plain decode on TensorFold, so use the DFlash2 drafter |
| Companion files | `config.json`, `tokenizer.json`, `chat_template.jinja`, `tokenizer_config.json` |
| Gates | `fitq verify` PASS (33,166 tensors), quantizer settings kept private, TensorFold admit 212 groups / 0 refused, greedy parity plain = DFlash2 6/6, solo = c=6 concurrent 6/6 ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-n6-fitq-3p50-42d29304-20261204/README.md)) |
| Release gate (`3accfe344`, active pin — Windows build fixes, `req_max_proposed` suffix telemetry & WebP DLL discovery) | Atop `8eb4bb5cd` (`b7826e404` `fn_int4.cu` `__restrict__` match with **`BYTE_IDENTICAL`** cubins on `sm_120a` & `sm_121a`; `e08353d02` portable single-rank Windows Zig 0.17 `sys` APIs + `req_max_proposed` in `TF_DFLASH2_SUFFIX_LOG=1`; `3accfe344` WebP DLL discovery + `docs/WINDOWS.md`; `0` `ptxas` spills on `fitq_dplan.cu`; `6/6` Zig host + Windows cross-compile/port tests PASS): **Linux-only server decode** on RTX 5090 (`450 W` power limit (disclosed), prior `v1.0.2` `4.00 bpw` pack `4067a980` + pinned `DFlash2-FITQ-6.00bpw` `47406efe`, no speed claim for newer `v1.0.3` `1197886d` pack): `--parallel 1` `req_max_proposed=127` (`6,284.92 tok/s` copy) vs `--parallel 2` `31` (`2,856.15 tok/s` copy) exact greedy token identity (`token_sha256` match), JPEG+WebP `--vision` HTTP 200, 8/8 4-workload (4 Plain + 4 DFlash2) exact greedy token identity (`token_sha256` match); Windows verified by cross-compilation & host tests only (no Windows speed claim) ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/blackwell-fitq-windows-suffix-3accfe344-20261212/README.md)) |
| Release gate (`8eb4bb5cd`, previous pin — `plain8_u1` PDL 2-half overlap + `NW=8` + 32-row quarter-block wave-fill) | Atop `1b61bf0da` (`fitq_dec.cu`, `fitq_t8_u1.cuh`, `fitq_rf.zig`; `0` `ptxas` spills / `0 B` stack across `6` entries on `sm_120a` & `sm_121a`): `8/8` (`1,024/1,024` tokens) exact `KL=0.0` across stock RTX PRO 6000 96 GB (`sm_120`, pinned `v1.0.3` `4.00 bpw` `1197886d` + `DFlash2-FITQ-6.00bpw` `47406efe` `c=1/4/8` ABBA, `16,404`/`32,757` long-ctx HTTP 200, `20/20` `c=4` soak `219.742 tok/s`; plus prior-pack `4067a980` `plain c=1` `+1.36%..+1.56%` `4/4` non-overlapping) and DGX Spark GB10 (`sm_121`, `2,200 MHz` operating SM clock cap disclosed, `stock: false`, prior pack `4067a980` + prior drafter `d93c0dcd`: `plain c=1` `code +2.663%`, `df2_hybrid c=1` neutral/positive) ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/blackwell-fitq-plain8-u1-pdl-qtr-8eb4bb5cd-20261212/README.md)) |
| Release gate (`1b61bf0da`, previous pin — dual-arch `widecopy-127`, host-only Zig, `KL=0.0`) | Atop `c2211054` (`0` `.cu`/`.cuh` diffs, `0` `ptxas` spills / `0 B` stack on `sm_120a` & `sm_121a`; byte-identical git tree `1c6818d2d375b2882f7fe44100a86b63f0ed6aa6` to measured candidate): widens lone-stream suffix copy windows up to `127` drafted tokens (`128` rows) on `sm_120 >= 80 SMs` single-slot and `sm_121` DGX Spark 16-slot via lazy shared `Wide` buffer (`~0.25 GiB`), guarded by `full_copy_streak >= 1`, `{31, 63, 127}` buckets, and `observeTime` guard — `0` parity mismatches (`KL=0.0`) across DGX Spark GB10 (`2,200 MHz` cap `stock: false`, verbatim copy `+51.92%` to `977.03 tok/s`, 171.7K `+41.31%` to `788.54`), RTX 5090 (`450 W` cap, `+26.29%..+98.0%` copy, 128K decode `+87.2%`), stock RTX PRO 4500 (`+40.38%` copy, `+55.57%` thinking copy), and stock RTX PRO 6000 (128K copy `+3.13%` E2E & multi-slot guard neutral) ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/blackwell-fitq-dualarch-widecopy-127-20261211/README.md)) |

## Accuracy vs BF16 (all tiers)

`fitq eval` against the local BF16 checkpoint with identical token IDs on both sides. **Corpus v1**: the FITQ built-in 6-domain held-out set (chat, code, math, multilingual, structured, tools), 32 × 2,048 = 65,504 predictions, A8 activation route. The 4.00 and 6.00 bpw evals share the byte-identical token stream (`ids_sha256 ac6f8078…`); 3.50 bpw used the same default set and settings. The refreshed 5.00 bpw (`547bafe7`) row marked `*` was evaluated on a separate paired 48-doc panel (see note below).

| Tier | Size | Forward KL | Top-1 | Top-5 | HC flips (p ≥ 0.9) | PPL FITQ vs BF16 | Card-resident | Receipt |
|---|---:|---:|---:|---:|---:|---|---:|---|
| [6.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-6.00bpw) + MTP | 48.41 GB | 0.01596\* | 95.82 % | 99.92 % | 1 (0.006 %) | 3.544 vs 3.550 | 25.29 GiB | [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/fitq-6p00-ab93977e-refresh-20261209/README.md) |
| [5.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-5.00bpw) + MTP | 44.17 GB | 0.01922\* | 95.40 % | 99.91 % | 4 (0.024 %) | 3.548 vs 3.549 | 21.35 GiB | [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/fitq-5p00-547bafe7-refresh-20261208/README.md) |
| [4.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw) (v1.0.3) | 39.96 GB | 0.021874† | 95.33 % | — | 63 | — | 17.01 GiB | [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/fitq-4p00-1197886d-refresh-20261211/README.md) |
| **3.50 bpw + MTP** | **37.93 GB** | **0.05186** | **92.76 %** | **99.58 %** | **44 (0.133 %)** | **3.799 vs 3.809** | **15.12 GiB** | [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-n6-fitq-3p50-42d29304-20261204/README.md) |
| [3.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-3.00bpw) (16 GB text-only) | 35.82 GB | 0.09213 | 90.04 % | 99.19 % | 86 (0.259 %) | 3.801 vs 3.810 | 13.15 GiB | [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/fitq-3p00-df298e22-16gb-serve-20261208/README.md) |

*\*`547bafe7` was measured on a paired 48-doc (32,005-token) panel where it beat prior `5.00 bpw` `33846eb9` by `-14.99%` (`0.02260 -> 0.01922`, `10 -> 4` HC flips) — not directly comparable to the earlier single-pack corpus v1 panel used for the `6.00`, `4.00`, `3.50`, and `3.00` rows.*

Multilingual is the weakest domain at every tier (on corpus v1: KL 0.069 / 0.105 / 0.143 / 0.249 at 6.00 / 4.00 / 3.50 / 3.00 bpw, 3.50 bpw multilingual top-1 83.6 %, 3.00 bpw 78.0 %; on the paired 48-doc panel for 5.00 bpw `547bafe7`: KL 0.04755 vs 0.05412 on prior `33846eb9`). Perplexity stays within ±0.3 % of BF16 for every tier. Note: `3.00 bpw` is a low-bit 16 GB budget tier served text-only by default for VRAM headroom (FITQ `--vision` is supported on pinned TensorFold `3accfe344`).

## Speed

All DGX Spark runs used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`). RTX 5090 runs used a 450 W power limit (default 600 W). The other RTX cards had no clock or power limit configured. Greedy, FP8 KV, prompt cache off, calibrated 8K prompts, 400 output tokens unless noted. Cells are **code / prose / structured** tok/s. "DFlash2" in the first two tables is the RadixArk BF16 drafter.

### RTX PRO 6000 Blackwell 96 GB (`sm_120`), 4.00 bpw ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/qwen4-35b-a3b-fitq-4p0-rtxpro6000-sm120.md))

| Mode | c=1 decode | c=4 aggregate | c=8 aggregate | 128K c=1 decode | Peak VRAM (8K×8 / 128K×1) |
|---|---|---|---|---|---|
| Plain | 149.6 / 148.7 / 148.5 | 296.8 / 295.9 / 296.4 | **361.8 / 362.7 / 363.3** | 144.7 / 144.8 / 144.6 | 22.2 GB / 25.8 GB |
| DFlash2 | **242.4 / 191.6 / 205.0** | 310.4 / 302.3 / 295.4 | 355.9 / 338.0 / 335.1 | **232.8 / 195.5 / 229.0** | 26.0 GB / 27.2 GB |

For RTX PRO 6000 (`sm_120`, 188 SMs, stock `600 W / 3,090 MHz`) speeds on `526fd92a` (preserved in active pin `3accfe344`) (`4K` prefill `26,230.1 tok/s` `-12.50%` TTFT, `32K` prefill `24,730.3 tok/s` `-10.24%` TTFT, `128K` retrieval `5.27 s` `-10.6%`, `c=64` soak `1,115.3 tok/s`, `DF2 c=1` `prose 307.2 / code 523.0 / conv 430.7 / structured 449.0`, `640/640` `KL=0`), see the [RTX PRO 6000 `526fd92a` qualify receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtxpro6000-fitq-rc-526fd92a0-qualify-20261208/README.md), and for the `34263ee0` matched-suite decode baseline (`4.00 bpw` `DF2 c=1` `code 544.2 / prose 302.4 / conv 407.0 / structured 441.0`, `DF2 c=8 code` **1,535.8 tok/s**), see the [RTX PRO 6000 `34263ee0` qualify receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtxpro6000-fitq-rc-34263ee0d-qualify-20261208/README.md) (and [previous pin `376c1fd8` receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtxpro6000-fitq-b11-376c1fd8d-qualify-20261207/README.md) for `6.00 bpw`). For DGX Spark GB10 (`sm_121a`, `2,200 MHz` GPU clock limit `nvidia-smi -lgc 0,2200`, not stock clocks) on `34263ee0` (unchanged 48-SM kernel on `526fd92a`; `4.00 bpw` `DF2 c=1` `code 121.2 / prose 95.5 / conv 110.4 / structured 136.7`, `DF2 c=8` `prose 347.5 / code 426.9 / structured 468.1`, `4K` prefill **`-7.31%` TTFT / `+7.89%`**), see the [GB10 `34263ee0` qualify receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-fitq-rc-34263ee0d-qualify-20261208/README.md); for RTX PRO 4500 (stock `200 W / 3,090 MHz`) and RTX 5090 (`450 W` power limit disclosed) confirmations on `34263ee0`, see the [RTX PRO 4500 confirm receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtxpro4500-fitq-rc-34263ee0d-confirm-20261208/README.md) and [RTX 5090 confirm receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/rtx5090-fitq-rc-34263ee0d-confirm-20261208/README.md).

### DGX Spark GB10, 121 GiB unified (`sm_121`)

| Tier | Plain c=1 | DFlash2 c=1 | Plain c=8 agg | DFlash2 c=8 agg | 128K c=1 code plain / DFlash2 |
|---|---|---|---|---|---|
| 6.00 bpw ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-n6-fitq-6p00-r4096-20261205/README.md)) | 49.8 / 49.4 / 49.2 | 68.0 / 61.5 / 67.2 | 90.9 / 93.1 / 93.0 | 95.0 / 92.4 / 91.9 | 47.3 / 73.2 |
| [5.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-5.00bpw) (prior `33846eb9`, [receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-n5-fitq-5p00-r4096-mtp-serve-20261204/README.md)) | 51.5 / 51.4 / 51.2 | 75.3 / 57.9 / 66.2 | 91.8 / 90.8 / 91.2 | 95.6 / 90.0 / 88.8 | not measured |
| 4.00 bpw ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/qwen4-35b-a3b-fitq-4p0-gb10-n2-d8eedb.md)) | 53.6 / 53.7 / 53.8 | 76.5 / 65.7 / 62.7 | 87.4 / 86.9 / 86.9 ¹ | 90.6 / 85.4 / 83.5 ¹ | 39.2 / 73.5 |
| 3.50 bpw ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-n6-fitq-3p50-42d29304-20261204/README.md)) ² | 57.0 / — / 56.7 | 77.7 / — / 66.4 | — | — | not measured |

¹ End-to-end aggregate including prefill. ² 200 output tokens; c=8 cells at that length are prefill-dominated and omitted.

### FITQ-6 DFlash2 drafter vs BF16 drafter (DGX Spark, engine `dd2cfe0a`)

Matched cold A1→B1→B2→A2 runs, exactly 8,192 input IDs, pooled over code / prose / structured; every greedy integer token ID matched the plain target.

| Target | BF16 drafter c=1 | **FITQ-6 drafter c=1** | Δ c=1 (95 % CI) | Δ c=4 / c=8 |
|---|---:|---:|---|---|
| 4.00 bpw ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-n2-dflash2-fitq-6bpw-self-quant-20261204/README.md), 128 out) | 69.58 | **75.17** | **+7.76 %** (+3.47 to +9.01) | +2.72 % / +1.56 % |
| 5.00 bpw (400 out) † | 68.25 | 71.37 | +4.58 % (+4.16 to +6.83) | +0.82 % / +0.84 % |
| 6.00 bpw (128 out) † | 66.57 | 69.66 | +4.54 % (+3.43 to +5.45) | +1.16 % / +0.41 % |

† Measured with an earlier, independently produced t6 build of the same RadixArk drafter. On the 4.00 bpw target the two t6 builds measured +7.62 % and +7.76 % on the same host, binary and target.

**Serving recipe:** On TensorFold `526fd92a` (and `34263ee0`), `>112`-SM `sm_120` cards (RTX PRO 6000, RTX 5090) automatically select `policy=rowcost, skip_ingest=true, plain_streams=9` in-engine, while 82-SM RTX PRO 4500 stays at `policy=legacy, skip_ingest=false, plain_streams=5`. DGX Spark (`sm_121`) sets `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9` in presets to keep DFlash2 active through `c=8` at `4K` context ([receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/main/receipts/gb10-fitq-df2-plain-streams9-0eb16f752-20261208/README.md)). DFlash2 output is bit-identical to plain greedy decode on every tier.

## Which file for which card

| Memory | Pick | Why |
|---|---|---|
| **96 GB** (RTX PRO 6000 Blackwell) | **6.00 bpw** for quality, **4.00 bpw** for peak speed; + FITQ-6 drafter | 6.00 bpw: 25.30 GiB card-resident, admitted with `--card-cap 96`. 4.00 bpw: measured 242.4 tok/s c=1 and 363.3 tok/s c=8 |
| **128 GB unified** (DGX Spark GB10) | **4.00 bpw + FITQ-6 drafter** (75.2 tok/s c=1) or **6.00 bpw** for quality | Every tier fits at 128K; decode is bandwidth-bound, so fewer bits decode faster |
| **32 GB** (RTX 5090, RTX PRO 4500) | **[5.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-5.00bpw)** + FITQ-6 drafter | Admitted with `--card-cap 32` at 21.35 GiB card-resident |
| **24 GB** | **3.50 bpw** (or [4.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw)) | 3.50 bpw admitted with `--card-cap 24` at 15.12 GiB card-resident (16.69 GiB loaded) |
| **16 GB** (RTX 5060 Ti, RTX 5070 Ti) | **[3.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-3.00bpw)** (text-only, `--parallel 1 --no-drafts`) | 13.15 GiB card-resident; verified on RTX 5060 Ti 16 GB at 8K (`TF_FLASHNEXT_CHUNK=256`, `92.51` / `90.56 tok/s`) and 16K (`TF_FLASHNEXT_CHUNK=128`) |

The 32 GB and 24 GB rows rest on TensorFold's admission check and the device footprint measured on larger cards; they have not yet been served on a physical 32 GB or 24 GB card.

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

# Engine (pinned): Zig 0.17.0 + CUDA 13.x; -Dsm=120 for RTX PRO 6000 / RTX 50-series, -Dsm=121 for DGX Spark
# -Dnvcc must be the nvcc of a CUDA 13 install; check it with `<path>/nvcc --version` and change the path if /usr/local/cuda points to another CUDA version.
git clone -b qwen4-fitq https://github.com/aktor-lab/TensorFold
git -C TensorFold checkout 3accfe344afd72063d806594301e9d293e14a0a8
git clone https://github.com/aktor-lab/Qwen4-TensorFold-FITQ   # recipes and aktor-verify manifests
(cd TensorFold && zig build native -Doptimize=safe -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=120 -p out)

# Grammar library for structured output and forced tool calls (without it they return HTTP 400), into TensorFold/out/native/lib; same -Dsm as above.
git clone --branch v0.2.8 --recurse-submodules https://github.com/mlc-ai/xgrammar
(cd TensorFold && zig build grammar -Doptimize=safe -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=120 -Dxgrammar="$PWD/../xgrammar" -p out)

# Weights + drafter
hf download aktor-lab/Qwen4-35B-A3B-FITQ-3.50bpw --local-dir Qwen4-35B-A3B-FITQ-3.50bpw
hf download aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --local-dir Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw
```

One-line launch (OpenAI-compatible server on `127.0.0.1:8000`):

```sh
./TensorFold/out/native/bin/tensorfold-native serve Qwen4-35B-A3B-FITQ-3.50bpw --backend cuda --drafter off --context 16384 --parallel 1 --kv-cache fp8 --host 127.0.0.1 --port 8000
```

Add `--no-thinking` to disable the reasoning preamble. When serving with the DFlash2 drafter on TensorFold `526fd92a` (and `34263ee0`), `>112`-SM `sm_120` cards (RTX PRO 6000, RTX 5090) automatically select `policy=rowcost, skip_ingest=true, plain_streams=9` in-engine, while 82-SM RTX PRO 4500 stays at `policy=legacy, skip_ingest=false, plain_streams=5`. On DGX Spark (`sm_121`), set `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9` to keep DFlash2 active through `c=8`.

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
- Engine: [TensorFold](https://github.com/ashhart/TensorFold) (Apache-2.0), Qwen4 FITQ branch [`aktor-lab/TensorFold@qwen4-fitq`](https://github.com/aktor-lab/TensorFold/tree/qwen4-fitq), with external contributions by **`@Droptops`** (PRs #1–#3 landed in `34263ee0`).
- Full receipts, raw JSON and harness scripts: [github.com/aktor-lab/Qwen4-TensorFold-FITQ](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ).
