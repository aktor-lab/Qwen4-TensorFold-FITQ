# FITQ 5.00 bpw on a physical RTX 5090 32 GB (`sm_120`, TensorFold `dd2cfe0a`)

**Collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`), equal co-authors.
**Date:** 2026-12-05. **Card:** NVIDIA GeForce RTX 5090, 32,607 MiB, driver 610.43.02, stock clocks, power limit 450 W (default 600 W), one server at a time and nothing else on the GPU during timed cells. Every server ran under a memory guard (2.5 GiB soft / 4 s / 1.0 GiB hard): 0 triggers.

This is the first physical 32 GB card receipt for the 5.00 bpw pack.

## Setup

| Item | Value |
|---|---|
| Target | `model.fitq` sha256 `33846eb957e7fec42d1242d90aa21d52ad71048823ff7cb5db580c3732b052b9`, re-hashed on the test host. Folder: the pack plus `tokenizer.json` (`acfb8b5f…`) and `chat_template.jinja` (`33d8fe1c…`) |
| Drafter | FITQ-6.00 DFlash2 `drafter.fitq` sha256 `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2` (`aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw`) |
| Engine | TensorFold `dd2cfe0adf2ac88ab8be72b4635506692e00254e`, `sm_120`, x86_64, CUDA 13.3, Zig 0.17.0; `tensorfold-native` sha256 `5632eedc15b6adda640a773717143108816f498f1017debd47766f4a2aa0c857` |
| Serve flags | `--backend cuda --no-thinking --prompt-cache-gib 0`, FP8 KV (default), `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=8` |
| Harness | Calibrated 8K prompts (8,207–8,285 tokens, within 0.7 %), 256 greedy output tokens (temperature 0), c=1/4/8, workloads code / prose / conv / structured, 3 reps per cell, per-stream nonces, prompt cache off |

Hashes: [`binaries.sha256`](binaries.sha256). The pinned engine `76055ac6` is `dd2cfe0a` plus a loader-only change with no CUDA changes ([receipt](../fitq-optional-stats-rtxpro4500-sm120-20261205/README.md), which also showed identical greedy output and unchanged decode on an `sm_120` card). This run used `dd2cfe0a`.

## Decode, 8K prompts (server `--context 16384 --parallel 8`)

Decode tok/s is the decode stage only, summed over streams at c>1. Median of 3 reps per cell.

| Workload | Plain c=1 | DFlash2 c=1 | Plain c=4 | DFlash2 c=4 | Plain c=8 | DFlash2 c=8 |
|---|---:|---:|---:|---:|---:|---:|
| Code | 182.0 | **262.4** | 285.0 | **313.3** | **320.4** | 315.8 |
| Prose | 180.5 | **215.1** | 281.3 | **289.8** | **316.5** | 307.0 |
| Conversation | 181.1 | **234.2** | 280.1 | **290.7** | **314.2** | 306.8 |
| Structured | 181.2 | **247.7** | 281.4 | **286.4** | **316.9** | 308.5 |

DFlash2 vs plain: c=1 +44.1 / +19.2 / +29.3 / +36.7 %; c=4 +9.9 / +3.0 / +3.8 / +1.8 %; c=8 −1.4 / −3.0 / −2.3 / −2.7 % (code / prose / conv / structured). At 8 streams plain decode is faster on every workload, so serve with `--drafter off` there. DFlash2 acceptance over the 8K run: 1.347 tokens per round, 10,258 of 20,195 proposed drafts accepted.

8K prefill and time to first token (code; the other workloads are within 1.5 %): plain c=1 13,457 tok/s, 0.61 s; DFlash2 c=1 13,202 tok/s, 0.63 s.

Raw: [`speed/speed_5p0_plain_8k.json`](speed/speed_5p0_plain_8k.json), [`speed/speed_5p0_df2_8k.json`](speed/speed_5p0_df2_8k.json).

## Largest context: 262,144 tokens × 1 stream with the drafter

`--context 262144 --parallel 1` with the FITQ-6 drafter loads: model 24.99 GiB plus 3.65 GiB KV of 4.7 GiB left. 262,144 is the engine's window cap for this model (262,400 and 327,680 are refused with `ContextOverWindow`), not a memory limit. A real 258K-token prompt (258,067–258,145 tokens) was served, **1 rep per workload**:

| Workload | Decode tok/s (DFlash2, c=1) | Prefill tok/s | TTFT |
|---|---:|---:|---:|
| Code | 297.1 | 12,863 | 20.1 s |
| Prose | 203.3 | 12,829 | 20.1 s |
| Conversation | 216.3 | 12,830 | 20.1 s |
| Structured | 284.3 | 12,836 | 20.1 s |

Raw: [`speed/speed_5p0_df2_256k.json`](speed/speed_5p0_df2_256k.json).

## Peak VRAM (whole GPU, `nvidia-smi`, 1 s sampler from load to stop)

| Server | Peak |
|---|---:|
| Plain, 16K × 8 | 26,932 MiB |
| DFlash2, 16K × 8 | 28,516 MiB |
| DFlash2, 262,144 × 1, with the 258K prompts | **30,074 MiB** (the harness sampler saw 26,604 MiB during decode, so the peak is during prefill) |
| DFlash2, 32K × 2 (the README 32 GB launch line) | 25,662 MiB |

Lowest host MemAvailable 58.7 GiB. Server records: [`server/`](server/).

## Greedy parity

Integer token IDs (`tensorfold.token_ids`), 7 prompts (6 short + one of about 8K tokens), up to 128 output tokens each.

| Check | Result |
|---|---|
| Plain: repeat / concurrent vs solo | 7/7 / 7/7 |
| DFlash2: repeat / concurrent vs solo | 7/7 / 7/7 |
| **DFlash2 vs plain** | **7/7 identical** |

This is a 128-token check. The strict 400-token DFlash2-vs-plain comparison was not run on this card; on DGX Spark the drafter runs equalled plain on 156/156 streams (78 each) and the plain repeat equalled the first plain run on 78/78 ([receipt](../fitq-5p00-strict-parity-dd2cfe0a-20261205/README.md)). Raw: [`parity/`](parity/).

## README 32 GB launch line (screen only, 1 rep)

`--drafter <FITQ-6> --context 32768 --parallel 2` loads (23.36 GiB model + 2 × 0.64 GiB KV of 6.3 GiB left), serves, and peaks at 25,662 MiB. DFlash2 c=1 266.5 / 214.3 / 213.7 and c=2 306.0 / 256.0 / 274.0 tok/s (code / prose / conv). One rep, so these are a functional check, not a speed result ([raw](speed/speed_5p0_df2_readme32gb_c2.json)).

## aktor-verify 0.1.5

5.00 bpw + FITQ-6 drafter, `--context 262144 --parallel 1`, manifest `aktor/qwen4-fitq-5.00bpw.aktor.json`: **exit 0, sanity 8/8, weights verified (sha256 `33846eb9`)**. Code decode 292.8 tok/s, prose 267.8 tok/s, 8K prefill 14,097 tok/s, TTFT 0.58 s, peak 26.4 GiB. The aktor receipt labels the engine `dd2cfe0a`. Sealed receipt (unchanged): [`aktor-verify/aktor-receipt-2026-12-05-e29230dc/`](aktor-verify/aktor-receipt-2026-12-05-e29230dc/).

## Notes

- The engine was built without `libtfgrammar.so`, so structured output and required tool calls would return HTTP 400. The `structured` workload here is free-form JSON requested in the prompt and is not affected.
- Speed on this card comes from the RTX 5090's memory bandwidth and SM count; an RTX PRO 4500 (also 32 GB) has not been speed-tested on this tier.
