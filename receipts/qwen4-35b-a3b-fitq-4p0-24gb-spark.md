# Qwen4-35B-A3B FITQ 1.0 4.00 bpw (24gb/spark tier) on TensorFold, DGX Spark (`DGX Spark #6`, GB10 `sm_121`) — internal run receipt

**Collaborators:** **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**, equal co-authors.

Date 2026-12-04. 2,200 MHz GPU clock limit (`nvidia-smi -lgc`). Every GPU process ran under `memguard.sh` (2.5 GiB soft / 4 s / 1.0 GiB hard):
**0 triggers**, lowest `MemAvailable` **66.33 GiB**, highest process-group RSS **51.53 GiB** (`srv_plain`).
Raw files: [`gb10-n6-20261204-4e070a/`](gb10-n6-20261204-4e070a/).

## Summary

- The freshly converted 24gb/spark 4.00 bpw FITQ file (`<work>/runs/20261204-qwen4-35b-a3b-24gb-spark/out/model.fitq`,
  39.612 GB, Text GPU weights 17.087 GiB, `sha256 4f19be43…`, `weights_sha256 70a781a0…`, 0 MTP tensors, 333 vision tensors)
  carried **80 `plain8` hyper-connection read-outs** (`*.input_mix_weight_down.weight`, shape `[256, 8192]`) with quantizer settings kept private,
  which `tf-fitq-admit` refuses (125 admitted, 80 refused, 1 skipped).
- Re-encoded those 80 records at quantizer settings kept private with quantizer settings kept private → **`out-r4096/model.fitq`**
  (`sha256 60d1a7fe…`, `weights_sha256 84cc9d17…`). Mean relative weight error across the 80 re-encoded read-outs
  **fell from 1.19% to 0.95%** (max 1.28% → 1.12%). `fitq verify` PASSED (32,357 payload hashes, 193,456,752 FP16 scales finite)
  and `tf-fitq-admit --card-cap 24` ADMITTED **205/205 groups** (0 refused, 1 skipped MTP head; 17.09 GiB card-resident).
- Served on `DGX Spark #6` (NVIDIA GB10, `sm_121`) with TensorFold `a755bf83` + `e8d655b38` (`private lab engine` `qwen4-load-fixes`,
  binary `sha256 a7644bd6…`): loads in 16–35 s, **6/6 exact greedy parity** for plain and DFlash2 (repeat, 6-way concurrent, and
  DFlash2 vs plain), and these speeds:

| 8K prompt, 400 tokens, greedy | c=1 tok/s per stream (code / prose / structured) | c=4 aggregate | c=8 aggregate |
|---|---|---|---|
| plain (`--drafter off`) | 54.57 / 53.22 / 54.25 | 73.03 / 71.51 / 72.72 | **87.74 / 87.53 / 88.05** |
| DFlash2 (`RadixArk/Qwen4-35B-A3B-Dflash2`) | **70.39 / 69.36 / 64.25** | **76.71 / 74.01 / 73.81** | 87.58 / 85.37 / 86.13 |

| 128K prompt (131,051–131,072 tok), c=1 | plain tok/s (code / prose / structured) | DFlash2 tok/s | prefill tok/s | TTFT | model + KV (1 stream, 132,096 ctx) |
|---|---|---|---|---|---|
| 128K, c=1 | 36.03 / 41.10 / 50.41 | **80.72 / 65.33 / 62.64** | 2,933–2,944 | 44.5–44.7 s | 22.67 + 1.79 GiB (plain), 23.52 + 1.95 GiB (DFlash2) |

Recipe: **DFlash2 for 1–4 streams** (+18–30% at c=1 8K, +1.5–5.0% at c=4 8K, **+24–124% at 128K c=1**), **drafts off for 8 streams** (+0.2–2.5% aggregate over DFlash2 at c=8). MTP is not present in this 24gb/spark artifact (0 MTP tensors).

## Engine and artifacts

| Item | Value |
|---|---|
| Engine | TensorFold `a755bf83` + `e8d655b38` (`private lab engine` `qwen4-load-fixes`), `tensorfold-native 1.3.7` |
| `tensorfold-native` sha256 | `a7644bd682ab1d46c96eafa4c569e85ffc5fe63fa2ae573276f240b3bb118147` |
| `tf-fitq-admit` sha256 | `50b7ea647a3400dfa2d441aabf80a0686307e2702de7fbe9e976aafd274ab21f` |
| Raw FITQ artifact | `<work>/runs/20261204-qwen4-35b-a3b-24gb-spark/out/model.fitq`, 39,611,841,216 B, sha256 `4f19be43fe4c9dec9b859a6d89188ce5c7275edfbf8b4a27415ae3469cbf8f58`, `weights_sha256` `70a781a07db3968f0f7208adbfc6cb853187060813dbf529a6491dabbc4c1245` |
| Served r4096 artifact | `<work>/runs/20261204-qwen4-35b-a3b-24gb-spark/out-r4096/model.fitq`, 39,611,841,216 B, sha256 `60d1a7fe704768de15593fba3a6843761f949cba81a42430553e36c095d24071`, `weights_sha256` `84cc9d179bc05c27b452bfa625091d7753c52ffa5cd08b1b95c5389e00b72019` |
| Folder extras | `tokenizer.json`, `chat_template.jinja` from `Qwen--Qwen4-35B-A3B/tokenizer-compat/` (`tokenizer_config.json` kept as converter's pinned copy) |
| DFlash2 drafter | `RadixArk/Qwen4-35B-A3B-Dflash2` (754 MiB, `SHA256SUMS` OK) |
| Serve flags | `--backend cuda --context 16384 --parallel 8` (8K) or `--context 132096 --parallel 1` (128K), `--no-thinking --prompt-cache-gib 0`, `--drafter off|<dir>`; fp8 KV (default) |
| Harness | `speed_receipt.py --calibrate-prompts` (prompt tokens within ±0.35% of target; per-stream nonces), 3 reps × 400 tokens per cell |

## Gates

| Gate | Result |
|---|---|
| `fitq_meta_audit.py` on raw `out/model.fitq` | quantizer settings kept private (`n_over_4096 = 80`, all `plain8` `input_mix_weight_down.weight`), `mtp_tensors = 0`, `vision_tensors = 333` |
| `tf-fitq-admit --card-cap 24` (raw) | REFUSED: 125 admitted, 80 refused (`input block 8192 is not one the kernels take`), 1 skipped MTP (`admit_raw.log`) |
| quantizer settings kept private → `out-r4096/model.fitq` | PASS (77 s, 0 memguard triggers, min MemAvailable 112.43 GiB); mean rel err 1.19% → 0.95% (quantizer settings kept private) |
| `fitq verify` (`out-r4096/model.fitq`) | PASS: 32,357 payload hashes, 193,456,752 FP16 scales finite, 8 source files verified (`verify_r4096.log`) |
| `tf-fitq-admit --card-cap 24` (`out-r4096`) | ADMITTED: 205/205 groups admitted, 0 refused, 1 skipped MTP; 17.09 GiB card-resident (`admit_r4096.log`) |
| Greedy parity, 6 prompts × 128 tokens (code, prose, structured, math, multilingual, tools) | plain: repeat **6/6**, solo = 6-way concurrent **6/6**; DFlash2: repeat **6/6**, concurrent **6/6**, **= plain 6/6**. 0 empty or broken replies (`parity_plain.json`, `parity_dflash2.json`) |

## Speculative decoding statistics (server counters)

| Run | Requests | Tokens / verify round | Accepted / proposed | Restarts |
|---|---:|---:|---:|---:|
| DFlash2 8K (`c=1,4,8`) | 120 | **1.821** | 21,010 / 41,789 (**50.3%**) | 0 |
| DFlash2 128K (`c=1`) | 15 | **1.992** | 1,782 / 3,800 (**46.9%**) | 0 |

## Guardrails & Memory

| Process | Wall (s) | Min `MemAvailable` (GiB) | Peak PGID RSS (GiB) | `memguard` triggers |
|---|---:|---:|---:|---:|
| `rotcap` | 77 | 112.43 | 2.39 | 0 |
| `verify_r4096` | 23 | 115.04 | 1.10 | 0 |
| `srv_plain` (8K parity + `c=1,4,8`) | 714 | 71.92 | 51.53 | 0 |
| `srv_dflash2` (8K parity + `c=1,4,8`) | 658 | 66.33 | 22.97 | 0 |
| `srv_plain_long` (128K `c=1`) | 768 | 67.46 | 20.72 | 0 |
| `srv_dflash2_long` (128K `c=1`) | 709 | 66.34 | 20.95 | 0 |

**Clock note:** the `"clocks": "stock"` field in this receipt's JSON files predates the clock-limit check and is wrong: the DGX Spark ran with a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`).
