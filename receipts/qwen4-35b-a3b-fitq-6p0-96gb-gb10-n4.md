# Qwen4-35B-A3B FITQ 1.0 6.00 bpw (`96gb`, quantizer settings kept private) on TensorFold, DGX Spark (`DGX Spark #4`, GB10 `sm_121`) — internal run receipt

**Collaborators:** **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**, equal co-authors.

Date 2026-12-04. 2,200 MHz GPU clock limit (`nvidia-smi -lgc`). Every GPU process ran under `memguard.sh` (2.5 GiB soft / 4 s / 1.0 GiB hard):
**0 triggers**, lowest `MemAvailable` **57.58 GiB** (`srv_dflash2_128k`).
Raw files: [`gb10-n4-20261204-fc6dcf/`](gb10-n4-20261204-fc6dcf/).
Verify receipt: [`qwen4-35b-a3b-fitq-6p0-max-gb10-n4-verify.json`](qwen4-35b-a3b-fitq-6p0-max-gb10-n4-verify.json).

## Summary

- **No quantizer settings kept private re-encode required:** Header audit across all **32,196 tensors** in `model.fitq` confirmed
  **quantizer settings kept private** (`max(rot_out) = 128`, **0 tensors > 4096**).
- **`tf-fitq-admit --card-cap 96`:** **ADMITTED** — 205/205 non-MTP groups admitted, 0 refused, 1 skipped (`mtp head`,
  omitted by quantizer settings kept private), **25.30 GiB** (`27,167,946,520 B`) card-resident vs 96.00 GiB cap.
- **TensorFold `e8d655b38` (`sm_121`, staged from `DGX Spark #2`):** Loads in 23.5–34.9 s, **6/6 exact greedy parity**
  between plain and DFlash2 (and 6/6 repeat + 6/6 6-way concurrent), and strong DFlash2 gains at c=1/c=4 and 128K c=1.

| 8K prompt, 400 tokens, greedy | c=1 tok/s per stream (code / prose / structured) | c=4 aggregate (agg decode) | c=8 aggregate (agg decode) |
|---|---|---|---|
| plain (`--drafter off`) | 49.33 / 49.12 / 48.72 | 70.99 / 69.77 / 69.99 (81.35 / 79.76 / 80.01) | 86.04 / **85.18** / **85.16** (93.17 / 92.14 / 92.15) |
| DFlash2 (`RadixArk/Qwen4-35B-A3B-Dflash2`) | **63.37 / 59.09 / 57.91** (+28.5% / +20.3% / +18.9%) | **77.86 / 72.56 / 72.00** (90.58 / 83.48 / 82.71) | **89.64** / 84.93 / 83.89 (97.70 / 91.93 / 90.69) |

| 128K context, c=1, 400 tokens, greedy | decode tok/s (code / prose / structured) | prefill tok/s | TTFT | model + KV (one stream, 132,096 window) |
|---|---|---|---|---|
| plain (`--drafter off`) | 33.09 / 40.06 / 46.03 | 3,279.9–3,280.7 | 39.95–39.97 s | 30.81 + 1.79 GiB |
| DFlash2 (`RadixArk/Qwen4-35B-A3B-Dflash2`) | **68.11 / 55.27 / 56.28** (+105.8% / +38.0% / +22.3%) | 3,268.3–3,269.2 | 40.09–40.11 s | 31.65 + 1.95 GiB |

Recipe: **DFlash2 for 1–4 streams and 128K c=1** (+18.9–28.5% at 8K c=1, +2.9–9.7% at 8K c=4, +22.3–105.8% at 128K c=1),
and **drafts off for c=8 prose/structured** (DFlash2 retains +4.2% on c=8 code, −0.3% to −1.5% on prose/structured).

## Engine and artifacts

| Item | Value |
|---|---|
| Host / GPU | `DGX Spark #4` (NVIDIA GB10 DGX Spark 121 GiB, `sm_121`, 2,200 MHz GPU clock limit (`nvidia-smi -lgc`)) |
| Engine | TensorFold `a755bf83` + `e8d655b3858df49e6c7b95984b8ced2f38b207be` (pre-built `sm_121` binary staged from `DGX Spark #2`) |
| `tensorfold-native` sha256 | `a7644bd682ab1d46c96eafa4c569e85ffc5fe63fa2ae573276f240b3bb118147` |
| `tf-fitq-admit` sha256 | `50b7ea647a3400dfa2d441aabf80a0686307e2702de7fbe9e976aafd274ab21f` |
| Weights | `20261204-qwen4-35b-a3b-96gb/out/model.fitq`, 48,431,239,424 B (48.431 GB), `file_sha256` `7f11e5a3af95a1c2c2de1c0e350dd1f471f0d9ed28ef0325f27245d9a6e80c01`, `weights_sha256` `020ee0c7ad959cf85b0fca661740d24078d28e7684cd2b5cb6adc48db0b62485` |
| Folder extras | Symlinked serve dir (`serve-model/`) adding `tokenizer.json` and `chat_template.jinja` from `tokenizer-compat/` without modifying the verified output directory |
| DFlash2 drafter | `RadixArk/Qwen4-35B-A3B-Dflash2` (staged from `DGX Spark #2`, `SHA256SUMS` OK) |
| Serve flags | `--backend cuda --context 16384 --parallel 8` (8K) or `--context 132096 --parallel 1` (128K), `--no-thinking --prompt-cache-gib 0`, `--drafter off|<dir>`; fp8 KV (default) |
| Harness | `bench/speed_receipt.py --calibrate-prompts` (prompt tokens within ±0.71% at 8K, ±0.023% at 128K; per-stream nonces), 3 reps per cell |

## Gates

| Gate | Result |
|---|---|
| quantizer settings kept private header audit | PASS: 32,196 tensors, quantizer settings kept private, `max(rot_out) = 128`, 0 tensors > 4096 (no re-encode needed) |
| `tf-fitq-admit --card-cap 96` | PASS: ADMITTED 205/205 non-MTP groups, 0 refused, 1 skipped (`mtp head`), 25.30 GiB card-resident (`admit_6p0_96gb_cap96.log`) |
| Greedy parity, 6 prompts × 128 tokens (code, prose, structured, math, multilingual, tools) | plain: repeat **6/6**, solo = 6-way concurrent **6/6**; DFlash2: repeat **6/6**, solo = 6-way concurrent **6/6**, **= plain 6/6**; 0 empty/bad replies (`parity_plain.json`, `parity_dflash2.json`) |
| `memguard.sh` (2.5 GiB soft / 4 s / 1.0 GiB hard) | 0 triggers across all 4 server runs; lowest `MemAvailable` 57.58 GiB (`srv_*.summary.json`) |

## Speculative decoding statistics (server counters)

| Run | requests | tokens per verify round | accepted / proposed |
|---|---|---|---|
| DFlash2 8K (c=1/4/8) | 120 | 1.814 | 20,789 / 42,085 (49.4%) |
| DFlash2 128K (c=1) | 15 | 1.908 | 1,706 / 3,591 (47.5%) |

**Clock note:** the `"clocks": "stock"` field in this receipt's JSON files predates the clock-limit check and is wrong: the DGX Spark ran with a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`).
