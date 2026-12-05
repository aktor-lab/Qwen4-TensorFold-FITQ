# Qwen4-35B-A3B FITQ 1.0 4.00 bpw on TensorFold, DGX Spark (`DGX Spark #2`, GB10 `sm_121`) — internal run receipt

**Collaborators:** **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**, equal co-authors.

Date 2026-12-04. 2,200 MHz GPU clock limit (`nvidia-smi -lgc`). Every GPU process ran under `memguard.sh` (2.5 GiB soft / 4 s / 1.0 GiB hard):
**0 triggers**, lowest `MemAvailable` **67.84 GiB**, highest process-group RSS 78.5 GiB (the BF16-vs-FITQ eval).
Raw files: [`gb10-n2-20261204-e47d8d/`](gb10-n2-20261204-e47d8d/).

## Summary

- The internal run file (`weights_sha256 532eb895…`) does **not** load in TensorFold: its 83 hyper-connection read-outs
  (`*.input_mix_weight_down`, K = 4 × 2048 = 8192) carry quantizer settings kept private 8192, above the engine's 4096 block limit
  (FORMAT.md §7.2 lets engines refuse it). Re-encoded at quantizer settings kept private 4096 with quantizer settings kept private →
  **`Qwen4-35B-A3B-fitq-4p0-r4096`**, adopted as the TensorFold artifact. Quality is unchanged (KL table below).
- TensorFold `a755bf83` also stopped in `Store.detectNorms` (Flash Next's 48-layer / 10,240-wide constants). Fixed in
  `private lab engine` branch `qwen4-load-fixes` @ `e8d655b3858df49e6c7b95984b8ced2f38b207be`.
- With both: loads in 30–50 s, exact greedy parity for plain, MTP and DFlash2, and these speeds.

| 8K prompt, 400 tokens, greedy | c=1 tok/s per stream (code / prose / structured) | c=4 aggregate | c=8 aggregate |
|---|---|---|---|
| plain (`--drafter off`) | 53.6 / 53.7 / 53.8 | 72.7 / 72.4 / 72.3 | **87.4 / 86.9 / 86.9** |
| MTP (`--drafter mtp`) | 51.2 / 52.3 / 54.5 | 61.4 / 60.8 / 61.9 | 73.1 / 72.6 / 72.6 |
| DFlash2 (`RadixArk/Qwen4-35B-A3B-Dflash2`) | **76.5 / 65.7 / 62.7** | **78.4 / 73.5 / 72.3** | 90.6 / 85.4 / 83.5 |

| Long context, c=1 | plain tok/s (code / prose / structured) | DFlash2 tok/s | prefill tok/s | TTFT | model + KV (one stream) |
|---|---|---|---|---|---|
| 32K (32,791–32,834 tokens) | 53.3 / 53.1 / 53.3 | **80.1 / 62.4 / 65.6** | 2,855–2,873 | 11.4–11.5 s | 22.67 + 1.79 GiB (plain), 23.52 + 1.95 GiB (DFlash2) at a 132,096 window |
| 128K (131,051–131,072 tokens) | 39.2 / 41.3 / 50.1 | **73.5 / 63.9 / 67.8** | 2,806–2,821 | 46.5–46.7 s | same |

Recipe: **DFlash2 for 1–4 streams** (+17–43 % at c=1 8K, +35–88 % at 128K), **drafts off for 8 streams**.
MTP is rejected (−15 % at c=4/c=8).

## Engine and artifacts

| Item | Value |
|---|---|
| Engine | TensorFold `a755bf83` + `e8d655b38` (`private lab engine` `qwen4-load-fixes`), `zig build native -Doptimize=safe -Dnvcc=/usr/local/cuda/bin/nvcc` on DGX Spark #2 |
| `tensorfold-native` sha256 | a755: `72c1faf8…`; a755+fix (every serving number): `a7644bd682ab1d46c96eafa4c569e85ffc5fe63fa2ae573276f240b3bb118147` |
| Weights | `Qwen4-35B-A3B-fitq-4p0-r4096/model.fitq`, 40,005,459,712 B, sha256 `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a`, `weights_sha256` `670a2ce523cef966828db5531e51d586b7f745fab21a567a3b632fbcec73c28b` |
| Folder extras | `tokenizer.json`, `chat_template.jinja` from the release's `tokenizer-compat/` (TensorFold reads `tokenizer.json`; `tokenizer_config.json` must stay the converter's copy, its sha256 is pinned in `meta.source_files`) |
| DFlash2 drafter | `RadixArk/Qwen4-35B-A3B-Dflash2` (754 MiB, copied from DGX Spark #1, `SHA256SUMS` OK) |
| Serve flags | `--backend cuda --context 16384 --parallel 8` (8K cells) or `--context 132096 --parallel 1` (long), `--no-thinking --prompt-cache-gib 0`, `--drafter off|mtp|<dir>`; fp8 KV (default) |
| Harness | `bench/speed_receipt.py --calibrate-prompts` (prompt tokens within ±0.35 % of target; per-stream nonces), 3 reps per cell |

## Gates

| Gate | Result |
|---|---|
| `tf-cuda-test fitq-contract` (sm_121) | PASS: 62/62 kernels through gates 1–4, 19/19 planted controls red (78 s) |
| `tf-cuda-test qwen4 / route-rows / experts-rows / act-rows / block / absorb-batch` | PASS |
| `tf-fitq-admit` internal run file | REFUSED: 129 admitted, 84 refused (`input block 8192 is not one the kernels take`) — `admit_full.log` |
| `tf-fitq-admit` r4096 file | ADMITTED 212/212, 17.05 GiB card-resident — `admit_r4096.log` |
| `fitq verify` r4096 | PASS: 33,166 payload hashes, FP16 scales finite, source files verified |
| Host tests a755+fix | 190/197 pass, 7 skipped (same as a755) |
| Greedy parity, 6 prompts × 128 tokens (code, prose, structured, math, multilingual, tools) | plain: repeat 6/6, solo = 6-way concurrent 6/6; MTP: 6/6, 6/6, **= plain 6/6**; DFlash2: 6/6, 6/6, **= plain 6/6**. No empty or broken replies. Compared by exact reply text and completion token count (this backend serves no logprobs) |

## Quality: BF16 vs FITQ (`fitq eval`, held-out 6-domain set, 32 × 2048 = 65,504 predictions, A8 route)

| | Internal run file (`532eb895`) | r4096 (`670a2ce5`) |
|---|---|---|
| Forward KL mean (nats/token) | 0.03702 | **0.03695** |
| KL p95 / p99 / max | 0.148 / 0.522 / 12.17 | 0.152 / 0.517 / 7.32 |
| Top-1 / top-5 agreement | 93.98 % / 99.73 % | 93.97 % / 99.71 % |
| High-confidence flips (p ≥ 0.9) | 0.0752 % (25) | 0.0752 % (25) |
| Perplexity FITQ vs BF16 | 3.810 vs 3.815 (−0.11 %) | 3.807 vs 3.813 (−0.17 %) |
| KL by domain (chat / code / math / multilingual / structured / tools) | 0.0298 / 0.0237 / 0.0278 / 0.1069 / 0.0260 / 0.0121 | 0.0306 / 0.0243 / 0.0267 / 0.1046 / 0.0252 / 0.0140 |

The BF16 reference itself moved 3.815 → 3.813 between the two runs, so the differences are noise: **no regression
from the re-encode**. The re-encoded read-outs' relative weight error fell from 1.19 % to 0.95 % (mean over 80 plain8
records; quantizer settings kept private).

## Speculative decoding statistics (server counters, 8K cells unless noted)

| Drafter | tokens per verify round | accepted / proposed |
|---|---|---|
| MTP (+ copies) | 1.26 | 9,475 / 45,009 (21.1 %) |
| DFlash2 (+ copies) | 1.80 | 20,670 / 41,165 (50.2 %) |
| DFlash2, 32K + 128K | 1.92 | 3,429 / 7,397 (46.4 %) |

## Caveats

- The 8K/32K/128K prompts are the harness's padded synthetic context, so drafter acceptance on real long documents
  can differ. Short real prompts gave DFlash2 106–119 tok/s solo.
- c=4/c=8 aggregate includes the prefill of every stream's 8K prompt within the batch wall clock (harness definition).
- One first plain-8K run was voided: a `timeout 600` wrapper from the load test stopped the server during the
  prose c=8 cell (`void_speed_plain_8k_timeout.log`). The full rerun is the receipt; its numbers match the first run within 0.5 %.
- The Flash Next constants still bound by the CUDA pass (`private lab engine` `docs/qwen4-moe-cuda-port.md`) did not
  affect any route exercised here; review them before enabling other routes (TP2, Living Weights, captured kernels).

**Clock note:** the `"clocks": "stock"` field in this receipt's JSON files predates the clock-limit check and is wrong: the DGX Spark ran with a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`).
