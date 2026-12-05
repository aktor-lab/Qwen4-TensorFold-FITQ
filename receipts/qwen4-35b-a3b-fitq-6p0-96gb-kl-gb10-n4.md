# Qwen4-35B-A3B FITQ 1.0 6.00 bpw (`96gb`, quantizer settings kept private): KL and quality vs BF16, DGX Spark (`DGX Spark #4`, GB10 `sm_121`). Internal run receipt

**Collaborators:** **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**, equal co-authors.

Date 2026-12-04. Stock clocks. The eval ran under `memguard.sh` (2.5 GiB soft / 4 s / 1.0 GiB hard):
**0 triggers**, lowest `MemAvailable` **97.40 GiB**, peak process-group RSS **71.55 GiB**, wall time 292 s.
Raw files: [`gb10-n4-20261204-8fb58f/`](gb10-n4-20261204-8fb58f/). Machine-readable summary:
[`qwen4-35b-a3b-fitq-6p0-96gb-kl-gb10-n4.json`](qwen4-35b-a3b-fitq-6p0-96gb-kl-gb10-n4.json).

## Verdict: KEEP

Compared with the 4.00 bpw r4096 file, the 6.00 bpw file has **33 % lower forward KL** (0.02479 vs 0.03695 nats/token)
and **1.07 pp higher top-1 agreement** (95.03 % vs 93.97 %). It also has a third as many high-confidence flips (8 vs 25).
KL is lower in all six domains. Perplexity stays within ±0.1 % of BF16. The cost is **+21 % file bytes** (48.43 GB vs 40.01 GB).

## Artifact

| Item | Value |
|---|---|
| File | `gb10-n4:~/runs/20261204-qwen4-35b-a3b-96gb/out/model.fitq`, 48,431,239,424 B |
| `file_sha256` | `7f11e5a3af95a1c2c2de1c0e350dd1f471f0d9ed28ef0325f27245d9a6e80c01`. I re-hashed it on DGX Spark #4 for this item and it matches the recorded value ([`model.fitq.sha256.check`](gb10-n4-20261204-8fb58f/model.fitq.sha256.check)) |
| `weights_sha256` | `020ee0c7ad959cf85b0fca661740d24078d28e7684cd2b5cb6adc48db0b62485` (internal run) |
| Recipe | quantizer settings kept private → 6.00 bpw, quantizer settings kept private, quantizer settings kept private |
| BF16 reference | `gb10-n4:~/models/Qwen--Qwen4-35B-A3B` (51 files, 106 GB) |

## Method (same as the 4.00 bpw internal run eval)

`fitq eval` (fitq `98378b86`) ran through quantizer settings kept private ([`kl_eval.sh`](gb10-n4-20261204-8fb58f/kl_eval.sh)) with the same settings as the 4.00 bpw eval:
the bundled 6-domain held-out set, **32 rows × 2048 = 65,504 predictions**, the A8 activation route, bf16 layer execution, and
`--model-settings quant/fitq/models/qwen4_moe.json`. The evaluated token stream is **identical**: `ids_sha256
ac6f80788160a32977aa2988c966caca78d1e3aa372c676fc38eb413bacbeeab` matches the internal run report. Domain rows are chat 6, code 6,
math 5, multilingual 5, structured 5 and tools 5.

## Results: BF16 vs FITQ

| | 4.00 bpw r4096 (internal run, DGX Spark #2) | **6.00 bpw 96gb (internal run, DGX Spark #4)** | Δ |
|---|---|---|---|
| Forward KL mean (nats/token) | 0.03695 | **0.02479** | −32.9 % |
| KL p95 / p99 / max | 0.152 / 0.517 / 7.32 | **0.098 / 0.356** / 11.57 | |
| Row KL median / worst row | 0.0264 / 0.1561 | **0.0158 / 0.1163** | |
| Top-1 / top-5 agreement | 93.97 % / 99.71 % | **95.03 % / 99.87 %** | +1.07 pp / +0.15 pp |
| High-confidence flips (p ≥ 0.9) | 0.0752 % (25 / 33,226) | **0.0241 % (8 / 33,181)** | −68 % |
| Perplexity FITQ vs BF16 | 3.807 vs 3.813 (−0.17 %) | 3.808 vs 3.804 (+0.09 %) | |
| File size | 40.01 GB | 48.43 GB | +21.1 % |

| Domain | KL 4.00 → **6.00** | Top-1 4.00 → **6.00** | Top-5 4.00 → **6.00** | PPL BF16 / FITQ 6.00 | HC flips 4.00 → 6.00 |
|---|---|---|---|---|---|
| chat | 0.0306 → **0.0195** | 93.67 → **94.94 %** | 99.74 → **99.92 %** | 4.130 / 4.134 (+0.08 %) | 3 → 1 |
| code | 0.0243 → **0.0175** | 96.47 → **97.08 %** | 99.92 → **99.94 %** | 2.207 / 2.212 (+0.22 %) | 7 → 4 |
| math | 0.0267 → **0.0185** | 95.88 → **96.54 %** | 99.87 → **99.94 %** | 2.124 / 2.123 (−0.05 %) | 3 → 1 |
| multilingual | 0.1046 → **0.0694** | 85.91 → **88.22 %** | 98.87 → **99.51 %** | 23.023 / 23.061 (+0.17 %) | 12 → 2 |
| structured | 0.0252 → **0.0170** | 94.07 → **95.26 %** | 99.87 → **99.91 %** | 4.376 / 4.377 (+0.02 %) | 0 → 0 |
| tools | 0.0140 → **0.0093** | 97.36 → **97.77 %** | 99.95 → 99.94 % | 1.703 / 1.705 (+0.09 %) | 0 → 0 |

Multilingual is still the weakest domain at both bit rates. Its KL is about 3.7× the mean at 6.00 bpw (2.8× at 4.00 bpw).

## Caveats

- **Different hosts and Python environments.** The 4.00 bpw run used DGX Spark #2 with `~/qwen4-fitq/.venv`. This run used DGX Spark #4 with
  `~/venv-fitq` and `transformers-qwen4/site`. In this environment `causal_conv1d` falls back to the PyTorch reference implementation.
  The BF16 reference perplexity therefore differs (3.804 here vs 3.813). KL, top-k and flips are each scored against the BF16
  pass of the same run, so the 4.00-vs-6.00 comparison is still within-run vs within-run. Do not compare perplexity across the two runs at sub-0.3 % precision.
- **KL max** is 11.57 here vs 7.32 at 4.00 bpw. This is one token: p99 and the worst row are both lower. Single-token maxima vary from run to run (the
  Internal run file at 4.00 bpw had a max of 12.17).
- `fitq eval` picked batch size 8 automatically (16 on DGX Spark #2) and applied 20,592 tensors (20,754 at 4.00 bpw; this file omits MTP). Batch size affects throughput only.
- As in every `fitq eval` report, the 128 host-side PLE n-gram table tensors use the original host lookup, so their quantization
  error is not in these logits.
- I regenerated `kl_6p0_96gb.summary.json` with `LC_ALL=C`. The first write used the host's German locale, which printed decimal commas (`97,00`).
  The values come from the sampler's raw `.mem` file, kB: min `MemAvailable` 102,129,732 and peak RSS 75,024,428. `guarded.sh` now exports `LC_ALL=C`.
