# Internal run · Morrowmake DFlash2 FITQ 6.00-bpw drafter vs BF16 DFlash2 on DGX Spark #5 (5.00-bpw target)

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai), equal collaborators.

**KEEP, not a breakthrough.** On DGX Spark #5 (GB10, `sm_121`) with the internal run FITQ 5.00-bpw r4096 MTP target, swapping the BF16 RadixArk DFlash2 drafter for Morrowmake's FITQ 6.00-bpw build raised 8K DFlash2 c=1 decode from 68.246 to 71.372 tok/s. That is **+4.58%**, with a paired 95% interval of +4.16% to +6.83%. c=4 rose +0.82% and c=8 rose +0.84%. Neither of those intervals excludes zero, and no cell regressed. Every greedy integer token ID matched the plain target and the BF16-drafter output. The c=1 gain is just under the +5% breakthrough bar. The result reproduces internal run (DGX Spark #4, 6.00-bpw target, c=1 +4.54%) on a second box and a second target tier.

## Setup

- Engine: the pinned internal run KEEP TensorFold `dd2cfe0adf2ac88ab8be72b4635506692e00254e`, binary SHA-256 `b7919e54…`, copied read-only from DGX Spark #4, with zero rebuild.
- Target: the internal run Qwen4-35B-A3B FITQ 5.00-bpw r4096 + packed4 MTP pack, `model.fitq` SHA-256 `33846eb9…`. The serve folder is the verified pack symlinked unchanged, plus `tokenizer.json` and `chat_template.jinja`, as in internal run.
- A: `RadixArk/Qwen4-35B-A3B-Dflash2` BF16, `model.safetensors` SHA-256 `50dd263e…`.
- B: `Morrowmake/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw-Morrowmake` at revision `df32b98cc0a3`, `.fitq` SHA-256 `d93c0dcd…`. It was copied read-only from DGX Spark #4, the internal run download, and `sha256sum -c` passed against the upstream `.sha256`.
- Server: 2,200 MHz GPU clock limit (`nvidia-smi -lgc`) (SM 2,184 MHz under load), eight slots, 16,384-token context, greedy, thinking disabled, prompt cache 0. Every server ran under memguard with a 2.5 GiB soft floor, a 4 s window and a 1.0 GiB hard floor. All jobs ran through `the internal benchmark runner run --profile iterate`. There was no prefill sweep, per owner policy. [Digests](build/load-digests.txt) · [Environment](build/run-environment.txt) · [Runner](harness/run.sh)

## Load

dd2cfe0a loads the drafter natively with no flags: `FITQ linears (0 plain8, 47 t6): 0.28 GiB of FITQ matrices and kit, 0.00 GiB of exact tensors and 0.19 GiB of scratch`. All 128 drafter payload records passed the FITQ payload check. A streaming probe on an exact 8,192-ID prompt produced active drafts. [Loader lines](load/load-b-drafter-lines.txt) · [Probe](load/load-b-probe.json)

## Exact parity (fresh references from the same binary and pack)

Three cold servers (plain `--drafter off`, A and B) each served the same 48 requests of 128 greedy IDs. The panel had eight short prompts and eight prompts of exactly 8,192 IDs, each run at c=1, c=4 and c=8.

| Comparison | Requests equal | IDs |
|---|---:|---:|
| B vs plain target | **48/48** | 6,144 |
| B vs A (BF16 DFlash2) | **48/48** | 6,144 |
| A vs plain target | 48/48 | 6,144 |
| c=4 and c=8 vs solo c=1, within each server | 0 mismatches | |

All 48 B requests had rejected draft positions, so the verify path was exercised. Over the panel the mean tokens per round was 1.845 for B and 1.835 for A. [Parity summary](parity/parity-summary.json)

## Speed: matched cold ABBA (A1 → B1 → B2 → A2), 8K calibrated prompts, 400 output IDs

This uses the internal run harness with 400 output IDs instead of 128, which matches the internal runs decode setting and avoids prefill contamination at c=8. Every request used exactly 8,192 input IDs and a distinct per-stream nonce. The panel was code, prose and structured, two reps each, at c=1/4/8. The metric is aggregate continuation tokens per interval, from the first output of any stream to the last output of any stream. All 234 B1, B2 and A2 streams matched A1's IDs exactly (93,600 greedy IDs).

| Streams | A1 | B1 | B2 | A2 | Pooled A | Pooled B | B vs faster A | Paired 95% interval |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 68.246 | 71.396 | 71.251 | 68.212 | 68.246 | 71.372 | **+4.58%** | +4.16% to +6.83% |
| 4 | 91.447 | 92.690 | 92.864 | 92.111 | 91.877 | 92.864 | +0.82% | −0.33% to +2.92% |
| 8 | 100.814 | 101.907 | 101.217 | 100.496 | 100.574 | 101.656 | +0.84% | −1.48% to +1.30% |

Spread (min to max sample, tok/s): at c=1, A was 54.5–89.1 and B was 57.5–92.7. At c=4, A was 87.1–104.5 and B was 88.6–105.0. At c=8, A was 97.6–111.7 and B was 98.0–113.6. The spread comes from the workloads, not from noise. A1 and A2 agree within 0.7% in every cell.

| Streams | Workload | A tok/s | B tok/s | Δ |
|---:|---|---:|---:|---:|
| 1 | code / prose / structured | 86.21 / 54.79 / 68.23 | 90.98 / 57.98 / 71.32 | +5.53% / +5.83% / +4.54% |
| 4 | code / prose / structured | 100.56 / 87.42 / 91.78 | 101.34 / 89.23 / 92.78 | +0.78% / +2.08% / +1.09% |
| 8 | code / prose / structured | 110.93 / 98.12 / 100.65 | 111.21 / 99.03 / 101.56 | +0.26% / +0.92% / +0.90% |

| Streams | A ms/round | B ms/round | A tok/round (mean accept length) | B tok/round | A accept rate | B accept rate |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 29.32 | 28.13 | 1.932 | 1.956 | 45.5% | 46.6% |
| 4 | 59.30 | 58.61 | 1.823 | 1.824 | 50.2% | 50.4% |
| 8 | 79.85 | 78.06 | 1.827 | 1.827 | 49.5% | 49.5% |

All 4 ABBA servers, plus the load server and the 3 parity servers, finished with zero memguard trips. The lowest MemAvailable was 66.81 GiB and the peak server RSS was 21.4 GiB. [ABBA summary](speed/abba-summary.json)

## Versus internal run (e8d655b3, 2 reps, not a matched pair)

Internal run measured 8K DFlash2 c=1 at 75.3 / 57.9 / 66.2 tok/s (code / prose / structured) on the e8d655b3 binary with the BF16 drafter. Here, dd2cfe0a with the FITQ drafter measured 91.0 / 58.0 / 71.3, and dd2cfe0a with the BF16 drafter measured 86.2 / 54.8 / 68.2. The earlier run's c=8 DFlash2 figures were 95.6 / 90.0 / 88.8; here B measured 111.2 / 99.0 / 101.6. Most of that c=8 gain comes from the earlier run's verify-graph buckets in dd2cfe0a, not from the drafter.

## Why

Acceptance is unchanged, within 1.1 pp at c=1 and 0.2 pp at c=4/8. The gain comes from shorter rounds: at c=1 the round time fell 4.1%, from 29.32 to 28.13 ms. The t6 FITQ drafter reads about 1.8× fewer weight bytes than the BF16 `glm_mm16` path, which shortens the serial drafter phase. Internal run measured that phase at about 8% of GPU time at c=1 and about 4% at c=8. At c=4 and c=8, batched target verification dominates and the gain stays inside noise.

## Files

`harness/` holds the runner, gates, ABBA and parity summarizers. Generated files land next to the scripts; they were sorted into subfolders here. `load/`, `parity/` and `speed/` hold the raw JSONs, metrics, GPU state and memguard records. `logs/` holds the gzipped ABBA server logs. `archive-decision.json` holds the archived verdict.
