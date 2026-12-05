# Internal run · Native FITQ packed4 MTP vs DFlash2-FITQ-6.00bpw vs plain on DGX Spark #5 (5.00-bpw target)

Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`), equal collaborators.

**Verdict: REJECT native MTP; DFlash2-FITQ-6.00bpw stays the drafter.** TensorFold `e8d655b38` serves the pack's own MTP head natively (`--drafter mtp`, no flags, zero rebuild), and its output is **exact**: 48/48 parity requests matched plain, and all 234 speed streams matched. It is still slower than plain decode at every concurrency. Its mean accept length is only **dl ≈ 1.22–1.30 tokens per round**, and the draft step makes each round 36–55% longer. On the same binary, the Morrowmake DFlash2-FITQ-6.00bpw drafter is +37% at c=1 and +6% at c=4, and ties plain at c=8.

## Setup

- Host: gb10-n5, NVIDIA GB10 (`sm_121`), driver 580.178.04. GPU clock limit 2,200 MHz (`nvidia-smi -lgc`): SM at 2,184 MHz at the start of every arm. Every server ran under memguard (2.5 GiB / 4 s / 1.0 GiB). All jobs ran through `the internal benchmark runner run --profile iterate`.
- Engine: TensorFold `e8d655b3858df49e6c7b95984b8ced2f38b207be`, the internal run binary `tensorfold-native` 1.3.7, sha256 `a7644bd6…`. No rebuild and no kernel edits.
- Target: the internal run Qwen4-35B-A3B FITQ 5.00-bpw r4096 pack, `model.fitq` sha256 `33846eb9…`. It holds 528 packed4 and 13 exact `mtp.*` tensors.
- Arms, served in the order P1 → M1 → D1 → P2:
  - **P**: plain, `--drafter off`.
  - **M**: native MTP, `--drafter mtp` (the server reports `drafts: MTP + copies`).
  - **D**: `--drafter` Morrowmake/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw-Morrowmake@df32b98, `.fitq` sha256 `d93c0dcd…`.
- Server settings: `--context 16384 --parallel 8 --no-thinking --prompt-cache-gib 0`, greedy decoding.
- Prompts: 8,192 calibrated input IDs, 400 output IDs, code/prose/structured × 2 reps, at c=1/4/8. No prefill sweep, per the Owner Directive.
- Harness: The earlier run's, unchanged except for an `mtp` mode. [Runner](harness/run.sh) · [Digests](load/load-digests.txt)

## Engine wiring (step a)

`--drafter mtp` is already wired for FITQ in `e8d655b38`. The server loaded the pack in 22.3 s and allocated a 32 MiB bf16 draft KV per stream. On a streaming 8K probe it drafted 25 tokens over 25 rounds and accepted 6. There is no CLI gap. The quality gap is in acceptance (see review follow-up below). [Loader lines](load/load-m-drafter-lines.txt) · [Probe](load/load-m-probe.json) · [serve --help](build/serve-help.txt)

## Exact parity (step b, `fast_gate.py --quality-mode exact --parity-first --tier 1`)

The panel had 48 requests of 128 greedy IDs: 8 short and 8 exactly 8,192-ID prompts, each run at c=1, 4 and 8. Each arm ran on a cold server from the same binary and pack.

| Comparison | Requests equal | IDs |
|---|---:|---:|
| MTP vs plain | **48/48** | 6,144 |
| DFlash2-FITQ6 vs plain | **48/48** | 6,144 |
| c=4 and c=8 vs solo c=1, within each server | 0 mismatches | |
| `fast_gate` spec_0 (c=1 slice) / spec_8 (c=8 slice) | **PASS / PASS** for both M and D | 2,048 + 2,048 per candidate |

Every request in both drafted arms had rejected drafts, so the verify path ran. [Parity summary](parity/parity-summary.json) · [fast_gate M](parity/fast-gate-m.json) · [fast_gate D](parity/fast-gate-d.json)

## Speed: matched P1 → M1 → D1 → P2 (aggregate decode tok/s, median of 6)

| c | P1 | M1 | D1 | P2 | M vs faster P (95% CI) | D vs faster P (95% CI) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 51.39 | **50.75** | **71.23** | 51.96 | −2.3% (−9.0% to +0.0%) | **+37.1%** (+11.3% to +74.5%) |
| 4 | 85.55 | **70.16** | **90.90** | 85.54 | **−18.0%** (−20.8% to −16.7%) | **+6.25%** (+1.7% to +15.8%) |
| 8 | 99.96 | **82.06** | **100.44** | 99.87 | **−17.9%** (−21.3% to −16.2%) | +0.5% (−3.1% to +9.6%) |

P1 and P2 agree within 1.1% in every cell. All 234 M1, D1 and P2 streams matched P1's IDs exactly, 93,600 greedy IDs in total.

| c | Arm | tok/s code / prose / structured | ms/round | **dl (tok/round)** | drafted/round | accept rate |
|---:|---|---|---:|---:|---:|---:|
| 1 | P | 51.6 / 51.8 / 51.7 | 19.4 | 1.00 | 0 | – |
| 1 | M | 51.2 / 47.4 / 51.3 | 26.4 | **1.297** | 1.20 | 24.8% |
| 1 | D | 90.9 / 58.0 / 71.2 | 28.2 | **1.956** | 2.05 | 46.6% |
| 4 | M | 71.1 / 68.7 / 70.3 | 49.4 | **1.222** | 1.20 | 18.5% |
| 4 | D | 98.9 / 88.3 / 90.9 | 59.3 | **1.824** | 1.64 | 50.4% |
| 8 | M | 83.7 / 80.1 / 82.1 | 69.5 | **1.224** | 1.21 | 18.6% |
| 8 | D | 109.7 / 98.7 / 100.4 | 79.2 | **1.827** | 1.67 | 49.5% |

Plain rounds take 19.4 / 35.7 / 44.8 ms at c=1/4/8. The plain workload rows in the table above give the median of P1 and P2.

Why MTP loses: one MTP round costs 1.36× a plain step at c=1 and 1.38–1.55× at c=4/8, but it yields only 1.22–1.30 tokens. The break-even dl is about 1.36 at c=1 and about 1.55 at c=8. DFlash2's rounds cost about as much, but they yield about 1.83–1.96 tokens. [ABA summary](speed/aba-summary.json)

## Review follow-up (engine gap, no CLI gap)

FITQ packed4 MTP drafting is wired and exact, but acceptance is low: 18.6–24.8% per draft with about 1.2 drafts per round. The draft step also adds 7 ms per round at c=1 and 25 ms per round at c=8. Two hypotheses are worth one ticket:

1. **Head quality.** The 528 packed4 `mtp.*` linears may lose too much draft accuracy. A test: serve the same pack with the MTP head kept exact or BF16, if the loader allows it. The binary has a `4 or 16 (MTP weight bits; unset or blank defaults to 4)` switch (see [strings](build/strings-mtp.txt)), but this run did not identify or use it.
2. **Draft-step cost at c≥4.** The MTP draft step is not batched as well as DFlash2's.

Until then, the FITQ serving default stays DFlash2-FITQ-6.00bpw at c≤4 (plus the P0 `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=8` guard) and plain at c=8.

## Memory

None of the 9 servers (1 load, 3 parity, 4 ABA) tripped memguard. The lowest MemAvailable was 64.39 GiB, during D1. Peak server RSS was 20.75 GiB for P, 21.70 GiB for M and 22.41 GiB for D.

## Files

- `harness/`: runner, gates, parity summary, fast_gate adapter (`parity_ids.py`) and ABA summarizer.
- `load/`, `parity/`, `speed/`: raw JSONs, metrics, GPU state, memguard records and gzipped server logs.
- `build/`: digests, environment, `serve --help` and the MTP symbol strings.
- `archive-decision.json`: the archived verdict.
