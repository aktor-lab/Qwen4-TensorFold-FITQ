# Internal run · Self-quantized DFlash2 FITQ 4.00-bpw drafter vs Morrowmake FITQ 6.00-bpw drafter on DGX Spark #5 (5.00-bpw target)

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai), equal collaborators.

**REJECT. Keep the 6.00-bpw (t6) drafter.** We quantized RadixArk's BF16 DFlash2 drafter to FITQ 4.00 bpw (t4) ourselves. It loads, verifies and keeps the target output exact: 48 of 48 greedy requests (6,144 IDs) matched the plain target. But on the internal run 5.00-bpw target it decodes **1.4–3.1% slower at c=1** than the Morrowmake 6.00-bpw drafter, and 0.3–0.6% slower at c=8. Both A arms agree within 0.03% at c=1, so the c=1 loss is well outside noise. The t4 drafter also accepts slightly fewer draft tokens: the mean accept length dl is 1.906 against 1.919. It saves 67 MB on disk and 0.07 GiB of drafter matrices on the device, which does not pay for the lost speed.

## Setup

| | |
|---|---|
| Host | DGX Spark #5, GB10 `sm_121`, 2,200 MHz GPU clock limit (`nvidia-smi -lgc`). Every job ran through `the internal benchmark runner run --profile iterate` under memguard (2.5 GiB soft floor, 4 s window, 1.0 GiB hard floor). [Environment](load/run-environment.txt) |
| Engine | TensorFold `e8d655b3858df49e6c7b95984b8ced2f38b207be`, `tensorfold-native` SHA-256 `a7644bd6…` (the internal run build), zero rebuild. [Digests](load/load-digests.txt) |
| Target | Internal run Qwen4-35B-A3B FITQ 5.00-bpw r4096 + packed4 MTP pack, `model.fitq` `33846eb9…` |
| A (control) | `Morrowmake/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw-Morrowmake`, 455,691,776 B, `d93c0dcd…`, 47 t6 linears, 0.28 GiB of FITQ matrices and kit plus 0.19 GiB of scratch on the device |
| B (candidate) | Self-quantized from `RadixArk/Qwen4-35B-A3B-Dflash2` BF16 (`SHA256SUMS` check passed). It is 388,713,920 B, `c48f755a74aa6d367507761b68855b6eda64cd0666c589e46433498e7a0ad1c6`, 47 t4 linears plus 34 exact tensors, using 0.21 GiB of FITQ matrices and kit plus 0.19 GiB of scratch on the device |
| Serve | `--context 16384 --parallel 8 --no-thinking --prompt-cache-gib 0`, greedy decoding. No prefill sweep, per the Owner Directive |

## 1 · Quantize and verify

We ran quantizer settings kept private from the `morrowmake/fitq@42d29304` worktree, the same patched tree as internal runs. Quantizer settings kept private. The run took 184 s with 0 memguard trips. `fitq verify --write-sha256` reported **PASS**: 128 payload hashes, 102,144 FP16 scales finite, and drafter GPU weights of 0.362 GiB. A header audit found **max quantizer settings kept private = 2048**, with 0 records above 4,096. The drafter pairs with `qwen4_moe` `config_sha256=14f1a743…`. quantizer settings kept private

**Packaging note:** quantizer settings kept private writes only `drafter.fitq` and its `.sha256`. TensorFold e8d655b3 then refuses the folder with `FileNotFound`. It loads once the upstream `config.json` is placed next to the `.fitq`. That file is byte-identical to Morrowmake's and to the `source.config` pinned in the drafter meta (`62812584…`). Any shipped drafter folder needs that file.

## 2 · Exact parity (fast_gate `--quality-mode exact --parity-first`)

Three cold servers (plain `--drafter off`, A and B) each served the same 48 requests of 128 greedy IDs: 8 short prompts and 8 prompts of exactly 8,192 IDs, each at c=1, c=4 and c=8.

| Comparison | Requests equal | IDs |
|---|---:|---:|
| **B vs plain target** | **48/48** | 6,144 |
| B vs A | 48/48 | 6,144 |
| A vs plain target | 48/48 | 6,144 |
| c=4 and c=8 vs solo c=1, within each server | 0 mismatches | |

`fast_gate.py` (tier 1, exact): **PASS**. spec_0 is the c=1 requests (2,048 IDs) and spec_8 is the c=4 and c=8 requests (4,096 IDs), both checked against the plain target. All 48 B requests had rejected draft positions, so the verify path was exercised. Mean tokens per round over the panel: A 1.836, B 1.813. [Parity summary](parity/parity-summary.json) · [Gate](parity/fast-gate-pass.json)

## 3 · Speed: matched cold A1 → B1 → A2 (`bench/speed_receipt.py --profile iterate`)

Prompts were 8K and calibrated (`--calibrate-prompts --cal-cache`), with a per-stream nonce, code and structured workloads, 200 output tokens and 2 reps. The table shows median aggregate decode tok/s.

| Workload | Streams | A1 (t6) | **B1 (t4)** | A2 (t6) | A1/A2 spread | B vs faster A |
|---|---:|---:|---:|---:|---:|---:|
| code | 1 | 75.81 | **73.49** | 75.81 | 0.00% | **−3.06%** |
| structured | 1 | 81.65 | **80.51** | 81.63 | 0.02% | **−1.40%** |
| code | 8 | 65.86 | 65.67 | 65.64 | 0.33% | −0.29% |
| structured | 8 | 63.63 | 63.23 | 63.15 | 0.75% | −0.63% |

| Arm | dl (tokens per round) | Accept rate | Peak server RSS | Min MemAvailable | memguard trips |
|---|---:|---:|---:|---:|---:|
| A1 | 1.919 | 55.9% | 21.70 GiB | 65.95 GiB | 0 |
| B1 | **1.906** | **54.7%** | 21.56 GiB | 66.47 GiB | 0 |
| A2 | 1.918 | 55.9% | 21.74 GiB | 65.98 GiB | 0 |

dl and the accept rate come from the server's `/metrics` counters over the whole run, covering all cells, warmup and calibration probes. The c=8 figures from `speed_receipt.py` include staggered 8K prefill: the median TTFT is about 17 s at 200 tokens. They are therefore lower than the internal run harness's pure-decode c=8 figures, and should be compared only within this table. [ABBA summary](speed/aba-summary.json)

## Drafter size

| | A: t6 (Morrowmake) | B: t4 (self) | Δ |
|---|---:|---:|---:|
| File | 455.7 MB | 388.7 MB | −14.7% |
| FITQ matrices and kit on the device | 0.28 GiB | 0.21 GiB | −0.07 GiB |
| Drafter scratch on the device | 0.19 GiB | 0.19 GiB | 0 |
| Draft KV per stream at 16K | 33.65 MB | 33.65 MB | 0 |

GB10 is a unified-memory system, so `nvidia-smi` reports no per-process VRAM. The device figures above come from TensorFold's loader lines ([A](load/load-a-drafter-lines.txt) · [B](load/load-b-drafter-lines.txt)). The 34 exact tensors (norms, biases and selector) do not shrink, so the file shrinks by only 15% even though the linears drop from 6 to 4 bits.

## Why

The t4 drafter reads about 0.07 GiB fewer bytes per drafter pass. At GB10's ~242 GB/s that is at most about 0.3 ms out of a c=1 round of roughly 25 ms. We did not profile, but the observed result fits this budget: rounds did not get shorter, and the coarser t4 code loses some draft quality. dl fell by 0.7% and the accept rate by 1.2 pp, which is enough to turn a saving under 1.2% into a 1.4–3.1% loss at c=1. At c=8, batched target verification dominates and the difference is close to noise. The 6→4-bit step therefore does not repeat the BF16→t6 gain from internal runs, which came from a ~1.8× byte cut.

## Files

`harness/` holds the runner (`run.sh quant|load|parity|aba`), the internal run `gates.py`/`guarded.sh`/`prompts.py` (port 19162), the parity-to-fast_gate adapter, the metrics dl extractor and the summaries. `quant/`, `load/`, `parity/` and `speed/` hold the raw logs, JSONs, `/metrics` scrapes and memguard records.

**Clock note:** the `"clocks": "stock"` field in this receipt's JSON files predates the clock-limit check and is wrong: the DGX Spark ran with a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`).
