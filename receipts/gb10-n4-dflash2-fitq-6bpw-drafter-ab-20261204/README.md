# Internal run · Morrowmake DFlash2 FITQ 6.00-bpw drafter vs BF16 DFlash2 on DGX Spark #4

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai), equal collaborators.

**KEEP.** Swapping the BF16 RadixArk DFlash2 drafter for Morrowmake's FITQ 6.00-bpw build raised DFlash2 c=1 decode from 66.569 to 69.659 tok/s, a gain of +4.54% with a paired 95% interval of +3.43% to +5.45%. c=4 rose +1.16% and c=8 rose +0.41%. Neither interval excludes zero, and neither cell regressed. Every greedy integer token ID matched the plain target and the BF16-drafter output.

## Setup

- Engine: the pinned internal run KEEP TensorFold `dd2cfe0adf2ac88ab8be72b4635506692e00254e`, binary SHA-256 `b7919e54…`, with zero rebuild ([receipt](../gb10-n4-df2-verify-graph-buckets-20261204/README.md)).
- Target: Qwen4-35B-A3B FITQ 6.00-bpw r4096 pack, `model.fitq` SHA-256 `7f11e5a3…`.
- A: `RadixArk/Qwen4-35B-A3B-Dflash2` BF16, `model.safetensors` SHA-256 `50dd263e…`.
- B: `Morrowmake/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw-Morrowmake` at revision `df32b98cc0a3`. The `.fitq` is 455,691,776 bytes with SHA-256 `d93c0dcd9a15c504b8d37e5711d606e96b5907b4be6f27f849ba45ed42f232a1`, which matches the upstream `.sha256` file. It was downloaded straight to DGX Spark #4 at about 20:45 UTC, after [receipt](../gb10-n2-dflash2-fitq-6bpw-drafter-ab-20261204/README.md) found the repo returning 401 between 19:59 and 20:00.
- Server: 2,200 MHz GPU clock limit (`nvidia-smi -lgc`), eight slots, 16,384-token capacity, FP8 KV, greedy, thinking disabled, zero prompt cache. Every server ran under memguard with a 2.5 GiB soft floor, a 4 s window and a 1.0 GiB hard floor. [Environment and digests](build/run-environment.txt) · [Runner](harness/run.sh)

## Load

TensorFold dd2cfe0a loads the drafter natively with no flags: `FITQ linears (0 plain8, 47 t6): 0.28 GiB of FITQ matrices and kit, 0.00 GiB of exact tensors and 0.19 GiB of scratch`. The BF16 control uses 0.51 GiB of weights and 0.20 GiB of scratch, so B frees about 0.24 GiB of device memory. All 128 payload records passed the FITQ payload check. The streaming probe on an exact 8,192-ID prompt produced active drafts. [Loader lines](load/load-b-drafter-lines.txt) · [Probe](load/load-b-probe.json)

## Exact parity

The drafter served 48 requests of 128 greedy IDs each: eight short and eight exactly 8,192-ID prompts, each at c=1, c=4 and c=8. All 6,144 integer IDs matched both the internal run plain-target reference and the internal run BF16-drafter reference from the same binary. They also matched the solo c=1 run, 16/16/16 per concurrency against each anchor. All 48 requests had rejected draft positions, across 41 distinct drafted/accepted pairs. Over the panel the mean tokens per round was 1.858 for FITQ and 1.865 for BF16. [Parity summary](parity/parity-summary.json)

## Speed

The workload is the internal runs panel: code, prose and structured, with two samples each at c=1/4/8. Every request used exactly 8,192 input IDs, 128 output IDs and a distinct per-stream nonce. The metric is aggregate continuation tokens per interval, from the first output of any stream to the last output of any stream. Each arm started a cold server. Arms after the first had to reproduce the first arm's IDs exactly, or the run aborted.

### Iterate (A, B)

| Streams | A tok/s | B tok/s | Δ | A tok/round | B tok/round |
|---:|---:|---:|---:|---:|---:|
| 1 | 66.581 | 69.907 | +5.00% | 1.868 | 1.877 |
| 4 | 45.390 | 45.426 | +0.08% | 1.784 | 1.788 |
| 8 | 43.200 | 43.374 | +0.40% | 1.819 | 1.824 |

[Iterate summary](speed/iterate-summary.json)

### Qualify, matched cold A1 → B1 → B2 → A2

| Streams | A1 | B1 | B2 | A2 | Pooled A | Pooled B | B vs faster A | Paired 95% interval |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 66.634 | 69.820 | 69.453 | 66.552 | 66.569 | 69.659 | **+4.540%** | +3.427% to +5.450% |
| 4 | 44.920 | 45.853 | 45.709 | 45.325 | 44.927 | 45.852 | +1.164% | -0.105% to +2.088% |
| 8 | 43.363 | 43.540 | 43.532 | 43.293 | 43.339 | 43.540 | +0.409% | -0.109% to +0.875% |

| Streams | A ms/round | B ms/round | A tok/round | B tok/round | A accept rate | B accept rate |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 30.50 | 29.41 | 1.868 | 1.877 | 49.4% | 49.4% |
| 4 | 93.78 | 91.72 | 1.785 | 1.786 | 53.9% | 53.8% |
| 8 | 121.43 | 118.07 | 1.817 | 1.823 | 55.4% | 55.4% |

All 234 B1, B2 and A2 streams matched A1 exactly, a total of 29,952 greedy IDs. All eight servers in this item, covering load, parity, iterate and qualify, finished with zero memguard trips. The lowest MemAvailable was 62.44 GiB. SM clocks held at 2,190 MHz. [ABBA summary](speed/abba-summary.json)

## Why

Acceptance is unchanged: the per-draft acceptance rate is within 0.1 percentage points in every cell. The gain therefore comes from shorter rounds, not more accepted tokens. At c=1 the round time fell 3.6%, from 30.50 to 29.41 ms. The earlier run's Nsight profile attributed 8.0% of c=1 GPU time to the BF16 drafter matmuls (`glm_mm16_16/64`). The t6 FITQ kernels read about 1.8× fewer weight bytes, which shortens that serial drafter phase. At c=8 the target verify dominates, since drafter matmuls are 4.1% of GPU time there, so the gain shrinks to +0.4% and falls inside noise.

DGX Spark #4 c=8 DFlash2 reached 43.540 tok/s here, against the earlier run's matched best of 43.565 tok/s. Those two runs used different cold servers and are not a matched pair.
