# Internal run · internal run DFlash2 verify graphs cross-checked on DGX Spark #2 (4.00-bpw r4096)

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai), equal collaborators.

**REJECT for the 4.00-bpw GB10 cross.** The candidate reproduced every greedy integer token ID. The internal run c=8 DFlash2 gain did not carry over: DFlash2 c=8 measured 41.064 tok/s against the faster control at 41.145, a change of -0.20% with a paired 95% interval of -1.58% to +0.43%. DFlash2 c=4 improved by +0.73% (+0.02% to +0.88%), and DFlash2 c=1 regressed by -0.89% (-2.18% to -0.67%). Every cell stayed inside the 2% regression gate. This result applies only to the 4.00-bpw pack on DGX Spark #2. It does not overturn the internal run KEEP for the 6.00-bpw pack on DGX Spark #4.

## Binaries

No build ran. DGX Spark #1 built both binaries for internal run. They were copied to DGX Spark #2 and SHA-256 verified on both hosts. [DGX Spark #1 hashes](build/gb10-n1-source.sha256) · [DGX Spark #2 hashes and environment](build/run-environment.txt)

| Arm | Commit | DGX Spark #1 path in `~/runs/20261204` | SHA-256 |
|---|---|---|---|
| A (parent) | `e8d655b3858df49e6c7b95984b8ced2f38b207be` | `build-base/native/bin/tensorfold-native` | `91e292f387ac721e9efadbc610c30df567dddb805855b57b0191620b751dad44` |
| B (candidate) | `dd2cfe0adf2ac88ab8be72b4635506692e00254e` | `build-fixed/native/bin/tensorfold-native` | `b7919e54876f50305e60a854b32a85e0e54edb849309524da7e8b52cd7b31e64` |

Note: DGX Spark #2 had no SHA-matched parent binary already staged, so this run used the internal run A build, which is the same one used in the internal run receipt.

## Settings

The model was Qwen4-35B-A3B FITQ 4.00-bpw r4096, with `model.fitq` SHA-256 `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a`, the same file as internal runs. The drafter was local RadixArk DFlash2 (`model.safetensors` `50dd263e…`). Every server had `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=12` and `TF_FLASHNEXT_PLE_HOLD=anon` pinned, which are the internal runs values. The serve flags were `--backend cuda --context 16384 --parallel 8 --no-thinking --prompt-cache-gib 0`, with FP8 KV, greedy sampling and a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`). Every server ran under `memguard.sh` with a 2.5 GiB soft floor held for 4 s and a 1.0 GiB hard floor. The harness is the earlier run's, changed only in its paths, model name and host check. [Runner](harness/run.sh)

## Parity (parent oracle → candidate, exact integer IDs)

The candidate matched the parent on all 192 requests and 15,360 greedy integer token IDs. Plain and DFlash2 each ran eight short prompts and eight prompts of exactly 8,192 IDs, at c=1, c=4 and c=8, with caps of 32 and 128. Concurrent runs also matched the solo runs. All 96 DFlash2 requests had rejected draft positions, with 37 distinct drafted/accepted pairs at cap 32 and 41 at cap 128. All six parity servers finished with zero memguard trips. [Parity summary](parity/parity-summary.json)

## Cold ABBA (A1, B1, B2, A2 per mode, `--answer-room 0 --prompt-cache 0`)

Each request used exactly 8,192 input IDs and 128 output IDs, with code, prose and structured workloads and two samples per cell. All 468 non-A1 comparisons matched A1 exactly across 59,904 IDs. All eight arms finished with zero memguard trips, and minimum MemAvailable was 71.1 GiB.

### Active-span aggregate decode (first output of any stream → last output of any stream)

| Mode | c | Pooled A tok/s | Pooled B tok/s | B vs faster A | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| plain | 1 | 53.162 | 53.373 | +0.17% | -0.23% to +0.57% |
| plain | 4 | 43.091 | 43.036 | -0.29% | -0.46% to -0.07% |
| plain | 8 | 41.409 | 41.394 | -0.16% | -0.50% to -0.01% |
| dflash2 | 1 | 69.528 | 68.959 | -0.89% | -2.18% to -0.67% |
| dflash2 | 4 | 44.213 | 44.545 | +0.73% | +0.02% to +0.88% |
| dflash2 | 8 | 41.102 | 41.064 | -0.20% | -1.58% to +0.43% |

### Summed per-stream decode (sum of 127 / (last − first) per stream)

| Mode | c | Pooled A | Pooled B | B vs faster A |
|---|---:|---:|---:|---:|
| plain | 1 | 53.162 | 53.373 | +0.17% |
| plain | 4 | 89.664 | 90.032 | +0.15% |
| plain | 8 | 133.210 | 133.471 | +0.17% |
| dflash2 | 1 | 69.528 | 68.959 | -0.89% |
| dflash2 | 4 | 102.565 | 104.610 | +1.96% |
| dflash2 | 8 | 146.048 | 145.448 | -0.93% |

### Median TTFT and active span

| Mode | c | TTFT A s | TTFT B s | Span A s | Span B s |
|---|---:|---:|---:|---:|---:|
| plain | 1 | 2.875 | 2.888 | 2.389 | 2.379 |
| plain | 4 | 8.177 | 8.186 | 11.789 | 11.804 |
| plain | 8 | 19.460 | 19.352 | 24.536 | 24.545 |
| dflash2 | 1 | 2.909 | 2.895 | 1.828 | 1.843 |
| dflash2 | 4 | 8.324 | 8.337 | 11.490 | 11.404 |
| dflash2 | 8 | 19.791 | 19.805 | 24.719 | 24.742 |

[ABBA summary](speed/abba-summary.json) · [Raw-arm audit](speed/abba-validation.json) · [Latency summary](speed/latency-summary.json)

## Interpretation

On DGX Spark #2 with the 4.00-bpw pack, the verify-graph buckets do not raise c=8 DFlash2 throughput, which was the KEEP criterion for internal run. The one gain that cleared its interval was DFlash2 c=4, at about +0.7% active-span and +2.0% summed decode. That gain is offset by a small but significant DFlash2 c=1 loss. The c=1 loss is plausible because the candidate replays padded row buckets, which adds launch rows (internal run measured +1.58 mean rows per verify). With the lighter 4.00-bpw weights, those rows cost more relative to the host-launch time the graph saves. Plain mode is flat, as expected, because the change only touches the shared DFlash2 verify path. At c=8 on this pack, DFlash2 is still slightly slower than plain (41.06–41.15 against 41.39–41.46 tok/s).
