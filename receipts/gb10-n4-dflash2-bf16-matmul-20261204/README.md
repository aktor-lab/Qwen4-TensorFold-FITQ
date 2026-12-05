# Internal run · GB10 DFlash2 BF16 matmul tiles

**REJECT.** The candidate preserved exact target token IDs and passed the SM121a resource audit. Cold end-to-end throughput declined at c1 and c8, and TTFT increased across all three concurrency levels.

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai) are equal collaborators.

## Workload

DGX Spark #4 GB10 (121 GiB), lease epoch 5, Qwen4-35B-A3B FITQ 6.00 bpw r4096 and RadixArk BF16 DFlash2. Parent `e8d655b3858df49e6c7b95984b8ced2f38b207be`. Candidate `e858226da52c6b12982fadf211b2337ff29fca31` adds two BF16 tiles selected by `TF_FLASHNEXT_DFLASH2_SMALL_TILES=1`. All four arms ran the same candidate binary with the switch off/on/on/off. The resource audit found identical SASS for all 22 original symbols.

Each arm was a fresh server with prompt caching disabled. Each c1/c4/c8 cell had six cold batches at 8,192 prompt tokens and 128 greedy output tokens per request. All 234 request sequences across B1/B2/A2 matched A1 exactly. Both switch settings also matched the independent plain-mode oracle at caps 32 and 128 across all 48 short/long c1/c4/c8 sequences per cap. All four ABBA guards exited cleanly, with 60.36 GiB minimum available RAM and 21.92 GiB maximum process-group RSS.

## Cold ABBA

Deltas compare the pooled candidate median with the better control-arm median. The confidence intervals use paired bootstrap resampling of the six workload batches.

| Concurrency | Decode A → B, pooled tok/s | Decode delta (95% CI) | End-to-end A → B, pooled tok/s | End-to-end delta (95% CI) | TTFT delta (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 66.805 → 66.748 | −0.086% (−0.466%, +0.096%) | 28.386 → 28.303 | −0.378% (−0.462%, −0.056%) | +0.526% (+0.342%, +0.721%) |
| 4 | 45.028 → 45.070 | +0.094% (−1.005%, +0.094%) | 36.125 → 36.130 | +0.015% (−0.955%, +0.015%) | +0.571% (+0.336%, +0.782%) |
| 8 | 43.121 → 43.144 | +0.030% (−0.881%, +0.783%) | 38.694 → 38.636 | −0.149% (−0.852%, +0.537%) | +0.447% (+0.230%, +0.587%) |

Nsight shape-matched draft-block elapsed changed by +0.281% at c1 and −0.059% at c8. Time in the kernels targeted by the change moved by +0.561% and −0.660%. The tiles reduced shared memory per CTA, with no material draft-block speedup. Hardware counters were unavailable under the driver's profiling permissions.

The SM121a ptxas and resource records show zero stack and spills for all four audited kernels. Candidate total static plus dynamic SMEM is 21,760 B for the M=8 path and 38,080 B for the M=64 path, below the 101,376 B ceiling. The native build passed 11/11 steps and targeted host tests passed 2/2. Broader host tests were blocked by the generated CUDA-attention shim compilation failure also seen on the parent. See [ABBA summary](evidence/abba-summary.json), [profile summary](evidence/profile-summary.json), and [Tier-0 audit](evidence/tier0.json).
