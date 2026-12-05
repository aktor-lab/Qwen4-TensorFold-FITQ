# Spark 2 TensorFold FITQ 4.00 bpw profile and DFlash2 guard

Equal collaborators **Lasse (Maxrio9 / @lasse_ai)** and **Niklas Lenz (Nipale-ai / @niklaslenz_ai)**.

TensorFold `e8d655b38` on GB10 sm_121, Qwen4-35B-A3B 4.00 bpw r4096, Spark 2 lease 5. The eight-stream guards preserved the tested greedy outputs. Both guards fell short of plain c8 throughput.

## Calibrated 8K sweep

| Streams | Plain decode / E2E | DFlash2 decode / E2E | DFlash2 acceptance | Threshold eight decode / E2E | Threshold eight acceptance |
|---:|---:|---:|---:|---:|---:|
| 1 | 53.36 / 33.42 | 67.16 / 38.29 | 1053/2261 (46.6%) | 67.36 / 38.38 | 1053/2261 (46.6%) |
| 2 | 62.45 / 45.21 | 67.49 / 47.65 | 1982/3939 (50.3%) | 67.63 / 47.75 | 1983/3941 (50.3%) |
| 4 | 66.79 / 55.55 | 67.64 / 56.05 | 3985/7718 (51.6%) | 68.57 / 56.71 | 3986/7718 (51.6%) |
| 8 | 70.82 / 64.03 | 69.93 / 63.23 | 8041/15326 (52.5%) | 70.33 / 63.59 | 2568/5638 (45.5%) |

Each number is the pooled batch median across nine runs. Plain, default DFlash2 and threshold eight produced identical integer token IDs for all 135 matched requests. At c=8, code still favored default DFlash2 (72.40 vs 70.82), while prose and structured text favored plain (70.65 vs 69.31 and 70.83 vs 69.93). Threshold eight leaves the kept-tap ingest path active. It improved the pooled c8 median by 0.40 tok/s over default DFlash2 and still trailed plain by 0.49 tok/s.

Plain peak process GPU memory was 21,822 MiB. Default DFlash2 used 25,098 MiB and threshold eight used 25,031 MiB. Minimum host MemAvailable was 72.71, 67.93 and 68.06 GiB, respectively. All three arms had zero memguard fires.

The [protocol](PROTOCOL.md) and [full timing, acceptance and memory data](evidence/speed-summary.json) describe the common decode window and E2E metrics.

## Concurrency crossover

DFlash2 first fell behind plain at **c=5** on the pooled calibrated 8K panel. The pooled median favored plain at c=5, c=6, c=7, c=8. Prose first favored plain at c=5. Structured text first favored plain at c=6. Code favored DFlash2 at all eight tested concurrencies.

| Streams | Batches per mode | Plain decode tok/s | DFlash2 decode tok/s | Pooled change | Code | Prose | Structured text |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9 | 53.36 | 67.16 | +25.85% | +39.58% | +13.78% | +27.09% |
| 2 | 9 | 62.45 | 67.49 | +8.06% | +20.38% | +7.39% | +6.16% |
| 3 | 3 | 64.70 | 67.59 | +4.47% | +10.70% | +3.19% | +4.47% |
| 4 | 9 | 66.79 | 67.64 | +1.28% | +7.42% | +1.36% | +1.40% |
| 5 | 6 | 68.41 | 68.32 | -0.12% | +5.31% | -0.69% | +0.02% |
| 6 | 6 | 68.99 | 68.59 | -0.57% | +4.39% | -1.04% | -0.48% |
| 7 | 6 | 69.90 | 69.54 | -0.51% | +2.55% | -2.41% | +0.00% |
| 8 | 9 | 70.82 | 69.93 | -1.26% | +2.23% | -1.90% | -1.26% |

The c5–7 cells were repeated with the cold serving order reversed. At c=5, the exploratory paired interval was -0.70% to +5.31%. These are observed crossovers for this panel. Small differences at the boundary can change with the prompt mix. Plain and DFlash2 matched 252/252 output token sequences across the full sweep.

[Per-workload crossover and paired comparisons](evidence/crossover-all.json)

## Skip kept-tap ingest

The opt-in patch reuses the eight-stream threshold and skips DFlash2 cache ingest in single-GPU Qwen4 MoE plain rounds. It clears the draft slot's stale context as drafting resumes. Target state keep and rollback still run. The native candidate built on Spark 2 with the pinned SM121a fatbins. It matched 39/39 outputs at 32 tokens, then 78/78 at 256 tokens across c1/c4/c8, including 48 c8 comparisons.

| Streams | Decode tok/s | E2E tok/s | Accepted/attempted | Matched decode change vs default DFlash2 |
|---:|---:|---:|---:|---:|
| 1 | 67.72 | 38.51 | 707/1534 (46.1%) | +0.45% |
| 4 | 68.08 | 56.38 | 2650/5168 (51.3%) | +0.22% |
| 8 | 69.41 | 62.82 | 1510/3798 (39.8%) | −0.81% |

The c8 paired median was 1.74% below plain (exploratory 95% resample interval −2.51% to −0.43%) and 0.50% below the proposal-only flag. Resumed DFlash2 drafting had lower acceptance after resetting the draft context. The lower-concurrency point estimates were within half a percent of default DFlash2. The c4 interval spans zero. The candidate peaked at 25,033 MiB in observed NVML samples, with 68.17 GiB minimum host MemAvailable and zero memguard fires. Per-process sampling restarted after some candidate cells had finished. Host memory and memguard monitoring covered the entire candidate.

Reject both guards for promotion. [Candidate patch](evidence/skip-plain-ingest.patch) and [full paired candidate metrics](evidence/candidate-summary.json)

## Nsight Systems profile

The four captures used CUDA graph node tracing and a calibrated code prompt. Results below use the overlap from the last stream's first token to the first stream's last token. The throughput table uses the uninstrumented server.
| Steady decode stage | profile_plain_c1 | profile_dflash2_c1 | profile_plain_c8 | profile_dflash2_c8 |
|---|---:|---:|---:|---:|
| Attention and KV | 2.5% | 2.0% | 4.8% | 4.0% |
| DFlash2-specific kernels | 0.0% | 0.9% | 0.0% | 1.7% |
| FITQ matmul, dequant and rotation | 65.4% | 62.2% | 64.0% | 58.0% |
| GDN and recurrent state | 1.9% | 2.9% | 11.9% | 12.7% |
| MoE routing | 2.0% | 1.7% | 1.6% | 1.3% |
| Other CUDA kernels | 27.8% | 30.2% | 17.3% | 22.1% |
| Output and sampling | 0.2% | 0.0% | 0.1% | 0.0% |
| PLE and embeddings | 0.2% | 0.2% | 0.3% | 0.2% |
| Duration, s | 1.91 | 1.66 | 7.49 | 5.24 |
| CUDA device coverage, % | 91.94 | 87.16 | 95.22 | 90.27 |
| Kernel coverage, % | 91.88 | 86.66 | 95.12 | 89.55 |
| Number of kernel events | 163030.00 | 105103.00 | 378890.00 | 197920.00 |
| Time in attributed graph nodes, % of kernel sum | 98.73 | 91.20 | 99.36 | 24.06 |

| Cell | Top kernels and GPU time share |
|---|---|
| profile_plain_c1 | `tf_fitq_dec_plain8_u1` 20.4%, `qmmf_kernel` 16.2%, `tf_fitq_dec_narrow_plain8_1` 9.9%, `tf_fitq_dec_t6_4v` 9.4%, `tf_fitq_moe_u1_w4p2_gu` 5.2% |
| profile_dflash2_c1 | `tf_fitq_dec_plain8_hp_1` 21.4%, `qmmf_kernel` 12.9%, `tf_fitq_moe_gu10_l3` 8.8%, `glm_mm16_16` 8.0%, `tf_fitq_dec_narrow_plain8_1` 7.2% |
| profile_plain_c8 | `tf_fitq_moe_gu10_l3` 15.0%, `tf_fitq_dec_plain8_hp_1` 13.2%, `fn_gdn_lanes_chain` 11.1%, `qmmf_kernel` 10.1%, `tf_fitq_moe_dn10_l3` 8.3% |
| profile_dflash2_c8 | `tf_fitq_dec_plain8_4c` 14.0%, `tf_fitq_moe_gu10_l3` 12.6%, `qmmf_kernel` 8.6%, `tf_fitq_moe_dn10_l3` 7.8%, `fn_gdn_lanes_chain` 7.3% |

FITQ matmul, dequantization and rotation are the largest kernel category. Small plain8 projections dominate c1 and are covered by the existing plain8 kernel queue card. The lean mixed-expert gate/up and down pair account for 23.3% of plain c8 and 20.4% of DFlash2 c8 kernel time. Native `qmmf_kernel` accounts for 8.6–16.2% across the four captures. The active GDN lane chain contributes 11.1% plain c8 and 7.3% DFlash2 c8. Target attention and KV reach 4.8% in plain c8. The BF16 drafter matmuls `glm_mm16_16` and `glm_mm16_64` account for 8.0% at c1 and 4.1% at c8, respectively.

At c8, DFlash2 recorded 87 width-eight verification calls with 16–27 rows. Only 24.1% of kernel time fell inside attributed graph nodes versus 99.4% for the plain round graph. The DFlash2 steady window recorded 178,512 direct kernel-launch API calls over 5.24 s versus 3,800 in 7.49 s for plain. Direct calls include launches used for graph capture. Summed host API time overlaps device work, so it cannot be added to GPU time. The TP1 shared verify path cannot use the staged descriptors in the pinned source. Its graph coverage, update counts and varying verify widths make it the first runtime experiment.

The profile isolates FITQ costs on the tested stack. The historical Basalt figures came from a separate 400-token GB10 run. Its 62.1 tok/s plain c1 result came from `9e738488`, its solo DFlash2 rates around 88 tok/s came from `b1081500` with one slot, and its c8 rate around 100.2 tok/s was aggregate E2E on the guarded champion. For the plain c1 reference, our 53.36 tok/s is 14.1% lower, or about 2.64 ms more per token. A like-for-like c8 comparison and a causal division of the cross-engine difference require matched output length, counters, workload and host. Basalt qualification receipt

Timing evidence and CUDA API sums are in [the profile summary](evidence/profile-summary.json). GPU hardware SOL counters were unavailable because Nsight Compute was absent on the host.

## Immediate queue write-back

Control commit `f7995f7` queued TP1 verify graph buckets, lean mixed-expert tile tuning, small BF16 QMMF dispatch, DFlash2 BF16 projection tiles, and GDN lane state traffic. The existing plain8 projection and router/split-K cards cover those paths. The queue cards target changes independently from the earlier GDN shape-gate and key-head scan bundle.

**Clock note:** the `"clocks": "stock"` field in this receipt's JSON files predates the clock-limit check and is wrong: the DGX Spark ran with a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`).
