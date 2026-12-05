# Internal run · GB10 FITQ lean expert pipeline

Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai) are equal collaborators.

**REJECT.** One-stage loading reduced gate/up spill bytes, but neither serving mode showed a repeatable, meaningful c=8 gain. Two-stage loading failed the spill gate. Both variants are retained as private WIP, and neither qualified for promotion.
Control TensorFold `e8d655b3858df49e6c7b95984b8ced2f38b207be`. One-stage WIP `b667f58ecd213bab525da0c7b79db15e13948211`. Two-stage WIP `4dcce0448383620cd1a5711bde33f821447f1110`. Both variants are independent children of the control and change only the lean expert gate/up and down pipeline selection on GB10. See [reproduction](METHOD.md).

## Tier 0

| Variant | Projection | Registers/thread | Stack bytes/thread | Spill stores/loads, B | Static + dynamic SMEM, B |
|---|---|---:|---:|---:|---:|
| Control | Gate/up | 168 | 40 | 24/24 | 17,616 |
| Control | Down | 167 | 24 | 0/0 | 17,552 |
| One stage | Gate/up | 168 | 32 | 8/8 | 17,616 |
| One stage | Down | 168 | 24 | 0/0 | 17,552 |
| Two stages | Gate/up | 168 | 216 | 836/888 | 17,616 |
| Two stages | Down | 168 | 216 | 836/900 | 17,552 |

`ptxas -v` supplied register, stack and spill statistics. Shared memory uses `cuobjdump` static values plus the observed 16,384-byte dynamic launch allocation. The recompiled control matched the frozen control's resource report. The two-stage variant failed the spill gate. Its extra resident decoder words exhaust the available registers under the three-CTA launch bound. The one-stage variant passed with smaller gate/up spills and zero down spills.

The native build passed 11/11 steps. The focused FlashNext FITQ host target reported 69 passed and one skipped. An early attempt to run both broad Qwen4 host exact/GDN targets hit generated CUDA attention host glue errors. Those targets have no passing result in this receipt.

## Exact replay and c8 kernel bracket

Across plain and DFlash2, all 26 one-stage requests at c=1/4/8 returned the control's 128 greedy IDs (3,328/3,328 IDs). Independently restarted controls and plain versus DFlash2 matched on the same panel.

| c8 mode | Projection | Control ns/routed row | One stage ns/routed row | Change | Internal run routed-row coverage |
|---|---|---:|---:|---:|---:|
| Plain | Gate/up | 2927.13 | 2957.16 | +1.03% | 100% |
| Plain | Down | 1634.36 | 1606.40 | −1.71% | 100% |
| DFlash2 | Gate/up | 2063.52 | 2038.76 | −1.20% | 94.12% |
| DFlash2 | Down | 1039.67 | 1023.12 | −1.59% | 94.04% |

Plain's two changes cancel out. DFlash2's timing advantage is concentrated in B2. The common DFlash2 replay buckets cover 16–25 target rows. The profiler also saw larger launch grids beyond the internal run range. Those grids no longer identify target row count uniquely and were excluded from the weighted comparison. The raw traces remain on Spark 2, and the per-shape call counts and times are in the receipt.

## Cold served ABBA

| Mode | Concurrent requests | Control aggregate tok/s | One-stage aggregate tok/s | Change | Paired bootstrap 95% delta |
|---|---:|---:|---:|---:|---:|
| Plain | 1 | 52.66 | 52.64 | −0.04% | [−0.928%, +0.169%] |
| Plain | 4 | 42.70 | 42.75 | +0.13% | [−0.056%, +0.260%] |
| Plain | 8 | 41.38 | 41.40 | +0.06% | [+0.001%, +0.111%] |
| DFlash2 | 1 | 69.00 | 69.56 | +0.82% | [+0.383%, +1.244%] |
| DFlash2 | 4 | 43.93 | 43.47 | −1.05% | [−1.907%, +0.166%] |
| DFlash2 | 8 | 41.16 | 41.09 | −0.15% | [−0.751%, +0.197%] |

Each mode ran 72 timed batches over the four arms. The stronger plain c8 baseline beat B2, and the mean of both B arms was only 0.025 tok/s higher. DFlash2 c8 was slightly lower and its interval crossed zero. The observed c1/c4 changes all stayed within the 3% protection limit.

All 312 timed candidate responses (39,936/39,936 IDs) matched the corresponding controls. Both restarted controls passed, as did the c8 profile replays at 256 IDs. The audit verified exact prompt lengths, zero cached prompt tokens and active drafting for DFlash2. Across 22 guarded containers, the minimum MemAvailable was 68.17 GiB, with clean exits and zero watchdog trips.

The evidence includes [per-arm throughput and parity](evidence/speed-summary.json), [per-shape kernel timing](evidence/profile-summary.json), [container audit](evidence/arm-audit.json) and [binary and fatbin hashes](evidence/binaries.sha256). The run used a fenced fleet lease for internal run. There was no matching issue in the private lab and ATC was absent.
