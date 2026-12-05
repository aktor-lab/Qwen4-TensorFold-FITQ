# Internal run — Qwen4 MoE GDN lane state on GB10

**REJECT at the isolated kernel screen.** Keep the pinned parent. Lane-first slowed both fixtures. Head-first contiguous tiles occasionally improved the kernel by about 4%, and the gain failed to repeat across both candidate arms against the faster control. No candidate reached the served exact-token or cold ABBA gates.

DGX Spark #2, NVIDIA GB10 with 121 GiB visible unified memory, driver 595.99.02, CUDA 13.0.88, Nsight Compute 2025.3.1, lease epoch 9. TP1 Qwen4-35B-A3B FITQ 4.00bpw-r4096 served from TensorFold `e8d655b3858df49e6c7b95984b8ced2f38b207be`. The three CUDA source files involved in the direct chain were byte-checked against the pinned commit before compiling the `sm_121a` nv32 image with `-O3 --fmad=false -DFN_GDN_VALUE_HEADS=32`.

## Kernel and traffic

The Qwen4 loader selects `qwen4_moe_batch`. The active by-value `fn_gdn_lanes_chain` launches a grid of `(32, 8, lanes)` with 128 threads per CTA. Each CTA owns 16 FP32 state rows of a value head. The vectorized path issues four 128-bit `ld.global.cs` and four 128-bit `st.global.cs` operations per thread for aligned state. Each eight-thread row group accesses contiguous, aligned 128-byte spans. The head accumulator and its reduction tree stay independent of lane and tile ordering.

Each c=8 in-place update reads 16 MiB and writes 16 MiB of logical state per layer. Q, K, values, gates and readout add traffic. Late speculative calls can skip the end-state write when no destination is requested, so the 32 MiB figure applies to the in-place plain path. CTA permutation changes traversal of disjoint state tiles. It leaves the state byte count and register-limited residency unchanged.

Tier-0 `ptxas` and the served fatbin both report 64 registers/thread for the direct kernel. The source compile reports zero stack, spill stores and spill loads. The cubin metadata lists 1 KiB static shared memory, while the two historical trace exports list zero static and dynamic shared memory. Either value leaves registers as the occupancy limit. On 48 GB10 SMs with 48 warp slots each, the theoretical direct-kernel cap is eight 128-thread CTAs or 32 warps per SM, 66.7%. The separate pointer-table entry point compiles at 72 registers with 16-byte stack, 16-byte spill stores and 16-byte spill loads. Internal run's cited kernel time belongs to the direct by-value symbol.

## Plain c=8 roofline

The same parent kernel appears in the earlier internal run and internal run plain trace exports. All counts below select the nv32 launch shape, and the fit uses the median at each actual lane count from four through eight. Logical state throughput includes writes that can retire into L2 and reads that can hit L2.

| Trace | nv32 c=8 launches | c=8 median | c=8 logical state | Increment per lane | Marginal state rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Internal run | 39,420 | 135.136 µs | 248.3 GB/s | 18.20 µs | 230.5 GB/s |
| Internal run | 5,460 | 135.712 µs | 247.2 GB/s | 18.51 µs | 226.6 GB/s |

The marginal rate corresponds to 93.6–95.3% of the 242 GB/s local GB10 copy calibration (241–243 GB/s). The full c=8 logical rate can exceed the copy rate because these are logical kernel bytes. The Nsight Systems trace supplies timings, and the bandwidth estimate uses the logical byte count. Internal run measured `fn_gdn_lanes_chain` at 11.10% of kernel time while all eight plain streams were decoding, and 7.32% for DFlash2 in that same window.

## Nsight Compute counters

The guarded live server profile returned two c=2 launches before seven-pass graph-node replay stalled. It was terminated with no guard trip and yielded no served c=8 NCU record. The isolated follow-up loads the exact served nv32 CUDA image and launches it at grid `(32,8,8)` and block `128`. Each arm profiled four launches. The mixed fixture uses one to four rows per lane as a verify-width proxy, with the same in-place state path as the one-row fixture.

| Isolated c=8 fixture | Cache-flushed median | Achieved active warps | L2 fills from system memory | L2 write requests | Local load/store sectors |
| --- | ---: | ---: | ---: | ---: | ---: |
| One row per lane | 107.36 µs | 57.11% | 16.28 MiB | 16.22 MiB | 0 / 0 |
| Mixed rows per lane | 136.38 µs | 58.58% | 16.65 MiB | 16.48 MiB | 0 / 0 |

Bytes use 32 bytes per sector. L2 write requests are measured at the cache interface. A direct DRAM writeback rate and DRAM percentage of peak were unavailable in this run. The reported compute-memory pipeline percentage is retained in the data as a different metric. Cache flushing is important for interpreting these samples. For example, replay with cache flushing off reduced the median one-row system fills to 0.76 MiB.

## CTA ordering sweep

Both nv32 candidates change the CTA mapping only at eight lane slots. The state tile, 128-bit state operations, per-head arithmetic, speculative state and bookkeeping retain their existing code. `head-tile` visits a value head's eight tiles consecutively. `lane-first` visits eight lanes of a tile consecutively. The builds use `sm_121a` with `--fmad=false`. The active symbol has 64, 75 and 66 registers for base, head-tile and lane-first respectively, with zero spill and stack bytes in all three. Head-tile and lane-first increase register allocation and cannot increase the eight-CTA register residency limit.

The timed isolated sweep uses twelve CUDA event samples per arm, 200 launches per sample, with separate 16 MiB layer state buffers. We repeated head-tile with its own ABBA bracket after the initial shared control bracket. Each figure is the arm median in microseconds. The faster control for a bracket is the lower of A1 and A2.

| Rows | Bracket | Base A1 / A2 | Head-tile B1 / B2 | Lane-first B1 / B2 |
| --- | --- | ---: | ---: | ---: |
| 1 per lane | Initial | 146.25 / 146.51 | 147.35 / 141.14 | 152.27 / 152.31 |
| 1–4 per lane | Initial | 151.74 / 147.15 | 142.07 / 142.95 | 158.51 / 151.08 |
| 1 per lane | Confirmation | 147.31 / 148.36 | 141.75 / 147.14 | — |
| 1–4 per lane | Confirmation | 153.09 / 147.65 | 142.20 / 149.84 | — |

Lane-first lost 2.60–7.17% against the faster control. Head-tile lost 0.75% in the initial one-row B1, gained 0.12% in its confirmation B2, and lost 1.46% in mixed confirmation B2. The served traces were already close to the practical bandwidth ceiling. These permutations leave state bytes fixed, increase register pressure, and failed to deliver a reproducible isolated gain across shapes.

The state and output digests match for all 20 recorded arms across both brackets. Those are synthetic kernel results. Long c=8 integer-token candidate parity, Tier 2 and cold c=1/c=8 served ABBA were gated off. Candidate tokens/s and TTFT are unmeasured.

The [fixture](evidence/profile-chain.cc), [sweep fixture](evidence/sweep-chain.cc), [variant generator](evidence/prepare-sweep.py), [counter samples](evidence/nsight-compute-counters.json) and [timing samples](evidence/cta-order-sweep.json) accompany this receipt. Build the fixture with `c++ -O3 -I/usr/local/cuda/include FIXTURE.cc -L/usr/local/cuda/lib64/stubs -lcuda`. Pass the CUDA image and a workload flag (`0` for one row or `1` for mixed rows). Build the variants by running the generator from a scratch directory with the pinned CUDA source directory as its argument, then use `nvcc -O3 --fmad=false -DFN_GDN_VALUE_HEADS=32 -arch=sm_121a --cubin -I CUDA_SOURCE_DIR -Xptxas=-v` on each generated `flashnext_batch.cu`. The Nsight Compute cold diagnostic used `--cache-control all --clock-control none --pipeline-boost-state dynamic --launch-skip 2 --launch-count 4`, targeting `fn_gdn_lanes_chain`.

## Historical parent throughput

Internal run's code panel measured these same-parent controls on exact 8,192-token prompts at 256 generated tokens. These rates are historical references and have no internal run candidate arm.

| Mode | Concurrency | Summed decode (tok/s) | Active span (tok/s) | Median TTFT (s) |
| --- | ---: | ---: | ---: | ---: |
| Plain | 1 | 53.37 | 53.37 | 2.908 |
| Plain | 8 | 163.54 | 70.95 | 19.527 |
| DFlash2 | 1 | 79.51 | 79.51 | 2.916 |
| DFlash2 | 8 | 186.33 | 72.46 | 19.891 |

Sources are [receipt](../qwen4-35b-a3b-fitq-4p0-gb10-n2-35a75c.md), [receipt](../gb10-n2-20261204-e49c4f/final-summary.json) and [receipt](../gb10-n6-fitq-4p0-profile-c8-guard-20261204/evidence/profile-summary.json).

Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
