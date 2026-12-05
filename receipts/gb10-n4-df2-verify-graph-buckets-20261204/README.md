# Internal run · Qwen4 TP1 DFlash2 verify graphs on DGX Spark #4

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai), equal collaborators.

**KEEP for the new matched DGX Spark #4 workload best.** DFlash2 c=8 reached 43.565 tok/s against the faster control at 43.386, a +0.413% gain with a paired 95% interval of +0.017% to +0.832%. Both candidate arms cleared the faster control and the previous internal run matched result. All protected c=1 and c=4 cells cleared the 2% regression gate.

## Candidate

`dd2cfe0adf2ac88ab8be72b4635506692e00254e` branches directly from `e8d655b3858df49e6c7b95984b8ced2f38b207be`. It stages attention, GDN and PLE descriptors for eligible Qwen4 TP1 shared DFlash2 verify passes and replays the padded row shape with `SharedKey`. The graph writes the shared logits slab. The post-replay copies use each lane's real row count and destination, and positions, cache writes, rollback keeps and drafter bookkeeping continue to use real lane counts. The candidate uses the existing verify kernels and adds a negative-lane guard to FP8 attention for synthetic rows. [Private TensorFold commit](https://github.com/aktor-lab/TensorFold/commit/dd2cfe0adf2ac88ab8be72b4635506692e00254e)

## Build and parity

- DGX Spark #1 Grace cores 12–19 built A and B with Zig 0.17.0, nvcc 13.0, `-Dsm=121` and the same frozen kernel assets apart from B's Qwen4 GDN and Flash Next attention images. The affected CUDA translation units compiled for both `sm_121a` and `sm_120a`. The audited staged and attention entries had no register spills and used at most 17 KiB of static shared memory. The staged Qwen4 chain went from 72 registers and 16 bytes each of spill loads and stores to 64 registers and zero spills. Three unrelated entries in the Qwen4 image retain the parent's spills. [Static audit](build/static-final.json) · [Whole-image spill comparison](build/whole-image-spill-delta.json) · [Artifact hashes](build/artifacts.sha256)
- The 142 focused graph, glue and nonfinite host tests passed. The broader host suite logged existing failures, including the Qwen3.5 launch scan reproduced against A. The raw build and test logs are not published: they record machine-specific paths. The checked build outputs are in [build/](build/) ([artifact hashes](build/artifacts.sha256), [static check](build/static-final.json)).
- The first build reproduced 48 plain short and long requests and eight solo DFlash2 requests, then encountered an illegal address on its first shared c=4 DFlash2 request. The FP8 pair kernel was reading cache descriptors using the synthetic lane index of `-1`. The final build checks that index before reading the pointer. The failed run terminated under memguard with zero watchdog triggers. [First-attempt evidence](parity/first-attempt/) (the request results and server summary; the raw run log is not published)
- The final build reproduced all 192 requests and 15,360 greedy integer token IDs against the parent. Plain and DFlash2 each used eight short and eight exactly 8,192-ID prompts at c=1, c=4 and c=8 for both 32 and 128 generated IDs. The short group included the six-prompt panel and two fillers. All DFlash2 requests had rejected draft positions, including 41 distinct drafted/accepted count pairs in the 128-token panel. The rebuilt A also reproduced all 128 overlapping internal run oracle cases. [Parity summary](parity/parity-summary.json) · [comparison](parity/oracle-comparison.json)

## DGX Spark #4 steady c=8 Nsight comparison

Both arms served the same eight code prompts, each exactly 8,192 input IDs and 256 output IDs. All eight output sequences matched exactly. The steady interval starts after the last stream's first output and ends at the first stream's last output. The driver launch API count includes calls made during graph capture. The kernel-time attribution uses Nsight's graph node IDs.

| Metric | A | B |
|---|---:|---:|
| Steady overlap | 6.424 s | 6.440 s |
| Kernel time attributed to graph nodes | 19.93% | 95.82% |
| CUDA `LaunchKernel` and `LaunchKernelEx` calls | 152,257 | 36,646 |
| Kernel launch API time summed across calls | 416.38 ms | 54.33 ms |
| Steady device kernel busy time | 5.938 s | 6.110 s |
| Mean real verify rows | 20.57 | 20.74 |
| Mean graph-key rows | 20.55 | 22.32 |

B used 16, 20, 24, 28 and 32 launch rows. Graph attribution rose 75.89 percentage points and launch API calls dropped 75.93%.

| Graph cache | Arm | Captures | Updates | Replays | Eager | Launch API calls in cache intervals |
|---|---|---:|---:|---:|---:|---:|
| SharedKey | A | 5 | 3 | 0 | 86 | 123,511 |
| SharedKey | B | 4 | 0 | 85 | 4 | 10,466 |
| RollbackKey | A | 10 | 259 | 116 | 3 | 17,980 |
| RollbackKey | B | 11 | 260 | 110 | 3 | 17,742 |
| RollbackManyKey | A | 0 | 0 | 0 | 0 | 0 |
| RollbackManyKey | B | 0 | 0 | 0 | 0 | 0 |

The per-key receipt records timestamps, action, replay rows and launch calls for each instrumented cache pass. The coverage and launch measurements use separately built instrumented binaries. [Profile summary](profile/profile-summary.json) · [Per-pass keys](profile/key-telemetry.json) · Nsight A trace (profiler capture kept private) · Nsight B trace (profiler capture kept private)

## Benchmark settings

DGX Spark #4 used the existing Qwen4-35B-A3B 6.00-bpw r4096 FITQ pack with SHA-256 `7f11e5a3af95a1c2c2de1c0e350dd1f471f0d9ed28ef0325f27245d9a6e80c01` and local RadixArk DFlash2. The server used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`), eight slots, a 16,384-token capacity, FP8 KV, greedy sampling, disabled thinking and zero prompt cache. Every server ran under memguard with a 2.5 GiB soft floor for four seconds and a 1.0 GiB hard floor. [Environment and model digests](build/run-environment.txt) · [Reproduction runner](harness/run.sh)

Each mode used four cold server processes in A1, B1, B2, A2 order. The workload panel used code, prose and structured output, with two matched samples each at c=1, c=4 and c=8. Every request in the timed panel used exactly 8,192 input IDs and 128 output IDs, with distinct per-stream nonces. The benchmark gates use aggregate continuation tokens per interval from the first output of any stream to the last output of any stream, matching the internal run metric. Later requests can prefill during that interval. The paired bootstrap compares the pooled B median with the faster A median.

## Cold ABBA results

| Mode | Streams | Pooled A tok/s | Pooled B tok/s | B vs faster A | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| plain | 1 | 48.198 | 48.411 | +0.267% | -0.344% to +0.468% |
| plain | 4 | 43.887 | 43.965 | +0.121% | -0.639% to +0.349% |
| plain | 8 | 43.260 | 43.179 | -0.247% | -0.388% to -0.100% |
| dflash2 | 1 | 66.433 | 66.583 | +0.183% | -0.307% to +0.626% |
| dflash2 | 4 | 44.935 | 45.391 | +1.015% | -0.790% to +2.485% |
| dflash2 | 8 | 43.334 | 43.565 | +0.413% | +0.017% to +0.832% |

All 468 speed comparisons matched A1 exactly across 59,904 greedy token IDs. All eight arms finished with zero memguard trips. Minimum MemAvailable was 60.70 GiB. [ABBA summary](speed/abba-summary.json) · [Raw-arm audit and per-stream rates](speed/abba-validation.json)

The trace shows that stable row shapes cleared most launch churn while adding a mean 1.58 launch rows per steady verify. Device kernel busy time rose from 5.94 to 6.11 s in that single traced pair. The cold bracket establishes a small throughput gain on this workload despite the much larger change in host launch counts.
