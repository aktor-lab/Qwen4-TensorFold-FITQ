# Internal run · TensorFold FITQ decode on DGX Spark #4

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai), equal collaborators.

**Clock note:** The baseline line in archive-decision.json says stock clocks; the DGX Spark ran with a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`).

## Decision

**Reject the combined candidate at the DGX Spark #4 throughput gate.** Both modes passed exact token-ID parity. Plain c=8 reached 43.140 tok/s against the faster control's 43.210, a 0.161% shortfall. DFlash2 c=8 reached 43.416 against 43.419, a 0.007% shortfall. Both eight-stream confidence intervals include zero change. No cell showed a statistically established speedup and the gate required the candidate to reach the faster c=8 control.

The first matched plain decode graph in both controls contained 1,319 nodes. Both candidate graphs contained 1,279, a reduction of 40. The throughput decision applies to the combined build on GB10.

## Candidate

The private branch `feat/qwen4-bw-splitk-route-fuse` contains 77b5da84375a275010bf0995a25a5f1b50856aa4 with direct parent `e8d655b3858df49e6c7b95984b8ced2f38b207be`. The two changes calibrate FITQ narrow and wave split-K by card bandwidth and SM count, and fuse the Qwen4-35B-A3B router for at most 16 rows. The fused kernel uses an eight-block cluster for each eight-row tile and keeps logits in distributed shared memory. The shared top-k code retains the lower expert ID on ties and uses the reference expert normalization and BF16-rounded shared sigmoid gate.

The five-profile host test used 24 output blocks and 256 K tiles. GB10 planned 48 wide and 48 wave work units. RTX 5090 planned 264 wide and 240 wave work units. RTX PRO 6000 planned 288 wide and 264 wave work units. These are planner results. Device verification for this run used DGX Spark #4 only.

## Verification

- Built the native server and CUDA runner in the isolated DGX Spark #1 source tree with Zig 0.17.0, nvcc 13.0, `-Dsm=121` and `-Doptimize=ReleaseFast` on Grace cores 12–19. The build passed all 243 steps.
- The router audit showed 63 registers per thread, 27,168 bytes static shared memory, zero stack and zero spills on both SM121a and SM120a. The existing FITQ narrow driver had zero stack and zero spills in all 32 SM121a variants, with at most 65,552 bytes of dynamic shared memory per launch. The complete decode image audit also records 16 inherited spilling variants outside the narrow driver.
- The direct FITQ planner tests and five-card split test passed. The full host suite reported 15,857 passed, 129 skipped, nine failed, and two crashes. Targeted baseline reruns reproduced QSA symbol checks, Flash Next admission checks, the Metal fixture and source registry, Inkling source ownership, the generated Qwen4 attention fixture, and the Qwen3.5 launch scan. The RoCE timeout passed on a retry. The full log also records cache and startup checks and the XPU interface mismatch.
- The GPU router check compared picks and weights byte for byte with the unfused reference over five widths, seeded random and exact-tie data, and five replays per case. FITQ had 62/62 passes and 19/19 expected-red controls. The Qwen4 device suite passed the binary64, token, prompt-cut, resume, concurrency, rollback and copied-draft checks.
- Parent short A/A replay matched 64/64 requests. Candidate 32-token parity matched 64/64 requests, including exact 8,192-token inputs. Plain and DFlash2 each used eight short and eight long prompts with solo and eight-way concurrent requests. The short group included the six-prompt panel and two fillers. The 128-token panel also matched 64/64. All comparisons used integer token IDs and greedy generation with EOS ignored to preserve the requested length. Updating the harness during the 128-token run produced a shell read error after both parity receipts and server summaries had been written. The saved ID receipts were rechecked before the ABBA run.

## Workload

DGX Spark #4 GB10 ran the [6.00 bpw r4096 FITQ checkpoint](../qwen4-35b-a3b-fitq-6p0-96gb-gb10-n4.md), using the existing tokenizer-compatible serve directory and local RadixArk DFlash2 drafter. The checkpoint file SHA-256 is `7f11e5a3af95a1c2c2de1c0e350dd1f471f0d9ed28ef0325f27245d9a6e80c01`. The baseline executable SHA-256 is `a7644bd682ab1d46c96eafa4c569e85ffc5fe63fa2ae573276f240b3bb118147`. Both arms used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`), an eight-slot server, 16,384-token capacity, disabled thinking and zero prompt cache. The guard used a 2.5 GiB soft floor for four seconds and a 1.0 GiB hard floor.

## ABBA protocol

Each mode ran four cold server processes in A1, B1, B2, A2 order. The three workloads were code, prose and structured output, with two matched samples each at 1, 4 and 8 streams per arm. Every measured prompt used 8,192 input IDs and 128 generated IDs. The harness used `--answer-room 0 --prompt-cache 0 --calibrate-prompts` and verified zero cached prompt tokens and active drafts in DFlash2 requests. The aggregate rate counts continuation tokens over the interval from the first output token across the batch to the last output token. Later requests can prefill during this interval. Milliseconds per round are medians of the request delivery span divided by reported decode rounds. The protected eight-stream gate compares the pooled candidate median with the faster control arm.


## DGX Spark #4 results

| Mode | Streams | Aggregate decode tok/s, A → B | ms/round, A → B | Δ vs faster A | 95% interval for Δ |
|---|---:|---:|---:|---:|---:|
| Plain | 1 | 48.560 → 48.375 | 20.593 → 20.672 | -0.417% | -1.019% to -0.374% |
| Plain | 4 | 43.899 → 43.857 | 54.232 → 54.246 | -0.259% | -0.507% to +0.232% |
| Plain | 8 | 43.156 → 43.140 | 67.828 → 67.807 | -0.161% | -0.511% to +0.202% |
| DFlash2 | 1 | 66.602 → 66.579 | 30.503 → 30.549 | -0.061% | -0.341% to +0.083% |
| DFlash2 | 4 | 45.389 → 45.031 | 93.042 → 92.583 | -0.790% | -2.079% to +1.016% |
| DFlash2 | 8 | 43.303 → 43.416 | 123.234 → 121.848 | -0.007% | -0.641% to +0.647% |

A and B in the table are pooled medians across the two corresponding arms. The relative column and paired bootstrap use the faster control arm. All 468 matched speed requests reproduced their A1 token IDs across both brackets. All 20 recorded guard summaries show zero triggers. Minimum MemAvailable was 60.46 GiB.

The [full throughput summary](speed/abba-summary.json) includes individual arm medians and exact values. Source and transferred executable hashes are in [build-inputs.sha256](build-inputs.sha256) and [candidate.sha256](device/candidate.sha256). The archive verdict ID is `tensorfold-gb10-n4-gb10-fitq-splitk-route-fuse-reject`. The private receipt folder is `receipts/gb10-n4-20261204-8f4277`. The raw DGX Spark #4 run lives at `<work>/runs/20261204`.
