# Internal run · GB10 FITQ exact BF16 tail dispatch

Equal collaborators **Lasse (Maxrio9 / @lasse_ai)** and **Niklas Lenz (Nipale-ai / @niklaslenz_ai)**.

**REJECT the proposed narrow dispatch as a decode optimization for this pack.** The largest QMMF group is the BF16 shared-expert gate and up projections with N=512. The GDN b/a tail has N=64 and exceeds the existing narrow48 limit. The N=4 HC inject projection uses a small-row clustered path. Its prompt-sized calls have a fused output contract in the measured route.

## Measurement

DGX Spark #2 GB10 sm_121, lease 8, TensorFold `e8d655b3858df49e6c7b95984b8ced2f38b207be`, TP1, Qwen4-35B-A3B 4.00 bpw r4096, pack SHA-256 `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a`. The guarded serve used CUDA, context 16384, parallel 8, greedy/no-thinking, prompt cache disabled, DFlash2 plain-stream threshold 12 and PLE anonymous mapping. The diagnostic driver hook and the fresh Nsight capture were run separately. Both used the host GPU lock and the 2.5 GiB soft / 4 s hold / 1.0 GiB hard memory guard. Nsight elapsed time is excluded from throughput comparisons.

The [summary](../gb10-n6-fitq-4p0-profile-c8-guard-20261204/evidence/profile-summary.json) retains short names only. Its raw SQLite files were unavailable on the assigned SSH host and its pack has a different hash (`60d1a7fe…`). The geometry below comes from three saved [baseline](../qwen4-35b-a3b-fitq-4p0-gb10-n2-4211c9.md) CUDA graph-node traces on the assigned pack, and one fresh internal run drafted c8 trace. Each window runs from the last stream's first token to the first stream's last token. The saved files lack a simultaneous realtime/monotonic cross-stamp, so the extractor reconstructs the clock offset from the same still-running host. Trace-window edges are approximate.

The template arguments are `MODE,BM,BN,WM,WN,STAGES,F32,CLUSTER,FUSE`. In the small-row cases below, mode is 4 (BF16), `WM=1, WN=4, STAGES=4, FUSE=0`, and the block has 128 threads. The source-level call sites were resolved with CUDA driver launch argument logging and the pinned binary's DWARF. Logging counts capture-time host calls, so graph replays are counted only in Nsight. One interleaved diagnostic log line could not be decoded.

| Launch dimensions N×K | BM×BN | Grid | F32 / cluster | FlashNext call site |
|---|---|---|---|---|
| 512×2048 | 16×32 | 16×1×4 | no / yes | MoE shared gate and up, `cuda_batch_side.runWith` |
| 64×2048 | 16×32 | 2×1×4 | no / yes | GDN stitched `in_proj_b` and `in_proj_a`, `cuda_fitq_proj_plan.exactTail` |
| 1664×2048 | 16×64 | 26×1×4 | no / yes | GQA stitched exact projection tail, `cuda_batch_blocks.attnBlockKeep` path |
| 4×8192 | 16×32 | 1×1×8 | yes / yes | HC `block_inject_weight`, `cuda_fitq_pass.readoutFed` |
| 256×8192 | 16×32 | 8×1×8 | yes / yes | BF16 readout down, `cuda_batch.readoutKeep` |
| 8192×256 | 16×64 | 128×1×1 | no / no | BF16 readout up, `cuda_batch.readoutKeep` |

For decode with `M≤16`, the shared gate/up group used 24,576 B dynamic shared memory per block and the 1664-column tail used 40,960 B. The larger GQA tail holds 26 column tiles at BN64 because 26×4=104 exceeds the half-tile cutoff of 96. The host trace captures entry points for larger prompt rows too. In particular, the N=4 route used the existing fused BM64/BN64 qmmf with SK=8 at M=512/1024/1536, one CTA per 64 rows.

In the drafted c8 trace, the main verify shape moves to BM32/BN64. The shared gate/up grid becomes 8×1×4, the GDN b/a grid becomes 1×1×4, and the GQA and inject grids stay 26×1×4 and 1×1×8. All four are clustered. Smaller BM16 calls remain near the edges of the common window. The table sums both tiles where present. Percentages use summed CUDA kernel time, which can overlap across streams.

| Mode | c | All qmmf | Shared gate/up | GDN b/a | HC inject | GQA exact tail |
|---|---:|---:|---:|---:|---:|---:|
| Plain | 1 | 18.35% | 8.40% | 4.72% | 2.60% | 2.47% |
| Plain | 8 | 9.69% | 5.42% | 1.13% | 1.76% | 1.27% |
| DFlash2 | 1 | 11.36% | 6.70% | 1.13% | 2.06% | 1.34% |
| DFlash2 | 8 | 11.46% | 5.93% | 2.09% | 2.12% | 1.23% |

Trace data include the [three internal run controls](evidence/trace-shapes.jsonl) and the [drafted c8 internal run sample](evidence/dflash2-c8-trace.jsonl). The new trace used one 8192-input, 256-output code batch. The [instrumented timing](evidence/dflash2-c8-profile-speed.json) is retained for alignment and provenance.

## Dispatch and exactness

- `tf_qmmf_bf16_narrow8_bm64` requires FP32 output, a noncluster nonfused BM64 plan, and N≤8. The active N=4 decode plan has BM16 at M≤16 and BM32 at M=17–32, with eight CTAs in a K-slice cluster. It folds FP32 slices in rank order and writes the output directly. The narrow8 entry writes split partials for SK>1 and requires a separate ordered reduction or a consumer that accepts slices. A launch substitution would change that output contract.
- `tf_qmmf_bf16_narrow48_wk4` and `wk2` require BF16 output, 9≤N≤48, SK=4 or 2 respectively, and a fused noncluster plan. Their per-warp K slice partials fold in the same left-to-right order as the corresponding generic slice sums. The observed GDN N=64 tail needs eight N8 subtiles. The existing narrower body computes at most six. Shared gate/up is N=512.
- Existing SM121a image resources are in [the cuobjdump extract](evidence/resources.txt). The narrow8 entry uses 38 registers and 27,648 B dynamic shared memory. Narrow48 WK2/WK4 use 52/48 registers and 32,768/65,536 B respectively, per the launcher's shared allocation. All three show zero stack and local memory in the existing image. These are control-image resource observations. No hardware SOL ceiling was measured.

No replacement passed shape and output-contract screening. Candidate compilation, exact greedy parity, cold ABBA and the 8K prefill guard were therefore not triggered. Baseline throughput remains the previously measured internal run code control for the same pack and source, shown separately by metric.

| Mode | c | Summed decode tok/s | Active-span tok/s | Median TTFT |
|---|---:|---:|---:|---:|
| Plain | 1 | 53.37 | 53.37 | 2.908 s |
| Plain | 8 | 163.54 | 70.95 | 19.527 s |
| DFlash2 | 1 | 79.51 | 79.51 | 2.916 s |
| DFlash2 | 8 | 186.33 | 72.46 | 19.891 s |

The host evidence is available as [call sites](evidence/call-sites.jsonl). To reproduce it, compile the [launcher hook](evidence/log_qmmf.c) with `gcc -O2 -Wall -Wextra -shared -fPIC -I/usr/local/cuda/include log_qmmf.c -o log_qmmf.so -ldl`, set `LD_PRELOAD` only for the guarded baseline process, and run one calibrated 8192-token code request at c1 and c8 in each mode with an output cap of 32. Resolve the resulting log with [diagnostic-summary.py](evidence/diagnostic-summary.py) against the launched binary. For CUDA graph-node timelines, pass the Nsight SQLite file and adjacent internal run format `speed.json` to [trace-shapes.py](evidence/trace-shapes.py) on the capture host.
