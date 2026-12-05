# Item 71 | Qwen4 MoE GDN dispatch on DGX Spark #6

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai), equal collaborators.

**Decision: reject the combined candidate at Tier 1.** Exact 32-token parity failed at 8,192 prompt tokens and c=8 in both plain and DFlash2 modes. Six of eight concurrent replies diverged in each mode. The same candidate binary matched the corresponding parent on all nine long requests in each mode when the new key-head scan was disabled. The Tier-2 ABBA and six-prompt 128-token gate were withheld after the Tier-1 failure.

The private lab candidate [7ac5f40e](https://github.com/Maxrio9/tensorfold-lab/commit/7ac5f40e347ce280e35fd011b92681df42261d78) has direct parent `e8d655b3858df49e6c7b95984b8ced2f38b207be`. It enables Qwen4 MoE fused norm-shift and staged GDN/PLE processing, adds the 16-key/32-value-head Gram and key-head scan, and applies the whole-head TPR threshold to Qwen4 MoE. The ordinary Flash Next and TP2 paths use their prior dispatch and launch geometry.

## Gates

| Check | Result |
|---|---|
| SM121a resources on GB10 | 16/16 affected launches with zero stack and zero spill. Maximum total shared memory 82,432 B across the launch set. |
| Qwen4 MoE two-stage scan | Gram 53,760 B dynamic shared memory and 76 registers per thread. Scan 79,360 B and 180 registers per thread at 128 threads. |
| Scoped Qwen4 and FITQ host checks | 129/129 tests passed across 34/34 build steps. |
| Flash Next host suite | 544 passed, 10 skipped, zero failures. Both new Qwen4 regression tests passed. |
| FITQ CUDA contract | 62/62 kernels passed gates 1–4. All 19 planted controls went red. |
| Six-prompt 32-token chat panel, plain and DFlash2 | 12/12 exact requests per mode, six solo and six submitted together. |
| 8,192-token plain parity | 1/1 solo and 2/8 concurrent matched. First divergence at token 23. |
| 8,192-token DFlash2 parity | 1/1 solo and 2/8 concurrent matched. The mismatched requests and first differing IDs agreed with plain. |
| Cold plain parent rerun | 12/12 chat and 9/9 long requests matched the original parent. |
| Candidate with `TF_FLASHNEXT_GDN_KHEAD=0`, plain and DFlash2 | 12/12 chat and 9/9 long requests matched the corresponding parent in each mode. |

The opt-out test isolates the drift to enabling the chunked scan. Its tensor-core chunk reduction order differs from the parent's TPR recurrence. The fixture changed only the test generator's extraction of the ungated Qwen4 attention merge to restore compilation. A separate broad `test-cuda-host` sweep reported 7,917 passes, 46 skips, four failures and two crash reports. The focused parent rerun reproduced the Qwen3.5 launch scanner, CLI signal, and retained-state failure families. The broad candidate run also flagged the prompt-cache registry and the 3,072-vs-1,536 default chunk assertion.

## Reproduction

- DGX Spark #6 GB10, SM121a SASS, Zig 0.17.0, installed CUDA 13.0. No GPU clock changes.
- Both arms served the [Item 58 r4096 FITQ pack](../qwen4-35b-a3b-fitq-4p0-24gb-spark.md) at `out-r4096/model.fitq`. Its recorded file SHA-256 is `60d1a7fe704768de15593fba3a6843761f949cba81a42430553e36c095d24071`; the loader verified the cached payload receipt. The original `out/model.fitq` carries the 8,192-width rotations.
- Both builds used the catalog flags and `-Dsm=121a`. The candidate embeds the parent images with `flashnext_batch` and `qwen4_moe_batch` rebuilt from its source. Binary and primary CUDA image hashes are in [binaries.sha256](evidence/binaries.sha256).
- `serve --backend cuda --context 16384 --parallel 8 --no-thinking --prompt-cache-gib 0` with `--drafter off` or the Item 58 local RadixArk DFlash2 directory. The harness forces greedy generation, requests integer reply IDs, and sends exactly 8,192 prompt IDs for long requests. It uses unique prompt nonces and confirms the reported token counts.
- `memguard.sh` used 2.5 GiB soft, a 4-second hold and 1.0 GiB hard. All seven runs had zero triggers. Minimum server MemAvailable was 45.71 GiB. Server and contract summaries record minima and exit codes.
- Reproducers and raw evidence are in this directory. `run-gates.sh oracle` captures the parent. `run-gates.sh tier1` compares the candidate. `diagnose.sh` repeats the parent and turns the key-head scan off by mode.
