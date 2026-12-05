# Internal run: TensorFold 1.3.10 (`e02a3e4e`) TFQ v6 / TFP6 CUDA Evaluation on Qwen4-35B-A3B (GB10 `sm_121a`)

**Collaborators:** **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**, equal co-authors.  
**Date:** 2026-12-05  
**Hardware:** NVIDIA GB10 DGX Spark (121 GiB unified LPDDR5X, `sm_121a`, 2,200 MHz GPU clock limit (`nvidia-smi -lgc`))  
**Evaluated Upstream Release:** `ashhart/TensorFold@e02a3e4e1a647ae44c0b546cf9257e3ee153a85c` (v1.3.10, range `ec066317..e02a3e4e`, commits `15bac5f65`, `64c86075f`, `4e953e409`, `ff78f74ce`, `5cb7b5010`)  
**Evaluated Checkpoint:** `TensorFold/Qwen4-35B-A3B-TFQ-Ultra-4.50bpw@76b5c11840f0abd833ff81c7cdd431837a848249` (`62.69 GiB` disk / `24.54 GiB` VRAM: 40 `moe_L00..39.tffp6` shards at 4.50 bpw routed + 6.0 bpw shared, 13 untouched BF16 non-MoE/PLE shards)  
**Incumbent Champion:** `private lab engine @ dd2cfe0ad` serving `Qwen4-35B-A3B-fitq-4p0-r4096` (`40.01 GB` disk, SHA-256 `4067a980...`); DFlash2 champion adds self-quantized FITQ-6.00bpw drafter (`internal run`)

---

## Verdict: **REJECT** (3.27×–11.2× slower decode than incumbent FITQ; does not supersede `private lab engine`)

1. **(a) Decode `c=1 / c=4 / c=8` and KL vs BF16:** Upstream TensorFold 1.3.10 (`e02a3e4e` + `TFQ-Ultra-4.50bpw`) passes exact greedy token-ID parity (`512/512` on both `spec_0` repeat and `spec_8` concurrent `c=8`), and achieves `0.03254` mean forward KL vs BF16 (`0.03140` under the earlier run's uniform domain weights, PPL ratio `0.99855`, between FITQ 4.00 bpw `0.03695` and FITQ 6.00 bpw `0.02479`). However, its GB10 decode throughput is **dramatically slower** than our incumbent FITQ 4.00 bpw FlashNext stack across every concurrency level:
   - **`c=1` decode:** `53.42 -> 16.34 tok/s` (**`-69.42%`**, `3.27×` slower plain; **`4.60×` slower** vs FITQ 4.00 bpw + DFlash2 6.00 bpw at `75.17 tok/s`). Confirmed at exact 8,192-token prompt as well (`15.7–17.0 tok/s`, `ttft=152.0 s`).
   - **`c=4` aggregate decode:** `102.94 -> 9.53 tok/s` (**`-90.74%`**, `10.8×` slower; per-stream `28.69 -> 5.10 tok/s`).
   - **`c=8` aggregate decode:** `136.54 -> 12.18 tok/s` (**`-91.08%`**, `11.2×` slower; per-stream `21.34 -> 4.42 tok/s`).
2. **(b) Supersede vs Rebase (`private lab engine` `qwen4-fitq` / `dd2cfe0ad`):** **`e02a3e4e` does NOT supersede our `private lab engine` patches.** Upstream implements an independent clean-room `families/qwen4/` stack for its own `.tffp6` format with zero `.fitq` support, zero CUDA graphs, zero Qwen4 DFlash2/MTP drafting (`native_host.zig` explicitly refuses `--drafter` and `--mtp-*`), and zero Qwen4 logprobs support. Merging or rebasing `private lab engine` (13–14 commits past merge-base `420bd93f`) onto `e02a3e4e` (1,121 commits past `420bd93f`) hits **47 conflicting files** (`git merge-tree --write-tree`).
3. **Levers to enqueue:** **None.** Zero kernels or runtime flags in `e02a3e4e` outperform our existing FlashNext FITQ stack on GB10 decode (`c=1/4/8`).

---

## Cold A -> B -> A Decode Benchmark (`--profile iterate`, `c=1/4/8`)

Fresh cold processes in `A1 -> B1 -> A2` order via `the internal benchmark runner` (`--profile iterate`), `--backend cuda --context 16384 --parallel 8 --no-thinking --prompt-cache-gib 0 --no-update-check`, under `memguard.sh` (`2.5 GiB` soft / `4s` / `1.0 GiB` hard, **0 triggers** across all arms). Prompts were calibrated identically for A and B (`1068` tokens `code`, `1079` tokens `structured`, `cached_tokens == 0`, 200 output tokens, 2 reps per workload, unique per-stream nonces).

| Concurrency | Metric | Incumbent FITQ 4.00 bpw (`dd2cfe0ad`, A1/A2 avg) | Upstream 1.3.10 TFP6 (`e02a3e4e`, B1) | Delta (B vs A) |
|---:|---|---:|---:|---:|
| **`c=1`** | Decode tok/s (`code` / `struct` / avg) | `51.96` / `54.89` / **`53.42`** | `15.89` / `16.78` / **`16.34`** | **`-69.42%` (`3.27×` slower)** |
| **`c=4`** | **Aggregate decode tok/s** | **`102.94`** (`101.19` / `104.70`) | **`9.53`** (`9.61` / `9.45`) | **`-90.74%` (`10.8×` slower)** |
| **`c=4`** | Per-stream decode tok/s | `28.69` | `5.10` | `-82.22%` |
| **`c=8`** | **Aggregate decode tok/s** | **`136.54`** (`135.31` / `137.77`) | **`12.18`** (`12.26` / `12.11`) | **`-91.08%` (`11.2×` slower)** |
| **`c=8`** | Per-stream decode tok/s | `21.34` | `4.42` | `-79.26%` |
| **`c=1`** | Median TTFT (`1068/1079` tok) | `0.385 s` (`~2,791 tok/s`) | `20.253 s` (`~53.0 tok/s`) | `52.6×` slower |
| **`c=8`** | Median TTFT (`1068/1079` tok) | `1.758 s` | `163.386 s` | `92.9×` slower |

**8,192-token prompt observation on `e02a3e4e` (`parity_b_8k_observed.log`, 4 requests + repeat, `cached=0`):** `c=1` decode `15.7–17.0 tok/s`, `ttft=152.0–152.4 s` (~54 tok/s ungraphed 16-tok chunk prefill), confirming `c=1` decode rate is context-invariant (`~16.3 tok/s`) vs our incumbent FITQ 4.00 bpw Plain `53.36 tok/s` (`2.90 s` TTFT) and DFlash2 FITQ-6.00bpw `75.17 tok/s` (internal run).

**Unified-memory safety (`memguard.sh 2.5/4s/1.0`):**
- `iter_a1`: `rc=0`, min `MemAvailable=74.28 GiB`, peak RSS `42.71 GiB`, **0 triggers**.
- `iter_b1`: `rc=0`, min `MemAvailable=83.32 GiB`, peak RSS `38.13 GiB`, **0 triggers**.
- `iter_a2`: `rc=0`, min `MemAvailable=74.25 GiB`, peak RSS `42.71 GiB`, **0 triggers**.
- `parity_b`: `rc=0`, min `MemAvailable=83.28 GiB`, peak RSS `36.56 GiB`, **0 triggers**.

---

## KL Divergence & Perplexity vs BF16 (`Qwen/Qwen4-35B-A3B`)

Evaluated on the bundled 6-domain `fitq eval` held-out set (`32 × 2048 = 65,504` predictions) calling upstream `e02a3e4e`'s exact `sm_121a` CUDA TFP6 A8 kernels (`tf_tfq6_moe_bucket_tokens` -> `tf_tfq6_moe_gu_swiglu_a8_batched` -> `tf_tfq6_moe_down_a8_batched`) across all 40 layers (`30,840` quantized tensors applied; untouched BF16 non-MoE & PLE; min `MemAvailable=103.29 GiB`, peak RSS `34.05 GiB`, 0 memguard triggers).

| Pack | Disk / VRAM | Forward KL mean | Top-1 | Top-5 | PPL Quant / BF16 (`ratio`) | HC Flips (`p >= 0.9`) |
|---|---|---:|---:|---:|---:|---:|
| **FITQ 4.00 bpw r4096** (DGX Spark #2) | `40.01 GB` | `0.03695` | `93.97%` | `99.71%` | `3.807 / 3.813` (`0.9983`) | `25 / 33,226` (`0.0752%`) |
| **TFP6 Ultra 4.50 bpw** (`e02a3e4e` A8, DGX Spark #2) | `62.69 GiB` / `24.54 GiB` | **`0.03254`** (`0.03140`*)| **`94.17%`** | **`99.76%`** | `4.1637 / 4.1697` (`0.99855`) | `13 / 31,405` (`0.0414%`) |
| **FITQ 6.00 bpw 96gb** (DGX Spark #4) | `48.43 GB` | **`0.02479`** | **`95.03%`** | **`99.87%`** | `3.808 / 3.804` (`1.0009`) | `8 / 33,181` (`0.0241%`) |

*\*Weighted by the earlier run's exact `(6, 6, 5, 5, 5, 5)/32` domain row counts (raw run used `7, 6, 5, 5, 7, 2`).*

| Domain | FITQ 4.00 KL | **TFP6 Ultra 4.50 KL** | FITQ 6.00 KL | TFP6 Top-1 | TFP6 PPL Ratio |
|---|---:|---:|---:|---:|---:|
| `chat` | `0.0306` | **`0.0214`** | `0.0195` | `94.80%` | `0.9994` |
| `code` | `0.0243` | **`0.0217`** | `0.0175` | `96.82%` | `0.9925` |
| `math` | `0.0267` | **`0.0218`** | `0.0185` | `96.31%` | `1.0008` |
| `multilingual` | `0.1046` | **`0.0976`** | `0.0694` | `85.55%` | `1.0011` |
| `structured` | `0.0252` | **`0.0210`** | `0.0170` | `94.90%` | `0.9999` |
| `tools` | `0.0140` | **`0.0089`** | `0.0093` | `97.66%` | `0.9969` |

TFP6 Ultra 4.50 bpw improves KL over FITQ 4.00 bpw by ~12–15% (expected from +0.5 bpw routed + 6.0 bpw shared + untouched BF16 non-MoE, at +56.7% larger disk footprint `62.69 GiB` vs `40.01 GB`), while remaining +27–31% higher KL than our FITQ 6.00 bpw pack (`0.02479`) which is 14 GiB smaller on disk (`48.43 GB`).

---

## Parity Gate (`fast_gate.py --quality-mode exact --parity-first`) & `sm_121a` `ptxas` Audit

- **Host format & CUDA host tests:** `zig build test-tfq6-format test-cuda-tfq6-host` PASS on GB10.
- **Exact greedy token-ID parity (`parity_b_parity.json`, `fast_gate_tier1.json`, `gate_pass.json`):**
  - 8 prompts (4 short + 4 calibrated 1,024-token prompts, 64 output tokens each = 512 tokens/pass, `cached=0`, `temperature=0`, `ignore_eos=True`).
  - `spec_0` (`solo1 == solo2` repeat determinism): **512/512 exact match (PASS)**.
  - `spec_8` (`conc8 == solo1` concurrent `c=8` batched TFP6 MoE vs solo `c=1`): **512/512 exact match (PASS)**.
  - Tier-2 `fast_gate.py` (`gate_pass.json`): `stage2_parity = PASS`, `stage1_perf = FAIL` (`c=1` `-69.42%`, `c=8` `-91.08%`).
- **`sm_121a` `ptxas -v` Resource Audit (`tfq6_sm121a_ptxas.log`):**
  - **0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads** across all TFQ v6 kernels; **no >99 KiB smem trap** (max 18,944 B) and **no >128-reg trap** (max 128 regs).

| Kernel (`tfq6.cu`, `sm_121a`) | Regs/thread | Static SMEM (B) | Stack / Spills | Notes |
|---|---:|---:|---:|---|
| `tf_tfq6_moe_gu_swiglu_a8_batched` | `127` | `18,816` | `0 / 0 / 0` | Active Qwen4 Ultra path (`TILE_BM=16`, `mma.sync.s8`) |
| `tf_tfq6_moe_down_a8_batched` | `103` | `10,624` | `0 / 0 / 0` | Active Qwen4 Ultra path (`TILE_BM=16`, `mma.sync.s8`) |
| `tf_tfq6_moe_bucket_tokens` | `38` | `12,304` | `0 / 0 / 0` | Single-CTA (`grid=1, block=256`) token bucketing |
| `tf_tfq6_moe_gu_swiglu` / `_down` | `79` / `80` | `4,156` / `4,096` | `0 / 0 / 0` | Solo `M=1` A16 path (bypassed when `prefers_a8=true`) |
| `tf_tfq6_decode_a8_r{3..12}` | `62–64` | `1,056` | `0 / 0 / 0` | Dense `__dp4a` A8 decode (unused on BF16 non-MoE Ultra) |
| `tf_tfq6_prefill_a8_r{3..12}` | `120–128` | `18,944` | `0 / 0 / 0` | Dense `mma.sync.s8` A8 prefill (unused on Ultra) |

### Mechanistic Root Cause of the 3.3×–11.2× Slowdown
1. **No CUDA graph capture** in `families/qwen4/cuda_gpu.zig` — every token submits hundreds of host-dispatched CUDA launches across 40 layers.
2. **Forced `prefers_a8=true` batched path even at `M=1`:** `cuda_tfq6_pack.zig` hardcodes `prefers_a8 = true`, causing `tfq6_moe_launch.zig` to bypass the solo `M=1` kernel and run `q4_route` (1-thread scalar) -> `tf_tfq6_moe_bucket_tokens` (1 CTA) -> `tf_tfq6_moe_gu_swiglu_a8_batched` (`TILE_BM=16` with 15/16 zero-padded rows!) -> `tf_tfq6_moe_down_a8_batched` -> `q4_mix`, separately for both routed experts and the single shared expert (`top_k=1`).
3. **Full BF16 non-MoE projections with strict IEEE `glue` flags:** `7.46 GiB` of untouched BF16 dense projections read ~4× more bytes than our 4-bit FITQ dense linears and execute through `qwen4_projection` (`--fmad=false --ftz=false --prec-div=true --prec-sqrt=true`).
4. **16-token chunked prefill stalls concurrent decode:** At `c=4/8`, 53 tok/s ungraphed 16-token prefill chunks interleave with and starve active decode streams (`9.53` / `12.18` tok/s aggregate).
5. **No DFlash2/MTP drafting:** `native_host.zig` explicitly refuses `--drafter` and `--mtp-*`.

---

## Rebase vs Supersede Audit (`private lab engine` vs `ashhart/TensorFold@e02a3e4e`)

- **Merge-base:** `420bd93fbec9b019e5c3b3f3b317e9169892e963`
- **Divergence:** `1,121` upstream commits (`420bd93f..e02a3e4e`) vs `13` commits (`lab/qwen4-fitq` @ `132382609`) / `14` commits (`lab/feat/df2-tp1-verify-graph-buckets` @ `dd2cfe0ad`).
- **Supersede verdict:** **NO.** `e02a3e4e` provides zero `.fitq` support, zero FlashNext Qwen4 FITQ kernels, zero CUDA graphs for Qwen4, zero Qwen4 DFlash2/MTP drafting, and zero Qwen4 logprobs.
- **Exact `git merge-tree --write-tree` conflict list (47 files, identical for both `lab/qwen4-fitq` and `dd2cfe0ad`):**
  - **Build & CUDA registry (3):** `build.zig`, `zig/build/cuda_kernels.zig`, `zig/src/cuda/root.zig`
  - **Core lanes / drafting (3):** `zig/src/core/lanes/{depth,drafted,shared_price}.zig`
  - **FlashNext serving (11):** `zig/src/families/flashnext/{config,cuda_lanes_bytes,cuda_lanes_explain,cuda_lanes_load,cuda_moe_native,cuda_prompt,cuda_rank_engine,cuda_scratch_sizes,cuda_snap,replay_model,replay_prompt_chunks}.zig`
  - **Inkling2 CUDA/Metal (18):** `zig/kernels/cuda/inkling2/{dflash2,loop_math,rows}.cu`, `zig/kernels/metal/inkling2/glue_sources.zig`, `zig/src/families/inkling2/{cuda_dflash2,cuda_native,loop,loop_backend,loop_engine,loop_math_cuda,loop_round,loop_weights,ops}.zig`, `zig/src/families/inkling2/metal/{attention,backend,forward,glue,model}.zig`
  - **Native dispatch, Llama, Platform & Server (12):** `zig/src/families/llama/{model,residency}.zig`, `zig/src/native/{cuda,cuda_families,cuda_startup_phase,metal}.zig`, `zig/src/platform/{environment,environment_flashnext_test}.zig`, `zig/src/server/{cli,drafter,main,server}.zig`

**Clock note:** the `"clocks": "stock"` field in this receipt's JSON files predates the clock-limit check and is wrong: the DGX Spark ran with a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`).
