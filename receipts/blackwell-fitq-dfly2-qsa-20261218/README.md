# TensorFold `dfly2-qsa` (`471e27c1b`) — DFly2-QSA FITQ-6 Speculative Decoding on NVIDIA Blackwell (`KL = 0.0`)

- **Equal co-authors:** **Lasse (`Maxrio9` / [@lasse_ai](https://x.com/lasse_ai))** and **Niklas Lenz (`Nipale-ai` / [@niklaslenz_ai](https://x.com/niklaslenz_ai))** under **[@AktorLab](https://x.com/AktorLab)**
- **Date:** 2026-12-18
- **Public Engine Pin:** [`aktor-lab/TensorFold`](https://github.com/aktor-lab/TensorFold/tree/dfly2-qsa) branch `dfly2-qsa` @ [`471e27c1b`](https://github.com/aktor-lab/TensorFold/commit/471e27c1bb4e955d44a7ae0e494df5ff542635e9) (`471e27c1bb4e955d44a7ae0e494df5ff542635e9`, atop `qwen4-fitq` [`3accfe344`](https://github.com/aktor-lab/TensorFold/commit/3accfe344afd72063d806594301e9d293e14a0a8))
- **Runtime equivalence disclosure:** Public `dfly2-qsa` commit `471e27c1b` has 100% functionally identical CUDA kernels and Zig runtime code to the measured RTX PRO 6000 verification build (only internal comments and optional external-fixture test path lookups were cleaned for public release; `32/32` DFly2 host tests and `123/129` FITQ host tests pass on CPU with `0` regressions).
- **Pinned Public Hugging Face Packs:**
  - **Target (`4.00 bpw`):** [`aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw) (revision `f7e5182ba370`, `model.fitq` `sha256:1197886db8cc168643509cd2ab92762ff9b76936d09a872a943ed1a69244b796`)
  - **DFly2-QSA Drafter (`6.00 bpw`):** [`aktor-lab/DFly2-QSA-Qwen4-35B-A3B-FITQ-6bpw`](https://huggingface.co/aktor-lab/DFly2-QSA-Qwen4-35B-A3B-FITQ-6bpw) (revision `57bcf305b116`)
  - **Matched DFlash2 Reference Drafter (`6.00 bpw`):** [`aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw) (`drafter.fitq` `sha256:47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2`)
- **Verdict:** **PASS (`KL = 0.0`)** — `128/128` bit-exact BF16 committed target logits, `15/15` greedy token SHA parity across Plain / DFlash2 / DFly2-QSA, `verify_eagers_bypass = 0`, `0/0 B` register spills on `sm_120a`, and `sm_121a` arch-portability verified.

> **Honest Positioning & Caveats:**
> - **Choose DFly2-QSA when you need:** **`0 B` persistent drafter KV cache**, **high-concurrency throughput (`c=8` / `c=16`, where DFlash2's persistent drafter KV throttles below Plain)**, or **true long-context retrieval beyond DFlash2's 2,048-token sliding window** — with faster per-round latency (`ms/rnd`) than matched DFlash2 on **9/9 `c=1` workloads**.
> - **Where DFlash2 still leads:** **DFlash2 still leads short-context `c=1` and short-prompt `c=8` `tok/s`** because its drafter achieves higher acceptance length `tau` (`2.59–3.41` vs DFly2-QSA `1.78–2.48` on the public qualify suite), even though DFly2-QSA executes each draft+verify round faster.
> - **Coverage disclosure:** **No RTX 5090 DFly2-QSA receipts are published yet.** Primary zero-flag receipts below are measured on stock RTX PRO 6000 (`600 W`); cross-GPU context on RTX PRO 4500 (`200 W` stock) and DGX Spark GB10 (`2,200 MHz` SM clock cap, `stock: false`) is clearly labeled from the pre-squash Blackwell development builds whose kernels are unified in `471e27c1b`.

---

## 1. Architecture & Zero-Flag Defaults (`471e27c1b`)

DFly2-QSA (**Query-Sparse Attention** speculative drafter) reuses sparse upper-layer QSA context indices directly from the target model instead of allocating a persistent per-stream drafter KV cache (**`persistent_drafter_kv = 0 B`**).

All verified Blackwell fast-path optimizations are enabled **out of the box with zero tuning flags** (every knob remains environment-overridable):

- **Zero-flag defaults ON:** `TF_DFLY2_FITQ=auto`, `TF_DFLY2_VERIFY_GRAPH=1`, `TF_DFLY2_GQA_SPLIT=1`, `TF_DFLY2_HC_GUQ_FUSED=1`, `TF_DFLY2_DRAFT_GRAPH=auto`, `TF_DFLY2_SCREEN_ROWS=98304`, and `TF_DFLY2_ADAPTIVE=1`.
- **Zero-thrash adaptive `RegimePolicy`:** A zero-host-sync `Concurrency × Context × Online tau_ema` policy passes per-round `(cum_clip, max_k)` via device `DraftMeta` into `df2q_hc_add3_conf_cond`, achieving a single draft-graph capture on `c=1` (`dg_cap = 1`) and `verify_eagers_bypass = 0` across `c=1/4/8/16`.
- **Blackwell kernels (`0/0 B` register spills, `sm_120a` + `sm_121a` portable):**
  - Tensor Core `m16n8k16` split-K GQA (`df2q_gqa_split_{kv8,bf16}_mma` for `s_q = 8` and `s1_mma` / `s1_async` for `s_q = 1`) with SM-aware split sizing.
  - CUDA-graphed `B >= 1` shared verify (`verify_dfly2_shared`) via device-staged `df2q_capture_qsa_indices_lanes` + batched `rollbackMany()` and `df2q_commit_rows_batch`, eliminating `B > 1` eager verify bypasses (`0` bypasses, `0` fallbacks).
  - Single-pass L1-broadcast hoisted-unpack `B=1..16` 2-bit exact-rescoring draft LM head screen (`df2q_int4_screen_score_{b4,b8,b16}_{l2,cs}`) with L2-aware caching (`__ldg` on 128 MiB L2 vs `__ldcs` on 64 MiB L2) when the optional W4A16 draft head (`TF_DFLY2_INT4_HEAD`) is configured; target `lm_head` is never replaced (`KL = 0.0`).
  - Async rollback–draft stream overlap, single-weight-pass MoE `gx_warp16` for `cnt in 9..16` (`sm >= 1200`), and `sm_120` 32-split zero-atomic HC readout (`fn_hc_w8192_dn8_s32` for `sms > 64`).

---

## 2. Build & Zero-Flag Usage

```sh
# 1. Clone and build pinned TensorFold dfly2-qsa (Zig 0.17.0 + CUDA 13.x)
git clone -b dfly2-qsa https://github.com/aktor-lab/TensorFold.git
cd TensorFold && git checkout 471e27c1bb4e955d44a7ae0e494df5ff542635e9
zig build native -Dsm=120 -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=fast   # use -Dsm=121 for DGX Spark GB10

# 2. Download pinned public target & DFly2-QSA drafter packs
hf download aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw --revision f7e5182ba370 --local-dir ./weights/Qwen4-35B-A3B-FITQ-4.00bpw
hf download aktor-lab/DFly2-QSA-Qwen4-35B-A3B-FITQ-6bpw --revision 57bcf305b116 --local-dir ./weights/DFly2-QSA-Qwen4-35B-A3B-FITQ-6bpw

# 3. Serve with ZERO tuning flags (auto FITQ detection, adaptive RegimePolicy, 0 B persistent drafter KV, KL=0.0)
./out/native/bin/tensorfold-native serve ./weights/Qwen4-35B-A3B-FITQ-4.00bpw \
  --backend cuda \
  --drafter ./weights/DFly2-QSA-Qwen4-35B-A3B-FITQ-6bpw \
  --kv-cache fp8 \
  --parallel 16
```

*(Optional draft-only W4A16 screen head: pass `TF_DFLY2_INT4_HEAD=/abs/path/to/head.bin` and `TF_DFLY2_INT4_HEAD_SHA256=<sha256>` to enable the 2-bit exact-rescoring draft LM head screen used in the matched receipts below; the target `lm_head` is never replaced and committed target logits remain bit-exact `KL = 0.0`.)*

---

## 3. Hardware, Clock & Power Disclosures

| GPU | Architecture | SMs / L2 / Memory | Power / Clock Disclosure | Build Scope |
|---|---|---|---|---|
| **RTX PRO 6000 Blackwell 96 GB** | `sm_120a` | 188 SMs · 128 MiB L2 · 96 GB GDDR7 | **Stock `600.00 W / 3,090 MHz`** (`stock: true`) | Exact `dfly2-qsa` (`471e27c1b`-equivalent) zero-flag matched build (primary receipts below) |
| **RTX PRO 4500 Blackwell 32 GB** | `sm_120` | 82 SMs · 64 MiB L2 · 32 GB GDDR7 | **Stock `200.00 W / 3,090 MHz`** (`stock: true`) | Pre-squash `sm_120` development build (cross-GPU context; zero-flag `471e27c1b` re-run pending) |
| **DGX Spark GB10 128 GB UMA** | `sm_121a` | 48 SMs · 24 MiB L2 · 128 GB LPDDR5X | **`2,200 MHz` SM clock cap** (`nvidia-smi -lgc`, `stock: false`) | Pre-squash `sm_121a` development build (cross-GPU context; zero-flag `471e27c1b` re-run pending) |
| **RTX 5090 32 GB** | `sm_120` | — | — | **No DFly2-QSA receipts published yet** |

---

## 4. Primary Receipts — RTX PRO 6000 96 GB (Stock `600 W / 3,090 MHz`, Zero-Flag, Same-Build Matched)

All cells measured on the exact same `sm_120` ReleaseFast binary (`--prompt-cache-gib 0`, stage timers OFF, `1` warmup + `3` timed median, greedy `T=0`, zero tuning env vars passed to DFly2-QSA; optional W4A16 draft screen head enabled).

### 4.1 Standard Matrix (`8K` / `128K`, `n_gen=128`) & True Long-Context Retrieval (`14K` / `29K`, `n_gen=256`)

| Workload | Plain (`tok/s`) | Matched DFlash2 (`tok/s` / `ms/rnd` / `tau`) | DFly2-QSA Zero-Flag (`tok/s` / `ms/rnd` / `tau`) | DFly2 vs Plain | DFly2 vs DFlash2 (`ms/rnd` delta) | Greedy SHA Parity | `byp` / `dg_cap` |
|---|---:|---:|---:|---:|---:|:---:|:---:|
| `8K_prose` (`c=1`) | `236.4` | `428.5` (`6.727` / `2.91`) | **`370.5`** (`6.472` / `2.42`) | `1.57×` | `-13.5%` (`-3.8%` ms/rnd) | `508fc473df5b` (PASS) | `0` / `1` |
| `8K_code` (`c=1`) | `236.3` | `333.0` (`6.569` / `2.21`) | **`277.8`** (`6.176` / `1.73`) | `1.18×` | `-16.6%` (`-6.0%` ms/rnd) | `5d3316ec1bd2` (PASS) | `0` / `1` |
| `128K_prose` (`c=1`, `0 B` draft KV) | `226.1` | `397.1` (`7.273` / `2.91`) | **`362.4`** (`6.731` / `2.46`) | **`1.60×`** | `-8.7%` (**`-7.5%` ms/rnd**) | `bf49b35dcac3` (PASS) | `0` / `1` |
| `14K_code_ret_on` (`c=1`) | `235.9` | `804.9` (`7.925` / `6.40`) | **`715.5`** (`7.265` / `5.22`) | `3.03×` | `-11.1%` (`-8.3%` ms/rnd) | `16ba82181e42` (PASS) | `0` / `1` |
| `29K_doc_ret_on` (`c=1`) | `233.6` | `589.2` (`7.732` / `4.57`) | **`613.2`** (`7.429` / `4.57`) | **`2.62×`** | **`+4.1%` WIN** (`-3.9%` ms/rnd) | `b8e85a1280e0` (PASS) | `0` / `1` |

### 4.2 High-Concurrency `8K` Mixed Matrix (`c=4 / c=8 / c=16`, Decode Aggregate `tok/s`)

| Concurrency | Plain (`dec_agg`) | Matched DFlash2 (`dec_agg`) | DFly2-QSA Zero-Flag (`dec_agg`, waves) | DFly2 `wall_agg` | DFly2 vs Plain | DFly2 vs DFlash2 | Greedy SHA Parity | `byp` / `dg_cap` |
|---|---:|---:|---|---:|---:|---:|:---:|:---:|
| `c=4` | `473.3` | `570.7` | **`558.7`** (`[561.6, 549.0, 558.7]`) | `267.2` | `+18.0%` | `-2.1%` | 4/4 PASS | `0` / `4` |
| `c=8` | `655.2` | `791.3` | **`788.2`** (`[788.2, 762.2, 797.7]`) | `300.5` | **`+20.3%`** | `-0.4%` | 8/8 PASS | `0` / `8` |
| `c=16` | `877.8` | `853.5` | **`986.7`** (`[985.5, 986.7, 999.0]`) | `312.2` | **`+12.4%`** | **`+15.6%` WIN** | 16/16 PASS | `0` / `16` |

### 4.3 Public Qualify Suite (`~900–930` Prompt Tokens, `max_tokens=256`, `--no-thinking`)

| Cell | Plain (`tok/s`) | Matched DFlash2 (`tok/s` / `ms/rnd` / `tau`) | DFly2-QSA Zero-Flag (`tok/s` / `ms/rnd` / `tau`) | DFly2 vs Plain | DFly2 vs DFlash2 (`ms/rnd` delta) | Greedy SHA Parity |
|---|---:|---:|---:|---:|---:|:---:|
| `c=1 prose` | `243.9` | `450.2` (`6.581` / `2.98`) | **`358.7`** (`5.925` / `2.13`) | `1.47×` | `-20.3%` (`-10.0%` ms/rnd) | `8698c11b9a72` (PASS) |
| `c=1 code` | `243.5` | `514.9` (`6.600` / `3.41`) | **`388.5`** (`6.189` / `2.42`) | `1.60×` | `-24.5%` (`-6.2%` ms/rnd) | `5ca397fa9766` (PASS) |
| `c=1 conv` | `243.8` | `397.4` (`6.485` / `2.59`) | **`311.6`** (`5.681` / `1.78`) | `1.28×` | `-21.6%` (`-12.4%` ms/rnd) | `cca3ea26f832` (PASS) |
| `c=1 structured` | `243.8` | `451.8` (`6.483` / `2.94`) | **`382.5`** (`6.476` / `2.48`) | `1.57×` | `-15.3%` (`-0.1%` ms/rnd) | `e3f3b5e2ff09` (PASS) |
| `c=8 prose` | `1,224.2` | `1,482.1` | **`1,304.3`** (`[1301.9, 1306.2, 1304.3]`, wall `1,086.2`) | `+6.5%` | `-12.0%` | 8/8 PASS |
| `c=8 code` | `1,220.5` | `1,748.0` | **`1,440.2`** (`[1430.2, 1440.2, 1446.7]`, wall `1,182.3`) | `+18.0%` | `-17.6%` | 8/8 PASS |
| `c=8 conv` | `1,236.8` | `1,471.7` | **`1,227.7`** (`[1228.6, 1227.7, 1226.4]`, wall `1,036.8`) | `-0.7%` | `-16.6%` | 8/8 PASS |

*Note: Zero-flag DFly2-QSA is faster per round (`ms/rnd`) than matched DFlash2 on **9/9 `c=1` cells** (`-0.1%` to `-12.4%`). Short-context `tok/s` trails DFlash2 solely because of drafter acceptance length `tau` (`1.78–2.48` vs `2.59–3.41`), while DFly2-QSA pulls ahead when concurrency rises (`c=16` `+15.6%`) or retrieval extends beyond DFlash2's 2,048-token sliding window (`29K` `+4.1%`).*

### 4.4 Same-Session Rotated Palindromic ABBA (`A1 -> B1 -> B2 -> A2`, Hand-Tuned 11-Flag Baseline vs Zero-Flag `471e27c1b`)

| Workload | Hand-Tuned Baseline `A` Mean (`A1`, `A2`) | Zero-Flag `B` Mean (`B1`, `B2`) | Delta (`B vs A`) | `A` Drift | Bracket | Notes |
|---|---:|---:|---:|---:|:---:|---|
| `c=8` (`8K` mixed) | `773.25` (`762.9`, `783.6`) | **`796.00`** (`798.2`, `793.8`) | **`+2.94%`** | `2.68%` | `[above]` | Zero-flag adaptive beats hand-tuned baseline on both legs |
| `c=16` (`8K` mixed) | `985.75` (`989.3`, `982.2`) | **`1,004.35`** (`1,007.0`, `1,001.7`) | **`+1.89%`** | `0.72%` | `[above]` | Peak wave **`1,025.4 tok/s`**; >1,000 tok/s on both legs |
| `8K_code` (`c=1`) | `278.52` (`278.9`, `278.2`) | `277.92` (`277.9`, `277.9`) | `-0.22%` | `0.23%` | `[below]` | Effectively flat (`-0.6 tok/s`) with zero flags |
| `128K_prose` (`c=1`) | `364.08` (`364.3`, `363.9`) | `359.98` (`360.4`, `359.5`) | `-1.13%` | `0.12%` | `[below]` | Warm req2 `363.5 / 363.1` |
| `8K_prose` (`c=1`) | `367.12` (`368.4`, `365.9`) | `354.95` (`345.6`, `364.2`) | `-3.32%` | `0.69%` | `[below]` | `B1` req1 cold spike `320.7`; steady req2 `370.6 / 370.6` |

---

## 5. Cross-GPU Context (Pre-Squash Blackwell Development Builds)

> **Provenance note:** The RTX PRO 4500 (`sm_120`) and DGX Spark GB10 (`sm_121a`) tables below were measured on their respective pre-squash Blackwell development commits (using explicit `98k_k4`/`98k_k5` settings prior to the unified zero-flag defaults in `471e27c1b`). All kernels from both builds are unified in `471e27c1b`; dedicated zero-flag re-qualification on `471e27c1b` for both cards is pending.

### 5.1 RTX PRO 4500 32 GB (`sm_120`, 82 SMs, Stock `200 W / 3,090 MHz`, Zero Expert Offload)

`TF_FLASHNEXT_PLE_HOLD=anon`, `kv8=true`, timers OFF, `1` warm + `3` timed median, `128/128` bit-exact `KL = 0.0`, `verify_eagers_bypass = 0`, **0 expert offload across all cells up to `128K c=1` and `8K c=8`**.

| Workload | Plain (`tok/s`) | Matched DFlash2 (`tok/s`) | DFly2-QSA (`tok/s`) | DFly2 Peak VRAM | VRAM Saved vs DFlash2 | Free VRAM (`32,623 MiB`) |
|---|---:|---:|---:|---:|---:|---:|
| `8K prose` (`c=1`) | `169.8` | `323.7` | **`268.4`** (`K=4`, `9.096 ms/rnd`) | `24,416 MiB` | **`-348 MiB`** | `8,207 MiB` |
| `8K code` (`c=1`) | `169.5` | `251.2` | **`196.9`** (`K=5`, `9.214 ms/rnd`) | `24,432 MiB` | **`-324 MiB`** | `8,191 MiB` |
| `32K prose` (`c=1`) | `168.0` | `304.3` | **`247.5`** (`K=5`, `9.327 ms/rnd`) | `24,768 MiB` | **`-288 MiB`** | `7,855 MiB` |
| `64K prose` (`c=1`) | `169.1` | `307.1` | **`254.7`** (`K=5`, `9.784 ms/rnd`) | `25,202 MiB` | **`-328 MiB`** | `7,421 MiB` |
| `128K prose` (`c=1`) | `165.3` | `295.5` | **`259.2`** (`K=5`, `10.000 ms/rnd`) | `26,102 MiB` | **`-322 MiB`** | `6,521 MiB` |
| `8K mixed` (`c=4` agg) | `298.6` | `334.6` | **`319.8`** (`K=4`, peak `330.1`) | `25,300 MiB` | **`-486 MiB`** | `7,323 MiB` |
| `8K mixed` (`c=8` agg) | `400.4` | `396.3` | **`400.6`** (`K=4`, `wall 148.15` vs `147.55`) | `26,486 MiB` | **`-622 MiB`** | `6,137 MiB` |

### 5.2 DGX Spark GB10 128 GB UMA (`sm_121a`, 48 SMs, `2,200 MHz` SM Clock Cap Disclosed — `stock: false`)

Timers OFF, `1` warm + `3` timed median, Grace Cluster-1 X925 pinned (`taskset -c 15-19`), `128/128` bit-exact `KL = 0.0`, `verify_eagers_bypass = 0`.

| Workload | Plain (`tok/s`) | Matched DFlash2 (`tok/s`) | DFly2-QSA (`tok/s`) | DFly2 vs Plain | DFly2 vs DFlash2 |
|---|---:|---:|---:|---:|---:|
| `8K prose` (`c=1`) | `70.0` | `125.3` | **`105.6`** (`K=4`) / `104.3` (`K=5`) | `+50.9%` | `84.3%` (`0 B` draft KV) |
| `8K code` (`c=1`) | `69.8` | `97.1` | **`77.9`** (`32k_k5`) / `76.1` (`98k_k5`) | `+11.6%` | `80.2%` (`0 B` draft KV) |
| `32K prose` (`c=1`) | `68.8` | `117.8` | **`98.8`** (`K=5`) | `+43.6%` | `83.9%` (`0 B` draft KV) |
| `64K prose` (`c=1`) | `68.4` | `117.8` | **`98.3`** (`K=5`) | `+43.7%` | `83.4%` (`0 B` draft KV) |
| `128K prose` (`c=1`) | `66.7` | `115.7` | **`98.6`** (`K=5`) | `+47.8%` | `85.2%` (`0 B` draft KV) |
| `8K mixed` (`c=4` agg) | `115.5` | `143.7` | **`130.8`** (`K=4`, peak `131.9`) | `+13.2%` | `91.0%` |
| `8K mixed` (`c=8` agg) | `147.5` | `173.7` | **`174.0`** (`K=5`, peak `178.0`) | **`+18.0%`** | **`+0.2%` WIN** |
| `8K mixed` (`c=16` agg) | `189.4` | `186.2` | **`201.4`** (`K=4`, peak `202.4`) | **`+6.3%`** | **`+8.2%` WIN** (`+15.2 tok/s`) |

---

## 6. Verification Gates Summary

| Gate | Status | Evidence |
|---|:---:|---|
| **Bit-exact committed BF16 target logits (`KL = 0.0`)** | **PASS** | `128/128` exact rows (`plain_sha = cand_sha = 508fc473df5b`) on RTX PRO 6000, RTX PRO 4500, and DGX Spark GB10 |
| **Greedy token SHA parity across workloads** | **PASS** | `15/15` PRO 6000 workloads (`8K/128K`, `14K/29K`, `c=4/8/16`, `pub c=1/c=8`) exact match across Plain / DFlash2 / DFly2-QSA |
| **Verify graph coverage (`B >= 1`)** | **PASS** | `verify_eagers_bypass = 0`, `verify_fallbacks = 0` across `c=1/4/8/16` |
| **Zig CPU host test suites (`471e27c1b`)** | **PASS** | `zig build test-dfly2-t6-graph-host test-dfly2-hc-fusion-host` (`32/32` pass); `zig build test-fitq` (`123/129` pass, `6` skipped) |
| **Register spills & cross-arch portability** | **PASS** | `0/0 B` spills across all new DFly2 & HC kernels on `sm_120a`; `sm_121a` arch-portability clean (`0` findings); formal sync verification clean |
