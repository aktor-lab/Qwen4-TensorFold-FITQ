# TensorFold `dfly2-qsa` (`a2bd64049`) — DFly2-QSA FITQ-6 Speculative Decoding on NVIDIA Blackwell (`KL = 0.0`)

- **Equal co-authors:** **Lasse (`Maxrio9` / [@lasse_ai](https://x.com/lasse_ai))** and **Niklas Lenz (`Nipale-ai` / [@niklaslenz_ai](https://x.com/niklaslenz_ai))** under **[@AktorLab](https://x.com/AktorLab)**
- **Date:** 2026-12-18
- **Public Engine Pin:** [`aktor-lab/TensorFold`](https://github.com/aktor-lab/TensorFold/tree/dfly2-qsa) branch `dfly2-qsa` @ [`a2bd64049`](https://github.com/aktor-lab/TensorFold/commit/a2bd640492ab3e57eebd0aa81568cee3bd5f1802) (`a2bd640492ab3e57eebd0aa81568cee3bd5f1802`, atop [`471e27c1b`](https://github.com/aktor-lab/TensorFold/commit/471e27c1bb4e955d44a7ae0e494df5ff542635e9) and `qwen4-fitq` [`3accfe344`](https://github.com/aktor-lab/TensorFold/commit/3accfe344afd72063d806594301e9d293e14a0a8))
- **Source-build provenance & zero-overclaiming disclosure:** Public commit `a2bd64049` cleanly unifies two separately GPU-verified updates atop `471e27c1b`:
  1. **PRO 6000 Top-96 + Markov correlated-survival build:** deterministic per-warp Top-96 2-bit screen + per-stream high-ID exact rescore (`<= 64` special + active high-vocab IDs) + Markov correlated-survival `cum_clip` (`k_c1_lo=7`, `surv_alpha_c1=0.40`, `surv_alpha_batch=0.15`, `rc_c1_lo=0.078`), verified on **RTX PRO 6000 96 GB (stock `600 W / 3,090 MHz`)** via same-session 12-workload rotated palindromic ABBA vs `471e27c1b`-equivalent baseline.
  2. **PRO 4500 256t B4/B8 screen + SM-aware mid-SM build:** 256-thread 2-tile union-SMEM streaming B4/B8 2-bit screen (`+25.0%` cold-L2 / `+25.6%` warm-L2 standalone) + SM-aware mid-SM dispatch (`0 < sms <= 96`: `k_c8=3, k_c16=3, hc_fork_on=false`; `s1_async = !gqa_mma`; wide-SM GPUs `> 96` SMs keep `k_c8=4, k_c16=4, hc_fork_on=true`), verified on **RTX PRO 4500 32 GB (stock `200 W / 3,090 MHz`, active workstation GUI)** via matched same-build scoreboard and same-session 6-workload palindromic ABBA vs `471e27c1b`-equivalent baseline.
  - **No combined post-unification GPU re-run of `a2bd64049` has been executed yet.** Every GPU table below explicitly names the exact verified build it was measured on. Unified `a2bd64049` is verified on CPU via all Zig host test suites (`32/32` DFly2 host tests, `123/129` FITQ host tests with `6` GPU-only skips, `71/72` FlashNext FITQ host tests) and `cuda-xray check --arch sm_120a --target-arch sm_121a` (`0/0 B` spills, `VERIFIED_LITMUS_CLEAN`, `portable: true` across all 6 modified kernels).
- **Pinned Public Hugging Face Packs:**
  - **Target (`4.00 bpw`):** [`aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw) (revision `f7e5182ba370`, `model.fitq` `sha256:1197886db8cc168643509cd2ab92762ff9b76936d09a872a943ed1a69244b796`)
  - **DFly2-QSA Drafter (`6.00 bpw`):** [`aktor-lab/DFly2-QSA-Qwen4-35B-A3B-FITQ-6bpw`](https://huggingface.co/aktor-lab/DFly2-QSA-Qwen4-35B-A3B-FITQ-6bpw) (revision `57bcf305b116`)
  - **Matched DFlash2 Reference Drafter (`6.00 bpw`):** [`aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw) (`drafter.fitq` `sha256:47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2`)
- **Verdict:** **PASS (`KL = 0.0`)** — `128/128` bit-exact BF16 committed target logits, 100% greedy token SHA parity across all matched and ABBA legs, `verify_eagers_bypass = 0`, `0/0 B` register spills on `sm_120a`, and `sm_121a` arch-portability verified.

> **Honest Positioning & Caveats:**
> - **Choose DFly2-QSA when you need:** **`0 B` persistent drafter KV cache**, **high-concurrency throughput (`c=8` / `c=16`, where DFlash2's persistent drafter KV throttles below Plain on PRO 6000 `c=16` or overflows 32 GB VRAM and offloads experts on PRO 4500 `c=8`)**, or **true long-context retrieval beyond DFlash2's 2,048-token sliding window** — with faster per-round latency (`ms/rnd`) than matched DFlash2 on **every `c=1` workload** (`9/9` on PRO 6000, `8/8` on PRO 4500).
> - **Where DFlash2 still leads:** **DFlash2 still leads short-context `c=1` and short-prompt `c=8` `tok/s`** because its drafter achieves higher acceptance length `tau`, even though DFly2-QSA executes each draft+verify round faster.
> - **Coverage disclosure:** **No RTX 5090 DFly2-QSA receipts are published yet.** DGX Spark GB10 (`2,200 MHz` SM clock cap, `stock: false`) receipts are from the pre-squash `sm_121a` development build; dedicated zero-flag `a2bd64049` re-qualification on GB10 and combined post-unification GPU re-runs on PRO 6000 / PRO 4500 are pending.

---

## 1. Architecture & Zero-Flag Defaults (`a2bd64049`)

DFly2-QSA (**Query-Sparse Attention** speculative drafter) reuses sparse upper-layer QSA context indices directly from the target model instead of allocating a persistent per-stream drafter KV cache (**`persistent_drafter_kv = 0 B`**).

All verified Blackwell fast-path optimizations are enabled **out of the box with zero tuning flags** (every knob remains environment-overridable):

- **Zero-flag defaults ON:** `TF_DFLY2_FITQ=auto`, `TF_DFLY2_VERIFY_GRAPH=1`, `TF_DFLY2_GQA_SPLIT=1`, `TF_DFLY2_HC_GUQ_FUSED=1`, `TF_DFLY2_DRAFT_GRAPH=auto`, `TF_DFLY2_SCREEN_ROWS=98304`, `TF_DFLY2_EXTRA_HIGH_IDS=1`, and `TF_DFLY2_ADAPTIVE=1`.
- **Zero-thrash SM-aware Markov `RegimePolicy`:** A zero-host-sync `Concurrency × Context × Online tau_ema × SM count` policy passes per-round `(cum_clip, max_k, surv_alpha)` plus per-stream `extra_rows[<=64]` inside the single pinned `DraftMeta` H2D upload into `df2q_hc_add3_conf_cond` and `df2q_int4_screen_final`, achieving a single draft-graph capture on `c=1` (`dg_cap = 1`) and `verify_eagers_bypass = 0` across `c=1/4/8/16`:
  - **Markov correlated-survival lift:** replaces naive independent prefix product `S_j = prod(p_i)` with `p_cond_j = p_j + alpha * (1 - p_j) * p_{j-1}` (`surv_alpha_c1 = 0.40`, `surv_alpha_batch = 0.15`, `rc_c1_lo = 0.078`, `k_c1_lo = 7`), cutting empirical survival bias `2.5×` (`0.0590 -> 0.0234`) with 2 FP32 FMAs, `0` extra VRAM, `0` extra host syncs, and `0/0 B` spills.
  - **SM-aware mid-SM dispatch:** narrow/mid-SM GPUs (`0 < sms <= 96`, e.g. 82-SM RTX PRO 4500 / 48-SM GB10) default to `k_c8 = 3, k_c16 = 3, hc_fork_on = false`; wide-SM GPUs (`> 96` SMs, e.g. 188-SM RTX PRO 6000) keep `k_c8 = 4, k_c16 = 4, hc_fork_on = true`. `s1AsyncDefaultForSms(sms, gqa_mma)` unifies onto Tensor-Core `s1` MMA whenever `gqa_mma` is enabled (`2.38×` faster live at `c=8`, `2.0×` at `c=1` on PRO 4500).
- **Blackwell kernels (`0/0 B` register spills, `sm_120a` + `sm_121a` portable):**
  - **Deterministic per-warp Top-96 + per-stream high-ID exact rescore (`df2q_int4_screen_final`, 40 regs, 9,472 B SMEM, 100% occ):** replaces the scale-sensitive threshold + `atomicAdd` shortlist with exact per-warp Top-6 (`16 × 6 = 96` candidates, zero atomics) plus up to `64` per-stream exact-rescore high-vocab IDs (`>= 98304`, seeded with 8 Qwen4 special tokens `248044..248069` + active prompt/verified high-vocab BPE IDs), keeping the `98304`-row 2-bit screen L2-resident (`62.9 MiB`) while eliminating the high-ID truncation cliff on `29K_doc_ret_on` (`+0.876 tau`, `+16.09% tok/s`).
  - **256-thread 2-tile union-SMEM streaming B4/B8 2-bit screen (`df2q_int4_screen_score_{b4,b8}_{cs,l2}`, 57–59 regs, 10/20 KiB SMEM, 66.67% occ):** cuts registers `128 -> 57–59`, doubles occupancy `33.3% -> 66.67%`, and speeds up standalone B8 screening `+25.0%` cold-L2 / `+25.6%` warm-L2 (`9/9` bitwise identical), while keeping `B=16` on 128t single-pass L1-broadcast for wide-SM `c=16`. Target `lm_head` is never replaced (`KL = 0.0`).
  - Tensor Core `m16n8k16` split-K GQA (`df2q_gqa_split_{kv8,bf16}_mma` for `s_q = 8` and `s1_mma` for `s_q = 1`) with SM-aware split sizing.
  - CUDA-graphed `B >= 1` shared verify (`verify_dfly2_shared`) via device-staged `df2q_capture_qsa_indices_lanes` + batched `rollbackMany()` and `df2q_commit_rows_batch`, eliminating `B > 1` eager verify bypasses (`0` bypasses, `0` fallbacks).
  - Async rollback–draft stream overlap, single-weight-pass MoE `gx_warp16` for `cnt in 9..16` (`sm >= 1200`), and `sm_120` 32-split zero-atomic HC readout (`fn_hc_w8192_dn8_s32` for `sms > 64`).

---

## 2. Build & Zero-Flag Usage

```sh
# 1. Clone and build pinned TensorFold dfly2-qsa (Zig 0.17.0 + CUDA 13.x)
git clone -b dfly2-qsa https://github.com/aktor-lab/TensorFold.git
cd TensorFold && git checkout a2bd640492ab3e57eebd0aa81568cee3bd5f1802
zig build native -Dsm=120 -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=fast   # use -Dsm=121 for DGX Spark GB10

# 2. Download pinned public target & DFly2-QSA drafter packs
hf download aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw --revision f7e5182ba370 --local-dir ./weights/Qwen4-35B-A3B-FITQ-4.00bpw
hf download aktor-lab/DFly2-QSA-Qwen4-35B-A3B-FITQ-6bpw --revision 57bcf305b116 --local-dir ./weights/DFly2-QSA-Qwen4-35B-A3B-FITQ-6bpw

# 3. Serve with ZERO tuning flags (auto FITQ detection, SM-aware adaptive RegimePolicy, 0 B persistent drafter KV, KL=0.0)
./out/native/bin/tensorfold-native serve ./weights/Qwen4-35B-A3B-FITQ-4.00bpw \
  --backend cuda \
  --drafter ./weights/DFly2-QSA-Qwen4-35B-A3B-FITQ-6bpw \
  --kv-cache fp8 \
  --parallel 16
```

*(Optional draft-only W4A16 screen head: pass `TF_DFLY2_INT4_HEAD=/abs/path/to/head.bin` and `TF_DFLY2_INT4_HEAD_SHA256=<sha256>` to enable the 2-bit exact-rescoring draft LM head screen used in the matched receipts below; the target `lm_head` is never replaced and committed target logits remain bit-exact `KL = 0.0`.)*

---

## 3. Hardware, Clock, Power & Measurement-Build Disclosures

| GPU | Architecture | SMs / L2 / Memory | Power / Clock Disclosure | Verified Source Build Measured |
|---|---|---|---|---|
| **RTX PRO 6000 Blackwell 96 GB** | `sm_120a` | 188 SMs · 128 MiB L2 · 96 GB GDDR7 | **Stock `600.00 W / 3,090 MHz`** (`stock: true`) | **(1) PRO 6000 Top-96 + Markov survival build** (12-wl ABBA vs `471e27c1b`-eq, §4.1); **(2) `471e27c1b`-eq matched Plain/DFlash2/DFly2 build** (§4.2–4.4) |
| **RTX PRO 4500 Blackwell 32 GB** | `sm_120a` | 82 SMs · 64 MiB L2 · 32 GB GDDR7 | **Stock `200.00 W / 3,090 MHz`** (`stock: true`, `~2.8–3.1 GiB` Wayland GUI overhead) | **PRO 4500 256t B4/B8 screen + SM-aware mid-SM build** (matched Plain/DFlash2/DFly2 scoreboard + 6-wl ABBA vs `471e27c1b`-eq, §5) |
| **DGX Spark GB10 128 GB UMA** | `sm_121a` | 48 SMs · 24 MiB L2 · 128 GB LPDDR5X | **`2,200 MHz` SM clock cap** (`nvidia-smi -lgc`, `stock: false`) | Pre-squash `sm_121a` development build (cross-GPU context, §6; zero-flag `a2bd64049` re-run pending) |
| **RTX 5090 32 GB** | `sm_120` | — | — | **No DFly2-QSA receipts published yet** |

---

## 4. RTX PRO 6000 96 GB Receipts (Stock `600 W / 3,090 MHz`, Zero-Flag)

### 4.1 Top-96 + High-ID Screen & Markov Correlated-Survival `cum_clip` — 12-Workload Rotated Palindromic ABBA (`A1 -> B1 -> B2 -> A2`)

> **Build scope:** Measured on the **PRO 6000 Top-96 + Markov correlated-survival source build** (unified into `a2bd64049`) vs the `471e27c1b`-equivalent zero-flag baseline (`A = 471e27c1b-eq` vs `B = Top-96 + Markov`, zero tuning flags on both arms, `--prompt-cache-gib 0`, timers OFF, greedy `T=0`, optional W4A16 screen head enabled). `128/128` bit-exact BF16 target logits (`KL = 0.0`, `sha=508fc473df5b`), `12/12` greedy token SHA parity, `vg.byp = 0`, `vg.fb = 0`, `dg.cap = 1` on every `c=1` cell (`dg.cap = c` on `c=4/8/16`).

| Workload | `A` (`471e27c1b`-eq) Mean (`A1, A2`) `tok/s` | `B` (Top-96 + Markov) Mean (`B1, B2`) `tok/s` | Delta `tok/s` | `A` Drift | Bracket | `tau` (`A -> B`, Delta) | `ms/rnd` (`A -> B`) | Greedy SHA |
|---|---:|---:|---:|---:|:---:|:---:|:---:|:---:|
| `pub_c1_prose` | `343.42` (`343.2, 343.6`) | **`343.52`** (`344.7, 342.4`) | `+0.03%` | `0.13%` | overlap | `2.116 -> 2.188` (`+0.072`) | `6.15 -> 6.34` | PASS |
| `pub_c1_code` | `382.98` (`383.4, 382.5`) | **`383.75`** (`384.9, 382.6`) | `+0.20%` | `0.25%` | overlap | `2.415 -> 2.535` (`+0.120`) | `6.28 -> 6.56` | PASS |
| `pub_c1_conv` | `311.75` (`311.9, 311.6`) | **`313.35`** (`313.2, 313.4`) | **`+0.51%`** | `0.13%` | **`[above]`** | `1.778 -> 1.829` (`+0.051`) | `5.68 -> 5.81` | PASS |
| `pub_c1_structured` | `380.73` (`381.4, 380.0`) | **`382.12`** (`382.6, 381.6`) | **`+0.37%`** | `0.38%` | **`[above]`** | `2.485 -> 2.586` (`+0.101`) | `6.49 -> 6.73` | PASS |
| `8K_prose` (`c=1`) | `364.73` (`365.8, 363.6`) | **`367.25`** (`367.1, 367.4`) | **`+0.69%`** | `0.59%` | **`[above]`** | `2.415 -> 2.510` (`+0.095`) | `6.55 -> 6.78` | PASS |
| `8K_code` (`c=1`) | `278.40` (`278.8, 278.0`) | `276.12` (`276.1, 276.1`) | `-0.82%` | `0.29%` | `[below]` | `1.730 -> 1.753` (`+0.023`) | `6.16 -> 6.30` | PASS |
| `14K_code_ret_on` (`c=1`) | `706.72` (`708.9, 704.5`) | `693.88` (`692.8, 695.0`) | `-1.82%` | `0.62%` | `[below]` | `5.224 -> 5.333` (`+0.109`) | `7.35 -> 7.67` | PASS |
| **`29K_doc_ret_on` (`c=1`)** | `589.58` (`585.5, 593.6`) | **`684.42`** (`682.6, 686.2`) | **`+16.09%`** | `1.37%` | **`[above]`** | `4.571 -> 5.447` (**`+0.876`**) | `7.79 -> 7.96` | PASS |
| **`128K_prose` (`c=1`)** | `359.45` (`359.5, 359.4`) | **`389.18`** (`388.8, 389.6`) | **`+8.27%`** | `0.03%` | **`[above]`** | `2.462 -> 2.723` (**`+0.261`**) | `6.80 -> 6.95` | PASS |
| `c=4` (`8K` mixed `dec_agg`) | `561.30` (`563.3, 559.3`) | `554.15` (`560.7, 547.6`) | `-1.27%` | `0.71%` | overlap | — | — | PASS |
| **`c=8` (`8K` mixed `dec_agg`)** | `789.35` (`781.5, 797.2`) | **`806.30`** (`811.7, 800.9`) | **`+2.15%`** | `1.99%` | **`[above]`** | — | — | PASS |
| **`c=16` (`8K` mixed `dec_agg`)** | `997.90` (`989.0, 1,006.8`) | **`1,000.05`** (`984.6, 1,015.5`) | **`+0.22%`** | `1.78%` | overlap | — | — | PASS |
| **GEOMEAN (12 workloads)** | **`466.04`** | **`475.08`** | **`+1.94%`** | — | — | **9/9 `c=1` `tau` up: `2.800 -> 2.989` (`+0.190`)** | — | **12/12 PASS** |

### 4.2 Matched Plain vs DFlash2 vs DFly2-QSA Baseline (`471e27c1b`-Equivalent Build)

> **Build scope:** All cells in §4.2–4.4 were measured on the exact same `471e27c1b`-equivalent `sm_120` ReleaseFast binary (`--prompt-cache-gib 0`, timers OFF, `1` warmup + `3` timed median, greedy `T=0`, zero tuning flags on DFly2-QSA; optional W4A16 draft screen head enabled).

| Workload | Plain (`tok/s`) | Matched DFlash2 (`tok/s` / `ms/rnd` / `tau`) | DFly2-QSA Zero-Flag (`tok/s` / `ms/rnd` / `tau`) | DFly2 vs Plain | DFly2 vs DFlash2 (`ms/rnd` delta) | Greedy SHA Parity | `byp` / `dg_cap` |
|---|---:|---:|---:|---:|---:|:---:|:---:|
| `8K_prose` (`c=1`) | `236.4` | `428.5` (`6.727` / `2.91`) | **`370.5`** (`6.472` / `2.42`) | `1.57×` | `-13.5%` (`-3.8%` ms/rnd) | `508fc473df5b` (PASS) | `0` / `1` |
| `8K_code` (`c=1`) | `236.3` | `333.0` (`6.569` / `2.21`) | **`277.8`** (`6.176` / `1.73`) | `1.18×` | `-16.6%` (`-6.0%` ms/rnd) | `5d3316ec1bd2` (PASS) | `0` / `1` |
| `128K_prose` (`c=1`, `0 B` draft KV) | `226.1` | `397.1` (`7.273` / `2.91`) | **`362.4`** (`6.731` / `2.46`) | **`1.60×`** | `-8.7%` (**`-7.5%` ms/rnd**) | `bf49b35dcac3` (PASS) | `0` / `1` |
| `14K_code_ret_on` (`c=1`) | `235.9` | `804.9` (`7.925` / `6.40`) | **`715.5`** (`7.265` / `5.22`) | `3.03×` | `-11.1%` (`-8.3%` ms/rnd) | `16ba82181e42` (PASS) | `0` / `1` |
| `29K_doc_ret_on` (`c=1`) | `233.6` | `589.2` (`7.732` / `4.57`) | **`613.2`** (`7.429` / `4.57`) | **`2.62×`** | **`+4.1%` WIN** (`-3.9%` ms/rnd) | `b8e85a1280e0` (PASS) | `0` / `1` |

### 4.3 High-Concurrency `8K` Mixed Matrix (`471e27c1b`-Equivalent Build, Decode Aggregate `tok/s`)

| Concurrency | Plain (`dec_agg`) | Matched DFlash2 (`dec_agg`) | DFly2-QSA Zero-Flag (`dec_agg`, waves) | DFly2 `wall_agg` | DFly2 vs Plain | DFly2 vs DFlash2 | Greedy SHA Parity | `byp` / `dg_cap` |
|---|---:|---:|---|---:|---:|---:|:---:|:---:|
| `c=4` | `473.3` | `570.7` | **`558.7`** (`[561.6, 549.0, 558.7]`) | `267.2` | `+18.0%` | `-2.1%` | 4/4 PASS | `0` / `4` |
| `c=8` | `655.2` | `791.3` | **`788.2`** (`[788.2, 762.2, 797.7]`) | `300.5` | **`+20.3%`** | `-0.4%` | 8/8 PASS | `0` / `8` |
| `c=16` | `877.8` | `853.5` | **`986.7`** (`[985.5, 986.7, 999.0]`) | `312.2` | **`+12.4%`** | **`+15.6%` WIN** | 16/16 PASS | `0` / `16` |

### 4.4 Public Qualify Suite (`471e27c1b`-Equivalent Build, `~900–930` Prompt Tokens, `max_tokens=256`, `--no-thinking`)

| Cell | Plain (`tok/s`) | Matched DFlash2 (`tok/s` / `ms/rnd` / `tau`) | DFly2-QSA Zero-Flag (`tok/s` / `ms/rnd` / `tau`) | DFly2 vs Plain | DFly2 vs DFlash2 (`ms/rnd` delta) | Greedy SHA Parity |
|---|---:|---:|---:|---:|---:|:---:|
| `c=1 prose` | `243.9` | `450.2` (`6.581` / `2.98`) | **`358.7`** (`5.925` / `2.13`) | `1.47×` | `-20.3%` (`-10.0%` ms/rnd) | `8698c11b9a72` (PASS) |
| `c=1 code` | `243.5` | `514.9` (`6.600` / `3.41`) | **`388.5`** (`6.189` / `2.42`) | `1.60×` | `-24.5%` (`-6.2%` ms/rnd) | `5ca397fa9766` (PASS) |
| `c=1 conv` | `243.8` | `397.4` (`6.485` / `2.59`) | **`311.6`** (`5.681` / `1.78`) | `1.28×` | `-21.6%` (`-12.4%` ms/rnd) | `cca3ea26f832` (PASS) |
| `c=1 structured` | `243.8` | `451.8` (`6.483` / `2.94`) | **`382.5`** (`6.476` / `2.48`) | `1.57×` | `-15.3%` (`-0.1%` ms/rnd) | `e3f3b5e2ff09` (PASS) |
| `c=8 prose` | `1,224.2` | `1,482.1` | **`1,304.3`** (`[1301.9, 1306.2, 1304.3]`, wall `1,086.2`) | `+6.5%` | `-12.0%` | 8/8 PASS |
| `c=8 code` | `1,220.5` | `1,748.0` | **`1,440.2`** (`[1430.2, 1440.2, 1446.7]`, wall `1,182.3`) | `+18.0%` | `-17.6%` | 8/8 PASS |
| `c=8 conv` | `1,236.8` | `1,471.7` | **`1,227.7`** (`[1228.6, 1227.7, 1226.4]`, wall `1,036.8`) | `-0.7%` | `-16.6%` | 8/8 PASS |

*Note: Zero-flag DFly2-QSA is faster per round (`ms/rnd`) than matched DFlash2 on **9/9 `c=1` cells** (`-0.1%` to `-12.4%`). Short-context `tok/s` trails DFlash2 solely because of drafter acceptance length `tau`, while DFly2-QSA pulls ahead when concurrency rises (`c=16` `+15.6%`) or retrieval extends beyond DFlash2's 2,048-token sliding window (`29K` `+4.1%` on `471e27c1b`-eq, lifted further to `684.42 tok/s` / `+16.09%` ABBA on the Top-96 + Markov build in §4.1).*

---

## 5. RTX PRO 4500 32 GB Receipts (Stock `200 W / 3,090 MHz`, Zero-Flag, Active Workstation GUI)

> **Build scope:** Measured on the **PRO 4500 256t 2-tile B4/B8 screen + SM-aware mid-SM source build** (unified into `a2bd64049`, `0 < sms <= 96` defaults `k_c8=3, k_c16=3, hc_fork_on=false`, `s1_async = !gqa_mma`), stock `200.00 W` TDP, active Wayland GUI (`~2.8–3.1 GiB` VRAM overhead), `--prompt-cache-gib 0`, timers OFF, `1` warmup + `3` timed median, zero tuning env flags passed to DFly2-QSA (optional W4A16 screen head enabled). `128/128` bit-exact BF16 target logits (`KL = 0.0`, `sha=508fc473df5b`), `10/10` matched scoreboard + `24/24` ABBA greedy token SHA parity, `verify_eagers_bypass = 0`, `verify_fallbacks = 0`.

### 5.1 Same-Session Palindromic ABBA (`A1 -> B1 -> B2 -> A2`, `471e27c1b`-eq vs 256t B4/B8 + Mid-SM Build, Zero Flags)

| Workload | `A` (`471e27c1b`-eq) Mean (`A1, A2`) | `B` (256t B4/B8 + Mid-SM) Mean (`B1, B2`) | Delta (`B vs A`) | `A` Drift | Bracket | Notes |
|---|---:|---:|---:|---:|:---:|---|
| **`c=8` (`8K` mixed `dec_agg`)** | `408.30` (`417.5, 399.1`) | **`424.05`** (`426.2, 421.9`) | **`+3.86%`** (`+15.75`) | `4.51%` | **`[above]`** | Peak wave **`431.3 tok/s`**; wall **`144.80 -> 148.10` (`+2.28%`, `[above]`)** |
| **`8K_code` (`c=1`)** | `201.30` (`202.2, 200.4`) | **`203.25`** (`203.7, 202.8`) | **`+0.97%`** (`+1.95`) | `0.89%` | **`[above]`** | Both `B` legs beat both `A` legs (`8.432–8.459 ms/rnd`) |
| `29K_doc_ret_on` (`c=1`) | `422.95` (`434.3, 411.6`) | **`428.00`** (`431.6, 424.4`) | `+1.19%` (`+5.05`) | `5.37%` | `[overlap]` | Tighter variance on `B`; `tau = 4.571` exact |
| `c=4` (`8K` mixed `dec_agg`) | `319.80` (`324.2, 315.4`) | **`320.05`** (`327.1, 313.0`) | `+0.08%` | `2.75%` | `[overlap]` | Peak wave `340.1` vs `335.6`; wall `132.60 -> 133.75` (`+0.87%`) |
| `8K_prose` (`c=1`) | `267.70` (`266.9, 268.5`) | `264.20` (`270.0, 258.4`) | `-1.31%` | `0.60%` | `[overlap]` | `B1 = 270.00` beat both `A` legs; brief Wayland GUI dip on `B2` |
| `128K_prose` (`c=1`) | `262.90` (`263.5, 262.3`) | `257.35` (`259.9, 254.8`) | `-2.11%` | `0.46%` | `[below]` | Active Wayland GUI variance (`B1` req2 peaked `268.5` vs `A1 266.2`) |

### 5.2 Matched Same-Build Scoreboard (Plain vs Matched DFlash2 vs Zero-Flag DFly2-QSA, Stock `200 W`)

| Workload | Plain (`tok/s` / `vram`) | Matched DFlash2 (`tok/s` / `ms/rnd` / `tau` / `vram`) | **DFly2-QSA Zero-Flag (`tok/s` / `ms/rnd` / `tau` / `vram`)** | vs Plain | vs DFlash2 (`ms/rnd`, VRAM) | Greedy SHA Parity |
|---|---:|---|---|---:|---:|:---:|
| `8K_prose` (`c=1`) | `160.0` (`26,682 MiB`) | `303.3` (`9.523` / `2.91` / `28,033 MiB`) | **`256.4`** (`9.340` / `2.42` / `27,553 MiB`) | `1.60×` | `-15.5%` (`-1.9%` ms/rnd, `-480 MiB`) | PASS |
| `8K_code` (`c=1`) | `160.4` (`26,682 MiB`) | `241.5` (`9.069` / `2.21` / `28,033 MiB`) | **`194.2`** (`8.838` / `1.73` / `27,553 MiB`) | `1.21×` | `-19.6%` (`-2.5%` ms/rnd, `-480 MiB`) | PASS |
| `128K_prose` (`c=1`, `0` offload) | `156.9` (`28,968 MiB`) | `284.6` (`10.136` / `2.91` / `29,962 MiB`) | **`255.5`** (`9.745` / `2.51` / `29,638 MiB`) | `1.63×` | `-10.2%` (`-3.9%` ms/rnd, `-324 MiB`) | PASS |
| **`29K_doc_ret_on` (`c=1`)** | `157.9` (`28,968 MiB`) | `421.5` (`10.804` / `4.57` / `29,962 MiB`) | **`430.3`** (`10.589` / `4.57` / `29,638 MiB`) | **`2.73×`** | **`+2.1%` WIN** (`-2.0%` ms/rnd, `-324 MiB`) | PASS |
| `pub c=1 prose` | `173.5` (`27,072 MiB`) | `315.6` (`9.395` / `2.98` / `28,077 MiB`) | **`258.1`** (`8.098` / `2.10` / `27,646 MiB`) | `1.49×` | `-18.2%` (`-13.8%` ms/rnd, `-431 MiB`) | PASS |
| `pub c=1 code` | `169.3` (`27,072 MiB`) | `360.6` (`9.427` / `3.41` / `28,077 MiB`) | **`274.3`** (`8.611` / `2.37` / `27,646 MiB`) | `1.62×` | `-23.9%` (`-8.7%` ms/rnd, `-431 MiB`) | PASS |
| `pub c=1 conv` | `169.6` (`27,072 MiB`) | `279.3` (`9.222` / `2.59` / `28,077 MiB`) | **`231.2`** (`7.768` / `1.80` / `27,646 MiB`) | `1.36×` | `-17.2%` (`-15.8%` ms/rnd, `-431 MiB`) | PASS |
| `pub c=1 structured` | `173.6` (`27,072 MiB`) | `317.2` (`9.241` / `2.94` / `28,077 MiB`) | **`272.6`** (`9.078` / `2.49` / `27,646 MiB`) | `1.57×` | `-14.1%` (`-1.8%` ms/rnd, `-431 MiB`) | PASS |

### 5.3 Concurrent `8K` Mixed Serving (`c=4` & `c=8`, 32 GB Workstation Hero Result)

| Concurrency | Mode | `dec_agg` (`tok/s`, waves) | `wall_agg` (`tok/s`) | Resident Model / Stream KV | Peak VRAM (`nvidia-smi`) | Expert Offload | `byp` / `dg_cap` | Greedy SHA |
|---|---|---|---:|---|---:|:---:|:---:|:---:|
| **`c=4`** | Plain FITQ | `294.7` (`[282.6, 296.0, 294.7]`) | `136.6` | `22.41 GiB`, `4×0.28 GiB` | `27,529 MiB` | `0` | — | 4/4 PASS |
| **`c=4`** | Matched DFlash2 | `317.9` (`[317.9, 332.3, 310.9]`) | `135.5` | `23.31 GiB`, `4×0.43 GiB` (`33.7 MiB/s` dKV) | `29,116 MiB` | `0` | — | 4/4 PASS |
| **`c=4`** | **DFly2-QSA Zero-Flag** | **`311.5`** (`[327.7, 304.0, 311.5]`) | `135.3` | `23.10 GiB`, `4×0.39 GiB` (**`0 B` dKV**) | **`28,622 MiB`** (`-494 MiB`) | **`0`** | `0` / `4` | 4/4 PASS |
| **`c=8`** | Plain FITQ | `384.9` (`[384.9, 387.6, 384.9]`) | `148.6` | `22.41 GiB`, `8×0.28 GiB` | `28,078 MiB` | `0` | — | 8/8 PASS |
| **`c=8`** | Matched DFlash2 | `376.0` (`[376.0, 376.7, 375.8]`) | `142.0` | **`20.80 GiB` (OFFLOADED!)**, `8×0.43 GiB` | `27,890 MiB`† | **`2.51 GiB` evicted** | — | 8/8 PASS |
| **`c=8`** | **DFly2-QSA Zero-Flag** | **`405.8`** (`[403.6, 409.4, 405.8]`) | **`144.0`** | **`23.10 GiB` (100% resident)**, `8×0.39 GiB` (**`0 B` dKV**) | **`29,812 MiB`** (`<30 GiB`) | **`0`** | `0` / `8` | 8/8 PASS |

*†At `c=8` under `~2.8 GiB` Wayland GUI overhead, matched DFlash2's `23.31 GiB` model + `8 × 0.43 GiB` per-stream caches + `1.0 GiB` reserve exceeded free 32 GB VRAM, forcing TensorFold to offload `2.51 GiB` of target experts (`23.31 -> 20.80 GiB`), shrink prompt pass width `8192 -> 4096`, and throttle speculation (`376.0 tok/s`). DFly2-QSA's `0 B` persistent drafter KV stayed 100% resident (`0` expert offload, `<30 GiB` total) and hit `405.8 tok/s` (`+7.9%` vs DFlash2, `+5.4%` vs Plain; `424.05 tok/s` ABBA / `431.3` peak wave in §5.1).*

---

## 6. Cross-GPU Context — DGX Spark GB10 128 GB UMA (`sm_121a`, `2,200 MHz` Cap — `stock: false`)

> **Build scope:** Measured on the pre-squash `sm_121a` development build (using explicit `98k_k4`/`98k_k5` settings prior to the unified zero-flag defaults in `471e27c1b` / `a2bd64049`). Dedicated zero-flag `a2bd64049` re-qualification on GB10 is pending. Timers OFF, `1` warm + `3` timed median, Grace Cluster-1 X925 pinned (`taskset -c 15-19`), `128/128` bit-exact `KL = 0.0`, `verify_eagers_bypass = 0`.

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

## 7. Verification Gates Summary

| Gate | Status | Evidence |
|---|:---:|---|
| **Bit-exact committed BF16 target logits (`KL = 0.0`)** | **PASS** | `128/128` exact rows (`plain_sha = cand_sha = 508fc473df5b`) on PRO 6000 (both baseline and Top-96 + Markov builds), PRO 4500 (256t B4/B8 + mid-SM build), and DGX Spark GB10 |
| **Greedy token SHA parity across workloads** | **PASS** | `15/15` PRO 6000 baseline + `12/12` PRO 6000 ABBA + `10/10` PRO 4500 matched + `24/24` PRO 4500 ABBA exact match across Plain / DFlash2 / DFly2-QSA |
| **Verify graph coverage (`B >= 1`)** | **PASS** | `verify_eagers_bypass = 0`, `verify_fallbacks = 0` across `c=1/4/8/16`; `dg_cap = 1` on `c=1` (`dg_cap = c` on `c=4/8/16`) |
| **Zig CPU host test suites (`a2bd64049`)** | **PASS** | `zig build test-dfly2-t6-graph-host test-dfly2-hc-fusion-host` (`32/32` pass); `zig build test-fitq` (`123/129` pass, `6` GPU-only skips); `zig build test-flashnext-fitq-host` (`71/72` pass, `1` skip) |
| **Static kernel check (`a2bd64049`, `sm_120a -> sm_121a`)** | **PASS** | All 6 modified kernels (`df2q_hc_add3_conf_cond`, `df2q_int4_screen_final`, `df2q_int4_screen_score_{b4,b8}_{cs,l2}`): `GO_TO_GPU`, **`0/0 B` spills**, `VERIFIED_LITMUS_CLEAN`, `sm_121a` `portable: true` |
