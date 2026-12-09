# TensorFold `79c3dcb57` Combined Release Stack — Dual-Arch Build, `sm_120` / `sm_121` Qualification, Opt-In Tier-2 B2 GDN `fp8_scaled` & 32 GB Host-RAM Floor Audit

- **Equal collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)
- **Date:** 2026-12-09
- **Active Engine Pin:** `aktor-lab/TensorFold` `qwen4-fitq` @ `79c3dcb57a4f1db4420d2a07064074e9aa671ddf` (6 commits atop previous pin `cabb6ad1ec66ba842115a54a1b49deb089934205`)
- **Verdict:** **`PASS`** — Dual-arch builds (`sm_120a` & `sm_121a`) compile with `0` new `ptxas` spills and `0 B` stack; `sm_121` offload refusal gate passes `48/48`; host unit tests pass 100%; stock RTX PRO 4500 Blackwell 32 GB (`200.0 W / 3,090 MHz`) passes all gates (`640/640` default `KL=0.0`, **`+11.14%` 4K** & **`+8.95%` 16K** prefill ABBA, non-regressing DFlash2 `c=1` & `c=8` soak `32/32` OK, `16K` NIAH PASS, opt-in Tier-2 B2 GDN `fp8_scaled + FP32_MASK=32767` PASS, Phase 1 Cold-Expert Offload + DFlash2 `320/320` exact `KL=0.0` with `-6,959 MiB` VRAM saved, `--vision` HTTP 200 in `0.753 s`); and DGX Spark GB10 `sm_121` (`2,200 MHz` GPU clock limit `nvidia-smi -lgc 0,2200`, `stock: false`) passes `640/640` exact `KL=0.0`, **`+4.39%` 4K** / **`+4.28%` 16K** prefill ABBA, non-regressing DFlash2 decode, `16K` NIAH PASS, and `16/16` `c=8` soak OK.

---

## 1. Combined 6-Commit Stack (`cabb6ad1e..79c3dcb57`)

1. `fb1995716` — `fn_attn_fused8` double-buffered FP8 K/V `cp.async` + overlapped MMA softmax prefill kernels (`sm_120a` & `sm_121a`, exact `KL=0.0`, `0` spills / `0 B` stack).
2. `45a2d1437` — Opt-in Tier-2 B2 GDN `TF_FLASHNEXT_GDN_STATE_DTYPE=fp8_scaled` + `TF_FLASHNEXT_GDN_STATE_FP32_MASK=32767` (strictly OFF by default; default `fp32` remains 100% bit-exact; coexists cleanly with `fp16_scaled`).
3. `d0c0d6726` — Phase 1 `sm_120` GPU<->CPU Cold-Expert Offload (pinned host bank, LRU + scratch slots, warm-pinning profile support, explicit `sm_121` refusal gate).
4. `703c4e8fa` — Host unit test step `test-fitq-offload-host` for Phase 1 offload.
5. `2da2456ef` — Silence expected refusal error logs under `builtin.is_test`.
6. `79c3dcb57` — Gate offload fast-path by `misses <= evictable + scratch` and sync `wave0` picks.

### Host Unit Tests (`x86_64` & `aarch64`)
- `test-fitq-offload-host`: **48/48 PASS** (both `x86_64` and `aarch64`; verifies `sm_121` offload refusal gate `error.FitqOffloadUnsupportedGpu`).
- `test-flashnext-vision-host`: **68/68 PASS**.
- `test-flashnext-fitq-host`: **69/70 PASS** (1 skipped).
- `test-qwen-vision-weights-host`: **18/18 PASS**.
- `test-flashnext-rank-lifetime-host`: **80/80 PASS**.
- `test-env-defaults-host`: **PASS**.

---

## 2. Dual-Arch Builds (`sm_120a` & `sm_121a`), `ptxas -v` & Asset Provenance

| Artifact | Arch / Build Config | Size (Bytes) | Verified SHA-256 |
|---|---|---:|---|
| Candidate binary (`79c3dcb57`, portable `x86_64_v3`) | `sm_120a` (`zig 0.17.0`, `nvcc 13.4.92`, `-Dtarget=x86_64-linux-gnu.2.39 -Dfixed-cpu=true -Dcpu=x86_64_v3 -Doptimize=safe -Dsm=120 -Dstrip=true`) | `107,696,392` | `b96ab46acdf18e166785810f69b894f68427972c22adee4bde46479ea005907d` |
| Baseline binary (`cabb6ad1e`, portable `x86_64_v3`) | `sm_120a` (identical flags & toolchain) | `106,676,744` | `1dd39f619f51281c118775f47570015f5dbef21aed1540e26e6f77de2e0dde43` |
| Candidate binary (`79c3dcb57`, ARM64 GB10) | `sm_121a` (`zig 0.17.0`, `nvcc 13.0.88`, `-Doptimize=safe -Dsm=121 -Dstrip=true`) | `103,564,800` | `b520f38a76911fe9c2c72f32bf9b2f3d240e53d349ca1bb3abb97e53666c519f` |
| Model pack (`Qwen4-35B-A3B-FITQ-4.00bpw`) | Canonical 4.00 bpw FITQ | `40,005,459,712` | `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a` |
| DFlash2 drafter (`FITQ 6.00 bpw`) | Canonical 6.00 bpw drafter | `455,691,840` | `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2` |
| Warm-pinning profile (`configs/profiles/qwen4exp-40x256.prof`) | `(layer, expert)` warm-pinning profile | `40,980` | `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a` |

- **`ptxas -v` Gate (`sm_120a` & `sm_121a`):** **0 new spills, 0 B stack** on every added/modified kernel (`fn_attn_fused8_g8_pipe`: `128 regs`, `0 B` stack, `0/0` spills; `fn_attn_fused8_g8_rows2`: `149 regs`, `0 B` stack, `0/0` spills; all `fn_gdn_*_fp8s*` kernels: `64–96 regs`, `0 B` stack, `0/0` spills on both architectures).

---

## 3. `sm_120` Qualification (Stock RTX PRO 4500 Blackwell 32 GB, `200.0 W / 3,090 MHz`)

Hardware: NVIDIA RTX PRO 4500 Blackwell (`32,623 MiB` GDDR7, `sm_120`, stock `200.0 W / 3,090 MHz`, `stock: true`, `TF_FLASHNEXT_PLE_HOLD=mapped`, `--backend cuda --prompt-cache-gib 0 --no-thinking --no-update-check`).

- **Default Exact Parity (`640/640` tokens, `KL = 0.0`):** `plain_c1` `4/4` (`320/320` tok), `df2_c1` `4/4` (`320/320` tok), cross-mode `4/4` exact vs previous pin `cabb6ad1e` (offload OFF, B2 `fp8_scaled` OFF by default).
- **Cold Paired ABBA Prefill (`A1 -> B1 -> B2 -> A2`, `--drafter off --context 24576 --parallel 1`, `max_tokens=1`):**
  - **4K Prefill Mean (`prose/code/conv/structured`):** `10,768.9` -> **`11,968.4 tok/s`** (**`+11.14%`**)
  - **16K Prefill Mean (`prose/code/conv/structured`):** `10,882.2` -> **`11,856.1 tok/s`** (**`+8.95%`**)
- **DFlash2 `c=1` Decode & `c=8` Soak:** Non-regressing `c=1` decode across `prose`, `code`, `conv`, `structured`; `c=8` soak **`32/32` OK (`0` errors)** (`696.32` vs `683.91` agg tok/s, `-1.78%` within noise).
- **16K Needle-in-a-Haystack (`79c3dcb57` + DFlash2, `--context 24576`):** `16,890` prompt tokens, TTFT `1,552.9 ms`, exact needle retrieved -> **PASS**.
- **Opt-In Tier-2 B2 GDN (`TF_FLASHNEXT_GDN_STATE_DTYPE=fp8_scaled TF_FLASHNEXT_GDN_STATE_FP32_MASK=32767`):** Strictly OFF by default; when enabled, served `plain_c1` (`320` tok, `0` errors) and `c=8` (**`8/8` OK**, `462.81` agg tok/s) -> **PASS**.
- **Phase 1 Cold-Expert Offload + DFlash2 (`TF_FITQ_EXPERT_OFFLOAD=1 TF_FITQ_EXPERT_LINES=128 TF_FITQ_EXPERT_PROFILE=configs/profiles/qwen4exp-40x256.prof`):**
  - **Greedy Parity vs Offload OFF:** **`4/4` exact (`320/320` tok, `KL = 0.0`)**.
  - **VRAM Reduction:** `28,036 MiB` -> **`21,077 MiB`** (**`-6,959 MiB` / `-6.80 GiB` saved**).
  - **Cache Telemetry:** `hit_rate=84.48%` (`90,450` hits / `16,619` misses, `wave_calls=12`, `dma=23.314 GiB`, `dma_ms=44.78`) -> **PASS**.
- **`--vision` Multimodal Smoke Check:** Booted `79c3dcb57` with `--vision --kv-cache fp8` + DFlash2 6.00 bpw (`29,500 MiB` VRAM); deterministic `384x256` PNG returned **HTTP 200 in `0.753 s`** with accurate description -> **PASS**.

---

## 4. `sm_121` Qualification (DGX Spark GB10, `2,200 MHz` GPU Clock Limit, `stock: false`)

Hardware: NVIDIA DGX Spark GB10 (`sm_121a`, 48 SMs, 121 GiB unified LPDDR5X). **Non-stock clock disclosure:** `2,200 MHz` GPU clock limit (`nvidia-smi -lgc 0,2200`, `stock: false`) active throughout (max SM `2,184 MHz`, max temp `57.0 °C`, `0` thermal slowdowns). Measured on `45a2d1437` (commits 1–2 of `79c3dcb57`; commits 3–6 are `sm_120`-only offload with `sm_121` refusal verified `48/48` PASS on ARM64).

- **Default Exact Parity (`640/640` tokens, `KL = 0.0`):** `plain_c1` `4/4` (`320/320`), `df2_c1` `4/4` (`320/320`), cross-mode `4/4` exact vs `cabb6ad1e`.
- **Cold ABBA Decode (DFlash2, `c=1`, 256 tok) & 4K/16K Prefill:**

| Workload | Base `cabb6ad1e` Mean | Cand `45a2d1437` Mean | Delta |
|---|---:|---:|---:|
| Prose decode (tok/s) | `85.07` | `85.51` | **`+0.52%`** |
| Code decode (tok/s) | `110.20` | `110.68` | **`+0.44%`** |
| Conv decode (tok/s) | `116.32` | `116.67` | **`+0.30%`** |
| Structured decode (tok/s) | `113.93` | `113.42` | `-0.45%` |
| **4K Prefill** (`4,129` tok, tok/s) | `4,966.07` | **`5,183.95`** | **`+4.39%`** |
| **16K Prefill** (`16,405` tok, tok/s) | `5,137.01` | **`5,356.93`** | **`+4.28%`** |

- **16K NIAH (`16,046` prompt tok):** **PASS** (exact needle retrieved, TTFT `3.1301 s`).
- **`c=8` Soak (`16` reqs × `128` tok = `2,048` tok):** **`16/16` OK (`0` errors)** (`290.28` / `328.00` agg tok/s).

---

## 5. Opt-In Tier-2 B2 GDN State Compression (`fp8_scaled` + `FP32_MASK=32767`)

> **Strictly Opt-In (Lossy Tier-2 B2):** Default serving remains 100% bit-exact `fp32` (`KL = 0.0`). Opting into `TF_FLASHNEXT_GDN_STATE_DTYPE=fp8_scaled TF_FLASHNEXT_GDN_STATE_FP32_MASK=32767` keeps layers `0..14` in exact `fp32` and quantizes layers `15..29` to per-32 FP32-scaled `fp8_scaled`, reducing 30-layer GDN state size by **`1.56×`** (`61,440 -> 39,360 KiB`, `-35.9%`).

- **Strict B2 KL Gate (`<= 0.020` nats, PPL ratio `<= 1.010` across all 4 workloads):**
  - **Canonical 16-stream slice (`1,024` rows):** **PASS (4/4)** — `prose 0.0191` (`1.0016` PPL), `code 0.0014`, `conv 0.0054`, `structured 0.0037`.
  - **Held-out 16-stream slice (`1,024` rows):** **PASS (4/4)** — `prose 0.0179` (`0.9998` PPL), `code 0.0019`, `conv 0.0064`, `structured 0.0024`.
- **High-Concurrency Cold ABBA (`c=32` & `c=64`, `--drafter off`, `max_tokens=96`):**
  - **RTX PRO 6000 Blackwell 96 GB (`sm_120`, stock `600.0 W / 3,090 MHz`):** `c=32` primary mean **`+6.17%`** stream (`2,704.4 -> 2,871.1 tok/s`, `+4.41%` E2E), `c=64` primary mean **`+9.09%`** stream (`3,556.4 -> 3,879.8 tok/s`, `+8.31%` E2E), `6/6` 32K retrieval PASS.
  - **DGX Spark GB10 (`sm_121`, `2,200 MHz` GPU clock limit `nvidia-smi -lgc 0,2200`, `stock: false`):** `c=32` primary mean **`+14.68%`** stream (`627.8 -> 720.0 tok/s`, `+12.97%` E2E), `c=64` primary mean **`+18.35%`** stream (`768.4 -> 909.4 tok/s`, `+16.22%` E2E), `6/6` 32K retrieval PASS.

---

## 6. 32 GB System-RAM Floor Analysis for Phase 1 Cold-Expert Offload

Code audit of `cuda_fitq_offload.zig`, `cuda/memory.zig`, and `cuda_ple_fitq.zig`:
- Phase 1 offload allocates a pinned host bank (`CU_MEMHOSTALLOC_PORTABLE`) backing **all 256 experts across all 40 layers** (`~12.24 GiB` non-pageable host RAM for FITQ 3.00 bpw).
- This pinned bank size is **invariant** to `--context` and `TF_FITQ_EXPERT_LINES`.
- Combined with OS/desktop (`~2–4 GiB`) and process/CUDA runtime (`~0.6–0.8 GiB`), **`32 GB` system RAM (`+ TF_FLASHNEXT_PLE_HOLD=mapped`)** is the minimum safe floor. On 16 GB system-RAM hosts, use `--preset rtx-16gb-no-offload` (16K all-on-card without offload). `tools/start.sh` enforces a `< 24 GiB` preflight guard whenever `TF_FITQ_EXPERT_OFFLOAD=1` is active.
