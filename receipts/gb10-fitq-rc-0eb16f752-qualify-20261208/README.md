# Consolidated Release-Gate Qualify — FITQ Head `0eb16f752` vs `ff17165dc` on DGX Spark GB10 (`sm_121a`)

**Equal collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**Date:** 2026-12-08
**Verdict: `KEEP` — Full GB10 `sm_121a` Release Qualify PASS** (`+5.82%` `plain_c1`, `+4.35%` `df2_c1`, `+1.47%` `df2_c8`, `+0.66%` `plain_c8`, `-11.75%` `4K` prefill TTFT / `+13.31%` throughput; `0/20` ABBA cells `below`, `0` `prose`/`conv` regressions, `20/20` ABBA cells bit-exact, `24/24` Stage 1 parity `KL = 0.0`, `4/4` retrieval `df2 == plain`, `48/48` `c=8` soak clean, `0` errors).

---

## 1. Executive Summary

- **Clock & Hardware Disclosure:** All DGX Spark GB10 (`sm_121a`, 48 SMs, 121 GiB unified LPDDR5X) runs used an explicit **`2,200 MHz` GPU clock limit** (`nvidia-smi -lgc 0,2200`, `stock: false`, `max_sm_mhz: 3003` — not stock clocks). All stages ran with pinned `4.00 bpw` (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`).
- **Kernel Changes (`ff17165dc..0eb16f752`):**
  1. `tf_fitq_rot`: 1-barrier 4-warp rotation + selective PDL decode/router overlap + 0-spill `u4v`/`tf_route_fused_decode_v2`.
  2. `tf_fitq_pre8_t4`: uniform MoE `pre8_w3` direct-sW 256t/occ2 + 0-conflict `STS.128` `sI4` + fused scatter (`static_assert` SMEM bounds, 0 spills).
  3. `fn_hc_writeback_moe`: fused vectorized `wbn_rows*_d2048` for `wide=8192` native BF16 HC prefill.
- **Stage 0 (`ptxas -v` Static Audit):** Across all 5 modified CUDA units (`fitq_rot.cu`, `fitq_pre.cu`, `route_rows.cu`, `flashnext_hc.cu`, `fitq_fuse.cu`; excluding 5 untouched pre-existing legacy `fitq_pre.cu` kernels `tf_fitq_pre4_mix_w3_out`, `tf_fitq_pre2_mix`, `tf_fitq_pre8_plain8_sums`, `tf_fitq_pre8_plain8`, `tf_fitq_pre2_plain8`): **`586` kernel entries checked, `0` spill stores, `0` spill loads, `0 B` stack frame**, `max_smem_bytes = 16,672 <= 101,376`, `0` violations.
- **Stage 1 Exact Greedy Parity (`4.00` bpw `4067a980…` + `DFlash2-FITQ-6.00bpw` `47406efe…`):**
  - **`24/24` requests (`640/640` tokens, `0` mismatches, `KL = 0.0`, `0` CUDA graph failures)**: `plain_c1` (`4 x 40 = 160` tok, `4/4`), `plain_c8` (`8 x 20 = 160` tok, `8/8`), `df2_c1` (`4 x 40 = 160` tok, `4/4`), `df2_c8` (`8 x 20 = 160` tok, `8/8`), and cross-mode `cand df2_c1 == base plain_c1` (`4/4`).
- **Stage 2 Cold Nonce-Seeded ABBA (`A1 -> B1 -> B2 -> A2`, `run_seed=f06552f83424cf9a`):** **`20/20` cells bit-exact (`KL = 0.0`), `0/20` cells `below`, `0` `prose`/`conv` regressions**:
  - **`plain_c1`:** `55.316 -> 58.533` stream (**`+5.82%`**, **`3/3` primary `above`, `0` `below`**) | `54.419 -> 57.526` E2E (**`+5.71%`**) — `prose 57.01 / code 59.66 / conv 58.93 / structured 61.07`
  - **`df2_c1`:** `104.039 -> 108.569` stream (**`+4.35%`**, **`3/3` primary `above`, `0` `below`**) | `100.469 -> 104.695` E2E (**`+4.21%`**) — `prose 93.09 / code 131.62 / conv 100.99 / structured 136.10`
  - **`df2_c8`:** `336.592 -> 341.547` stream (**`+1.47%`**, `1/3` primary `above`, `2` `overlap`, `0` `below`) | `316.095 -> 319.378` E2E (**`+1.04%`**) — `code 357.62`
  - **`plain_c8`:** `172.553 -> 173.685` stream (**`+0.66%`**, `1/3` primary `above`, `2` `overlap`, `0` `below`) | `170.762 -> 171.902` E2E (**`+0.67%`**)
  - **`prefill_4k` TTFT:** `969.08 -> 855.22 ms` (**`-11.75%` TTFT / `+13.31%` throughput**, **`3/3` primary + `1/1` info `above`, `0` `below`**, **`4/4` bit-exact**)
- **Stage 3 Retrieval & Stage 4 Concurrent Soak:**
  - **Factual Retrieval (`4` depths, ~2K prompt):** `df2 = 4/4`, `plain = 4/4`, `df2 == plain` bit-exact (`True`).
  - **Concurrent Soak (`c=8`, `6` waves = `48` requests, `7,168` tokens):** `48/48` non-empty (`32` DF2 @ `316.937` tok/s + `16` default MTP plain @ `159.577` tok/s), `0` errors, `0` CUDA failures.
- **Paired RTX PRO 6000 (`sm_120`) Arm:** Qualified on the exact same commit `0eb16f752215f218d00e99f0331338bca3db3573` (`receipts/rtxpro6000-fitq-rc-0eb16f752-qualify-20261208/README.md`).

---

## 2. Cold Nonce-Seeded ABBA (`0eb16f752` vs `ff17165dc`, `run_seed=f06552f83424cf9a`)

### 2.1 Decode Primary Mean Summary (`prose` / `code` / `conv`)

| Regime | Stream Base (`A`) | Stream Cand (`B`) | **Stream Δ** | E2E Base (`A`) | E2E Cand (`B`) | **E2E Δ** | Primary Brackets |
|---|---:|---:|---:|---:|---:|---:|---|
| **`plain_c1`** | `55.316` | **`58.533`** | **`+5.82%`** | `54.419` | **`57.526`** | **`+5.71%`** | **3/3 `above`, 0 `below`** |
| **`df2_c1`** | `104.039` | **`108.569`** | **`+4.35%`** | `100.469` | **`104.695`** | **`+4.21%`** | **3/3 `above`, 0 `below`** |
| **`df2_c8`** | `336.592` | **`341.547`** | **`+1.47%`** | `316.095` | **`319.378`** | **`+1.04%`** | **1/3 `above`, 2 `overlap`, 0 `below`** |
| **`plain_c8`** | `172.553` | **`173.685`** | **`+0.66%`** | `170.762` | **`171.902`** | **`+0.67%`** | **1/3 `above`, 2 `overlap`, 0 `below`** |

### 2.2 Per-Workload Decode Breakdown (`prose`, `code`, `conv`, `structured` Gated Separately — `16/16` Bit-Exact)

| Cell | Base `A1 / A2` Stream | Cand `B1 / B2` Stream | **Stream Δ** | Bracket | A Drift % | E2E Δ | Exact |
|---|---:|---:|---:|---|---:|---:|:---:|
| `plain_c1__prose` | `53.847 / 53.817` | `57.127 / 56.894` | **`+5.90%`** | `above` | `0.06%` | `+5.83%` | `True` |
| `plain_c1__code` | `56.667 / 56.525` | `59.719 / 59.594` | **`+5.41%`** | `above` | `0.25%` | `+5.35%` | `True` |
| `plain_c1__conv` | `55.580 / 55.458` | `59.127 / 58.736` | **`+6.15%`** | `above` | `0.22%` | `+5.96%` | `True` |
| `plain_c1__structured` *(info)* | `57.899 / 57.868` | `61.176 / 60.969` | **`+5.51%`** | `above` | `0.05%` | `+5.36%` | `True` |
| `df2_c1__prose` | `89.183 / 89.180` | `93.074 / 93.115` | **`+4.39%`** | `above` | `0.00%` | `+4.29%` | `True` |
| `df2_c1__code` | `125.536 / 126.404` | `132.578 / 130.666` | **`+4.49%`** | `above` | `0.69%` | `+4.28%` | `True` |
| `df2_c1__conv` | `97.208 / 96.724` | `101.167 / 100.814` | **`+4.15%`** | `above` | `0.50%` | `+4.04%` | `True` |
| `df2_c1__structured` *(info)* | `131.040 / 130.428` | `136.096 / 136.111` | **`+4.11%`** | `above` | `0.47%` | `+3.96%` | `True` |
| `df2_c8__prose` | `335.248 / 335.815` | `337.121 / 333.624` | `-0.05%` | `overlap` | `0.17%` | `-0.40%` | `True` |
| `df2_c8__code` | `357.248 / 341.617` | `362.679 / 352.558` | `+2.34%` | `overlap` | `4.47%` | `+1.16%` | `True` |
| `df2_c8__conv` | `322.842 / 326.783` | `335.259 / 328.042` | **`+2.11%`** | `above` | `1.21%` | `+2.39%` | `True` |
| `df2_c8__structured` *(info)* | `458.120 / 453.235` | `456.924 / 452.162` | `-0.25%` | `overlap` | `1.07%` | `-0.08%` | `True` |
| `plain_c8__prose` | `172.033 / 169.414` | `172.878 / 170.638` | `+0.61%` | `overlap` | `1.53%` | `+0.56%` | `True` |
| `plain_c8__code` | `178.523 / 179.137` | `180.292 / 179.843` | **`+0.69%`** | `above` | `0.34%` | `+0.66%` | `True` |
| `plain_c8__conv` | `168.883 / 167.325` | `168.472 / 169.986` | `+0.67%` | `overlap` | `0.93%` | `+0.79%` | `True` |
| `plain_c8__structured` *(info)* | `175.559 / 175.641` | `177.411 / 178.186` | **`+1.25%`** | `above` | `0.05%` | `+1.50%` | `True` |

### 2.3 Cold 4K Prefill TTFT ABBA (`--context 8192`)

| Cell | Prompt Tok | Base `A1 / A2` (ms) | Cand `B1 / B2` (ms) | **TTFT Δ** | **Speedup** | Bracket | Exact |
|---|---:|---:|---:|---:|---:|---|:---:|
| `prefill_4k__prose` | `3,010` | `734.87 / 731.39` | `651.51 / 649.60` | **`-11.26%`** | **`+12.69%`** | `above` | `True` |
| `prefill_4k__code` | `5,379` | `1,335.94 / 1,328.64` | `1,168.13 / 1,165.43` | **`-12.42%`** | **`+14.19%`** | `above` | `True` |
| `prefill_4k__conv` | `3,433` | `843.42 / 840.24` | `746.24 / 750.40` | **`-11.11%`** | **`+12.50%`** | `above` | `True` |
| `prefill_4k__structured` *(info)* | `3,566` | `875.99 / 879.12` | `771.50 / 765.91` | **`-12.40%`** | **`+14.16%`** | `above` | `True` |
| **Primary Mean (`prose`/`code`/`conv`)** | — | **`969.08`** | **`855.22`** | **`-11.75%`** | **`+13.31%`** | **3/3 `above`** | **`True`** |

---

## 3. Provenance & Verified Asset Identity

- **Target Hardware:** NVIDIA DGX Spark GB10 (`sm_121a`, 48 SMs, 121 GiB unified LPDDR5X) with a **`2,200 MHz` GPU clock limit** (`nvidia-smi -lgc 0,2200`, `max_sm_mhz: 3003`, `stock: false` — not stock clocks).
- **Baseline:** `aktor-lab/TensorFold` branch `qwen4-fitq` @ `ff17165dc2829e69693213fa4d0cb9b84dcba0fa`.
- **Candidate:** `aktor-lab/TensorFold` branch `qwen4-fitq` @ `0eb16f752215f218d00e99f0331338bca3db3573`.
- **Build Mode:** `-Doptimize=safe -Dsm=121` (`zig 0.17.0`, `nvcc` CUDA `13.0.88`, `aarch64`).

| Asset | Identity | Size (Bytes) | Verified SHA-256 |
|---|---|---:|---|
| Baseline commit | `aktor-lab/TensorFold` `qwen4-fitq` @ `ff17165dc2829e69693213fa4d0cb9b84dcba0fa` | — | — |
| Candidate commit | `aktor-lab/TensorFold` `qwen4-fitq` @ `0eb16f752215f218d00e99f0331338bca3db3573` | — | — |
| Baseline binary (`sm_121a`, ARM64) | `tf-ff17165dc` (`-Doptimize=safe -Dsm=121`, `nvcc 13.0.88`, `zig 0.17.0`) | `183,407,624` | `119cec60655bb56e942b4d593c27717aecaf64dc03cd4fc07492d403c175cf9d` |
| Candidate binary (`sm_121a`, ARM64) | `tensorfold-native` (`0eb16f752`, `-Doptimize=safe -Dsm=121`, matched toolchain) | `183,547,912` | `8e0c57a2e208a74435c666de4a58006537815df79f8be70ce1fc3e7dc92e3ffe` |
| Model pack (`FITQ 4.00 bpw`) | `Qwen4-35B-A3B-FITQ-4.00bpw/model.fitq` | `40,005,459,712` | `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a` |
| Pack profile config | `Qwen4-35B-A3B-FITQ-4.00bpw/config.json` | `3,831` | `14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba` |
| DFlash2 drafter (`FITQ 6.00 bpw`, pinned) | `Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw/drafter.fitq` | `455,691,840` | `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2` |
| Drafter config | `Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw/config.json` | `2,072` | `62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f` |

---

## 4. Clocks (`2,200 MHz` GB10 GPU Clock Limit Disclosed)

Identical pre-run and post-run (`nvidia-smi -lgc 0,2200`, `max_sm_mhz: 3003`, `stock: false` — not stock clocks):
```json
{
  "lock_units": [
    {
      "name": "gpu-clock-cap.service",
      "enabled": "enabled",
      "active": "active",
      "engaged": true,
      "nvidia_smi": "nvidia-smi -lgc 0,2200"
    },
    {
      "name": "spark-gpu-clock-limit.service",
      "enabled": "enabled",
      "active": "active",
      "engaged": true,
      "nvidia_smi": "nvidia-smi -lgc 0,2200"
    }
  ],
  "power_limit_w": null,
  "power_default_w": null,
  "max_sm_mhz": 3003,
  "stock": false
}
```
