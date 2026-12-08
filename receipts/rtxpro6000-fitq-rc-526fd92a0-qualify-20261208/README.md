# Release-Gate Qualify — FITQ `526fd92a0` (`sm_120` BF16 GDN Prefill) vs `34263ee0d` on RTX PRO 6000 (`sm_120`)

**Equal collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**Date:** 2026-12-08
**Verdict: `KEEP` — Full Stock-Clock `600 W / 3,090 MHz` RTX PRO 6000 (`sm_120`, 188 SMs) Release Qualify PASS** (`+14.29%` 4K prefill / `+11.41%` 32K prefill / `-10.6%` 128K retrieval wall, `0` DF2 regressions, `KL = 0.0`, `0` spills / `0 B` stack).

---

## 1. Executive Summary

- **Change Verified (`526fd92a0` atop `34263ee0d`):** Generalizes the BF16 GDN prefill pipeline (`fn_gdn_chain_tpr_short_kh_bf16`) to `sm_120` GPUs with `>= 64` SMs. 48-SM DGX Spark (`sm_121`) stays on the exact unchanged `fn_gdn_chain_tpr_short_kh48_bf16` kernel from `34263ee0d`. 82-SM RTX PRO 4500 (`sm_120`, stock `200 W`) was also pre-verified on this kernel (`-6.33%` 4K / `-6.30%` 16K TTFT, `640/640` `KL = 0.0`).
- **4K Prefill TTFT:** `178.47 -> 156.16 ms` (**`-12.50%` TTFT / `+14.29%` throughput**, `22,950.1 -> 26,230.1` tok/s, `exact_ids = true`).
- **32K Prefill TTFT:** `1,476.24 -> 1,325.02 ms` (**`-10.24%` TTFT / `+11.41%` throughput**, `22,197.0 -> 24,730.3` tok/s, `exact_ids = true`).
- **Long-Context Retrieval (`32K` & `128K`, depths `0.1 / 0.5 / 0.9`):** **`6/6` found, `6/6` exact token IDs** — `32K` `1.50 -> 1.36 s` (`-9.3%`), `128K` `5.89 -> 5.27 s` (**`-10.6%` wall / `+11.9%` throughput**).
- **Per-Workload Cold Nonce-Seeded ABBA (`A1 -> B1 -> B2 -> A2`, vs `34263ee0d`, stock `600 W / 3,090 MHz`):**
  - **`df2_c1`:** `prose` **`307.19`** (`+3.63%`, `above`), `code` **`523.02`** (`+2.33%`), `conv` **`430.70`** (`+7.79%`), `structured` **`448.95`** (`+6.73%`, `above`) tok/s (`0` below)
  - **`df2_c4`:** neutral (`-0.63%` stream, `0` below, all 4 workloads `overlap`: `prose -0.04%`, `code -1.97%`, `conv +0.50%`, `structured +2.25%`)
  - **`df2_c8`:** `+1.81%` stream (`0` below: `prose -1.19%`, `code +3.27%`, `conv +2.90%` `above`, `structured -1.75%`)
  - **`plain_c1` / `plain_c4` / `plain_c8`:** neutral (`-0.03%` / `-0.50%` / `+0.64%` stream; `+0.29%` / `-0.49%` / `-0.04%` E2E)
- **Exact Greedy Parity & Stability (`4.00 bpw` `4067a980` + pinned `DFlash2-FITQ-6.00bpw` `47406efe`):** **`24/24` requests, `640/640` tokens exact (`0` mismatches, `KL = 0.0`)**, `0` CUDA graph capture failures, **`512/512` `c=64` soak** (`8` rounds, `0` errors, **`1,115.28` mean stream tok/s**).
- **Paired `34263ee0d` Receipts:**
  - RTX PRO 6000 baseline (`34263ee0d`): [`receipts/rtxpro6000-fitq-rc-34263ee0d-qualify-20261208/README.md`](../rtxpro6000-fitq-rc-34263ee0d-qualify-20261208/README.md)
  - DGX Spark GB10 (`sm_121a`, 48 SMs, unchanged kernel): [`receipts/gb10-fitq-rc-34263ee0d-qualify-20261208/README.md`](../gb10-fitq-rc-34263ee0d-qualify-20261208/README.md)

---

## 2. Provenance, Verified Assets, Static `ptxas` Audit & Stock Clocks

- **Target GPU:** NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`96 GB` GDDR7, `188` SMs, `sm_120`, stock `600 W` power limit / `3,090 MHz` max SM clock).
- **Baseline:** `aktor-lab/TensorFold` `qwen4-fitq` @ `34263ee0df731adf1b172e9b8a43bce0558c22b0`.
- **Candidate:** `aktor-lab/TensorFold` `qwen4-fitq` @ `526fd92a0de4b7255b836afa64086a6c57b8e934`.
- **Static Kernel Audit (`ptxas -v` on `526fd92a0` `sm_120a`):** **`16` touched kernel entries checked, `max_regs = 188`, `max_smem = 0 B` static (`82,944 B` dynamic `<= 99 KiB`), `0` spill stores, `0` spill loads, `0 B` stack**.

| Asset | Identity | Size (Bytes) | Verified SHA-256 |
|---|---|---:|---|
| Baseline commit | `aktor-lab/TensorFold` `qwen4-fitq` @ `34263ee0df731adf1b172e9b8a43bce0558c22b0` | — | — |
| Candidate commit | `aktor-lab/TensorFold` `qwen4-fitq` @ `526fd92a0de4b7255b836afa64086a6c57b8e934` | — | — |
| Baseline binary (`sm_120a`, `-Doptimize=safe`) | `34263ee0d` (`nvcc 13.1.115`, `g++ 15.2.0`, `zig 0.17.0`) | `184,891,160` | `11d2c4a327b23acd02c9b7407342549e861259a94a5fea704f5bf2dcfb1b8b0e` |
| Candidate binary (`sm_120a`, `-Doptimize=safe`) | `526fd92a0` (`nvcc 13.1.115`, `g++ 15.2.0`, `zig 0.17.0`) | `185,064,832` | `23eb8a91da25cf503da7b45f364a29b16a09d5374fb40749d41a900113db6ab1` |
| Model pack (`FITQ 4.00 bpw`, pinned) | `Qwen4-35B-A3B-FITQ-4.00bpw/model.fitq` | `40,005,459,712` | `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a` |
| DFlash2 drafter (`FITQ 6.00 bpw`, pinned) | `Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw/drafter.fitq` | `455,691,840` | `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2` |

- **Clocks & Power (pre-run and post-run identical):** stock `600 W` power limit / `3,090 MHz` max SM clock (`stock: true`, no clock lock):
```json
{"lock_units": [], "power_limit_w": 600.0, "power_default_w": 600.0, "max_sm_mhz": 3090, "stock": true}
```

---

## 3. Per-Workload Cold Nonce-Seeded ABBA (`A1 -> B1 -> B2 -> A2`, `tok/s`)

Server flags: `--context 8192 --parallel 8 --no-thinking --prompt-cache-gib 0`, greedy (`temperature=0`), `run_seed = d215148f41d2ffb8`, `4.00 bpw` (`4067a980`) + `DFlash2-FITQ-6.00bpw` (`47406efe`).

| Cell | `A_stream` (`34263ee0d`) | `B_stream` (`526fd92a0`) | Stream Delta | E2E Delta | Bracket |
|---|---:|---:|---:|---:|---|
| `plain_c1__prose` | 233.292 | 233.228 | -0.03% | +0.26% | overlap |
| `plain_c1__code` | 233.263 | 233.174 | -0.04% | +0.28% | overlap |
| `plain_c1__conv` | 233.244 | 233.173 | -0.03% | +0.33% | overlap |
| `plain_c1__structured` | 232.881 | 233.186 | +0.13% | +0.48% | overlap |
| `plain_c4__prose` | 734.806 | 742.808 | +1.09% | +0.97% | overlap |
| `plain_c4__code` | 746.670 | 726.938 | -2.64% | -2.40% | below |
| `plain_c4__conv` | 747.903 | 748.586 | +0.09% | -0.01% | overlap |
| `plain_c4__structured` | 750.475 | 759.855 | +1.25% | +1.08% | above |
| `plain_c8__prose` | 1,268.888 | 1,262.529 | -0.50% | -0.32% | below |
| `plain_c8__code` | 1,237.076 | 1,259.525 | +1.82% | +0.24% | above |
| `plain_c8__conv` | 1,269.074 | 1,277.194 | +0.64% | -0.04% | overlap |
| `plain_c8__structured` | 1,303.617 | 1,278.035 | -1.96% | -1.57% | below |
| `df2_c1__prose` | 296.421 | **307.189** | **+3.63%** | **+3.84%** | **above** |
| `df2_c1__code` | 511.097 | **523.017** | +2.33% | +3.25% | overlap |
| `df2_c1__conv` | 399.586 | **430.698** | **+7.79%** | **+7.85%** | overlap |
| `df2_c1__structured` | 420.635 | **448.952** | **+6.73%** | **+6.96%** | **above** |
| `df2_c4__prose` | 712.140 | 711.868 | -0.04% | +0.04% | overlap |
| `df2_c4__code` | 1,005.975 | 986.138 | -1.97% | -1.73% | overlap |
| `df2_c4__conv` | 814.476 | 818.569 | +0.50% | +0.38% | overlap |
| `df2_c4__structured` | 934.164 | 955.146 | +2.25% | +1.59% | overlap |
| `df2_c8__prose` | 1,147.934 | 1,134.235 | -1.19% | -0.78% | overlap |
| `df2_c8__code` | 1,458.674 | 1,506.345 | +3.27% | +2.02% | overlap |
| `df2_c8__conv` | 1,228.488 | **1,264.092** | **+2.90%** | +0.43% | **above** |
| `df2_c8__structured` | 1,506.572 | 1,480.172 | -1.75% | -1.53% | overlap |

---

## 4. Prefill TTFT, Long-Context Retrieval & `c=64` Soak

- **4K Prefill TTFT:** `178.47 -> 156.16 ms` (**`-12.50%` TTFT / `+14.29%` throughput**, `22,950.1 -> 26,230.1` tok/s, `exact_ids = true`).
- **32K Prefill TTFT:** `1,476.24 -> 1,325.02 ms` (**`-10.24%` TTFT / `+11.41%` throughput**, `22,197.0 -> 24,730.3` tok/s, `exact_ids = true`).
- **Retrieval (`32K` & `128K` at depths `0.1 / 0.5 / 0.9`):** `6/6` `found = true`, `6/6` `exact_ids = true` (`32K` `1.51/1.49/1.50 s -> 1.35/1.39/1.34 s`; `128K` `5.93/5.87/5.88 s -> 5.26/5.27/5.27 s`).
- **Concurrent Soak (`c=64`, 8 rounds = 512 requests):** `512/512` ok, `0` errors, `0` graph failures, `1,115.28` mean stream tok/s (`min 1,039.23`, `max 1,181.99`, `drift -1.7%`, `CV 4.5%`).
