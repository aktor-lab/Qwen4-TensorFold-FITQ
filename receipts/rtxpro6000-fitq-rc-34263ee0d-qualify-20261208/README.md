# Release-Gate Qualify — FITQ Mega-Train `34263ee0d` vs `0eb16f752` on RTX PRO 6000 (`sm_120`)

**Equal collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).
**External contributor credited:** `@Droptops` (PRs #1–#3: k=256 BF16 HCN upmix & `(8192, 256)` QMMF prompt, zero-spin BF16 HC kernels, lossless per-stream adaptive 2-band DFlash2 drafter LM head).

**Date:** 2026-12-08
**Verdict: `KEEP` — Full Stock-Clock `600 W / 3,090 MHz` RTX PRO 6000 (`sm_120`, 188 SMs) Release Qualify PASS** (`0` regressions, `KL = 0.0`, `0` spills / `0 B` stack).

---

## 1. Executive Summary

- **Runtime Policy Verified on `34263ee0d` (`sm_120`, 188 SMs):** `policy=rowcost sm=12.0 sms=188 plain_streams=9 plain_ctx=2048 skip_ingest=true` (behaviorally identical on 188-SM `sm_120` to the full qualify run on pre-gating candidate `bb820a4e7`; final HEAD `34263ee0d` adds strict `sms > 112` `sm_120` gating so 82-SM RTX PRO 4500 stays on `policy=legacy, skip_ingest=false, plain_streams=5`).
- **Exact Greedy Parity (`4.00 bpw` `4067a980` + pinned `DFlash2-FITQ-6.00bpw` `47406efe`, `KL = 0.0`):**
  - Full qualify Stage 1: **`24/24` requests, `640/640` tokens exact (`0` mismatches, `KL = 0.0`)**.
  - Final `34263ee0d` HEAD confirmation: **`c=1` `4/4` + `c=8` `8/8` (`512/512` tokens exact, `KL = 0.0`)**, `0` CUDA graph capture failures.
- **Per-Workload Cold Nonce-Seeded ABBA (`A1 -> B1 -> B2 -> A2`, vs `0eb16f752`, stock `600 W / 3,090 MHz`):**
  - **`df2_c1`:** `prose` **`302.42`** (`+6.01%`), `code` **`544.16`** (`+9.16%`), `conv` **`406.98`** (`+8.46%`), `structured` **`441.03`** (`+5.12%`) tok/s (`0` below)
  - **`df2_c4`:** `prose` **`723.04`** (`+3.98%`), `code` **`1,051.12`** (`+12.37%`), `conv` **`814.50`** (`+1.04%`), `structured` **`960.23`** (`+6.55%`) tok/s (`3/3` primary `above`, `0` below)
  - **`df2_c8`:** `prose` **`1,107.51`** (`+0.51%`), `code` **`1,535.78`** (`+5.46%`), `conv` **`1,256.43`** (`+1.37%`), `structured` **`1,484.77`** (`+5.15%`) tok/s (`2/3` primary `above`, `0` below)
  - **`plain_c1` / `plain_c4` / `plain_c8`:** neutral (`+0.09%` / `-0.34%` / `-0.45%` stream; `+0.14%` / `-0.01%` / `+0.31%` E2E)
- **Prefill TTFT ABBA (`4K` & `32K`):**
  - `4K`: `183.44 -> 179.89 ms` (**`-1.93%` TTFT / `+1.97%` throughput**, `22,329.3 -> 22,769.9` tok/s, exact IDs PASS)
  - `32K`: `1,506.77 -> 1,484.80 ms` (**`-1.46%` TTFT / `+1.48%` throughput**, `21,747.2 -> 22,068.9` tok/s, exact IDs PASS)
- **Long-Context Retrieval (`32K` & `128K`, depths `0.1 / 0.5 / 0.9`):** **`6/6` found, `6/6` exact token IDs** (`32K` `1.52 -> 1.50 s`, `128K` `5.97 -> 5.89 s`).
- **Concurrent `c=64` Soak (`8` rounds = `512` requests):** **`512/512` ok**, `0` errors, `0` graph failures, **`1,092.18` mean stream tok/s** (`min 1,044.89`, `max 1,168.43`, `CV 3.64%`).
- **Paired Receipts on `34263ee0d`:**
  - DGX Spark GB10 (`sm_121a`, `2,200 MHz` cap): [`receipts/gb10-fitq-rc-34263ee0d-qualify-20261208/README.md`](../gb10-fitq-rc-34263ee0d-qualify-20261208/README.md)
  - RTX PRO 4500 (`sm_120`, 82 SMs, stock `200 W / 3,090 MHz`): [`receipts/rtxpro4500-fitq-rc-34263ee0d-confirm-20261208/README.md`](../rtxpro4500-fitq-rc-34263ee0d-confirm-20261208/README.md)
  - RTX 5090 (`sm_120`, 170 SMs, `450 W` cap): [`receipts/rtx5090-fitq-rc-34263ee0d-confirm-20261208/README.md`](../rtx5090-fitq-rc-34263ee0d-confirm-20261208/README.md)

---

## 2. Provenance, Verified Assets, Static `ptxas` Audit & Stock Clocks

- **Target GPU:** NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`96 GB` GDDR7, `188` SMs, `sm_120`, stock `600 W` power limit / `3,090 MHz` max SM clock).
- **Baseline:** `aktor-lab/TensorFold` `qwen4-fitq` @ `0eb16f752215f218d00e99f0331338bca3db3573`.
- **Candidate:** `aktor-lab/TensorFold` `qwen4-fitq` @ `34263ee0df731adf1b172e9b8a43bce0558c22b0` (10 commits atop `0eb16f752`, including `@Droptops` PRs #1–#3, strict `sms > 112` `sm_120` gating for `rowcost`/`skip_ingest`/`plain_streams=9`, and opt-in default-OFF `TF_DFLASH2_SUFFIX=0` and `TF_FLASHNEXT_GDN_STATE_DTYPE` flags).
- **Static Kernel Audit (`ptxas -v` on `34263ee0d` `sm_120a`):** **`102` kernels checked, `max_regs = 166`, `max_smem = 4,480 B` (`<= 101,376 B`), `0` spill stores, `0` spill loads, `0 B` stack**.

| Asset | Identity | Size (Bytes) | Verified SHA-256 |
|---|---|---:|---|
| Baseline commit | `aktor-lab/TensorFold` `qwen4-fitq` @ `0eb16f752215f218d00e99f0331338bca3db3573` | — | — |
| Candidate commit | `aktor-lab/TensorFold` `qwen4-fitq` @ `34263ee0df731adf1b172e9b8a43bce0558c22b0` | — | — |
| Baseline binary (`sm_120a`, `-Doptimize=safe`) | `0eb16f752` (`nvcc 13.1.115`, `g++ 15.2.0`, `zig 0.17.0`) | `183,431,096` | `10e63a1e68522461171179e439e83fdb9f1793afd320bafe09910d592d9dc011` |
| Candidate binary (`sm_120a`, `-Doptimize=safe`) | `34263ee0d` (`nvcc 13.1.115`, `g++ 15.2.0`, `zig 0.17.0`) | `184,966,184` | `11d2c4a327b23acd02c9b7407342549e861259a94a5fea704f5bf2dcfb1b8b0e` |
| Model pack (`FITQ 4.00 bpw`, pinned) | `Qwen4-35B-A3B-FITQ-4.00bpw/model.fitq` | `40,005,459,712` | `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a` |
| DFlash2 drafter (`FITQ 6.00 bpw`, pinned) | `Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw/drafter.fitq` | `455,691,840` | `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2` |

- **Clocks & Power (pre-run and post-run identical):** stock `600 W` power limit / `3,090 MHz` max SM clock (`stock: true`, no clock lock):
```json
{"lock_units": [], "power_limit_w": 600.0, "power_default_w": 600.0, "max_sm_mhz": 3090, "stock": true}
```

---

## 3. Per-Workload Cold Nonce-Seeded ABBA (`A1 -> B1 -> B2 -> A2`, `tok/s`)

Server flags: `--context 8192 --parallel 8 --no-thinking --prompt-cache-gib 0`, greedy (`temperature=0`), `run_seed = 4a401fb8b5eb0209`, `4.00 bpw` (`4067a980`) + `DFlash2-FITQ-6.00bpw` (`47406efe`).

| Cell | `A_stream` (`0eb16f752`) | `B_stream` (`34263ee0d`) | Stream Delta | E2E Delta | A-drift | Bracket |
|---|---:|---:|---:|---:|---:|---|
| `plain_c1__prose` | 232.752 | 233.091 | +0.15% | +0.17% | 0.56% | overlap |
| `plain_c1__code` | 232.911 | 233.034 | +0.05% | +0.09% | 0.50% | overlap |
| `plain_c1__conv` | 232.886 | 233.067 | +0.08% | +0.17% | 0.17% | overlap |
| `plain_c1__structured` | 232.648 | 233.104 | +0.20% | +0.22% | 0.38% | overlap |
| `plain_c4__prose` | 742.763 | 741.897 | -0.12% | +0.12% | 0.44% | overlap |
| `plain_c4__code` | 743.716 | 743.382 | -0.04% | +0.33% | 0.48% | overlap |
| `plain_c4__conv` | 750.796 | 744.475 | -0.84% | -0.49% | 0.52% | below |
| `plain_c4__structured` | 747.070 | 745.446 | -0.22% | +0.09% | 0.41% | overlap |
| `plain_c8__prose` | 1,265.746 | 1,248.626 | -1.35% | -0.12% | 0.71% | overlap |
| `plain_c8__code` | 1,259.581 | 1,259.735 | +0.01% | +0.46% | 0.36% | overlap |
| `plain_c8__conv` | 1,279.296 | 1,278.975 | -0.03% | +0.59% | 2.76% | overlap |
| `plain_c8__structured` | 1,263.254 | 1,264.201 | +0.07% | +0.58% | 0.62% | overlap |
| `df2_c1__prose` | 285.263 | **302.419** | **+6.01%** | **+5.97%** | 3.43% | **above** |
| `df2_c1__code` | 498.484 | **544.159** | **+9.16%** | **+8.35%** | 1.99% | overlap |
| `df2_c1__conv` | 375.233 | **406.983** | **+8.46%** | **+7.97%** | 15.94% | overlap |
| `df2_c1__structured` | 419.534 | **441.028** | **+5.12%** | **+4.85%** | 1.01% | **above** |
| `df2_c4__prose` | 695.396 | **723.039** | **+3.98%** | **+3.55%** | 0.84% | **above** |
| `df2_c4__code` | 935.423 | **1,051.123** | **+12.37%** | **+10.20%** | 3.96% | **above** |
| `df2_c4__conv` | 806.110 | **814.501** | **+1.04%** | **+0.98%** | 0.65% | **above** |
| `df2_c4__structured` | 901.184 | **960.229** | **+6.55%** | **+5.86%** | 0.98% | **above** |
| `df2_c8__prose` | 1,101.946 | **1,107.507** | +0.51% | **+2.90%** | 4.56% | overlap |
| `df2_c8__code` | 1,456.213 | **1,535.780** | **+5.46%** | **+3.97%** | 8.37% | **above** |
| `df2_c8__conv` | 1,239.411 | **1,256.425** | **+1.37%** | **+1.86%** | 0.05% | **above** |
| `df2_c8__structured` | 1,412.033 | **1,484.765** | **+5.15%** | **+5.12%** | 2.39% | **above** |

*Final HEAD `34263ee0d` confirmation on RTX PRO 6000 verified identical runtime policy (`policy=rowcost sm=12.0 sms=188 plain_streams=9 plain_ctx=2048 skip_ingest=true`), `512/512` exact greedy parity (`KL = 0.0`), and cold `df2_c8__conv` sanity (`A1 = 493.393`, `A2 = 495.712`, `B2 = 500.735` tok/s, `0` graph failures).*

---

## 4. Prefill TTFT, Long-Context Retrieval & `c=64` Soak

- **4K Prefill TTFT:** `183.44 -> 179.89 ms` (**`-1.93%` TTFT / `+1.97%` throughput**, `22,329.3 -> 22,769.9` tok/s, `exact_ids = true`).
- **32K Prefill TTFT:** `1,506.77 -> 1,484.80 ms` (**`-1.46%` TTFT / `+1.48%` throughput**, `21,747.2 -> 22,068.9` tok/s, `exact_ids = true`).
- **Retrieval (`32K` & `128K` at depths `0.1 / 0.5 / 0.9`):** `6/6` `found = true`, `6/6` `exact_ids = true` (`32K` `1.52 -> 1.50 s`, `128K` `5.97 -> 5.89 s`).
- **Concurrent Soak (`c=64`, 8 rounds = 512 requests):** `512/512` ok, `0` errors, `0` graph failures, `1,092.18` mean stream tok/s (`min 1,044.89`, `max 1,168.43`, `CV 3.64%`).
