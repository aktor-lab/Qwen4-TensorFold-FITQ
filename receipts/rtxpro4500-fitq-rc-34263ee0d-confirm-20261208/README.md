# Release-Gate Confirmation — FITQ Mega-Train `34263ee0d` vs `0eb16f752` on RTX PRO 4500 (`sm_120`, 82 SMs)

**Equal collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).
**External contributor credited:** `@Droptops` (PRs #1–#3: k=256 BF16 HCN upmix & `(8192, 256)` QMMF prompt, zero-spin BF16 HC kernels, lossless per-stream adaptive 2-band DFlash2 drafter LM head).

**Date:** 2026-12-08
**Clock Disclosure:** **Stock clocks (`200 W` power limit / `3,090 MHz` max SM clock, `stock: true`).**
**Verdict: `KEEP` — RTX PRO 4500 (`sm_120`, 82 SMs) Confirmation PASS** (`640/640` exact parity `KL = 0.0`, `0/0` `c=8` decode graph captures, `+4.13%` unweighted primary mean across 18 cells).

---

## 1. Executive Summary & `sms > 112` Gating Verification

- **Strict `sms > 112` `sm_120` Gating:** In `34263ee0d`, `smDefaultPolicyMode` and `smDefaultSkipIngest` enable `policy=rowcost`, `skip_ingest=true`, and `plain_streams=9` **only** on high-SM `sm_120` cards (`sms > 112`, i.e. 170-SM RTX 5090 and 188-SM RTX PRO 6000). On 82-SM RTX PRO 4500 (`sm_120`), the engine automatically selects `policy=legacy`, `skip_ingest=false`, and `plain_streams=5`.
- **Verified Runtime Policy Log:**
  `info: dflash2: policy=legacy sm=12.0 sms=82 plain_streams=5 plain_ctx=2048 skip_ingest=false plain_acc=0.00 probe=32 max_c4=0`
- **Exact Greedy Parity (`KL = 0.0`, `--prompt-cache-gib 0`):** **`16/16` streams exact (`640/640` tokens, `0` mismatches)**.
- **Decode Graph Captures (`B1_c8` / `B2_c8`):** **`0 / 0`** (`0` graph failures).

---

## 2. Provenance, Verified Assets & Stock Clocks

- **Target GPU:** NVIDIA RTX PRO 4500 Blackwell (`32 GB`, `82` SMs, `sm_120`, stock `200 W` / `3,090 MHz`).
- **Baseline:** `aktor-lab/TensorFold` `qwen4-fitq` @ `0eb16f752215f218d00e99f0331338bca3db3573`.
- **Candidate:** `aktor-lab/TensorFold` `qwen4-fitq` @ `34263ee0df731adf1b172e9b8a43bce0558c22b0`.
- **Static Kernel Audit (`ptxas -v` on `34263ee0d` `sm_120a`):** **`102` kernels checked, `max_regs = 166`, `max_smem = 4,480 B`, `0` spill stores, `0` spill loads, `0 B` stack**.

| Asset | Identity | Size (Bytes) | Verified SHA-256 |
|---|---|---:|---|
| Baseline binary (`sm_120a`, `-Doptimize=safe`) | `0eb16f752` (`nvcc 13.1.115`, `g++ 15.2.0`, `zig 0.17.0`) | `183,431,096` | `10e63a1e68522461171179e439e83fdb9f1793afd320bafe09910d592d9dc011` |
| Candidate binary (`sm_120a`, `-Doptimize=safe`) | `34263ee0d` (`nvcc 13.1.115`, `g++ 15.2.0`, `zig 0.17.0`) | `184,966,184` | `11d2c4a327b23acd02c9b7407342549e861259a94a5fea704f5bf2dcfb1b8b0e` |
| Model pack (`FITQ 4.00 bpw`, pinned) | `Qwen4-35B-A3B-FITQ-4.00bpw/model.fitq` | `40,005,459,712` | `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a` |
| DFlash2 drafter (`FITQ 6.00 bpw`, pinned) | `Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw/drafter.fitq` | `455,691,840` | `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2` |

---

## 3. Cold Interleaved ABBA (`A1 -> B1 -> B2 -> A2`, Stock `200 W / 3,090 MHz`)

Pinned `4.00 bpw` (`4067a980`) + `DFlash2-FITQ-6.00bpw` (`47406efe`), `--prompt-cache-gib 0`, zero env overrides (`nonce_seed = 75101`).

| Regime | `prose` Δ | `code` Δ | `conv` Δ | Primary Mean | Notes |
|---|---:|---:|---:|---:|---|
| `c=1 8K` | **+8.82%** | **+10.57%** | **+6.09%** (`above`) | **+8.49%** | Clean win across all 3 primary workloads |
| `c=1 4K` | **+9.03%** (`above`) | **+22.30%** (`above`) | -6.98% (`overlap`) | **+8.12%** | `conv` inside `10.37%` A-drift |
| `c=4 8K` | -0.61% | **+2.97%** | **+5.02%** (`above`) | **+2.46%** | Clean win |
| `c=4 4K` | **+7.04%** (`above`) | **+5.54%** | -6.49% | **+2.03%** | `conv` inside `7.50%` A-drift |
| `c=8 4K` | **+8.10%** | **+7.18%** | -3.07% (`overlap`) | **+4.07%** | `conv` inside `11.37%` A-drift; `0/0` graph captures |
| `c=8 8K` | -5.26% (`overlap`) | -0.64% | **+3.50%** | -0.80% | Neutral (`prose` inside `6.87%` A-drift) |

- **Unweighted primary mean across all 18 primary cells:** **`+4.13%`**. Every individual negative cell has `|delta| < A_drift_pct`, with `0` graph capture blowups.
