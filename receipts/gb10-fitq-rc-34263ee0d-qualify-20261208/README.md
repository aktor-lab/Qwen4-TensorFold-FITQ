# Release-Gate Qualify — FITQ Mega-Train `34263ee0d` vs `0eb16f752` on DGX Spark GB10 (`sm_121a`)

**Equal collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).
**External contributor credited:** `@Droptops` (PRs #1–#3: k=256 BF16 HCN upmix & `(8192, 256)` QMMF prompt, zero-spin BF16 HC kernels, lossless per-stream adaptive 2-band DFlash2 drafter LM head).

**Date:** 2026-12-08
**Clock Disclosure:** **2,200 MHz GPU clock limit (`nvidia-smi -lgc 0,2200`, max SM `3,003 MHz`, `stock: false` — NOT stock clocks).**
**Verdict: `KEEP` — Dual-Arch Release Qualify PASS on Pinned FITQ `4.00 bpw` (`4067a980`) + `DFlash2-FITQ-6.00bpw` (`47406efe`)** (`KL = 0.0`, `0` spills / `0 B` stack).

---

## 1. Executive Summary

- **Runtime Policy Verified on `34263ee0d` (`sm_121`, 48 SMs):** `policy=legacy sm=12.1 sms=48 plain_streams=5 plain_ctx=2048 skip_ingest=false` (automatic in-engine default; presets set `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9` to keep DFlash2 active through `c=8`).
- **Exact Greedy Parity (`4.00 bpw` `4067a980` + pinned `DFlash2-FITQ-6.00bpw` `47406efe`, `KL = 0.0`):**
  - Full qualify Stage 1: **`24/24` requests, `640/640` tokens exact (`0` mismatches, `KL = 0.0`, cross-mode `cand_df2_c1 == base_plain_c1` `4/4` exact)**.
  - Final `34263ee0d` HEAD confirmation: **`c=1` `4/4` + `c=8` `8/8` (`512/512` tokens exact, `KL = 0.0`)**.
- **Per-Workload Cold Nonce-Seeded ABBA (`A1 -> B1 -> B2 -> A2`, vs `0eb16f752`, `2,200 MHz` GPU clock limit disclosed):**
  - **`df2_c1`:** `prose` **`95.51`** (`+3.48%`), `code` **`121.18`** (`+9.10%`), `conv` **`110.42`** (`+9.12%`), `structured` **`136.68`** (`+8.15%`) tok/s (`3/3` primary `above`, `0` below)
  - **`df2_c8`:** `prose` **`347.48`** (`+4.24%` `above`), `code` **`426.88`** (`+2.11%`), `structured` **`468.06`** (`+6.88%` `above`), `conv` `319.68` (`-1.89%` stream / `+0.91%` E2E, `overlap` inside `4.80%` A-drift); final `34263ee0d` HEAD confirmation on `df2_c8__conv` measured **`+6.13%`** (`115.810 -> 122.907` tok/s, `A_drift = 0.14%`, `4/4` bracket `above`, `0` graph failures).
  - **`plain_c1`:** `prose` **`58.45`** (`+3.50%`), `code` **`59.75`** (`+4.67%`), `conv` **`58.57`** (`+4.54%`), `structured` **`62.98`** (`+4.68%`) tok/s (`+4.24%` overall, `3/3` primary `above`, `0` below)
  - **`plain_c8`:** neutral (`code +0.69%`, `structured +0.45%`, `conv -0.30%`, `prose -1.26%` inside `1.83%` A-drift)
- **4K Prefill TTFT:** `864.16 -> 800.96 ms` (**`-7.31%` TTFT / `+7.89%` throughput**, `3/3` primary `above`, `0` below, `exact = true`): `prose -7.89%`, `code -7.03%`, `conv -7.23%`, `structured -8.89%`.
- **Retrieval & `c=8` Soak:** `4/4` DF2 + `4/4` plain retrieval (`exact = true`); `48/48` `c=8` soak (`7,168` tok, `df2 = 326.781`, `plain = 162.678` tok/s, `0` errors).
- **Paired Receipts on `34263ee0d`:**
  - RTX PRO 6000 (`sm_120`, 188 SMs, stock `600 W / 3,090 MHz`): [`receipts/rtxpro6000-fitq-rc-34263ee0d-qualify-20261208/README.md`](../rtxpro6000-fitq-rc-34263ee0d-qualify-20261208/README.md)
  - RTX PRO 4500 (`sm_120`, 82 SMs, stock `200 W / 3,090 MHz`): [`receipts/rtxpro4500-fitq-rc-34263ee0d-confirm-20261208/README.md`](../rtxpro4500-fitq-rc-34263ee0d-confirm-20261208/README.md)
  - RTX 5090 (`sm_120`, 170 SMs, `450 W` cap): [`receipts/rtx5090-fitq-rc-34263ee0d-confirm-20261208/README.md`](../rtx5090-fitq-rc-34263ee0d-confirm-20261208/README.md)

---

## 2. Provenance, Verified Assets, Static `ptxas` Audit & Clock State

- **Target GPU:** NVIDIA GB10 DGX Spark (`121 GiB` unified LPDDR5X, `48` SMs, `sm_121a`).
- **Baseline:** `aktor-lab/TensorFold` `qwen4-fitq` @ `0eb16f752215f218d00e99f0331338bca3db3573`.
- **Candidate:** `aktor-lab/TensorFold` `qwen4-fitq` @ `34263ee0df731adf1b172e9b8a43bce0558c22b0`.
- **Static Kernel Audit (`ptxas -v` on `34263ee0d` `sm_121`):** **`102` kernels checked, `max_regs = 166`, `max_smem = 4,480 B` (`<= 101,376 B`), `0` spill stores, `0` spill loads, `0 B` stack**.

| Asset | Identity | Size (Bytes) | Verified SHA-256 |
|---|---|---:|---|
| Baseline commit | `aktor-lab/TensorFold` `qwen4-fitq` @ `0eb16f752215f218d00e99f0331338bca3db3573` | — | — |
| Candidate commit | `aktor-lab/TensorFold` `qwen4-fitq` @ `34263ee0df731adf1b172e9b8a43bce0558c22b0` | — | — |
| Baseline binary (`sm_121`, `-Doptimize=safe`) | `0eb16f752` (`nvcc 13.0.88`, `g++ 13.3.0`, `zig 0.17.0`) | `183,547,912` | `8e0c57a2e208a74435c666de4a58006537815df79f8be70ce1fc3e7dc92e3ffe` |
| Candidate binary (`sm_121`, `-Doptimize=safe`) | `34263ee0d` (`nvcc 13.0.88`, `g++ 13.3.0`, `zig 0.17.0`) | `184,996,408` | `94b9cb1ab2f9cde9a6db868275f5c931bb24fa601c28848f2138f3ac7a47f599` |
| Model pack (`FITQ 4.00 bpw`, pinned) | `Qwen4-35B-A3B-FITQ-4.00bpw/model.fitq` | `40,005,459,712` | `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a` |
| DFlash2 drafter (`FITQ 6.00 bpw`, pinned) | `Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw/drafter.fitq` | `455,691,840` | `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2` |

- **Clocks (2,200 MHz GPU clock limit disclosed openly — NOT stock clocks):**
```json
{
  "lock_units": [
    {"nvidia_smi": "nvidia-smi -lgc 0,2200", "engaged": true}
  ],
  "power_limit_w": null,
  "power_default_w": null,
  "max_sm_mhz": 3003,
  "stock": false
}
```

---

## 3. Per-Workload Cold Nonce-Seeded ABBA (`A1 -> B1 -> B2 -> A2`, `tok/s`)

| Cell | Role | `A_stream` (`0eb16f752`) | `B_stream` (`34263ee0d`) | Stream Delta | E2E Delta | A-drift | Bracket |
|---|---|---:|---:|---:|---:|---:|---|
| `df2_c1__prose` | primary | 92.303 | **95.514** | **+3.48%** | **+3.37%** | 2.42% | **above** |
| `df2_c1__code` | primary | 111.072 | **121.178** | **+9.10%** | **+8.66%** | 0.20% | **above** |
| `df2_c1__conv` | primary | 101.195 | **110.424** | **+9.12%** | **+8.78%** | 0.47% | **above** |
| `df2_c1__structured` | info | 126.373 | **136.675** | **+8.15%** | **+7.93%** | 0.38% | **above** |
| `df2_c8__prose` | primary | 333.352 | **347.478** | **+4.24%** | **+4.01%** | 0.88% | **above** |
| `df2_c8__code` | primary | 418.068 | **426.884** | **+2.11%** | **+2.09%** | 7.19% | overlap |
| `df2_c8__conv` | primary | 325.827 | 319.679 | -1.89% | **+0.91%** | 4.80% | overlap |
| `df2_c8__structured` | info | 437.923 | **468.058** | **+6.88%** | **+6.34%** | 8.23% | **above** |
| `plain_c1__prose` | primary | 56.471 | **58.448** | **+3.50%** | **+3.50%** | 0.50% | **above** |
| `plain_c1__code` | primary | 57.087 | **59.754** | **+4.67%** | **+4.53%** | 0.27% | **above** |
| `plain_c1__conv` | primary | 56.024 | **58.568** | **+4.54%** | **+4.48%** | 0.09% | **above** |
| `plain_c1__structured` | info | 60.162 | **62.975** | **+4.68%** | **+4.57%** | 0.03% | **above** |
| `plain_c8__prose` | primary | 176.342 | 174.124 | -1.26% | -1.08% | 1.83% | below (inside A-drift) |
| `plain_c8__code` | primary | 166.781 | 167.924 | +0.69% | +0.67% | 0.61% | overlap |
| `plain_c8__conv` | primary | 170.534 | 170.017 | -0.30% | -0.20% | 0.18% | overlap |
| `plain_c8__structured` | info | 179.992 | 180.798 | +0.45% | +0.51% | 3.30% | overlap |

*Final HEAD `34263ee0d` confirmation on `df2_c8__conv` (cold interleaved `A1 -> B1 -> B2 -> A2`, `--prompt-cache-gib 0`, `2,200 MHz` cap): `A1 = 115.728`, `A2 = 115.893` (`A_mean = 115.810` tok/s, `A_drift = 0.14%`), `B1 = 122.776`, `B2 = 123.039` (`B_mean = 122.907` tok/s), **`+6.13%`** (`4/4` bracket `above`, `0` graph failures).*

---

## 4. 4K Prefill TTFT, Retrieval & `c=8` Soak

| Workload | `A_mean` (ms) | `B_mean` (ms) | TTFT Delta | Throughput Delta | Separation | Exact |
|---|---:|---:|---:|---:|---|---|
| `prefill_4k__prose` | 677.79 | **624.33** | **-7.89%** | **+8.56%** | **above** | true |
| `prefill_4k__code` | 1,166.68 | **1,084.63** | **-7.03%** | **+7.57%** | **above** | true |
| `prefill_4k__conv` | 748.01 | **693.92** | **-7.23%** | **+7.80%** | **above** | true |
| `prefill_4k__structured` | 784.13 | **714.45** | **-8.89%** | **+9.75%** | **above** | true |

- **Retrieval:** `4/4` DF2 + `4/4` plain (`exact = true`).
- **Soak (`c=8`):** `48/48` ok, `7,168` tok (`df2 = 326.781`, `plain = 162.678` tok/s), `0` errors.
