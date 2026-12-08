# Release-Gate Confirmation — FITQ `sm_120` DF2 `row_cost` & Adaptive Plain Fallback on RTX 5090 (`sm_120`, 170 SMs)

**Equal collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).
**External contributor credited:** `@Droptops` (PRs #1–#3 landed in the `34263ee0d` release train).

**Date:** 2026-12-08
**Power Cap Disclosure:** **450 W power limit (`nvidia-smi -pl 450`, default `600 W`, max SM `3,105 MHz`, `stock: false` — NOT stock `600 W`).**
**Verdict: `KEEP` — RTX 5090 (`sm_120`, 170 SMs) Confirmation PASS** (`640/640` exact parity `KL = 0.0`, `0/24` per-workload regressions, `0` graph failures).

---

## 1. Executive Summary & Provenance

- **Scope:** Confirms the high-SM `sm_120` (`sms > 112`) DFlash2 `row_cost` & adaptive `plain_streams=9` / `skip_ingest=true` policy shipped in `34263ee0df731adf1b172e9b8a43bce0558c22b0` on a physical 170-SM NVIDIA GeForce RTX 5090 (`32 GB`, `sm_120`) against live parent `0eb16f752215f218d00e99f0331338bca3db3573` (isolated policy commit `12f5b683e` atop `0eb16f752`, pure Zig control logic, identical `sm_120` `sms > 112` policy as `34263ee0d`).
- **Exact Greedy Parity (`4.00 bpw` `4067a980` + pinned `DFlash2-FITQ-6.00bpw` `47406efe`, `4K` prompts, `--prompt-cache-gib 0`, zero env overrides):**
  - **`16/16` streams exact (`640/640` tokens, `0` mismatches, `KL = 0.0`)** across `c=1` (`4 x 64`), `c=4` (`4 x 32`), and `c=8` (`8 x 32`, including `skip_ingest` path check).
- **Static Kernel Audit (`ptxas -v`):** `0` spill stores, `0` spill loads, `0 B` stack (`max_smem_bytes = 33,280 <= 101,376`).

| Asset | Identity | Size (Bytes) | Verified SHA-256 |
|---|---|---:|---|
| Baseline binary (`sm_120a`, `-Doptimize=safe`) | `0eb16f752` (`x86_64_v3`) | `183,431,096` | `10e63a1e68522461171179e439e83fdb9f1793afd320bafe09910d592d9dc011` |
| Policy confirmation binary (`sm_120a`, `-Doptimize=safe`) | `12f5b683e` (matched toolchain) | `183,522,712` | `78532f11fd767b3f66ab67ec5142b481dd57451935835195935c5f3d15f4c2bb` |
| Model pack (`FITQ 4.00 bpw`, pinned) | `Qwen4-35B-A3B-FITQ-4.00bpw/model.fitq` | `40,005,459,712` | `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a` |
| DFlash2 drafter (`FITQ 6.00 bpw`, pinned) | `Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw/drafter.fitq` | `455,691,840` | `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2` |

- **Clocks & Power (`450 W` power limit disclosed openly — NOT stock `600 W`):**
```json
{"power_limit_w": 450.0, "power_default_w": 600.0, "max_sm_mhz": 3105, "nvidia_smi": "nvidia-smi -pl 450", "stock": false}
```

---

## 2. Cold Interleaved ABBA (`A1 -> B1 -> B2 -> A2`, Zero Env Overrides, `--prompt-cache-gib 0`)

Workloads `prose`, `code`, `conv`, and `structured` reported separately (**0/24 per-workload regressions**).

### `c=1` (`1K` & `8K`, `3` reps/arm, `256` tokens, stream decode tok/s)

| Context | Workload | Base A (`0eb16f752`) | Cand B | **Decode Δ** | **E2E Δ** | A Drift / B Spread | Bracket |
|---|---|---:|---:|---:|---:|---|---|
| **1K (`1024`)** | `prose` | 297.93 | 297.47 | -0.15% | -0.23% | 0.17% / 0.16% | overlap |
| **1K (`1024`)** | `code` | 519.32 | 514.07 | -1.01% | -0.98% | 0.08% / 0.01% | below (within guard) |
| **1K (`1024`)** | `conv` | 354.74 | **356.16** | **+0.40%** | +0.29% | 0.24% / 0.07% | above |
| **1K (`1024`)** | `structured` | 451.24 | **458.59** | **+1.63%** | +1.32% | 0.15% / 0.03% | above |
| **8K (`8192`)** | `prose` | 292.49 | **301.64** | **+3.13%** | +1.93% | 0.13% / 0.02% | above |
| **8K (`8192`)** | `code` | 384.32 | **385.88** | **+0.41%** | -0.10% | 0.08% / 0.02% | above |
| **8K (`8192`)** | `conv` | 342.71 | **345.58** | **+0.84%** | +0.26% | 0.01% / 0.03% | above |
| **8K (`8192`)** | `structured` | 403.41 | **407.87** | **+1.11%** | +0.32% | 0.02% / 0.27% | above |

### `c=4` (`8K`, `2` reps/arm, `256` tokens, aggregate decode tok/s)

| Workload | Base A (`0eb16f752`) | Cand B | **Agg Decode Δ** | **Agg E2E Δ** | A Drift / B Spread | Bracket |
|---|---:|---:|---:|---:|---|---|
| `prose` | 382.38 | **386.25** | **+1.01%** | +0.70% | 1.35% / 0.01% | above |
| `code` | 452.22 | **453.11** | **+0.20%** | +0.01% | 0.49% / 0.34% | overlap |
| `conv` | 393.74 | **398.67** | **+1.25%** | +0.93% | 0.71% / 0.17% | above |
| `structured` | 434.39 | **437.66** | **+0.75%** | +0.53% | 0.55% / 0.30% | above |

### `c=8` (`4K` & `8K`, `2` reps/arm, `192` tokens, aggregate decode tok/s)

| Context | Workload | Base A (`0eb16f752`) | Cand B | **Agg Decode Δ** | **Agg E2E Δ** | A Drift / B Spread | Bracket |
|---|---|---:|---:|---:|---:|---|---|
| **4K (`4096`)** | `prose` | 601.32 | **606.56** | **+0.87%** | +0.50% | 0.47% / 0.32% | above |
| **4K (`4096`)** | `code` | 601.19 | **686.36** | **+14.17%** | +11.66% | 0.17% / 0.34% | above |
| **4K (`4096`)** | `conv` | 599.75 | **630.54** | **+5.13%** | +4.17% | 0.57% / 0.23% | above |
| **4K (`4096`)** | `structured` | 590.38 | **670.91** | **+13.64%** | +11.36% | 0.33% / 0.05% | above |
| **8K (`8192`)** | `prose` | 349.91 | 346.22 | -1.06% | -1.05% | 0.18% / 1.15% | below (within guard) |
| **8K (`8192`)** | `code` | 351.79 | **374.60** | **+6.48%** | +5.79% | 0.32% / 1.38% | above |
| **8K (`8192`)** | `conv` | 351.88 | **362.39** | **+2.99%** | +2.62% | 0.10% / 0.70% | above |
| **8K (`8192`)** | `structured` | 349.49 | **367.54** | **+5.17%** | +4.60% | 0.32% / 0.19% | above |

### `c=10` (`4K`, `2` reps/arm, `128` tokens — `plain_streams = 9` `skip_ingest` crossover)

| Workload | Base A (`0eb16f752`) | Cand B | **Agg Decode Δ** | **Agg E2E Δ** | A Drift / B Spread | Bracket |
|---|---:|---:|---:|---:|---|---|
| `prose` | 477.65 | **482.64** | **+1.04%** | +0.94% | 0.37% / 0.17% | above |
| `code` | 480.94 | **482.39** | **+0.30%** | +0.29% | 0.13% / 0.20% | above |
| `conv` | 476.97 | **480.85** | **+0.82%** | +0.79% | 0.20% / 0.30% | above |
| `structured` | 476.60 | **477.48** | **+0.19%** | +0.20% | 0.14% / 0.60% | overlap |

- **Regime summary (`prose` / `code` / `conv` unweighted):** `c=8 4K` **`+6.72%`**, `c=8 8K` **`+2.81%`**, `c=1 8K` **`+1.33%`**, `c=4 8K` **`+0.79%`**, `c=10 4K` **`+0.72%`**, `c=1 1K` `-0.37%` (`0/24` regressions, `640/640` `KL = 0.0`).
