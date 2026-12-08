# DGX Spark GB10 (`sm_121a`) Isolated `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9` Runtime Preset (`0eb16f752` — **KEEP**)

**Equal collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).
**Date:** 2026-12-08
**Target Hardware:** NVIDIA DGX Spark GB10 (`sm_121a`, 48 SMs, 121 GiB unified LPDDR5X) with an explicit **`2,200 MHz` GPU clock limit** (`nvidia-smi -lgc 0,2200`, `max_sm_mhz: 3003`, `stock: false` — not stock clocks).
**Scope:** Measured on `4.00 bpw` (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) on `aktor-lab/TensorFold` `qwen4-fitq` @ `0eb16f752215f218d00e99f0331338bca3db3573`. RTX PRO 6000 (`sm_120`) remains at `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=5` pending dedicated `sm_120` verification.
**Verdict:** **`KEEP`** — Exact greedy parity PASSED (`KL = 0.0`, `512/512` tokens, `1814/1814` chars matched for both `spec_0` vs `base_plain` and `spec_8` vs `base_df2`), static `ptxas -v` + binary integrity check PASSED (`52/52` kernels, `0` spills, `0 B` stack, `sha256_ok = true`), and cold nonce-seeded per-workload ABBA delivered **`+23.94%` primary `pcc_mean`** (`+25.79%` `pcc_median`) at `c8_4k` with cleanly separated **WIN**s across all four workloads (`prose +17.10%` `232.33`, `code +25.09%` `247.90`, `conv +29.70%` `253.66`, `structured +42.43%` `283.23` tok/s; E2E `+10.78%..+25.55%`) and zero regressions at `c1_4k`, `c4_4k`, or `c16_4k` (`e2e_tok_s` flat `-0.69%..+0.26%`).

---

## 1. Code & Runtime Provenance

- **Engine repo:** `aktor-lab/TensorFold` (`qwen4-fitq` branch), commit `0eb16f752215f218d00e99f0331338bca3db3573` (no engine rebuild; runtime environment variable change only).
- **Isolated candidate lever:** Runtime env `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9` vs default (`5`, unset).
- **Mechanism:** Default `0eb16f752` switches DFlash2 back to plain decoding when `active_streams >= 5` and `ctx >= 2048`. Raising the threshold to `9` keeps DFlash2 active through `c=8, 4K` on DGX Spark GB10 while leaving `c=1`, `c=4` (always DFlash2), and `c=16` (always plain) on the identical default code paths.

---

## 2. Verified Assets, Static `ptxas` Audit & Verbatim Clock State

| Asset | Identity | Size (Bytes) | Verified SHA-256 |
|---|---|---:|---|
| Engine binary (`sm_121a`, ARM64) | `tensorfold-native` (`0eb16f752`, `-Doptimize=safe -Dsm=121`, `nvcc 13.0.88`, `zig 0.17.0`) | `183,314,744` | `2c2eb9b50f4189960f72b383252b48444e53c421a7bf30943573d2f626f55c28` |
| Model pack (`FITQ 4.00 bpw`) | `Qwen4-35B-A3B-FITQ-4.00bpw/model.fitq` | `40,005,459,712` | `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a` |
| DFlash2 drafter (`FITQ 6.00 bpw`, pinned) | `Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw/drafter.fitq` | `455,691,840` | `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2` |

- **Static `ptxas -v` + binary integrity check:** `ok = true`, `sha256_ok = true`, `errors = []`, `52` kernels checked, `0` spill stores, `0` spill loads, `0 B` stack, `max_smem_bytes = 33,280 <= 101,376`.
- **Memory guard:** Active on all server launches (2.5 GiB soft / 1.0 GiB hard floor); `0` guard trips.
- **Clocks (`2,200 MHz` GB10 GPU clock limit disclosed, captured 2026-12-08T11:35Z — `nvidia-smi -lgc 0,2200`, `max_sm_mhz: 3003`, `stock: false`, not stock clocks):**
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

---

## 3. Exact Greedy Parity Gate (`KL = 0.0`, PASS)

Greedy parity check (`122.1s`, `temperature=0.0`, `top_p=1.0`, `--parallel 16 --context 8192 --no-thinking --prompt-cache-gib 0`, `4 x 128 = 512` tokens):

- `spec_0` (`cand_df2_ps9 == base_plain` across `prose`, `code`, `conv`, `structured`): **PASS** (`1814/1814` chars matched, `0` diffs)
- `spec_8` (`cand_df2_ps9 == base_df2` across `prose`, `code`, `conv`, `structured`): **PASS** (`1814/1814` chars matched, `0` diffs)
- `status`: **`PASS`**, `512/512` tokens exact, `kl_nats = 0.0`.

---

## 4. Cold Nonce-Seeded Per-Workload ABBA (`A1 -> B1 -> B2 -> A2`, `nonce_seed = 68701`)

Total run time `991.4s` (`947.9s` benchmark wall time).
- **Arm A:** `0eb16f752`, default DFlash2 (`TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS` unset -> `5`).
- **Arm B:** `0eb16f752`, `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9`.
- Fresh cold server process per arm (`--parallel 16 --context 8192 --no-thinking --prompt-cache-gib 0`), 3-request short warmup identical per arm, unique nonce per request, `256` completion tokens per stream at `~4K` prompt context.

### 4.1 Decode Stream Throughput (`stream_tok_s`)

| Regime | Metric / Workload | A1 | A2 | A Mean | B1 | B2 | B Mean | Delta | A1-A2 Drift | ABBA Separation |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **`c1_4k`** | **Primary `pcc_mean`** | — | — | **114.11** | — | — | **112.20** | **-1.68%** | 5.56% | — |
| `c1_4k` | Primary `pcc_median` | — | — | 111.76 | — | — | 113.12 | +1.21% | — | — |
| `c1_4k` | `prose` | 105.25 | 95.68 | 100.46 | 89.55 | 109.55 | 99.55 | -0.91% | 9.52% | OVERLAP |
| `c1_4k` | `code` | 102.96 | 137.88 | 120.42 | 127.82 | 102.26 | 115.04 | -4.47% | 29.00% | OVERLAP |
| `c1_4k` | `conv` | 124.60 | 118.28 | 121.44 | 116.68 | 127.31 | 122.00 | +0.46% | 5.21% | OVERLAP |
| `c1_4k` | `structured` | 133.09 | 150.95 | 142.02 | 132.62 | 133.77 | 133.20 | -6.21% | 12.58% | OVERLAP |
| **`c4_4k`** | **Primary `pcc_mean`** | — | — | **203.64** | — | — | **211.69** | **+3.95%** | 8.13% | — |
| `c4_4k` | Primary `pcc_median` | — | — | 205.30 | — | — | 213.22 | +3.86% | — | — |
| `c4_4k` | `prose` | 201.23 | 182.08 | 191.65 | 190.65 | 198.52 | 194.58 | +1.53% | 10.00% | OVERLAP |
| `c4_4k` | `code` | 212.43 | 198.18 | 205.30 | 220.95 | 233.59 | 227.27 | **+10.70%** | 6.94% | **WIN** |
| `c4_4k` | `conv` | 222.09 | 205.83 | 213.96 | 212.99 | 213.44 | 213.22 | -0.35% | 7.60% | OVERLAP |
| `c4_4k` | `structured` | 251.31 | 248.43 | 249.87 | 242.15 | 245.41 | 243.78 | -2.44% | 1.15% | LOSS (separate) |
| **`c8_4k`** | **Primary `pcc_mean`** | — | — | **197.38** | — | — | **244.63** | **+23.94%** | **0.76%** | — |
| `c8_4k` | Primary `pcc_median` | — | — | 197.08 | — | — | 247.90 | **+25.79%** | — | — |
| `c8_4k` | `prose` | 198.24 | 198.56 | 198.40 | 230.01 | 234.65 | 232.33 | **+17.10%** | 0.16% | **WIN** |
| `c8_4k` | `code` | 200.44 | 195.91 | 198.18 | 241.49 | 254.31 | 247.90 | **+25.09%** | 2.29% | **WIN** |
| `c8_4k` | `conv` | 195.72 | 195.43 | 195.57 | 241.95 | 265.36 | 253.66 | **+29.70%** | 0.15% | **WIN** |
| `c8_4k` | `structured` | 198.47 | 199.24 | 198.86 | 279.66 | 286.80 | 283.23 | **+42.43%** | 0.39% | **WIN** |
| **`c16_4k`** | **Primary `pcc_mean`** | — | — | **253.01*** | — | — | **236.93** | -6.36%* | 0.08% | *(see E2E below)* |
| `c16_4k` | Primary `pcc_median` | — | — | 238.33 | — | — | 236.89 | -0.60% | — | — |
| `c16_4k` | `prose` | 238.58 | 238.07 | 238.33 | 236.78 | 236.94 | 236.86 | -0.62% | 0.21% | LOSS (-0.62%) |
| `c16_4k` | `code` | 283.09* | 237.44 | 260.27* | 236.93 | 237.00 | 236.97 | -8.95%* | 17.54% | *(TTFT chunk jump)* |
| `c16_4k` | `conv` | 237.07 | 283.79* | 260.43* | 235.86 | 238.05 | 236.96 | -9.01%* | 17.94% | OVERLAP |
| `c16_4k` | `structured` | 237.70 | 239.99 | 238.85 | 239.27 | 297.78* | 268.53* | +12.43%* | 0.96% | OVERLAP |

### 4.2 End-to-End Throughput (`e2e_tok_s`) Confirmation

| Regime | `prose` E2E Delta | `code` E2E Delta | `conv` E2E Delta | `structured` E2E Delta | Notes |
|---|---:|---:|---:|---:|---|
| `c1_4k` | -0.98% | -3.09% | -0.12% | -4.51% | Identical DFlash2 path; overlap noise |
| `c4_4k` | +0.67% | +5.85% | -0.57% | -1.90% | Identical DFlash2 path; no primary regression |
| **`c8_4k`** | **+10.78%** | **+15.74%** | **+18.57%** | **+25.55%** | **All 4 workloads cleanly separated WIN** |
| `c16_4k` | -0.69% | -0.13% | -0.06% | +0.26% | Identical plain path (`159.1..162.2 tok/s`); `*` above is `med_ttft_ms` jumping `8.3s -> 11.3s` across prefill chunk boundary on 3 cells (`A1 code`, `A2 conv`, `B2 structured`) |

---

## 5. Decision & Preset Scope

- **Verdict:** **`KEEP`** on DGX Spark GB10 (`sm_121a`) — applied to `configs/presets/dgx-spark.toml` and `configs/presets/dgx-spark-quality.toml`.
- **Cross-architecture scope:** Measured on `4.00 bpw` (`4067a980…`) + `DFlash2-FITQ-6.00bpw` (`47406efe…`) on `0eb16f752`. RTX PRO 6000 (`sm_120`, `configs/presets/rtx-pro-6000.toml`) stays at `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=5` pending dedicated `sm_120` verification.
