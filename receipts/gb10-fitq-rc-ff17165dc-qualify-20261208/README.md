# Consolidated Release-Gate Qualify — FITQ Head `ff17165dc` vs `376c1fd8d` on DGX Spark GB10 (`sm_121a`)

**Equal collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**Date:** 2026-12-08
**Verdict: `KEEP` — Full GB10 `sm_121a` Release Qualify PASS** (`+20.46%` warm-A2 / `+70.79%` raw ABBA `df2_c1`, `+9.61%` warm-A2 / `+22.60%` raw ABBA `df2_c8`, `+3.57%` `plain_c1`, `+2.51%` `plain_c8`; `0/16` cells `below`, `0` `prose`/`conv` regressions, `16/16` ABBA cells bit-exact, `24/24` Stage 1 parity `KL = 0.0`, `4/4` retrieval `df2 == plain`, `48/48` `c=8` soak clean, `0` errors).

---

## Executive Summary

- **Clock & Hardware Disclosure:** All DGX Spark GB10 (`sm_121a`, 121 GiB unified memory) runs used an explicit **`2,200 MHz` GPU clock limit** (`nvidia-smi -lgc 300,2200`, `stock: false`, max SM `3,003 MHz` — not stock clocks). Stage 1 exact parity ran on a DGX Spark GB10 with `4.00 bpw` (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`); Stages 2–4 ran with the bit-identical `sm_121a` binary (`36bd0667…`) on an equivalent DGX Spark GB10 (`sm_121a`, CUDA `13.0.88`, `2,200 MHz` clock cap) with `5.00 bpw` (`33846eb9…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`).
- **Stage 0 (`ptxas -v` Static Audit):**
  - `flashnext_hc.cu` (PDL `w8192` readout): **`108` kernels checked, `max_registers=123`, `max_smem_bytes=7,680`, `0` spill stores, `0` spill loads, `0 B` stack, `0` violations, `passed=true`**.
  - Full 4-TU audit (`flashnext_hc.cu`, `fitq_moe.cu`, `fitq_mix.cu`, `glm_dflash.cu`, `372` kernels): **`0` new spills** vs baseline (identical two pre-existing base violations: `tf_fitq_moe_guv_plain8` 8 B and `df_top16_lse_part` 8 B).
- **Stage 1 Exact Greedy Parity (`4.00` bpw `4067a980…` + `DFlash2-FITQ-6.00bpw` `47406efe…`):**
  - **`24/24` requests (`640/640` tokens, `0` mismatches, `KL = 0.0`, `0` errors)**: default MTP `plain_c1` (`4/4`) + `plain_c8` (`8/8`), DFlash2 `df2_c1` (`4/4`) + `df2_c8` (`8/8`), and cross-mode `cand df2_c1 == base plain_c1` (`4/4`).
- **Stages 2–4 Consolidated GB10 Qualify (`5.00` bpw `33846eb9…` + pinned `DFlash2-FITQ-6.00bpw` `47406efe…`):**
  - **Cold Nonce-Seeded ABBA (`A1 -> B1 -> B2 -> A2`, `run_seed=f493818456761771`):** **`16/16` cells bit-exact (`KL = 0.0`), `0/16` cells `below`, `0` `prose`/`conv` regressions** (`14/16` strictly `above`, `2/16` `overlap`).
  - **Cold-Page-Cache Disclosure (`df2` A1 vs A2):** On the test host, `A1` was the first read of the `44.17 GB` `model.fitq` from NVMe into OS page cache, causing lower `A1` throughput on `df2_c1`/`df2_c8` (`48.8%–110%` A1-vs-A2 drift). Against **page-cache-warm `A2` alone**, candidate `B` (`B1`/`B2` spread `0.04%–0.40%` on `df2_c1`) still wins decisively across every regime:
    - `df2_c1`: warm `A2` `64.331 -> B 77.494` (**`+20.46%`**, `3/3` above) | raw ABBA `45.375 -> 77.494` (`+70.79%`) — per-workload: `prose 70.0`, `code 96.4`, `conv 66.1`, `structured 157.4`
    - `df2_c8`: warm `A2` `238.664 -> B 261.603` (**`+9.61%`**, `2/3` above, `0` below) | raw ABBA `213.387 -> 261.603` (`+22.60%`) — `code 284.2`
    - `plain_c1` (default MTP+copies, `0.29%–1.12%` drift): `48.591 -> 50.324` stream (**`+3.57%`**, `3/3` above) | `45.916 -> 47.464` E2E (`+3.37%`)
    - `plain_c8` (default MTP+copies, `1.24%–1.83%` drift): `131.832 -> 135.143` stream (**`+2.51%`**, `2/3` above, `0` below) | `127.602 -> 130.762` E2E (`+2.48%`)
  - **Factual Retrieval (`4` depths, ~2K prompt):** `df2 = 4/4`, `plain = 4/4`, `df2 == plain` bit-exact (`True`).
  - **Concurrent Soak (`c=8`, `6` waves = `48` requests, `6,144` tokens):** `48/48` non-empty (`32` DF2 @ `217.935` tok/s + `16` default MTP plain @ `127.010` tok/s), `0` errors, `0` memory guard trips.

---

## 1. Per-Cell Cold ABBA Results (`5.00` bpw `33846eb9…` + `DFlash2-FITQ-6.00bpw` `47406efe…`)

| Cell | Stream A1 / A2 | Stream B1 / B2 | Raw ABBA Δ% (Sep) | Warm-A2 vs B Δ% | A Drift % | Exact |
|---|---:|---:|---:|---:|---:|:---:|
| `df2_c1__prose` | `18.369 / 63.321` | `70.089 / 69.819` | `+71.27%` (`above`) | **`+10.48%`** | `110.05%`* | `True` |
| `df2_c1__code` | `29.774 / 73.388` | `96.422 / 96.459` | `+86.97%` (`above`) | **`+31.41%`** | `84.56%`* | `True` |
| `df2_c1__conv` | `31.116 / 56.283` | `65.955 / 66.220` | `+51.23%` (`above`) | **`+17.42%`** | `57.59%`* | `True` |
| `df2_c1__structured` (info) | `65.349 / 107.546` | `157.515 / 157.196` | `+82.02%` (`above`) | **`+46.31%`** | `48.81%`* | `True` |
| `df2_c8__prose` | `150.227 / 238.890` | `220.928 / 266.438` | `+25.25%` (`overlap`) | `+2.01%` | `45.57%`* | `True` |
| `df2_c8__code` | `207.031 / 247.778` | `287.144 / 281.333` | `+24.99%` (`above`) | **`+14.71%`** | `17.92%`* | `True` |
| `df2_c8__conv` | `207.073 / 229.324` | `254.099 / 259.673` | `+17.73%` (`above`) | **`+12.02%`** | `10.20%`* | `True` |
| `df2_c8__structured` (info) | `304.336 / 328.220` | `412.263 / 415.857` | `+30.92%` (`above`) | **`+26.15%`** | `7.55%`* | `True` |
| `plain_c1__prose` | `50.272 / 50.127` | `52.006 / 52.232` | **`+3.82%` (`above`)** | `+3.97%` | `0.29%` | `True` |
| `plain_c1__code` | `47.397 / 47.132` | `48.974 / 48.887` | **`+3.52%` (`above`)** | `+3.82%` | `0.56%` | `True` |
| `plain_c1__conv` | `48.581 / 48.037` | `50.002 / 49.841` | **`+3.34%` (`above`)** | `+3.92%` | `1.12%` | `True` |
| `plain_c1__structured` (info) | `55.888 / 55.407` | `57.432 / 57.432` | **`+3.21%` (`above`)** | `+3.65%` | `0.86%` | `True` |
| `plain_c8__prose` | `137.108 / 135.261` | `143.108 / 141.394` | **`+4.46%` (`above`)** | `+5.17%` | `1.36%` | `True` |
| `plain_c8__code` | `131.668 / 129.711` | `132.533 / 129.638` | `+0.30%` (`overlap`) | `+1.06%` | `1.50%` | `True` |
| `plain_c8__conv` | `127.448 / 129.797` | `133.037 / 131.148` | **`+2.70%` (`above`)** | `+1.77%` | `1.83%` | `True` |
| `plain_c8__structured` (info) | `127.701 / 126.129` | `129.517 / 130.137` | **`+2.29%` (`above`)** | `+2.93%` | `1.24%` | `True` |

*\*`A1` on `df2` was the first read of the 44.17 GB `model.fitq` from NVMe into OS page cache; conservative warm-`A2`-vs-`B` deltas are listed alongside raw ABBA.*

---

## 2. Provenance & Verified Asset Identity

- **Target Hardware:** NVIDIA DGX Spark GB10 (`sm_121a`, 121 GiB unified memory) with a **`2,200 MHz` GPU clock limit** (`nvidia-smi -lgc 300,2200`, max SM `3,003 MHz`, not stock clocks).
- **Baseline:** `aktor-lab/TensorFold` branch `qwen4-fitq` @ `376c1fd8d36224edcb0d0465d6f608fb21c42d81`.
- **Candidate:** `aktor-lab/TensorFold` branch `qwen4-fitq` @ `ff17165dc2829e69693213fa4d0cb9b84dcba0fa`.
- **Sibling Arm:** RTX PRO 6000 (`sm_120`) `KEEP` (`receipts/rtxpro6000-fitq-rc-ff17165dc-qualify-20261208/README.md`).
- **Build Mode:** `-Doptimize=safe -Dsm=121` (`zig 0.17.0`, `nvcc` CUDA `13.0.88`, `aarch64`).

| Asset | Identity | Size (Bytes) | Verified SHA-256 |
|---|---|---:|---|
| Base commit | `aktor-lab/TensorFold` `qwen4-fitq` @ `376c1fd8d36224edcb0d0465d6f608fb21c42d81` | — | — |
| Candidate commit | `aktor-lab/TensorFold` `qwen4-fitq` @ `ff17165dc2829e69693213fa4d0cb9b84dcba0fa` | — | — |
| Candidate binary (`sm_121a`, ARM64) | `tensorfold-native` (`ff17165dc`, `-Doptimize=safe -Dsm=121`) | `183,407,112` | `36bd0667e0ae08b81a4e64340ae4e992c4753f968358b9fcd3f8b8b7d3c2b991` |
| Base binary (Stages 2–4, `sm_121a`) | `tf-376c1fd8` (`376c1fd8d`) | `183,332,312` | `177624829b235be957493963e3da10af585478fb8b866da17808a7f3aa760c47` |
| Base binary (Stage 1 parity, `sm_121a`) | `tf-376c1fd8d` (`376c1fd8d`) | `183,559,904` | `fb977b358992a1fd92abb12ffa035dfe3bed9f4d6e2958e2e59b21f15b252a88` |
| Model pack (Stages 2–4, FITQ 5.00 bpw) | `Qwen4-35B-A3B-FITQ-5.00bpw/model.fitq` (prior `33846eb9`) | `44,169,242,560` | `33846eb957e7fec42d1242d90aa21d52ad71048823ff7cb5db580c3732b052b9` |
| Model pack (Stage 1 parity, FITQ 4.00 bpw) | `Qwen4-35B-A3B-FITQ-4.00bpw/model.fitq` | `40,005,459,712` | `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a` |
| Pack profile config | `config.json` | `3,831` | `14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba` |
| DFlash2 drafter (FITQ 6.00 bpw, pinned) | `Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw/drafter.fitq` | `455,691,840` | `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2` |

---

## 3. Clocks (`2,200 MHz` GB10 GPU Clock Limit Disclosed)

Identical pre-run and post-run across both DGX Spark GB10 hosts (`nvidia-smi -lgc 300,2200`, `max_sm_mhz: 3003`, `stock: false` — not stock clocks):
```json
{
  "lock_units": [
    {
      "name": "gpu-clock-2200.service",
      "enabled": "enabled",
      "active": "active",
      "engaged": true,
      "nvidia_smi": "nvidia-smi -lgc 300,2200"
    },
    {
      "name": "gpu-clock-cap.service",
      "enabled": "disabled",
      "active": "inactive",
      "engaged": false,
      "nvidia_smi": "nvidia-smi -lgc 0,2000"
    }
  ],
  "power_limit_w": null,
  "power_default_w": null,
  "max_sm_mhz": 3003,
  "stock": false
}
```
