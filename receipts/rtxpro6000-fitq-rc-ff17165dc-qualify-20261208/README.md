# Consolidated Release-Gate Qualify — FITQ Head `ff17165dc` vs `376c1fd8d` on RTX PRO 6000 (`sm_120`)

**Equal collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**Date:** 2026-12-08
**Verdict: `KEEP` — RELEASE-READY (`sm_120` Gate MET)** (`0` block findings, stock `600 W / 3,090 MHz` clocks).

---

## 1. Executive Summary

- **Exact Greedy Parity (`4.00` bpw, `plain` & `DFlash2-FITQ-6.00bpw`, `c=1/8`):** **`24/24` requests, `640/640` tokens, `0` mismatches (`KL = 0.0`)** across `plain_c1`, `plain_c8`, `df2_c1`, `df2_c8`, and cross-mode (`cand df2_c1 == base plain_c1`), **`0` CUDA graph capture failures**, matched toolchain (`nvcc 13.1.115`, `g++ 15.2.0`, `zig 0.17.0`).
- **Cold Nonce-Seeded ABBA (`A1 -> B1 -> B2 -> A2`, `run_seed=a501f5e106311222`, `24/24` cells strictly `above`, `0` `overlap`, `0` `below`, `0` `prose`/`conv` regressions):**
  - **`plain_c1`:** `190.219 -> 220.840` tok/s (**`+16.10%`** stream, **`+15.57%`** E2E; `4/4` `above`)
  - **`plain_c4`:** `618.387 -> 709.680` tok/s (**`+14.76%`** stream, **`+12.63%`** E2E; `4/4` `above`)
  - **`plain_c8`:** `1,100.215 -> 1,214.541` tok/s (**`+10.39%`** stream, **`+7.99%`** E2E; `4/4` `above`)
  - **`df2_c1`:** `276.461 -> 387.073` tok/s (**`+40.01%`** stream, **`+37.48%`** E2E; `4/4` `above`; `prose 264.5`, `code 509.5`, `conv 387.2`, `structured 411.8`)
  - **`df2_c4`:** `673.578 -> 806.274` tok/s (**`+19.70%`** stream, **`+16.52%`** E2E; `4/4` `above`; `code 1,016.7`)
  - **`df2_c8`:** `1,044.195 -> 1,331.561` tok/s (**`+27.52%`** stream, **`+20.56%`** E2E; `4/4` `above`; `code 1,627.4`)
- **Prefill TTFT ABBA (`4K` & `32K`):** `4K` `205.17 -> 204.10 ms` (`-0.52%`, prefill `+0.53%`, exact IDs PASS); `32K` `1,651.05 -> 1,654.73 ms` (`+0.22%`, prefill `-0.22%`, exact IDs PASS).
- **Long-Context Needle Retrieval (`32K` & `128K`, depths `0.1/0.5/0.9`):** **`6/6` PASS** (`6/6` candidate == `6/6` baseline, **`6/6` exact token-ID match**, `0` graph failures).
- **Concurrent `c=64` Soak (`4.00` bpw):** **`512/512` requests ok** (`8/8` rounds), **`0` errors**, **`0` graph failures**, mean **`1,011.49` tok/s** (`953.73..1,121.50`, drift `+2.68%`, CV `5.16%`).
- **Paired GB10 (`sm_121a`) Arm:** Qualified on the exact same commit `ff17165dc2829e69693213fa4d0cb9b84dcba0fa` (`receipts/gb10-fitq-rc-ff17165dc-qualify-20261208/README.md`).

---

## 2. Provenance, Verified Assets & Stock Clocks

- **Target GPU:** NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`96 GB` GDDR7, `188` SMs, `sm_120`, stock `600 W` power limit / `3,090 MHz` max SM clock).
- **Baseline:** `aktor-lab/TensorFold` branch `qwen4-fitq` @ `376c1fd8d36224edcb0d0465d6f608fb21c42d81` (`receipts/rtxpro6000-fitq-b11-376c1fd8d-qualify-20261207/README.md`).
- **Candidate:** `aktor-lab/TensorFold` branch `qwen4-fitq` @ `ff17165dc2829e69693213fa4d0cb9b84dcba0fa`.
- **Build Mode & Static Kernel Audit (`ptxas -v`):** Both binaries compiled in identical `-Doptimize=safe` mode (`zig 0.17.0`, `nvcc 13.1.115`, `g++ 15.2.0`, `-Dsm=120`). Static `ptxas -v` audit across all modified CUDA units (`flashnext_hc.cu`, `fitq_mix.cu`, `fitq_moe.cu`, `glm_dflash.cu`; excluding only untouched legacy `tf_fitq_moe_gu_plain8`): **`476` kernel entries checked, `0` spill stores, `0` spill loads, `0 B` stack frame**, `max_smem_bytes = 33,280 <= 101,376`, `0` violations.

| Asset | Identity | Size (Bytes) | Verified SHA-256 |
|---|---|---:|---|
| Baseline commit | `aktor-lab/TensorFold` `qwen4-fitq` @ `376c1fd8d36224edcb0d0465d6f608fb21c42d81` | — | — |
| Candidate commit | `aktor-lab/TensorFold` `qwen4-fitq` @ `ff17165dc2829e69693213fa4d0cb9b84dcba0fa` | — | — |
| Baseline binary (`sm_120`, `-Doptimize=safe`) | `tf-376c1fd8` (`nvcc 13.1.115`, `g++ 15.2.0`, `zig 0.17.0`) | `183,472,496` | `7c73583c589dd2a70958db31a5bc4acb2d9914d2e615030dc0163562dd9bc0fc` |
| Candidate binary (`sm_120`, `-Doptimize=safe`) | `tensorfold-native` (`ff17165dc`, matched toolchain) | `183,279,480` | `0004a02c74e932d12000439cbd19e80a21bd71714c0732bfc3c3965430e4e485` |
| Model pack (`FITQ 4.00 bpw`) | `Qwen4-35B-A3B-FITQ-4.00bpw/model.fitq` | `40,005,459,712` | `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a` |
| DFlash2 drafter (`FITQ 6.00 bpw`) | `Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw/drafter.fitq` | `455,691,840` | `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2` |

- **Clocks & Power (identical pre-run and post-run):** stock `600 W` power limit / `3,090 MHz` max SM clock (`stock: true`, no clock lock):
```json
{"lock_units": [], "power_limit_w": 600.0, "power_default_w": 600.0, "max_sm_mhz": 3090, "stock": true}
```

---

## 3. Exact Greedy Parity (`640/640` Tokens, `KL = 0.0`)

Greedy (`temperature=0`), exact integer token-ID comparison between candidate `ff17165dc` and baseline `376c1fd8d`:
- `plain_c1` (`4 x 40 = 160` tok): `4/4` exact (`0` mismatches)
- `plain_c8` (`8 x 20 = 160` tok): `8/8` exact (`0` mismatches)
- `df2_c1` (`4 x 40 = 160` tok): `4/4` exact (`0` mismatches)
- `df2_c8` (`8 x 20 = 160` tok): `8/8` exact (`0` mismatches)
- Cross-mode (`cand df2_c1 == base plain_c1`): `4/4` exact (`0` mismatches)
- Total: **`24/24` requests, `640/640` tokens exact (`KL = 0.0`)**, `0` CUDA graph capture failures.

---

## 4. Cold Nonce-Seeded ABBA (`ff17165dc` vs `376c1fd8d`, Stock `600 W / 3,090 MHz` Clocks)

Server flags: `--context 8192 --parallel 8 --no-thinking --prompt-cache-gib 0`, greedy (`temperature=0`), `A1 -> B1 -> B2 -> A2` (`run_seed=a501f5e106311222`), `1,024`-token prompts (`c=1`: 3 reps x 400 tok; `c=4/8`: 2 reps x 200 tok/req).

### 4.1 Primary Unweighted Mean Summary (`prose` / `code` / `conv`)

| Regime | Stream Base (`A`) | Stream Cand (`B`) | **Stream Δ** | E2E Base (`A`) | E2E Cand (`B`) | **E2E Δ** | Primary Brackets |
|---|---:|---:|---:|---:|---:|---:|---|
| **`plain_c1`** | `190.219` | **`220.840`** | **`+16.10%`** | `185.429` | **`214.307`** | **`+15.57%`** | **3/3 `above`, 0 `below`** |
| **`plain_c4`** | `618.387` | **`709.680`** | **`+14.76%`** | `539.949` | **`608.132`** | **`+12.63%`** | **3/3 `above`, 0 `below`** |
| **`plain_c8`** | `1,100.215` | **`1,214.541`** | **`+10.39%`** | `874.915` | **`944.786`** | **`+7.99%`** | **3/3 `above`, 0 `below`** |
| **`df2_c1`** | `276.461` | **`387.073`** | **`+40.01%`** | `264.721` | **`363.932`** | **`+37.48%`** | **3/3 `above`, 0 `below`** |
| **`df2_c4`** | `673.578` | **`806.274`** | **`+19.70%`** | `569.994` | **`664.176`** | **`+16.52%`** | **3/3 `above`, 0 `below`** |
| **`df2_c8`** | `1,044.195` | **`1,331.561`** | **`+27.52%`** | `818.498` | **`986.754`** | **`+20.56%`** | **3/3 `above`, 0 `below`** |

### 4.2 Per-Workload Breakdown (`prose`, `code`, `conv`, `structured` Gated Separately — `24/24` `above`)

| Cell | Base `A1 / A2` Stream | Cand `B1 / B2` Stream | **Stream Δ** | Bracket | Base E2E | Cand E2E | **E2E Δ** |
|---|---:|---:|---:|---|---:|---:|---:|
| `plain_c1__prose` | `190.30 / 190.09` | `220.87 / 220.51` | **`+16.04%`** | `above` | `185.38` | `214.21` | **`+15.55%`** |
| `plain_c1__code` | `190.42 / 190.00` | `220.84 / 220.93` | **`+16.13%`** | `above` | `185.41` | `214.30` | **`+15.58%`** |
| `plain_c1__conv` | `190.56 / 189.95` | `220.95 / 220.95` | **`+16.13%`** | `above` | `185.49` | `214.41` | **`+15.59%`** |
| `plain_c1__structured` | `190.46 / 190.07` | `220.83 / 220.97` | **`+16.10%`** | `above` | `185.43` | `214.37` | **`+15.61%`** |
| `plain_c4__prose` | `614.37 / 616.41` | `708.79 / 702.09` | **`+14.63%`** | `above` | `537.46` | `605.09` | **`+12.58%`** |
| `plain_c4__code` | `620.65 / 625.02` | `718.87 / 713.72` | **`+15.01%`** | `above` | `543.48` | `612.97` | **`+12.79%`** |
| `plain_c4__conv` | `617.16 / 616.73` | `709.34 / 705.27` | **`+14.65%`** | `above` | `538.91` | `606.33` | **`+12.51%`** |
| `plain_c4__structured` | `624.39 / 618.78` | `709.46 / 711.51` | **`+14.30%`** | `above` | `542.41` | `608.91` | **`+12.26%`** |
| `plain_c8__prose` | `1,100.91 / 1,092.44` | `1,211.06 / 1,209.06` | **`+10.34%`** | `above` | `872.81` | `942.38` | **`+7.97%`** |
| `plain_c8__code` | `1,104.19 / 1,085.92` | `1,213.74 / 1,216.54` | **`+10.97%`** | `above` | `871.32` | `945.04` | **`+8.46%`** |
| `plain_c8__conv` | `1,111.27 / 1,106.56` | `1,214.43 / 1,222.42` | **`+9.88%`** | `above` | `880.62` | `946.93` | **`+7.53%`** |
| `plain_c8__structured` | `1,086.74 / 1,083.49` | `1,198.52 / 1,210.38` | **`+11.00%`** | `above` | `865.05` | `938.67` | **`+8.51%`** |
| `df2_c1__prose` | `211.86 / 207.52` | `265.88 / 263.15` | **`+26.15%`** | `above` | `203.37` | `254.30` | **`+25.04%`** |
| `df2_c1__code` | `329.24 / 302.39` | `548.17 / 470.79` | **`+61.32%`** | `above` | `301.00` | `471.83` | **`+56.75%`** |
| `df2_c1__conv` | `368.12 / 239.63` | `402.65 / 371.80` | **`+27.43%`** | `above` | `289.79` | `365.67` | **`+26.18%`** |
| `df2_c1__structured` | `264.57 / 291.63` | `407.32 / 416.20` | **`+48.06%`** | `above` | `266.95` | `387.40` | **`+45.12%`** |
| `df2_c4__prose` | `582.98 / 588.84` | `685.03 / 618.62` | **`+11.25%`** | `above` | `500.95` | `557.51` | **`+11.29%`** |
| `df2_c4__code` | `788.14 / 808.55` | `1,028.61 / 1,004.80` | **`+27.35%`** | `above` | `662.14` | `805.58` | **`+21.66%`** |
| `df2_c4__conv` | `643.42 / 629.54` | `748.45 / 752.14` | **`+17.88%`** | `above` | `546.89` | `629.44` | **`+15.10%`** |
| `df2_c4__structured` | `690.81 / 687.86` | `946.35 / 894.81` | **`+33.55%`** | `above` | `584.78` | `743.85` | **`+27.20%`** |
| `df2_c8__prose` | `925.83 / 921.11` | `1,135.90 / 1,089.69` | **`+20.50%`** | `above` | `743.73` | `865.83` | **`+16.42%`** |
| `df2_c8__code` | `1,206.00 / 1,198.10` | `1,593.10 / 1,661.73` | **`+35.39%`** | `above` | `913.95` | `1,146.14` | **`+25.41%`** |
| `df2_c8__conv` | `998.72 / 1,015.41` | `1,291.96 / 1,216.99` | **`+24.57%`** | `above` | `797.82` | `948.29` | **`+18.86%`** |
| `df2_c8__structured` | `1,087.38 / 1,068.56` | `1,425.04 / 1,433.77` | **`+32.60%`** | `above` | `842.50` | `1,044.76` | **`+24.01%`** |

---

## 5. Prefill TTFT (`4K` / `32K`), Retrieval (`32K` / `128K`) & `c=64` Soak

### 5.1 Prefill TTFT ABBA (`4.00` bpw, `--context 131072 --parallel 1`)

| Prompt | Base TTFT (ms) | Cand TTFT (ms) | **TTFT Δ** | Base Prefill tok/s | Cand Prefill tok/s | **Prefill Δ** | Exact IDs |
|---|---:|---:|---:|---:|---:|---:|---|
| `4K` (`4,096` tok) | `205.17` | `204.10` | `-0.52%` | `19,964.0` | `20,069.0` | `+0.53%` | PASS |
| `32K` (`32,768` tok) | `1,651.05` | `1,654.73` | `+0.22%` | `19,846.8` | `19,802.6` | `-0.22%` | PASS |

### 5.2 Long-Context Needle Retrieval (`32K` & `128K`, `max_tokens=32`)

| Context | Depth | Prompt Tokens | Expected Code | Base (`376c1fd8d`) | Cand (`ff17165dc`) | Exact IDs | Base / Cand Wall (s) |
|---|---:|---:|---|---|---|---|---|
| `32K` | `0.1` | `31,876` | `XK92-7741-BLUE` | PASS | PASS | PASS | `1.68 / 1.68` |
| `32K` | `0.5` | `31,878` | `QM48-3019-JADE` | PASS | PASS | PASS | `1.67 / 1.67` |
| `32K` | `0.9` | `31,878` | `TR75-8824-AMBER` | PASS | PASS | PASS | `1.67 / 1.67` |
| `128K` | `0.1` | `123,884` | `VN63-5190-COBALT` | PASS | PASS | PASS | `6.48 / 6.49` |
| `128K` | `0.5` | `123,884` | `LP29-6402-SILVER` | PASS | PASS | PASS | `6.48 / 6.49` |
| `128K` | `0.9` | `123,884` | `HD81-9357-CORAL` | PASS | PASS | PASS | `6.49 / 6.51` |

### 5.3 Concurrent `c=64` Soak (`4.00` bpw, `8` rounds x `64` = `512` requests)

| Concurrency | Rounds | Requests OK | Errors | Mean Stream tok/s | Min / Max tok/s | Drift | CV | Graph Failures |
|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `c=64` | `8/8` | `512/512` | `0` | `1,011.49` | `953.73 / 1,121.50` | `+2.68%` | `5.16%` | `0` |
