# Consolidated Release-Gate Qualify — FITQ Head `0eb16f752` vs `376c1fd8d` on RTX PRO 6000 (`sm_120`)

**Equal collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**Date:** 2026-12-08
**Verdict: `KEEP` — Full Stock-Clock `600 W` RTX PRO 6000 (`sm_120`) Release Qualify PASS** (`0` block findings, stock `600 W / 3,090 MHz` clocks).

---

## 1. Executive Summary

- **Exact Greedy Parity (`4.00` bpw, `plain` & `DFlash2-FITQ-6.00bpw`, `c=1/8`):** **`24/24` requests, `640/640` tokens, `0` mismatches (`KL = 0.0`)** across `plain_c1`, `plain_c8`, `df2_c1`, `df2_c8`, and cross-mode (`cand df2_c1 == base plain_c1`), **`0` CUDA graph capture failures**, matched toolchain (`nvcc 13.1.115`, `g++ 15.2.0`, `zig 0.17.0`).
- **Cold Nonce-Seeded ABBA (`A1 -> B1 -> B2 -> A2`, `run_seed=a41d453bd761c1fa`, `23/24` cells strictly `above`, `1/24` `overlap`, `0/24` `below`, `0` `prose`/`conv` regressions):**
  - **`plain_c1`:** `190.072 -> 232.805` tok/s (**`+22.48%`** stream, **`+21.75%`** E2E; `3/3` primary `above`, `0` `below`; `prose 232.91 / code 232.82 / conv 232.70 / structured 232.80`)
  - **`plain_c4`:** `617.063 -> 747.534` tok/s (**`+21.14%`** stream, **`+20.69%`** E2E; `3/3` primary `above`, `0` `below`)
  - **`plain_c8`:** `1,100.146 -> 1,224.720` tok/s (**`+11.32%`** stream, **`+13.87%`** E2E; `2/3` primary `above`, `1` `overlap`, `0` `below`)
  - **`df2_c1`:** `258.618 -> 375.396` tok/s (**`+45.15%`** stream, **`+42.61%`** E2E; `3/3` primary `above`, `0` `below`; `prose 291.56 / code 457.54 / conv 377.10 / structured 408.48`)
  - **`df2_c4`:** `665.045 -> 827.504` tok/s (**`+24.43%`** stream, **`+21.97%`** E2E; `3/3` primary `above`, `0` `below`; `code 1,016.71`)
  - **`df2_c8`:** `1,007.799 -> 1,249.452` tok/s (**`+23.98%`** stream, **`+19.88%`** E2E; `3/3` primary `above`, `0` `below`; `code 1,445.94`)
- **Prefill TTFT ABBA (`4K` & `32K`):** `4K` `205.25 -> 184.57 ms` (**`-10.08%` TTFT / `+11.21%` throughput**, `19,955.8 -> 22,192.0` tok/s, exact IDs PASS); `32K` `1,657.74 -> 1,509.49 ms` (**`-8.94%` TTFT / `+9.82%` throughput**, `19,766.7 -> 21,708.0` tok/s, exact IDs PASS).
- **Long-Context Needle Retrieval (`32K` & `128K`, depths `0.1/0.5/0.9`):** **`6/6` PASS** (**`6/6` exact token-ID match**, `0` graph failures; `32K`: `1.69/1.68/1.68 s -> 1.53/1.53/1.53 s`; `128K`: `6.56/6.52/6.54 s -> 5.96/5.98/5.99 s`).
- **Concurrent `c=64` Soak (`4.00` bpw):** **`512/512` requests ok** (`8/8` rounds), **`0` errors**, **`0` graph failures**, mean **`1,114.25` tok/s** (`1,048.42..1,200.13`, drift `+1.68%`, CV `5.12%`).
- **Paired GB10 (`sm_121a`) Arm:** Qualified on the exact same commit `0eb16f752215f218d00e99f0331338bca3db3573` (`receipts/gb10-fitq-rc-0eb16f752-qualify-20261208/README.md`).

---

## 2. Provenance, Verified Assets & Stock Clocks

- **Target GPU:** NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`96 GB` GDDR7, `188` SMs, `sm_120`, stock `600 W` power limit / `3,090 MHz` max SM clock).
- **Baseline:** `aktor-lab/TensorFold` branch `qwen4-fitq` @ `376c1fd8d36224edcb0d0465d6f608fb21c42d81` (`receipts/rtxpro6000-fitq-b11-376c1fd8d-qualify-20261207/README.md`).
- **Parent:** `aktor-lab/TensorFold` branch `qwen4-fitq` @ `ff17165dc2829e69693213fa4d0cb9b84dcba0fa` (`receipts/rtxpro6000-fitq-rc-ff17165dc-qualify-20261208/README.md`).
- **Candidate:** `aktor-lab/TensorFold` branch `qwen4-fitq` @ `0eb16f752215f218d00e99f0331338bca3db3573`.
- **Build Mode & Static Kernel Audit (`ptxas -v`):** Both binaries compiled in identical `-Doptimize=safe` mode (`zig 0.17.0`, `nvcc 13.1.115`, `g++ 15.2.0`, `-Dsm=120`). Static `ptxas -v` audit across all 5 modified CUDA units (`fitq_rot.cu`, `fitq_pre.cu`, `route_rows.cu`, `flashnext_hc.cu`, `fitq_fuse.cu`; excluding 6 untouched pre-existing legacy `fitq_pre.cu` kernels `tf_fitq_pre4_mix_w3_out`, `tf_fitq_pre2_mix`, `tf_fitq_pre8_plain8_sums`, `tf_fitq_pre8_plain8`, `tf_fitq_pre2_plain8`, `tf_fitq_pre4_t5`): **`584` kernel entries checked, `0` spill stores, `0` spill loads, `0 B` stack frame**, `max_smem_bytes = 16,672 <= 101,376`, `0` violations.

| Asset | Identity | Size (Bytes) | Verified SHA-256 |
|---|---|---:|---|
| Baseline commit | `aktor-lab/TensorFold` `qwen4-fitq` @ `376c1fd8d36224edcb0d0465d6f608fb21c42d81` | — | — |
| Parent commit | `aktor-lab/TensorFold` `qwen4-fitq` @ `ff17165dc2829e69693213fa4d0cb9b84dcba0fa` | — | — |
| Candidate commit | `aktor-lab/TensorFold` `qwen4-fitq` @ `0eb16f752215f218d00e99f0331338bca3db3573` | — | — |
| Baseline binary (`sm_120`, `-Doptimize=safe`) | `tf-376c1fd8` (`nvcc 13.1.115`, `g++ 15.2.0`, `zig 0.17.0`) | `183,472,496` | `7c73583c589dd2a70958db31a5bc4acb2d9914d2e615030dc0163562dd9bc0fc` |
| Candidate binary (`sm_120`, `-Doptimize=safe`) | `tensorfold-native` (`0eb16f752`, matched toolchain) | `183,519,648` | `73fadccad70e1da7148414d893e822bbd241be4b411217186064057cd329ebcf` |
| Model pack (`FITQ 4.00 bpw`) | `Qwen4-35B-A3B-FITQ-4.00bpw/model.fitq` | `40,005,459,712` | `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a` |
| Pack profile config | `Qwen4-35B-A3B-FITQ-4.00bpw/config.json` | `3,831` | `14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba` |
| DFlash2 drafter (`FITQ 6.00 bpw`) | `Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw/drafter.fitq` | `455,691,840` | `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2` |
| Drafter config | `Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw/config.json` | `2,072` | `62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f` |

- **Clocks & Power (identical pre-run and post-run):** stock `600 W` power limit / `3,090 MHz` max SM clock (`stock: true`, no clock lock):
```json
{"lock_units": [], "power_limit_w": 600.0, "power_default_w": 600.0, "max_sm_mhz": 3090, "stock": true}
```

---

## 3. Exact Greedy Parity (`640/640` Tokens, `KL = 0.0`)

Greedy (`temperature=0`), exact integer token-ID comparison between candidate `0eb16f752` and baseline `376c1fd8d`:
- `plain_c1` (`4 x 40 = 160` tok): `4/4` exact (`0` mismatches)
- `plain_c8` (`8 x 20 = 160` tok): `8/8` exact (`0` mismatches)
- `df2_c1` (`4 x 40 = 160` tok): `4/4` exact (`0` mismatches)
- `df2_c8` (`8 x 20 = 160` tok): `8/8` exact (`0` mismatches)
- Cross-mode (`cand df2_c1 == base plain_c1`): `4/4` exact (`0` mismatches)
- Total: **`24/24` requests, `640/640` tokens exact (`KL = 0.0`)**, `0` CUDA graph capture failures.

---

## 4. Cold Nonce-Seeded ABBA (`0eb16f752` vs `376c1fd8d`, Stock `600 W / 3,090 MHz` Clocks)

Server flags: `--context 8192 --parallel 8 --no-thinking --prompt-cache-gib 0`, greedy (`temperature=0`), `A1 -> B1 -> B2 -> A2` (`run_seed=a41d453bd761c1fa`), `1,024`-token prompts (`c=1`: 3 reps x 400 tok; `c=4/8`: 2 reps x 200 tok/req).

### 4.1 Primary Unweighted Mean Summary (`prose` / `code` / `conv`)

| Regime | Stream Base (`A`) | Stream Cand (`B`) | **Stream Δ** | E2E Base (`A`) | E2E Cand (`B`) | **E2E Δ** | Primary Brackets |
|---|---:|---:|---:|---:|---:|---:|---|
| **`plain_c1`** | `190.072` | **`232.805`** | **`+22.48%`** | `185.281` | **`225.583`** | **`+21.75%`** | **3/3 `above`, 0 `below`** |
| **`plain_c4`** | `617.063` | **`747.534`** | **`+21.14%`** | `535.308` | **`646.054`** | **`+20.69%`** | **3/3 `above`, 0 `below`** |
| **`plain_c8`** | `1,100.146` | **`1,224.720`** | **`+11.32%`** | `873.485` | **`994.627`** | **`+13.87%`** | **2/3 `above`, 1 `overlap`, 0 `below`** |
| **`df2_c1`** | `258.618` | **`375.396`** | **`+45.15%`** | `248.553` | **`354.473`** | **`+42.61%`** | **3/3 `above`, 0 `below`** |
| **`df2_c4`** | `665.045` | **`827.504`** | **`+24.43%`** | `565.491` | **`689.703`** | **`+21.97%`** | **3/3 `above`, 0 `below`** |
| **`df2_c8`** | `1,007.799` | **`1,249.452`** | **`+23.98%`** | `804.546` | **`964.448`** | **`+19.88%`** | **3/3 `above`, 0 `below`** |

### 4.2 Per-Workload Breakdown (`prose`, `code`, `conv`, `structured` Gated Separately — `23/24` `above`, `1/24` `overlap`, `0/24` `below`)

| Cell | Base `A1 / A2` Stream | Cand `B1 / B2` Stream | **Stream Δ** | Bracket | Base E2E | Cand E2E | **E2E Δ** |
|---|---:|---:|---:|---|---:|---:|---:|
| `plain_c1__prose` | `190.48 / 189.73` | `232.83 / 232.98` | **`+22.52%`** | `above` | `185.32` | `225.67` | **`+21.78%`** |
| `plain_c1__code` | `190.54 / 189.86` | `232.82 / 232.81` | **`+22.41%`** | `above` | `185.36` | `225.59` | **`+21.71%`** |
| `plain_c1__conv` | `190.26 / 189.57` | `232.79 / 232.60` | **`+22.53%`** | `above` | `185.17` | `225.49` | **`+21.77%`** |
| `plain_c1__structured` *(info)* | `190.11 / 189.77` | `233.03 / 232.56` | **`+22.56%`** | `above` | `185.10` | `225.51` | **`+21.83%`** |
| `plain_c4__prose` | `614.52 / 617.31` | `746.73 / 741.72` | **`+20.83%`** | `above` | `526.96` | `643.30` | **`+22.08%`** |
| `plain_c4__code` | `620.08 / 617.87` | `753.06 / 744.29` | **`+20.95%`** | `above` | `540.49` | `647.12` | **`+19.73%`** |
| `plain_c4__conv` | `617.31 / 615.29` | `748.22 / 751.20` | **`+21.65%`** | `above` | `538.48` | `647.74` | **`+20.29%`** |
| `plain_c4__structured` *(info)* | `619.97 / 618.29` | `751.22 / 746.33` | **`+20.94%`** | `above` | `540.68` | `647.34` | **`+19.73%`** |
| `plain_c8__prose` | `1,100.67 / 1,095.98` | `1,070.95 / 1,202.01` | `+3.47%` | `overlap` | `871.61` | `978.35` | **`+12.25%`** |
| `plain_c8__code` | `1,093.10 / 1,084.87` | `1,258.41 / 1,260.08` | **`+15.63%`** | `above` | `866.26` | `996.40` | **`+15.02%`** |
| `plain_c8__conv` | `1,117.60 / 1,108.67` | `1,286.09 / 1,270.79` | **`+14.85%`** | `above` | `882.59` | `1,009.13` | **`+14.34%`** |
| `plain_c8__structured` *(info)* | `1,095.59 / 1,092.81` | `1,265.90 / 1,258.76` | **`+15.37%`** | `above` | `870.42` | `998.69` | **`+14.74%`** |
| `df2_c1__prose` | `208.14 / 202.12` | `292.67 / 290.44` | **`+42.13%`** | `above` | `199.08` | `279.49` | **`+40.39%`** |
| `df2_c1__code` | `315.18 / 329.33` | `439.93 / 475.14` | **`+41.98%`** | `above` | `307.14` | `427.30` | **`+39.12%`** |
| `df2_c1__conv` | `242.71 / 254.23` | `370.01 / 384.19` | **`+51.77%`** | `above` | `239.43` | `356.63` | **`+48.95%`** |
| `df2_c1__structured` *(info)* | `261.11 / 272.92` | `400.31 / 416.64` | **`+52.98%`** | `above` | `256.58` | `384.52` | **`+49.86%`** |
| `df2_c4__prose` | `567.71 / 577.93` | `669.64 / 661.10` | **`+16.16%`** | `above` | `496.86` | `575.25` | **`+15.78%`** |
| `df2_c4__code` | `756.88 / 767.73` | `1,027.20 / 1,006.21` | **`+33.37%`** | `above` | `635.34` | `819.75` | **`+29.03%`** |
| `df2_c4__conv` | `648.02 / 672.00` | `775.36 / 825.52` | **`+21.28%`** | `above` | `564.27` | `674.11` | **`+19.47%`** |
| `df2_c4__structured` *(info)* | `709.70 / 696.31` | `965.71 / 911.79` | **`+33.53%`** | `above` | `593.88` | `769.47` | **`+29.57%`** |
| `df2_c8__prose` | `826.11 / 933.91` | `1,061.61 / 1,064.25` | **`+20.79%`** | `above` | `742.18` | `852.74` | **`+14.90%`** |
| `df2_c8__code` | `1,182.82 / 1,098.29` | `1,417.91 / 1,473.97` | **`+26.78%`** | `above` | `874.75` | `1,078.42` | **`+23.28%`** |
| `df2_c8__conv` | `1,006.73 / 998.94` | `1,221.61 / 1,257.37` | **`+23.60%`** | `above` | `796.71` | `962.18` | **`+20.77%`** |
| `df2_c8__structured` *(info)* | `1,091.48 / 1,056.57` | `1,458.14 / 1,439.66` | **`+34.90%`** | `above` | `841.17` | `1,075.49` | **`+27.86%`** |

---

## 5. Prefill TTFT (`4K` / `32K`), Retrieval (`32K` / `128K`) & `c=64` Soak

### 5.1 Prefill TTFT ABBA (`4.00` bpw, `--context 131072 --parallel 1`)

| Prompt | Base TTFT (ms) | Cand TTFT (ms) | **TTFT Δ** | Base Prefill tok/s | Cand Prefill tok/s | **Prefill Δ** | Exact IDs |
|---|---:|---:|---:|---:|---:|---:|---|
| `4K` (`4,096` tok) | `205.25` | **`184.57`** | **`-10.08%`** | `19,955.8` | **`22,192.0`** | **`+11.21%`** | PASS |
| `32K` (`32,768` tok) | `1,657.74` | **`1,509.49`** | **`-8.94%`** | `19,766.7` | **`21,708.0`** | **`+9.82%`** | PASS |

### 5.2 Long-Context Needle Retrieval (`32K` & `128K`, `max_tokens=32`)

- **Result:** **`6/6` PASS**, **`6/6` exact token-ID match**, `0` graph failures.
- **`32K` (depths `0.1 / 0.5 / 0.9`):** `1.69 / 1.68 / 1.68 s -> 1.53 / 1.53 / 1.53 s`.
- **`128K` (depths `0.1 / 0.5 / 0.9`):** `6.56 / 6.52 / 6.54 s -> 5.96 / 5.98 / 5.99 s`.

### 5.3 Concurrent `c=64` Soak (`4.00` bpw, `8` rounds x `64` = `512` requests)

| Concurrency | Rounds | Requests OK | Errors | Mean Stream tok/s | Min / Max tok/s | Drift | CV | Graph Failures |
|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `c=64` | `8/8` | `512/512` | `0` | `1,114.25` | `1,048.42 / 1,200.13` | `+1.68%` | `5.12%` | `0` |
