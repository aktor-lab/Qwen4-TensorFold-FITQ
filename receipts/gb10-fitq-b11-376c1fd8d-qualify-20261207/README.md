# Consolidated Release-Gate Qualify — FITQ Head `376c1fd8d` (B11 on `251bf834c` = B5+B6+B10+B8) vs `b17dea4a8` on DGX Spark GB10 (`sm_121a`)

**Equal collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**Verdict: `KEEP` — RELEASE-READY** (`0` block findings; `1` drift-noise warning from a single cold-arm baseline `A1` spike on `dflash2 c=64 prose`, where head `156.85` tok/s still beats the warm `A2` arm `96.45` tok/s by `+62.62%`).

- **Asset & Clock Disclosure:** This DGX Spark GB10 ABBA and parity gate ran with the `39.61 GB` `4.00` bpw `out-r4096` pack (`sha256 60d1a7fe704768de15593fba3a6843761f949cba81a42430553e36c095d24071`) and the pinned `DFlash2-FITQ-6.00bpw` drafter (`47406efe…`), identical on both baseline `b17dea4a8` and candidate `376c1fd8d`. All runs used a **`2,200 MHz` GPU clock limit** (`nvidia-smi -lgc 300,2200`, max SM `3,003 MHz`, not stock clocks).
- **Exact Greedy Parity (`4.00` bpw, `plain` & `DFlash2-FITQ-6.00bpw`, `c=1/8/32/64`):**
  - Initial parity check: `640/640` tokens (`128` plain + `512` `DFlash2-FITQ-6.00bpw` across `prose`/`code`/`conv`/`structured`), **`0` mismatches**.
  - Consolidated qualify sweep: **`840/840` ABBA streams (`33,792/33,792` tokens across `c=1/8/32/64`)** + `2/2` prefill prompts (`32/32` tokens across `A1 == B1 == B2 == A2`), **`0` mismatches (`KL = 0.0`, `0/34,464` total checked tokens)**, **`0` CUDA decode graph failures** across all 13 server runs, `0` memory guard triggers.
- **Prefill TTFT ABBA (`~4K` & `~32K`, `4.00` bpw, `c=1 plain`):**
  - `~4K` (`3,128` tok): **`1,042.67 ms -> 703.18 ms`** (**`-32.56%` TTFT**, **`+48.28%` prefill tok/s**: `3,000.04 -> 4,448.40` tok/s), `0` parity mismatches.
  - `~32K` (`24,861` tok): **`8,376.80 ms -> 5,636.16 ms`** (**`-32.72%` TTFT**, **`+48.61%` prefill tok/s**: `2,968.13 -> 4,411.02` tok/s), `0` parity mismatches.
- **Throughput ABBA (`32/32` `(mode, c, workload)` cells on `4.00` bpw `out-r4096` + `DFlash2-FITQ-6.00bpw`, `c=1/8/32/64`):** Mean stream delta **`+58.50%`** across all 32 cells, **`32/32` positive E2E**, `0` regressions outside noise on any workload:
  - `plain c=1`: `-1.47%..+0.30%` stream (`+1.62%..+2.99%` E2E)
  - `plain c=8`: **`+68.67%..+116.92%`** stream (`+20.23%..+28.66%` E2E)
  - `plain c=32`: **`+64.92%..+70.40%`** stream (`+37.74%..+41.96%` E2E)
  - `plain c=64`: **`+71.38%..+75.90%`** stream (`+55.97%..+57.28%` E2E)
  - `dflash2 c=1`: `-0.43%..+0.48%` stream (**`+3.74%..+4.35%` E2E**)
  - `dflash2 c=8`: **`+68.71%..+103.57%`** stream (`+14.65%..+25.43%` E2E)
  - `dflash2 c=32`: **`+48.67%..+64.83%`** stream (`+30.20%..+38.34%` E2E)
  - `dflash2 c=64`: **`+71.42%..+118.99%`** stream (`+58.48%..+96.36%` E2E)
- **Concurrent `c=32` Soak (head `376c1fd8d`, `4.00` bpw `plain`):** `128/128` requests ok (`4/4` rounds cycling `prose`/`code`/`conv`/`structured`), **`0` errors**, **`0` graph failures**, **`1,307..1,466` nodes** (vs `1,507..1,608` on `b17dea4a8`), mean **`247.26` tok/s** (`237.25..255.26`).
- **`ptxas -v` (`flashnext_batch.cu` + `fitq_mix.cu`, `sm_121a`):** **`0` new spills** across all `94` kernels (`max_smem = 9,808 B <= 99 KiB`); all `5` spilled kernels (`fn_gdn_fused` 16B, `tf_fitq_moe_gu10_l3` 24B, `tf_fitq_moe_dnvm10` 28B, `tf_fitq_moe_dnm10` 20B, `tf_fitq_moe_gum10` 12B) are inherited unchanged from `b17dea4a8`, and all new B11 kernels have `0` spill stores / `0` spill loads.

## 1. Provenance & Pinned Assets

- **Target Hardware:** NVIDIA DGX Spark GB10 (`sm_121a`, 121 GiB unified memory) with a **`2,200 MHz` GPU clock limit** (`nvidia-smi -lgc 300,2200`, max SM `3,003 MHz`, not stock clocks).
- **Head Under Test:** `aktor-lab/TensorFold` branch `qwen4-fitq` @ `376c1fd8d36224edcb0d0465d6f608fb21c42d81` (B11 `c=1` HC fusion + MoE `u1` inline rotations + fused `.qwen4_moe` router stacked on `251bf834c` = B5+B6+B10+B8).
- **Baseline:** `aktor-lab/TensorFold` branch `qwen4-fitq` @ `b17dea4a8c864fee67eb439b9e57243137a7bea6`.
- **Sibling Arm:** RTX PRO 6000 (`sm_120`) `KEEP` (`receipts/rtxpro6000-fitq-b11-376c1fd8d-qualify-20261207/README.md`).
- **Build Mode:** Both `tf-b17dea4a` and `tf-376c1fd8` compiled in identical `-Doptimize=safe` mode (`zig 0.17.0`, `nvcc` CUDA `13.0.88` `Build cuda_13.0.r13.0/compiler.36424714_0`, `g++ 13.3.0`, `-Dsm=121a`).
- **Memory Guard:** `2.5 GiB` soft / `4 s` hold / `1.0 GiB` hard floor; `0` triggers across all runs.

| Asset | Identity | Size (Bytes) | Verified SHA-256 |
|---|---|---:|---|
| Baseline binary | `tf-b17dea4a` (`qwen4-fitq@b17dea4a8`, `sm_121a`, `-Doptimize=safe`) | `182,551,400` | `28b8c2dee26d00dfbee5a8c276518d4df2128fa244812b6a7044d7927444046f` |
| Head binary | `tf-376c1fd8` (`qwen4-fitq@376c1fd8d`, `sm_121a`, `-Doptimize=safe`) | `183,332,312` | `177624829b235be957493963e3da10af585478fb8b866da17808a7f3aa760c47` |
| FITQ 4.00 bpw pack | `model.fitq` (`out-r4096`, `39.61 GB`) | `39,611,841,216` | `60d1a7fe704768de15593fba3a6843761f949cba81a42430553e36c095d24071` |
| Pack profile | `config.json` (`out-r4096`) | `3,831` | `14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba` |
| DFlash2 drafter | `Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw/drafter.fitq` | `455,691,840` | `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2` |

- **Clocks (unaltered pre-run and post-run):** `2,200 MHz` GPU clock limit engaged (`nvidia-smi -lgc 300,2200`, `max_sm_mhz: 3003`, `stock: false`):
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
- **GPU Thermal / Clock Snapshots:** pre-run `305 MHz` idle / `51 C` / `5.14 W`; post-run `2,177 MHz` / `65 C` / `12.06 W` (`max_sm_mhz: 3003`, `2,200 MHz` clock limit engaged throughout).

## 2. Exact Greedy Parity & Decode Graph Integrity

- **Initial parity check:** `640/640` tokens (`128` plain + `512` `DFlash2-FITQ-6.00bpw` across `prose`/`code`/`conv`/`structured`), `0` mismatches, PASS.
- **Consolidated qualify sweep (`c=1/8/32/64`):** `840/840` ABBA streams (`33,792` tokens) + `2/2` prefill prompts (`32` tokens across all 4 arms), `0` mismatches (`KL = 0.0` on every cell; `0/34,464` total checked tokens).
- **CUDA Decode Graph Nodes (`0` failures across all 13 server runs):**
  - `plain` (`c=1..64`): baseline `1,507..1,608` (`21` captures) -> head **`1,307..1,466`** (`17` captures, `-200` min / `-142` max nodes via B11 HC fusion + fused router).
  - `prefill`: baseline `1,507..1,517` (`3` captures) -> head **`1,307..1,317`** (`3` captures).
  - `dflash2` (`c=1..64`): `19` captures (baseline) / `18` captures (head), `0` failures.
  - `soak` (`c=32` head): `1,307..1,466` (`5` captures, `0` failures).

## 3. Prefill TTFT ABBA (`~4K` & `~32K`, `4.00` bpw `plain`)

Server flags: `--backend cuda --no-update-check --drafter off --context 65536 --parallel 1 --no-thinking --prompt-cache-gib 0`, greedy (`temperature=0`, `ignore_eos=True`), 2 reps/arm, `max_tokens=16`, `prose`.

| Prompt | TTFT A (`A1`/`A2`) ms | TTFT B (`B1`/`B2`) ms | **TTFT Δ** | Prefill A tok/s | Prefill B tok/s | **Prefill Δ** | A Drift / B Spread | Exact |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `~4K` (`3,128` tok) | 1,042.67 (`1,043.09`/`1,042.25`) | 703.18 (`701.16`/`705.20`) | **-32.56%** | 3,000.04 | 4,448.40 | **+48.28%** | `-0.08%` / `+0.58%` | PASS |
| `~32K` (`24,861` tok) | 8,376.80 (`8,459.95`/`8,293.65`) | 5,636.16 (`5,634.91`/`5,637.42`) | **-32.72%** | 2,968.13 | 4,411.02 | **+48.61%** | `-1.97%` / `+0.04%` | PASS |

## 4. Throughput ABBA (`376c1fd8d` vs `b17dea4a8`, FITQ `4.00` bpw `out-r4096` + `DFlash2-FITQ-6.00bpw`, `sm_121a`)

Interleaved `A1 -> B1 -> B2 -> A2` per mode (`--parallel 64 --no-thinking --prompt-cache-gib 0`, `--context 4096` for `plain` and `--context 2048` for `dflash2` to fit `64` streams within GB10 unified-memory budget, `~1,024`-token prompts, `128` tok at `c=1`, `64` tok at `c=8`, `48` tok at `c=32`, `32` tok at `c=64`), gating `prose`, `code`, `conv`, and `structured` separately.

| Mode / `c` | Workload | Stream A (`A1`/`A2`) tok/s | Stream B (`B1`/`B2`) tok/s | **Stream Δ** | Sep | A Drift / B Spread | E2E A tok/s | E2E B tok/s | **E2E Δ** | Exact |
|---|---|---:|---:|---:|---|---|---:|---:|---:|---|
| `plain c=1` | `prose` | 54.71 (`53.45`/`55.97`) | 54.83 (`55.01`/`54.65`) | **+0.21%** | `overlap` | `+4.71%` / `-0.65%` | 49.12 | 50.57 | **+2.94%** | PASS |
| `plain c=1` | `code` | 54.68 (`53.40`/`55.96`) | 54.84 (`55.05`/`54.63`) | **+0.30%** | `overlap` | `+4.81%` / `-0.76%` | 49.06 | 50.53 | **+2.99%** | PASS |
| `plain c=1` | `conv` | 55.18 (`54.42`/`55.93`) | 54.77 (`55.00`/`54.53`) | **-0.74%** | `overlap` | `+2.77%` / `-0.86%` | 49.12 | 50.27 | **+2.36%** | PASS |
| `plain c=1` | `structured` | 55.58 (`54.46`/`56.69`) | 54.76 (`54.99`/`54.54`) | **-1.47%** | `overlap` | `+4.09%` / `-0.82%` | 49.63 | 50.43 | **+1.62%** | PASS |
| `plain c=8` | `prose` | 148.52 (`146.16`/`150.88`) | 250.51 (`293.94`/`207.07`) | **+68.67%** | `above` | `+3.23%` / `-29.55%` | 129.33 | 158.49 | **+22.54%** | PASS |
| `plain c=8` | `code` | 150.89 (`149.68`/`152.09`) | 295.82 (`300.44`/`291.21`) | **+96.06%** | `above` | `+1.61%` / `-3.07%` | 131.75 | 163.88 | **+24.39%** | PASS |
| `plain c=8` | `conv` | 149.15 (`146.96`/`151.33`) | 323.53 (`329.62`/`317.43`) | **+116.92%** | `above` | `+2.98%` / `-3.70%` | 130.18 | 156.51 | **+20.23%** | PASS |
| `plain c=8` | `structured` | 151.40 (`151.42`/`151.39`) | 301.93 (`306.85`/`297.00`) | **+99.42%** | `above` | `-0.02%` / `-3.21%` | 132.18 | 170.06 | **+28.66%** | PASS |
| `plain c=32` | `prose` | 148.86 (`148.90`/`148.83`) | 245.50 (`238.14`/`252.87`) | **+64.92%** | `above` | `-0.04%` / `+6.19%` | 141.87 | 195.41 | **+37.74%** | PASS |
| `plain c=32` | `code` | 149.05 (`149.53`/`148.56`) | 250.84 (`254.60`/`247.09`) | **+68.30%** | `above` | `-0.65%` / `-2.95%` | 142.19 | 196.54 | **+38.22%** | PASS |
| `plain c=32` | `conv` | 139.71 (`139.80`/`139.62`) | 238.07 (`238.27`/`237.87`) | **+70.40%** | `above` | `-0.12%` / `-0.17%` | 133.54 | 189.57 | **+41.96%** | PASS |
| `plain c=32` | `structured` | 146.84 (`146.61`/`147.06`) | 246.55 (`244.19`/`248.90`) | **+67.90%** | `above` | `+0.31%` / `+1.93%` | 140.14 | 197.46 | **+40.90%** | PASS |
| `plain c=64` | `prose` | 102.25 (`101.79`/`102.70`) | 179.53 (`179.44`/`179.62`) | **+75.58%** | `above` | `+0.90%` / `+0.10%` | 99.77 | 156.92 | **+57.28%** | PASS |
| `plain c=64` | `code` | 102.21 (`102.17`/`102.25`) | 179.79 (`179.25`/`180.34`) | **+75.90%** | `above` | `+0.08%` / `+0.61%` | 99.72 | 155.54 | **+55.97%** | PASS |
| `plain c=64` | `conv` | 93.87 (`93.77`/`93.96`) | 160.87 (`163.16`/`158.57`) | **+71.38%** | `above` | `+0.20%` / `-2.81%` | 91.72 | 144.25 | **+57.27%** | PASS |
| `plain c=64` | `structured` | 101.56 (`101.62`/`101.51`) | 176.51 (`176.30`/`176.72`) | **+73.79%** | `above` | `-0.11%` / `+0.24%` | 99.11 | 154.72 | **+56.12%** | PASS |
| `dflash2 c=1` | `prose` | 67.20 (`67.65`/`66.74`) | 67.52 (`67.61`/`67.43`) | **+0.48%** | `overlap` | `-1.35%` / `-0.25%` | 58.77 | 60.97 | **+3.74%** | PASS |
| `dflash2 c=1` | `code` | 83.96 (`84.47`/`83.45`) | 83.60 (`83.19`/`84.01`) | **-0.43%** | `overlap` | `-1.21%` / `+0.99%` | 70.88 | 73.62 | **+3.87%** | PASS |
| `dflash2 c=1` | `conv` | 67.97 (`68.52`/`67.41`) | 68.16 (`68.23`/`68.08`) | **+0.28%** | `overlap` | `-1.62%` / `-0.23%` | 58.84 | 61.15 | **+3.93%** | PASS |
| `dflash2 c=1` | `structured` | 79.70 (`80.16`/`79.23`) | 80.05 (`80.13`/`79.96`) | **+0.44%** | `overlap` | `-1.16%` / `-0.21%` | 67.83 | 70.78 | **+4.35%** | PASS |
| `dflash2 c=8` | `prose` | 140.97 (`141.91`/`140.04`) | 246.74 (`245.48`/`247.99`) | **+75.02%** | `above` | `-1.31%` / `+1.02%` | 122.36 | 140.28 | **+14.65%** | PASS |
| `dflash2 c=8` | `code` | 146.96 (`144.13`/`149.79`) | 247.93 (`229.71`/`266.16`) | **+68.71%** | `above` | `+3.92%` / `+15.87%` | 128.27 | 158.43 | **+23.51%** | PASS |
| `dflash2 c=8` | `conv` | 152.22 (`151.71`/`152.74`) | 309.88 (`315.86`/`303.91`) | **+103.57%** | `above` | `+0.68%` / `-3.78%` | 131.69 | 152.82 | **+16.05%** | PASS |
| `dflash2 c=8` | `structured` | 155.12 (`155.68`/`154.57`) | 300.51 (`298.48`/`302.55`) | **+93.72%** | `above` | `-0.71%` / `+1.36%` | 134.03 | 168.12 | **+25.43%** | PASS |
| `dflash2 c=32` | `prose` | 135.43 (`135.14`/`135.72`) | 201.34 (`190.32`/`212.37`) | **+48.67%** | `above` | `+0.43%` / `+11.59%` | 129.40 | 169.56 | **+31.04%** | PASS |
| `dflash2 c=32` | `code` | 134.45 (`134.43`/`134.47`) | 211.71 (`211.40`/`212.01`) | **+57.46%** | `above` | `+0.03%` / `+0.29%` | 128.44 | 167.22 | **+30.20%** | PASS |
| `dflash2 c=32` | `conv` | 132.71 (`132.43`/`132.99`) | 218.76 (`219.60`/`217.91`) | **+64.83%** | `above` | `+0.42%` / `-0.77%` | 126.79 | 173.81 | **+37.09%** | PASS |
| `dflash2 c=32` | `structured` | 139.78 (`139.39`/`140.17`) | 225.48 (`219.83`/`231.12`) | **+61.31%** | `above` | `+0.56%` / `+5.14%` | 133.35 | 184.49 | **+38.34%** | PASS |
| `dflash2 c=64` | `prose` | 71.63 (`46.80`/`96.45`) | 156.85 (`156.30`/`157.40`) | **+118.99%** | `above` | `+106.10%` / `+0.70%` | 70.14 | 137.72 | **+96.36%** | PASS |
| `dflash2 c=64` | `code` | 84.91 (`74.91`/`94.90`) | 155.82 (`156.01`/`155.63`) | **+83.52%** | `above` | `+26.69%` / `-0.24%` | 80.91 | 137.07 | **+69.40%** | PASS |
| `dflash2 c=64` | `conv` | 85.89 (`81.00`/`90.79`) | 151.45 (`151.20`/`151.69`) | **+76.32%** | `above` | `+12.08%` / `+0.33%` | 80.44 | 134.60 | **+67.34%** | PASS |
| `dflash2 c=64` | `structured` | 94.21 (`90.41`/`98.01`) | 161.50 (`162.03`/`160.97`) | **+71.42%** | `above` | `+8.41%` / `-0.66%` | 90.01 | 142.66 | **+58.48%** | PASS |

*Note on `dflash2 c=64` cold-arm `A1` drift:* A single drift-noise warning (`0` blocks) was triggered solely by the cold first `A1` arm of `dflash2 c=64 prose` (`46.80` vs warm `A2=96.45`). Comparing head (`156.85`, B spread `+0.70%`) against the warm `A2` arm alone still shows **`+62.62%`** stream speedup, consistent with `c=64` `code`/`conv`/`structured` (`+71.42%..+83.52%`) and `plain c=64` (`+71.38%..+75.90%`).

## 5. Concurrent `c=32` Soak (Head `376c1fd8d`, `4.00` bpw `plain`)

| Concurrency | Rounds | Requests OK | Errors | Mean Stream tok/s | Min / Max tok/s | Graph Nodes | Graph Failures |
|---:|---:|---:|---:|---:|---|---|---:|
| `c=32` | `4/4` | `128/128` | `0` | `247.26` | `237.25` / `255.26` | `1,307..1,466` (`5` captures) | **`0`** |

## 6. Summary of Optimizations Verified

Stacking B11 (`376c1fd8d`: fused HC readout/wbn, MoE `u1` inline `rot_2048`/`rot_512`, and fused `.qwen4_moe` router) onto `251bf834c` (B10 64-lane batch expansion + B8 48 KiB `promptCompact direct_w3`) shrinks the `sm_121a` CUDA decode graph from `1,507..1,608` nodes (`b17dea4a8`) to **`1,307..1,466` nodes** (`-200` min / `-142` max nodes), cuts `~4K`/`~32K` prefill TTFT by **`-32.56% / -32.72%`** (`+48.28% / +48.61%` prefill tok/s), lifts `c=8/32/64` aggregate throughput by **`+48.67%..+118.99%`** across both `plain` and `DFlash2-FITQ-6.00bpw` (`+58.50%` mean across all 32 cells, `32/32` positive E2E, `247.26` tok/s `c=32` soak), and maintains bit-exact greedy parity (`0/34,464` token mismatches across `c=1..64`) with `0` new `ptxas` spills.
