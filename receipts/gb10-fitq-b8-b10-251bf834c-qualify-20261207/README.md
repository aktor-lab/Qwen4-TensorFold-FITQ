# Consolidated Release-Gate Qualify — FITQ Head `251bf834c` (B10+B8) vs `b17dea4a8` (B5+B6) on DGX Spark GB10 (`sm_121a`)

**Equal collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**Verdict: `KEEP` — RELEASE-READY** (`0` block findings).

- **Asset disclosure:** This DGX Spark GB10 ABBA and parity gate ran with a `39.61 GB` `4.00` bpw `out-r4096` pack (`60d1a7fe…`) and the public `RadixArk/Qwen4-35B-A3B-Dflash2` BF16 drafter (`50dd263e…`, `790 MB`), identical on both baseline `b17dea4a` and candidate `251bf834`. All runs used a **`2,200 MHz` GPU clock limit** (`nvidia-smi -lgc 300,2200`, not stock clocks).
- **Exact Greedy Parity (`4.00` bpw, `plain` & `dflash2`, `c=1/8/32`):**
  - Initial parity check: `640/640` tokens (`128` plain + `512` DFlash2 across `prose`/`code`/`conv`/`structured`), **`0` mismatches**.
  - Consolidated qualify sweep: `328/328` ABBA streams (`17,408/17,408` tokens) + `2/2` prefill prompts (`32/32` tokens across `A1 == B1 == B2 == A2`), **`0` mismatches (`KL = 0.0`)** across `18,080` total checked tokens, `0` CUDA decode graph failures across all 13 server runs, `0` memory guard triggers.
- **Prefill TTFT ABBA (`~4K` & `~32K`, `4.00` bpw, `c=1 plain`, B8 48 KiB `promptCompact direct_w3`):**
  - `~4K` (`3,128` tok): **`1,043.66 ms -> 735.83 ms`** (**`-29.50%` TTFT**, **`+41.83%` prefill tok/s**: `2,997.21 -> 4,250.99` tok/s), `0` parity mismatches.
  - `~32K` (`24,861` tok): **`8,294.98 ms -> 5,942.64 ms`** (**`-28.36%` TTFT**, **`+39.58%` prefill tok/s**: `2,997.12 -> 4,183.51` tok/s), `0` parity mismatches.
- **Throughput ABBA (`24/24` `(mode, c, workload)` cells on `4.00` bpw + BF16 DFlash2):** Mean stream delta **`+46.30%`** across all 24 cells, with zero regressions outside noise on any workload:
  - `plain c=1`: `-0.28%..+1.22%` stream (`+2.40%..+3.93%` E2E)
  - `plain c=8`: **`+73.33%..+111.52%`** stream (`+21.97%..+24.76%` E2E)
  - `plain c=32`: **`+60.28%..+65.00%`** stream (`+34.98%..+36.15%` E2E)
  - `dflash2 c=1`: `-0.50%..-0.20%` stream (**`+2.59%..+3.30%` E2E** via B8 prefill)
  - `dflash2 c=8`: **`+49.51%..+92.67%`** stream (`+16.85%..+23.04%` E2E)
  - `dflash2 c=32`: **`+44.85%..+55.23%`** stream (`+29.58%..+34.10%` E2E)
- **Concurrent `c=32` Soak (head `251bf834c`, `4.00` bpw `plain`):** `128/128` requests ok (`4/4` rounds cycling `prose`/`code`/`conv`/`structured`), **`0` errors**, **`0` graph failures**, `1,507..1,546` nodes, mean **`236.16` tok/s** (`226.25..245.83`).
- **`ptxas -v` (`flashnext_batch.cu`, `sm_121a`):** Bit-for-bit identical register/spill/smem profile to `b17dea4a8` — **`0` new spills** (only pre-existing `16` bytes spill stores/loads in `fn_gdn_fused` inherited unchanged from `b17dea4a8`).

## 1. Provenance & Pinned Assets

- **Target Hardware:** NVIDIA DGX Spark GB10 (`sm_121a`, 121 GiB unified memory) with a **`2,200 MHz` GPU clock limit** (`nvidia-smi -lgc 300,2200`, not stock clocks).
- **Head Under Test:** `aktor-lab/TensorFold` branch `qwen4-fitq` @ `251bf834c841c1e06e90e930e3c2c1438dc12add` (stacked B10 64-lane `round_streams`/`attn_lanes`/`PleLanes` + `vm10MaxRows=64`, VRAM-fitted multi-stream prefill chunk up to `8192`, DFlash2 default `plain_streams=5`, and B8 48 KiB `promptCompact direct_w3` prefill on 99 KiB Blackwell GPUs).
- **Baseline:** `aktor-lab/TensorFold` branch `qwen4-fitq` @ `b17dea4a8c864fee67eb439b9e57243137a7bea6`.
- **Sibling Arm:** RTX PRO 6000 (`sm_120`) `KEEP` (`receipts/rtxpro6000-fitq-b8-b10-251bf834c-qualify-20261207/README.md`).
- **Build Mode:** Both `tf-b17dea4a` and `tf-251bf834` compiled in identical `-Doptimize=safe` mode (`zig 0.17.0`, `nvcc` CUDA `13.0` `Build cuda_13.0.r13.0/compiler.36424714_0`, `-Dsm=121a`).
- **Memory Guard:** `2.5 GiB` soft / `4 s` hold / `1.0 GiB` hard floor; `0` triggers across all runs.

| Asset | Identity | Size (Bytes) | Verified SHA-256 |
|---|---|---:|---|
| Baseline binary | `tf-b17dea4a` (`qwen4-fitq@b17dea4a8`, `sm_121a`, `-Doptimize=safe`) | `182,551,400` | `28b8c2dee26d00dfbee5a8c276518d4df2128fa244812b6a7044d7927444046f` |
| Head binary | `tf-251bf834` (`qwen4-fitq@251bf834c`, `sm_121a`, `-Doptimize=safe`) | `182,793,384` | `e08f8cb4fdd505a5b32caa7de3036f93d85a34fdbc4e62d759f7c27bf29b8220` |
| FITQ 4.00 bpw pack | `model.fitq` (`out-r4096`, `39.61 GB`) | `39,611,841,216` | `60d1a7fe704768de15593fba3a6843761f949cba81a42430553e36c095d24071` |
| Pack profile | `config.json` (`out-r4096`) | `3,831` | `14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba` |
| DFlash2 drafter | `RadixArk/Qwen4-35B-A3B-Dflash2` (`model.safetensors`, BF16) | `790,326,352` | `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d` |

- **Clocks (unaltered pre-run and post-run):** `2,200 MHz` GPU clock limit engaged (`nvidia-smi -lgc 300,2200`, `stock: false`):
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
- **GPU Thermal / Clock Snapshots:** pre-run `208 MHz` idle / `45 C` / `4.83 W`; post-run `2184 MHz` / `65 C` / `12.10 W` (`max_sm_mhz: 3003`, `2,200 MHz` clock limit engaged throughout).

## 2. Exact Greedy Parity & Decode Graph Integrity

- **Initial parity check:** `640/640` tokens (`128` plain + `512` DFlash2 across `prose`/`code`/`conv`/`structured`), `0` mismatches, PASS.
- **Consolidated qualify sweep:** `328/328` ABBA streams (`17,408` tokens) + `2/2` prefill prompts (`32` tokens across all 4 arms), `0` mismatches (`KL = 0.0` on every cell; `18,080` total checked tokens).
- **CUDA Decode Graph Nodes (`0` failures across all 13 server runs):**
  - `plain`: baseline `1,507..1,608` (`13` captures) -> head **`1,507..1,546`** (`13` captures, `-62` max nodes at `c=32`).
  - `prefill`: `1,507..1,517` (`3` captures) on both baseline and head.
  - `soak` (`c=32` head): `1,507..1,546` (`5` captures, `0` failures).

## 3. Prefill TTFT ABBA (`~4K` & `~32K`, `4.00` bpw `plain`)

Server flags: `--backend cuda --no-update-check --drafter off --context 65536 --parallel 1 --no-thinking --prompt-cache-gib 0`, greedy (`temperature=0`, `ignore_eos=True`), 2 reps/arm, `max_tokens=16`, `prose`.

| Prompt | TTFT A (`A1`/`A2`) ms | TTFT B (`B1`/`B2`) ms | **TTFT Δ** | Prefill A tok/s | Prefill B tok/s | **Prefill Δ** | A Drift / B Spread | Exact |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `~4K` (`3,128` tok) | 1,043.66 (`1,040.86`/`1,046.46`) | 735.83 (`735.94`/`735.72`) | **-29.50%** | 2,997.21 | 4,250.99 | **+41.83%** | `+0.54%` / `-0.03%` | PASS |
| `~32K` (`24,861` tok) | 8,294.98 (`8,294.10`/`8,295.85`) | 5,942.64 (`5,934.26`/`5,951.02`) | **-28.36%** | 2,997.12 | 4,183.51 | **+39.58%** | `+0.02%` / `+0.28%` | PASS |

## 4. Throughput ABBA (`251bf834c` vs `b17dea4a8`, FITQ `4.00` bpw `out-r4096` + BF16 DFlash2, `sm_121a`)

Interleaved `A1 -> B1 -> B2 -> A2` per mode (`--context 8192 --parallel 32 --no-thinking --prompt-cache-gib 0`, `~1,024`-token prompts, `128` tok at `c=1`, `64` tok at `c=8`, `48` tok at `c=32`), gating `prose`, `code`, `conv`, and `structured` separately.

| Mode / `c` | Workload | Stream A (`A1`/`A2`) tok/s | Stream B (`B1`/`B2`) tok/s | **Stream Δ** | Sep | A Drift / B Spread | E2E A tok/s | E2E B tok/s | **E2E Δ** | Exact |
|---|---|---:|---:|---:|---|---|---:|---:|---:|---|
| `plain c=1` | `prose` | 54.95 (`54.47`/`55.42`) | 54.96 (`55.35`/`54.57`) | **+0.03%** | `overlap` | `+1.73%` / `-1.40%` | 49.28 | 50.57 | **+2.62%** | PASS |
| `plain c=1` | `code` | 54.95 (`54.48`/`55.42`) | 54.80 (`55.14`/`54.46`) | **-0.28%** | `overlap` | `+1.72%` / `-1.24%` | 49.24 | 50.42 | **+2.40%** | PASS |
| `plain c=1` | `conv` | 54.93 (`54.46`/`55.40`) | 55.60 (`55.27`/`55.93`) | **+1.22%** | `overlap` | `+1.72%` / `+1.19%` | 48.90 | 50.82 | **+3.93%** | PASS |
| `plain c=1` | `structured` | 54.91 (`54.54`/`55.28`) | 54.86 (`55.23`/`54.49`) | **-0.10%** | `overlap` | `+1.36%` / `-1.34%` | 49.11 | 50.43 | **+2.68%** | PASS |
| `plain c=8` | `prose` | 150.46 (`150.29`/`150.64`) | 260.79 (`288.71`/`232.87`) | **+73.33%** | `above` | `+0.23%` / `-19.34%` | 130.92 | 159.67 | **+21.97%** | PASS |
| `plain c=8` | `code` | 150.56 (`149.73`/`151.38`) | 289.54 (`293.76`/`285.33`) | **+92.31%** | `above` | `+1.10%` / `-2.87%` | 131.42 | 162.48 | **+23.64%** | PASS |
| `plain c=8` | `conv` | 149.79 (`148.76`/`150.83`) | 316.84 (`322.30`/`311.37`) | **+111.52%** | `above` | `+1.39%` / `-3.39%` | 130.50 | 162.82 | **+24.76%** | PASS |
| `plain c=8` | `structured` | 151.07 (`150.09`/`152.06`) | 294.92 (`299.48`/`290.37`) | **+95.22%** | `above` | `+1.31%` / `-3.04%` | 131.67 | 162.65 | **+23.53%** | PASS |
| `plain c=32` | `prose` | 148.64 (`148.84`/`148.44`) | 244.20 (`245.75`/`242.64`) | **+64.29%** | `above` | `-0.27%` / `-1.26%` | 141.72 | 191.28 | **+34.98%** | PASS |
| `plain c=32` | `code` | 148.60 (`148.60`/`148.60`) | 245.19 (`245.58`/`244.80`) | **+65.00%** | `above` | `+0.00%` / `-0.32%` | 141.77 | 192.15 | **+35.53%** | PASS |
| `plain c=32` | `conv` | 139.30 (`139.27`/`139.33`) | 229.01 (`229.81`/`228.21`) | **+64.40%** | `above` | `+0.04%` / `-0.70%` | 133.14 | 181.28 | **+36.15%** | PASS |
| `plain c=32` | `structured` | 146.50 (`146.34`/`146.66`) | 234.81 (`229.62`/`240.00`) | **+60.28%** | `above` | `+0.21%` / `+4.52%` | 139.81 | 189.14 | **+35.28%** | PASS |
| `dflash2 c=1` | `prose` | 63.96 (`63.91`/`64.01`) | 63.68 (`63.79`/`63.56`) | **-0.45%** | `below` | `+0.17%` / `-0.35%` | 56.24 | 57.70 | **+2.59%** | PASS |
| `dflash2 c=1` | `code` | 80.04 (`79.81`/`80.26`) | 79.63 (`79.82`/`79.45`) | **-0.50%** | `overlap` | `+0.56%` / `-0.47%` | 68.09 | 70.33 | **+3.30%** | PASS |
| `dflash2 c=1` | `conv` | 64.85 (`64.65`/`65.05`) | 64.72 (`64.94`/`64.49`) | **-0.20%** | `overlap` | `+0.61%` / `-0.68%` | 56.46 | 58.21 | **+3.09%** | PASS |
| `dflash2 c=1` | `structured` | 75.83 (`75.62`/`76.04`) | 75.55 (`75.77`/`75.32`) | **-0.37%** | `overlap` | `+0.56%` / `-0.60%` | 64.94 | 67.07 | **+3.28%** | PASS |
| `dflash2 c=8` | `prose` | 140.51 (`141.68`/`139.34`) | 210.07 (`178.99`/`241.16`) | **+49.51%** | `above` | `-1.65%` / `+34.74%` | 121.98 | 142.53 | **+16.85%** | PASS |
| `dflash2 c=8` | `code` | 143.63 (`141.79`/`145.47`) | 249.64 (`244.10`/`255.18`) | **+73.81%** | `above` | `+2.60%` / `+4.54%` | 125.33 | 148.08 | **+18.16%** | PASS |
| `dflash2 c=8` | `conv` | 146.00 (`144.96`/`147.03`) | 245.00 (`301.56`/`188.45`) | **+67.81%** | `above` | `+1.43%` / `-37.51%` | 126.77 | 155.97 | **+23.04%** | PASS |
| `dflash2 c=8` | `structured` | 151.28 (`149.86`/`152.71`) | 291.47 (`286.72`/`296.22`) | **+92.67%** | `above` | `+1.91%` / `+3.31%` | 131.06 | 160.73 | **+22.64%** | PASS |
| `dflash2 c=32` | `prose` | 133.86 (`134.12`/`133.60`) | 193.89 (`205.04`/`182.75`) | **+44.85%** | `above` | `-0.39%` / `-10.87%` | 127.88 | 165.70 | **+29.58%** | PASS |
| `dflash2 c=32` | `code` | 132.73 (`132.66`/`132.80`) | 195.00 (`199.47`/`190.54`) | **+46.91%** | `above` | `+0.11%` / `-4.48%` | 126.90 | 165.60 | **+30.50%** | PASS |
| `dflash2 c=32` | `conv` | 131.05 (`130.77`/`131.32`) | 203.42 (`208.88`/`197.96`) | **+55.23%** | `above` | `+0.42%` / `-5.23%` | 125.27 | 167.99 | **+34.10%** | PASS |
| `dflash2 c=32` | `structured` | 139.39 (`139.30`/`139.47`) | 215.62 (`220.22`/`211.03`) | **+54.70%** | `above` | `+0.12%` / `-4.17%` | 132.93 | 175.97 | **+32.38%** | PASS |

## 5. Concurrent `c=32` Soak (Head `251bf834c`, `4.00` bpw `plain`)

| Concurrency | Rounds | Requests OK | Errors | Mean Stream tok/s | Min / Max tok/s | Graph Nodes | Graph Failures |
|---:|---:|---:|---:|---:|---|---|---:|
| `c=32` | `4/4` | `128/128` | `0` | `236.16` | `226.25` / `245.83` | `1,507..1,546` (`5` captures) | **`0`** |

## 6. Summary of Optimizations Verified

- **B10 (`round_streams`/`attn_lanes`/`PleLanes` = 64 + `vm10MaxRows=64`, VRAM-fitted multi-stream prefill chunk up to `8192`, DFlash2 default `plain_streams=5`):** delivers **`+44.85%..+111.52%`** aggregate stream throughput gains across `c=8` and `c=32` on both `plain` and `dflash2` while shrinking max decode graph size from `1,608` to `1,546` nodes (`-62` nodes).
- **B8 (48 KiB `promptCompact direct_w3` prefill on 99 KiB Blackwell GPUs):** switches `sm_121a` prefill from 128-row `decodeChunked` fallback to 48 KiB `promptCompact direct_w3`, cutting `~4K`/`~32K` TTFT by **`-29.50% / -28.36%`** (`+41.83% / +39.58%` prefill tok/s) and lifting `c=1` E2E throughput by **`+2.40%..+3.93%`** across all four workloads with bit-exact greedy parity (`0` mismatches across `18,080` checked tokens).
