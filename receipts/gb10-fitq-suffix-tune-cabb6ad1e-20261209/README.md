# DGX Spark GB10 (`sm_121`) — FITQ `cabb6ad1e` `TF_DFLASH2_SUFFIX=1` Matcher Tuning Verification (`4.00 bpw` Pack `4067a980`)

- **Verdict:** `PASS` — clean zero-conflict cherry-pick `cabb6ad1e` atop `ce031fa2f` verified on NVIDIA DGX Spark GB10 (`sm_121`) against canonical FITQ 4.00 bpw pack `4067a980` and pinned `DFlash2-FITQ-6.00bpw` drafter `47406efe`: **`KL = 0.0`** with `0` mismatches across `2,024` completion tokens/arm × `7` server arms, **`0%`** OFF-path overhead (`-0.20%` cold, `-0.01%` structured, `+0.51%` all), **`+20.43%`** on `structured_json_repeat` (`635.50 tok/s`, `+5.24%` vs `ce031fa2f` ON, `10.08x` vs plain), **`+13.18%`** on `structured`, **`+15.57%`** on `code_edit_rename` (`556.20 tok/s`, `8.76x` vs plain), **`+1.18%`** `cold_conv` recovery vs `ce031fa2f` ON, and Tier-2 exact parity gate `PASS`.
- **Collaborators:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`) — equal co-authors
- **Engine (`aktor-lab/TensorFold`, branch `qwen4-fitq`):**
  - Parent commit: `ce031fa2f7de1328e130b5156f2ced8bc6040b49` (`qwen4-fitq` `--vision` pin)
  - Active commit: `cabb6ad1ec66ba842115a54a1b49deb089934205` (host-only `TF_DFLASH2_SUFFIX=1` matcher tuning in `zig/src/families/flashnext/drafts.zig`, `+37/-6`: `WAYS=16`, `DEFAULT_MIN_MATCH=6`, `DEFAULT_MAX_MATCH=128`, 5-bucket `>=48` prior `q=0.985`; zero `.cu` / CUDA kernel changes)
  - Unit tests: `zig test zig/src/families/flashnext/drafts.zig` — `9/9 PASS`
- **Hardware:** NVIDIA DGX Spark GB10 (`sm_121`, 48 SMs, 121 GiB unified memory, `116.5 GiB` available, `0` other GPU processes).
- **Date:** 2026-12-09

---

## 1. Asset Provenance & Exact Clock State

| Asset | Identifier | Size (Bytes) | SHA-256 |
| --- | --- | ---: | --- |
| Model pack (`FITQ 4.00 bpw r4096`) | `Qwen4-35B-A3B-FITQ-4.00bpw/model.fitq` | `40,005,459,712` | `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a` |
| Model config | `Qwen4-35B-A3B-FITQ-4.00bpw/config.json` | `3,831` | `14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba` |
| DFlash2 drafter (`FITQ 6.00 bpw`) | `Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw/drafter.fitq` | `455,691,840` | `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2` |
| Baseline binary (`ce031fa2f`, `sm_121`) | `tensorfold-native` (`-Doptimize=safe -Dsm=121`) | `185,182,432` | `92f444063f45d8cf12e9364a8b98409144aa39c4e3eab9f6ff12e39a74a8fdf2` |
| Candidate binary (`cabb6ad1e`, `sm_121`) | `tensorfold-native` (`-Doptimize=safe -Dsm=121`) | `185,181,448` | `36bfc11aee5d6efef0447d5ad2c4cb2b326089156bd0e07b025ba8b83e2fa381` |

- **Serving flags (`--bench` OFF, serving preset ON):** `serve <MODEL_DIR> --host 127.0.0.1 --port 18832 --drafter <DRAFTER_DIR> --context 8192 --prompt-cache-gib 0 --no-thinking`
- **Clock disclosure (`stock: false`):** Sustained `2,200 MHz` GPU clock limit via `nvidia-smi -lgc 0,2200` (max boost `3,003 MHz`; not stock clocks).
  - Run pre: `NVIDIA GB10, 208 MHz, 3003 MHz, 3.67 W, 47 C, 0 %`
  - Run post: `NVIDIA GB10, 253 MHz, 3003 MHz, 7.45 W, 57 C, 0 %`

---

## 2. Exact Parity (`KL = 0.0`), Cold ABBA & Tier-2 Gate Results (`sm_121`)

- **Greedy Parity (`temperature=0`, `seed=0`, `2,024` completion tokens/arm × `7` arms):** **`0` mismatches (`KL = 0.0`)**.
- **Tier-2 Exact Parity Gate (`--parity-first`, `--quality-mode exact`, `--parity-tokens 512`):** **`PASS`** (`2,430/2,430` chars exact match on `spec_0` & `spec_8`, toolchain match, parity budget ok).

| Workload (`category`) | Plain (`--no-drafts`) | `ce031fa2f` OFF | `ce031fa2f` ON (old) | `cabb6ad1e` OFF | `cabb6ad1e` ON (tuned) | `cabb6ad1e` ON vs Base OFF | `cabb6ad1e` ON vs Old ON | `cabb6ad1e` OFF vs Base OFF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cold_prose` (`prose`) | `63.89` | `94.42` | `93.49` | `93.68` | **`94.54`** | `+0.13%` | `+1.12%` | `-0.78%` |
| `cold_code` (`code`) | `63.80` | `113.45` | `113.03` | `114.37` | **`112.72`** | `-0.64%` | `-0.27%` | `+0.81%` |
| `cold_conv` (`conv`) | `63.59` | `102.22` | `100.85` | `101.44` | **`102.04`** | `-0.18%` | **`+1.18%`** | `-0.77%` |
| **`cold_primary` Mean** | **`63.76`** | **`103.37`** | **`102.46`** | **`103.16`** | **`103.10`** | **`-0.26%`** | **`+0.63%`** | **`-0.20%`** |
| `structured_json_repeat` (`structured`) | `63.03` | `527.70` | `603.86` | `527.23` | **`635.50`** | **`+20.43%`** (`10.08x` plain) | **`+5.24%`** | `-0.09%` |
| `structured_spec_verbatim` (`structured`) | `63.34` | `496.44` | `527.27` | `496.75` | **`523.66`** | **`+5.48%`** (`8.27x` plain) | `-0.69%` | `+0.06%` |
| **`structured` Mean** | **`63.19`** | **`512.07`** | **`565.57`** | **`511.99`** | **`579.58`** | **`+13.18%`** | **`+2.48%`** | **`-0.01%`** |
| `code_edit_rename` (`code_edit`) | `63.52` | `481.28` | `562.86` | `491.36` | **`556.20`** | **`+15.57%`** (`8.76x` plain) | `-1.18%` | `+2.09%` |
| **All Workloads Mean** | **`63.53`** | **`302.58`** | **`333.56`** | **`304.14`** | **`337.44`** | **`+11.52%`** | **`+1.16%`** | **`+0.51%`** |
