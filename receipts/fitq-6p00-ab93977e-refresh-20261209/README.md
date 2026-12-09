# FITQ 6.00 bpw High-Bit Floor Refresh (`ab93977e`) & 32 GB Desktop Auto-Window Verification (2026-12-09)

Equal co-authors: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

## Summary

1. **Live `aktor-lab/Qwen4-35B-A3B-FITQ-6.00bpw` refresh (`ab93977e`, HF commit `231c96d0c8096793e25ccf2b3d9be1762e03e382`):**
   - Paired 48-doc (`32,005`-token) Corpus v1 `fitq eval-compare` vs prior 6.00 bpw pack `7f11e5a3`: **-6.28% pooled forward KL** (`0.017029 -> 0.015959`, 95% CI `[-10.97%, -1.65%]`, Wilcoxon `W=259.0, p=0.00052`, `36/48` docs improved), **-6.18% pooled reverse KL** (`0.016995 -> 0.015944`), **+0.18 pp top-1 match** (`95.64% -> 95.82%`), **99.92% top-5**, and **-66.7% high-confidence flips** (`3 -> 1`), with **0 `t2`/`t2p5`/`t3`/`t3p5` experts**, **MTP `packed4` included**, and **`--vision omit`** (text-only) at `48,405,986,688` B (`48.41 GB`, `25.25 MB` smaller than `7f11e5a3`).
   - Dual-arch live serve + DFlash2 (`47406efe`) exact greedy parity: **`sm_120` 96 GB (`381.70 tok/s`)** and **`sm_121` DGX Spark GB10 (`135.67 tok/s`)** match `--no-drafts` token-for-token.
2. **32 GB Blackwell (`sm_120`) desktop auto-window preset verification (`rtx-32gb` -> `auto x 1`):**
   - On a 32 GB desktop card (`~2.98 GiB` compositor baseline), omitting `--context` with `--parallel 2` sizes `cuda_auto_window` to `262,144` for 1 stream (`7.14 GiB` left) and then refuses `--parallel 2` (`needs 7.30 GiB`) at startup.
   - Setting `parallel = 1` with `context = "auto"` gives the full `262,144` window with `6.14 GiB` headroom (`25,085 / 32,623 MiB` peak VRAM, `95.44 tok/s`, `2/2` acc, exact `KL=0`) across default and explicit `4 GiB` reserve and `TF_DFLASH2_SUFFIX=1` / `0`.

---

## 1. FITQ 6.00 bpw Pack `ab93977e` Provenance & Verification

- **Source model:** `Qwen/Qwen4-35B-A3B`
- **Quantizer settings:** Kept private (`--vision omit` text-only, MTP `packed4` included, `0` `t2`/`t2p5`/`t3`/`t3p5` experts)
- **Hardware:** NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (`sm_120`)
- **Prior 6.00 bpw baseline (`7f11e5a3`):** `48,431,239,424` B (`48.43 GB`), `sha256: 7f11e5a3af95a1c2c2de1c0e350dd1f471f0d9ed28ef0325f27245d9a6e80c01`, no MTP head
- **New live 6.00 bpw pack (`ab93977e`):**
  - File size: `48,405,986,688` B (`48.41 GB` / `48.406 GB`), `25.294 GiB` text GPU weights (`-25.25 MB` vs `7f11e5a3` despite including MTP `packed4`)
  - File SHA-256: `ab93977e99ff6c23d72870518f6e7d9d669607d13331fc0020acbfe5474a867d`
  - Payload digest (`weights_sha256`): `93aa23ca780592c069bfb0e34974b13e40db57db70e56453d79b8200e7a63ea6`
  - Hugging Face commit: [`aktor-lab/Qwen4-35B-A3B-FITQ-6.00bpw@231c96d0`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-6.00bpw/commit/231c96d0c8096793e25ccf2b3d9be1762e03e382)
  - `fitq verify --write-sha256`: **PASS** (`32,672/32,672` payload hashes, `193,320,832` FP16 scales finite, `13/13` source files verified, native TP=1)
  - Trellis codes: `t4:562, t5:5820, t6:11311` (**0 `t2`/`t2p5`/`t3`/`t3p5` experts**)

### Paired `fitq eval-compare` Results (Corpus v1, 48 docs, 32,005 scored tokens, A8, BF16)

| Metric | Prior 6.00 bpw (`7f11e5a3`) | New 6.00 bpw (`ab93977e`) | Delta (95% CI) |
|---|---:|---:|---|
| **Pooled Forward KL** | 0.017029 | **0.015959** | **-6.28%** (`[-10.97%, -1.65%]`) |
| **Macro Forward KL** | 0.018513 | 0.019231 | +3.88% (`[-16.12%, +41.33%]`) |
| **Pooled Reverse KL** | 0.016995 | **0.015944** | **-6.18%** (`[-10.85%, -0.79%]`) |
| **Macro Reverse KL** | 0.018180 | 0.020295 | +11.64% (`[-22.18%, +70.44%]`) |
| **KL p95 / p99** | 0.06913 / 0.21286 | **0.06499 / 0.19582** | **-6.0% / -8.0%** |
| **Top-1 Match** | 95.64% | **95.82%** | **+0.18 pp** |
| **Top-5 Match** | 99.90% | **99.92%** | **+0.01 pp** |
| **HC Flips (`p >= 0.9`)** | 3 (0.018%) | **1 (0.006%)** | **-66.7%** |
| **PPL (quant vs orig 3.5500)** | 3.5436 (-0.173%) | 3.5438 (-0.176%) | Parity |
| **Wilcoxon (two-sided exact)** | — | `W=259.0, p=0.0005198` | **36/48 improved**, median `0.9379x` |

### Per-Domain Breakdown

| Domain | Docs | Prior (`7f11e5a3`) KL | New (`ab93977e`) KL | ΔKL% | Macro ΔKL% | ΔRevKL% | Win/Loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| `chat` | 8 | 0.01095 | **0.01080** | **-1.45%** | +1.24% | -1.53% | 7/1 |
| `code` | 8 | 0.00556 | 0.00565 | +1.64% | +1.20% | +1.22% | 3/5 |
| `math` | 8 | 0.01004 | **0.00834** | **-16.85%** | -17.07% | -15.49% | 8/0 |
| `multilingual` (worst) | 8 | 0.04235 | **0.04041** | **-4.58%** | -4.64% | -5.74% | 6/2 |
| `structured` | 8 | 0.02091 | **0.01809** | **-13.48%** | -28.10% | -15.61% | 7/1 |
| `tools` | 8 | 0.01358 | **0.01355** | **-0.21%** | +51.36% | +15.58% | 5/3 |

*Note on `tools` macro KL:* A single 41-token outlier doc (`0.027784 -> 0.157236`) drove macro KL up despite `tools` pooled KL improving (`-0.21%`) and `5/3` win/loss.

---

## 2. Dual-Arch Live Serve + DFlash2 (`47406efe`) Exact Greedy Parity (`ab93977e`)

Served with `--kv-cache fp8 --context 4096 --parallel 1`, `temperature=0`, `enable_thinking=false`, pinned DFlash2-FITQ-6.00bpw (`47406efe`):

- **`sm_120` (RTX PRO 6000 Blackwell 96 GB):**
  - Prompt 1 (`"What is 2+2? Answer with just the number."`): `--no-drafts` = `"4"` (`b537efd400d240db54b9fd346bc652245db2e633b6fa6f74921bfa609f8d43c9`), `--drafter` = `"4"` (**exact match**, `2/2` accepted).
  - Prompt 2 (`"List the first 5 prime numbers separated by commas."`): `--no-drafts` = `"2, 3, 5, 7, 11"` (`810a6cf50db0caa88c2fb93007d93272160d21d113786ea694e43570993951b6`, `192.47 tok/s`), `--drafter` = `"2, 3, 5, 7, 11"` (**exact match**, **`381.70 tok/s`**, `13/16` accepted, `5.0 tok/round`).
- **`sm_121` (DGX Spark GB10 121 GiB):**
  - Prompt 1: `--no-drafts` = `"4"` (`b537efd400d2...`, `44.17 tok/s`), `--drafter` = `"4"` (**exact match**, `2/2` accepted).
  - Prompt 2: `--no-drafts` = `"2, 3, 5, 7, 11"` (`810a6cf50db0...`, `46.23 tok/s`), `--drafter` = `"2, 3, 5, 7, 11"` (**exact match**, **`135.67 tok/s`**, `13/16` accepted, `5.0 tok/round`).

---

## 3. 32 GB Blackwell (`sm_120`) Desktop Auto-Window & `TENSORFOLD_MEMORY_RESERVE_GIB` Matrix

- **Hardware:** NVIDIA RTX PRO 4500 Blackwell 32 GB (`32,623 MiB` total, `~2,982 MiB` desktop compositor baseline), TensorFold `526fd92a0` (identical `cuda_auto_window.zig` behavior on active pin `cabb6ad1e`), DFlash2 `47406efe`, `--kv-cache fp8`, omitting `--context`.

| Pack | `--parallel` | Reserve | `TF_DFLASH2_SUFFIX` | Auto-Window Log | `e.chunk` | Peak VRAM | Greedy Parity (`token_sha256`) | Result |
|---|---:|---|---:|---|---:|---:|---|---|
| 4.00 bpw | 1 | default | 1 | `window of 262144 tokens (6.14 GiB left)` | 4096 (1536 conc.) | 25,085 / 32,623 MiB | `b537efd400d2...` (`95.44 tok/s`, `2/2` acc) | **PASS (`KL=0`)** |
| 4.00 bpw | 1 | `4` GiB | 0 (`--bench`) | `window of 262144 tokens (4.34 GiB left)` | 1536 | 23,842 / 32,623 MiB | `b537efd400d2...` (`78.64 tok/s`, `2/2` acc) | **PASS (`KL=0`)** |
| 4.00 bpw | 2 | default | 1 | `window of 262144 tokens (7.14 GiB left)` | 1536 | — | Refused: `--parallel 2 needs 7.30 GiB ... leaves 7.14 GiB` | FINDING (see note) |
| 4.00 bpw | 2 | `4` GiB | 0 (`--bench`) | `window of 262144 tokens (4.40 GiB left)` | 1536 | — | Refused: `--parallel 2 needs 7.30 GiB ... leaves 4.40 GiB` | FINDING (see note) |
| 5.00 bpw | 1 | default | 1 | `window of 171008 tokens (2.97 GiB left)` | 1536 | 28,153 / 32,623 MiB | `b537efd400d2...` (`87.54 tok/s`, `2/2` acc) | **PASS (`KL=0`)** |
| 5.00 bpw | 1 | default | 0 (`--bench`) | `window of 200704 tokens (3.36 GiB left)` | 1536 | 27,927 / 32,623 MiB | `b537efd400d2...` (`74.36 tok/s`, `2/2` acc) | **PASS (`KL=0`)** |
| 5.00 bpw | 2 | default | 0 (`--bench`) | `window of 199680 tokens (3.34 GiB left)` | 1536 | — | Refused: `--parallel 2 needs 5.67 GiB ... leaves 3.34 GiB` | FINDING (see note) |

**Key Finding:** On a 32 GB desktop card with `~2.98 GiB` compositor overhead, `cuda_auto_window` sizes the window for a single stream (`262,144` on 4.00 bpw / `199,680` on 5.00 bpw) and then refuses `--parallel 2` at startup if `2 * stream_bytes > remaining_vram`. All `--parallel 1` launches (both 4.00 bpw and 5.00 bpw, default and explicit `TENSORFOLD_MEMORY_RESERVE_GIB=4`, `TF_DFLASH2_SUFFIX=1` and `0`) passed with exact `KL=0` parity. Accordingly, `configs/presets/rtx-32gb.toml` sets `parallel = 1` with `context = "auto"` (`6.14 GiB` headroom on desktop 32 GB), while headless 32 GB setups can pass `-- --parallel 2` (or explicit `-- --context ... --parallel 2`).
