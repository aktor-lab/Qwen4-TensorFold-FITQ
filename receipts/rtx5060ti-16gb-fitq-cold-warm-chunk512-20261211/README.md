# Controlled 16 GB RTX 5060 Ti Cold-vs-Warm Mapped-PLE Verification (64K/128K/256K) & `TF_FLASHNEXT_CHUNK=512` + `TENSORFOLD_MEMORY_RESERVE_GIB=0.75` on Live `1b61bf0da`

**Collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`), equal co-authors.
**Date:** 2026-12-11
**Hardware:** NVIDIA GeForce RTX 5060 Ti 16 GB (`16,311 MiB` total GDDR7, `sm_120`, PCIe Gen 5 x8, stock clocks, `stock: true`; Debian 13, Intel Core i7-12700K `x86_64_v3`, `31.16 GiB` host RAM).
**Engine:** Live public `aktor-lab/TensorFold` `qwen4-fitq` @ `1b61bf0dae8deea58670991c32c2a4b65a233d6f` (`1b61bf0da`, tree `1c6818d2d375b2882f7fe44100a86b63f0ed6aa6`).

**Verdict: PASS — Both verifications succeeded cleanly with `100%` exact greedy parity (`KL=0.0`) across every cell.**

1. **Controlled cold-vs-warm mapped-PLE (`POSIX_FADV_DONTNEED` OS page-cache eviction before every cold start):** Both `FITQ 4.00 bpw` (`4067a980`) and `FITQ 3.00 bpw` (`df298e22`) + `DFlash2-FITQ-6.00bpw` (`47406efe`) fit cleanly at 64K, 128K (`1.0 GiB` default and `0.5 GiB` opt-in), and 256K with safe host RAM (`MemAvailable >= 2.69 GiB` on 4.00 bpw, `>= 4.05 GiB` on 3.00 bpw) and `0` OOMs.
2. **`TF_FLASHNEXT_CHUNK=512` + `TENSORFOLD_MEMORY_RESERVE_GIB=0.75` for `rtx-16gb-quality` (4.00 bpw, 128K `L=128`):** Delivers **1.72× faster cold long-prompt TTFT** (`7.22 s` vs `12.39 s` at 11.3K tokens, `-41.8%`; `26.30 s` vs `45.25 s` at 46.3K tokens, `-41.9%`), slightly faster cold/warm decode (`116.35 / 84.02` cold, `145.94 / 98.45` warm tok/s), **`2,029 MiB` active free VRAM headroom** (OOM-safe), `MemAvailable >= 2.13 GiB`, `100%` bit-identical greedy parity (`4/4`, `KL=0.0`), and verified `TF_FITQ_EXPERT_HOST_LINES` strictly opt-in OFF by default.

---

## 1. Verified Assets (SHA-256 & Exact Byte Sizes)

| Asset | Source / Build | Exact Bytes | SHA-256 |
|---|---|---:|---|
| **Engine binary (`sm_120a`, `x86_64_v3`)** | `aktor-lab/TensorFold` `qwen4-fitq` @ `1b61bf0dae8deea58670991c32c2a4b65a233d6f` (`zig 0.17.0` + `nvcc`, `-Dtarget=x86_64-linux-gnu.2.39 -Dfixed-cpu=true -Dcpu=x86_64_v3 -Doptimize=safe -Dsm=120`, `0` spills / `0 B` stack) | `189,049,864` | `a214881214e8c42fbb2f1f24bad6936dfeaa423fbab1d315b2b8b98f8c923d82` |
| **Target pack (`FITQ 4.00 bpw`)** | `aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw/model.fitq` | `40,005,459,712` | `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a` |
| **Target pack (`FITQ 3.00 bpw`)** | `aktor-lab/Qwen4-35B-A3B-FITQ-3.00bpw/model.fitq` | `35,815,336,640` | `df298e22776cac6b178872786564c80300b58b57398c94fdc6f43a6e0cf7fe62` |
| **DFlash2 drafter (`FITQ 6.00 bpw`)** | `aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw/drafter.fitq` | `455,691,840` | `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2` |
| **Warm-pinning profile** | `configs/profiles/qwen4exp-40x256.prof` (`10,240` ranked `(layer, expert)` pairs) | `40,980` | `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a` |

---

## 2. Methodology & Errata Explanation

With `TF_FLASHNEXT_PLE_HOLD=mapped`, Per-Layer Embeddings (PLE) are memory-mapped from `model.fitq` through the Linux OS page cache. Because consecutive server starts reuse hot OS page-cache pages, an un-evicted second run measures **warm** mapped-PLE throughput rather than a **cold** first-start measurement.

- **Controlled protocol:** Before every cell's server start in Verification 1, `model.fitq` was explicitly evicted from the OS page cache without root via `os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)`. Run 1 measures the **COLD** mapped-PLE start; Runs 2 and 3 (`WARM1` / `WARM2`) measure repeated **WARM** starts on identical greedy prompts (`temperature=0.0`, `max_tokens=256`, `c=1`, `--prompt-cache-gib 0 --no-thinking`).
- **Errata on 2026-12-10 4.00 bpw receipt ([`rtx5060ti-16gb-fitq-4p00-offload-vs-gb10-20261210`](../rtx5060ti-16gb-fitq-4p00-offload-vs-gb10-20261210/README.md)):** In the prior 2026-12-10 run sequence, `128K L=128` (`126.67` code / `98.96` prose tok/s) ran first with a cold mapped-PLE page cache, whereas `128K L=136` (`154.32 / 122.53`), `64K`, and `256K` ran immediately afterwards with a warm mapped-PLE page cache. Under controlled eviction, cold `128K L=136` is **`123.03` code / `88.87` prose tok/s** vs **`119.92` / `84.85` tok/s** at `128K L=128` (`+2.6%` / `+4.7%`), and warm `128K L=136` is **`157.25` / `103.89` tok/s** vs **`145.91` / `98.52` tok/s** at `128K L=128` — strictly below the cold/full-resident DGX Spark GB10 (`2,200 MHz`) DFlash2 prose result (`106.13 tok/s`). We therefore **explicitly withdraw** the `+15.5% vs DGX Spark GB10 prose` comparison from the 2026-12-10 receipt.

---

## 3. Verification 1 — Controlled Cold-vs-Warm Mapped-PLE (64K / 128K / 256K)

Env: `TF_FLASHNEXT_PLE_HOLD=mapped`, `TF_FITQ_EXPERT_OFFLOAD=1`, `TF_FITQ_EXPERT_PROFILE=configs/profiles/qwen4exp-40x256.prof`, `TF_DFLASH2_SUFFIX=1`, `TF_FLASHNEXT_CHUNK=128`.

### 3a. FITQ 4.00 bpw (`4067a980`) + DFlash2 (`47406efe`)

| Context | `L` / Reserve | Mode | Loaded / Active Peak VRAM (`used / free / total` MiB) | `RssShmem` | `MemAvailable` (loaded / min) | Swap Growth | COLD Decode (Code / Prose tok/s) | WARM1 / WARM2 Decode (Code / Prose tok/s) | Exact Greedy Parity (`KL=0.0`) |
|---:|---|---|---|---:|---:|---:|---|---|---|
| `65,536` (64K) | `L=144` / `1.0 GiB` | DFlash2 | `13,502 / 2,349 / 16,311`<br>(peak `13,734 / 2,117`) | `14.49 GiB` | `3.33 / 3.23 GiB` | `0.515 GiB` | **`122.85` / `88.35`** | **`166.71` / `107.81`**<br>`165.44` / `107.66` | **EXACT (`179412207af1` / `404e5070b92c`)** |
| `131,072` (128K) | `L=128` / `1.0 GiB` | DFlash2 | `12,544 / 3,307 / 16,311`<br>(peak `12,776 / 3,075`) | `5.55 GiB` | `3.09 / 2.69 GiB` | `0.080 GiB` | **`119.92` / `84.85`** | **`145.91` / `98.52`**<br>`145.53` / `98.47` | **EXACT (`179412207af1` / `404e5070b92c`)** |
| `131,072` (128K) | `L=128` / `1.0 GiB` | Plain (`--no-drafts`) | `12,924 / 2,927 / 16,311`<br>(peak `12,992 / 2,859`) | `7.28 GiB` | `3.13 / 2.93 GiB` | `0.192 GiB` | `64.21` / `70.12` | `78.91` / `84.94`<br>`78.91` / `85.02` | Reference (`179412207af1` / `404e5070b92c`) |
| `131,072` (128K) | `L=136` / `0.5 GiB` | DFlash2 | `13,026 / 2,825 / 16,311`<br>(peak `13,258 / 2,593`) | `14.50 GiB` | `3.36 / 2.87 GiB` | `0.000 GiB` | **`123.03` / `88.87`** | **`157.25` / `103.89`**<br>`156.54` / `103.84` | **EXACT (`179412207af1` / `404e5070b92c`)** |
| `262,144` (256K) | `L=96` / `1.0 GiB` | DFlash2 | `10,744 / 5,107 / 16,311`<br>(peak `10,976 / 4,875`) | `14.50 GiB` | `3.64 / 3.09 GiB` | `0.010 GiB` | **`95.47` / `67.43`** | **`107.70` / `73.66`**<br>`107.62` / `73.73` | **EXACT (`179412207af1` / `404e5070b92c`)** |

### 3b. FITQ 3.00 bpw (`df298e22`) + DFlash2 (`47406efe`)

| Context | `L` / Reserve | Mode | Loaded / Active Peak VRAM (`used / free / total` MiB) | `RssShmem` | `MemAvailable` (loaded / min) | Swap Growth | COLD Decode (Code / Prose tok/s) | WARM1 / WARM2 Decode (Code / Prose tok/s) | Exact Greedy Parity (`KL=0.0`) |
|---:|---|---|---|---:|---:|---:|---|---|---|
| `65,536` (64K) | `L=176` / `1.0 GiB` | DFlash2 | `13,300 / 2,551 / 16,311`<br>(peak `13,532 / 2,319`) | `12.26 GiB` | `5.25 / 4.77 GiB` | `0.517 GiB` | **`157.13` / `125.72`** | **`221.49` / `152.41`**<br>`219.72` / `152.14` | **EXACT (`783b15a4aa0c` / `af4df75d9c2d`)** |
| `131,072` (128K) | `L=160` / `1.0 GiB` | DFlash2 | `12,442 / 3,409 / 16,311`<br>(peak `12,674 / 3,177`) | `12.35 GiB` | `4.82 / 4.25 GiB` | `0.000 GiB` | **`170.19` / `135.13`** | **`199.04` / `142.65`**<br>`200.03` / `143.20` | **EXACT (`783b15a4aa0c` / `af4df75d9c2d`)** |
| `131,072` (128K) | `L=160` / `1.0 GiB` | Plain (`--no-drafts`) | `12,824 / 3,027 / 16,311`<br>(peak `12,892 / 2,959`) | `12.23 GiB` | `4.56 / 4.38 GiB` | `0.000 GiB` | `88.51` / `92.85` | `93.37` / `93.89`<br>`93.03` / `93.65` | Reference (`783b15a4aa0c` / `af4df75d9c2d`) |
| `131,072` (128K) | `L=168` / `0.5 GiB` | DFlash2 | `12,924 / 2,927 / 16,311`<br>(peak `13,156 / 2,695`) | `12.35 GiB` | `4.51 / 4.32 GiB` | `0.000 GiB` | **`184.42` / `144.09`** | **`211.51` / `147.59`**<br>`209.77` / `147.50` | **EXACT (`783b15a4aa0c` / `af4df75d9c2d`)** |
| `262,144` (256K) | `L=128` / `1.0 GiB` | DFlash2 | `10,882 / 4,969 / 16,311`<br>(peak `11,114 / 4,737`) | `12.35 GiB` | `4.42 / 4.05 GiB` | `0.000 GiB` | **`136.30` / `107.23`** | **`160.42` / `120.05`**<br>`160.29` / `120.18` | **EXACT (`783b15a4aa0c` / `af4df75d9c2d`)** |

---

## 4. Verification 2 — `TF_FLASHNEXT_CHUNK=512` + `TENSORFOLD_MEMORY_RESERVE_GIB=0.75` (`rtx-16gb-quality`, 4.00 bpw, 128K `L=128`)

| Metric | `CHUNK=128` + `1.0 GiB` reserve | `CHUNK=512` + `0.75 GiB` reserve | Delta / Verdict |
|---|---|---|---|
| **Loaded VRAM (`used / free / total`)** | `12,544 / 3,307 / 16,311 MiB` | `12,802 / 3,049 / 16,311 MiB` | `+258 MiB` (`3,049 MiB` free) |
| **Active Peak VRAM (`used / min free`)** | `13,564 / 2,287 MiB` | `13,822 / 2,029 MiB` | **`2,029 MiB` free headroom (OOM-safe)** |
| **Pinned `RssShmem`** | `14.502 GiB` | `14.505 GiB` | Neutral |
| **`MemAvailable` (loaded / min)** | `4.44 / 2.94 GiB` | `2.95 / 2.13 GiB` | Safe (`>= 2.13 GiB`) |
| **Cold 11.3K-tok TTFT** | `12.39 s` | **`7.22 s`** | **1.72× faster** (`-41.8%`) |
| **Cold 46.3K-tok TTFT** | `45.25 s` | **`26.30 s`** | **1.72× faster** (`-41.9%`) |
| **Cold Decode (Code / Prose)** | `115.05` / `83.38 tok/s` | **`116.35` / `84.02 tok/s`** | `+1.1%` / `+0.8%` |
| **Warm Decode (Code / Prose)** | `144.19` / `97.49 tok/s` | **`145.94` / `98.45 tok/s`** | `+1.2%` / `+1.0%` |
| **Exact Greedy Parity (`KL=0.0`)** | `179412207af1` / `404e5070b92c` / `cdbd7037a4b0` / `63a6a5c7a1ae` | `179412207af1` / `404e5070b92c` / `cdbd7037a4b0` / `63a6a5c7a1ae` | **100% bit-identical (`4/4`)** |
| **`TF_FITQ_EXPERT_HOST_LINES` default** | OFF | OFF | **Verified strictly opt-in OFF** |
| **Multi-request `--parallel 2` @ 128K `L=128`** | Budget-refused (`NO_FIT`, 2×128K KV exceeds 16 GB) | Budget-refused (`NO_FIT`, 2×128K KV exceeds 16 GB) | Neutral (both require `--parallel 1` at 128K `L=128`) |
