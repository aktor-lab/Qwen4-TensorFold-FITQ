> **Controlled Cold-vs-Warm Update (2026-12-11):** OS page cache was not evicted between consecutive `TF_FLASHNEXT_PLE_HOLD=mapped` runs in this 2026-12-09 sequence. For controlled `POSIX_FADV_DONTNEED` cold-vs-warm measurements on live `1b61bf0da` (128K `L=160` cold `170.19 / 135.13` tok/s, warm `199.04 / 142.65` tok/s), see [`../rtx5060ti-16gb-fitq-cold-warm-chunk512-20261211/README.md`](../rtx5060ti-16gb-fitq-cold-warm-chunk512-20261211/README.md). The historical tables below are preserved verbatim for auditability.

# 16 GB RTX 5060 Ti — FITQ 3.00 bpw (`df298e22`) + Phase 1 Cold-Expert Offload + DFlash2 (`47406efe`) 64K / 128K / 256K Verification

- **Equal collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)
- **Date:** 2026-12-09
- **Hardware:** NVIDIA GeForce RTX 5060 Ti 16 GB (`16,311 MiB` total GDDR7, `sm_120`, stock clocks, `stock: true`, Debian 13, Intel Core i7-12700K `x86_64_v3`, `31.16 GiB` host RAM).
- **Provenance Note:** The standalone 16 GB offload runs below were measured on commit `542121f63f6864861834a8e94562a54bdac2f8f3`, which was cherry-picked verbatim as commits 3–6 (`d0c0d6726..79c3dcb57`) into the active pinned release `79c3dcb57a4f1db4420d2a07064074e9aa671ddf`. Active pin `79c3dcb57` was additionally verified clean (`320/320` exact `KL=0.0` offload + DFlash2 parity) on 32 GB `sm_120` in [`receipts/blackwell-fitq-rc-79c3dcb57-offload-fused8-fp8s-20261209/README.md`](../blackwell-fitq-rc-79c3dcb57-offload-fused8-fp8s-20261209/README.md).
- **Verdict:** **`PASS`** — `64K` (`L=176`), `128K` (`L=160`), and `256K` (`L=128`) all fit cleanly on 16 GB with DFlash2 enabled and the default `1.0 GiB` reserve, delivering **`168.1–191.5 tok/s` code** (`1.89–2.25×` vs plain), **`122.3–130.6 tok/s` prose** (`1.27–1.51×`), **100% exact greedy parity (`KL = 0.0`)**, **`256K` NIAH PASS (`252,888` prompt tokens)**, and safe host RAM (`MemAvailable >= 3.84 GiB` with `32 GB` system RAM + `TF_FLASHNEXT_PLE_HOLD=mapped`).

---

## 1. Verified Assets

| Asset | Exact Bytes | SHA-256 |
|---|---:|---|
| Target pack (`Qwen4-35B-A3B-FITQ-3.00bpw`) | `35,815,336,640` | `df298e22776cac6b178872786564c80300b58b57398c94fdc6f43a6e0cf7fe62` |
| DFlash2 drafter (`Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw`) | `455,691,840` | `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2` |
| Warm-pinning profile (`configs/profiles/qwen4exp-40x256.prof`) | `40,980` | `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a` |

---

## 2. 64K / 128K / 256K Results (Plain vs DFlash2, Default `1.0 GiB` Reserve)

All runs used `TF_FITQ_EXPERT_OFFLOAD=1`, `TF_FITQ_EXPERT_PROFILE=configs/profiles/qwen4exp-40x256.prof` (`pin=32`, `scratch=8`), `TF_FLASHNEXT_CHUNK=128`, `TF_FLASHNEXT_PLE_HOLD=mapped`, `TENSORFOLD_MEMORY_RESERVE_GIB=1.0`, FP8 KV cache, `--backend cuda --parallel 1 --no-thinking --prompt-cache-gib 0 --no-update-check`, greedy `T=0`, `256` completion tokens (`c=1`).

| Preset | Context | `TF_FITQ_EXPERT_LINES` | Mode | Loaded VRAM (`used / free / total`) | `MemAvailable` (loaded / min) | Code Decode (tok/s) | Prose Decode (tok/s) | Expert Cache Hit Rate | Exact Greedy Parity (`KL=0.0`) |
|---|---:|---:|---|---|---:|---:|---:|---:|---|
| `rtx-16gb-64k` | **`65,536` (64K)** | **`176`** | **DFlash2** | **`13,300 / 2,551 / 16,311 MiB`** | `4.09 / 3.84 GiB` | **`191.47`** (**`2.25×`**) | **`130.58`** (**`1.51×`**) | **`94.82%`** (`wave=0`) | **EXACT (`KL=0.0`)** |
| — | `65,536` (64K) | `176` | Plain (`--no-drafts`) | `13,570 / 2,281 / 16,311 MiB` | `4.64 / 4.44 GiB` | `85.18` | `86.43` | `95.49%` (`wave=0`) | Reference |
| **`rtx-16gb` (default)** | **`131,072` (128K)** | **`160`** | **DFlash2** | **`12,442 / 3,409 / 16,311 MiB`** | `4.89 / 4.41 GiB` | **`175.61`** (**`1.89×`**) | **`122.33`** (**`1.27×`**) | **`93.39%`** (`wave=0`) | **EXACT (`KL=0.0`)** |
| — | `131,072` (128K) | `160` | Plain (`--no-drafts`) | `12,824 / 3,027 / 16,311 MiB` | `4.52 / 4.42 GiB` | `93.02` | `96.52` | `94.29%` (`wave=0`) | Reference |
| `rtx-16gb-256k` | **`262,144` (256K)** | **`128`** | **DFlash2** | **`10,882 / 4,969 / 16,311 MiB`** | `4.11 / 3.94 GiB` | **`168.10`** (**`2.06×`**) | **`122.25`** (**`1.45×`**) | **`89.45%`** (`wave=14`) | **EXACT (`KL=0.0`)** |
| — | `262,144` (256K) | `128` | Plain (`--no-drafts`) | `10,660 / 5,191 / 16,311 MiB` | `4.52 / 4.43 GiB` | `81.56` | `84.37` | `91.12%` (`wave=14`) | Reference |

---

## 3. Long-Context TTFT & 256K Needle-in-a-Haystack (`L=128`, `--context 262144`, Plain)

| Test | Prompt Tokens | TTFT (s) | Prefill Speed (tok/s) | Decode at Depth (tok/s) | Active VRAM (`used / free`) | `MemAvailable` | Result |
|---|---:|---:|---:|---:|---|---:|---|
| 32K TTFT | `32,233` | `14.40 s` | `2,239.2` | `68.64` | `11,168 / 4,683 MiB` | `3.78 GiB` | PASS |
| 64K TTFT | `64,829` | `27.62 s` | `2,347.3` | `80.56` | `12,040 / 3,811 MiB` | `3.73 GiB` | PASS |
| 128K TTFT | `130,704` | `54.74 s` | `2,387.6` | `67.94` | `12,478 / 3,373 MiB` | `3.77 GiB` | PASS |
| **256K NIAH** (52% depth) | **`252,888`** | **`108.28 s`** | `2,335.6` | **`62.05`** | `10,722 / 5,129 MiB` | `3.82 GiB` | **PASS (`COBALT-FALCON-83947`)** |

---

## 4. System-RAM Requirement (`>= 32 GB` Host RAM + `TF_FLASHNEXT_PLE_HOLD=mapped`)

Phase 1 Cold-Expert Offload pins **`~12.24 GiB`** of non-pageable host RAM (`RssShmem`) for all 256 experts across all 40 layers, **invariant** to `--context` and `TF_FITQ_EXPERT_LINES`. With `TF_FLASHNEXT_PLE_HOLD=mapped`, the `19.37 GiB` (`20.80 GB`) `int8row` PLE table stays in demand-paged OS page cache (`~0.10 GiB` resident), keeping `MemAvailable >= 3.73 GiB` on a `31.16 GiB` host. Hosts with only **16 GB system RAM** must use `--preset rtx-16gb-no-offload` (`16K` all-on-card, `--no-drafts`).
