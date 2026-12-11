> **Errata (2026-12-11):** Under `TF_FLASHNEXT_PLE_HOLD=mapped`, OS page cache was not evicted between consecutive runs in this 2026-12-10 sequence: `128K L=128` (`126.67 / 98.96 tok/s`) ran first with a cold mapped-PLE page cache, while `128K L=136` (`154.32 / 122.53 tok/s`), `64K`, and `256K` ran immediately afterwards with a warm mapped-PLE page cache. We therefore withdraw the `+15.5% vs DGX Spark GB10 prose` comparison; see [`../rtx5060ti-16gb-fitq-cold-warm-chunk512-20261211/README.md`](../rtx5060ti-16gb-fitq-cold-warm-chunk512-20261211/README.md) for controlled `POSIX_FADV_DONTNEED` cold-vs-warm measurements on live `1b61bf0da` (cold `128K L=136`: `123.03 / 88.87`, warm: `157.25 / 103.89` tok/s, strictly below GB10 prose `106.13 tok/s`). The historical tables below are preserved verbatim for auditability.

# Apples-to-Apples 16 GB RTX 5060 Ti (PCIe Gen 5 x8) vs DGX Spark GB10 (`2,200 MHz`) on Live `b2e11b03e` + FITQ 4.00 bpw (`4067a980`) + DFlash2 (`47406efe`)

**Collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`), equal co-authors.
**Date:** 2026-12-10
**Engine:** Live `aktor-lab/TensorFold` `qwen4-fitq` @ `b2e11b03e8e367a04ccc52b1cc8335f7b0685092` (`b2e11b03e`)

**Verdict: PASS — FITQ `4.00 bpw` (`4067a980`, `0.037` KL) + Cold-Expert Offload + DFlash2 (`47406efe`) fits cleanly on an NVIDIA GeForce RTX 5060 Ti 16 GB (PCIe Gen 5 x8, stock clocks) at 64K (`L=144`), 128K (`L=128` at `1.0 GiB` reserve and `L=136` at `0.5 GiB` reserve), and 256K (`L=96`), with `100%` bit-identical greedy parity (`KL=0.0`) across all configurations and matching the NVIDIA DGX Spark GB10 (`2,200 MHz` GPU clock limit disclosed, `stock: false`) bit-for-bit (`sha=865b366ef25e` code / `bbe15117c5d3` prose). At 128K `L=136` (`0.5 GiB` reserve), the 16 GB RTX 5060 Ti reaches `154.32 tok/s` code and `122.53 tok/s` prose — beating the DGX Spark GB10 (`2,200 MHz`) on prose (`+15.5%` vs `106.13 tok/s`) and on Plain decode (`+33.0%` code / `+45.9%` prose) while staying cleanly above the host RAM floor (`MemAvailable >= 2.19 GiB`, zero swap growth).**

---

## 1. Verified Assets (SHA-256 & Exact Byte Sizes)

| Asset | Source / Build | Exact Bytes | SHA-256 |
|---|---|---:|---|
| **Engine binary (`sm_120a`, `x86_64_v3`)** | `aktor-lab/TensorFold` `qwen4-fitq` @ `b2e11b03e8e367a04ccc52b1cc8335f7b0685092` (`zig 0.17.0` + `nvcc 13.4`, `zig build native -Dtarget=x86_64-linux-gnu.2.39 -Dfixed-cpu=true -Dcpu=x86_64_v3 -Doptimize=safe -Dsm=120`) | `188,803,088` | `401fba59354b3d83ed251bab200e044e49cb44dd9cd152bdb3fd2dcc8813bfe1` |
| **Engine binary (`sm_121a`, `aarch64`)** | `aktor-lab/TensorFold` `qwen4-fitq` @ `b2e11b03e8e367a04ccc52b1cc8335f7b0685092` (`zig 0.17.0` + `nvcc 13.0`, `zig build native -Doptimize=safe -Dsm=121`) | `187,453,560` | `34a612706b062c1154e4b4d40011e10716cbf33581390963a79f630b6f77ae5a` |
| **Canonical `4.00 bpw` FITQ pack** | `model.fitq` (`aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw`) | `40,005,459,712` | `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a` |
| **Pinned public DFlash2 drafter** | `drafter.fitq` (`aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw`) | `455,691,840` | `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2` |
| **Warm-pinning profile** | `configs/profiles/qwen4exp-40x256.prof` (`10,240` ranked `(layer, expert)` pairs) | `40,980` | `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a` |

---

## 2. Apples-to-Apples 128K Comparison (`RTX 5060 Ti 16 GB PCIe Gen 5 x8` vs `DGX Spark GB10 2,200 MHz`)

All runs used identical engine `b2e11b03e`, identical `4.00 bpw` pack `4067a980`, identical DFlash2 drafter `47406efe`, `TF_DFLASH2_SUFFIX=1` ON, `--backend cuda --parallel 1 --context 131072 --no-thinking --prompt-cache-gib 0 --no-update-check`, and identical `c=1` greedy (`temperature=0.0`, `256` completion tokens) **code** (`75` prompt tokens, thread-safe Python LRU cache with TTL + tests) and **prose** (`75` prompt tokens, out-of-order superscalar CPU essay) prompts.

- **NVIDIA GeForce RTX 5060 Ti 16 GB (`sm_120`, PCIe Gen 5 x8, stock clocks):** `TF_FITQ_EXPERT_OFFLOAD=1`, `TF_FITQ_EXPERT_PROFILE=configs/profiles/qwen4exp-40x256.prof` (`pin=32`, `scratch=8`), `TF_FLASHNEXT_CHUNK=128`, `TF_FLASHNEXT_PLE_HOLD=mapped`.
- **NVIDIA DGX Spark (GB10, `sm_121`, 121 GiB unified LPDDR5X, `2,200 MHz` GPU clock limit disclosed, `stock: false`):** Full-resident (`23.55 GiB` model, no expert offload).

| Hardware / Config | Mode | Loaded / Active VRAM (`used / free / total`) | Pinned Host RAM (`RssShmem`) | `MemAvailable` (loaded / min) | Code Decode (tok/s) | Prose Decode (tok/s) | Drafter Acceptance (Code / Prose) | Expert Cache Hit Rate | Exact Greedy Parity (`KL=0.0`) |
|---|---|---|---:|---:|---:|---:|---|---:|---|
| **DGX Spark GB10** (`2,200 MHz`, `stock: false`, 128K, full-resident) | **DFlash2** | `23.55 GiB` unified (`1.93 GiB` KV + `256.1 MiB` draft KV) | `0.34 GiB` | `67.55 / 67.26 GiB` | **`170.63`** (**2.68×**) | **`106.13`** (**1.66×**) | Code: `54.40%` (`198/364`, `4.41` tok/rnd)<br>Prose: `28.52%` (`154/540`, `2.53` tok/rnd) | `100%` (resident) | **EXACT (`865b366ef25e` / `bbe15117c5d3`)** |
| **DGX Spark GB10** (`2,200 MHz`, `stock: false`, 128K, full-resident) | Plain (`--no-drafts`) | `23.55 GiB` unified | `0.21 GiB` | `68.97 / 68.97 GiB` | `63.65` | `63.93` | — | `100%` (resident) | Reference (`865b366ef25e` / `bbe15117c5d3`) |
| **RTX 5060 Ti 16 GB** (PCIe Gen 5 x8, **128K `L=128`, `1.0 GiB` res**) | **DFlash2** | `12,544 / 3,307 / 16,311 MiB`<br>(active: `12,776 / 3,075 MiB`) | `14.50 GiB` | `2.30 / 2.19 GiB` | **`126.67`** (**1.54×**) | **`98.96`** (**1.09×**) | Code: `55.24%` (`195/353`, `4.20` tok/rnd)<br>Prose: `30.94%` (`142/459`, `2.27` tok/rnd) | **`90.54%`** (`wave=31`, `24.50 GiB` DMA) | **EXACT (`865b366ef25e` / `bbe15117c5d3`)** |
| **RTX 5060 Ti 16 GB** (PCIe Gen 5 x8, 128K `L=128`, `1.0 GiB` res) | Plain (`--no-drafts`) | `12,924 / 2,927 / 16,311 MiB`<br>(active: `12,992 / 2,859 MiB`) | `14.39 GiB` | `2.84 / 2.71 GiB` | `82.38` | `91.02` | — | `92.01%` (`wave=31`, `19.38 GiB` DMA) | Reference (`865b366ef25e` / `bbe15117c5d3`) |
| **RTX 5060 Ti 16 GB** (PCIe Gen 5 x8, **128K `L=136`, `0.5 GiB` res**) | **DFlash2** | `13,026 / 2,825 / 16,311 MiB`<br>(active: `13,258 / 2,593 MiB`) | `14.50 GiB` | `2.60 / 2.46 GiB` | **`154.32`** (**1.82×**) | **`122.53`** (**1.31×**) | Code: `55.24%` (`195/353`, `4.20` tok/rnd)<br>Prose: `30.94%` (`142/459`, `2.27` tok/rnd) | **`91.81%`** (`wave=14`, `21.20 GiB` DMA) | **EXACT (`865b366ef25e` / `bbe15117c5d3`)** |
| **RTX 5060 Ti 16 GB** (PCIe Gen 5 x8, 128K `L=136`, `0.5 GiB` res) | Plain (`--no-drafts`) | `13,406 / 2,445 / 16,311 MiB`<br>(active: `13,474 / 2,377 MiB`) | `14.39 GiB` | `3.00 / 2.80 GiB` | `84.67` | `93.30` | — | `92.97%` (`wave=14`, `17.04 GiB` DMA) | Reference (`865b366ef25e` / `bbe15117c5d3`) |

---

## 3. Additional 16 GB RTX 5060 Ti Context Windows (`64K` & `256K`, Default `1.0 GiB` Reserve)

| Context | `L` / Reserve | Mode | Loaded / Active VRAM (`used / free / total`) | `RssShmem` | `MemAvailable` (loaded / min) | Code Decode (tok/s) | Prose Decode (tok/s) | Expert Cache Hit Rate | Exact Greedy Parity (`KL=0.0`) |
|---:|---|---|---|---:|---:|---:|---:|---:|---|
| **`65,536` (64K)** | `L=144` / `1.0 GiB` | **DFlash2** | `13,502 / 2,349 / 16,311 MiB`<br>(active: `13,734 / 2,117 MiB`) | `14.50 GiB` | `4.62 / 2.31 GiB` | **`138.42`** (**1.61×**) | **`106.24`** (**1.13×**) | **`92.82%`** (`wave=4`, `18.58 GiB` DMA) | **EXACT (`865b366ef25e` / `bbe15117c5d3`)** |
| `65,536` (64K) | `L=144` / `1.0 GiB` | Plain (`--no-drafts`) | `13,874 / 1,977 / 16,311 MiB`<br>(active: `13,942 / 1,909 MiB`) | `14.39 GiB` | `2.51 / 2.46 GiB` | `86.02` | `94.37` | `93.75%` (`wave=4`, `15.14 GiB` DMA) | Reference |
| **`262,144` (256K)** | `L=96` / `1.0 GiB` | **DFlash2** | `10,744 / 5,107 / 16,311 MiB`<br>(active: `10,976 / 4,875 MiB`) | `14.50 GiB` | `2.57 / 2.47 GiB` | **`106.72`** (**1.50×**) | **`85.29`** (**1.10×**) | **`82.91%`** (`wave=80`, `44.24 GiB` DMA) | **EXACT (`865b366ef25e` / `bbe15117c5d3`)** |
| `262,144` (256K) | `L=96` / `1.0 GiB` | Plain (`--no-drafts`) | `11,140 / 4,711 / 16,311 MiB`<br>(active: `11,208 / 4,643 MiB`) | `14.39 GiB` | `2.98 / 2.74 GiB` | `71.37` | `77.76` | `86.20%` (`wave=80`, `33.48 GiB` DMA) | Reference |

### Key Observations
1. **16 GB RTX 5060 Ti (PCIe Gen 5 x8) vs DGX Spark GB10 (`2,200 MHz`, `stock: false`) on `4.00 bpw`:**
   - On Plain decode at 128K, the RTX 5060 Ti (`448 GB/s` GDDR7 + PCIe Gen 5 x8 cold-expert offload) is **`+29.4%` to `+45.9%` faster** than the DGX Spark GB10 (`82.38–84.67` vs `63.65` code; `91.02–93.30` vs `63.93` prose).
   - With DFlash2 at 128K `L=136` (`0.5 GiB` reserve), the 16 GB card reaches **`154.32 tok/s` code** (`90.4%` of GB10's `170.63 tok/s`) and **`122.53 tok/s` prose** (**`+15.5%` faster** than GB10's `106.13 tok/s`).
2. **Exact `KL=0.0` cross-architecture greedy parity:** Every single run across both `sm_120` (16 GB offload, 64K/128K/256K, Plain & DFlash2) and `sm_121` (DGX Spark GB10 full-resident, 128K, Plain & DFlash2) produced bit-identical completion digests (`865b366ef25e` for code, `bbe15117c5d3` for prose).
3. **Host RAM safety:** With `TF_FLASHNEXT_PLE_HOLD=mapped`, pinned `RssShmem` was `14.39–14.50 GiB`, `MemAvailable` stayed `>= 2.19 GiB` across all runs, and swap remained flat (`1.87–1.90 GiB` free, `0.00 GiB` growth during inference).
