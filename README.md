<div align="center">
  <img src="assets/preview-banner.png" alt="Qwen4-35B-A3B FITQ on TensorFold" width="100%" />

  <br /><br />

  <a href="https://aktorlab.com"><img src="https://img.shields.io/badge/aktorlab.com-0A0A0C?style=for-the-badge" alt="aktorlab.com" /></a>
  <a href="https://huggingface.co/aktor-lab"><img src="https://img.shields.io/badge/Hugging_Face-FITQ_Packs-FF4D00?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face FITQ Packs" /></a>
  <a href="https://x.com/lasse_ai"><img src="https://img.shields.io/badge/@lasse__ai-F4F4F6?style=for-the-badge&logo=x&logoColor=0A0A0C" alt="@lasse_ai" /></a>
  <a href="https://x.com/niklaslenz_ai"><img src="https://img.shields.io/badge/@niklaslenz__ai-F4F4F6?style=for-the-badge&logo=x&logoColor=0A0A0C" alt="@niklaslenz_ai" /></a>
  <a href="https://github.com/aktor-lab/aktor-verify"><img src="https://img.shields.io/badge/aktor--verify-Receipts-0A0A0C?style=for-the-badge" alt="aktor-verify" /></a>
</div>

<br />

# Qwen4-35B-A3B · FITQ on TensorFold

Verified FITQ (trellis) quantizations (`3.00`–`6.00 bpw`) of `Qwen/Qwen4-35B-A3B` served by pinned **[`aktor-lab/TensorFold`](https://github.com/aktor-lab/TensorFold/tree/qwen4-fitq)** (`526fd92a`) with an optional **FITQ-6 DFlash2** speculative drafter — targeting NVIDIA Blackwell (`sm_120` / `sm_121`) and Apple Silicon.

---

## Quant Tiers & Headline Results (Greedy `T=0`, Lossless)

| Quant Pack | Card VRAM | Forward KL vs BF16 | Best For | Headline Speed | Receipt |
|---|---:|---:|---|---|---|
| **[`6.00 bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-6.00bpw)** | `25.3 GiB` | **`0.02479`** (near-lossless) | 96 GB · DGX Spark · max quality | `298.8` c=1 · **`1,111.5`** c=16 plain (PRO 6000) | [KL](receipts/qwen4-35b-a3b-fitq-6p0-96gb-kl-gb10-n4.md) · [Speed](receipts/rtxpro6000-fitq-b11-376c1fd8d-qualify-20261207/README.md) |
| **[`5.00 bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-5.00bpw)** | `21.4 GiB` | `0.01922`* (`-15%` paired) | 32 GB (RTX 5090 / PRO 4500) | Refreshed `547bafe7` (see `BENCHMARKS.md`) | [Refresh](receipts/fitq-5p00-547bafe7-refresh-20261208/README.md) |
| **[`4.00 bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw)** | `17.1 GiB` | `0.03695` | Speed: PRO 6000 · DGX Spark · 24 GB | **`544.2`** c=1 · **`1,535.8`** c=8 · **`26.2K`** 4K prefill | [PRO 6000](receipts/rtxpro6000-fitq-rc-526fd92a0-qualify-20261208/README.md) · [Spark](receipts/gb10-fitq-rc-34263ee0d-qualify-20261208/README.md) |
| **[`3.50 bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-3.50bpw)** | `15.1 GiB` | `0.05186` | 24 GB · fastest plain on DGX Spark | See `BENCHMARKS.md` | [Receipt](receipts/gb10-n6-fitq-3p50-42d29304-20261204/README.md) |
| **[`3.00 bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-3.00bpw)** | `13.2 GiB` | `0.09213` | 16 GB (RTX 5060 Ti / 5070 Ti, text-only) | Budget 16 GB tier | [Receipt](receipts/fitq-3p00-df298e22-16gb-serve-20261208/README.md) |
| **[`DFlash2 FITQ-6`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw)** | `456 MB` | `KL=0` (speculative) | Drafter for `3.50`–`6.00 bpw` | Bundled by `install.sh` | [Receipt](receipts/gb10-n2-dflash2-fitq-6bpw-self-quant-20261204/README.md) |

<sub>Stock clocks on PRO 6000 (`600 W`), PRO 4500 (`200 W`), and 16 GB; RTX 5090 `450 W` cap (`600 W` default); DGX Spark `2,200 MHz` GPU clock cap. Full per-workload numbers, quality notes & pin history in **[`BENCHMARKS.md`](BENCHMARKS.md)** and **[`RESULTS.md`](RESULTS.md)**.</sub>

---

## Quick Start

```bash
git clone https://github.com/aktor-lab/Qwen4-TensorFold-FITQ && cd Qwen4-TensorFold-FITQ
./scripts/install.sh        # detects Blackwell GPU, builds pinned TensorFold 526fd92a + grammar lib, downloads & verifies weights
./tools/start.sh            # starts OpenAI-compatible server (FP8 KV, prefix cache, FITQ-6 DFlash2 ON by default)
```

Verify locally in a second shell with `./tools/verify.sh` (runs [`aktor-verify`](https://github.com/aktor-lab/aktor-verify) offline and emits a SHA-256 receipt).  
Using a coding agent? Point it at [`AGENTS.md`](AGENTS.md). Running on Apple Silicon or building manually? See [`docs/MANUAL_INSTALL.md`](docs/MANUAL_INSTALL.md).

---

## Documentation & Files

| Document | Contents |
|---|---|
| **[`BENCHMARKS.md`](BENCHMARKS.md)** | Full SHA-256 model list, BF16 accuracy & multilingual disclosures, per-workload speed tables (PRO 6000, DGX Spark, 5090, PRO 4500, 16 GB), and release-gate history |
| **[`docs/MANUAL_INSTALL.md`](docs/MANUAL_INSTALL.md)** | Card-to-file matrix, presets, manual Zig + CUDA 13 build, Apple Silicon M5 Ultra setup, optional flags & sampling params |
| **[`RESULTS.md`](RESULTS.md)** · **[`receipts/`](receipts/)** | Full benchmark ledger and raw receipts |
| **[`AGENTS.md`](AGENTS.md)** · **[`ENGINE_PIN.json`](ENGINE_PIN.json)** | Coding-agent checklist and machine-readable pinned commit & weight SHA-256s |

---

## Credits & License

Built by equal co-authors **Lasse** and **Niklas Lenz** ([Aktor Lab](https://github.com/aktor-lab) · [aktorlab.com](https://aktorlab.com)). Recipes, configs, and receipts are **Apache-2.0**; see [`NOTICE`](NOTICE) for upstream model and drafter notices.
