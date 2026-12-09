<div align="center">
  <img src="assets/preview-banner.png" alt="Qwen4-35B-A3B FITQ on TensorFold" width="100%" />

  <br /><br />

  <a href="https://aktorlab.com"><img src="https://img.shields.io/badge/aktorlab.com-0A0A0C?style=for-the-badge" alt="aktorlab.com" /></a>
  <a href="https://huggingface.co/aktor-lab"><img src="https://img.shields.io/badge/Hugging_Face-FITQ_Packs-FF4D00?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face FITQ Packs" /></a>
  <a href="https://x.com/AktorLab"><img src="https://img.shields.io/badge/@AktorLab-F4F4F6?style=for-the-badge&logo=x&logoColor=0A0A0C" alt="@AktorLab" /></a>
  <a href="https://x.com/lasse_ai"><img src="https://img.shields.io/badge/@lasse__ai-F4F4F6?style=for-the-badge&logo=x&logoColor=0A0A0C" alt="@lasse_ai" /></a>
  <a href="https://x.com/niklaslenz_ai"><img src="https://img.shields.io/badge/@niklaslenz__ai-F4F4F6?style=for-the-badge&logo=x&logoColor=0A0A0C" alt="@niklaslenz_ai" /></a>
  <a href="https://github.com/aktor-lab/aktor-verify"><img src="https://img.shields.io/badge/aktor--verify-Receipts-0A0A0C?style=for-the-badge" alt="aktor-verify" /></a>
</div>

<br />

# Qwen4-35B-A3B · FITQ on TensorFold

Verified **FITQ (trellis) quantizations** (`3.00` to `6.00 bpw`) of **`Qwen/Qwen4-35B-A3B`**, served by pinned **[`aktor-lab/TensorFold`](https://github.com/aktor-lab/TensorFold/tree/qwen4-fitq)** (`526fd92a`) with a custom **FITQ-6 DFlash2** speculative drafter — targeting **NVIDIA Blackwell (`sm_120` & `sm_121`)** and **Apple Silicon**.

Out of the box, `./tools/start.sh` launches an OpenAI-compatible server with **FP8 KV cache**, **paged shared KV pool**, **prefix caching ON**, and **FITQ-6 DFlash2 speculative decoding ON** (`128K × 4` context on RTX PRO 6000 & DGX Spark; `32K × 2` on 32 GB; `8K/16K` text-only on 16 GB).

---

## Quick Start

### Option 1 — 3-Command Install & Run

```bash
git clone https://github.com/aktor-lab/Qwen4-TensorFold-FITQ && cd Qwen4-TensorFold-FITQ
./scripts/install.sh        # detects Blackwell GPU, builds pinned TensorFold 526fd92a + libtfgrammar.so, downloads & SHA-256 verifies weights
./tools/start.sh            # starts server; optional: run ./tools/verify.sh from a second shell
```

### Option 2 — Install with Your Coding Agent (Copy-Paste Prompt)

Paste this into **Claude Code, Codex, Cursor, Antigravity, or OpenCode**:

```text
Clone https://github.com/aktor-lab/Qwen4-TensorFold-FITQ and follow AGENTS.md and ENGINE_PIN.json:
run ./scripts/install.sh (auto-detects the Blackwell GPU, builds pinned TensorFold 526fd92a + libtfgrammar.so,
and downloads + SHA-256 verifies the matching FITQ pack and FITQ-6 DFlash2 drafter), start the OpenAI-compatible
server with ./tools/start.sh, then verify the running server with ./tools/verify.sh and report the receipt.
```

*(Building manually with Zig 0.17.0 + CUDA 13, customizing presets, or running on Apple Silicon Mac? See [`docs/MANUAL_INSTALL.md`](docs/MANUAL_INSTALL.md).)*

---

## Quant Tiers, Quality & Headline Speeds

All five `r4096` FITQ packs load straight from a plain Hugging Face download. Headline speeds are **lossless greedy (`T=0`)** with exact parity (`KL=0.0` vs plain):

| Weight Pack (HF) | Disk / Card VRAM | Forward KL vs BF16 | Top-1 vs BF16 | Best For | Headline Speed | Receipt |
|---|---:|---:|---:|---|---|---|
| **[`6.00 bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-6.00bpw)** | `48.4 GB` / `25.3 GiB` | **`0.02479`** | **`95.03%`** | Near-lossless quality: 96 GB & DGX Spark | `298.8` c=1 · **`1,111.5`** c=16 plain (PRO 6000) | [KL](receipts/qwen4-35b-a3b-fitq-6p0-96gb-kl-gb10-n4.md) · [Speed](receipts/rtxpro6000-fitq-b11-376c1fd8d-qualify-20261207/README.md) |
| **[`5.00 bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-5.00bpw)** | `44.2 GB` / `21.4 GiB` | `0.01922`* (`-15%`) | `95.40%`* | 32 GB cards (RTX 5090 / PRO 4500) | Refreshed `547bafe7` pack | [Refresh](receipts/fitq-5p00-547bafe7-refresh-20261208/README.md) |
| **[`4.00 bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw)** | `40.0 GB` / `17.1 GiB` | `0.03695` | `93.97%` | Speed flagship: PRO 6000 · DGX Spark · 24 GB | **`544.2`** c=1 · **`1,535.8`** c=8 · **`26.2K`** 4K prefill | [PRO 6000](receipts/rtxpro6000-fitq-rc-526fd92a0-qualify-20261208/README.md) · [Spark](receipts/gb10-fitq-rc-34263ee0d-qualify-20261208/README.md) |
| **[`3.50 bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-3.50bpw)** | `37.9 GB` / `15.1 GiB` | `0.05186` | `92.76%` | 24 GB · fastest plain decode on DGX Spark | See `BENCHMARKS.md` | [Receipt](receipts/gb10-n6-fitq-3p50-42d29304-20261204/README.md) |
| **[`3.00 bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-3.00bpw)** | `35.8 GB` / `13.2 GiB` | `0.09213` | `90.04%` | 16 GB budget tier (RTX 5060 Ti / 5070 Ti, text-only) | Text-only (`--no-drafts`) | [Receipt](receipts/fitq-3p00-df298e22-16gb-serve-20261208/README.md) |
| **[`DFlash2 FITQ-6`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw)** | `456 MB` | `KL=0` (draft) | — | Speculative drafter for `3.50`–`6.00 bpw` | Installed automatically | [Receipt](receipts/gb10-n2-dflash2-fitq-6bpw-self-quant-20261204/README.md) |

### Key Highlights & Disclosures
- **Near-lossless 6.00 bpw:** Forward KL **`0.02479` nats/tok** vs BF16, **`95.03%`** top-1, only **8** high-confidence flips in `65,504` predictions (`PPL 3.808 vs 3.804`).
- **RTX PRO 6000 (`sm_120`, stock `600 W`):** Active pin `526fd92a` pushes `4.00 bpw` 4K prefill to **`26,230.1 tok/s`** (`-12.50%` TTFT), `32K` prefill to **`24,730.3 tok/s`**, `128K` retrieval in **`5.27 s`** (`6/6` exact), and `c=64` soak to **`1,115.3 tok/s`** (`512/512`, `0` errors), on top of **`544.2 tok/s`** `c=1` / **`1,535.8 tok/s`** `c=8` code decode (`34263ee0`).
- **DGX Spark GB10 (`sm_121a`, `2,200 MHz` GPU clock cap):** `4.00 bpw` + FITQ-6 DFlash2 hits **`121.2`** code / **`95.5`** prose / **`136.7`** structured at `c=1`, **`468.1 tok/s`** structured at `c=8`, and **`-7.31%`** 4K prefill TTFT (`640/640` exact).
- **Important caveats:** Multilingual is the weakest domain at every tier (`0.069` KL at 6.00 bpw → `0.249` at 3.00 bpw). `3.00 bpw` on 16 GB is currently text-only (`--vision` engine-blocked). RTX 5090 runs used a **`450 W`** power cap (`600 W` default); DGX Spark runs used a **`2,200 MHz`** clock cap (not stock clocks). Full per-workload tables & caveats live in **[`BENCHMARKS.md`](BENCHMARKS.md)**.

---

## Verify Locally (`aktor-verify`)

```bash
./tools/verify.sh           # runs aktor-verify offline against your running server and writes receipt.json + receipt.png
```

---

## License & Credits

- **License:** Recipes, configs, scripts, and receipts in this repository are licensed under **[Apache-2.0](LICENSE)**.
- **Weight & component notices:** Base model `Qwen/Qwen4-35B-A3B` is Apache-2.0; the FITQ-6 drafter quantizes `RadixArk/Qwen4-35B-A3B-Dflash2` (publisher states no license — see **[`NOTICE`](NOTICE)**).
- **Credits:** Built by equal co-authors **Lasse** and **Niklas Lenz** ([Aktor Lab](https://github.com/aktor-lab) · [aktorlab.com](https://aktorlab.com)), built on TensorFold (`qwen4-fitq`) and community PRs (`@Droptops`).

---

## For Coding Agents & Automation

Machine-readable source of truth: **[`ENGINE_PIN.json`](ENGINE_PIN.json)** (active commit `526fd92a`, exact `model.fitq` & `drafter.fitq` SHA-256s) · **[`RESULTS.md`](RESULTS.md)** · **[`AGENTS.md`](AGENTS.md)**.

| Hardware Class | Recommended Pack | Automatic Engine Policy (`526fd92a`) | Context Default |
|---|---|---|---|
| **RTX PRO 6000 96 GB** (`188 SMs`, `sm_120`) | `4.00 bpw` (speed) or `6.00 bpw` (quality) | `rowcost`, `skip_ingest=true`, `plain_streams=9` (`sms > 112`) | `128K × 4` |
| **RTX 5090 32 GB** (`170 SMs`, `sm_120`) | `5.00 bpw` (or `4.00 bpw`) | `rowcost`, `skip_ingest=true`, `plain_streams=9` (`sms > 112`) | `32K × 2` |
| **RTX PRO 4500 32 GB** (`82 SMs`, `sm_120`) | `5.00 bpw` (or `4.00 bpw`) | `legacy`, `skip_ingest=false`, `plain_streams=5` (`sms <= 112`) | `32K × 2` |
| **DGX Spark GB10 121 GiB** (`48 SMs`, `sm_121a`) | `4.00 bpw` or `6.00 bpw` | `plain_streams=9` preset, DFlash2 active through `c=8` | `128K × 4` |
| **16 GB Blackwell** (`RTX 5060 Ti / 5070 Ti`) | `3.00 bpw` (text-only) | `--parallel 1 --no-drafts` (`--vision` blocked) | `8K` / `16K` |

- **Build requirements:** Zig `0.17.0` + CUDA `13.x` (`-Dnvcc` pointing to CUDA 13) + `libtfgrammar.so` (required for structured output & forced tool calls; `./scripts/install.sh` handles all of this).
- **Benchmark hygiene:** Pass `--bench` to `./tools/start.sh` (or `--no-thinking --prompt-cache-gib 0`) for cold benchmark runs; verify with `./tools/verify.sh` (exit `0` = pass, `2` = sanity fail, `3` = below range).
- **Deep references:** **[`BENCHMARKS.md`](BENCHMARKS.md)** (full SHA-256 list, BF16 accuracy, all per-workload tables & pin history) · **[`docs/MANUAL_INSTALL.md`](docs/MANUAL_INSTALL.md)** (manual Zig/CUDA build, presets, Apple Silicon M5 Ultra & optional flags) · **[`receipts/`](receipts/)**.
