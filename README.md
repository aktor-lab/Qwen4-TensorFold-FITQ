<div align="center">
  <img src="assets/preview-banner.png" alt="Qwen4-35B-A3B FITQ on TensorFold" width="100%" />

  <sub>Banner figures (greedy <code>T=0</code>, lossless <code>KL=0.0</code>, active pin <code>3accfe344</code> / <code>3accfe344afd</code>): RTX PRO 6000 (stock <code>600 W / 3,090 MHz</code>) &amp; DGX Spark GB10 (<code>2,200 MHz</code> GPU clock cap disclosed, <code>stock: false</code>) — full provenance in <a href="BENCHMARKS.md"><code>BENCHMARKS.md</code></a>.</sub>

  <br /><br />

  <a href="https://aktorlab.com"><img src="https://img.shields.io/badge/aktorlab.com-0A0A0C?style=for-the-badge" alt="aktorlab.com" /></a>
  <a href="https://huggingface.co/aktor-lab"><img src="https://img.shields.io/badge/Hugging_Face-FITQ_Packs-FF4D00?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face FITQ Packs" /></a>
  <a href="https://x.com/AktorLab"><img src="https://img.shields.io/badge/@AktorLab-F4F4F6?style=for-the-badge&logo=x&logoColor=0A0A0C" alt="@AktorLab" /></a>
  <a href="https://x.com/lasse_ai"><img src="https://img.shields.io/badge/@lasse__ai-F4F4F6?style=for-the-badge&logo=x&logoColor=0A0A0C" alt="@lasse_ai" /></a>
  <a href="https://x.com/niklaslenz_ai"><img src="https://img.shields.io/badge/@niklaslenz__ai-F4F4F6?style=for-the-badge&logo=x&logoColor=0A0A0C" alt="@niklaslenz_ai" /></a>
  <a href="https://github.com/aktor-lab/aktor-verify"><img src="https://img.shields.io/badge/aktor--verify-Receipts-0A0A0C?style=for-the-badge" alt="aktor-verify" /></a>
</div>

<br />

# Qwen4-35B-A3B · FITQ on TensorFold (`dfly2-qsa` Branch)

Verified **FITQ (trellis) quantizations** (`3.00` to `6.00 bpw`) of **`Qwen/Qwen4-35B-A3B`**, served by pinned **[`aktor-lab/TensorFold`](https://github.com/aktor-lab/TensorFold/tree/dfly2-qsa)** (`dfly2-qsa` @ [`471e27c1b`](https://github.com/aktor-lab/TensorFold/commit/471e27c1bb4e955d44a7ae0e494df5ff542635e9), atop `qwen4-fitq` @ [`3accfe344`](https://github.com/aktor-lab/TensorFold/commit/3accfe344afd72063d806594301e9d293e14a0a8)) with both **FITQ-6 DFly2-QSA** (`0 B` persistent drafter KV, zero-flag adaptive `RegimePolicy`) and **FITQ-6 DFlash2** speculative drafters — targeting **NVIDIA Blackwell (`sm_120` & `sm_121`)** and **Apple Silicon**.

By equal co-authors **Lasse (`Maxrio9` / [@lasse_ai](https://x.com/lasse_ai))** and **Niklas Lenz (`Nipale-ai` / [@niklaslenz_ai](https://x.com/niklaslenz_ai))** under **[@AktorLab](https://x.com/AktorLab)**. For standard DFlash2 presets, `./tools/start.sh` launches an OpenAI-compatible server with **FP8 KV cache** (`--kv-cache fp8`), **auto-headroom context up to `262,144` (256K)**, **prefix caching ON**, **native `--vision`**, and **FITQ-6 DFlash2 + `TF_DFLASH2_SUFFIX=1` ON** (with Phase 1 `sm_120` Cold-Expert Offload on 16 GB cards with `>= 32 GB` system RAM). For **DFly2-QSA**, see the dedicated zero-flag setup and receipts directly below.

---

## DFly2-QSA Speculative Decoding (`0 B` Persistent Drafter KV, Lossless `KL = 0.0`)

> **Honest Positioning — When to Pick DFly2-QSA vs DFlash2:**
> - **DFly2-QSA is the right pick for** **`0 B` persistent drafter KV**, **high concurrency (`c=8` / `c=16`, where DFlash2 drops below Plain)**, and **true long-context retrieval beyond DFlash2's 2,048-token sliding window**, with faster per-round latency (`ms/rnd`) than DFlash2 on **every `c=1` workload (`9/9` cells)**.
> - **DFlash2 still leads** short-context `c=1` and short-prompt `c=8` `tok/s` on higher drafter acceptance `tau`.
> - **Coverage note:** **No RTX 5090 DFly2-QSA receipts are published yet.**

### Pinned Public Artifacts (`dfly2-qsa`)

- **Engine:** [`aktor-lab/TensorFold`](https://github.com/aktor-lab/TensorFold/tree/dfly2-qsa) branch `dfly2-qsa` @ [`471e27c1b`](https://github.com/aktor-lab/TensorFold/commit/471e27c1bb4e955d44a7ae0e494df5ff542635e9) (`471e27c1bb4e955d44a7ae0e494df5ff542635e9`)
- **Target Pack:** [`aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw) (rev `f7e5182ba370`)
- **DFly2-QSA Drafter Pack:** [`aktor-lab/DFly2-QSA-Qwen4-35B-A3B-FITQ-6bpw`](https://huggingface.co/aktor-lab/DFly2-QSA-Qwen4-35B-A3B-FITQ-6bpw) (rev `57bcf305b116`)
- **Full Receipt:** **[`receipts/blackwell-fitq-dfly2-qsa-20261218/README.md`](receipts/blackwell-fitq-dfly2-qsa-20261218/README.md)**

### Zero-Flag Usage (Out-of-the-Box Adaptive `RegimePolicy`)

No tuning flags are required: FITQ drafter auto-detection, CUDA-graphed draft & `B >= 1` shared verify (`verify_eagers_bypass = 0`), Tensor Core `m16n8k16` GQA, and the zero-sync `Concurrency × Context × Online tau_ema` `RegimePolicy` are all enabled by default with `0 B` persistent drafter KV and lossless `KL = 0.0` vs plain decode:

```sh
git clone -b dfly2-qsa https://github.com/aktor-lab/TensorFold.git
cd TensorFold && git checkout 471e27c1bb4e955d44a7ae0e494df5ff542635e9
zig build native -Dsm=120 -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=fast   # -Dsm=121 for DGX Spark GB10

hf download aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw --revision f7e5182ba370 --local-dir ./weights/Qwen4-35B-A3B-FITQ-4.00bpw
hf download aktor-lab/DFly2-QSA-Qwen4-35B-A3B-FITQ-6bpw --revision 57bcf305b116 --local-dir ./weights/DFly2-QSA-Qwen4-35B-A3B-FITQ-6bpw

./out/native/bin/tensorfold-native serve ./weights/Qwen4-35B-A3B-FITQ-4.00bpw \
  --backend cuda \
  --drafter ./weights/DFly2-QSA-Qwen4-35B-A3B-FITQ-6bpw \
  --kv-cache fp8 \
  --parallel 16
```

### Verified Receipts — RTX PRO 6000 96 GB (Stock `600 W / 3,090 MHz`, Zero-Flag, Same-Build Matched)

Timers OFF, `1` warmup + `3` timed median, greedy `T=0`, **`KL = 0.0`** (`128/128` bit-exact BF16 committed target logits, `15/15` greedy token SHA parity, `verify_eagers_bypass = 0`):

| Workload | Plain (`tok/s`) | Matched DFlash2 (`tok/s`) | **DFly2-QSA Zero-Flag (`tok/s`)** | DFly2 vs Plain / DFlash2 |
|---|---:|---:|---:|---|
| **`c=16` (`8K` mixed)** | `877.8` | `853.5` | **`986.7`** full / **`1,004.35`** ABBA (peak `1,025.4`) | **`+12.4%`** vs Plain · **`+15.6%`** vs DFlash2 |
| **`c=8` (`8K` mixed)** | `655.2` | `791.3` | **`788.2`** full / **`796.00`** ABBA | **`+20.3%`** vs Plain · parity with DFlash2 |
| **`29K` doc retrieval (`c=1`)** | `233.6` | `589.2` (`7.732 ms/rnd`) | **`613.2`** (`7.429 ms/rnd`) | **`2.62×`** vs Plain · **`+4.1%` WIN** vs DFlash2 |
| **`128K` prose (`c=1`, `0 B` draft KV)** | `226.1` | `397.1` (`7.273 ms/rnd`) | **`362.4`** (`6.731 ms/rnd`, **`-7.5%` ms/rnd**) | **`1.60×`** vs Plain · `-8.7%` vs DFlash2 |
| **Qualify `c=1` (`prose`/`code`/`conv`/`struct`)** | `243.9` / `243.5` / `243.8` / `243.8` | `450.2` / `514.9` / `397.4` / `451.8` | **`358.7` / `388.5` / `311.6` / `382.5`** | Faster `ms/rnd` on **9/9 `c=1` cells**; DFlash2 leads on `tau` |
| **Qualify `c=8` (`prose`/`code`/`conv`)** | `1,224.2` / `1,220.5` / `1,236.8` | `1,482.1` / `1,748.0` / `1,471.7` | **`1,304.3` / `1,440.2` / `1,227.7`** | `+6.5%` / `+18.0%` / `-0.7%` vs Plain |

**Cross-GPU Context (pre-squash Blackwell development builds; zero-flag `471e27c1b` re-runs pending; full tables in [`receipts/blackwell-fitq-dfly2-qsa-20261218/README.md`](receipts/blackwell-fitq-dfly2-qsa-20261218/README.md)):**
- **RTX PRO 4500 32 GB (`sm_120`, stock `200 W / 3,090 MHz`):** `0` expert offload up to `128K c=1` (`259.2 tok/s`, `-322 MiB` VRAM vs DFlash2) and `8K c=8` (**`400.6 tok/s`**, beating DFlash2 `396.3` at `-622 MiB` VRAM), `8K prose c=1` **`268.4 tok/s`** (`+58.1%` vs Plain `169.8`), `KL = 0.0`, `verify_eagers_bypass = 0`.
- **DGX Spark GB10 128 GB UMA (`sm_121a`, `2,200 MHz` SM clock cap disclosed, `stock: false`):** `8K mixed c=16` **`201.4 tok/s`** (**`+8.2%`** over DFlash2 `186.2`, `+6.3%` over Plain `189.4`), `c=8` **`174.0 tok/s`** (beats DFlash2 `173.7`), `8K prose c=1` **`105.6 tok/s`**, `128K prose c=1` **`98.6 tok/s`** (`0 B` draft KV), `KL = 0.0`, `verify_eagers_bypass = 0`.

---

## Quick Start (DFlash2 Presets)

### Option 1 — 3-Command Install & Run

```sh
git clone https://github.com/aktor-lab/Qwen4-TensorFold-FITQ && cd Qwen4-TensorFold-FITQ
./scripts/install.sh                  # detects Blackwell GPU, builds pinned TensorFold 3accfe344 + libtfgrammar.so, downloads & SHA-256 verifies weights
./tools/start.sh --preset rtx-pro-6000 # or omit --preset to auto-detect; run ./tools/verify.sh from a second shell
```

### Option 2 — Install with Your Coding Agent (Copy-Paste Prompt)

Paste this into **Claude Code, Codex, Cursor, Antigravity, or OpenCode**:

```text
Clone https://github.com/aktor-lab/Qwen4-TensorFold-FITQ and follow AGENTS.md and ENGINE_PIN.json:
run ./scripts/install.sh (auto-detects the Blackwell GPU, builds pinned TensorFold 3accfe344 + libtfgrammar.so,
and downloads + SHA-256 verifies the matching FITQ pack and FITQ-6 DFlash2 drafter), start the OpenAI-compatible
server with ./tools/start.sh, then verify the running server with ./tools/verify.sh and report the receipt.
```

*(Manual Zig 0.17.0 + CUDA 13.x build, full presets table, per-card launch flags, Apple Silicon M5 Ultra, `--vision`, and optional flags: see **[`docs/MANUAL_INSTALL.md`](docs/MANUAL_INSTALL.md)**.)*

---

## Quant Tiers & Flagship Hardware Speeds

All five `r4096` FITQ packs load directly from a plain Hugging Face download. Speeds below are **lossless greedy (`T=0`, `KL=0.0` vs plain)** reported per workload (`prose` / `code` / `conv` tok/s):

| Hardware Tier | Recommended Pack (HF) | KL vs BF16 | Default Context | Flagship Speeds (`prose` / `code` / `conv` tok/s) | Receipt |
|---|---|---:|---|---|---|
| **96 GB RTX PRO 6000** (`sm_120`, stock `600 W`) | **[`4.00 bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw)** (speed) · **[`6.00 bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-6.00bpw)** (quality) | `0.02187`† · **`0.01596`**\* | `262,144 × 16` (`4.19M` KV) | 4.00 DF2 `c=1`: **`302.4` / `544.2` / `407.0`** · `c=8`: **`1,107.5` / `1,535.8` / `1,256.4`** · 4K prefill **`26.2K`**; 6.00 `c=16` plain: `1,111.5` / `1,100.8` | [526fd92a](receipts/rtxpro6000-fitq-rc-526fd92a0-qualify-20261208/README.md) · [4.00 v1.0.3](receipts/fitq-4p00-1197886d-refresh-20261211/README.md) · [6.00](receipts/fitq-6p00-ab93977e-refresh-20261209/README.md) |
| **DGX Spark GB10 121 GiB** (`sm_121a`, `2,200 MHz` cap) | **[`4.00 bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw)** · **[`6.00 bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-6.00bpw)** | `0.02187`† · **`0.01596`**\* | `262,144 × 16` (`4.19M` KV) | 4.00 DF2 `c=1`: **`105.8` / `152.0` / `102.0`** · `c=8`: **`302.0` / `332.4` / `295.6`** · `widecopy-127` verbatim copy **`+51.9%`** to **`977.0`** / 171.7K **`+41.3%`** (`KL=0.0`) | [1b61bf0da](receipts/blackwell-fitq-dualarch-widecopy-127-20261211/README.md) · [b2e11b03e](receipts/blackwell-fitq-rc-b2e11b03e-tree-hc-adaptive-20261209/README.md) |
| **32 GB RTX 5090 (`450 W` cap) / PRO 4500 (stock)** | **[`5.00 bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-5.00bpw)** · **[`4.00 bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw)** | `0.01922`\* · `0.02187`† | `auto` (up to `262,144`) × `1` | `widecopy-127`: 5090 **`+26.3%..+98.0%`** copy, PRO 4500 **`+40.4%`** (`KL=0.0`); 5090 `c=8`: **`606.6` / `686.4` / `630.5`**; PRO 4500 `c=8`: **`1,049.2`** code | [1b61bf0da](receipts/blackwell-fitq-dualarch-widecopy-127-20261211/README.md) · [PRO 4500](receipts/blackwell-fitq-rc-c2211054-qmmf-offload-p2-20261210/README.md) |
| **16 GB RTX 5060 Ti** (`sm_120`, stock, `>= 32 GB` RAM) | **[`3.00 bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-3.00bpw)** (`rtx-16gb`) · **[`4.00 bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw)** (`rtx-16gb-quality`) | `0.09213` · `0.02187`† | `131,072 × 1` (offload; `256K` NIAH PASS) | 3.00 DF2 128K: **`135.1` / `170.2`** cold (`142.7` / `199.0` warm); 4.00 `rtx-16gb-quality` (`CHUNK=512`): **`84.0–84.9` / `116.4–119.9`** cold (`98.5` / `145.9` warm) prose / code, **`1.72×`** faster cold TTFT | [cold/warm](receipts/rtx5060ti-16gb-fitq-cold-warm-chunk512-20261211/README.md) |

*\*Paired 48-doc Corpus v1 KL (`ab93977e` 6.00 bpw: `95.82%` top-1, `1` HC flip; `547bafe7` 5.00 bpw: `95.40%` top-1). †Paired 84-doc 7-domain Gate-1 KL for v1.0.3 4.00 bpw `1197886d` (`0.02342 -> 0.02187`, `-6.58%` vs prior `4067a980`; `39.96 GB`, `17.01 GiB` GPU residency; earlier `4.00 bpw` flagship speed rows were measured on prior `4067a980`, see `BENCHMARKS.md`). Also released: **[`3.50 bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-3.50bpw)** (`0.05186` KL, 24 GB) and **[`DFlash2-FITQ-6.00bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw)** (`455.7 MB`, installed automatically).*

> **Clock, power & caveat disclosure:** DGX Spark GB10 speed runs used a `2,200 MHz` GPU clock cap (`nvidia-smi -lgc`, `stock: false`; `ce031fa2` vision gate ran at `3,003 MHz` unthrottled); RTX 5090 runs used a `450 W` power cap (`600 W` default); other RTX cards ran stock. Multilingual is the weakest domain at every tier, and 16 GB Cold-Expert Offload requires `>= 32 GB` system RAM (`--preset rtx-16gb-no-offload` for 16 GB RAM hosts). Full per-workload tables, SHA-256 digests, BF16 accuracy, and pin history live in **[`BENCHMARKS.md`](BENCHMARKS.md)**.

---

## Verify Locally (`aktor-verify`)

```sh
./tools/verify.sh           # runs structured-output check + aktor-verify offline and writes receipt.json + receipt.png
```

---

## License & Credits

- **License:** Recipes, configs, scripts, and receipts are **[Apache-2.0](LICENSE)** (see **[`NOTICE`](NOTICE)** for base model `Qwen/Qwen4-35B-A3B` Apache-2.0, `RadixArk/Qwen4-35B-A3B-Dflash2` no-license notice, Morrowmake FITQ, and Space Grotesk OFL).
- **Credits:** Equal co-authors **Lasse (`Maxrio9` / [@lasse_ai](https://x.com/lasse_ai))** and **Niklas Lenz (`Nipale-ai` / [@niklaslenz_ai](https://x.com/niklaslenz_ai))** ([Aktor Lab](https://github.com/aktor-lab) · [aktorlab.com](https://aktorlab.com)), built on [`aktor-lab/TensorFold`](https://github.com/aktor-lab/TensorFold/tree/qwen4-fitq) (`qwen4-fitq`) with community contributions by **`@Droptops`**.

---

## For Coding Agents & Automation

Machine-readable source of truth: **[`ENGINE_PIN.json`](ENGINE_PIN.json)** (active commit `3accfe344` / `3accfe344afd72063d806594301e9d293e14a0a8`, exact `model.fitq` & `drafter.fitq` SHA-256s) · **[`AGENTS.md`](AGENTS.md)** · **[`RESULTS.md`](RESULTS.md)**.

| Hardware Class | Preset | Automatic Policy (`3accfe344`) | Context |
|---|---|---|---|
| **RTX PRO 6000 96 GB** (`188 SMs`, `sm_120`) | `rtx-pro-6000` / `-quality` | `rowcost`, `skip_ingest=true`, `plain_streams=9` | `262,144 × 16` / `14` |
| **DGX Spark GB10 121 GiB** (`48 SMs`, `sm_121a`) | `dgx-spark` / `-quality` | `plain_streams=9`, DFlash2 active through `c=8` | `262,144 × 16` |
| **RTX 5090 32 GB** (`170 SMs`, `sm_120`) | `rtx-32gb` / `-quality` | `rowcost`, `skip_ingest=true`, `plain_streams=9` | `auto` (`262K`) × `1` |
| **RTX PRO 4500 32 GB** (`82 SMs`, `sm_120`) | `rtx-32gb` / `-quality` | `legacy`, `skip_ingest=false`, `plain_streams=5` | `auto` (`262K`) × `1` |
| **16 GB Blackwell** (`RTX 5060 Ti / 5070 Ti`) | `rtx-16gb` / `-quality` | Phase 1 Cold-Expert Offload (`>= 32 GB` RAM) | `131,072 × 1` |

- **Build & verify:** Zig `0.17.0` + CUDA `13.x` + `libtfgrammar.so` (handled by `./scripts/install.sh`).
- **Benchmark hygiene:** `./tools/start.sh --bench` (`--no-thinking --prompt-cache-gib 0`), then `./tools/verify.sh` (`0` pass, `2` sanity fail, `3` below range).
- **[Check suffix drafting on an RTX 5090](docs/MANUAL_INSTALL.md#check-suffix-drafting-on-an-rtx-5090)** with a fresh-code request and a long verbatim copy. Includes PowerShell launch flags and per-request counters.
- **Deep references:**
  - **[`BENCHMARKS.md`](BENCHMARKS.md)** — full per-workload tables, SHA-256 list, BF16 accuracy & pin history.
  - **[`docs/MANUAL_INSTALL.md`](docs/MANUAL_INSTALL.md)** — manual Zig/CUDA build, presets, Apple Silicon & CLI/env flags.
  - **[`receipts/`](receipts/)** — raw JSON receipts, harness scripts & logs.
