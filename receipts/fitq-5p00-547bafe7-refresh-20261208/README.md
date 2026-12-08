# FITQ 5.00 bpw Pack Refresh (`547bafe7` vs Prior `33846eb9`) — Paired Quality & Dual-Card Serve Gate

**Equal collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**Verdict: `PASS` — RELEASE-READY** (`0` parity mismatches, `0` CUDA graph capture failures, `-14.99%` paired forward KL vs prior `33846eb9`).

This receipt records the refresh of `aktor-lab/Qwen4-35B-A3B-FITQ-5.00bpw` from pack `33846eb9` to `547bafe7`: artifact verification, paired `fitq eval-compare` quality against BF16 and the prior `33846eb9` pack, and two independent TensorFold serve gates on RTX PRO 6000 Blackwell (`sm_120`) and DGX Spark GB10 (`sm_121a`).

## 1. Artifact Provenance & Integrity

| Field | Value |
|---|---|
| Hugging Face repo | [`aktor-lab/Qwen4-35B-A3B-FITQ-5.00bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-5.00bpw) |
| Hugging Face commit | `2fe37549f2e91e9dda4c32d24e26112fd0be7aea` |
| File | `model.fitq` |
| File size | `44,168,142,016` B (`44.17 GB`) |
| Card-resident text GPU weights | `21.35 GiB` |
| `model.fitq` SHA-256 | `547bafe7a4d1104b020cd1391afa3641352a9fcb81c9441ff85cd4de6db8095f` |
| `weights_sha256` | `cd7c85d603a5301e91c1233421ae32a065bca438dd082e40e3ade90b193bcca0` |
| `fitq verify --write-sha256` | **PASS** — `32,672/32,672` payload hashes verified, `193,320,832` finite FP16 scales, `0` errors |
| Expert bit-width floor | `0` `t2`/`t2p5` experts (vs `111` `t2` + `697` `t2p5` experts in prior `33846eb9`) |
| Companion files on HF | `config.json`, `tokenizer.json`, `chat_template.jinja`, and `tokenizer_config.json` shipped alongside `model.fitq` |

## 2. Paired Quality vs Prior `33846eb9` (`fitq eval-compare`, BF16 Reference)

Paired `fitq eval-compare` across **`48` held-out documents (`32,005` scored tokens)**, `A8` activation route, BF16 reference execution, comparing `547bafe7` directly against the prior `5.00 bpw` pack `33846eb9` on the exact same token stream.

> **Panel note:** This paired 48-document held-out evaluation is a separate panel from the earlier single-pack `fitq eval` table (`6.00` / `4.00` / `3.50` bpw) and is directly paired against the prior `33846eb9` 5.00 bpw pack. Do not compare raw KL values across different panels directly.

### 2.1 Overall Metrics

| Metric | Prior `33846eb9` | Refreshed `547bafe7` | Delta |
|---|---:|---:|---|
| Pooled forward KL (nats/tok) | `0.022604` | **`0.019215`** | **`-14.99%`** (95% CI `[-20.41%, -9.18%]`, Wilcoxon `W=310.0, p=0.00378`, `34/48` improved) |
| Macro forward KL (nats/tok) | `0.027163` | **`0.022373`** | **`-17.63%`** |
| Pooled reverse KL (nats/tok) | `0.022883` | **`0.019042`** | **`-16.78%`** |
| Top-1 match vs BF16 | `94.89%` | **`95.40%`** | **`+0.51 pp`** |
| Top-5 match vs BF16 | `99.88%` | **`99.91%`** | **`+0.03 pp`** |
| High-confidence flips (`p >= 0.9`) | `10` (`0.061%`) | **`4`** (`0.024%`) | **`-60%`** |
| Perplexity (FITQ vs BF16 `3.5488`) | `3.5455` | **`3.5483`** | `-0.014%` vs BF16 |

### 2.2 Per-Domain Forward KL Breakdown

| Domain | Prior `33846eb9` | Refreshed `547bafe7` | Pooled Δ | Win / Loss (docs) |
|---|---:|---:|---:|---:|
| `chat` | `0.01522` | **`0.01212`** | **`-20.35%`** | `8/0` |
| `code` | `0.00925` | **`0.00684`** | **`-26.10%`** | `6/2` |
| `math` | `0.01017` | **`0.00915`** | **`-9.99%`** | `4/4` |
| `multilingual` (worst domain) | `0.05412` | **`0.04755`** | **`-12.15%`** | `7/1` |
| `structured` | `0.02913` | **`0.02284`** | **`-21.59%`** | `5/3` |
| `tools` | `0.02350` | `0.02366` | `+0.69%` pooled / **`-21.72%`** macro | `4/4` |

## 3. Serve Gate 1 — RTX PRO 6000 Blackwell (`sm_120`)

- **GPU & clocks:** NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`sm_120`), stock `600 W` power limit / `3,090 MHz` max SM clock (`stock: true`).
- **Engine & drafter:** TensorFold `251bf834c` (`qwen4-fitq`), HF-pinned `DFlash2-FITQ-6.00bpw` (`47406efe`).
- **Load & graph integrity:** **`8/8` clean loads**, **`0` CUDA graph capture failures**, peak VRAM **`31,160 MiB`**.
- **Exact greedy parity (`547bafe7` + `DFlash2-FITQ-6.00bpw` vs `547bafe7` plain):** **`72/72` streams / `10,240/10,240` tokens**, **`0` mismatches**.

### 3.1 Quick ABBA Speed vs Prior `33846eb9` (Identical TensorFold `251bf834c`)

| Mode / `c` | Workload | Prior `33846eb9` (tok/s) | Refreshed `547bafe7` (tok/s) | Delta | Notes |
|---|---|---:|---:|---:|---|
| Plain (`--drafter off`) `c=1` | `prose` | `172.80` | `166.27` | `-3.78%` | Reflects elimination of `t2`/`t2p5` experts |
| Plain (`--drafter off`) `c=1` | `code` | `173.99` | `168.16` | `-3.35%` | Reflects elimination of `t2`/`t2p5` experts |
| Plain (`--drafter off`) `c=1` | `conv` | `173.88` | `168.14` | `-3.30%` | Reflects elimination of `t2`/`t2p5` experts |
| Plain (`--drafter off`) `c=1` | `structured` | `176.56` | `167.20` | `-5.30%` | Reflects elimination of `t2`/`t2p5` experts |
| Plain (`--drafter off`) `c=8` | `prose` / `code` / `conv` / `structured` | — | — | `-2.77%` / `+2.79%` / `+3.77%` / `-1.86%` | Iso-speed (`+0.48%` mean) |
| `DFlash2-FITQ-6.00bpw` (`47406efe`) `c=1` | `prose` / `code` / `conv` / `structured` | `code: 318.1` | `code: 257.8` | `-1.78%` / `-18.97%` / `-8.94%` / `+0.78%` | Still `+12.5%..+53.3%` faster than plain at `c=1`; `code` shift reflects single-prompt greedy acceptance `2.71 -> 2.22` tok/rnd |
| `DFlash2-FITQ-6.00bpw` (`47406efe`) `c=8` | `prose` / `code` / `conv` / `structured` | — | — | `+5.83%` / `+0.74%` / `-4.52%` / `+2.25%` | `+1.08%` mean |

## 4. Serve Gate 2 — DGX Spark GB10 (`sm_121a`)

- **GPU & clocks:** NVIDIA DGX Spark GB10 (`sm_121a`), `2,200 MHz` GPU clock limit via `nvidia-smi -lgc 300,2200` (max SM `3,003 MHz`, not stock clocks).
- **Engine & drafter:** TensorFold `251bf834c` (`qwen4-fitq`). **Transparency note:** this GB10 serve gate used `DFlash2-FITQ-6.00bpw` `d93c0dcd`, while the RTX PRO 6000 serve gate above used the HF-pinned `47406efe` drafter.
- **Load & graph integrity:** **`10/10` clean loads**, **`0` CUDA graph capture failures**.
- **Exact greedy parity (`DF2 == plain`):** **`640/640` tokens**, **`0` mismatches**.

### 4.1 Quick ABBA Speed vs Prior `33846eb9` (Identical TensorFold `251bf834c`)

| Mode / `c` | Metric | Delta (`547bafe7` vs `33846eb9`) |
|---|---|---|
| Plain `c=1` | Stream decode | `+0.68%` (`50.75 -> 51.10` tok/s) |
| Plain `c=8` | E2E aggregate | `-0.44%` |
| DFlash2 `c=1` | Per-workload stream (`prose` / `code` / `conv` / `structured`) | `+13.88%` / `+8.40%` / `+1.38%` / `-15.85%` (`+0.50%` mean stream / `+0.73%` E2E) |
| DFlash2 `c=8` | Per-workload stream (`prose` / `code` / `conv` / `structured`) | `+4.59%` / `+5.83%` / `+32.87%` / `-5.04%` (`+8.42%` mean stream / `+1.01%` E2E) |
