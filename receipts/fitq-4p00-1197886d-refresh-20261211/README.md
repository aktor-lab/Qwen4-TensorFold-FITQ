# FITQ v1.0.3 4.00 bpw (`1197886d`) Dual-Arch Qualification & Refresh

- **Equal collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)
- **Date:** 2026-12-11
- **Target Repo:** [`aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw)
- **Live HF Commit SHA:** [`7502ea330f95789de30b4687686c8f852d0ca0fe`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw/commit/7502ea330f95789de30b4687686c8f852d0ca0fe)
- **Engine Commit:** `aktor-lab/TensorFold` `qwen4-fitq` @ `1b61bf0dae8deea58670991c32c2a4b65a233d6f`
- **Verdict:** **PASS** — Gate 2 companion audit (`13/13` exact SHA-256), `tf-fitq-admit` (`212/212` admitted, `17.01 GiB` GPU residency), Gate 1 dual-arch `sm_120` + `sm_121` live serve (`4/4` exact greedy parity `KL=0.0`, `--vision` HTTP 200 byte-identical across plain/DFlash2 and across both architectures), and live HF LFS verification (`39,960,516,608` B, `-44.94 MB` vs `4067a980`, SHA-256 `1197886db8cc168643509cd2ab92762ff9b76936d09a872a943ed1a69244b796`) all passed.

---

## 1. Artifact & Binary Identity

| Asset | Details | Bytes | SHA-256 |
|---|---|---:|---|
| Active pack (`model.fitq`) | FITQ v1.0.3 4.00 bpw (`-44.94 MB` vs prior `4067a980`) | `39,960,516,608` | `1197886db8cc168643509cd2ab92762ff9b76936d09a872a943ed1a69244b796` |
| Active `weights_sha256` | Header `meta.weights_sha256` | — | `c051d7cb1415aaeb8a18b9ea4db37bd592dc3d7d13df3971385a6db135d4499f` |
| Prior baseline (`model.fitq`) | FITQ 4.00 bpw (`4067a980`) | `40,005,459,712` | `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a` |
| Pinned DFlash2 drafter (`drafter.fitq`) | `Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw` | `455,691,840` | `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2` |
| `tensorfold-native` (`sm_120a`, `x86_64_v3`) | `zig 0.17.0` + `nvcc`, `-Dtarget=x86_64-linux-gnu.2.39 -Dfixed-cpu=true -Dcpu=x86_64_v3 -Doptimize=fast -Dsm=120` | `189,561,928` | `388d273ada7a0dfb98b7a4960a1e94ab7264eaa74c9ea326ff61c67d40728c52` |
| `tensorfold-native` (`sm_121a`, `aarch64`) | `zig 0.17.0` + `nvcc`, `-Dsm=121 -Doptimize=fast` | `188,648,392` | `d5ce1903dce63a685d222187cd7158e66d1f086320ddeb4818ef696c2abf0ee9` |

---

## 2. Gate 2 — `meta.source_files` Companion Audit & `tf-fitq-admit`

- **`model.fitq.sha256`:** Verified exact content `1197886db8cc168643509cd2ab92762ff9b76936d09a872a943ed1a69244b796  model.fitq`.
- **`meta.source_files` (13/13 PASS):** Every file listed in `model.fitq` header `meta.source_files` (`LICENSE`, `config.json`, `encoding_qwen4.py`, `fitq_stats.json`, `generation_config.json`, `preprocessor_config.json`, `processing_qwen4.py`, `processor_config.json`, `qwen4_detector.py`, `tiktoken.model`, `tokenization_qwen4.py`, `tokenizer_config.json`, `video_preprocessor_config.json`) exists in the pack directory with exact matching SHA-256.
- **`tf-fitq-admit`:** `33,166` records; card-resident `17.01 GiB` (`18,261,857,208` B) under `96.00 GiB` cap; **ADMITTED: 212 groups admitted, 0 refused, 0 skipped**.

---

## 3. Quality Evaluation Summary (vs Prior `4067a980` and NVFP4 `85d2c8607e`)

- **84-doc Gate-1 KL (`202,089` tokens, 2,000 bootstrap resamples):**
  - Pooled KL: `0.023415 -> 0.021874` (**`-6.58%`**, delta `-0.001541`, CI95 `[-0.002270, -0.000886]`, Wilcoxon `p = 2.79e-5`)
  - Top-1 agreement: `95.23% -> 95.33%`; high-confidence flips (`HC flips`): `67 -> 63`
  - Macro KL: `0.020927 -> 0.019706` (**`-5.83%`**, CI95 `[-10.24%, -1.44%]`)
  - Reverse KL pooled: `0.023467 -> 0.022061` (**`-5.99%`**, `p = 2.53e-4`, `59/84` docs improved)
- **Paired 96-Conversation Evaluation (34,884 rows, shared BF16 reference):**
  - vs prior `4067a980`: pooled KLD **`-10.00%`** (`-0.006301`, CI95 `[-0.008999, -0.003328]`), top-1 `+0.209%`, NLL `-0.005050` (`prose` `-15.50%`, `code` `-17.73%`, `conv` `-3.99%`, `structured` `+2.82%`).
  - vs NVFP4 (`85d2c8607e`): pooled KLD **`-35.50%`** (`-0.031202`, CI95 `[-0.036298, -0.026476]`), top-1 `+1.436%`, NLL `-0.029297`.

---

## 4. Gate 1 — Dual-Arch Live Serve Qualification (`1b61bf0da`, `TF_DFLASH2_SUFFIX=1` ON)

### Hardware & Clock / Power Disclosure

| Arch | GPU | Driver | Power Cap | Max Graphics Clock | Max Memory Clock |
|---|---|---|---|---|---|
| `sm_120` | NVIDIA RTX PRO 4500 Blackwell (32,623 MiB GDDR7) | `620.85.02` | `200.00 W` (stock) | `3,090 MHz` | `14,001 MHz` |
| `sm_121` | NVIDIA GB10 DGX Spark (121 GiB unified) | `595.99.02` | `[N/A]` (stock/default) | `3,003 MHz` (unthrottled) | `[N/A]` |

> **Clock disclosure:** The `sm_121` DGX Spark GB10 qualification below ran at `3,003 MHz` unthrottled (earlier GB10 flagship speed receipts used a `2,200 MHz` GPU clock cap, `nvidia-smi -lgc`, `stock: false`).

### Launch Commands

```bash
# Plain (no drafts)
tensorfold-native serve --host 127.0.0.1 --port 18985 --context 16384 --no-thinking --vision --no-drafts <pack_dir>

# DFlash2 + Hybrid Suffix Drafting
TF_DFLASH2_SUFFIX=1 tensorfold-native serve --host 127.0.0.1 --port 18985 --context 16384 --no-thinking --vision --drafter <drafter_dir> <pack_dir>
```

### Exact Greedy Parity (`T=0.0`, `seed=42`, `KL=0.0`) & `--vision` HTTP 200 Smoke

All 4 text workloads (`max_tokens=128`) and the `--vision` 32x32 PNG smoke check (`max_tokens=64`, response `"A red square."`) were **100% byte-identical** between plain and DFlash2+suffix on BOTH `sm_120` and `sm_121`, and **bit-for-bit identical across `sm_120` and `sm_121`**:

| Workload | Plain `token_sha256` (prefix) | DFlash2+Suffix `token_sha256` | `sm_120` Parity | `sm_121` Parity |
|---|---|---|---|---|
| `prose` | `1adb0219efbd` | `1adb0219efbd` | **EXACT** | **EXACT** |
| `code` | `817aee32c165` | `817aee32c165` | **EXACT** | **EXACT** |
| `conv` | `b87d91a683a0` | `b87d91a683a0` | **EXACT** | **EXACT** |
| `structured` | `f80e9fb96799` | `f80e9fb96799` | **EXACT** | **EXACT** |
| `--vision` (HTTP 200) | `a73e75a1a8b0` | `a73e75a1a8b0` | **HTTP 200 / EXACT** | **HTTP 200 / EXACT** |

### Paired 1-Prompt-Per-Workload Decode & Drafter Acceptance vs Prior `4067a980` (`TF_DFLASH2_SUFFIX=1` ON, `max_tokens=256`, median of 2 warmed reps)

Plain decode is flat between `1197886d` and `4067a980`; single-prompt speculative throughput deltas reflect greedy completion trajectory / drafter acceptance differences between the two quants.

#### `sm_120` (RTX PRO 4500 32 GB, stock `200.00 W` / `3,090 MHz`)

| Workload | Cand `1197886d` tok/s | Base `4067a980` tok/s | Delta | Cand TTFT (ms) | Cand Acc / tok/rnd | Base Acc / tok/rnd |
|---|---:|---:|---:|---:|---|---|
| `prose` | `389.45` | `352.33` | `+10.54%` | `18.22` | `0.4022` / `3.459` | `0.3715` / `3.160` |
| `code` | `437.33` | `518.85` | `-15.71%` | `17.99` | `0.4660` / `4.063` | `0.5821` / `4.830` |
| `conv` | `228.09` | `249.06` | `-8.42%` | `17.42` | `0.1837` / `1.954` | `0.2279` / `2.116` |
| `structured` | `335.87` | `378.89` | `-11.35%` | `17.97` | `0.3700` / `2.943` | `0.3943` / `3.368` |

*(Plain decode on `sm_120`: `157.26`–`158.50` tok/s across all 4 workloads.)*

#### `sm_121` (DGX Spark GB10, `3,003 MHz` unthrottled)

| Workload | Cand `1197886d` tok/s | Base `4067a980` tok/s | Delta | Cand TTFT (ms) | Cand Acc / tok/rnd | Base Acc / tok/rnd |
|---|---:|---:|---:|---:|---|---|
| `prose` | `128.03` | `129.19` | `-0.90%` | `32.25` | `0.4022` / `3.459` | `0.3715` / `3.160` |
| `code` | `159.86` | `197.38` | `-19.01%` | `29.60` | `0.4660` / `4.063` | `0.5821` / `4.830` |
| `conv` | `90.76` | `94.08` | `-3.53%` | `27.57` | `0.1837` / `1.954` | `0.2279` / `2.116` |
| `structured` | `132.91` | `144.01` | `-7.71%` | `26.86` | `0.3700` / `2.943` | `0.3956` / `3.413` |

*(Plain decode on `sm_121`: `59.55`–`68.31` tok/s across all 4 workloads.)*

---

## 5. Atomic Hugging Face Upload Verification

- **Repo:** `aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw`
- **Commit SHA:** `7502ea330f95789de30b4687686c8f852d0ca0fe`
- **Uploaded in one atomic commit:** `model.fitq`, `model.fitq.sha256`, and all 13 `meta.source_files` companion files plus `chat_template.jinja` and `tokenizer.json`.
- **Post-upload HF API LFS check:** `size = 39960516608`, `sha256 = 1197886db8cc168643509cd2ab92762ff9b76936d09a872a943ed1a69244b796` (**PASS**).
