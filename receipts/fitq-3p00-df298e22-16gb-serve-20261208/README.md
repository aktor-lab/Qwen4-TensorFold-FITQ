# FITQ 3.00 bpw (`df298e22`, `r4096`) — Verification, 6-Domain Eval & RTX 5060 Ti 16 GB Serve Receipt

**Equal collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**Verdict: `PASS` (text-only 16 GB serving)** — `fitq verify --write-sha256` PASS across all `33,166` tensors, full 6-domain held-out `fitq eval` recorded, and RTX 5060 Ti 16 GB (`sm_120`, stock clocks) text serving verified at `8K` (`92.51` / `90.56 tok/s`) and `16K` context on TensorFold `376c1fd8d`. Vision (`--vision`) is engine-blocked on TensorFold `376c1fd8d` (see Section 4).

## 1. Provenance & Verification

| Field | Value |
|---|---|
| Hugging Face repo | [`aktor-lab/Qwen4-35B-A3B-FITQ-3.00bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-3.00bpw) |
| File | `model.fitq` |
| File size | `35,815,336,640` B (`35.82 GB`) |
| `model.fitq` SHA-256 | `df298e22776cac6b178872786564c80300b58b57398c94fdc6f43a6e0cf7fe62` |
| `weights_sha256` | `ad07130bfd367d20646af05d5cfd60818d92c66aa282ae54a32dce8c410638fe` |
| Pack structure | `r4096` (Hadamard input block ≤ 4,096): `83` hyper-connection read-out tensors capped from `8,192` to `4,096` (`0` tensors `> 4,096`) |
| Weight layout | `13.145 GiB` card-resident text GPU weights + `20.8 GB` (`20,800,471,040` B) host-backed `int8row` PLE + `int8` vision weights embedded |
| Companion files | `config.json`, `tokenizer.json`, `chat_template.jinja`, `tokenizer_config.json`, `tiktoken.model`, `generation_config.json` |
| `fitq verify --write-sha256` | **PASS** across all `33,166` tensors (`33,166` payload hashes verified, `194,287,600` FP16 scales finite, `0` errors) |
| Engine | [`aktor-lab/TensorFold`](https://github.com/aktor-lab/TensorFold/commit/376c1fd8d36224edcb0d0465d6f608fb21c42d81) `qwen4-fitq` @ `376c1fd8d36224edcb0d0465d6f608fb21c42d81` (`zig 0.17.0` + CUDA `13.1`, `-Dsm=120`) |

## 2. Full 6-Domain `fitq eval` vs BF16

Held-out 6-domain `fitq eval` (`32 rows x 2,048 tok = 65,504` predictions, `A8` activation route, BF16 reference execution):

### 2.1 Overall Metrics

| Metric | Capped `df298e22` (`r4096`) |
|---|---:|
| Forward KL (mean, nats/tok) | **`0.092133`** |
| Forward KL p95 / p99 | `0.3898` / `1.2335` |
| Row KL median / worst | `0.072905` / `0.313609` |
| Top-1 agreement | **`90.04%`** |
| Top-5 agreement | **`99.19%`** |
| High-confidence flips (`p >= 0.90`) | **`86`** (`0.2589%`) |
| Perplexity (FITQ vs BF16) | **`3.801`** vs **`3.810`** (`-0.23%`) |

### 2.2 Per-Domain Breakdown

| Domain | Tokens | Forward KL (mean) | Top-1 | HC flips (`p >= 0.90`) | dPPL |
|---|---:|---:|---:|---:|---:|
| `chat` | `12,282` | `0.090512` | `88.75%` | `0.331%` (`16`) | `+0.63%` |
| `code` | `12,282` | `0.052636` | `94.64%` | `0.200%` (`16`) | `-0.09%` |
| `math` | `10,235` | `0.054154` | `93.51%` | `0.176%` (`11`) | `+0.18%` |
| `multilingual` (weakest domain) | `10,235` | `0.248597` | `78.04%` | `0.986%` (`27`) | `-3.39%` |
| `structured` | `10,235` | `0.079606` | `89.32%` | `0.141%` (`6`) | `+0.69%` |
| `tools` | `10,235` | `0.035516` | `95.33%` | `0.140%` (`10`) | `+0.43%` |

## 3. RTX 5060 Ti 16 GB (`sm_120`, Stock Clocks) Serve Check on TensorFold `376c1fd8d`

### 3.1 Verified 8K Launch & Residency

```bash
TF_FLASHNEXT_CHUNK=256 tensorfold serve <model_dir> \
  --backend cuda --context 8192 --parallel 1 \
  --no-thinking --prompt-cache-gib 0 --no-update-check --no-drafts
```

- **Loaded VRAM:** `14,578 / 16,311 MiB` (`1,273 MiB` free) under the default `1.0 GiB` memory reserve.
- **Warm startup:** `19.8 s` (`20.04 s` client-observed to `/v1/models` HTTP 200).
- **Host-backed PLE:** `20.8 GB` (`20,800,471,040` B) `int8row` n-gram table mapped onto the device in `463 ms`.

### 3.2 Text Generation Checks (`temperature=0`, `max_tokens=128`, `--no-thinking --no-drafts`)

| Test | Prompt Tokens | Completion Tokens | HTTP | Client TTFT (s) | Client Decode (tok/s) | Server Decode (tok/s) | Coherent |
|---|---:|---:|---:|---:|---:|---:|---|
| Short greedy | `44` | `107` | `200` | `0.0561` | **`92.51`** | `92.6` | PASS |
| 6.5K greedy | `6,508` | `80` | `200` | `1.7733` | **`90.56`** | `90.6` | PASS |

### 3.3 Context Ceiling Sweep (`--parallel 1 --no-drafts`, default `1.0 GiB` reserve)

| `--context` | `TF_FLASHNEXT_CHUNK` | Ready | Startup (s) | Loaded VRAM (`used / total`) | Result |
|---:|---:|---|---:|---|---|
| `8192` | default / `512` | No | `21.54` | refused (`prompt pass scratch > card free`) | — |
| `8192` | `256` | **Yes** | `20.04` | `14,578 / 16,311 MiB` (`1,273 MiB` free) | **PASS** (short + 6.5K greedy) |
| `16384` | `256` | No | `21.54` | refused | — |
| `16384` | `128` | **Yes** | `21.53` | `14,484 / 16,311 MiB` (`1,367 MiB` free) | **PASS** (HTTP 200) |
| `32768` | `256` / `128` | No | `22.53` | refused | — |

`32K` context and `parallel=4/8` do not fit on 16 GB under the default `1.0 GiB` reserve.

## 4. Mandatory Public Disclosures

1. **Exact provenance:** `model.fitq` SHA-256 `df298e22776cac6b178872786564c80300b58b57398c94fdc6f43a6e0cf7fe62` (`35.82 GB` / `35,815,336,640` B), `weights_sha256` `ad07130bfd367d20646af05d5cfd60818d92c66aa282ae54a32dce8c410638fe`, `r4096` (every Hadamard input block ≤ 4,096), `13.15 GiB` (`13.145 GiB`) card-resident text trunk + `20.8 GB` host-backed `int8row` PLE.
2. **Evaluation scope & low-bit tier:** `fitq eval` measures language transformer weights and excludes `int8row` PLE table quantization error and `int8` vision encoder error. `3.00 bpw` is a low-bit 16 GB budget tier below `3.50` / `4.00 bpw`.
3. **Verified 16 GB serving envelope (TensorFold `376c1fd8d`):** verified at `--context 8192 --parallel 1 --no-drafts` with `TF_FLASHNEXT_CHUNK=256`, and up to `16K` context (`--context 16384 --parallel 1 --no-drafts`) with `TF_FLASHNEXT_CHUNK=128`. `parallel=4/8` and `32K` do not fit; `MTP` / speculative drafts are off.
4. **Vision caveat (engine-side, not pack):** although `int8` vision weights are embedded in the pack, `--vision` is currently engine-blocked and untested live on TensorFold `376c1fd8d` (`BadVisionWidth` due to hardcoded `2560` vs Qwen4-35B-A3B's `2048` + missing FITQ vision weight loader) until a follow-up TensorFold vision-loader PR lands. Serve **text-only** today (`image`/`video`/`audio` parts are rejected with HTTP 400).
