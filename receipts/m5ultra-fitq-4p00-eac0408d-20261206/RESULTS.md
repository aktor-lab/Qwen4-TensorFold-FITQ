# FITQ 4.00 on Apple Silicon (Metal): M5 Ultra 256 GB

Credits: **Lasse (`Maxrio9` / @lasse_ai)** and **Niklas Lenz (`Nipale-ai` / @niklaslenz_ai)**, equal co-authors.

## Setup

| Field | Value |
|---|---|
| Hardware | Apple M5 Ultra, 256 GB unified memory |
| macOS | 27.0.1 (build 26A434) |
| Engine | [`aktor-lab/TensorFold`](https://github.com/aktor-lab/TensorFold) branch `qwen4-fitq`, commit `eac0408defaeeb0fa8db788922dc80bc5e436e23` (Metal build from a fresh clone; the CUDA rows in the main README use the pinned engine in `ENGINE_PIN.json`) |
| Binary SHA-256 | `01de2245f04f926dae7d4fb5f9ac950983ea6fe28d3a9e956b0ddab223fcc572` (the same binary for the drafts-off and drafts-on runs) |
| Pack | `aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw`, `model.fitq` SHA-256 `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a` |
| Drafter (drafts on) | `aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw`, `drafter.fitq` SHA-256 `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2`, loaded in bf16: the released DFlash2 drafter used with 4.00 |

## Build and serve

- Build, from a fresh clone at `eac0408d`: `zig build native` (default fast mode, no `-Dcpu` flag), Zig 0.17.0. Binary: `zig-out/native/bin/tensorfold-native`.
- Drafts off: `serve <pack folder> --host 127.0.0.1 --port 8090 --context 1048576 --parallel 1 --no-drafts --no-update-check`
- Drafts on: `serve <pack folder> --host 127.0.0.1 --port 8090 --context 1048576 --parallel 1 --drafter <DFlash2 FITQ drafter folder> --drafter-bits 0 --no-update-check`
- The speed runs used `--context 1048576` (the model maximum). The README's launch lines use `--context 132096`; either value works on a 256 GB Mac.
- `--drafter-bits 0` loads the drafter in bf16, as measured; the Metal default of 4 re-quantizes it.
- No backend flag and no `TF_` environment variables.
- There is no thinking server flag: thinking was switched off per request with `chat_template_kwargs.enable_thinking=false`.

## Method

- Decode tok/s, one request at a time, thinking off.
- 512 output tokens per run; every run reached 512.
- 1 warm-up plus 2 measured runs per cell, median reported.
- Code prompt 1,269 tokens; prose prompt 1,364 tokens.
- No prompt cache: 0 cached tokens on every request.
- Reported per workload only; there is no combined number.

## Decode (tok/s, one request)

| Mode | Code | Prose |
|---|---:|---:|
| Drafts off | 61.89 | 61.85 |
| Drafts on (DFlash2) | 86.75 | 90.24 |

## Quality (FITQ 4.00)

| Suite | Score | ± |
|---|---:|---:|
| MMLU-Pro | 63.0 | 4.71 |
| GPQA | 42.42 | 6.82 |
| IFEval | 79.0 | 5.62 |

2 answers were cut off.

Method: MMLU-Pro 400 questions, GPQA Diamond 198 (public mirror), IFEval 200, thinking off, seed 42, answer limit 1024 tokens for MMLU-Pro and GPQA, 4096 for IFEval; a cut-off answer counts as wrong, and both cut-offs are in GPQA.

## Note

Stock MLX runs this model faster on the same Mac; this receipt shows the same recipe running on every hardware class.
