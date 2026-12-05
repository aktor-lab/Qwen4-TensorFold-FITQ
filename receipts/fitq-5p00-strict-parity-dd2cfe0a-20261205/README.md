# FITQ 5.00 bpw: strict 400-ID greedy parity and per-workload speed on DGX Spark (TensorFold `dd2cfe0a`)

**Collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`), equal co-authors.
**Date:** 2026-12-05. **Card:** NVIDIA DGX Spark GB10 (`sm_121`, 121 GiB unified), run with a 2,200 MHz GPU clock limit.

## Verdict: PASS. Every 400-token greedy stream matches the plain reference exactly

| Item | Value |
|---|---|
| Target | `model.fitq` 44,169,242,560 B, sha256 `33846eb957e7fec42d1242d90aa21d52ad71048823ff7cb5db580c3732b052b9` (hashed again at load), the file published as `aktor-lab/Qwen4-35B-A3B-FITQ-5.00bpw` |
| Drafter | FITQ-6.00 DFlash2 `drafter.fitq` 455,691,840 B, sha256 `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2` (`aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw`), `config.json` `62812584…` |
| Engine | TensorFold `dd2cfe0adf2ac88ab8be72b4635506692e00254e`, `sm_121`, `tensorfold-native` sha256 `b7919e54876f50305e60a854b32a85e0e54edb849309524da7e8b52cd7b31e64` |
| Server | `--context 16384 --parallel 8 --no-thinking --prompt-cache-gib 0`, greedy, FP8 KV. `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS` unset, so DFlash2 drafts at c=8 too |
| Clocks | GPU clock limit 2,200 MHz set on this box (`nvidia-smi -lgc 300,2200`). The application clock reads the default 2,418 MHz; SM ran at 2,171–2,184 MHz under load in every arm ([`speed/abba-*.clocks`](speed/)) |
| Memory guard | 2.5 GiB soft / 4 s / 1.0 GiB hard: 0 triggers. Lowest MemAvailable 66.7 GiB, peak server RSS 21.4 GiB |

Digests: [`load/load-digests.txt`](load/load-digests.txt) · environment: [`load/run-environment.txt`](load/run-environment.txt).

The pinned engine `76055ac6` is `dd2cfe0a` plus a loader-only change (a pack may omit `fitq_stats.json`) with no CUDA changes; it gave greedy token IDs identical to `dd2cfe0a` in [receipt](../fitq-optional-stats-gb10-n2-20261205/README.md). This run itself used `dd2cfe0a`.

## Strict greedy parity

Cold arms in order A1 plain (`--drafter off`) → B1 DFlash2 → B2 DFlash2 → A2 plain. Every request has exactly 8,192 input IDs and 400 greedy output IDs; workloads code, prose and structured, 2 reps each, at c=1, 4 and 8, with a distinct nonce per stream (78 streams per arm). Integer output IDs are compared stream by stream against A1.

| Comparison | Streams equal | Output IDs |
|---|---:|---:|
| B1 DFlash2 vs A1 plain | 78/78 | 31,200 |
| B2 DFlash2 vs A1 plain | 78/78 | 31,200 |
| A2 plain vs A1 plain | 78/78 | 31,200 |
| **All arms vs A1** | **234/234** | **93,600** |
| 128-ID panel, DFlash2 vs plain (8 short + 8 × 8,192-ID prompts at c=1/4/8) | 48/48 | 6,144 |
| 128-ID panel, c=4 and c=8 vs solo c=1, within each server | 0 mismatches | |

Every DFlash2 request in the 128-ID panel had rejected drafts, so the verify path was exercised. Raw IDs: [`speed/abba-a1.json`](speed/abba-a1.json), [`abba-b1.json`](speed/abba-b1.json), [`abba-b2.json`](speed/abba-b2.json), [`abba-a2.json`](speed/abba-a2.json); panel: [`parity/`](parity/).

## Speed per workload (aggregate decode tok/s, median of 4 samples per cell)

Aggregate continuation tok/s from the first output of any stream to the last. Plain is the median over A1 and A2, DFlash2 over B1 and B2, 2 reps each. Conversation (multi-turn chat) was not measured.

| Streams | Workload | Plain | DFlash2 (FITQ-6 drafter) | DFlash2 vs plain |
|---:|---|---:|---:|---:|
| 1 | code | 52.13 | 90.84 | +74.3 % |
| 1 | prose | 52.11 | 57.76 | +10.9 % |
| 1 | structured | 52.18 | 71.14 | +36.3 % |
| 4 | code | 85.61 | 101.20 | +18.2 % |
| 4 | prose | 87.25 | 88.72 | +1.7 % |
| 4 | structured | 85.88 | 92.10 | +7.2 % |
| 8 | code | 100.20 | 111.72 | +11.5 % |
| 8 | prose | 101.68 | 98.50 | −3.1 % |
| 8 | structured | 99.46 | 100.84 | +1.4 % |

A1 → A2 drift: −0.36 % / +0.39 % / +0.16 % at c=1/4/8. DFlash2 at c=1 averaged 1.96 tokens per round (46.6 % draft acceptance). Full numbers: [`speed/abba-summary.json`](speed/abba-summary.json); SM clock traces: `speed/abba-*.clocks`.

At c=8 prose DFlash2 is slower than plain, which is why the serving recipe sets `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=8` (plain decode at 8 or more active streams).

## Method

The harness is the matched cold ABBA harness of [receipt](../gb10-n1-fitq-5p00-morrowmake-df2-6bpw-ab-20261204/README.md) (same prompts, nonces, cells, reps and bootstrap), with arm A changed from the BF16 drafter to plain decode, and mismatches counted instead of aborting the run. The serve folder is the pack unchanged plus `tokenizer.json` (`acfb8b5f…`), `chat_template.jinja` (`33d8fe1c…`) and `config.json` (`14f1a743…`).

## Files

- `load/`: digests, sizes, GPU/driver/clock environment and the streaming probe on an 8,192-ID prompt (active drafts).
- `parity/`: 128-ID panel JSONs for plain and DFlash2 and `parity-summary.json`.
- `speed/`: A1/B1/B2/A2 JSONs with every integer output ID, `abba-summary.json` and SM clock traces.
