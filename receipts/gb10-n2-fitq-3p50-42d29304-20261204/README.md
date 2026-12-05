# Internal run: Qwen4-35B-A3B FITQ 3.50 bpw (fitq 42d29304, quantizer settings kept private, r4096): convert, admit, KL and TensorFold serve gate on DGX Spark #6

**Collaborators:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`), equal co-authors.
**Date:** 2026-12-04 → 2026-12-05. **Host:** DGX Spark #6 (NVIDIA GB10, `sm_121`, 121 GiB unified), lease epoch 7.
**Queue card:** `tensorfold-fitq/001-fitq-3p5-24gb-42d29304-convert-kl-serve` (fills the missing 3.50 bpw tier between 3.00 / 16 GB and 4.00 / 24 GB).

## Verdict: PASS (convert, admit, quality, parity, serve) — KEEP as the 24 GB-card 3.50 bpw tier

| Gate | Result |
|---|---|
| Convert | quantizer settings kept private, fitq `42d293043cda` + control patch `0001-qwen4-sm121-42d29304` (diff sha256 `fb9037ae…c5f5c1`), wall 32,824 s (9.1 h), rc 0, memguard 0 triggers (min MemAvailable 73.2 GiB, peak RSS 66.9 GiB) |
| Pack integrity | `model.fitq` 37,932,645,504 B (37.93 GB), sha256 `b82032efdfbb195ee48647ccc03bdf4b3c00f684dea5819f9f9fe09b99805aba` (`fitq verify --write-sha256` PASS, `sha256sum` re-check identical); weights sha256 `a944210c315f319dabe068d7b6d80094049fdb3068baeb55ed62b91841467df0` |
| Contents | 33,166 tensors; trellis codes t3 12,580 / t3p5 3,388 / t4 3,714 / t5 842 / t6 573; lm_head plain 8-bit (LDLQ); embedding int8row; MTP 541 tensors kept; vision 333 tensors int8 |
| quantizer settings kept private| quantizer settings kept private, `n_over_4096=0` |
| `tf-fitq-admit --card-cap 24` | **ADMITTED: 212 groups, 0 refused, 0 skipped**, card-resident **15.12 GiB** (16,236,008,376 B) of 24.00 GiB |
| `fitq eval` vs local BF16 (6-domain default, 32 × 2048, A8, 65,504 tok) | **KL 0.051858 nats/tok** (p95 0.2146, p99 0.7076, max 8.54), **top-1 92.76 %**, top-5 99.58 %, HC flips 0.1325 % (44 / 33,216), PPL 3.799 vs 3.809 |
| Greedy parity, plain (6 prompts × 128 tok) | repeat 6/6, solo == c=6 concurrent 6/6, 0 empty/bad |
| Greedy parity, DFlash2 | repeat 6/6, concurrent 6/6, **== plain 6/6** |
| memguard 2.5 GiB / 4 s / 1.0 GiB | 0 triggers in every run |

KL by domain: chat 0.0455, code 0.0339, math 0.0340, **multilingual 0.1430 (top-1 83.6 %)**, structured 0.0420, tools 0.0176.

**Versus neighbouring tiers (same eval):** 4.00 bpw r4096 (internal run) KL 0.03695 / top-1 93.97 %; 5.00 bpw (internal run) KL 0.03065 / 94.37 %. The 3.50 tier costs +40 % KL and −1.2 pp top-1 against 4.00 for 2.1 GB less on disk and about 1.4 GiB less card-resident. Multilingual is the weak domain (KL 3× the other domains), as in every lower tier; that should be stated on the recipe card.

## Decode / concurrency (`speed_receipt.py --profile iterate`, 8K calibrated prompts, greedy, 200 output tokens, 2 reps, no prompt cache)

Engine: TensorFold `e8d655b38` (`tensorfold-native` sha256 `a7644bd6…`, same build as internal runs / #131). Server: `--context 16384 --parallel 8 --prompt-cache-gib 0 --no-thinking`. Model 16.69 GiB on device (plain), 17.41 GiB with the DFlash2 drafter. Per owner policy there was no prefill sweep; TTFT is listed only as context.

| Arm | c=1 decode tok/s (code / struct) | c=8 agg decode tok/s (code / struct) | c=1 TTFT | c=8 TTFT |
|---|---|---|---|---|
| Plain | **56.98 / 56.73** | 60.21 / 60.03 | 2.87 s | 19.1 s |
| DFlash2 (RadixArk BF16 drafter) | **77.67 / 66.38** | 59.86 / 58.84 | 2.89 s | 19.5 s |
| DFlash2 vs plain | +36 % / +17 % | −0.6 % / −2.0 % | | |

DFlash2 averaged 1.724 tok/round over the 36 8K requests (accepted/proposed 2992/6039 = 0.495).

**c=1 versus the 4.00 bpw tier (internal run, DGX Spark #2):** plain 56.9 vs 53.7 tok/s (+6 %, fewer active weight bytes); DFlash2 code 77.7 vs 76.5, structured 66.4 vs 62.7.

The c=8 iterate cells (200 tokens) are dominated by the other streams' 8K prefills inside the decode window (internal run saw the same), so they are not comparable with the 400-token c=8 headline numbers of internal runs. The recipe guidance is unchanged: DFlash2 for 1–4 streams, drafts off at 8 streams.

## Notes / deviations

- The previous worker's Claude CLI hit SIGABRT mid-run; the conversion job (`gpu_run.py` job `convert-3p50`) was never interrupted and was re-attached with `gpu_run.py wait --max-wait 480`. Stall detection was disabled on re-attach (`--stall-seconds 0`) because the sensitivity stage is CPU-bound with no log growth for long stretches.
- Stage timing: ingest 0.1 min, sensitivity ~2 h 37 min (`causal_conv1d` PyTorch fallback), hout ~35 min, convert/pack 5.9 h (rounding 7,341 card-s, packing 12,994 card-s), verify < 1 min.
- Experts with < 256 calibration tokens got the shrinkage fallback in several layers (2–4 of 256 per layer; min 13 tokens, none at zero); see `logs/convert.log`.
- The serve folder is the verified pack plus the upstream `tokenizer-compat/tokenizer.json` and `chat_template.jinja` (copied in by `serve_bench.sh`); add both to the pack folder before publishing this tier.
- All GPU jobs ran through `tools/gpu_run.py run|wait --lease-epoch 7 --max-wait 480`, every heavy process under `memguard.sh 2.5 / 4 s / 1.0` (`scripts/guarded.sh`).

## Files

- `logs/`: convert log + summary, verify/admit logs, `meta_audit.json`, sha checks, KL report and JSON, parity JSONs, speed receipts, server startup lines and full server logs, DFlash2 round stats, memguard and summary records, `binaries.sha256`, `fitq_head.txt`, `fitq_patch_diff.sha256`, `out/config.json` and `out/model.fitq.sha256`.
- `scripts/`: `convert.sh`, `gates.sh`, `kl_eval.sh`, `serve_bench.sh`, `serve.sh`, `parity.py`, `roundstats.py`, `guarded.sh`, `env.sh`.
