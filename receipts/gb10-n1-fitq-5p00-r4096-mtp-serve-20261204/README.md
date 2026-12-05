# Internal run: Qwen4-35B-A3B FITQ 5.00 bpw r4096 + packed4 MTP: admit, KL and TensorFold serve gate on DGX Spark #5

**Collaborators:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`), equal co-authors.
**Date:** 2026-12-04. **Host:** DGX Spark #5 (NVIDIA GB10, `sm_121`, 121 GiB unified), lease epoch 3.
**Queue card:** `tensorfold-fitq/003-fitq-inflight-tiers-admit-and-serve-gate` (5.00 bpw tier; follow-up to internal run).

## Verdict: PASS (admit, quality, parity, serve)

| Gate | Result |
|---|---|
| Pack integrity | `model.fitq` 44,169,242,560 B, sha256 `33846eb957e7fec42d1242d90aa21d52ad71048823ff7cb5db580c3732b052b9` (`sha256sum -c` OK) |
| quantizer settings kept private| quantizer settings kept private, quantizer settings kept private, lm_head `plain8`, MTP 528 `packed` t4 + 13 exact |
| `tf-fitq-admit --card-cap 32` | **ADMITTED: 212 groups, 0 refused, 0 skipped**, card-resident 21.35 GiB (22,921,234,872 B) of 32.00 GiB |
| `fitq eval` vs local BF16 (6-domain default, 65,504 tok) | **KL 0.030647 nats/tok** (p95 0.1248, p99 0.4144), **top-1 94.37%**, top-5 99.80%, HC flips 0.039%, PPL 3.804 vs 3.812 |
| Greedy parity, plain (6 prompts × 128 tok) | repeat 6/6, solo == c=6 concurrent 6/6, 0 empty/bad |
| Greedy parity, DFlash2 | repeat 6/6, concurrent 6/6, **== plain 6/6** |
| memguard 2.5 GiB / 4 s / 1.0 GiB | 0 triggers in every run (min MemAvailable 63.7 GiB under serving, 99.3 GiB under KL) |

The KL eval by domain was chat 0.0274, code 0.0218, math 0.0218, multilingual 0.0819, structured 0.0222 and tools 0.0113. Compared with the 4.00 bpw r4096 tier (internal run: KL 0.03702, top-1 93.98%), 5.00 bpw cuts mean KL by about 17% and adds 0.4 pp top-1.

## Decode / concurrency (8K calibrated prompt, greedy, 400 output tokens, 2 reps, no prompt cache)

Engine: TensorFold `e8d655b3858df49e6c7b95984b8ced2f38b207be` (`tensorfold-native` sha256 `a7644bd6…`, the same internal run build). Server: `--context 16384 --parallel 8 --prompt-cache-gib 0 --no-thinking`. Per owner policy there was no prefill sweep; TTFT is listed only as context.

| Arm | c=1 stream tok/s (code / prose / struct) | c=8 agg tok/s (code / prose / struct) | c=8 TTFT |
|---|---|---|---|
| Plain | **51.5 / 51.4 / 51.2** | **91.8 / 90.8 / 91.2** | 16.8 s |
| DFlash2 (RadixArk BF16 drafter) | **75.3 / 57.9 / 66.2** | **95.6 / 90.0 / 88.8** | 17.2 s |
| DFlash2 vs plain | +46% / +13% / +29% | +4.1% / −0.9% / −2.6% | |

DFlash2 averaged 1.86 tok/round over the 8K requests. At c=8 DFlash2 still regresses prose and structured, the same pattern as internal run (the `plain_streams=12` default). The P0 guard (`TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=8`) applies to this tier too.

**Versus the 4.00 bpw tier (internal run, DGX Spark #2, 3 reps):** plain c=1 is about 4% slower (51.4 vs 53.7, from about 13% more active weight bytes). Plain c=8 measured 91 vs 87 tok/s, though that run used a c=1,4,8 sweep on another box, so treat the c=8 comparison as indicative. DFlash2 c=1 code is on par (75.3 vs 76.5).

`speed_*_8k.json` also contains the iterate-profile 200-token run. At c=8 its decode windows are dominated by the other streams' 8K prefills, and its first plain c=8 rep was cold. Those cells are therefore not comparable and are kept only for completeness; the 400-token run above is the headline.

128K c=1 decode was not measured. It is prefill-bound (about 46 s TTFT per request on GB10), and the owner policy skips prefill.

## Notes / deviations

- DGX Spark #5 had no TensorFold build. I copied the verified internal run `e8d655b38` binaries (`tensorfold-native`, `tf-fitq-admit`) and the DFlash2 drafter from DGX Spark #2 read-only; hashes are in `logs/binaries.sha256`. No compute ran on DGX Spark #2.
- The internal run pack folder has no `tokenizer.json`, so the first serve attempt failed with `UnsupportedModel` (`logs/failed1/`). As in internal run, the server folder is the verified pack symlinked unchanged, plus the upstream `tokenizer-compat/tokenizer.json` and `chat_template.jinja` (`logs/serve_folder_overlay.sha256`). Recommendation: add both files to the pack folder before publishing this tier.
- `fitq eval` needed `tiktoken`, which was installed into DGX Spark #5's `venv-fitq`.
- All GPU jobs ran through `tools/gpu_run.py run --lease-epoch 3 --profile iterate`, and every heavy process was wrapped by `memguard.sh 2.5 / 4s / 1.0`.

## Files

- `logs/`: admit, sha check, KL report and JSON, parity JSONs, speed receipts (200 and 400 token), server startup lines, and memguard and summary records.
- `scripts/`: `jobA*.sh` (admit and KL), `jobB.sh` (parity and 200-token speed), `jobC.sh` (400-token speed), `guarded.sh`, `kl_eval.sh`, `serve.sh`, `parity.py`, `speed_receipt.py`.
