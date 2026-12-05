# Internal run: Qwen4-35B-A3B FITQ 6.00 bpw r4096 (`96gb` tier): admit and TensorFold serve gate on DGX Spark #6

**Collaborators:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`), equal co-authors.
**Date:** 2026-12-05. **Host:** DGX Spark #6 (NVIDIA GB10, `sm_121`, 121 GiB unified).
**Run:** internal run (6.00 bpw tier, the last of the three; 5.00 bpw was internal run, 3.50 bpw was internal run).

## Verdict: PASS (integrity, quantizer settings kept private, admit, parity, serve)

| Gate | Result |
|---|---|
| Pack integrity | `model.fitq` 48,431,239,424 B, sha256 `7f11e5a3af95a1c2c2de1c0e350dd1f471f0d9ed28ef0325f27245d9a6e80c01` (`sha256sum -c` OK after the DGX Spark #4 → DGX Spark #6 copy) |
| `fitq verify` (42d29304) | **PASS**: 32,196 tensors, all payload hashes OK, 192,770,672 FP16 scales finite; text GPU weights 25.302 GiB; weights sha256 `020ee0c7…` (same as internal run) |
| quantizer settings kept private| quantizer settings kept private, `n_over_4096=0`; no MTP tensors (the pack was converted with quantizer settings kept private); 333 vision tensors |
| `tf-fitq-admit --card-cap 96` | **ADMITTED: 205 groups, 0 refused, 1 skipped** (the MTP head is absent, so it is skipped), card-resident 25.30 GiB (27,167,946,520 B). It also admits under `--card-cap 32` with the same result |
| Quality vs BF16 (DGX Spark #4, not re-run here) | KL 0.02479 nats/tok, top-1 95.03% |
| Greedy parity, plain (6 prompts × 128 tok) | repeat 6/6, solo == c=6 concurrent 6/6, 0 empty or bad replies |
| Greedy parity, DFlash2 | repeat 6/6, concurrent 6/6, **== plain 6/6** |
| memguard 2.5 GiB / 4 s / 1.0 GiB | 0 triggers in every run (lowest MemAvailable 59.3 GiB while serving) |

## Decode and concurrency (8K calibrated prompt, greedy, 400 output tokens, 2 reps, no prompt cache)

Engine: TensorFold `e8d655b3858df49e6c7b95984b8ced2f38b207be` (`tensorfold-native` sha256 `a7644bd6…`, the same build as internal runs). Server: `--context 16384 --parallel 8 --prompt-cache-gib 0 --no-thinking`. Per owner policy there was no prefill sweep. TTFT is listed only for context.

| Arm | c=1 stream tok/s (code / prose / struct) | c=8 agg decode tok/s (code / prose / struct) | c=8 agg incl. TTFT | c=8 TTFT |
|---|---|---|---|---|
| Plain | **49.8 / 49.4 / 49.2** | **90.9 / 93.1 / 93.0** | 83.8 / 86.0 / 85.9 | 17.7 s |
| DFlash2 (RadixArk BF16 drafter) | **68.0 / 61.5 / 67.2** | **95.0 / 92.4 / 91.9** | 87.2 / 85.4 / 84.9 | 18.0 s |
| DFlash2 vs plain | +36% / +24% / +37% | +4.5% / −0.8% / −1.2% | | |

DFlash2 averaged 1.80 tok/round over the 54 requests at 8K (acceptance 9427/19480 = 0.484). As on the 3.50, 4.00 and 5.00 bpw tiers, DFlash2 gains a lot at c=1 and is roughly neutral at c=8.

## 128K decode (c=1, 131,102-token calibrated code prompt, 400 output tokens, 1 rep)

Server: `--context 139264 --parallel 1`, otherwise the same flags.

| Arm | c=1 stream tok/s | TTFT |
|---|---|---|
| Plain | **47.3** | 40.0 s |
| DFlash2 | **73.2** | 39.8 s |

Plain decode drops by only about 5% from 8K to 128K, and DFlash2 holds 1.55× over plain at 128K on code.

## Against the other tiers (same engine build, GB10)

| Tier | KL vs BF16 | top-1 | card-resident | plain c=1 (8K) | DFlash2 c=1 code (8K) |
|---|---|---|---|---|---|
| 3.50 bpw (internal run) | 0.05186 | 92.76% | 15.12 GiB | 57.0 | 77.7 |
| 4.00 bpw (internal run) | 0.03695 | 93.97% | n/a | 53.7 | 76.5 |
| 5.00 bpw (internal run) | 0.03065 | 94.37% | 21.35 GiB | 51.4 | 75.3 |
| **6.00 bpw (this item)** | **0.02479** | **95.03%** | **25.30 GiB** | **49.5** | **68.0** |

Plain c=1 falls with the extra weight bytes, as the bandwidth-bound decode model predicts (about 4% below 5.00 bpw). DFlash2 c=1 code is about 10% below 5.00 bpw. That run used a different box and is a single 2-rep sample, so treat the gap as indicative.

## Notes and deviations

- **Copy path.** I copied the pack DGX Spark #4 → DGX Spark #6 directly (Site B), not through CPU host. The first rsync attempts were killed by DGX Spark #4's `spark-speicherwaechter` guard. It kills `rsync`/`scp` when the page cache crowds out free memory next to a running server. The remaining 28 GB were streamed with `dd iflag=direct` (O_DIRECT reads, so the page cache on DGX Spark #4 did not grow) into a resumed file on DGX Spark #6. The final file passed `sha256sum -c` against the DGX Spark #4 `model.fitq.sha256`.
- **Serve folder.** The pack folder has no `tokenizer.json` or `chat_template.jinja`. As in internal runs, the upstream `tokenizer-compat` copies were added to the serve folder (`results/serve_folder_overlay.sha256`). Add both files to the pack before publishing this tier.
- **MTP.** This pack was converted with quantizer settings kept private, so TensorFold serves it without built-in MTP drafting. DFlash2 uses the external RadixArk drafter, as in the other tiers.
- **Runner.** Everything ran as one `the internal benchmark runner run --profile iterate` job (`scripts/job.sh`). Every heavy process was wrapped by `memguard.sh 2.5 / 4s / 1.0`. Nothing ran on CPU host.

## Files

- `results/`: verify, sha and admit output, quantizer settings kept private, parity JSONs, speed receipts (8K and 128K, plain and DFlash2), DFlash2 round statistics, server startup lines, binary hashes and memguard summaries.
- `scripts/`: `job.sh`, `guarded.sh`, `serve.sh`, `parity.py`, `roundstats.py`, `speed_receipt.py`.

**Clock note:** the `"clocks": "stock"` field in this receipt's JSON files predates the clock-limit check and is wrong: the DGX Spark ran with a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`).
