# Item 160 · Self-quantized DFlash2 FITQ 6.00-bpw drafter vs the BF16 DFlash2 drafter on DGX Spark #2 (4.00-bpw r4096 target)

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai), equal collaborators.

**KEEP.** We quantized the Apache-2.0 RadixArk DFlash2 BF16 drafter to FITQ t6 (6.00 bpw) ourselves, on DGX Spark #2, in 181 s. It replaces the Morrowmake drafter used in Item 137, whose Hugging Face repo now returns 401. Our drafter made single-stream decode **+7.76%** faster than the BF16 drafter (paired 95% interval +3.47% to +9.01%). That matches Item 137's +7.62% within noise. Summed per-stream decode rose **+2.72%** at c=4 and **+1.56%** at c=8, and both intervals exclude zero. Mean accept length and TTFT did not change. Every greedy integer token ID matched the plain-target oracle, and every candidate ABBA row matched the A1 arm exactly.

## Setup

No engine build ran. Both arms used one SHA-verified TensorFold binary and one target. Only the `--drafter` path differed between the arms.

| | |
|---|---|
| Engine | TensorFold `dd2cfe0adf2ac88ab8be72b4635506692e00254e`, `tensorfold-native` SHA-256 `b7919e54876f50305e60a854b32a85e0e54edb849309524da7e8b52cd7b31e64` (the Item 99/124/137 binary) |
| Target | Qwen4-35B-A3B FITQ 4.00-bpw r4096, `model.fitq` `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a` |
| A (control) | RadixArk/Qwen4-35B-A3B-Dflash2 BF16, `model.safetensors` `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`, 0.51 GiB of weights on the device |
| B (candidate) | `Qwen4-35B-A3B-DFlash2-fitq-6p0-self` (ours): a single `drafter.fitq` of 455,691,840 bytes with SHA-256 **`47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2`** (`weights_sha256` `c3e15f4f…`). It holds 128 records: 47 t6 linears, 47 sign vectors and 34 exact tensors. On the device that is 0.28 GiB of FITQ matrices and kit plus 0.19 GiB of scratch. |
| Host | DGX Spark #2 (GB10, `sm_121`, driver 595.99.02, kernel 7.0.0-1019-nvidia), stock clocks |
| Serve | `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=12 TF_FLASHNEXT_PLE_HOLD=anon`, `--backend cuda --context 16384 --parallel 8 --no-thinking --prompt-cache-gib 0`, FP8 KV, greedy |
| Guard | The quant job and every server ran under `memguard.sh` with a 2.5 GiB soft floor held for 4 s and a 1.0 GiB hard floor. All 8 guarded processes had **0 trips**, and minimum MemAvailable was 72.2 GiB. |

The harness is Item 124/137's `gates.py`, `prompts.py`, `guarded.sh` and `summarize137.py`, unchanged. `run.sh` gained `quant` and `stage` steps, and drafter B now points at our own output. [Harness](harness/) · [Digests](load/load-digests.txt) · [Environment](load/run-environment.txt)

## Step 1: quantize (`fitq drafter`, t6, `rot_in <= 4096`)

```
fitq drafter --model RadixArk--Qwen4-35B-A3B-Dflash2 --target Qwen4-35B-A3B-fitq-4p0-r4096 \
  --out Qwen4-35B-A3B-DFlash2-fitq-6p0-self --linear t6 --rot-in-max 4096 --device cuda
```

- **Converter.** We used Morrowmake/fitq `98378b86` with the local Qwen4 patch already staged on DGX Spark #2. The patch touches 4 files and is published here as [`quant/fitq-qwen4-patch.diff`](quant/fitq-qwen4-patch.diff); its SHA-256 is in [`quant/quant-fitq-source.txt`](quant/quant-fitq-source.txt). The queue card asked for `42d29304`, but that commit exists neither in the local clone nor upstream, whose `main` is `c3dcb3ed`. We therefore kept the converter that produced the target.
- **Rounding.** All 47 linears use split-trellis t6 codes in the rotated basis: Hadamard input blocks of at most 4,096, `rot_out = 1`, fp16 RMS row scales, and a tail-biting Viterbi search with H = I. The 34 norm and selector tensors stay exact. No calibration data was used, so the conversion has no effect on target KL.
- **Pairing.** Pairing is generic, through `model_type=qwen4_moe` and `config_sha256=14f1a7430d1af641`. These are the same values the Morrowmake card listed.
- **Verify.** `fitq verify` returned **ok** on both the bare output and the staged folder: 128/128 payloads, 102,144 scales, sidecar verified, 0 errors and 0 warnings. [Verify receipt](quant/quant-verify-staged.json) · [Quant log](quant/quant.log)
- **Size.** The file is 64 bytes larger than the Morrowmake t6 file (455,691,776 bytes). Both files have the same payload (455,648,512 bytes) and the same record count, so the difference is in the header only.
- **Wall time.** 181 s on DGX Spark #2, with a peak RSS of 4.3 GiB.

### Staging gotcha

`fitq drafter` writes only `drafter.fitq` and its `.sha256` file, but TensorFold reads the drafter architecture from `<dir>/config.json`. Our first load therefore failed with `cannot load … with its own glue kernels (FileNotFound)`; see [evidence](evidence/failed-load-no-config/). The fix was to copy the source drafter's `config.json`, which is byte-identical to the one in the Morrowmake folder (`62812584…`). After the copy, `fitq verify` passed again ([stage](quant/stage-config.txt)).

## Step 2: load

The drafter loaded cleanly on the 4.00-bpw target with no pairing error. TensorFold checked 128 records and 455,648,512 payload bytes in 0.4 s and reported `FITQ linears (0 plain8, 47 t6): 0.28 GiB of FITQ matrices and kit, 0.00 GiB of exact tensors and 0.19 GiB of scratch`. The server loaded in 34.4 s. A streaming probe returned the exact 8,192-ID prompt length, integer token IDs and active drafts. [Load lines](load/load-b-drafter-lines.txt) · [Probe](load/load-b-probe.json)

## Step 3: parity against the plain-target oracle (exact integer IDs)

The oracle is Item 124's `tier2-plain-128.json` (SHA-256 `0693caec…`): the plain, no-drafter output of the same binary and target on DGX Spark #2. Each drafter served 8 short prompts and 8 prompts of exactly 8,192 IDs, at c=1, 4 and 8, with a 128-token cap.

| Drafter | Requests | IDs | Mismatches |
|---|---:|---:|---:|
| A BF16 | 48 | 6,144 | **0** |
| B self-quant FITQ 6.00 | 48 | 6,144 | **0** |

[Parity A](parity/parity-a-128.json) · [Parity B](parity/parity-b-128.json)

## Step 4: matched cold ABBA (A1, B1, B2, A2; `--answer-room 0 --prompt-cache 0 --calibrate-prompts`)

Each request used exactly 8,192 input IDs and 128 output IDs. The workloads were code, prose and structured, with two samples per cell, and every arm started from a cold server. All 234 non-A1 rows (29,952 IDs) matched A1 exactly. Intervals are paired bootstraps over workload × repeat, comparing pooled B against the faster of A1 and A2.

| c | A active-span tok/s | B active-span tok/s | B vs faster A | 95% interval | A summed decode tok/s | B summed decode tok/s | B vs faster A | 95% interval |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 69.58 | **75.17** | **+7.76%** | +3.47% to +9.01% | 69.58 | 75.17 | +7.76% | +3.47% to +9.01% |
| 4 | 44.40 | 44.96 | +0.90% | +0.39% to +1.45% | 103.97 | **107.51** | **+2.72%** | +1.85% to +4.01% |
| 8 | 41.14 | 41.41 | +0.46% | -0.16% to +0.84% | 146.33 | **149.39** | **+1.56%** | +0.30% to +2.12% |

Arm medians for active-span tok/s, in A1/B1/B2/A2 order:

| c | A1 | B1 | B2 | A2 |
|---:|---:|---:|---:|---:|
| 1 | 69.76 | 75.17 | 74.82 | 69.34 |
| 4 | 44.34 | 45.19 | 44.73 | 44.56 |
| 8 | 41.22 | 41.56 | 41.32 | 41.09 |

Per-round request latency at c=1 fell from 27.97 ms to 26.22 ms (mean of the two arm medians on each side).

### Accept length and TTFT (pooled per drafter)

| c | A tokens/round | B tokens/round | A acceptance | B acceptance | A median TTFT | B median TTFT |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.878 | 1.878 | 48.5% | 48.6% | 2.899 s | 2.894 s |
| 4 | 1.767 | 1.760 | 53.8% | 53.7% | 8.355 s | 8.306 s |
| 8 | 1.753 | 1.750 | 53.0% | 52.8% | 19.79 s | 19.70 s |

"Tokens/round" counts output tokens per verify round, including the bonus token. "Acceptance" is accepted drafts divided by drafted tokens. [ABBA summary](speed/abba-summary.json)

## Comparison with Item 137 (Morrowmake t6 drafter, same host, target and binary)

| | Item 137 Morrowmake t6 | Item 160 self t6 |
|---|---:|---:|
| c=1 active-span vs BF16 | +7.62% | +7.76% |
| c=4 summed decode vs BF16 | +3.40% | +2.72% |
| c=8 summed decode vs BF16 | +1.96% | +1.56% |
| c=1 accepted / rounds | 712 / 818 | 712 / 818 |
| Device footprint | 0.28 + 0.19 GiB | 0.28 + 0.19 GiB |

The two drafters behave the same within run-to-run noise.

## Reading

- **The third-party dependency is gone.** We can make the drafter ourselves from Apache-2.0 RadixArk weights with the open Apache-2.0 converter in about 3 minutes, with no calibration data. The Track 2 release no longer depends on the withdrawn Morrowmake upload.
- **The gain comes from the drafter's weight reads.** Resident drafter weights shrink from 0.51 GiB to 0.28 GiB, which saves about 1.75 ms per c=1 round on GB10's bandwidth-bound LPDDR5X. Acceptance is unchanged. At c=4 and c=8 the target's verify work dominates each round, so the gain falls to 1.5–3% of per-stream decode.
- **Scope.** These results cover the 4.00-bpw r4096 target on DGX Spark #2.

## Follow-ups

- Before shipping, mirror `drafter.fitq` (`47406efe…`) and its `config.json` into the private release storage.
- In release recipes, document that `config.json` must sit beside `drafter.fitq`, or add the copy to the recipe's quant script.
