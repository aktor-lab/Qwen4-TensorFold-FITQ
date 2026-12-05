# Internal run · Morrowmake DFlash2 FITQ 6.00-bpw drafter vs the BF16 DFlash2 drafter on DGX Spark #2 (4.00-bpw r4096 target)

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai), equal collaborators.

**KEEP.** Replacing the BF16 RadixArk DFlash2 drafter with the Morrowmake FITQ 6.00-bpw drafter made single-stream decode **+7.62%** faster (paired 95% interval +4.05% to +8.92%). It also raised summed per-stream decode by **+3.40%** at c=4 and **+1.96%** at c=8, and both intervals exclude zero. Mean accept length and TTFT did not change. Every greedy integer token ID matched the plain-target oracle, and every candidate run matched the A1 arm exactly.

## Setup

No build ran. Both arms used one SHA-verified TensorFold binary and one target. Only the `--drafter` path differed between the arms.

| | |
|---|---|
| Engine | TensorFold `dd2cfe0adf2ac88ab8be72b4635506692e00254e`, `tensorfold-native` SHA-256 `b7919e54876f50305e60a854b32a85e0e54edb849309524da7e8b52cd7b31e64` (the internal runs binary) |
| Target | Qwen4-35B-A3B FITQ 4.00-bpw r4096, `model.fitq` `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a` |
| A (control) | RadixArk/Qwen4-35B-A3B-Dflash2 BF16, `model.safetensors` `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`, 0.51 GiB of weights on the device |
| B (candidate) | Morrowmake/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw-Morrowmake @ `df32b98c`, a single `.fitq` file of 455,691,776 bytes with SHA-256 `d93c0dcd9a15c504b8d37e5711d606e96b5907b4be6f27f849ba45ed42f232a1`, 47 t6 linears using 0.28 GiB of FITQ matrices and kit plus 0.19 GiB of scratch |
| Host | DGX Spark #2 (GB10, `sm_121`, driver 595.99.02, kernel 7.0.0-1019-nvidia), 2,200 MHz GPU clock limit (`nvidia-smi -lgc`) |
| Serve | `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=12 TF_FLASHNEXT_PLE_HOLD=anon`, `--backend cuda --context 16384 --parallel 8 --no-thinking --prompt-cache-gib 0`, FP8 KV, greedy |
| Guard | Every server ran under `memguard.sh` with a 2.5 GiB soft floor held for 4 s and a 1.0 GiB hard floor. All 7 servers had **0 trips**, and minimum MemAvailable was 72.4 GiB. |

The harness is the earlier run's `gates.py`, `prompts.py` and `guarded.sh`, unchanged. `run.sh` was reduced to one binary with two drafter arms. [Harness](harness/) · [Digests](load/load-digests.txt) · [Environment](load/run-environment.txt)

### Artifact provenance

The Hugging Face repo returned 200 at around 19:48 UTC and listed the `.fitq` file at the size shown above. A direct download on DGX Spark #2 stalled at 67 MB. By about 19:59 UTC the repo and its pinned-revision `resolve` URL both returned **401**, and `author=Morrowmake` listed no Qwen4 repos, which means the drafter was withdrawn or made private upstream. The exact file was instead copied from DGX Spark #4's internal run staging directory (`~/models/Morrowmake--…`), which had downloaded it at 19:46 UTC. It was checked against the upstream `.fitq.sha256` (`d93c0dcd…`) on both hosts before use. [Withdrawal evidence](evidence/gb10-n2-artifact-check.txt) · [Upstream config](evidence/upstream-config.json)

## Step 1: load

The drafter loaded cleanly on the 4.00-bpw target with no pairing error. TensorFold checked 128 records and 455,648,512 payload bytes in 0.1 s and reported `FITQ linears (0 plain8, 47 t6): 0.28 GiB of FITQ matrices and kit, 0.00 GiB of exact tensors and 0.19 GiB of scratch`. The server loaded in 27.9 s. A streaming probe returned the exact 8,192-ID prompt length, integer token IDs and active drafts. [Load lines](load/load-b-drafter-lines.txt)

## Step 2: parity against the plain-target oracle (exact integer IDs)

The oracle was the earlier run's `tier2-plain-128.json`, which is the plain (no-drafter) output of the same binary and target on DGX Spark #2, SHA-256 `0693caec…`. Each drafter served 8 short prompts and 8 prompts of exactly 8,192 IDs at c=1, 4 and 8 with a 128-token cap. Concurrent rows were also checked against the solo rows.

| Drafter | Requests | IDs | Mismatches | Tokens per round | Requests with rejected drafts |
|---|---:|---:|---:|---:|---:|
| A BF16 | 48 | 6,144 | **0** | 2.002 | 48/48 |
| B FITQ 6.00 | 48 | 6,144 | **0** | 2.008 | 48/48 |

[Parity A](parity/parity-a-128.json) · [Parity B](parity/parity-b-128.json)

## Step 3: matched cold ABBA (A1, B1, B2, A2; `--answer-room 0 --prompt-cache 0 --calibrate-prompts`)

Each request used exactly 8,192 input IDs and 128 output IDs, with code, prose and structured workloads and two samples per cell. Every arm started from a cold server. All 234 non-A1 rows (29,952 IDs) matched A1 exactly. Intervals are paired bootstraps over workload × repeat, comparing pooled B against the faster of A1 and A2.

| c | A active-span tok/s | B active-span tok/s | B vs faster A | 95% interval | A summed decode tok/s | B summed decode tok/s | B vs faster A | 95% interval |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 69.78 | **75.29** | **+7.62%** | +4.05% to +8.92% | 69.78 | 75.29 | +7.62% | +4.05% to +8.92% |
| 4 | 44.55 | 44.88 | +0.75% | -0.15% to +1.35% | 104.45 | **108.00** | **+3.40%** | +1.09% to +3.86% |
| 8 | 41.17 | 41.42 | +0.22% | -0.65% to +0.96% | 146.93 | **150.24** | **+1.96%** | +0.25% to +2.65% |

The arm medians for active-span tok/s were 69.32/75.49/75.03/69.96 at c=1, 44.50/44.72/45.22/44.55 at c=4 and 41.33/41.35/41.54/41.15 at c=8, in A1/B1/B2/A2 order. Per-round request latency at c=1 fell from 27.9 ms to 26.3 ms.

### Accept length and TTFT (pooled per drafter)

| c | A tokens/round | B tokens/round | A acceptance | B acceptance | A median TTFT | B median TTFT |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.878 | 1.878 | 48.5% | 48.6% | 2.900 s | 2.894 s |
| 4 | 1.767 | 1.760 | 53.8% | 53.8% | 8.302 s | 8.306 s |
| 8 | 1.752 | 1.750 | 53.0% | 52.9% | 19.78 s | 19.73 s |

Here "tokens/round" means output tokens per verify round, including the bonus token, and "acceptance" means accepted drafts divided by drafted tokens. [ABBA summary](speed/abba-summary.json)

## Reading

- **Accept length held.** At c=1 the two drafters had exactly the same accepted count (712 over 818 rounds). At c=4 and c=8 the difference was within 0.4%. Quantizing the drafter to t6 did not measurably change proposal quality on this panel.
- **The gain comes from the drafter's weight reads.** The device-resident drafter weights shrink from 0.51 GiB to 0.28 GiB. At c=1 a round is dominated by memory traffic, and the measured 1.6 ms saved per round fits a smaller draft weight stream on GB10's roughly 273 GB/s LPDDR5X. At c=4 and c=8 the target's verify work dominates each round. The drafter's share is smaller there, so the active-span gain falls inside noise, while per-stream decode still gains 2–3%.
- **Scope.** This result covers the 4.00-bpw r4096 target on DGX Spark #2. Internal run on DGX Spark #4 tests the same drafter on the 6.00-bpw pack.

## Follow-ups

- Mirror the SHA-pinned `.fitq` into our own private storage now, because the upstream repo is gone. DGX Spark #2 and DGX Spark #4 both hold verified copies.
- Licence check before any release use: the upstream card claimed Apache-2.0, but the repo was withdrawn. Do not redistribute until the licence is re-confirmed.
