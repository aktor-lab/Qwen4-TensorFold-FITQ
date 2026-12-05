# Qwen4-35B-A3B FITQ 4.00 bpw plain8 decode on DGX Spark #2

Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`) are equal collaborators.

**REJECT for default promotion.** The two-warp kernel improved its mean GPU latency by 6.80–6.85% and retained exact greedy output. The original plain structured c=8 decode estimate was 1.31% below control. The repeat was flat against the faster control with a confidence interval spanning both a small loss and a small gain.

## Setup

DGX Spark #2 used NVIDIA GB10 with 48 SMs and 121 GiB visible unified memory, driver 595.99.02, CUDA 13.0.88, Zig 0.17.0, and fleet lease epoch 7. Both native builds used the same cached CUDA images recovered from the Item #51 binary where available. Each build used a freshly assembled `sm_121a` FITQ decode image with the same compiler flags. Builds ran on DGX Spark #2 CPU cores 12–19 while GPU runs were idle.

The control was `e8d655b3858df49e6c7b95984b8ced2f38b207be`. The two-warp candidate was `e9bba21ad9a5e344764d43d2bb9589086d9cbd50` on private branch `Maxrio9/tensorfold-lab:item68-gb10-fitq-plain8`. Both ran the weights at `<work>/qwen4-fitq/out/Qwen4-35B-A3B-fitq-4p0-r4096/model.fitq`, SHA-256 `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a`. The drafted arms used the local `RadixArk--Qwen4-35B-A3B-Dflash2` checkpoint and `PLAIN_STREAMS=12`. All arms used `PLE_HOLD=anon`, `--backend cuda --context 16384 --parallel 8 --no-thinking --prompt-cache-gib 0` and the Spark memory guard at 2.5 GiB soft for 4 s and 1.0 GiB hard.

## Tier 0

| Kernel | Regs/thread control → candidate | Shared B control → candidate | Stack, spill stores, spill loads |
|---|---:|---:|---:|
| `tf_fitq_dec_plain8_16` | 246 → 240 | 65,552 → 32,784 dynamic | 0, 0, 0 in both |
| `tf_fitq_dec_plain8_16_sums` | 242 → 242 | 65,552 → 32,784 dynamic | 0, 0, 0 in both |
| `tf_fitq_dec_plain8_u1` | 140 → 140 | 3,072 → 3,072 static | 0, 0, 0 in both |
| `tf_fitq_dec_plain8_hp_1` | 164 → 164 | 16,400 → 16,400 dynamic | 0, 0, 0 in both |

`plain8_16` retains 128 output features per unit, 32 token rows per slice, and the original signed int32 split-K accumulation and epilogue. Two K warps replace four. The CUDA image has clean `sm_121a` SASS with vectorized 128-bit weight loads. The baseline shared-memory allocation allowed one CTA per SM. The candidate reduces shared allocation and tests the scheduling tradeoff between more resident CTAs and more K tiles per warp.

## GPU contract

The candidate passed all 62 FITQ kernel contract cases. The 19 negative controls failed as planted. The standalone decode contract samples up to 16 token rows. The model's long-prefill tests exercise larger row counts.

## Parity and warm screen

All eight prompts passed exact integer token-ID parity in plain mode and DFlash2 at both 32 and 160 output tokens. In each mode the 64-token runs with a longer padded prompt also passed 8/8. Candidate solo matched concurrent, baseline solo, and baseline concurrent on the corresponding probe. The probes recorded zero garbage outputs.

| Mode | Concurrent streams | Baseline → candidate decode tok/s | Baseline → candidate median TTFT |
|---|---:|---:|---:|
| Plain | 1 | 53.41 → 53.05 | 2.897 → 2.828 s |
| Plain | 8 | 133.18 → 134.17 | 19.501 → 19.046 s |
| DFlash2 | 1 | 72.82 → 72.47 | 2.933 → 2.844 s |
| DFlash2 | 8 | 146.65 → 149.71 | 19.997 → 19.485 s |

The screen used two code samples at each concurrency with 8,192 input and 128 output tokens. The aggregate decode metric sums each stream's first-to-last-token decode rate. The active-span and end-to-end wall rates are reported separately for the full bracket.

## Cold bracket

Each mode used fresh processes in A1 → B1 → B2 → A2 order. An identical warmup preceded each arm. Each cell had six matched batches using 8,192 input tokens, a 256-token generation cap, greedy sampling, and deterministic stream nonces. The benchmark independently verified every request's input token count against server usage. Before and after values below average the two arm medians on each side.

**Decode** sums individual first-to-last-token stream rates. **Active-span** divides the corresponding total decode tokens by the interval from the first stream's first token to the last stream's last token. **Wall** includes prefill and startup of the requests.

### Plain

| c | Workload | Decode tok/s | Active-span tok/s | Wall tok/s | Median TTFT, s |
|---:|---|---:|---:|---:|---:|
| 1 | code | 53.37 → 53.12 | 53.37 → 53.12 | 33.29 → 33.43 | 2.908 → 2.857 |
| 1 | prose | 53.39 → 53.54 | 53.39 → 53.54 | 33.30 → 33.66 | 2.906 → 2.840 |
| 1 | structured | 53.38 → 46.34 | 53.38 → 46.34 | 33.28 → 29.93 | 2.913 → 2.908 |
| 4 | code | 109.08 → 109.58 | 67.58 → 68.32 | 55.88 → 56.56 | 8.251 → 8.068 |
| 4 | prose | 107.59 → 108.53 | 67.10 → 68.13 | 55.55 → 56.51 | 8.253 → 8.045 |
| 4 | structured | 108.70 → 102.00 | 67.48 → 65.53 | 55.82 → 54.67 | 8.257 → 8.097 |
| 8 | code | 163.54 → 164.82 | 70.95 → 72.25 | 64.01 → 65.23 | 19.527 → 19.032 |
| 8 | prose | 161.31 → 162.56 | 70.65 → 71.94 | 63.76 → 64.97 | 19.501 → 19.022 |
| 8 | structured | 162.34 → 160.21 | 70.79 → 71.50 | 63.90 → 64.63 | 19.514 → 19.065 |

During plain B2, structured c1 samples fell to 18.79–47.82 decode tok/s after one 53.46 tok/s sample. Two requests also had TTFT outliers of 14.10 s and 9.24 s. The structured c4 repetition rates recovered from 77.5 to 102.1 tok/s across the cell. The service remained healthy, the guard did not trigger, and the next observation had 2,190 MHz GPU clocks and no current thermal or power slowdown. The data are retained. The source of the excursion is unresolved.

### DFlash2

| c | Workload | Decode tok/s | Active-span tok/s | Wall tok/s | Median TTFT, s |
|---:|---|---:|---:|---:|---:|
| 1 | code | 79.51 → 79.53 | 79.51 → 79.53 | 41.78 → 41.98 | 2.916 → 2.885 |
| 1 | prose | 63.91 → 63.98 | 63.91 → 63.98 | 37.03 → 37.42 | 2.918 → 2.852 |
| 1 | structured | 65.81 → 66.04 | 65.81 → 66.04 | 37.63 → 38.12 | 2.919 → 2.853 |
| 4 | code | 126.28 → 128.13 | 71.79 → 72.93 | 58.69 → 59.64 | 8.361 → 8.187 |
| 4 | prose | 113.35 → 115.23 | 67.74 → 68.98 | 55.95 → 57.00 | 8.360 → 8.171 |
| 4 | structured | 113.47 → 114.61 | 67.52 → 68.44 | 55.75 → 56.61 | 8.362 → 8.179 |
| 8 | code | 186.33 → 188.33 | 72.46 → 73.72 | 65.17 → 66.33 | 19.891 → 19.472 |
| 8 | prose | 164.18 → 165.61 | 69.51 → 70.94 | 62.80 → 64.08 | 19.880 → 19.438 |
| 8 | structured | 166.22 → 167.03 | 69.66 → 70.71 | 62.91 → 63.93 | 19.886 → 19.469 |

## Nsight Systems

Each matched profile included the same warmup and two code batches with 8,192 input tokens and a 128-token generation cap. The target kernel's launch counts matched exactly in all three pairs. Gathered kernel time sums device activities over the process trace.

| Mode | `plain8_16` calls per arm | Mean `plain8_16`, µs | Combined wide/U1/HP GPU time, s | Combined change |
|---|---:|---:|---:|---:|
| Plain c=1 | 45,912 | 66.61 → 62.05 | 5.150 → 4.945 | −3.98% |
| DFlash2 c=1 | 45,912 | 66.29 → 61.79 | 4.450 → 4.240 | −4.73% |
| Plain c=8 | 260,408 | 66.37 → 61.83 | 20.074 → 18.901 | −5.84% |

At c=8, the wide kernel's launch changed from 48 CTAs × 128 threads to 144 CTAs × 64 threads, with allocation declining from 65,552 to 32,784 B per CTA. Nsight reported 246 → 240 registers per thread. The two-warp change improved the wide kernel by 6.80–6.85% across the three profiles. The compact U1 and HP kernels kept their original tile geometry.

The matched kernel summaries are in [the raw artifacts](gb10-n2-20261204-e49c4f/). The full `.nsys-rep` and `.sqlite` files remain on `gb10-n2:~/qwen4-work/item68/results/profile-*/`.

## Plain structured confirmation

The structured-only confirmation used the same six batches per cell and repeated the cold A1 → B1 → B2 → A2 order. The larger c=1 and c=4 slowdowns from the primary B2 arm did not recur.

| c | Decode tok/s | Active-span tok/s | Wall tok/s | Median TTFT, s |
|---:|---:|---:|---:|---:|
| 1 | 53.58 → 53.54 | 53.58 → 53.54 | 33.36 → 33.66 | 2.914 → 2.842 |
| 4 | 108.38 → 109.07 | 67.33 → 68.31 | 55.69 → 56.61 | 8.267 → 8.048 |
| 8 | 162.59 → 162.86 | 70.70 → 71.87 | 63.80 → 64.89 | 19.550 → 19.097 |

The structured c=8 confirmation ran 0.07% below the faster control for summed decode. Its matched bootstrap 95% interval against that control was −1.12% to +0.77%. Active-span and wall throughput improved in that cell. Requiring no c=8 regression in summed decode leaves default promotion unqualified. The experiment branch remains available for follow-up despite the failed promotion gate.

Archive decision ID `tensorfold-gb10-fitq-plain8-16-two-warp-item68-reject`. Raw token IDs, measurements, ptxas logs, kernel CSVs and matched bootstrap results are in [the evidence directory](gb10-n2-20261204-e49c4f/). No memory guard triggered across 31 guarded launches. The scripts and full trace files are retained under `gb10-n2:~/qwen4-work/item68/`.

The fleet board was briefly unreadable during a concurrent control-repository update. Heartbeat timestamps moved from 16:25:18 to 16:33:25 UTC after retry. The board still showed this worker as active with lease epoch 7. The heartbeat loop then retried transient read and SSH errors.
