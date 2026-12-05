# Qwen4-35B-A3B FITQ 1.0 4.00 bpw (r4096) on TensorFold, RTX PRO 6000 Blackwell (`RTX PRO 6000 box`, `sm_120`) — internal run receipt

**Collaborators:** **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**, equal co-authors.

Date 2026-12-04. Stock clocks. Single GPU, `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0` (the T400 is never
used). Every GPU process ran under `memguard.sh` (2.5 GiB soft / 4 s / 1.0 GiB hard): **0 triggers**, lowest
`MemAvailable` 93.85 GiB. Fleet lease `RTX PRO 6000 box` `lease_epoch=10`. Raw files:
[`rtxpro6000-20261204/`](rtxpro6000-20261204/).

## Verdict: PASS. Cross-architecture sm_120 serving gate

The internal run artifact (`weights_sha256 670a2ce5…`) and engine tip (`private lab engine @ e8d655b38`) build, load and serve on
`sm_120` without any code change. All Tier-1 gates pass. DFlash2 decodes to the same integer token IDs as plain greedy.

| 8K prompt (8,207–8,250 tok), 400 tokens, greedy | c=1 decode tok/s (code / prose / structured) | c=4 aggregate decode | c=8 aggregate decode |
|---|---|---|---|
| plain (`--drafter off`) | 149.6 / 148.7 / 148.5 | 296.8 / 295.9 / 296.4 | **361.8 / 362.7 / 363.3** |
| DFlash2 (`RadixArk/Qwen4-35B-A3B-Dflash2`) | **242.4 / 191.6 / 205.0** | **310.4 / 302.3** / 295.4 | 355.9 / 338.0 / 335.1 |
| DFlash2 vs plain | **+62.0 % / +28.9 % / +38.0 %** | +4.6 % / +2.2 % / −0.3 % | −1.6 % / −6.8 % / −7.8 % |

| 8K, end-to-end tok/s (includes prefill) | c=1 | c=4 aggregate | c=8 aggregate |
|---|---|---|---|
| plain | 117.8 / 117.1 / 117.1 | 259.1 / 258.4 / 258.7 | 332.4 / 333.2 / 333.7 |
| DFlash2 | 167.8 / 141.8 / 148.9 | 268.2 / 262.2 / 257.0 | 326.1 / 311.0 / 308.5 |

| 8K prefill / TTFT | c=1 | c=4 (per stream) | c=8 (per stream) |
|---|---|---|---|
| plain | 11,255–11,308 tok/s, 0.73 s | 3,982–4,007 tok/s, 2.12 s | 1,691–1,700 tok/s, 4.85–4.87 s |
| DFlash2 | 11,135–11,181 tok/s, 0.74 s | 3,886–3,907 tok/s, 2.17 s | 1,640–1,653 tok/s, 4.99–5.01 s |

| 128K, c=1 (131,059–131,102 tok) | decode tok/s (code / prose / structured) | E2E tok/s | prefill tok/s | TTFT |
|---|---|---|---|---|
| plain | 144.7 / 144.8 / 144.6 | 28.7 / 28.7 / 28.7 | 11,722–11,735 | 11.17–11.18 s |
| DFlash2 | **232.8 / 195.5 / 229.0** (+60.8 / +35.0 / +58.4 %) | 31.0 / 30.2 / 30.9 | 11,696–11,718 | 11.19–11.21 s |

**Recipe (PRO 6000):** use **DFlash2 for 1–4 streams** (+29 % to +62 % at c=1, at 8K and 128K alike). At c=4 it is about
even with plain. Turn **drafts off at 8 streams** (−2 % to −8 %). This is the same shape as GB10 internal run. The P0 card
`TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS` (`dflash.zig:151`, default 12) still leaves DFlash2 on at c=8 here.

### Peak VRAM (whole GPU, `nvidia-smi`)

| Server | Engine plan (model + KV per stream) | Harness peak during timed cells | Guard sampler peak (load → stop) |
|---|---|---|---|
| plain, 16,384 × 8 | 18.69 GiB + 8 × 0.28 GiB | 22,212 MiB | 22,212 MiB |
| DFlash2, 16,384 × 8 | 19.41 GiB + 8 × 0.43 GiB | 25,966 MiB | 25,966 MiB |
| plain, 132,096 × 1 | 22.68 GiB + 1.79 GiB | 25,828 MiB | 27,546 MiB |
| DFlash2, 132,096 × 1 | 23.52 GiB + 1.95 GiB | 27,236 MiB | 28,704 MiB |

### Cross-card context (same artifact and engine, internal run on GB10 `sm_121`)

| | GB10 (DGX Spark #2, internal run) | PRO 6000 (this receipt) | ratio |
|---|---|---|---|
| plain c=1 8K decode | 53.6 / 53.7 / 53.8 | 149.6 / 148.7 / 148.5 | 2.8× |
| plain c=8 8K E2E aggregate | 87.4 / 86.9 / 86.9 | 332.4 / 333.2 / 333.7 | 3.8× |
| DFlash2 c=1 8K decode | 76.5 / 65.7 / 62.7 | 242.4 / 191.6 / 205.0 | 2.9–3.3× |
| plain c=1 128K decode | 39.2 / 41.3 / 50.1 | 144.7 / 144.8 / 144.6 | 2.9–3.7× |
| 128K prefill | 2,806–2,821 tok/s (46.5 s TTFT) | 11,722–11,735 tok/s (11.2 s TTFT) | 4.2× |

On PRO 6000, 128K decode is only 3 % below 8K. On GB10 it was 7–27 % below.

## Engine and artifacts

| Item | Value |
|---|---|
| Engine source | `private lab engine` `qwen4-load-fixes` @ `e8d655b3858df49e6c7b95984b8ced2f38b207be` (`git archive`, no local edits) |
| Build | RTX PRO 6000 box (Xeon, 56 threads), Zig 0.17.0 x86_64, CUDA 13.1 `nvcc`: `zig build native|install-cuda-test|fitq-admit -Doptimize=safe -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=120 -Dcommit=e8d655b3…` (arch-specific kernels as `sm_120a`), 19.7 min, 0 errors (`build.sh`, `build.summary.txt`) |
| `tensorfold-native` 1.3.7 sha256 | `4f5a515766c9b064003de880f3f5b01b6d29a5bede63d2869fd2092c57913b6a` |
| `tf-cuda-test` / `tf-fitq-admit` sha256 | `351535ef…` / `8db947b1…` (`binaries.sha256`) |
| Weights | `Qwen4-35B-A3B-fitq-4p0-r4096/model.fitq`, 40,005,459,712 B, sha256 `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a` (re-hashed on RTX PRO 6000 box after rsync DGX Spark #2 → RTX PRO 6000 box over LAN), `weights_sha256 670a2ce5…`, KL 0.03695 (internal run) |
| DFlash2 drafter | `RadixArk/Qwen4-35B-A3B-Dflash2` (754 MiB), `SHA256SUMS` OK on RTX PRO 6000 box |
| Serve flags | `--backend cuda --no-thinking --prompt-cache-gib 0`; `--context 16384 --parallel 8` (8K cells, parity) or `--context 132096 --parallel 1` (128K); fp8 KV (default); `--drafter off|<dir>` |
| Harness | `bench/speed_receipt.py --calibrate-prompts` (prompt tokens within ±0.71 % of target, per-stream nonces), 3 reps/cell, 400 tokens, temperature 0. TensorFold `serve` has no answer-room flag. `--prompt-cache-gib 0` disables the prompt cache, and the per-stream nonces prevent prefix reuse |

## Gates

| Gate | Result |
|---|---|
| `tf-cuda-test info` | RTX PRO 6000 Blackwell Workstation Edition, `sm_120`, 188 SMs, 97,247 MiB, kernels embedded |
| `tf-cuda-test fitq-contract` (sm_120) | **PASS: 62/62 kernels through gates 1–4, 0 fail; 19/19 planted controls red, 0 missed** (109.7 s) |
| `tf-cuda-test qwen4 / route-rows / experts-rows / act-rows / block / absorb-batch` | PASS (rc 0 each) |
| `tf-fitq-admit --card-cap 96` | ADMITTED 212/212, 17.05 GiB card-resident |
| `tf-fitq-admit --serve 8x16384:dflash2 --serve 1x132096:dflash2` | REFUSED 1 group (the serve budget): "Qwen4 MoE runtime scratch is unqualified". This is a known engine limit (no qualified scratch model for `qwen4_moe` yet), not a fit problem. Both shapes served with 67.8–72.6 GiB free |
| Greedy **integer token-ID** parity (`parity_ids.py`, `return_token_ids`), 6 prompts × 128 tokens + one 9,324-token prompt | plain: repeat 7/7, solo = 7-way concurrent 7/7. DFlash2: repeat 7/7, concurrent 7/7, **= plain 7/7**. 0 empty or broken replies |

## Speculative decoding statistics (server counters)

| Cells | tokens per verify round | accepted / proposed |
|---|---|---|
| DFlash2 8K (123 requests) | 1.805 | 20,958 / 41,868 (50.1 %) |
| DFlash2 128K (12 requests) | 2.028 | 1,816 / 3,789 (47.9 %) |

Acceptance matches GB10 internal run (1.80 / 1.92 tokens per round), as it should for the same drafter and greedy targets.

## Caveats

- The 8K and 128K prompts are the harness's padded synthetic context. Drafter acceptance on real long documents can differ.
- c=4/c=8 E2E aggregate includes every stream's 8K prefill inside the batch wall clock (harness definition).
  `median_agg_decode_tok_s` excludes it.
- Single run (3 reps per cell). This is a cross-arch serving gate, not an A/B, so no ABBA bracket was needed. No CPU builds or other
  GPU work ran during the timed cells.
