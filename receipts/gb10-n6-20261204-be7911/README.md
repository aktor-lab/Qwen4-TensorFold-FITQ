# Internal run | Qwen4 MoE GDN decode on DGX Spark #6

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai), equal collaborators.

**REJECT at Tier 2.** Exact greedy parity passed. No primary throughput metric had a positive matched 95% confidence lower bound. DFlash2 c=8 decode fell 1.08%, with a matched 95% interval from −2.49% to −0.09%. The largest primary point gain was +0.61% at DFlash2 c=1. The +5% breakthrough threshold was unmet. The qualified parent remains in place. The clean default-off branch and sm_120 promotion were conditional on KEEP and did not run.

## Cold ABBA

Every throughput cell is the higher parent arm median → mean of the candidate arm medians. At 32K, the one generated token measures E2E and prefill only.

| Mode | Cell | Decode tok/s | End-to-end generated tok/s | Prefill tok/s |
| --- | --- | ---: | ---: | ---: |
| Plain | 8K c=1 | 53.46 → 53.01 (-0.85%) | 24.74 → 24.56 (-0.74%) | 2930.74 → 2912.00 (-0.64%) |
| Plain | 8K c=8 | 131.31 → 131.41 (+0.07%) | 37.62 → 37.50 (-0.33%) | 436.51 → 434.99 (-0.35%) |
| Plain | 32K c=1 | — | 0.0892 → 0.0889 (-0.31%) | 2924.35 → 2915.08 (-0.32%) |
| DFlash2 | 8K c=1 | 64.17 → 64.56 (+0.61%) | 26.63 → 26.69 (+0.24%) | 2905.36 → 2902.40 (-0.10%) |
| DFlash2 | 8K c=8 | 145.14 → 143.57 (-1.08%) | 37.10 → 36.95 (-0.40%) | 426.37 → 425.96 (-0.10%) |
| DFlash2 | 32K c=1 | — | 0.0889 → 0.0888 (-0.09%) | 2913.30 → 2910.81 (-0.09%) |

| Mode | Minimum MemAvailable, A1 / B1 / B2 / A2 (GiB) |
| --- | ---: |
| Plain | 73.26 / 73.24 / 73.24 / 73.24 |
| DFlash2 | 69.26 / 69.47 / 69.62 / 69.29 |

| Mode | Cell and primary metric | Control drift | Candidate change, matched 95% CI |
| --- | --- | ---: | ---: |
| Plain | 8K c=1 decode | 0.15% | -1.67% to -0.22% |
| Plain | 8K c=8 decode | 0.33% | -0.31% to +0.43% |
| Plain | 32K c=1 prefill | 0.41% | -0.42% to -0.18% |
| DFlash2 | 8K c=1 decode | 0.03% | -0.03% to +0.63% |
| DFlash2 | 8K c=8 decode | 0.62% | -2.49% to -0.09% |
| DFlash2 | 32K c=1 prefill | 0.19% | -0.22% to +0.04% |

## Exactness and runtime

- Six-prompt 128-token chat parity matched 12/12 requests in each mode, six solo and six submitted together. All 60 ABBA workloads per mode produced identical IDs in all four arms, including the 48 8K c=8 requests. There were 480 measured requests across both brackets.
- All eight servers drained with zero memguard triggers. Guard-recorded minimum MemAvailable was 69.26 GiB. During server PID observation, peak MemAvailable was 114.91 GiB plain and 114.80 GiB DFlash2. Peak observed compute-process memory was 24.07 GiB. Swap held at 1,505.82 MiB throughout sampled execution. GPU temperature peaked at 75 °C.
- Native CUDA and card-side n-gram lookup were active. The server recorded zero prompt-cache hits and zero prefix-restore fallbacks. DFlash2 logged 5,691–5,713 verified draft tokens and 2,899–2,906 accepted per arm including warmup. Its aggregate acceptance was stable across ABBA. Both builds reported the same optional grammar library warning. The benchmark sent plain generation requests, including text prompts about structured output and tools.
- internal run supplied the staged candidate's Tier-0 and 62/62 FITQ contract evidence. Internal run verified the binary hashes and ran the new quality and performance gates. The bracket measures the combined dispatch change, so it leaves the contribution of individual kernels unresolved.

## Reproduction

The test ran on a single NVIDIA GB10 DGX Spark (SM121a, 121.63 GiB unified memory) with a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`) under DGX Spark #6. Both arms used native TensorFold CUDA and the same Qwen4-35B-A3B r4096 4.00 bpw FITQ pack from internal run. The pack file SHA-256 recorded by internal run is `60d1a7fe704768de15593fba3a6843761f949cba81a42430553e36c095d24071`. The binaries match the recorded internal run SHA-256 sums. The baseline uses `e8d655b3858df49e6c7b95984b8ced2f38b207be`. The measured candidate uses `7ac5f40e347ce280e35fd011b92681df42261d78` with `TF_FLASHNEXT_GDN_KHEAD=0`. DFlash2 uses the staged `RadixArk/Qwen4-35B-A3B-Dflash2` drafter.

The parity gate used six fixed chat prompts at 128 generated token IDs, once solo and once concurrently, for each arm and mode. Benchmarks used a fresh server in each arm, identical warmup with a separate prompt, `--context 33792 --parallel 8 --no-thinking --prompt-cache-gib 0`, greedy generation with EOS ignored, and per-request nonces formatted identically across arms. Each mode used its own A1 → B1 → B2 → A2 bracket. Each arm ran six samples per cell, two repetitions each of code, prose and structured prompts. Tokenized inputs were clipped to exactly 8,192 or 32,768 IDs and checked against server usage. The 8K cells generated exactly 128 tokens per stream. The 32K cell generated one token to isolate prefill.

Decode sums the server's per-stream rate for tokens after the first token. End-to-end throughput divides the total completion tokens by client wall time measured after prompt calibration. Prefill throughput is the median per-stream context length divided by native prefill time. The reported baseline is the higher control arm median for each throughput metric. The candidate is the mean of the two candidate arm medians. Intervals bootstrap the same six workload/repetition indices across all four arms with 10,000 resamples. The memory guard is 2.5 GiB soft, a 4-second hold and 1.0 GiB hard. Its one-second headroom sampler supplies per-arm minimum MemAvailable.

Run `bash run-gates.sh parity128` before `bash run-gates.sh abba` with the pinned binaries, then `python3 validate-evidence.py` and `python3 summarize.py` inside the evidence directory. Exact parity JSON, per-request IDs, server stats, watchdog logs, binary SHA-256 sums and the run manifest are retained alongside the result.
