# Qwen4-35B-A3B FITQ 1.0 4.00 bpw on TensorFold, DGX Spark (`DGX Spark #2`, GB10 `sm_121`) — internal run P0 Profile & Env-Knob A/B Receipt

**Collaborators:** **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**, equal co-authors.

Date: 2026-12-04. 2,200 MHz GPU clock limit (`nvidia-smi -lgc`). Every GPU process ran under `memguard.sh` (2.5 GiB soft / 4 s hold / 1.0 GiB hard): **0 triggers** (115–116 GiB `MemAvailable` at launch across all 12 server launches).
Raw artifacts: [`gb10-n2-20261204-36b84b/`](gb10-n2-20261204-36b84b/) (`.nsys-rep` / `.sqlite` retained on `gb10-n2:<work>/qwen4-fitq/runs/tf-fitq-profile/`).

## Summary & Verdict

- **Verdict: REJECT** for the proposed speed-optimization combo (`TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=8` + `TF_FLASHNEXT_PLE_HOLD=mapped`) on GB10 `sm_121`.
- **Parity: PASS (100% exact)** across all 7 A/B arms (`solo == conc` 8/8, `solo == plain` 8/8, `conc == plain` 8/8, `garbage_count = 0`).
- **Why `PLAIN_STREAMS=8` lost:** At `c=8`, default `PLAIN_STREAMS=12` achieves `1.70 tok/round` (48.0% draft acceptance), giving DFlash2 a `+1.78%` win over plain on code (`64.48` vs `63.35` agg tok/s). Lowering `PLAIN_STREAMS=8` cuts acceptance/depth at both `c=4` (`1.93 -> 1.30 tok/round`) and `c=8` (`1.70 -> 1.32 tok/round`), losing `-2.19%` on `c=8 code` (`63.07` vs `64.48`) while only adding `+0.43%` prose / `+0.38%` structured — still slower than `--drafter off` (`63.35 / 63.20 / 63.42`).
- **Why `PLE_HOLD=mapped` lost slightly on speed but saves ~20 GiB RAM:** Default `TF_FLASHNEXT_PLE_HOLD=anon` copies the 20.80 GB n-gram/PLE table into anonymous memory so CUDA can map it on-device (`TF_FLASHNEXT_DEVICE_NGRAM=1`). Setting `TF_FLASHNEXT_PLE_HOLD=mapped` keeps the read-only file mapping (`83.4 GiB` vs `24.8 GiB` reported free after the 12.2 GiB reserve), saving ~20.8 GB of duplicate unified RAM, **but** forces host-side n-gram gathering (`the model file's read-only mapping, which the card cannot map`), costing `-0.3%` to `-0.7%` across `c=1/4/8`. Keep default `anon` for max speed on 128 GiB Spark; reserve `PLE_HOLD=mapped` strictly for tight-RAM / multi-tenant deployments.
- **nsys Profiling Bottleneck:** `tf_fitq_dec_plain8_16` is the #1 GPU kernel in all three profiles — **17.2%** (`plain_c1`), **20.6%** (`dflash2_c1`), and **25.2%** (`plain_c8`, 54.68 s across 821K launches, avg 66.6 µs). Combined with `tf_fitq_dec_plain8_u1` / `tf_fitq_dec_plain8_hp_1`, FITQ decode GEMV/dequant consumes **31–34%** of total GPU time, making it the clear P1 kernel target.

## Engine & Model Under Test

| Item | Value |
|---|---|
| Engine | TensorFold `private lab engine` `qwen4-load-fixes` @ `e8d655b3858df49e6c7b95984b8ced2f38b207be` |
| Model | `Qwen4-35B-A3B-fitq-4p0-r4096/model.fitq` (sha256 `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a`) |
| Drafter | `RadixArk/Qwen4-35B-A3B-Dflash2` (or `off` for `P_plain`) |
| Serve flags | `--backend cuda --context 16384 --parallel 8 --no-thinking --prompt-cache-gib 0` |
| Harness | `bench/speed_receipt.py --contexts 8192 --concurrency 1,4,8 --workloads code,prose,structured --reps 2 --max-tokens 256 --temperature 0 --calibrate-prompts --nonce-seed 51` |
| Arm order | Cold bracketed `A1_default -> B1_s8_mapped -> M_mapped -> S_s8 -> B2_s8_mapped -> A2_default -> P_plain` |

## Bracketed A/B Results (8K prompt, 256 tokens, greedy, reps=2)

### c=1 — Per-stream decode tok/s (`median_stream_tok_s`)

| Arm | code | prose | structured | mean | Δ vs `A_avg` (code / prose / struct) |
|---|---:|---:|---:|---:|---|
| `A1_default` | 74.17 | 60.04 | 63.88 | 66.03 | — |
| `A2_default` | 74.29 | 59.67 | 63.68 | 65.88 | drift `+0.16% / -0.62% / -0.31%` |
| **`A_avg` (baseline)** | **74.23** | **59.86** | **63.78** | **65.96** | **baseline** |
| `B1_s8_mapped` | 73.98 | 59.61 | 63.53 | 65.71 | — |
| `B2_s8_mapped` | 73.33 | 59.44 | 63.19 | 65.32 | drift `-0.88% / -0.29% / -0.54%` |
| **`B_avg` (`s8 + mapped`)** | **73.66** | **59.52** | **63.36** | **65.51** | **`-0.77% / -0.55% / -0.66%`** |
| `M_mapped` (`PLE_HOLD=mapped`) | 74.01 | 59.69 | 63.41 | 65.70 | `-0.30% / -0.28% / -0.58%` |
| `S_s8` (`PLAIN_STREAMS=8`) | 74.02 | 59.82 | 63.67 | 65.84 | `-0.28% / -0.06% / -0.17%` |
| `P_plain` (`--drafter off`) | 53.39 | 53.33 | 53.37 | 53.36 | `-28.07% / -10.90% / -16.32%` |

### c=4 — Aggregate tok/s (`median_agg_tok_s` / `median_agg_decode_tok_s`)

| Arm | code | prose | structured | mean | Δ vs `A_avg` (agg) |
|---|---:|---:|---:|---:|---|
| `A1_default` | 58.11 (71.06) | 55.72 (67.47) | 55.64 (67.37) | 56.49 (68.63) | — |
| `A2_default` | 58.82 (72.14) | 55.18 (66.66) | 55.99 (67.94) | 56.66 (68.91) | drift `+1.22% / -0.97% / +0.63%` |
| **`A_avg` (baseline)** | **58.47** | **55.45** | **55.81** | **56.58** | **baseline** |
| `B1_s8_mapped` | 57.92 (70.79) | 55.51 (67.18) | 55.43 (67.13) | 56.29 (68.37) | — |
| `B2_s8_mapped` | 58.69 (71.94) | 55.54 (67.21) | 55.88 (67.72) | 56.70 (68.96) | drift `+1.33% / +0.05% / +0.81%` |
| **`B_avg` (`s8 + mapped`)** | **58.30** | **55.52** | **55.66** | **56.49** | **`-0.27% / +0.14% / -0.29%`** |
| `M_mapped` (`PLE_HOLD=mapped`) | 58.16 (71.17) | 55.47 (67.16) | 55.56 (67.25) | 56.40 (68.53) | `-0.52% / +0.04% / -0.46%` |
| `S_s8` (`PLAIN_STREAMS=8`) | 58.37 (71.42) | 55.82 (67.57) | 55.55 (67.14) | 56.58 (68.71) | `-0.16% / +0.67% / -0.47%` |
| `P_plain` (`--drafter off`) | 55.50 (67.06) | 55.10 (66.58) | 55.40 (66.91) | 55.33 (66.85) | `-5.07% / -0.63% / -0.74%` |

### c=8 — Aggregate tok/s (`median_agg_tok_s` / `median_agg_decode_tok_s`)

| Arm | code | prose | structured | mean | Δ vs `A_avg` (agg) |
|---|---:|---:|---:|---:|---|
| `A1_default` | 64.54 (71.68) | 62.46 (69.11) | 62.58 (69.27) | 63.19 (70.02) | — |
| `A2_default` | 64.42 (71.58) | 62.06 (68.65) | 62.53 (69.20) | 63.00 (69.81) | drift `-0.19% / -0.64% / -0.08%` |
| **`A_avg` (baseline)** | **64.48** | **62.26** | **62.55** | **63.10** | **baseline** |
| `B1_s8_mapped` | 62.89 (69.69) | 62.21 (68.82) | 62.44 (69.12) | 62.51 (69.21) | — |
| `B2_s8_mapped` | 62.85 (69.62) | 62.04 (68.59) | 62.60 (69.28) | 62.50 (69.16) | drift `-0.06% / -0.27% / +0.26%` |
| **`B_avg` (`s8 + mapped`)** | **62.87** | **62.12** | **62.52** | **62.50** | **`-2.50% / -0.22% / -0.06%`** |
| `M_mapped` (`PLE_HOLD=mapped`) | 64.16 (71.27) | 62.09 (68.68) | 62.13 (68.76) | 62.79 (69.57) | `-0.50% / -0.27% / -0.68%` |
| `S_s8` (`PLAIN_STREAMS=8`) | 63.07 (69.87) | 62.53 (69.20) | 62.79 (69.49) | 62.80 (69.52) | `-2.19% / +0.43% / +0.38%` |
| `P_plain` (`--drafter off`) | 63.35 (70.17) | 63.20 (69.97) | 63.42 (70.35) | 63.32 (70.16) | `-1.75% / +1.51% / +1.38%` |

## Greedy Parity (`parity_probe.py`)

All 7 arms passed 8/8 exact greedy parity (`solo == conc`: 8/8, `solo == P_plain`: 8/8, `conc == P_plain`: 8/8, `garbage_count`: 0).

## nsys Top-10 GPU Kernels (Full Top-20 in CSVs)

### `plain_c1` (`kern_sum_plain_c1.csv`)
1. `17.2%` (11.91s, 173,475×, avg 68.6µs) — `tf_fitq_dec_plain8_16`
2. `16.2%` (11.23s, 186,917×, avg 60.1µs) — `tf_fitq_dec_plain8_u1`
3. `6.5%` (4.51s, 168,740×, avg 26.7µs) — `tf_qmmf::qmmf_kernel<4,16,32,1,4,4,0,1,0>`
4. `6.0%` (4.19s, 183,840×, avg 22.8µs) — `tf_fitq_dec_narrow_plain8_1`
5. `5.3%` (3.64s, 61,280×, avg 59.4µs) — `tf_fitq_moe_u1_w6o2_gu`
6. `4.6%` (3.21s, 186,114×, avg 17.2µs) — `fn_copy_cols`
7. `3.7%` (2.59s, 930×, avg 2785.8µs) — `fn_attn_fused8`
8. `3.3%` (2.27s, 582×, avg 3894.5µs) — `tf_fitq_pre8_t4`
9. `2.8%` (1.94s, 62,034×, avg 31.3µs) — `fn_hc_writeback_moe`
10. `2.8%` (1.92s, 124,074×, avg 15.5µs) — `tf_fitq_rot_4096_128`

### `dflash2_c1` (`kern_sum_dflash2_c1.csv`)
1. `20.6%` (12.01s, 173,475×, avg 69.2µs) — `tf_fitq_dec_plain8_16`
2. `13.5%` (7.90s, 100,486×, avg 78.6µs) — `tf_fitq_dec_plain8_hp_1`
3. `4.5%` (2.62s, 930×, avg 2821.8µs) — `fn_attn_fused8`
4. `3.9%` (2.27s, 98,040×, avg 23.2µs) — `tf_fitq_dec_narrow_plain8_1`
5. `3.9%` (2.27s, 582×, avg 3898.8µs) — `tf_fitq_pre8_t4`
6. `3.6%` (2.11s, 23,240×, avg 90.7µs) — `tf_fitq_moe_gu_t3p5`
7. `3.4%` (2.00s, 30,653×, avg 65.1µs) — `glm_mm16_16` (DFlash2 BF16 drafter GEMM)
8. `3.3%` (1.95s, 91,300×, avg 21.4µs) — `tf_qmmf::qmmf_kernel<4,16,32,1,4,4,0,1,0>`
9. `3.2%` (1.88s, 33,874×, avg 55.4µs) — `fn_hc_writeback_moe`
10. `2.9%` (1.69s, 360×, avg 4689.1µs) — `fn_gdn_chain_tpr_short`

### `plain_c8` (`kern_sum_plain_c8.csv`)
1. `25.2%` (54.68s, 821,183×, avg 66.6µs) — `tf_fitq_dec_plain8_16`
2. `6.1%` (13.17s, 13,728×, avg 959.4µs) — `tf_fitq_pre4_t4`
3. `6.0%` (13.06s, 204,960×, avg 63.7µs) — `tf_fitq_dec_plain8_hp_1`
4. `5.7%` (12.42s, 5,850×, avg 2122.9µs) — `fn_attn_fused8`
5. `4.1%` (8.80s, 81,363×, avg 108.2µs) — `fn_hc_writeback_moe`
6. `3.8%` (8.33s, 8,265×, avg 1007.5µs) — `tf_fitq_pre4_t3p5`
7. `3.8%` (8.19s, 9,990×, avg 819.9µs) — `fn_gdn_chain_tpr_short`
8. `3.6%` (7.84s, 47,040×, avg 166.6µs) — `tf_fitq_moe_gu_t3p5`
9. `3.6%` (7.73s, 11,283×, avg 685.4µs) — `tf_fitq_moe_out`
10. `2.7%` (5.97s, 50,400×, avg 118.4µs) — `fn_gdn_lanes_chain`

**Clock note:** the `"clocks": "stock"` field in this receipt's JSON files predates the clock-limit check and is wrong: the DGX Spark ran with a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`).
