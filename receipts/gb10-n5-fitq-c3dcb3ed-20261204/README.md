# Item #180: morrowmake/fitq@c3dcb3ed auto_sensitivity hybrid check on Qwen4-35B-A3B (DGX Spark #5)

**Collaborators:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`), equal co-authors.
**Date:** 2026-12-04/05. **Host:** DGX Spark #5 (NVIDIA GB10, `sm_121`, 121 GiB unified), lease epoch 7.
**Queue card:** `tensorfold-fitq/002-fitq-c3dcb3ed-auto-sensitivity-hybrid-check` (parent `42d293043cdadb4f9cf901acc81253c8e68dbe0d`).

## Verdict: HOLD (rebase is safe, allocation change not yet proven on real KL)

| Check | Result |
|---|---|
| Upstream delta `42d29304..c3dcb3ed` | 8 commits, 15 files (+2762/−311). Changes cover `auto_sensitivity`, `eval`, `ingest`, the v2 default corpora and the `plan` `allow_lowbit=False` default |
| `git apply --check` of `0001-qwen4-sm121-42d29304.patch` (sha256 `fb9037ae…`) | **Clean**: 7/7 files, no hunk conflicts and no file overlap with the upstream delta. The applied `git diff` sha256 matches the patch byte for byte |
| Guards preserved | `(12, 1): "sm121"` build mapping, `t2 keep>1024` refusal on 99 KiB Blackwell, Qwen4 `rot_in_max` default 4096 with a hard reject above 4096 |
| `reader2/fitq_golden.py --check vectors/EXPECTED.json` | **3 files, 0 failures** |
| `verify_sm120.py --gate 4.2 --native-moe` | **PASS** (rc 0): local dense, local MoE and native `qwen4x` MoE all verified, `max_rot_in=1024` |
| Full-model `auto_sensitivity` (32 rows × 1024 tok, seed 0, same calib and settings as the baseline) | rc 0, **5.19 h wall** (GDN `chunk_gated_delta_rule` and `causal_conv1d` used the transformers reference fallback). Method `rotated_standin_kl_fp32_submapinterp`, 322 units |
| memguard 2.5 GiB / 4 s / 1.0 GiB | 0 triggers |

**Baseline:** `20261204-fitq-shared/sensitivity/sensitivity.json` (sha256 `8c14994d…`, method `…_mapinterp`). It was produced before the 42d29304 checkout existed. `fitq/budget/` is byte-identical between `98378b8` and `42d29304` except a 4-line `automap.py` change, so it is a valid 42d29304 sensitivity baseline. The c3dcb3ed sensitivity.json has sha256 `c5656e71…`.

The calibration manifest has no `row_is_unbroken`, so the unbroken-row prioritisation is a no-op here. The measured delta comes only from three changes: sublayer-isolated attn/mlp anchor map KL, the direct L0/L1 KL cap, and the max-gap (>8 layers) anchor closure.

## Sensitivity delta (c3dcb3ed vs 42d29304; per-unit KL at the 4-bit probe, summed)

| Sublayer | 42d29304 | c3dcb3ed | Ratio |
|---|---|---|---|
| attn (GDN `linear_attn`, `self_attn`, HC mixers, PLE) | 0.4043 | 0.2896 | **0.72×** |
| mlp (routed experts and shared expert) | 0.3641 | 0.4096 | **1.12×** |
| Total | 0.7685 | 0.6992 | 0.91× |

- **Direct-KL cap:** every L0/L1 unit dropped about 3–4× (for example `L1.linear_attn.in_proj_qkv` 0.0217 → 0.0053). The earlier chaotic early-layer double-counting is gone.
- **Anchor-gap closure:** new full-attention-regime anchors moved interpolated layer gains: L11 6.53 → 9.03, L15 3.15 → 5.32, L19 4.00 → 8.36 and L23 0.50 → 0.69. Other layers are within ±10%.
- **Sublayer isolation:** units moved in both directions. The median unit ratio is 1.37× (p10 0.65×, p90 5.4×). The largest increases are L15 and L33 MLP units (about 21–28×), which were previously diluted by an attn-side RMS spike.

## Bit-allocation plan delta (`fitq plan --bpw`, same c3dcb3ed planner, only the sensitivity input differs)

| Plan | Groups | Groups changed | Expert width mix (t2 / t2.5 / t3 / t3.5 / t4 / t5) | `linear_attn` plain8 / t6 / t5 / t4 | Low-bit params | Active read 1u |
|---|---|---|---|---|---|---|
| 4.00 base | 16,822 | – | 130 / 1281 / 1850 / 4273 / 5663 / 3179 | 39 / 19 / 2 / 0 | 5.05 G | 2.598 GB |
| 4.00 c3 | 18,862 | 6,960 (41%; 6,873 mlp, 87 attn) | 362 / 2238 / 2125 / 3456 / 5550 / 4676 | 15 / 33 / 9 / 3 | 4.76 G | 2.437 GB |
| 3.50 base | 16,567 | – | 463 / 3483 / 2969 / 4003 / 4110 / 1106 | 24 / 29 / 7 / 0 | 10.95 G | 2.426 GB |
| 3.50 c3 | 17,842 | 7,012 (42%; 6,927 mlp, 85 attn) | 574 / 3344 / 2125 / 3682 / 5783 / 1898 | 8 / 31 / 14 / 7 | 10.00 G | 2.295 GB |

Size and VRAM are identical by construction (4.00 bpw: 39.38 GB disk, 16.90 GiB text VRAM; 3.50 bpw: 37.25 GB, 14.92 GiB). With c3dcb3ed the planner polarises the experts: more experts go to t5 and to t2/t2.5, with fewer in the middle. It also frees bits from GDN `linear_attn` (plain8 groups drop 39 → 15 at 4.00 bpw) and from attention. Each plan's `predicted_damage_proxy` is computed under its own sensitivity doc (4.00: 0.0727 vs 0.2038; 3.50: 0.1374 vs 0.3893), so the two cannot be compared directly.

## Why HOLD rather than KEEP

This run did not measure real KL or top-1 against BF16. Each 35B-A3B FITQ conversion takes about 5.5 h on GB10 (Item #40), and an A/B needs two conversions plus `fitq eval`. That was outside this item's iterate budget after the 5.2 h sensitivity sweep. The plan shift is large: 41% of groups change, and the GDN `linear_attn` loses most of its plain8 protection. So the c3dcb3ed allocation must not replace the shipped 4.00/5.00 bpw maps until a measured A/B confirms it.

**Follow-up (next idle FITQ Spark):** convert 4.00 bpw from `plans/base_4.00` and from `plans/c3_4.00` on the patched c3dcb3ed checkout, with `t2` pinned to `keep1024` and `--rot-in-max 4096`. Then run `fitq eval` against local BF16 and KEEP c3 only if KL and top-1 are no worse. Both width maps and the c3 sensitivity.json are kept on DGX Spark #5 under `~/runs/20261204-item180-fitq-c3dcb3ed/` (hashes in `logs/plans.sha256`).

## Notes

- Isolated checkout at `~/runs/20261204-item180-fitq-c3dcb3ed/{fitq,control}`. DGX Spark #5's existing `~/fitq` checkout and the `20261204-fitq-shared` artefacts were only read.
- All DGX Spark #5 work ran through `tools/gpu_run.py run --lease-epoch 7 --profile iterate`.

## Files

- `logs/`: apply-check and upstream log, golden check, Gate 4.2 report, sensitivity rc and memguard logs, `sensitivity_plan_compare.json`, `plan_summaries.json`, `plans.sha256`.
- `scripts/`: `s1_setup.sh` (clone and apply check), `s2_gate.sh` (patch, golden, Gate 4.2), `s3_sens.sh` (sensitivity and plans), `cmp.py` (comparison).
