# Internal run Cell 1 + sm_121 c=1 speed (DGX Spark #5, GB10, FITQ 6.00)

Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai). Date 2026-12-06. Lane tensorfold-fitq.

## Inputs (sha256, bytes)
- TensorFold 0892d1ae `f6ebf6bb8981ac621fac8ec291e730ee0629c62eb59f88374a5b6305682fec82`, 182236304
- stock 76055ac6 `5577a1242c5b8f7b51771752f6c0c99ea1f61b6e878ce34beb54d399f65c7b76`, 182445760
- FITQ 6.00 pack `7f11e5a3af95a1c2c2de1c0e350dd1f471f0d9ed28ef0325f27245d9a6e80c01`, 48431239424
- DFlash2 drafter `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2`, 455691840

## Cell 1: strict exact-ID DF2-vs-plain panel (0892d1ae)
Internal run harness, default env (TF_* unset), --context 16384 --parallel 8 --no-thinking --prompt-cache-gib 0, arms A1/B1/B2/A2 cold,
78 streams/arm (c=1 6, c=4 24, c=8 48), 400 IDs each. Result: B1+B2 vs A1 156/156 exact, A2 vs A1 78/78, total 234/234 (93,600 IDs), 0 splits.
Informational agg decode tok/s (8K ctx, medians) A1/B1/B2/A2: c=1 48.87/64.56/67.10/48.96; c=4 80.56/87.54/87.46/80.54; c=8 93.14/94.82/94.68/93.33.
Files: `cell1/abba-summary.json`, `cell1/abba-*.json`.

## sm_121 c=1 speed, 4 workloads (speed_receipt.py, 8192 ctx, 3 reps, 256 tok, greedy, calibrated prompts, cold ABBA per mode: stock,new,new2,stock2)
Median stream tok/s, mean of the two arms per binary; new = 0892d1ae, stock = 76055ac6.

| mode | workload | stock | new | new vs stock |
|---|---|---|---|---|
| plain | prose | 49.30 | 49.12 | -0.36% |
| plain | code | 49.18 | 49.38 | +0.40% |
| plain | conv | 49.19 | 49.10 | -0.17% |
| plain | structured | 49.16 | 49.14 | -0.06% |
| DF2 | prose | 60.22 | 60.27 | +0.07% |
| DF2 | code | 73.97 | 74.00 | +0.03% |
| DF2 | conv | 63.08 | 63.11 | +0.04% |
| DF2 | structured | 58.27 | 58.22 | -0.09% |

Flat (within +-0.4%) on all workloads. Files: `speed/speed-summary.json`, `speed/<mode>-<arm>.json`.

## Caveats
- **Clocks are NOT stock**: `gpu-clock-2200.service` (nvidia-smi -lgc 300,2200, set by Niklas on the host) is active on DGX Spark #5; see `cell1/clock_state.*.json`, `speed/clock_state.*.json` (`stock: false`). Untouched by us.
- The first speed attempt hung on a pgid-path bug in speed.sh (server stop looked in the wrong dir). plain-stock (first cold arm) completed and was kept; its server was killed by hand, so it has no `*-server.summary.json` or `.gpu.stop`. The other 7 arms ran after the fix (`speed/guarded.sh`, `all2.sh`).
- Prefix-cache off, memguard 2.5/4s/1.0, 0 memguard triggers in all arms that have summaries.

Local paths and host names were replaced with placeholders.
`all.sh` was sanitized after the run; sha256 of the original file: `24d32dfa07b391ada1ff3b9863952579843230a148238d1115421fbb8a508ee8`.
`all2.sh` was sanitized after the run; sha256 of the original file: `4f574bdf6b49234d6f7d77fe900822d0b988139a92f409631c5cb22b5768078b`.
`cell1/abba.py` was sanitized after the run; sha256 of the original file: `e49d031e6499840454d96f09a89c991d545b058279ef998e360c80782e78d67c`.
`cell1/gates.py` was sanitized after the run; sha256 of the original file: `562aa372cff09cab7bcc3fe91d0e07bafcc9a379cc373a58745998f1da7a4914`.
`cell1/guarded.sh` was sanitized after the run; sha256 of the original file: `230533da05e6437f3b1cbe4f5ec95ad542aadbd6d347ae173e592bbc417da919`.
`cell1/prompts.py` was sanitized after the run; sha256 of the original file: `ba929a9c5fe5444a17ce7524d23ffb5ca2d7c925dd5c975516269420028b6154`.
`cell1/run.sh` was sanitized after the run; sha256 of the original file: `2358261afeb58cb0ab3300677468e2a7083523d288800460277d00e0074f9487`.
`speed/guarded.sh` was sanitized after the run; sha256 of the original file: `230533da05e6437f3b1cbe4f5ec95ad542aadbd6d347ae173e592bbc417da919`.
`speed/speed.sh` was sanitized after the run; sha256 of the original file: `2005bb5e4c7caa9af074a595d0e7d2560a1fa863e5e27748c25b21c0f811f4f7`.
