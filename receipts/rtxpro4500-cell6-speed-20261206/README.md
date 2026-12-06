# Internal run: RTX PRO 4500 box (RTX PRO 4500 32 GB, sm_120) Cell 6 + c=1 4-workload speed

Equal co-authors: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai). Candidate 0892d1ae vs stock 76055ac6, stock clocks/power (200 W default, max SM 3090 MHz, nothing touched), every server under `desktop-gpu --timeout` + memguard (0 triggers), default env, `--prompt-cache-gib 0`.

## Cell 6: FITQ 6.00 (7f11e5a3), plain only, `--context 8192 --parallel 1 --drafter off --no-thinking`
Greedy, 400 output IDs, 10 prompts (6 short chat prompts + 4 workloads at 7424 input IDs). 0892d1ae vs 76055ac6: **10/10 streams identical, 4000/4000 token IDs** (`cell6-summary.json`, `cell6-*.json`). Both binaries load and decode.

## c=1 speed: FITQ 4.00 (4067a980), 8192-ID prompt, 400 IDs, 2 reps/workload, ABBA c1 s1 s2 c2 (`--context 16384 --parallel 8`)
Pooled medians (tok/s). Arm medians c1 / s1 / s2 / c2.

| mode | workload | 0892d1ae | 76055ac6 | delta | arm medians |
|---|---|---|---|---|---|
| plain | prose | 110.17 | 110.18 | -0.00% | 110.17 / 110.05 / 110.18 / 110.30 |
| plain | code | 112.17 | 112.94 | -0.69% | 112.85 / 112.94 / 112.90 / 111.89 |
| plain | conv | 111.84 | 112.72 | -0.78% | 112.72 / 112.73 / 112.64 / 111.67 |
| plain | structured | 115.98 | 116.33 | -0.30% | 116.27 / 116.18 / 116.33 / 115.80 |
| DF2 | prose | 127.84 | 128.09 | -0.19% | 127.80 / 128.09 / 127.95 / 127.98 |
| DF2 | code | 159.39 | 159.67 | -0.17% | 159.30 / 159.72 / 159.56 / 159.57 |
| DF2 | conv | 154.80 | 155.02 | -0.14% | 154.80 / 155.21 / 154.93 / 155.10 |
| DF2 | structured | 175.93 | 175.74 | +0.11% | 175.56 / 175.63 / 175.81 / 175.98 |

All non-reference arms (s1, s2, c2 per mode) are ID-identical to c1 (0 mismatches, `speed-summary.json`). The candidate is flat within about 0.8 percent at c=1 on sm_120 (plain -0.00 to -0.78%, DF2 -0.19 to +0.11%); no speed gain.

## Digests (sizes in bytes)
- 4.00 pack model.fitq 4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a, 40005459712
- 6.00 pack model.fitq 7f11e5a3af95a1c2c2de1c0e350dd1f471f0d9ed28ef0325f27245d9a6e80c01, 48431239424
- DFlash2 drafter 47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2, 455691840
- 0892d1ae binary dec2f1f11a536e655c61b2a628d2324d110a093a51f6185be8f2c43e9728cff6, 188419328
- 76055ac6 binary 39f02f5dafaa681eafbdb1b1f25a17d1e3669e36cfc119d56c01fbd44089ddb3, 188409008
- clock_state: `speed-clock_state.txt`, `clock_state.txt`, per-arm `*.gpu.start|stop`, `*.clocks`: power limit 200 W = default, SM boosts to about 2.8 GHz under load, no locks.

Notes: the 6.00 pack was copied with chunked dd (rsync dropped over the WAN link) and sha256-verified after the copy. Sidecars as in internal run (tokenizer.json / chat_template.jinja from the 4.00 pack). Harness in `harness/` (g410.py on the internal run gates.py).

Local paths and host names were replaced with placeholders.
`harness/g410.py` was sanitized after the run; sha256 of the original file: `70e91c0b9adfd6a9e1d5333983257cf40a9f824f206db24ddb434ada6791b537`.
`harness/gates.py` was sanitized after the run; sha256 of the original file: `26733089e4a129e91f567c1c554f12bdbfd306d9936459fa35a51214d62eff40`.
`harness/prompts.py` was sanitized after the run; sha256 of the original file: `ba929a9c5fe5444a17ce7524d23ffb5ca2d7c925dd5c975516269420028b6154`.
`harness/run410.sh` was sanitized after the run; sha256 of the original file: `9188f086df2b1072d427f6b820aac0597e4e7dc1c57bc5978b807ddf4bce3286`.
