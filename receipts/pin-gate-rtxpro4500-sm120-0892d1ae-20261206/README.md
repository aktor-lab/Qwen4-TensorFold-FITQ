# Internal run: sm_120 gate on the pin candidate 0892d1ae (RTX PRO 4500 box, RTX PRO 4500 32 GB)

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai), equal co-authors.

## What was tested

| | |
|---|---|
| Candidate | private lab engine `fix/fitq-parity-verify-on-metal` **0892d1ae13a19aee11027afffa2ae30029421f54** = eac0408d + cherry-pick -x a0e1fc3b (→15cae87e) + 8ffeb235 (→0892d1ae). Clean, no conflicts; range-diff differs only in the "(cherry picked from)" lines; `git diff 76055ac6 8ffeb235` and `git diff eac0408d 0892d1ae` are byte-identical (patch-id 1741db39). |
| Stock reference | 76055ac6e318e0d630b9c8f12d1f575691ea5372 |
| Build | `zig build native -Doptimize=safe -Dnvcc=<nvcc> -Dsm=120`, built CPU-only on RTX PRO 4500 box (zig 0.17.0, nvcc 13.4) |
| sha256 cand sm_120 | dec2f1f11a536e655c61b2a628d2324d110a093a51f6185be8f2c43e9728cff6 (188,419,328 B) |
| sha256 stock sm_120 | 39f02f5dafaa681eafbdb1b1f25a17d1e3669e36cfc119d56c01fbd44089ddb3 (188,409,008 B) |
| sha256 cand sm_121 | f6ebf6bb8981ac621fac8ec291e730ee0629c62eb59f88374a5b6305682fec82 (182,236,304 B; DGX Spark #1 cores 12-19, nvcc 13.0) |
| Note | First sm_120 builds were made on RTX PRO 6000 box (Xeon, nvcc 13.1: head 144e507b…, base 42b1abba…). zig's `native` CPU target makes them SIGILL on RTX PRO 4500 box's Ryzen 9 5900X, so both were rebuilt on RTX PRO 4500 box. Not used for any measurement. |
| Drafter | DFlash2 FITQ 6.00bpw drafter.fitq 47406efe… |
| clock_state | stock: power limit 200 W = default 200 W, max SM 3090 MHz, no locks (artifacts/preflight-start.json). Observed SM 2362–2835 MHz. No clock/power setting touched. |
| Host | TF_FLASHNEXT_PLE_HOLD=mapped, guarded.sh + memguard (2.5 GiB / 4 s / 1.0 GiB), desktop-gpu admission wrapper; memguard triggers 0 on every server. |

Packs:

| Pack | model.fitq sha256 | size | source |
|---|---|---|---|
| 4.00 | 4067a980… | 40,005,459,712 B | public HF pack (fitq_stats.json absent) |
| 5.00 | 33846eb9… | 44,169,242,560 B | public HF aktor-lab/Qwen4-35B-A3B-FITQ-5.00bpw rev a00fb3e3, all sibling files |
| 6.00 | 7f11e5a3af95a1c2c2de1c0e350dd1f471f0d9ed28ef0325f27245d9a6e80c01 | 48,431,239,424 B | Internal run 6.0 build on DGX Spark #5, sha256 verified after copy |

## Strict drafts-vs-plain panel (splits)

Cold A1 plain → B1 DF2 → B2 DF2 → A2 plain; 8,192 input IDs, 400 output IDs; `--context 16384 --parallel 8 --no-thinking --prompt-cache-gib 0`; TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS unset. Each cell compares b1/b2/a2 to a1 and b2 to b1.

| Pack | c=1 | c=4 | c=8 | total | splits |
|---|---|---|---|---|---|
| 4.00 | 18/18 | 72/72 | 144/144 | 234/234 | **0** |
| 5.00 | 18/18 | 72/72 | 144/144 | 234/234 | **0** |
| 6.00 | — | — | — | not run | does not load at 16384×8 on 32 GB (below) |

## Identical outputs vs stock 76055ac6

Prompts: the 6 launcher token_check prompts (private recipe repo feat/launcher-on-release-source f5a9ae8f) and the 11 aktor-verify v0.1.6 prompts (warm-up, decode code/prose, 8 sanity). README quick-start server, default thinking for token_check; returned token IDs compared.

| Pack | mode | token_check | aktor-verify | all |
|---|---|---|---|---|
| 4.00 | DF2 | 6/6 | 11/11 | 17/17 |
| 4.00 | plain | 6/6 | 11/11 | 17/17 |
| 5.00 | DF2 | 6/6 | 11/11 | 17/17 |
| 5.00 | plain | 6/6 | 11/11 | 17/17 |

4.00 was also 17/17 against the current pin 6e5ec0bd in both modes.

## Cost (4.00, cand vs stock, ABBA c1 → s1 → s2 → c2, pooled median aggregate decode tok/s)

| mode | c | cand | stock | Δ | stock arm gap | within spread | mismatches vs panel A1 |
|---|---|---|---|---|---|---|---|
| plain | 1 | 115.63 | 114.74 | +0.77% | 3.61% | yes | 0 |
| plain | 4 | 182.38 | 186.81 | −2.37% | 3.64% | yes | 0 |
| plain | 8 | 220.10 | 219.01 | +0.50% | 0.84% | yes | 0 |
| DF2 | 1 | 156.62 | 156.31 | +0.20% | 0.28% | yes | 0 |
| DF2 | 4 | 194.62 | 191.89 | +1.42% | 8.18% | yes | 0 |
| DF2 | 8 | 216.84 | 213.08 | +1.76% | 2.97% | yes | 0 |

TTFT at 8K, c=1: plain 1.216 vs 1.220 s, DF2 1.228 vs 1.228 s.

Prefill on the quick-start server (132096×1), ABBA:

| prompt | cand TTFT | stock TTFT | Δ | cand tok/s | within spread |
|---|---|---|---|---|---|
| 8,192 | 1.2225 s | 1.2235 s | −0.09% | 6,701 | yes |
| 131,072 | 20.235 s | 20.243 s | −0.04% | 6,478 | no: the stock gap is only 5 ms; the candidate is faster |

Cost was measured on 4.00 only. 5.00 had panel and reference runs only, and 6.00 did not load.

## Stalls and memory (stall = sample < 0.85 × median of the same prompt set over the mode's 8 arms)

memlog.py (1 s: si, so, bi, swpd, free, available, cached) and `vmstat -n -t -w 1` ran with every sample, with wall-clock timestamps. Each stall is joined to its decode window.

4.00, arms per mode = panel ×2, c1, s1, s2, c2, warm-c, warm-s:

| mode | arm (engine) | stalls / samples |
|---|---|---|
| plain | panel-a1 (cand) | 2/18 |
| plain | panel-a2 (cand) | 2/18 |
| plain | c1 (cand) | 1/18 |
| plain | s1, s2 (stock), c2 (cand), warm-c, warm-s | 0/18 each |
| DF2 | panel-b2 (cand) | 2/18 |
| DF2 | s2 (stock) | 1/18 |
| DF2 | panel-b1, c1, c2 (cand), s1, warm-c, warm-s | 0/18 each |

Totals: candidate 7/180, stock 1/108; warm pair 0/72.

| stalled sample | tok/s | median | si KiB | so KiB | bi KiB | min avail GiB |
|---|---|---|---|---|---|---|
| plain panel-a1 c1 prose r0 | 92.5 | 113.8 | 4 | 0 | 23,847 | 21.52 |
| plain panel-a2 c1 prose r0 | 94.0 | 113.8 | 8 | 0 | 23,383 | 21.30 |
| plain panel-a1 c1 prose r1 | 96.9 | 114.7 | 16 | 0 | 20,173 | 21.47 |
| plain panel-a2 c1 prose r1 | 93.8 | 114.7 | 0 | 0 | 19,969 | 21.46 |
| plain cost-c1 c4 structured r0 | 140.8 | 188.6 | 68 | 0 | 20,645 | 21.48 |
| DF2 panel-b2 c1 prose r1 | 114.2 | 134.4 | 44 | 0 | 30,210 | 20.67 |
| DF2 panel-b2 c4 structured r0 | 141.8 | 187.4 | 24 | 0 | 43,865 | 19.21 |
| DF2 stock-s2 c4 prose r0 | 119.4 | 181.1 | 4 | 0 | 78,224 | 19.97 |

Swap was flat at 11.9 GiB with swap-out 0 in every window, stalled or not. Swap-in was at most 68 KiB per window. Median block-in in stalled windows (plain 20.6 MB, DF2 43.9 MB) is no higher than in normal windows (27.8 MB, 41.8 MB).

The stalls cluster in the first four panel servers, which ran 8–15% slow at c=1 on all workloads. Those windows had slightly higher iowait (1.0–1.6 vs 0.4–0.8) and about 1.5 GiB less page cache. Swap is ruled out; the cause is not established.

Warm pair: one cand/stock pair per mode was run straight after the others with nothing else loaded, and it had 0 stalls. The map pre-read (warmmaps.py) did not run: 37.26 GiB of model.fitq is mapped, which exceeds MemAvailable − 3 GiB. So that pair was warm from earlier runs only, not fully resident, and swap was the same 11.9 GiB with no swap-out.

5.00: 0/72 stalls (panel arms); swap-out 0.

## Loads

| Pack | shape | result |
|---|---|---|
| 4.00 | 16384×8 DF2 | loads: model 19.20 GiB (23.32 GiB at 132096×1) |
| 5.00 | 16384×8 DF2 | loads: model 23.35 GiB; 8 streams, 0.43 GiB each at a 16384-token window |
| 6.00 | 16384×8 DF2 | **does not load**: `tensorfold: --parallel 8 needs 3.44 GiB for its streams at a 16384-token window, and the CUDA memory budget leaves 2.60 GiB: serve --parallel 6, or lower --context` (rc 1, after all weights and the drafter loaded; memguard 0, min MemAvailable 21.93 GiB) |
| 6.00 | 8192×1 plain | loads: model 28.36 GiB; 1 stream, 0.17 GiB at an 8192-token window (fp8 caches), 1.7 GiB left after a 1.0 GiB reserve; prompt passes cut to 4096 rows |

6.00 was measured, not estimated. Its strict panel needs 8,192 + 400 tokens at --parallel 8, so it cannot run at the gate shape on 32 GB. Per instructions, the copy was deleted after the load test, so 6.00 has no panel or reference result on sm_120.

## Harness notes

- The first 5.00 download used a fixed file list that missed the `.py` sidecars. The loader refused the pack: `FITQ file refused: meta.source_files['encoding_qwen4.py']: missing beside the weights file`. That was a harness error, not an engine one. It was redone with the full HF sibling list (job2.sh), and all 5.00 results above come from the redo.
- Disk: one pack at a time on ./qwen4-basalt, never below 60 GB free (lowest was 71 GB); each copy was deleted after use.

## Files

- `harness/`: run.sh (phases), job.sh (4.00), job2.sh (5.00 redo + 6.00), gates.py, refprompts.py, compare_ref.py, cost.py, prefill.py, abba.py, counts.py, stalls.py, memlog.py, warmmaps.py, guarded.sh
- `artifacts/run-4p00`, `run-5p00`, `run-6p00`: per-arm JSON, server summaries, memlog, vmstat and clocks (logs gzipped); `status.log`; `preflight-start.json`; `build-rtxpro4500.log`

Local paths and host names were replaced with placeholders.
`harness/abba.py` was sanitized after the run; sha256 of the original file: `e9e2c8d37a08244da3127b126bb619e58bec73aecea4275b419810067f7379c4`.
`harness/compare_ref.py` was sanitized after the run; sha256 of the original file: `55155918db812c37bf1c3b3b732396051ccc02947403f44b7d2cbcc0951a7ec7`.
`harness/cost.py` was sanitized after the run; sha256 of the original file: `5b6596cf972883f1c18599bd51cac01a6101698a13753db3917dd08a33c455d5`.
`harness/counts.py` was sanitized after the run; sha256 of the original file: `b57a2f4adfee844398e751f47b9fb974e1582bdf139468ec0ee03d9f6f0c44bf`.
`harness/gates.py` was sanitized after the run; sha256 of the original file: `26733089e4a129e91f567c1c554f12bdbfd306d9936459fa35a51214d62eff40`.
`harness/guarded.sh` was sanitized after the run; sha256 of the original file: `b4d09364dcfe564bd459ba2e8fb8b32329631eebfb2b91027a67c5459f3a2bf7`.
`harness/job.sh` was sanitized after the run; sha256 of the original file: `a163d638bca0eee288a48c34df5a7a7dd6ddacce249a5f06460398b67d616475`.
`harness/job2.sh` was sanitized after the run; sha256 of the original file: `409ad63b25469a815d4701fd06b47fdf8d0371b83ec67b61ac2f14b2593a89c5`.
`harness/memlog.py` was sanitized after the run; sha256 of the original file: `e85bf3a2f540ccbd313050cab0f9173982367a37cda606489edff0872accc2ce`.
`harness/prefill.py` was sanitized after the run; sha256 of the original file: `3a0d6e22958c60ffdb774aa5a918188363d6c2d6a1617657ba32740e82b8d948`.
`harness/prompts.py` was sanitized after the run; sha256 of the original file: `ba929a9c5fe5444a17ce7524d23ffb5ca2d7c925dd5c975516269420028b6154`.
`harness/refprompts.py` was sanitized after the run; sha256 of the original file: `7d6704742b8e142256d8ec85cf5bbb3c50ce98335ddbfc96a7d581594bcf94f1`.
`harness/run.sh` was sanitized after the run; sha256 of the original file: `d23bd6a975f92ddfa7bbf6c369205eeaca80e855b5ab56e7c007ab28514a5f93`.
`harness/splitdiag.py` was sanitized after the run; sha256 of the original file: `12c299b6ee661ac09968bdec49b9bbf1fb842bd9dc00d89a01d63a8a42c54b35`.
`harness/stalls.py` was sanitized after the run; sha256 of the original file: `e69cc02138921f3ff67484973c57fcc7ee360a7a9c5c7caa97e5634aafc889dd`.
`harness/warmmaps.py` was sanitized after the run; sha256 of the original file: `1af0e59b16b7d88f14077559b756c595e58c4909995d0a54bb01c7fbe0f8d62e`.
