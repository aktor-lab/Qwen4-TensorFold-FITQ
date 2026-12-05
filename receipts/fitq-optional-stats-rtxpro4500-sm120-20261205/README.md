# Internal run · FITQ packs load without fitq_stats.json (sm_120: RTX PRO 4500 32 GB)

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai), equal collaborators.

**PASS.** This is the sm_120 leg of internal run. It complements the GB10 receipt in [`../fitq-optional-stats-gb10-n2-20261205/`](../fitq-optional-stats-gb10-n2-20261205/), which describes the change. TensorFold `76055ac6` gives greedy output identical to the pinned `dd2cfe0a` on this card, plain and DFlash2, at c=1 and c=8. Plain c=1 decode is unchanged. A pure, anonymous Hugging Face download of `aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw`, which has no `fitq_stats.json`, loads on `76055ac6` and passes `token_check.py` and `verify.sh` (aktor-verify 0.1.5). `dd2cfe0a` refuses the same folder.

## Setup

- **Card:** RTX PRO 4500 box, an RTX PRO 4500 Blackwell 32 GB (`sm_120`, 82 SMs), on a host with 31 GB RAM. No clock or power limit configured. Every GPU process ran under `desktop-gpu --timeout` (host guardrail) inside `guarded.sh` (memguard 2.5 GiB soft / 4 s / 1.0 GiB hard).
- **Binaries:** both built here from clean trees with Zig 0.17.0 and nvcc 13.4, using `zig build native -Doptimize=safe -Dsm=120`.

| Binary | sha256 |
|---|---|
| `dd2cfe0a` (old) | `37855331192db1dbdc2dbd3b3053d832eda8988750495fc5147ff77520827a99` |
| `76055ac6` (new) | `6e5ec0bdb6522d41a2086145dc3adb1edeea768c33e5fcd7c3857f8847f531e8` |

  The embedded CUDA images match: all 187 fatbins have equal sizes. The 10 that differ do so in only 6–22 bytes each (per-build IDs).
- **Pack:** an anonymous `hf download` (no token) of `aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw`, which took 11 min.
  - `model.fitq`: sha256 `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a`, 40,005,459,712 B.
- **Drafter:** `aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw`.
  - `drafter.fitq`: sha256 `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2`, 455,691,840 B.
- **Parity pack:** the same HF files (symlinks) plus the private `fitq_stats.json` (sha256 `21bc7975eea2e87935245713d343bee57a7145edaebf1a5de32302360af3005a`, 4,887,055 B). The file was copied from an idle host for the run and deleted afterwards. It is not in this receipt.
- **Profile:** built-in `stable`, with no registered overrides.
- **Host adaptation:** every server ran with `TF_FLASHNEXT_PLE_HOLD=mapped`.
  - By default (`TF_FLASHNEXT_PLE_HOLD` unset, one server process) the engine copies the 20.8 GB n-gram table into anonymous memory; `/dev/shm` is used only by a multi-rank (`--tp 2`) server. The anonymous copy left about 2 GiB of MemAvailable, and memguard stopped two servers in the first attempt ([`attempt1-anon/`](attempt1-anon/)).
  - `mapped` reads the same table bytes from the page cache. It was the same for both binaries, and memguard never triggered again (min MemAvailable 19.6 GiB).

## Greedy parity vs dd2cfe0a

- **Servers:** `--context 16384 --parallel 8 --no-thinking --prompt-cache-gib 0`. The device holds 18.69 GiB of model.
- **Workload:** 8 prompts at 64 tokens and temperature 0, at c=1 and c=8. Integer token IDs (`tensorfold.token_ids`) are compared.

| Comparison | c=1 equal | c=8 equal | Token IDs per set |
|---|---:|---:|---:|
| new vs old, plain (`--drafter off`), pair 1 | 8/8 | 8/8 | 452 |
| new vs old, plain, pair 2 | 8/8 | 8/8 | 452 |
| new vs old, DFlash2 FITQ-6, pairs 1–4 | 8/8 each | 8/8 each | 452 |
| old: DFlash2 vs plain | 8/8 | 8/8 | 452 |
| new: DFlash2 vs plain | 8/8 | 8/8 | 452 |

Every server also gave c=8 output equal to its c=1 output on 8/8 prompts.

## Decode tok/s, c=1

Each server ran streamed greedy decode: code and prose prompts, 256 tokens, 3 reps each. Tok/s is measured from the first to the last streamed token.

| Plain, short ABBA | old `dd2cfe0a` | new `76055ac6` |
|---|---:|---:|
| A1 / B1 (median of 6) | 121.27 | 122.31 |
| B2 / A2 | 121.84 | 122.63 |
| mean | **121.56** | **122.47** (+0.75%, within spread of 117.8–129.0) |

The DFlash2 arms used four servers per binary, in the order new, old, old, new, old, new, new, old. The table gives the mean of per-server medians.

| Workload | old | new | Δ | Server-to-server range |
|---|---:|---:|---:|---|
| code | 279.4 | 276.2 | −1.1% | old 269.8–283.4, new 271.4–281.5 |
| prose | 158.4 | 156.9 | −0.95% | old 151.9–162.2, new 153.5–160.7 |

The first DFlash2 pair alone showed new −4% on prose. The two extra pairs, run in reverse order, brought both workloads within the ±4% spread between servers. The change only touches load-time file checks, and the kernels are identical, so decode is unchanged.

## Launcher gate: pure Hugging Face download, no fitq_stats.json

- **Download folder:** contains `LICENSE`, `config.json`, `tokenizer.json`, `chat_template.jinja` and the other HF meta files, and no `fitq_stats.json`.
- **Command:** the README one-liner from private recipe repo PR #2 (`d657bbfb`), run from the download folder, plus the host's `TF_FLASHNEXT_PLE_HOLD=mapped`:
  `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=8 <tensorfold-native> serve Qwen4-35B-A3B-FITQ-4.00bpw --backend cuda --drafter Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --context 132096 --parallel 1 --host 127.0.0.1 --port 8000`

| Step | Result |
|---|---|
| `dd2cfe0a` on the HF folder | **refused**, rc 1: `meta.source_files['fitq_stats.json']: missing beside the weights file` ([log](launcher/old-on-hf.log)) |
| `76055ac6` on the HF folder | **loads** in 24.2 s at 132,096 × 1 with the FITQ-6 DFlash2 drafter ([log](runs/gate-new-hf.log)) |
| `tools/token_check.py` (6 prompts, 128 tokens) | **pass**: 0 bad, 6/6 equal to `dd2cfe0a` serving the pack with `fitq_stats.json` on the same flags ([reference](launcher/token_ref_old_withstats.json) · [gate](launcher/token_gate_new_hf.json)) |
| `tools/verify.sh --preset rtx-pro-6000` (aktor-verify 0.1.5, wheel sha256 `4f2a24a9…` checked) | **exit 0**: code decode 193.6 tok/s, prose 158.8 tok/s, 8K prefill 6,470 tok/s, TTFT 1.27 s, peak VRAM 27.7 GiB, sanity 8/8, weights **verified** (`4067a980`) ([receipt](launcher/aktor-receipt-2026-12-05-c5e2b11e/receipt.json) · [card](launcher/aktor-receipt-2026-12-05-c5e2b11e/receipt.png)) |

- **Preset:** there is no 32 GB preset yet. `--preset rtx-pro-6000` only selects the 4.00 bpw manifest and pack; it is the same preset internal run installed.
- **Engine label:** `verify.sh` passes the pinned `--engine-version dd2cfe0a`, so the aktor receipt labels the engine `dd2cfe0a`. The served binary was `76055ac6`.

## Files

- [`runs/`](runs/): server logs, parity, speed and comparison JSON, memguard summaries and clocks.
- [`launcher/`](launcher/): the refusal log, token checks, `verify.sh` output and the aktor receipt.
- [`attempt1-anon/`](attempt1-anon/): the first attempt with the default hold. Its first three servers ran, then memguard stopped `new-plain2` and `new-df2`. It is not used for any result.
- Scripts: `rtxpro4500_job.sh`, `parity_job.sh` (with the `GPU_WRAP` hook), `df2b_job.sh`, `df2cd_job.sh`, `parity.py` and `guarded.sh`.
- Hashes and toolchain: `binaries.sha256`, `pack-hashes*.sha256`, `toolchain.txt`, the build logs and `hf-download.log`.
