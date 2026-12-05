# Internal run · FITQ packs load without fitq_stats.json (DGX Spark #2 GB10 + sm_120 build)

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai), equal collaborators.

**PASS.** TensorFold `76055ac6` lets a FITQ pack load when `fitq_stats.json` is missing, and still checks it when it is present. Greedy output is identical to the pinned `dd2cfe0a` on GB10 (plain and DFlash2, c=1 and c=8). Plain decode speed is unchanged. A pure Hugging Face download of `aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw`, which has no `fitq_stats.json`, loads and passes `token_check.py` and `verify.sh` (aktor-verify 0.1.5). `dd2cfe0a` refuses the same folder.

## Change

`76055ac6e318e0d630b9c8f12d1f575691ea5372` is one commit on top of `dd2cfe0adf2ac88ab8be72b4635506692e00254e`. It is a loader-only change with no CUDA changes (private branch).

- `zig/src/core/fitq_payload.zig` now has `optional_source_files = {"fitq_stats.json"}`. The engine never reads that file to load. A listed optional file that is missing is skipped and left out of `File.source_files`.
- If `fitq_stats.json` is present, it still goes through the size check and the full-file sha256 check, so a wrong copy is still refused with `SourceFileMismatch`.
- Any other missing source file is still refused with `SourceFileMissing`. The message now ends with `(only fitq_stats.json may be absent)`.
- `zig/src/core/fitq_test.zig` adds one test covering four cases:
  - present and matching: loads
  - present but wrong (same size with different bytes, and a different size): refused
  - missing: loads
  - another source file (`tokenizer.json`) missing: refused, and the message names the optional files
- `fitq_fixture.zig` gains `folderWith` to write arbitrary source files.

## Build and unit tests

| Arch | Host | Toolchain | Binary | sha256 |
|---|---|---|---|---|
| sm_121 (aarch64) | DGX Spark #2 | Zig 0.17.0, nvcc 13.0 | `76055ac6` (new) | `5577a1242c5b8f7b51771752f6c0c99ea1f61b6e878ce34beb54d399f65c7b76` |
| sm_121 (aarch64) | DGX Spark #2 | Zig 0.17.0, nvcc 13.0 | `dd2cfe0a` (old) | `5dfa4afcb2908d155d66bbbfa72d50223ddc162449e708abfb4dfed5cdf607a6` |
| sm_120 (x86_64) | RTX PRO 4500 box | Zig 0.17.0, nvcc 13.4 | `76055ac6` (new; separate build for `test-fitq` only) | `5930d489cbe9b7698f57cefd366302f45d1b4a72a3fbab8dd97deaa6e42294f3` |

Every binary in this table was built with `zig build native -Doptimize=safe -Dnvcc=<nvcc> -Dsm=<sm> -p out`. Fresh builds are not byte-reproducible. The sm_120 row is a separate build used only for `test-fitq` here; the sm_120 parity and speed gate ran binary `6e5ec0bd…`, built without `-Dnvcc` ([RTX PRO 4500 receipt](../fitq-optional-stats-rtxpro4500-sm120-20261205/README.md)), and that is the sm_120 hash in `ENGINE_PIN.json`.

- **`zig build test-fitq`**: 123/129 passed with 6 skipped, on both sm_121/aarch64 and sm_120/x86_64. `dd2cfe0a` gives 121/127. The new test runs once under each of the two test roots, which accounts for the +2. [DGX Spark #2 log](build/test-fitq-new.log) · [RTX PRO 4500 box log](sm120-build/test-fitq-new.log)
- **Broad `zig build test`** (DGX Spark #2, sm_121): it fails on both commits, with the **identical** 50-line failure set. The failures are Metal `fitq_seam` compile errors, the Qwen4 attention host `.cpp`, `xpu_store`, `kernel_symbols`, the CUDA keep/startup tests and the Qwen3.5 launch scan. The only difference is +1 passing test in two test runs, which is the new test. [old failure set](build/fails-old.txt) · [new failure set](build/fails-new.txt)
- On RTX PRO 4500 box the broad suite needs more than the host's 6 GB of free disk. It was stopped there, the cache was removed, and the suite was run on DGX Spark #2 instead.

## Greedy parity vs dd2cfe0a (DGX Spark #2, GB10)

- **Pack:** the local 4.00 bpw r4096 folder, which includes `fitq_stats.json`, for both binaries.
  - `model.fitq`: sha256 `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a`, 40,005,459,712 B, identical to the HF file.
  - `fitq_stats.json`: sha256 `21bc7975eea2e87935245713d343bee57a7145edaebf1a5de32302360af3005a`, 4,887,055 B.
- **Drafter:** FITQ-6 DFlash2 `drafter.fitq`, sha256 `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2`, 455,691,840 B.
- **Profile:** built-in `stable`, with no registered overrides.
- **Server:** `--context 16384 --parallel 8 --no-thinking --prompt-cache-gib 0`, 2,200 MHz GPU clock limit (`nvidia-smi -lgc`), with memguard set to 2.5 GiB soft / 4 s / 1.0 GiB hard. It had zero trips.
- **Workload:** 8 prompts at 64 tokens and temperature 0. They are the six `token_check.py` prompts plus two fillers, run at c=1 (one at a time) and at c=8 (all at once). The integer token IDs (`tensorfold.token_ids`) are compared.

| Comparison | c=1 equal | c=8 equal | Token IDs per set |
|---|---:|---:|---:|
| new vs old, plain (`--spec 0`, `--drafter off`) | 8/8 | 8/8 | 452 |
| new vs old, plain (second pair) | 8/8 | 8/8 | 452 |
| new vs old, DFlash2 FITQ-6 | 8/8 | 8/8 | 452 |
| old: DFlash2 vs plain | 8/8 | 8/8 | 452 |
| new: DFlash2 vs plain | 8/8 | 8/8 | 452 |

Every server also gave c=8 output equal to its c=1 output on 8/8 prompts. Some replies end before 64 tokens, which is why each set has 452 token IDs.

## Decode tok/s, c=1 (DGX Spark #2, short ABBA)

Each server ran streamed greedy decode: code and prose prompts, 256 tokens, 3 reps each. Tok/s is measured from the first to the last streamed token. The table gives the median of the 6 runs.

| Arm | old `dd2cfe0a` | new `76055ac6` |
|---|---:|---:|
| plain, A1 / B1 | 54.68 | 54.69 |
| plain, B2 / A2 | 54.72 | 54.52 |
| plain mean | **54.70** | **54.60** (−0.17%, within run-to-run spread of 53.9–55.1) |
| DFlash2 code (median of 3) | 131.80 | 130.91 |
| DFlash2 prose (median of 3) | 72.91 | 73.16 |

The DFlash2 rows come from one server per binary, with no ABBA. They are given only to show that the drafted path still runs at the same speed. Draft acceptance is identical because the tokens are identical. The change only touches load-time file checks, so decode compute is untouched.

## Launcher gate: pure Hugging Face download, no fitq_stats.json (DGX Spark #2)

- **Download:** `hf download aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw` and `aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw` into a fresh folder. It took 11 min. The folder contains `LICENSE`, `config.json`, `tokenizer.json` and the other HF meta files, and no `fitq_stats.json` ([listing](launcher/hf_folder_listing.txt)).
- **Command:** the README one-liner from private recipe repo PR #2 (`d657bbfb`), run from the download folder:
  `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=8 <tensorfold-native> serve Qwen4-35B-A3B-FITQ-4.00bpw --backend cuda --drafter Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --context 132096 --parallel 1 --host 127.0.0.1 --port 8000`

| Step | Result |
|---|---|
| `dd2cfe0a` on the HF folder | **refused**, rc 1: `meta.source_files['fitq_stats.json']: missing beside the weights file` (`SourceFileMissing`) ([log](launcher/old-on-hf.log)) |
| `76055ac6` on the HF folder | **loads** in 58.3 s, with the full payload check on 33,166 records in 23.0 s ([log](runs/gate-new-hf.log)) |
| `tools/token_check.py` (6 prompts, 128 tokens) | **pass**: 0 bad, 6/6 token-ID sequences equal to `dd2cfe0a` serving the full local pack (with `fitq_stats.json`) on the same one-liner flags ([reference](launcher/token_ref_old_local.json) · [gate](launcher/token_gate_new_hf.json)) |
| `tools/verify.sh --preset dgx-spark` (aktor-verify 0.1.5, wheel sha256 `4f2a24a9…` checked) | **exit 0**: code decode 82.2 tok/s, prose 67.3 tok/s, 8K prefill 2,873 tok/s, TTFT 2.85 s, peak system memory 55.6 GiB, sanity 8/8, weights **verified** (`4067a980`), 100% of the reference ([receipt](launcher/aktor-receipt-2026-12-05-0fdf0708/receipt.json) · [card](launcher/aktor-receipt-2026-12-05-0fdf0708/receipt.png)) |

`verify.sh` passes the pinned `--engine-version dd2cfe0a` from `ENGINE_PIN.json`, so the aktor receipt labels the engine `dd2cfe0a`. The served binary was `76055ac6` (sha256 `5577a124…`). The pin needs to move to the promoted commit before release.

## Files

- [`scripts/`](scripts/): `parity.py` (parity runs, comparisons and c=1 speed), `parity_job.sh`, `launcher_job.sh` and `guarded.sh` (memguard runner).
- [`runs/`](runs/): server logs, per-server parity and speed JSON, comparisons, memguard summaries and clocks.
- [`build/`](build/): sm_121 build logs, toolchain, binary hashes, test-fitq log, and the broad-suite failure sets and log tails.
- [`sm120-build/`](sm120-build/): the sm_120 build log, test-fitq log and binary hash from RTX PRO 4500 box.
- A first launcher attempt failed before loading because the guard wrapper changed directory, which broke the README's relative paths. The wrapper was fixed to run in the download folder and the gate was rerun. The step-0 refusal comes from the first attempt.
