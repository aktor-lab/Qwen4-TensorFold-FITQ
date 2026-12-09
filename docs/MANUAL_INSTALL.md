# Manual Build, Presets, Apple Silicon & Engine Notes

← Back to [`README.md`](../README.md) · Full benchmarks: [`BENCHMARKS.md`](../BENCHMARKS.md) · Agent checklist: [`AGENTS.md`](../AGENTS.md)

## Which file for which card

| Memory | Pick | Why |
|---|---|---|
| **96 GB** (RTX PRO 6000 Blackwell) | **6.00 bpw + FITQ-6 drafter** for quality; **4.00 bpw + drafter** for peak batched throughput and lower VRAM footprint | On `526fd92a` (stock `600 W / 3,090 MHz`), 4.00 bpw reaches 26,230.1 tok/s 4K prefill (`-12.50%` TTFT), 24,730.3 tok/s 32K prefill (`-10.24%` TTFT), `128K` retrieval in `5.27 s`, and 1,115.3 tok/s `c=64` soak (`df2_c1` 307.2 prose / 523.0 code / 430.7 conv / 449.0 structured); on `34263ee0` matched-suite decode it reached 544.2 tok/s c=1 code / 302.4 prose (DFlash2), 1,535.8 tok/s c=8 code (DFlash2), and 233.1 tok/s c=1 plain (17.05 GiB card-resident); on previous pin `376c1fd8`, 6.00 bpw reaches 298.8 tok/s c=1 code (DFlash2), 1,111.5 tok/s c=16 plain (prose) / 1,100.8 (code), and 1,086.1 tok/s c=8 plain (code) (25.30 GiB card-resident). Either fits 128K context with tens of GB to spare |
| **128 GB unified** (DGX Spark GB10, 121 GiB usable) | **6.00 bpw + FITQ-6 drafter** for quality; **4.00 bpw + drafter** for speed (121.2 tok/s code DF2 on `34263ee0`) | Every tier fits at 128K. Decode is bandwidth-bound, so fewer bits decode faster (`34263ee0` 4.00 bpw: 58.4–63.0 tok/s plain / 121.2 tok/s code DF2 / 95.5 tok/s prose DF2 at `2,200 MHz` GPU clock limit) |
| **32 GB** (RTX 5090, RTX PRO 4500) | **5.00 bpw + FITQ-6 drafter**; 4.00 bpw + drafter for more KV headroom; 6.00 bpw at the explicit context limits below | 5.00 bpw is admitted with `--card-cap 32` at 21.35 GiB card-resident, leaving room for KV. 6.00 bpw (25.30 GiB card-resident) leaves little KV headroom on 32 GB: **RTX 5090** runs it with the drafter at a 147,456-token window; **RTX PRO 4500** runs it at an 8,192-token window, one request at a time, without the drafter. The 6.00 bpw shape of 8 slots × 16K did not load on the RTX PRO 4500 |
| **24 GB** | **4.00 bpw** or **3.50 bpw** | 3.50 bpw is admitted with `--card-cap 24` at 15.12 GiB card-resident (16.69 GiB loaded on device, 17.41 GiB with the drafter). Note the weaker multilingual domain |
| **16 GB** (RTX 5060 Ti, RTX 5070 Ti) | **3.00 bpw** (text-only, `--parallel 1 --no-drafts`) | 13.15 GiB card-resident + 20.8 GB host-backed `int8row` PLE. Verified on a physical RTX 5060 Ti 16 GB at 8K (`TF_FLASHNEXT_CHUNK=256`, `92.51` / `90.56 tok/s`) and 16K (`TF_FLASHNEXT_CHUNK=128`); `32K` and `parallel=4/8` do not fit, and `--vision` is engine-blocked on `376c1fd8d` ([receipt](../receipts/fitq-3p00-df298e22-16gb-serve-20261208/README.md)) |

5.00 bpw has been served on a physical RTX 5090 32 GB ([receipt](../receipts/rtx5090-fitq-5p00-dd2cfe0a-20261205/README.md)), 6.00 bpw on a physical RTX 5090 ([receipt](../receipts/rtx5090-fitq-6p00-0892d1ae-cell3-20261206/README.md)) and a physical RTX PRO 4500 ([receipt](../receipts/rtxpro4500-cell6-speed-20261206/README.md)), and 3.00 bpw on a physical RTX 5060 Ti 16 GB ([receipt](../receipts/fitq-3p00-df298e22-16gb-serve-20261208/README.md)). The remaining 32 GB and 24 GB entries are based on TensorFold's admission check and on the device footprint measured on larger cards.

### Companion files (required)

TensorFold loads a model **folder**, not a bare `.fitq` file:

- **Target folder:** `model.fitq`, `config.json`, **`tokenizer.json`**, **`chat_template.jinja`** and **`tokenizer_config.json`**. Without `tokenizer.json` the server refuses the folder with `UnsupportedModel`. All five files ship in each Hugging Face repo; keep them together.
- **Drafter folder:** `drafter.fitq` **and the sibling `config.json`** in the same directory. TensorFold reads the drafter architecture from `<dir>/config.json`; without it the load fails with `FileNotFound`.

Verify downloads with `sha256sum -c` against the `.sha256` files in each repo (values in the Models table above).

## Install and start

Two commands from a fresh Linux machine with a Blackwell GPU, the NVIDIA driver and CUDA 13.x to a running OpenAI-compatible server. By Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

```sh
git clone https://github.com/aktor-lab/Qwen4-TensorFold-FITQ && cd Qwen4-TensorFold-FITQ
./scripts/install.sh      # checks the machine, builds the pinned engine + libtfgrammar.so, downloads + verifies pack & drafter
./tools/start.sh          # detects the card, starts the server, prints http://127.0.0.1:8000/v1
./tools/verify.sh         # optional, from a second shell: benchmark the running server with aktor-verify
```

**`scripts/install.sh`**

- Checks the machine first and lists everything that is missing in one go: Linux, an `sm_120` or `sm_121` GPU (`nvidia-smi`), CUDA 13.x `nvcc`, Zig 0.17.0, `git`, Python 3.11+, free disk space and the Hugging Face CLI. Without `--nvcc` it looks for `nvcc` in `$CUDA_HOME/bin`, `/usr/local/cuda/bin` and `/usr/local/cuda-13*/bin` before `PATH`, and refuses a CUDA below 13 with a message naming `--nvcc`.
- Never uses `sudo` and changes no system settings. If Zig 0.17.0 is missing it downloads the official release tarball (SHA-256 checked) into `./engine/toolchain`. If the Hugging Face CLI is missing it installs it into `./.venv`. CUDA and the NVIDIA driver need administrator rights, so the script only tells you what to install.
- Fetches TensorFold at exactly the commit in [`ENGINE_PIN.json`](../ENGINE_PIN.json) (`526fd92a`), checks the checked-out commit and builds it with the build line for your card from the manual steps below (a full `scripts/install.sh` run took about 7 to 8 minutes on DGX Spark). Builds are not byte-reproducible (the binary embeds build paths), so the installer never compares your build with the binary SHA-256 values in `ENGINE_PIN.json`: those identify the binaries the release gates ran. It checks the source commit, and you check the result by running it (token check or `tools/verify.sh`, below). `--engine-bin <path>` uses an existing `tensorfold-native` instead; its source commit cannot be checked, so it needs `--allow-unpinned-engine`.
- Builds the grammar library `libtfgrammar.so` beside the engine (`out/native/lib`) with TensorFold's own `zig build grammar` step, from `xgrammar` `v0.2.8` cloned with its submodules into `./engine/toolchain/xgrammar-v0.2.8` (its commit is checked against `ENGINE_PIN.json`). It needs nothing beyond `git` and Zig. **Without this library, structured output (`response_format` `json_object` or `json_schema`, `guided_*`) and tool calls with `tool_choice` `"required"` or a named function are refused with HTTP 400; plain chat works.** `--no-grammar` skips it, and the installer then says at the end what does not work; `--xgrammar <dir>` builds from your own checkout of that tag. With `--engine-bin`, the installer only checks that the library sits in the binary's `../lib` (or beside it) and warns if it does not.
- Downloads the preset's pack and the FITQ-6 DFlash2 drafter with their companion files into `./weights/<pack>/` and checks `model.fitq` / `drafter.fitq` against the SHA-256 in `ENGINE_PIN.json`. It also reads the source-file list from the pack's FITQ header, downloads every listed file and checks each one against the size and SHA-256 in that header, because TensorFold refuses a folder in which one is missing or differs. Files already on disk are verified and reused, never downloaded again. Hugging Face requests and downloads are retried three times with backoff, and a failure prints the real error.
- A plain Hugging Face download is enough: the pinned `526fd92a` loads a pack without the optional `fitq_stats.json`, so the installer skips it when absent from the repo.
- Installs the benchmark tool [`aktor-verify`](https://github.com/aktor-lab/aktor-verify) at the tested version `0.1.6` into `./.venv`, after checking the wheel against its pinned SHA-256. `--skip-aktor-verify` installs everything else without it.
- Paths are yours to choose: `--engine-dir`, `--weights-dir`, `--model`, `--venv`, `--nvcc`, `--zig` (or the `FITQ_*` environment variables in `--help`). `--dry-run` prints every step without doing it.

**`tools/start.sh`** picks the preset for the detected card (or `--preset <name>`), checks the engine binary and the pack folders, and runs `tensorfold-native serve` with the preset's flags. Default serving keeps thinking ON, prefix caching ON, and passes `--kv-cache fp8` explicitly (8-bit FP8 KV cache is active across all presets; override after `--`, for example `-- --kv-cache bf16`). Pass `--bench` to append `--no-thinking --prompt-cache-gib 0` for cold benchmark runs matching the receipts. Only the paths come from your machine; if a `--model` folder has a different name than its pack, `--name <pack name>` is added so the served model id stays the pack name. Flags after `--` are appended and printed as additions. `--dry-run` prints the command, `--list-presets` shows what is covered. If `libtfgrammar.so` is not in the engine binary's `../lib`, beside it or on `LD_LIBRARY_PATH`, `start.sh` warns that structured output and forced tool calls will return HTTP 400. It starts a binary that `scripts/install.sh` built from the pinned commit; any other binary needs `--allow-unpinned-engine`. On hosts with `< 48 GiB` total RAM, `tools/start.sh` automatically sets `TF_FLASHNEXT_PLE_HOLD=mapped` (unless `TF_FLASHNEXT_PLE_HOLD` is already set in the environment; set `TF_FLASHNEXT_PLE_HOLD=anon` to override) to keep the ~20.8 GB PLE table in page cache and prevent OOM kills on 32 GB hosts.

**`tools/verify.sh`** runs the installed `aktor-verify` against the running server with this repo's manifest for the preset's pack (`aktor/qwen4-fitq-<bpw>bpw.aktor.json`), the pinned engine version (`526fd92a`) and the `model.fitq` the server loaded. Before the benchmark it sends one structured-output request (`response_format` `json_schema`) and prints `Structured output OK` with the reply; if the server refuses it or the reply does not match the schema (usually a missing `libtfgrammar.so`), it stops with exit code 2 and does not run `aktor-verify`. It writes `./aktor-receipt-<date>-<id>/receipt.json` (SHA-256 sealed) and `receipt.png`, fully local. Use the same `--preset`, `--port` and `--model` as for `start.sh`.

**Token check (`tools/token_check.py`)** checks your build and launch: it sends six fixed prompts at temperature 0 and compares the integer token IDs of two runs. Serve the manual launch command for your card, run `python3 tools/token_check.py --label documented --out documented.json`, stop it, start `./tools/start.sh`, then run `python3 tools/token_check.py --label preset --reference documented.json --out preset.json`. It must end with `"pass": true` (6/6 prompts equal).

### Presets

Presets ship in [`configs/presets/`](../configs/presets/):

| Preset | Card | Pack + drafter | Context × streams | Pack download |
|---|---|---|---|---|
| `dgx-spark` (default on GB10) | DGX Spark GB10 (`sm_121`) | 4.00 bpw + FITQ-6 DFlash2 | 132,096 × 4 | available |
| `dgx-spark-quality` | DGX Spark GB10 (`sm_121`) | 6.00 bpw + FITQ-6 DFlash2 | 16,384 × 8 | available |
| `rtx-pro-6000` (default on 96 GB `sm_120`) | RTX PRO 6000 Blackwell 96 GB (`sm_120`) | 4.00 bpw + FITQ-6 DFlash2 | 132,096 × 4 | available |

**Default serving baseline across all presets:**

- **Prefix caching ON** and thinking ON (pass `--bench` to `./tools/start.sh`, or `--no-thinking --prompt-cache-gib 0`, for cold benchmark runs)
- **Paged shared KV pool** across concurrency lanes (`core.kv_pool` / `cuda_kv_arena`, automatic in-engine)
- **8-bit FP8 KV cache** (`--kv-cache fp8`)
- **128K context (`132,096 × 4`)** on RTX PRO 6000 & DGX Spark (`32K × 2` on 32 GB 5.00 bpw; `8K`/`16K` text-only on 16 GB 3.00 bpw)
- **FITQ-6 DFlash2 speculative decoding ON** by default (`sms > 112` `rowcost` / `plain_streams=9` on RTX PRO 6000 & RTX 5090, `plain_streams=9` preset on DGX Spark, `policy=legacy` / `plain_streams=5` on 82-SM RTX PRO 4500)

**Preset notes:**

- On the RTX PRO 6000 (`sm_120`, 188 SMs, stock `600 W / 3,090 MHz`), `4.00 bpw` with the FITQ-6 DFlash2 drafter is verified on the active pin `526fd92a` (`640/640` exact parity `KL=0`, `4K` prefill `26,230.1 tok/s` `-12.50%` TTFT, `32K` prefill `24,730.3 tok/s` `-10.24%` TTFT, `128K` retrieval `5.27 s`, `c=64` soak `1,115.3 tok/s`) and on `34263ee0` (`policy=rowcost, skip_ingest=true, plain_streams=9`), and both `4.00 bpw` and `6.00 bpw` were verified on previous pin `376c1fd8` (`1,940/1,940` parity streams, `139,008` tok `KL=0`; see Speed and Release gate above).
- **No preset yet:** 32 GB cards (RTX 5090, RTX PRO 4500), 24 GB cards and 16 GB cards. Use the manual launch lines in Quick start below (all five tiers — 6.00, 5.00, 4.00, 3.50 and 3.00 bpw — are released; see [`configs/packs.toml`](../configs/packs.toml)). With your own copy of any pack, pass `--model <folder>` to `scripts/install.sh` or `tools/start.sh`.

## Quick start

Everything below lives side by side in one working folder: the `TensorFold` checkout, this recipe repo (`Qwen4-TensorFold-FITQ`), `xgrammar` and the weights folders. Run every command from that folder.

Prerequisites on `PATH`: `zig` 0.17.0, `uv` (for `aktor-verify`) and the `hf` command from the `huggingface_hub` CLI (for example `pip install -U "huggingface_hub[cli]"`).

```sh
mkdir qwen4-fitq && cd qwen4-fitq

# 0. Zig 0.17.0, if you don't have it (x86_64 RTX cards and aarch64 DGX Spark)
curl -LO https://ziglang.org/download/0.17.0/zig-$(uname -m)-linux-0.17.0.tar.xz
tar xf zig-$(uname -m)-linux-0.17.0.tar.xz && export PATH="$PWD/zig-$(uname -m)-linux-0.17.0:$PATH"

# 1. Engine (pinned): Zig 0.17.0 + CUDA 13.x. Run the build line for your card.
# -Dnvcc must be the nvcc of a CUDA 13 install; check it with `<path>/nvcc --version` and change the path if /usr/local/cuda points to another CUDA version.
git clone -b qwen4-fitq https://github.com/aktor-lab/TensorFold
git -C TensorFold checkout 526fd92a0de4b7255b836afa64086a6c57b8e934
git clone https://github.com/aktor-lab/Qwen4-TensorFold-FITQ   # recipes and aktor-verify manifests
(cd TensorFold && zig build native -Doptimize=safe -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=120 -p out)   # RTX PRO 6000 / RTX PRO 4500 / RTX 50-series
(cd TensorFold && zig build native -Doptimize=safe -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -p out)   # DGX Spark (GB10)

# Grammar library for structured output and forced tool calls (without it they return HTTP 400), into TensorFold/out/native/lib.
git clone --branch v0.2.8 --recurse-submodules https://github.com/mlc-ai/xgrammar
(cd TensorFold && zig build grammar -Doptimize=safe -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=120 -Dxgrammar="$PWD/../xgrammar" -p out)   # RTX PRO 6000 / RTX PRO 4500 / RTX 50-series
(cd TensorFold && zig build grammar -Doptimize=safe -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -Dxgrammar="$PWD/../xgrammar" -p out)   # DGX Spark (GB10)

# 2. Weights + drafter
hf download aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw --local-dir Qwen4-35B-A3B-FITQ-4.00bpw   # RTX PRO 6000 / DGX Spark / 24 GB
hf download aktor-lab/Qwen4-35B-A3B-FITQ-5.00bpw --local-dir Qwen4-35B-A3B-FITQ-5.00bpw   # 32 GB cards
hf download aktor-lab/Qwen4-35B-A3B-FITQ-6.00bpw --local-dir Qwen4-35B-A3B-FITQ-6.00bpw   # max quality: RTX PRO 6000 / DGX Spark / RTX 5090 / RTX PRO 4500 (limits below)
hf download aktor-lab/Qwen4-35B-A3B-FITQ-3.50bpw --local-dir Qwen4-35B-A3B-FITQ-3.50bpw   # 24 GB cards
hf download aktor-lab/Qwen4-35B-A3B-FITQ-3.00bpw --local-dir Qwen4-35B-A3B-FITQ-3.00bpw   # 16 GB cards (text-only on 376c1fd8d)
hf download aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --local-dir Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw
```

Launch commands (OpenAI-compatible server on `127.0.0.1:8000`, thinking ON, prefix caching ON, 8-bit FP8 KV cache `--kv-cache fp8`):

```sh
# RTX PRO 6000 (sm_120, 188 SMs): 4.00 bpw + FITQ-6 DFlash2 drafter, 128K context, 4 streams (PLAIN_STREAMS=9 is also the automatic in-engine default on >112-SM sm_120 cards)
TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9 ./TensorFold/out/native/bin/tensorfold-native serve Qwen4-35B-A3B-FITQ-4.00bpw --backend cuda --drafter Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --context 132096 --parallel 4 --kv-cache fp8 --host 127.0.0.1 --port 8000

# DGX Spark (sm_121): 4.00 bpw + FITQ-6 DFlash2 drafter, 128K context, 4 streams (PLAIN_STREAMS=9 keeps DFlash2 active through c=8)
TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9 ./TensorFold/out/native/bin/tensorfold-native serve Qwen4-35B-A3B-FITQ-4.00bpw --backend cuda --drafter Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --context 132096 --parallel 4 --kv-cache fp8 --host 127.0.0.1 --port 8000

# 96 GB / DGX Spark max quality: 6.00 bpw + drafter, 8 slots x 16K
TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9 ./TensorFold/out/native/bin/tensorfold-native serve Qwen4-35B-A3B-FITQ-6.00bpw --backend cuda --drafter Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --context 16384 --parallel 8 --kv-cache fp8 --host 127.0.0.1 --port 8000

# 32 GB: 5.00 bpw + drafter (170-SM RTX 5090 defaults to plain_streams=9 / rowcost; 82-SM RTX PRO 4500 defaults to plain_streams=5 / legacy)
./TensorFold/out/native/bin/tensorfold-native serve Qwen4-35B-A3B-FITQ-5.00bpw --backend cuda --drafter Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --context 32768 --parallel 2 --kv-cache fp8 --host 127.0.0.1 --port 8000

# RTX 5090 (32 GB): 6.00 bpw + drafter, 147,456-token window, one request at a time
./TensorFold/out/native/bin/tensorfold-native serve Qwen4-35B-A3B-FITQ-6.00bpw --backend cuda --drafter Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --context 147456 --parallel 1 --kv-cache fp8 --host 127.0.0.1 --port 8000

# RTX PRO 4500 (32 GB): 6.00 bpw, 8,192-token window, one request at a time, no drafter
./TensorFold/out/native/bin/tensorfold-native serve Qwen4-35B-A3B-FITQ-6.00bpw --backend cuda --drafter off --context 8192 --parallel 1 --kv-cache fp8 --host 127.0.0.1 --port 8000

# 16 GB (RTX 5060 Ti / 5070 Ti): 3.00 bpw, text-only, 8K context (use TF_FLASHNEXT_CHUNK=128 --context 16384 for 16K ceiling)
TF_FLASHNEXT_CHUNK=256 ./TensorFold/out/native/bin/tensorfold-native serve Qwen4-35B-A3B-FITQ-3.00bpw --backend cuda --context 8192 --parallel 1 --kv-cache fp8 --no-drafts --host 127.0.0.1 --port 8000
```

8-bit FP8 KV cache (`--kv-cache fp8`), prefix caching, and thinking are ON across all presets and Quick Start launches above. Historical benchmark receipts ran cold with `--no-thinking --prompt-cache-gib 0` (or `./tools/start.sh --bench`); append those flags for cold benchmark runs. On TensorFold `526fd92a` (and `34263ee0`), `>112`-SM `sm_120` cards (RTX PRO 6000, RTX 5090) automatically select `policy=rowcost, skip_ingest=true, plain_streams=9` in-engine, while 82-SM RTX PRO 4500 automatically stays at `policy=legacy, skip_ingest=false, plain_streams=5`. On DGX Spark (`sm_121`), `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9` keeps DFlash2 active through `c=8`.

### Optional / Opt-in Flags (Default OFF)

These flags shipped in `34263ee0` are **strictly OFF by default** so the standard serving path remains exact (`KL = 0.0`):

- **`TF_DFLASH2_SUFFIX=1` (exact `KL = 0.0`, default OFF):** Serving-only per-request in-RAM hybrid suffix-draft fallback for DFlash2. Every drafted token is still verified against the target, preserving exact `KL = 0.0` greedy parity.
- **`TF_FLASHNEXT_GDN_STATE_DTYPE=fp16_scaled` (opt-in lossy, default OFF):** Per-head-row E8M0-scaled FP16 GDN recurrent state. Strictly OFF by default (default serving path stays exact `KL = 0.0`); measured `KL = 0.0145` with `+5.3%..+6.9%` throughput on DGX Spark GB10 at `c=8..64`. Lossy numbers are never mixed into default tables or the preview banner.

Hosts with little system RAM (`< 48 GiB`, e.g. 32 GB): `tools/start.sh` automatically sets `TF_FLASHNEXT_PLE_HOLD=mapped` (set `TF_FLASHNEXT_PLE_HOLD=anon` to override). For manual launches on low-RAM hosts, prefix the command with `TF_FLASHNEXT_PLE_HOLD=mapped`. By default (`TF_FLASHNEXT_PLE_HOLD` unset) a single-process server always copies the 20.8 GB PLE n-gram table into anonymous memory, however much `/dev/shm` has free; only a multi-rank server (`--tp 2`) shares it through `/dev/shm`. That anonymous copy is what tripped the memory guard on a 31 GB host; `mapped` reads the same bytes from the page cache ([receipt](../receipts/fitq-optional-stats-rtxpro4500-sm120-20261205/README.md)).

### Sampling parameters

What the pinned engine (`526fd92a`) takes on the Linux CUDA backend, read from its source:

- **`presence_penalty`, `frequency_penalty`:** send `0` or leave them out. This backend applies no penalties, so any nonzero value, including the `presence_penalty: 1.5` of the base model card's sampling values, is refused with HTTP 400. The engine checks the range -2 to 2 first, but on this backend only `0` passes.
- **`temperature`, `top_p`, `top_k`, `min_p`, `seed`:** accepted per request. `temperature: 0` decodes greedily, `top_k: 0` turns top-k off and `min_p` must be between 0 and 1.
- **`repetition_penalty`:** the chat and completion routes do not read it, so it has no effect.
- **The Qwen cards' values for non-thinking chat**, as the engine records them: send `temperature: 0.7`, `top_p: 0.8`, `top_k: 20` and no presence penalty. Sending the three values per request works too, or start the server with `--instruct-sampling temperature=0.7,top_p=0.8,top_k=20` (not listed in `serve --help`): thinking-off requests that send no sampling fields then use those values.
- **Fields you leave out** take their defaults from the model folder's `generation_config.json`. The 4.00 and 5.00 bpw repos ship `temperature: 1.0`, `top_p: 0.95`, `top_k: 20`, so a request without `temperature` is sampled: send `temperature: 0` for greedy. The serve flags `--temperature`, `--top-p`, `--top-k` and `--min-p` override these defaults.

## Mac (Apple Silicon)

FITQ 4.00 also runs on a Mac with Apple Silicon through TensorFold's Metal backend. The Mac serves one request at a time. The CUDA rows elsewhere on this page use the pinned engine in [`ENGINE_PIN.json`](../ENGINE_PIN.json); the Mac uses a different engine commit, [`eac0408d`](https://github.com/aktor-lab/TensorFold/commit/eac0408defaeeb0fa8db788922dc80bc5e436e23) on the same `qwen4-fitq` branch.

You need Zig 0.17.0 and full Xcode with its Metal Toolchain component (`xcodebuild -downloadComponent MetalToolchain`); the Command Line Tools alone cannot compile the Metal kernels. The 4.00 pack is 40.01 GB, so use a Mac with enough unified memory for it plus the context.

Run everything in one terminal, from top to bottom. Step 1 changes into the `TensorFold` folder, and all later commands run from there.

```sh
# 0. Zig 0.17.0 and the hf command, if you don't have them
curl -LO https://ziglang.org/download/0.17.0/zig-aarch64-macos-0.17.0.tar.xz
tar xf zig-aarch64-macos-0.17.0.tar.xz && export PATH="$PWD/zig-aarch64-macos-0.17.0:$PATH"
python3 -m venv hf-venv && source hf-venv/bin/activate && pip install huggingface_hub

# 1. Engine at the Mac commit (default fast build, no -Dcpu flag)
git clone -b qwen4-fitq https://github.com/aktor-lab/TensorFold && cd TensorFold && git checkout eac0408defaeeb0fa8db788922dc80bc5e436e23
zig build native

# 2. Weights + drafter (the released DFlash2 drafter used with 4.00)
hf download aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw --local-dir Qwen4-35B-A3B-FITQ-4.00bpw
hf download aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --local-dir Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw
```

The server binary is `zig-out/native/bin/tensorfold-native`. Start it (OpenAI-compatible, `127.0.0.1:8090`), either with drafts off or with drafts on:

```sh
# Drafts off
./zig-out/native/bin/tensorfold-native serve Qwen4-35B-A3B-FITQ-4.00bpw --host 127.0.0.1 --port 8090 --context 132096 --parallel 1 --no-drafts --no-update-check

# Drafts on (DFlash2)
./zig-out/native/bin/tensorfold-native serve Qwen4-35B-A3B-FITQ-4.00bpw --host 127.0.0.1 --port 8090 --context 132096 --parallel 1 --drafter Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --drafter-bits 0 --no-update-check
```

`--drafter-bits 0` loads the drafter in bf16, as measured; the Metal default of 4 re-quantizes it. Thinking is switched off per request, not by a server flag:

```sh
curl -s http://127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}'
```

### Mac speed and quality (M5 Ultra 256 GB, FITQ 4.00, one request at a time)

Engine `eac0408d`. Decode tok/s, thinking off, 512 output tokens per run (code prompt 1,269 tokens, prose prompt 1,364 tokens), no prompt cache, 1 warm-up plus 2 runs each, median reported.

| Mode | Code | Prose |
|---|---:|---:|
| Drafts off | 61.89 | 61.85 |
| Drafts on (DFlash2) | 86.75 | 90.24 |

Quality (FITQ 4.00): MMLU-Pro 63.0 ±4.71, GPQA 42.42 ±6.82, IFEval 79.0 ±5.62, with 2 answers cut off.

Quality method: MMLU-Pro 400 questions, GPQA Diamond 198 (public mirror), IFEval 200, thinking off, seed 42, answer limit 1024 tokens for MMLU-Pro and GPQA, 4096 for IFEval; a cut-off answer counts as wrong, and both cut-offs are in GPQA.

oMLX runs this model faster on the same Mac; this section shows the same recipe running on every hardware class. Method and run facts: [`receipts/m5ultra-fitq-4p00-eac0408d-20261206/RESULTS.md`](../receipts/m5ultra-fitq-4p00-eac0408d-20261206/RESULTS.md).


---

## Verify your setup (`aktor-verify`)

With the server running, open a second terminal in the same working folder. One command measures it and writes a sealed receipt (`receipt.json` plus a `receipt.png` card) into `./aktor-receipt-<date>-<id>/`. About 1 to 2 minutes, fully local, nothing is uploaded. Pick the manifest for the tier you serve (`aktor/qwen4-fitq-<bpw>bpw.aktor.json`):

```sh
# 4.00 bpw
uvx --from git+https://github.com/aktor-lab/aktor-verify@v0.1.6 aktor-verify \
  --url http://127.0.0.1:8000/v1 --recipe ./Qwen4-TensorFold-FITQ/aktor/qwen4-fitq-4.00bpw.aktor.json \
  --engine-version 526fd92a --weights Qwen4-35B-A3B-FITQ-4.00bpw/model.fitq --yes

# 5.00 bpw
uvx --from git+https://github.com/aktor-lab/aktor-verify@v0.1.6 aktor-verify \
  --url http://127.0.0.1:8000/v1 --recipe ./Qwen4-TensorFold-FITQ/aktor/qwen4-fitq-5.00bpw.aktor.json \
  --engine-version 526fd92a --weights Qwen4-35B-A3B-FITQ-5.00bpw/model.fitq --yes

# 6.00 bpw
uvx --from git+https://github.com/aktor-lab/aktor-verify@v0.1.6 aktor-verify \
  --url http://127.0.0.1:8000/v1 --recipe ./Qwen4-TensorFold-FITQ/aktor/qwen4-fitq-6.00bpw.aktor.json \
  --engine-version 526fd92a --weights Qwen4-35B-A3B-FITQ-6.00bpw/model.fitq --yes
```

The card shows decode tok/s (1 request, greedy, code and prose), cold 8K prefill and time to first token, peak VRAM (peak system memory on DGX Spark), 8 sanity checks and the weights check: `--weights` takes the path to the `model.fitq` file the server loaded, hashes it and says `verified` when it matches the Models table above (`declared` otherwise). The manifests send `enable_thinking: false`. Exit code `0` means all good, `2` a sanity check failed, `3` below the recipe's expected range, `1` a tool error. Expected ranges and reference values exist only in the 4.00 bpw manifest, for DGX Spark (GB10); an RTX card and the other tiers have none yet, so there the run reports its numbers without a range check. A 5.00 bpw run prints no expected range yet. Receipts are self-reported: the SHA-256 seal shows the file was not edited after the run. No `uv`? See the [aktor-verify README](https://github.com/aktor-lab/aktor-verify) for `pipx` and plain `venv`.

<img src="https://raw.githubusercontent.com/aktor-lab/aktor-verify/v0.1.6/docs/sample-card.png" alt="aktor-verify sample card" width="360">

Sample card (from a Basalt run on an RTX 5090, to show the layout).


---

## Engine notes

- The receipts above were measured on TensorFold `e8d655b3` (internal runs) and on `dd2cfe0a` (drafter A/B rows and the [5.00 bpw strict-parity run](../receipts/fitq-5p00-strict-parity-dd2cfe0a-20261205/README.md)). `dd2cfe0a` is `e8d655b3` plus DFlash2 verify-graph buckets; it reproduced all 192 parity requests (15,360 greedy integer token IDs) of its parent on both GB10 hosts.
- The active pin `526fd92a` (`526fd92a0de4b7255b836afa64086a6c57b8e934`) generalizes the BF16 GDN prefill pipeline (`fn_gdn_chain_tpr_short_kh_bf16`) to `sm_120 >= 64 SMs` atop `34263ee0`. Qualified on RTX PRO 6000 (`sm_120`, 188 SMs, stock `600 W / 3,090 MHz`, `4.00` bpw + pinned `DFlash2-FITQ-6.00bpw`) with `4K` prefill `26,230.1 tok/s` (`-12.50%` TTFT / `+14.29%`), `32K` prefill `24,730.3 tok/s` (`-10.24%` TTFT / `+11.41%`), `128K` retrieval `5.27 s` (`-10.6%` wall), `640/640` exact parity (`KL=0.0`), `512/512` `c=64` soak (`1,115.28 tok/s`), `0` graph failures, and `0` spills / `0 B` stack across `16` touched kernels; 48-SM DGX Spark (`sm_121`) stays on the exact unchanged `fn_gdn_chain_tpr_short_kh48_bf16` kernel from `34263ee0`, and 82-SM RTX PRO 4500 (`sm_120`, stock `200 W`) was pre-verified on this kernel (`-6.33%` 4K / `-6.30%` 16K TTFT, `640/640` `KL=0`); see [Release gate](#release-gate).
- The previous pin `34263ee0` (`34263ee0df731adf1b172e9b8a43bce0558c22b0`) lands 10 commits atop `0eb16f75`, including external contributions by `@Droptops` (PRs #1–#3: k=256 BF16 HCN upmix & `(8192, 256)` QMMF prompt, zero-spin BF16 HC kernels, and lossless per-stream adaptive 2-band DFlash2 drafter LM head), strict `sms > 112` `sm_120` gating (`policy=rowcost, skip_ingest=true, plain_streams=9` on RTX PRO 6000 & RTX 5090; `policy=legacy, skip_ingest=false, plain_streams=5` on 82-SM RTX PRO 4500 & 48-SM DGX Spark GB10), and opt-in default-OFF `TF_DFLASH2_SUFFIX=1` and `TF_FLASHNEXT_GDN_STATE_DTYPE=fp16_scaled`. Qualified across RTX PRO 6000, DGX Spark GB10, RTX PRO 4500, and RTX 5090 with exact greedy parity (`KL=0.0`), `0` spills / `0 B` stack across `102` kernels on both `sm_120a` and `sm_121`, and `0` graph failures; see [Release gate](#release-gate).
- The previous pin `0eb16f75` (`0eb16f752215f218d00e99f0331338bca3db3573`) was dual-arch release-qualified on RTX PRO 6000 (`sm_120`, stock `600 W / 3,090 MHz`, `4.00` bpw + pinned `DFlash2-FITQ-6.00bpw`, vs `376c1fd8`) and DGX Spark GB10 (`sm_121a`, `2,200 MHz` GPU clock limit `nvidia-smi -lgc 0,2200`, not stock clocks, `4.00` bpw + pinned `DFlash2-FITQ-6.00bpw`, vs `ff17165d`), passing exact greedy parity (`640/640`, `KL=0.0`), `0` new spills in static `ptxas -v` audits (`584` `sm_120` / `586` `sm_121a` kernels), and `0` graph failures; see [Release gate](#release-gate).
- The previous pin `ff17165d` (`ff17165dc2829e69693213fa4d0cb9b84dcba0fa`) was dual-arch release-qualified on RTX PRO 6000 (`sm_120`, stock `600 W / 3,090 MHz`, `4.00` bpw + pinned `DFlash2-FITQ-6.00bpw`) and DGX Spark GB10 (`sm_121a`, `2,200 MHz` GPU clock limit `nvidia-smi -lgc 300,2200`, not stock clocks; Stage 1 `4.00` bpw + Stages 2–4 `5.00` bpw `33846eb9` + pinned `DFlash2-FITQ-6.00bpw`), passing exact greedy parity with `0` mismatches, `0` spills in static `ptxas -v` audits, and `0` graph failures; see [Release gate](#release-gate).
- The previous pin `376c1fd8` (`376c1fd8d36224edcb0d0465d6f608fb21c42d81`) stacks B11 (`c=1` HC fusion + MoE `u1` inline rotations + fused `.qwen4_moe` router) on `251bf834`. Both `sm_120` (RTX PRO 6000, stock `600 W / 3,090 MHz`, `4.00` & `6.00` bpw) and `sm_121a` (DGX Spark GB10, `2,200 MHz` GPU clock limit, `4.00` bpw `out-r4096` + `DFlash2-FITQ-6.00bpw`) passed exact greedy parity with `0` mismatches, `0` new `ptxas -v` spills, and `0` graph failures; see [Release gate](#release-gate).
- The previous pin `251bf834` (`251bf834c841c1e06e90e930e3c2c1438dc12add`) stacks B10 (64-lane `round_streams`/`attn_lanes`/`PleLanes` + `vm10MaxRows=64`, VRAM-fitted multi-stream prefill chunk up to `8192`, DFlash2 default `plain_streams=5`) and B8 (48 KiB `promptCompact direct_w3` prefill on 99 KiB Blackwell GPUs) on `b17dea4a`. Both `sm_120` and `sm_121a` passed exact greedy parity with `0` mismatches, `0` new `ptxas -v` spills, and `0` graph failures.
- The previous pin `b17dea4a` (`b17dea4a8c864fee67eb439b9e57243137a7bea6`) stacks two optimizations on `0892d1ae`: B5 batched GDN 64-lane `LanesP` staging (`b9b3ce2b`) and B6 `qmmf` `sm_120` narrow8/half32 retiling, grouped shared gate+up, and side-stream HC inject overlap (`b17dea4a`). Both `sm_120` and `sm_121a` passed exact greedy parity with `0` mismatches and `0` graph failures.
- The previous pin `0892d1ae` is the `qwen4-fitq` branch head `eac0408d` plus two commits, `15cae87e` and `0892d1ae`, the QSA parity fix. Its 400-token strict panels are preserved under [Release gate](#release-gate).
- The previous pin `76055ac6` was `dd2cfe0a` plus one loader change: a pack loads without `fitq_stats.json` (a present copy is still checked for size and SHA-256; any other missing file is still refused). No CUDA changes. Against `dd2cfe0a` it gave identical greedy token IDs (8/8 prompts at c=1 and c=8, plain and DFlash2) and unchanged plain c=1 decode on DGX Spark (54.70 vs 54.60 tok/s) and RTX PRO 4500 (121.56 vs 122.47 tok/s), and it launched the README command from a pure Hugging Face download where `dd2cfe0a` refuses ([GB10 receipt](../receipts/fitq-optional-stats-gb10-n2-20261205/README.md) · [RTX PRO 4500 receipt](../receipts/fitq-optional-stats-rtxpro4500-sm120-20261205/README.md)).
- Exact parity: on every tier, DFlash2 output equals plain greedy output, and c=6/c=8 concurrent output equals solo output.
- All DGX Spark runs used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`). RTX 5090 runs used a 450 W power limit (default 600 W). The other RTX cards had no clock or power limit configured. All runs ran under a memory guard (2.5 GiB soft / 1.0 GiB hard floor), with zero guard trips.

