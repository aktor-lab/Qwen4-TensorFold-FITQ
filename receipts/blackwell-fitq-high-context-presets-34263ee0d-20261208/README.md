# Verified Maximum Clean Default Context Lengths & `--parallel` Presets Across All 4 Blackwell VRAM Tiers (`34263ee0d`, `--kv-cache fp8`)

**Equal collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).
**Date:** 2026-12-08
**Measured Engine Commit:** `34263ee0df731adf1b172e9b8a43bce0558c22b0` (`aktor-lab/TensorFold` `qwen4-fitq`); identical KV/VRAM budget on active pin `526fd92a0de4b7255b836afa64086a6c57b8e934` (which changes only the `sm_120 >= 64 SMs` BF16 GDN prefill kernel with zero KV/VRAM allocation changes).
**Clock / Power Disclosures:** RTX PRO 6000 (`sm_120`, 188 SMs) ran at stock `600 W / 3,090 MHz`; RTX PRO 4500 (`sm_120`, 82 SMs) ran at stock `200 W / 3,090 MHz`; RTX 5060 Ti 16 GB (`sm_120`) ran at stock clocks; DGX Spark GB10 (`sm_121`, 48 SMs) ran with a `2,200 MHz` GPU clock limit (`nvidia-smi -lgc 0,2200`, max SM `3,003 MHz`, not stock clocks).
**Scope:** Live hardware verification of maximum clean default `--context`, `--parallel`, `--kv-cache fp8`, prefix caching, host-backed `int8row` PLE/Engram (`20.8 GB` anon), VRAM/memory footprint, greedy parity, and 128K+ needle retrieval across all 4 Blackwell tiers (`96 GB`, `121 GiB GB10`, `32 GB`, `16 GB`) for `aktor-lab/Qwen4-TensorFold-FITQ` (`configs/presets/*.toml`, `configs/card-classes.toml`, `README.md`).

---

## 1. Critical Engine Findings on `34263ee0d` / `526fd92a0`

1. **Hard Engine Context Window Ceiling = `262,144` (256K):**
   - Although Qwen4-35B-A3B `config.json` declares `max_position_embeddings: 1048576`, TensorFold FlashNext CUDA (`zig/src/families/flashnext/cuda_prompt.zig:88` `pub const max_tokens: usize = weights.window` and `cuda_lanes.zig:37` `default_context = 262144`) **hard-rejects any `--context > 262144`** (`524288` and `1048576` both tested live on `sm_120` RTX PRO 6000 and `sm_121` DGX Spark GB10, exiting immediately with `error.ContextOverWindow`, with or without `--drafter`).
   - **`262144` (256K)** is the verified maximum clean context ceiling for `configs/presets/*.toml`.
2. **`--kv-cache fp8` Allocation Mechanics (`kv8` per-stream window):**
   - `--kv-cache fp8` stores `kv8` rows (`int8` codes + `fp16` scale per 32) and allocates a **whole window per stream** (dynamic `per_request` allocation; non-paged: `--kv-cache fp8 keeps a window per stream`).
   - Measured live per-stream device budget with `--kv-cache fp8` + `DFlash2-FITQ-6.00bpw` (includes `512 MiB` bf16 draft KV per stream at 256K):
     - `262,144` (256K): **`3.65 GiB / stream`**
     - `196,608` (192K): **`2.79 GiB / stream`** (`402.8 MiB` draft KV)
     - `65,536` (64K): **`1.07 GiB / stream`** (`134.3 MiB` draft KV)
   - Measured live per-stream device budget with `--kv-cache fp8 --no-drafts` (`16 GB` tier, `3.00 bpw`):
     - `65,536` (64K): `0.92 GiB`, `49,152` (48K): `0.71 GiB`, `32,768` (32K): `0.49 GiB`, `16,384` (16K): **`0.28 GiB`**.
3. **Prefix Caching ON by Default:**
   - Verified active (`capabilities.prompt_cache = true`, `cached_tokens = 15` on second greedy call) on all 4 tiers: device-resident on `96 GB` (`16.0–26.5 GiB`) and `GB10` (`16.0–22.6 GiB`), automatically spilled to host RAM (`0.9–1.1 GiB`, `0 MiB` device staging) on tight `32 GB` and `16 GB` cards (and at high concurrency `p=14..18` on 96 GB / GB10) without starving stream KV.
4. **Auto-Headroom Sizing (`cuda_auto_window.zig`) & 16 GB Guardrail:**
   - Omitting `--context` (`context = "auto"` in `configs/presets/*.toml`) lets `cuda_auto_window.zig` auto-size up to `262,144` against remaining VRAM after `TENSORFOLD_MEMORY_RESERVE_GIB` (default `max(1 GiB, total/32)` discrete / `max(4 GiB, total/10)` unified GB10), allowing 32 GB `5.00 bpw` to adapt smoothly from ~`208K` on desktop to `256K` headless.
   - On 16 GB (`3.00 bpw`), `cuda_auto_window.zig` applies an additional `512 MiB` safety margin on top of the default `1.0 GiB` reserve, which would collapse the remaining `0.33 GiB` to `1,024` tokens if `--context` were omitted; `rtx-16gb.toml` therefore keeps explicit `context = 16384`.
   - For interactive serving, `tools/start.sh` enables `TF_DFLASH2_SUFFIX=1` by default on DFlash2 presets (`+5.8%` general E2E, higher on copy-paste/code editing, exact `KL=0.0`, `0%` overhead when OFF); `--bench` forces `TF_DFLASH2_SUFFIX=0` so cold benchmarks match the raw engine default (`0`).

---

## 2. Verified Binaries & FITQ Packs

| Artifact | Arch / Quant | Size (bytes) | Verified SHA-256 |
|---|---|---:|---|
| `tensorfold-native` (`34263ee0d`) | `sm_120a` (`x86_64_v3` portable) | `184,966,184` | `11d2c4a327b23acd02c9b7407342549e861259a94a5fea704f5bf2dcfb1b8b0e` |
| `tensorfold-native` (`34263ee0d`) | `sm_121` (GB10 native) | `184,996,408` | `94b9cb1ab2f9cde9a6db868275f5c931bb24fa601c28848f2138f3ac7a47f599` |
| `Qwen4-35B-A3B-FITQ-6.00bpw` (`model.fitq`) | `6.00 bpw` | `48,431,239,424` | `7f11e5a3af95a1c2c2de1c0e350dd1f471f0d9ed28ef0325f27245d9a6e80c01` |
| `Qwen4-35B-A3B-FITQ-5.00bpw` (`model.fitq`) | `5.00 bpw` | `44,168,142,016` | `547bafe7a4d1104b020cd1391afa3641352a9fcb81c9441ff85cd4de6db8095f` |
| `Qwen4-35B-A3B-FITQ-4.00bpw` (`model.fitq`) | `4.00 bpw` | `40,005,459,712` | `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a` |
| `Qwen4-35B-A3B-FITQ-3.00bpw` (`model.fitq`) | `3.00 bpw` (`r4096`) | `35,815,336,640` | `df298e22776cac6b178872786564c80300b58b57398c94fdc6f43a6e0cf7fe62` |
| `Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw` (`drafter.fitq`) | DFlash2 `6.00 bpw` | `455,691,840` | `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2` |

---

## 3. Verified 4-Tier Preset Matrix (All Clean PASS)

| Tier / GPU | Pack + Drafter | Verified Max Clean `--context` | Verified `--parallel` | Required Flags / Env | Engine Budget & Footprint | Parity & Retrieval |
|---|---|---:|---:|---|---|---|
| **96 GB** RTX PRO 6000 (`sm_120`, 188 SMs, stock `600 W`) | `4.00 bpw` (`4067a980`) + DFlash2 `6.00 bpw` | **`262144`** (256K; 1M rejected `ContextOverWindow`) | **`4`** (default) / **`8`** (verified) | `--kv-cache fp8 --context 262144 --parallel 4` (or `8`) | Model `23.59 GiB`, `3.65 GiB/stream`, `26.5 GiB` (`p=4`) / `19.2 GiB` (`p=8`) device prompt cache; `nvidia-smi`: `24,934 MiB` idle -> **`33,030 MiB`** post-136K needle (`64,219 MiB` free / `97,887 MiB`) | Greedy `2/2` exact (`P1`, `P2`, `cached_tokens=15`); **136,425-tok needle `PASS` (`COBALT-FALCON-9417`, `6.41 s`)** |
| **96 GB** RTX PRO 6000 (`sm_120`) | `6.00 bpw` (`7f11e5a3`) + DFlash2 `6.00 bpw` | **`262144`** (256K) | **`4`** / **`8`** | `--kv-cache fp8 --context 262144 --parallel 4` (or `8`) | Model `31.72 GiB`, `3.65 GiB/stream`, `22.5 GiB` (`p=4`) / `16.0 GiB` (`p=8`) device prompt cache; `nvidia-smi`: `33,262 MiB` idle -> **`33,912 MiB`** active (`63,337 MiB` free / `97,887 MiB`) | Greedy `2/2` exact (`P1`, `P2`, `cached_tokens=15`) |
| **121 GiB** DGX Spark GB10 (`sm_121`, 48 SMs; `2,200 MHz` cap disclosed) | `4.00 bpw` (`4067a980`) + DFlash2 `6.00 bpw` | **`262144`** (256K; 1M/512K rejected `ContextOverWindow`) | **`4`** (default) / **`8`** (verified) | `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9 --kv-cache fp8 --context 262144 --parallel 4` (or `8`) | Model `23.58 GiB`, `3.65 GiB/stream`, `22.6 GiB` (`p=4`) / `16.0 GiB` (`p=8`) prompt cache; unified Mem: `51,042 MiB` idle -> **`59,272 MiB`** post-136K needle (`65,335 MiB` avail / `124,608 MiB`); `p=8`: `51,144 MiB` used (`73,464 MiB` avail) | Greedy `2/2` exact (cross-arch identical to `sm_120`); **136,425-tok needle `PASS` (`COBALT-FALCON-9417`, `27.95 s`)** |
| **121 GiB** DGX Spark GB10 (`sm_121`, `2,200 MHz` cap disclosed) | `5.00 bpw` (`547bafe7`) + DFlash2 `6.00 bpw` | **`262144`** (256K) | **`4`** | `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9 --kv-cache fp8 --context 262144 --parallel 4` | Model `27.71 GiB`, `3.65 GiB/stream`, `20.5 GiB` prompt cache; unified Mem: `55,300 MiB` used (`69,307 MiB` avail). (`6.00 bpw` scales linearly to ~`31.8 GiB` model, leaving `>51 GiB` for `p=4`/`p=8`.) | Greedy sanity `PASS` |
| **32 GB** RTX PRO 4500 (`sm_120`, 82 SMs, desktop ~`3.02 GiB` compositor) | `4.00 bpw` (`4067a980`) + DFlash2 `6.00 bpw` | **`262144`** (256K) | **`2`** (`p=4` rejected: needs `14.61 GiB` vs `7.64 GiB` left) | `--kv-cache fp8 --context 262144 --parallel 2` | Model `19.49 GiB`, `2 x 3.65 GiB/stream`, `0.9 GiB` host prompt cache (`0 MiB` device staging); `nvidia-smi`: `23,288 MiB` idle -> **`23,516 MiB`** active (`8,649 MiB` free / `32,623 MiB`) | Greedy `2/2` exact (`P1`, `P2`, `cached_tokens=15`) |
| **32 GB** RTX PRO 4500 (`sm_120`, desktop ~`3.02 GiB` compositor) | `5.00 bpw` (`547bafe7`) + DFlash2 `6.00 bpw` | **`196608`** (192K @ `p=1`) / **`65536`** (64K @ `p=2`) *(headless 32 GB without ~3 GiB desktop overhead has `~6.5 GiB` left -> fits `262144 @ p=1`)* | **`1`** (`192K`) / **`2`** (`64K`) | `--kv-cache fp8 --context 196608 --parallel 1` or `--context 65536 --parallel 2` | `192K p=1`: model `23.96 GiB`, `2.79 GiB/stream`, `nvidia-smi` **`28,348 MiB`** (`3,817 MiB` free). `64K p=2`: model `23.92 GiB`, `2 x 1.07 GiB/stream`, `nvidia-smi` **`28,251 MiB`** (`3,914 MiB` free). (`256K p=1` needed `3.65 GiB` vs `3.50 GiB` left on desktop 32 GB.) | Greedy `2/2` exact (`P1`, `P2`, `cached_tokens=15`) on both |
| **16 GB** RTX 5060 Ti (`sm_120`, stock clocks) | `3.00 bpw` (`df298e22`, `r4096`) | **`16384`** (16K under default `1.0 GiB` reserve; `32K=0.49 GiB`, `48K=0.71 GiB`, `64K=0.92 GiB` exceed `0.33 GiB` left under default `1.0 GiB` reserve) | **`1`** | `TF_FLASHNEXT_CHUNK=128 --no-drafts --kv-cache fp8 --context 16384 --parallel 1` | Model + chunk-128 scratch `13.86 GiB`, `1 x 0.28 GiB/stream`, `1.1 GiB` host prompt cache (`0 MiB` device staging); `nvidia-smi`: `14,486 MiB` idle -> **`14,554 MiB`** active (`1,297 MiB` free / `16,311 MiB`). *(Note: `--no-drafts` is mandatory on 16 GB; without it MTP adds `+0.86 GiB` -> `14.8 GiB > 14.3 GiB` budget. Lowering `TENSORFOLD_MEMORY_RESERVE_GIB=0.5` grants `0.83 GiB`, enough for `32K`/`48K` opt-in, while `16384` is the max clean default with zero reserve override.)* | Greedy `2/2` exact (`P1`, `P2`, `cached_tokens=15`), coherent |

---

## 4. High-Concurrency `--parallel` Scaling (96 GB PRO 6000 & 121 GiB GB10 @ `262,144`)

Measured live on `34263ee0d` (identical KV/VRAM budget on `526fd92a0`) with `--kv-cache fp8 --context 262144` + `DFlash2-FITQ-6.00bpw` (`3.65 GiB/stream`, dynamic `per_request` allocation from `cuda_lanes_load.zig:219`):

| Tier / GPU | Pack | Verified `--parallel` | Total Simultaneous KV Capacity | Boot VRAM / Mem | Worst-Case Full-Saturation Headroom | Prompt Cache Placement |
|---|---|---:|---:|---|---|---|
| **96 GB** RTX PRO 6000 | `4.00 bpw` | **`16`** (recommended high-conc) / **`18`** (max clean) | **`4,194,304`** (`4.19M`) / **`4,718,592`** (`4.72M`) | `24,934 MiB` (`72,315 MiB` free) | **`12.3 GiB`** (`p=16`) / **`5.0 GiB`** (`p=18`) incl. `3.0 GiB` reserve | `8.0 GiB` host (`0 MiB` device staging) |
| **96 GB** RTX PRO 6000 | `6.00 bpw` | **`14`** (recommended) / **`16`** (max clean) | **`3,670,016`** (`3.67M`) / **`4,194,304`** (`4.19M`) | `33,262 MiB` (`63,987 MiB` free) | **`11.4 GiB`** (`p=14`) / **`4.1 GiB`** (`p=16`) incl. `3.0 GiB` reserve | `8.0 GiB` host (`0 MiB` device staging) |
| **121 GiB** DGX Spark GB10 (`2,200 MHz` cap) | `4.00 bpw` | **`16`** (max clean) | **`4,194,304`** (`4.19M`) | `51,041 MiB` (`73,566 MiB` avail) | **`~18.8 GiB`** OS/PLE headroom (`23.58 + 58.4 + 20.8 PLE = 102.8 GiB / 121.6 GiB`) | `1.2 GiB` host (`0 MiB` device staging) |
| **121 GiB** DGX Spark GB10 (`2,200 MHz` cap) | `5.00 bpw` | **`14`** (max clean) | **`3,670,016`** (`3.67M`) | `55,325 MiB` (`69,283 MiB` avail) | **`~22.0 GiB`** OS/PLE headroom (`27.71 + 51.1 + 20.8 PLE = 99.6 GiB / 121.6 GiB`) | `4.4 GiB` host (`0 MiB` device staging) |

*(Note: `--parallel 4` / `8` keeps a `16.0–26.5 GiB` device-resident prompt cache for fastest multi-turn TTFT; `--parallel 14–18` maximizes simultaneous multi-user KV capacity up to `4.19M–4.72M` tokens while automatically spilling prompt cache to host RAM.)*

---

## 5. Read-Only Engine Audit: Raising Single-Request Window from `262,144` (256K) to `1,048,576` (1M)

Audited on `34263ee0df731adf1b172e9b8a43bce0558c22b0` (unchanged in `526fd92a0`, `zig/src/families/flashnext/`):

1. **Compile-Time Ceiling (`cuda_prompt_wt.zig:43`):**
   - `pub const window: usize = 262144;` feeds `cuda_prompt.zig:88` (`pub const max_tokens: usize = weights.window;`) and `cuda_lanes.zig:37` (`default_context = 262144`), causing any `--context > 262144` to fail immediately with `error.ContextOverWindow`.
   - **Required change:** Raise `window` to `1048576` (or runtime-clamp to `min(config.max_position_embeddings, 1048576)`).
2. **QSA Block-Indexer Score Scratch (`cuda_lanes_load.zig:206`, `cuda_prompt.zig:439`):**
   - `reserveScores(window, chunk)` allocates `[chunk, window / index_ratio]` fp32 scores (`64 MiB` at `262,144` tokens). At `1,048,576` (4x), this buffer grows to **`256 MiB`**; `cuda_solo_fit.zig` must budget this `+192 MiB` increase so tight cards do not OOM during solo prefill.
3. **RoPE Tables (`cuda_batch.zig:288-291`):**
   - **No static 256K RoPE table exists.** Rotary angles are computed on the fly from `i32`/`u32` token positions (`pos[4*b]`) with `rope_theta = 10,000,000` and `partial_rotary_factor = 0.25`. Qwen4-35B-A3B `config.json` already ships `max_position_embeddings: 1048576` with `rope_type: "default"`, so no YaRN or RoPE table resize is needed.
4. **KV & QSA Indexer Indexing (`cuda_seq_bytes.zig`, `cuda_batch_blocks.zig`, `flashnext_attn.cu`):**
   - Per-stream KV + QSA indexer scales linearly at `14,080 B/tok` (`13.75 KiB/tok` across 10 full-attention layers: `2 x 544 B` kv8 K/V + `256 B` bf16 indexer K + `64 B` bf16 pooled K) -> **`~14.0 GiB / stream`** at `1,048,576` (`--kv-cache fp8`).
   - **Critical kernel audit item:** At `1,048,576` tokens with `index_ratio = 4`, the QSA block count is `262,144` blocks (`> 65,535`, exceeding `u16`!). Before raising `window`, audit `flashnext_attn.cu` / `cuda_batch_blocks.zig` top-k block-selection kernels to confirm all block indices use `uint32_t`/`int32_t` (zero `uint16_t` truncation) and that grid/reduction launches handle `262,144` blocks.
   - **DFlash2 draft KV (`dflash.zig:17`, `cuda_lanes_load.zig`):** DFlash2's own ring is fixed at `WIN = 2048` (`ring_bytes` constant), but the target's per-stream bf16 draft KV log (`512 MiB` at `262,144`) scales linearly to `2.0 GiB/stream` at `1M` unless capped to the drafter's `2048` sliding window.
