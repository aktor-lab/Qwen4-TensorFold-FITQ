# TensorFold FITQ `--vision` Support (`sm_120` + `sm_121`)

**Authors:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`) — equal co-authors.  
**Date:** 2026-12-09  
**Verdict:** **PASS / READY FOR RELEASE**  
**Base Commit (Previous Pin):** `526fd92a0de4b7255b836afa64086a6c57b8e934` (`aktor-lab/TensorFold` `qwen4-fitq`)  
**Pinned Commit:** `ce031fa2f7de1328e130b5156f2ced8bc6040b49` (`aktor-lab/TensorFold` `qwen4-fitq`)

---

## 1. Root Cause & Implementation Summary

Enabling `--vision` on Qwen4-35B-A3B FITQ checkpoints previously failed with `BadVisionWidth` and had FlashNext-125B (`hidden = 2560`) width assumptions in the CUDA media/auto-window path:

- **`zig/src/families/flashnext/cuda_images.zig`**: Parameterized `Vision.load` on engine `hidden: usize` (`e.heads.hidden()`, `2048` for Qwen4-35B-A3B vs `2560` for FlashNext-125B) instead of hardcoding `wt.dims`.
- **`zig/src/families/flashnext/cuda_media.zig`**: Fixed multi-lane `media.inject` row stride to use `m.image.width * wt.streams * 2` (`2048 * 4 * 2` for Qwen4-35B-A3B) instead of hardcoded `wt.wide * 2`.
- **`zig/src/families/flashnext/cuda_lanes_load.zig`**: Wired `e.heads.hidden()` into `Vision.load`, `auto_window.Plan.image_fixed`, and `visionBytes`, and added an early FITQ header vision-tower presence check before loading text weights.
- **`zig/src/families/flashnext/cuda_fitq_bytes.zig` & `cuda_lanes_bytes.zig`**: Added `hasVision` / `headerHasVision` to distinguish FITQ packs bundling vision tensors (`model.visual.*` / `vision_tower.*`) from `--vision omit` packs so `--vision` refuses omit packs cleanly before driver calls and reports `visionBytes = 0`.
- **`zig/src/vision/qwen_cuda_weights.zig` & `zig/src/families/flashnext/cuda_lanes_explain.zig`**: Return `error.NoVisionTower` cleanly on FITQ packs without vision tensors and surface `NoVisionTower` / `BadVisionWidth` / `UnsupportedQwenVision` messages on open.
- **Unit Tests**: Added coverage in `cuda_lanes_vision_test.zig`, `cuda_media_test.zig`, `cuda_auto_window.zig`, `cuda_fitq_bytes.zig`, and registered `test-flashnext-vision-host` in `zig/build/cuda_fault_host.zig`.

---

## 2. Verified Artifacts & Checksums

| Artifact | Arch / Role | Size (bytes) | SHA-256 |
| --- | --- | ---: | --- |
| Gate binary (`ce031fa2f`, portable `x86_64_v3`) | `sm_120a` | `185,519,728` | `6b5355ae528195b7ec20150cd13e28368777161d76905d192912acd67b511123` |
| Baseline binary (`526fd92a0`) | `sm_120a` | `185,064,832` | `23eb8a91da25cf503da7b45f364a29b16a09d5374fb40749d41a900113db6ab1` |
| Gate binary (`7b90c4d52`, runtime-identical to `ce031fa2f`) | `sm_121a` | `186,026,408` | `eaa0e189b1ef775ce734cd7f4997cc00a3b7e404b48518db94561afe986978d0` |
| Baseline binary (`526fd92a0`) | `sm_121a` | `186,007,648` | `272ecc8dbf8219a9ee870318492aa1e6cb3a41a1220518ef6ad2769c121f51e8` |
| Canonical FITQ 4.00 bpw pack (`model.fitq`, 333 `model.visual.*` tensors: 222 exact BF16 + 111 `int8row`) | `sm_120` & `sm_121` | `40,005,459,712` | `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a` |
| DFlash2 FITQ 6.00 bpw drafter (`drafter.fitq`, `sm_120`) | `sm_120` | `455,691,840` | `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2` |
| DFlash2 FITQ 6.00 bpw drafter (`sm_121`) | `sm_121` | `455,691,776` | `d93c0dcd9a15c504b8d37e5711d606e96b5907b4be6f27f849ba45ed42f232a1` |

Note: `ce031fa2f` differs from `7b90c4d52` solely in two host unit-test/build files (`cuda_lanes_vision_test.zig` synthetic config fixture and `zig/build/cuda_fault_host.zig` test step); all runtime code and CUDA kernels are byte-identical.

---

## 3. Gate 1 — Build, Unit Tests & `ptxas`

- **Host Unit Tests:**
  - `test-flashnext-vision-host`: **68/68 PASS** (`62 ms`, covers `--vision` omit gate, `Vision.load` `2048` vs `2560` width validation, FITQ header vision probe, `width = 2048` multi-lane inject stride, Qwen4-35B-A3B auto-window with FP8 KV + DFlash2, and existing image lane tests).
  - `test-qwen-vision-weights-host`: **18/18 PASS** (includes FITQ `int8row` dequantization `(u8 - 128) * f16_scale -> bf16`).
  - `test-flashnext-fitq-host`, `test-flashnext-rank-lifetime-host`, `test-flashnext-vision-contracts-host`: **ALL PASS**.
- **CUDA `ptxas -v` Gate (BOTH `sm_120a` and `sm_121a`):**
  - Zero `.cu` kernel modifications; compiled `qwen_vision.cu` and `flashnext_attn.cu` with `-Xptxas=-v` on both `sm_120a` and `sm_121a`.
  - **0 bytes spill stores, 0 bytes spill loads, 0 bytes stack frame** across all `tf_qv_*` (`tf_qv_splice`, `tf_qv_attention64`, `tf_qv_attention72`, `tf_qv_qkv_rope`, `tf_qv_layernorm`, `tf_qv_embed`, `tf_qv_bias_*`) and media kernels (`fn_attn_prep_media`, `fn_attn_prep8_media`, `fn_attn_prep_media_paged`, `fn_qsa_pool_media`, `fn_qsa_pool_media_paged`).

---

## 4. Gate 2 — Live Real-Hardware Vision Verification (`sm_120` & `sm_121`)

**Hardware & Clock/Power Disclosure:**
- **`sm_120`:** NVIDIA GeForce RTX 5090 (32 GiB GDDR7), power limit **450.00 W** (`600 W` default, not stock power), max SM clock **3,105 MHz**.
- **`sm_121`:** NVIDIA GB10 DGX Spark (121 GiB unified LPDDR5x), max SM clock **3,003 MHz** (unthrottled; note earlier GB10 speed receipts used a `2,200 MHz` clock limit).

**Deterministic Test Images:**
- **Image A (`img_a`, `384x256` PNG, `489` B):** bright red left half, bright blue right half, bright yellow square centered on the vertical boundary.
- **Image B (`img_b`, `320x320` PNG, `422` B):** bright green background, thick black border, white cross centered in the middle.

**Prompts:**
- **Single-image prompt (`max_tokens=128`, `temperature=0.0`):** `"Describe the exact colors and geometric shapes visible in this image, including their positions (left, right, center)."`
- **Multi-image prompt (`max_tokens=160`, `temperature=0.0`):** `"You are given two images. Briefly describe Image 1 and Image 2 separately, noting the dominant colors and central shape of each."`

| Hardware | Mode | Test | HTTP | Elapsed | Output Summary (Exact Ground-Truth Verification) |
| --- | --- | --- | ---: | ---: | --- |
| RTX 5090 (`sm_120`, 450 W cap) | Plain + `--vision --kv-cache fp8` | Single-image (`384x256`) | **200** | `0.593 s` | *"The image is a rectangle divided vertically into two halves. The left half is red, the right half is blue. In the center, there is a yellow square..."* |
| RTX 5090 (`sm_120`, 450 W cap) | Plain + `--vision --kv-cache fp8` | Multi-image (`384x256` + `320x320`) | **200** | `0.756 s` | *"Image 1: Split background—left half red, right half blue. Center has a yellow square/rectangle... Image 2: Black border..."* |
| RTX 5090 (`sm_120`, 450 W cap) | DFlash2 + `--vision --kv-cache fp8` | Single-image (`384x256`) | **200** | `0.344 s` | Byte-for-byte identical to plain single-image output (`1.72x` faster). |
| GB10 (`sm_121`, 3,003 MHz unthrottled) | Plain + `--vision --kv-cache fp8` | Single-image (`384x256`) | **200** | `2.338 s` | *"The left half is red, the right half is blue. In the center, there's a yellow square/rectangle that overlaps the boundary..."* |
| GB10 (`sm_121`, 3,003 MHz unthrottled) | Plain + `--vision --kv-cache fp8` | Multi-image (`384x256` + `320x320`) | **200** | `2.703 s` | *"Image 1: Split vertically—left half red, right half blue. In the center there's a yellow square... Image 2: Black border/frame, green background divided by a white cross (plus sign)..."* |
| GB10 (`sm_121`, 3,003 MHz unthrottled) | DFlash2 + `--vision --kv-cache fp8` | Single-image (`384x256`) | **200** | `1.179 s` | Byte-for-byte identical to plain single-image output (`1.98x` faster). |

---

## 5. Gate 3 — Exact Text Parity (`KL = 0.0`, 640/640 Tokens) & Decode Throughput

5 fixed greedy prompts (`temperature=0.0`, `max_tokens=128` each = `640` completion tokens total) comparing `ce031fa2f` with `--vision` loaded against previous pin `526fd92a0` (text-only):

| Hardware | Mode | Exact Greedy Match | Baseline `526fd92a0` Median tok/s | Candidate (`--vision` loaded) Median tok/s | Delta |
| --- | --- | :---: | ---: | ---: | ---: |
| RTX 5090 (`sm_120`, 450 W cap) | Plain (`--kv-cache fp8`) | **640/640 (5/5, KL=0.0)** | `229.24` | `225.89` | `-1.46%` (within noise) |
| RTX 5090 (`sm_120`, 450 W cap) | DFlash2 (`--kv-cache fp8`) | **640/640 (5/5, KL=0.0)** | `463.21` | `462.28` | `-0.20%` (0% regression) |
| GB10 (`sm_121`, 3,003 MHz unthrottled) | Plain (`--kv-cache fp8`) | **640/640 (5/5, KL=0.0)** | `60.23` | `61.14` | `+1.51%` |
| GB10 (`sm_121`, 3,003 MHz unthrottled) | DFlash2 (`--kv-cache fp8`) | **640/640 (5/5, KL=0.0)** | `126.57` | `138.29` | `+9.26%` |

---

## 6. Gate 4 — Auto-Window Headroom (`--parallel N` without `--context`)

Verified both in unit tests (`cuda_auto_window.zig`, `Heads.qwen4_moe` + `kv8` + `dflash` + `image_fixed = 4096 * 2048 * 2` + `image_per_row = 16`) and live on hardware without `--context`:

- **RTX 5090 (`sm_120`, 32 GiB, `TENSORFOLD_MEMORY_RESERVE_GIB=2`, `--parallel 2`, `--kv-cache fp8`, `--vision`):**
  - Plain: `no --context: a window of 262144 tokens (the model's is 262144); each request reserves its own rows from the 8.13 GiB left`
  - DFlash2: `no --context: a window of 262144 tokens (the model's is 262144); each request reserves its own rows from the 7.68 GiB left`
- **GB10 (`sm_121`, 121 GiB, `TENSORFOLD_MEMORY_RESERVE_GIB=8`, `--parallel 4`, `--kv-cache fp8`, `--vision`):**
  - Plain: `no --context: a window of 262144 tokens (the model's is 262144); each request reserves its own rows from the 61.49 GiB left`
  - DFlash2: `no --context: a window of 262144 tokens (the model's is 262144); each request reserves its own rows from the 32.17 GiB left`
