# TensorFold `3accfe344` — Windows Build Fixes, Suffix Observability & Linux Regression Qualification

**Equal co-authors:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).  
**Date:** 2026-12-12  
**Engine pin:** [`aktor-lab/TensorFold`](https://github.com/aktor-lab/TensorFold/tree/qwen4-fitq) `qwen4-fitq` @ [`3accfe344afd72063d806594301e9d293e14a0a8`](https://github.com/aktor-lab/TensorFold/commit/3accfe344afd72063d806594301e9d293e14a0a8) (previous pin: [`8eb4bb5cdb7d9ea408ba52a54403f06473a41632`](https://github.com/aktor-lab/TensorFold/commit/8eb4bb5cdb7d9ea408ba52a54403f06473a41632))  
**Issue:** [`aktor-lab/Qwen4-TensorFold-FITQ#2`](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/issues/2)

> **Scope & Platform Disclosure:** All runtime measurements below were executed on **Linux** (RTX 5090 32 GB, `sm_120`, `450 W` power limit (disclosed)), on the **prior `v1.0.2` `4.00 bpw` pack (`4067a980`)**, and measured **server decode only** (no speed claim for the newer `v1.0.3` `1197886d` pack). Windows compatibility is verified by **cross-compilation** (`zig build compile-native-cuda-windows`) and **host unit tests** (`zig build test-windows-port-host`) only — **no native Windows MSVC/CUDA 13.2 run was executed and no Windows speed claim is made**. All 8 base/patched 4-workload matches (4 Plain + 4 DFlash2) and all suffix-probe matches verify **exact greedy token identity (`token_sha256` match)**.

---

## 1. Upstream Engine Stack (`8eb4bb5cd -> 3accfe344`)

Three commits landed cleanly atop `8eb4bb5cdb7d9ea408ba52a54403f06473a41632`:

1. **`b7826e404`** — Match `__restrict__` qualifiers on the 21 explicit `fn_int4.cu` instantiations (produces **byte-identical** cubins on both `sm_120a` and `sm_121a`).
2. **`e08353d02`** — Portable single-rank Windows Zig 0.17 `sys` APIs and `req_max_proposed` per-request counter in `TF_DFLASH2_SUFFIX_LOG=1`.
3. **`3accfe344`** — WebP decoder DLL discovery on Windows and `docs/WINDOWS.md`.

---

## 2. Dual-Arch Build, Cubin Parity & Host/Recipe Tests

| Check | Arch | Result | SHA-256 / Detail |
|---|---|---|---|
| `fn_int4.cu` cubin parity vs `8eb4bb5cd` | `sm_120a` | **BYTE_IDENTICAL** | `b044b3a1d7b95a902e4d7d0404b9dfe559ba75a5b00cf7fd264c76c4d329bb3c` |
| `fn_int4.cu` cubin parity vs `8eb4bb5cd` | `sm_121a` | **BYTE_IDENTICAL** | `daf440a1d334be74a6a47819e102dc9e9204a8aa36f714f66f5c70b8361faac7` |
| `fitq_dplan.cu` `ptxas` spill check | `sm_120a` | **PASS** | `4` entries, `0` spills, `0 B` stack, max `40` regs, `1,092 B` smem |
| `fitq_dplan.cu` `ptxas` spill check | `sm_121a` | **PASS** | `4` entries, `0` spills, `0 B` stack, max `40` regs, `1,092 B` smem |
| `tensorfold-native` (`3accfe344`) | `sm_120a` | **PASS** | `5d3c19ef8cd9f062cbd525f435b8aa2c8f9f5e60df5c8e4d400e9f3c2efd5093` |
| `tensorfold-native` (`8eb4bb5cd`, matched baseline) | `sm_120a` | **PASS** | `a7b8ed023ea37893c049fbfeee5e8dfc8ebb4aee8fd1d8be5425de3bfc25b289` |
| `tensorfold-native` (`3accfe344`) | `sm_121a` | **PASS** | `645173a704861d7e9f00ec5751b14f634c2513e692e92f3b9117d19656ab1dff` |
| Zig host & Windows cross-compile/port tests (`6/6`) | Linux x86_64 | **PASS** | `compile-native-cuda-windows`, `check-native-cuda-host`, `test-windows-port-host`, `test-flashnext-fitq-host`, `test-flashnext-vision-host`, `test-tp-mailbox-host` |
| Recipe tests & dry-runs | Linux x86_64 | **PASS** | `tests/test_suffix_probe.py`, `unittest discover`, `install.sh --dry-run --preset rtx-32gb`, `tools/start.sh --help` |

*Note on `fn_int4.cu` `ptxas`:* Upstream GPTQ `fn_int4.cu` has pre-existing register spills in 4 instantiations at baseline `8eb4bb5cd`; `b7826e404` only matches `__restrict__` qualifiers on the 21 explicit instantiations and produces byte-identical cubins on both `sm_120a` and `sm_121a`.

---

## 3. Linux RTX 5090 (`sm_120`, 32 GB, `450 W` Power Limit Disclosed) Qualification

**Weights verified on the test host:**
- `model.fitq`: `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a` *(prior `v1.0.2` `4.00 bpw` pack — disclosed; pinned public `4.00 bpw` pack is `v1.0.3` `1197886db8cc168643509cd2ab92762ff9b76936d09a872a943ed1a69244b796`)*
- `drafter.fitq`: `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2` *(exact match to pinned public `aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw`)*

**Telemetry:** `110` samples, peak VRAM `26,690 MiB` (`26.06 GiB`), peak power `328.56 W` (`450 W` power limit (disclosed)), max temp `48.0 °C`, `0` warnings.

### A. Suffix Probe Matrix (`tools/suffix_probe.py`, `--context 32768 --kv-cache fp8 --no-thinking --prompt-cache-gib 0`, greedy)

| Cell | Case | `token_sha256` (12-char) | Exact vs OFF | Server Decode (tok/s) | Tok/Round | Acc Rate | `longest_exact_run_lines` | `req_rounds` | `req_hits` | `req_proposed` | `req_accepted` | `req_max_proposed` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `--parallel 1`, `SUFFIX=0`, `LOG=1` | `fresh` | `ad9337061335` | base | 716.18 | 4.92 | 0.5653 | — | 0 | 0 | 0 | 0 | 0 |
| `--parallel 1`, `SUFFIX=0`, `LOG=1` | `copy` | `c08f864cda85` | base | 2933.92 | 30.19 | 0.9994 | 78 | 0 | 0 | 0 | 0 | 0 |
| `--parallel 1`, `SUFFIX=1`, `LOG=1` | `fresh` | `ad9337061335` | **MATCH** | 713.57 | 4.92 | 0.5653 | — | 105 | 0 | 0 | 0 | 0 |
| `--parallel 1`, `SUFFIX=1`, `LOG=1` | `copy` | `c08f864cda85` | **MATCH** | **6284.92** | **88.89** | 0.9994 | 78 | 19 | 16 | 1572 | 1572 | **127** |
| `--parallel 2`, `SUFFIX=1`, `LOG=1` | `fresh` | `ad9337061335` | **MATCH** | 717.06 | 4.92 | 0.5653 | — | 105 | 0 | 0 | 0 | 0 |
| `--parallel 2`, `SUFFIX=1`, `LOG=1` | `copy` | `c08f864cda85` | **MATCH** | 2856.15 | 26.67 | 0.9846 | 78 | 61 | 49 | 1494 | 1480 | **31** |
| `--parallel 1`, `SUFFIX=1`, `LOG=0` | `fresh` | `ad9337061335` | **MATCH** | 715.79 | 4.92 | 0.5653 | — | — | — | — | — | — |
| `--parallel 1`, `SUFFIX=1`, `LOG=0` | `copy` | `c08f864cda85` | **MATCH** | **6281.00** | **88.89** | 0.9994 | 78 | — | — | — | — | — |

- Confirms `req_max_proposed=127` (`> 31`) on `--parallel 1` with `TF_DFLASH2_SUFFIX=1` (`+114.2%` copy decode tok/s, `1572/1572` suffix-accepted tokens) and exact `31`-token cap (`req_max_proposed=31`) on the `--parallel 2` 1-client control.
- Exact `token_sha256` match across all cells for both `fresh` (`ad933706133505ebc22f181d6a7613cfb73418339e9bfb6e3fc86466bc7a2d51`) and `copy` (`c08f864cda854754a63d76e77cee440949bbe7e41c4d607b6da349570171f89b`).

### B. JPEG + WebP Vision Smoke (`3accfe344`, `--vision`, pinned `libjpeg-turbo 3.1.4.1` + `libwebp 1.6.0`)

| Format | HTTP | Output | Completion Tok | Decode (tok/s) |
|---|---:|---|---:|---:|
| JPEG (`64x64` red/blue) | **200** | `"red and blue"` | 4 | 199.80 |
| WebP (`64x64` red/blue) | **200** | `"The two colors in this image are red and blue."` | 12 | 536.41 |

### C. 4-Workload Linux Server-Decode Parity & Regression Gate (`8eb4bb5cd` vs `3accfe344`, greedy, `--no-thinking`, `--prompt-cache-gib 0`, 160 tok)

| Mode | Domain | Exact Greedy Token Identity (`token_sha256`) | Baseline `8eb4bb5cd` (tok/s) | Patched `3accfe344` (tok/s) | Delta |
|---|---|---:|---:|---:|---:|
| Plain | `prose` | **EXACT** (`b85c6abde0ea`) | 233.74 | 234.07 | +0.14% |
| Plain | `code` | **EXACT** (`a7f18d9938fb`) | 242.96 | 242.86 | -0.04% |
| Plain | `conv` | **EXACT** (`03c6de12db01`) | 225.94 | 225.95 | +0.00% |
| Plain | `structured` | **EXACT** (`ec6ceda19b27`) | 220.42 | 220.35 | -0.03% |
| DFlash2 (`SUFFIX=1`) | `prose` | **EXACT** (`b85c6abde0ea`) | 403.02 | 400.92 | -0.52% |
| DFlash2 (`SUFFIX=1`) | `code` | **EXACT** (`a7f18d9938fb`) | 717.24 | 716.86 | -0.05% |
| DFlash2 (`SUFFIX=1`) | `conv` | **EXACT** (`03c6de12db01`) | 448.82 | 448.98 | +0.04% |
| DFlash2 (`SUFFIX=1`) | `structured` | **EXACT** (`ec6ceda19b27`) | 396.16 | 396.31 | +0.04% |
