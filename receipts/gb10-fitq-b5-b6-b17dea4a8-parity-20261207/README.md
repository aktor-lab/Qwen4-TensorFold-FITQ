# DGX Spark GB10 (`sm_121a`) Compile, `ptxas -v`, and Exact Greedy Parity for FITQ B5 (`b9b3ce2b`) & B6 (`b17dea4a8`)

**Equal collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

## Per-Commit Verdicts

| Commit | `sm_121a` Compile | `ptxas -v` vs `0892d1ae1` | Exact Greedy Parity (`c=1/16/64`, plain+DF2) | DF2 vs Plain | Graph Failures / Memguard | **Verdict** |
|---|---|---|---|---|---|---|
| **B5** `b9b3ce2bc8d098132a1583abc2dfe575b6b1320c` | **PASS** | **PASS** (`0` new spills) | **PASS** (`168/168` streams, `34,816/34,816` tok, `0` mismatches, `KL=0.0`) | `0` mismatches (`84/84`) | `0` / `0` | **PASS (KEEP)** |
| **B6** `b17dea4a8c864fee67eb439b9e57243137a7bea6` (stacked on B5) | **PASS** | **PASS** (`0` new spills across `+13` new kernels) | **PASS** (`168/168` streams, `34,816/34,816` tok, `0` mismatches vs `0892d1ae1` & `b9b3ce2b`, `KL=0.0`) | `0` mismatches (`84/84`) | `0` / `0` | **PASS (KEEP)** |

---

## 1. Provenance & Verified Assets (NVIDIA DGX Spark GB10 `sm_121a`, 121 GiB Unified)

- **Target GPU:** NVIDIA DGX Spark GB10 (`sm_121a`, 121 GiB unified memory) with a **`2,200 MHz` GPU clock limit** (`nvidia-smi -lgc 300,2200`, not stock clocks).
- **Toolchain (identical across parent, B5, B6):** `zig 0.17.0` (`aarch64-linux`), `nvcc` CUDA `13.0.88` (`V13.0.88`, `Build cuda_13.0.r13.0/compiler.36424714_0`), `tensorfold-native 1.3.7`.
- **Build command:** `zig build native -Doptimize=safe -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121a -Dcommit=<sha>`.

| Asset | Identity | Size (Bytes) | Verified SHA-256 |
|---|---|---:|---|
| Parent binary | `tf-0892d1ae` (`0892d1ae13a19aee11027afffa2ae30029421f54`, `sm_121a`) | `182,448,664` | `346691e3484a686e75df64d9698c70fab3314d85be4fda15a12b5a909a545473` |
| B5 binary | `tf-b9b3ce2b` (`b9b3ce2bc8d098132a1583abc2dfe575b6b1320c`, `sm_121a`) | `182,251,296` | `e98cd5f3b6b397e3953492ffe6e88f1df26d76cbd5c8f7896cda7013ca4bab99` |
| B6 binary (stacked head) | `tf-b17dea4a` (`b17dea4a8c864fee67eb439b9e57243137a7bea6`, `sm_121a`) | `182,551,368` | `766008a467a11c37fc87f1d133416caffcec82781094b48fd074acdcab8a6e1d` |
| Model pack | `Qwen4-35B-A3B-FITQ-5.00bpw/model.fitq` | `44,169,242,560` | `33846eb957e7fec42d1242d90aa21d52ad71048823ff7cb5db580c3732b052b9` |
| DFlash2 drafter | `Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw/drafter.fitq` | `455,691,840` | `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2` |

- **Clocks (unaltered pre-run and post-run):** `2,200 MHz` GPU clock limit engaged (`nvidia-smi -lgc 300,2200`, `stock: false`):
  ```json
  {
    "lock_units": [
      {
        "name": "gpu-clock-2200.service",
        "enabled": "enabled",
        "active": "active",
        "engaged": true,
        "nvidia_smi": "nvidia-smi -lgc 300,2200"
      },
      {
        "name": "gpu-clock-cap.service",
        "enabled": "disabled",
        "active": "inactive",
        "engaged": false,
        "nvidia_smi": "nvidia-smi -lgc 0,2000"
      }
    ],
    "power_limit_w": null,
    "power_default_w": null,
    "max_sm_mhz": 3003,
    "stock": false
  }
  ```

---

## 2. `ptxas -v` Verification (`sm_121a`)

Compiled directly with `nvcc --fatbin -arch=sm_121a -Xptxas=-v` matching TensorFold's CUDA kernel build flags:
- **`qwen4_moe_batch`** (`zig/kernels/cuda/flashnext_batch.cu`, `-O3 --fmad=false -DFN_GDN_VALUE_HEADS=32`):
  - Parent (`0892d1ae1`): `60` kernels.
  - **B5 (`b9b3ce2b`) vs Parent:** `60/60` kernels, **`0` new spills**, `0` stack regressions.
  - **B6 (`b17dea4a8`) vs Parent / B5:** `60/60` kernels, **`0` new spills**.
- **`qmmf`** (`zig/kernels/cuda/qmmf.cu`, `-O3`):
  - Parent (`0892d1ae1`) & B5 (`b9b3ce2b`): `129` kernels.
  - **B6 (`b17dea4a8`) vs Parent & B5:** `142` kernels (`+13` new kernels), **`0` new spills** across all existing and new kernels:

| New B6 Kernel (`sm_121a`) | Regs | Stack (B) | Spills (st/ld) | Barriers |
|---|---:|---:|---|---:|
| `qmmf_kernel<4,32,32,1,4,4,F32=0/1,CLUSTER=0/1,false>` (4 insts) | 40 | 0 | 0 / 0 | 1 |
| `qmmf_kernel<4,16,8,1,1,4,F32=0/1,CLUSTER=0,false>` (2 insts) | 46 | 0 | 0 / 0 | 0 |
| `qmmf_kernel<4,16,8,1,1,4,F32=0/1,CLUSTER=1,false>` (2 insts) | 60 | 0 | 0 / 0 | 1 |
| `tf_qmmf_group_bf16_bm32_half_c` | 40 | 0 | 0 / 0 | 1 |
| `tf_qmmf_group_bf16_bm32_half` | 47 | 0 | 0 / 0 | 1 |
| `tf_qmmf_group_bf16_bm32_c` | 46 | 0 | 0 / 0 | 1 |
| `tf_qmmf_group_bf16_bm32` | 52 | 0 | 0 / 0 | 1 |
| `tf_qmmf_shared32_half` | 48 | 0 | 0 / 0 | 1 |

---

## 3. Exact Greedy Parity Gate

Server flags (under a memory guard: 2.5 GiB soft / 4 s hold / 1.0 GiB hard):
`serve <pack> --backend cuda --no-update-check --drafter off|<drafter> --context 8192 --parallel <C> --no-thinking --prompt-cache-gib 0 --max-inflight 128`

4,096-token prompts across all 4 workloads (`prose`, `code`, `conv`, `structured`), greedy (`temperature=0`, `ignore_eos=true`, `return_token_ids=true`), decode caps (`256` at `c=1/16`, `192` at `c=64`).

### 3.1 Per-Cell Parity & CUDA Decode Graph Node Counts

| Cell | Streams | Tokens | B5 vs `0892d1ae1` Mismatches | B6 vs `0892d1ae1` Mismatches | B6 vs B5 Mismatches | Parent Graph Nodes | B5 Graph Nodes | B6 Graph Nodes | Graph Failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plain c=1` | 4 | 1,024 | 0 | 0 | 0 | 1,319 | 1,319 | **1,279** (`-40`) | 0 |
| `plain c=16` | 16 | 4,096 | 0 | 0 | 0 | 1,389 | 1,389 | **1,349** (`-40`) | 0 |
| `plain c=64` | 64 | 12,288 | 0 | 0 | 0 | 4,241 | **1,421** (`-2,820`) | **1,381** (`-2,860`) | 0 |
| `dflash2 c=1` | 4 | 1,024 | 0 | 0 | 0 | — | — | — | 0 |
| `dflash2 c=16` | 16 | 4,096 | 0 | 0 | 0 | — | — | — | 0 |
| `dflash2 c=64` | 64 | 12,288 | 0 | 0 | 0 | — | — | — | 0 |
| **Total** | **168** | **34,816** | **0 (`KL=0.0`)** | **0 (`KL=0.0`)** | **0 (`KL=0.0`)** | — | — | — | **0** |

### 3.2 Per-Workload Parity Breakdown (`prose`, `code`, `conv`, `structured`)

| Workload | Streams | Tokens | B5 vs `0892d1ae1` Mismatches | B6 vs `0892d1ae1` Mismatches | B6 vs B5 Mismatches |
|---|---:|---:|---:|---:|---:|
| `prose` | 42 | 8,704 | 0 | 0 | 0 |
| `code` | 42 | 8,704 | 0 | 0 | 0 |
| `conv` | 42 | 8,704 | 0 | 0 | 0 |
| `structured` | 42 | 8,704 | 0 | 0 | 0 |
| **Total** | **168** | **34,816** | **0** | **0** | **0** |

- **Output token stream SHA-256 prefix (all 168 streams):** `c05469f40890f008` identical across `parent (0892d1ae1)`, `B5 (b9b3ce2b)`, and `B6 (b17dea4a8)`.
- **DF2 vs plain self-consistency:** `0` mismatches across all `84/84` pairs for both B5 and B6.
- **Memory guard triggers:** `0` across all 18 server runs.
