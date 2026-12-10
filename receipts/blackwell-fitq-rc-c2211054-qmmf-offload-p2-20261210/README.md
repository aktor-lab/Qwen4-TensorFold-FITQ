# TensorFold `c2211054` Dual-Arch Release Qualification (`sm_120` + `sm_121`, 2026-12-10)

- **Equal Collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)
- **Prior-Art Attribution:** `ashhart/TensorFold` (`#1445` `fn_fitq_dplan`, `#1446` `rate_guard`)
- **Date:** 2026-12-10
- **Public Engine Pin:** `aktor-lab/TensorFold` `qwen4-fitq` @ `c22110545ac9a245820be93a48bb376b8bfcd354` (`c2211054`, git tree `5d523abff08f887d46eaea5a9063e69eb2faf1d4`, atop previous pin `b2e11b03e8e367a04ccc52b1cc8335f7b0685092`)
- **Hardware Tested:**
  - `sm_120`: NVIDIA RTX PRO 4500 Blackwell (`32,623 MiB` GDDR7, `82` SMs, **stock clocks**)
  - `sm_121`: NVIDIA DGX Spark GB10 (`121 GiB` unified memory, `48` SMs, `2,200 MHz` GPU clock limit disclosed via `nvidia-smi -lgc`, `stock: false`)
- **Verdict:** **`PASS`** — Dual-arch bit-exact `640/640` greedy parity (`KL = 0.0`), `0` `ptxas` spills / `0 B` stack on both `sm_120a` and `sm_121a`, `sm_120` `qmmf` prefill gains (`4K +0.92%` / `16K +0.72%`, matching `+0.93%` / `+1.15%` earlier screen), neutral/non-regressing full-VRAM decode, `12/12` per-workload `KL = 0.0` non-regressing `sm_120` Cold-Expert Offload across all three offload tiers (`24 GB DF2 +1.47%`, `16 GB DF2 +2.23%`, `16 GB plain +0.31%`) with Phase 2 `TF_FITQ_EXPERT_DPLAN` and `TF_FITQ_OFFLOAD_RATE_GUARD` strictly opt-in (`false` by default), clean `sm_121` offload refusal (`rc=1`), and 24-cell `sm_121` ABBA non-regression PASS.

---

## 1. Engine Changes (`b2e11b03e..c2211054`), Build & Lint Gates

1. **`sm_120` `qmmf` Prefill Kernel (`qmmf_sm120_prefill.cuh`):** Adds `sm_120` prefill acceleration (`M > 64` path); leaves `M <= 64` decode kernels untouched.
2. **Cold-Expert Offload Phase 2 (Strictly Opt-In, `cuda_fitq_offload.zig` + `fitq_dplan.cu`):** Adds `fn_fitq_dplan` / `fn_fitq_dcopy` and `rate_guard` (credit: `ashhart/TensorFold` `#1445`, `#1446`), with `TF_FITQ_EXPERT_DPLAN` and `TF_FITQ_OFFLOAD_RATE_GUARD` both defaulting to `false` (opt-in only) and `syncFromDevice` / `syncToDevice` / `syncTelemetryFromDevice` guarded by `p.dplanActive() and o.dplan_state_dev != null`. Default offload keeps the verified Phase 1 `cuMemcpyHtoDAsync` async DMA path.
3. **`ptxas -v` Gate (`sm_120a` & `sm_121a`):** **`0` spills (`0 B` spill stores, `0 B` spill loads, `0 B` stack frame)** across all touched kernels (`qmmf_sm120_prefill.cuh`, `fn_fitq_dcopy`, `fn_fitq_dplan`).
4. **Host Unit Tests (`zig build test-fitq-offload-host`):** **PASS** (`0` errors).

---

## 2. Verified Asset Checksums

| Asset | Build / Spec | Size (bytes) | SHA-256 |
|---|---|---:|---|
| Candidate Engine (`c2211054`) | `aktor-lab/TensorFold` `qwen4-fitq` @ `c22110545ac9a245820be93a48bb376b8bfcd354` (tree `5d523abff08f887d46eaea5a9063e69eb2faf1d4`) | — | — |
| `sm_120` Candidate Binary (`c2211054`) | `zig build native -Dtarget=x86_64-linux-gnu.2.39 -Dfixed-cpu=true -Dcpu=x86_64_v3 -Doptimize=safe -Dsm=120 -Dstrip=true` | `108,690,824` | `295a5cf406d79f2c2fe5c6f85c97a8127d0f46bac0229e4e449625d66ce355c7` |
| `sm_120` Baseline Binary (`b2e11b03e`) | Same `sm_120` build flags | `108,519,048` | `32f873479cbfe8700290cf150e44f977f08334654e83ecaeda605c89a70a5577` |
| `sm_121` Candidate Binary (`c2211054`) | `zig build native -Doptimize=safe -Dsm=121` | `187,668,744` | `7867e7aead27c1e04e1c51bb844943bc7bffc9aa49bd97017d6ab4be9d64220b` |
| `sm_121` Baseline Binary (`b2e11b03e`) | Same `sm_121` build flags | `187,453,560` | `3fb0624892c0b85e19c8c85406ee3dd281250afdda49e5e13be1d589b6824c44` |
| Pinned `FITQ-4.00bpw` Pack | `aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw` (`model.fitq`) | `40,005,459,712` | `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a` |
| Pinned `DFlash2-FITQ-6.00bpw` Drafter | `aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw` (`drafter.fitq`) | `455,691,840` | `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2` |

---

## 3. `sm_120` Qualification (RTX PRO 4500 32 GB, Stock Clocks, `TF_DFLASH2_SUFFIX=1` ON)

### 3a. Full-VRAM Parity, Prefill, Decode & Soak

- **Exact Greedy Parity:** `640/640` bit-exact (`KL = 0.0`) across `prose`, `code`, `conv`, and `structured`.
- **Prefill (`qmmf` `M > 64` path):**
  - `4K` prefill (`4,851` tok): `12,586.42 -> 12,702.10 tok/s` (**`+0.92%`**, matching `+0.93%` on the earlier `4,414`-tok screen `10,826.02 -> 10,926.87 tok/s`).
  - `16K` prefill (`19,338` tok): `12,761.34 -> 12,852.89 tok/s` (**`+0.72%`**, matching `+1.15%` on the earlier `17,584`-tok screen `11,588.05 -> 11,721.44 tok/s`).
- **Decode (`c=1/4/8`):** **Neutral / non-regressing.** The `qmmf` prefill change leaves `M <= 64` decode kernels untouched. *(Note: in an earlier `be6920d2e` ABBA screen, `A1` experienced a cold-warmup dip relative to `A2`/`B1`/`B2`; we do not claim `+6%..+10%` decode speedups from that run, and headline `sm_120` decode numbers remain the verified `b2e11b03e` baselines.)*
- **Soak & Long-Context Retrieval:** `6,305`-token needle retrieval exact recall + `512`-token soak (`212.06 tok/s`, `0` errors) **PASS**.

### 3b. Cold-Expert Offload Cold Paired ABBA (`TF_FITQ_EXPERT_OFFLOAD=1`, `TF_FLASHNEXT_PLE_HOLD=mapped`, `TF_DFLASH2_SUFFIX=1`)

With `TF_FITQ_EXPERT_DPLAN=false` and `TF_FITQ_OFFLOAD_RATE_GUARD=false` by default (Phase 1 async DMA active; Phase 2 opt-in only), all three offload tiers and all `12/12` per-workload cells pass with `640/640` exact parity (`KL = 0.0`) and non-regression vs `b2e11b03e`:

| Offload Cell | Baseline (`b2e11b03e`) | Candidate (`c2211054`) | Delta | Parity | Status |
|---|---:|---:|---:|---|---|
| 24 GB Offload DF2 (`lines=128`) | `172.36 tok/s` (`A1=175.13, A2=169.59`) | `174.89 tok/s` (`B1=175.69, B2=174.10`) | **`+1.47%`** | `640/640` (`KL = 0.0`) | **PASS** |
| 16 GB Offload DF2 (`lines=64`) | `91.91 tok/s` (`A1=91.58, A2=92.25`) | `93.96 tok/s` (`B1=91.96, B2=95.96`) | **`+2.23%`** | `640/640` (`KL = 0.0`) | **PASS** |
| 16 GB Offload Plain (`lines=64`) | `68.68 tok/s` (`A1=66.97, A2=70.38`) | `68.89 tok/s` (`B1=68.70, B2=69.08`) | **`+0.31%`** | `640/640` (`KL = 0.0`) | **PASS** |

#### Per-Workload Offload Breakdown (`12/12` cells `exact: true`, `KL = 0.0`)

| Offload Cell | Workload | Baseline (`b2e11b03e`) | Candidate (`c2211054`) | Delta | Parity |
|---|---|---:|---:|---:|---|
| 24 GB Offload DF2 (`lines=128`) | `prose` | `135.78 tok/s` | `142.67 tok/s` | `+5.07%` | exact |
| 24 GB Offload DF2 (`lines=128`) | `code` | `233.32 tok/s` | `231.30 tok/s` | `-0.86%` | exact |
| 24 GB Offload DF2 (`lines=128`) | `conv` | `158.25 tok/s` | `159.49 tok/s` | `+0.78%` | exact |
| 24 GB Offload DF2 (`lines=128`) | `structured` | `191.43 tok/s` | `190.00 tok/s` | `-0.74%` | exact |
| 16 GB Offload DF2 (`lines=64`) | `prose` | `80.99 tok/s` | `86.58 tok/s` | `+6.89%` | exact |
| 16 GB Offload DF2 (`lines=64`) | `code` | `111.80 tok/s` | `114.37 tok/s` | `+2.30%` | exact |
| 16 GB Offload DF2 (`lines=64`) | `conv` | `88.83 tok/s` | `88.12 tok/s` | `-0.79%` | exact |
| 16 GB Offload DF2 (`lines=64`) | `structured` | `91.19 tok/s` | `91.89 tok/s` | `+0.77%` | exact |
| 16 GB Offload Plain (`lines=64`) | `prose` | `67.25 tok/s` | `66.81 tok/s` | `-0.66%` | exact |
| 16 GB Offload Plain (`lines=64`) | `code` | `67.90 tok/s` | `68.20 tok/s` | `+0.44%` | exact |
| 16 GB Offload Plain (`lines=64`) | `conv` | `70.79 tok/s` | `71.21 tok/s` | `+0.60%` | exact |
| 16 GB Offload Plain (`lines=64`) | `structured` | `68.87 tok/s` | `69.49 tok/s` | `+0.91%` | exact |

---

## 4. `sm_121` Qualification (DGX Spark GB10 121 GiB, `2,200 MHz` Clock Cap, `stock: false`, `TF_DFLASH2_SUFFIX=1` ON)

- **Offload Refusal Gate (`TF_FITQ_EXPERT_OFFLOAD=1`):** Cleanly refused (`rc=1`, `sm_120`-only gate — unified-memory GB10 never offloads experts to host RAM).
- **Exact Greedy Parity:** `640/640` bit-exact (`KL = 0.0`) vs `b2e11b03e`.
- **24-Cell Cold Paired ABBA Non-Regression (`ctx=4096` & `ctx=32768`, `c=1/4/8`, `code`/`conv`/`prose`/`structured`):** **PASS** — `sm_121` execution path is unchanged vs `b2e11b03e` (mean `-0.34%` decode / `+3.71%` prefill across 24 cells). Headline DGX Spark GB10 speeds remain the verified `b2e11b03e` numbers ([`blackwell-fitq-rc-b2e11b03e-tree-hc-adaptive-20261209/README.md`](../blackwell-fitq-rc-b2e11b03e-tree-hc-adaptive-20261209/README.md)).
