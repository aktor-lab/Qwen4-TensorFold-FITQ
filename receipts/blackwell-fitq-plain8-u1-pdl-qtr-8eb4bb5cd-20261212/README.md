# TensorFold `8eb4bb5cd` Dual-Arch `plain8_u1` PDL + `NW=8` + 32-Row Quarter-Block Qualification (2026-12-12)

**Equal collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).
**Engine commit:** [`aktor-lab/TensorFold`](https://github.com/aktor-lab/TensorFold/commit/8eb4bb5cdb7d9ea408ba52a54403f06473a41632) `qwen4-fitq` @ `8eb4bb5cdb7d9ea408ba52a54403f06473a41632` (`8eb4bb5cd`) atop `1b61bf0dae8deea58670991c32c2a4b65a233d6f` (`1b61bf0da`).
**Change summary:** `fitq: enable PDL 2-half overlap, NW=8, and 32-row qtr wave-fill on plain8_u1` (`fitq_dec.cu`, `fitq_t8_u1.cuh`, `fitq_rf.zig` — `.pdl = r.pdl` launch attribute, 2-half PDL weight prefetch + `fitq_pdl_launch()`, `NW=8` `plain8_u1`, and zero-atomic 32-row quarter-block `tf_fitq_dec_plain8_u1_qtr`).

---

## 1. Verdict & Overview

- **Verdict:** **`PASS` / `KEEP`** across all three dual-arch qualification setups below (`sm_120` stock RTX PRO 6000 Blackwell 96 GB and `sm_121` DGX Spark GB10 121 GiB).
- **Exact Greedy Parity (`KL=0.0`):** **`8/8` cells (`1,024/1,024` tokens, `0` mismatches)** in every measured setup across `prose`, `code`, `conv`, and `structured` in both plain (`--no-drafts` / `--spec 0`) and DFlash2 hybrid suffix (`--drafter` / `--spec 8`, `TF_DFLASH2_SUFFIX=1`).
- **`ptxas -v` Spill Gate:** `6` kernel entries checked on `sm_120a` (`nvcc 13.1.115`) and `6` kernel entries checked on `sm_121a` (`nvcc 13.0.88`): **`0` register spills, `0 B` stack frame** on both architectures.
- **Asset Provenance Note:** The three measured setups below used distinct model/drafter asset combinations and clock policies; each setup's exact asset SHA-256s and clock/power disclosures are kept strictly separate.

---

## 2. Setup A — `sm_120` Gates 2/3 on Pinned `v1.0.3` Assets (RTX PRO 6000 Blackwell 96 GB, Stock Clocks)

- **Hardware & Clocks:** NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`96 GB` / `97,887 MiB`, `sm_120`, `188 SMs`, stock `600.00 W / 3,090 MHz`, `stock: true`, `32 C -> 56 C` idle, `63–64 C` under load, `TF_DFLASH2_SUFFIX=1`).
- **Artifacts & SHA-256s:**

| Artifact | Commit / Version | Size (Bytes) | SHA-256 |
|---|---|---:|---|
| Baseline `tensorfold-native` (`sm_120a`) | `1b61bf0da` | `188,191,232` | `fcf324d6b44cb26635d78a4fdd0009126bb8cb6eb06e338ea9c8f6e602608552` |
| Candidate `tensorfold-native` (`sm_120a`) | `8eb4bb5cd` | `188,191,232` | `5332cd56aee3664a86c7fe3e9be98668e53fa126d9750a4878a48db8fc9e8806` |
| Pinned Model (`model.fitq`) | `FITQ v1.0.3 4.00 bpw` | `39,960,516,608` | `1197886db8cc168643509cd2ab92762ff9b76936d09a872a943ed1a69244b796` |
| Pinned Drafter (`drafter.fitq`) | `DFlash2-FITQ-6.00bpw` | `455,691,840` | `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2` |

- **Tier-0 `ptxas -v` (`sm_120a`, `nvcc 13.1.115`):** `6` kernel entries checked, `0` register spills, `0 B` stack frame:
  - `tf_fitq_dec_plain8_u1`: `128` regs / `4096 B` SMEM
  - `tf_fitq_dec_plain8_u1_sums`: `128` regs / `4096 B` SMEM
  - `tf_fitq_dec_plain8_u1_qtr`: `87` regs / `512 B` SMEM
- **Exact Greedy Parity:** **`8/8` cells (`1,024/1,024` tokens, `KL=0.0`, `0` mismatches)** across `prose`, `code`, `conv`, `structured` (`--spec 0` plain and `--spec 8` DFlash2 + `TF_DFLASH2_SUFFIX=1`).
- **Paired `c=1`/`c=4`/`c=8` ABBA (`A1->B1->B2->A2`, Cold Server Restart per Arm, `--context 16384 --parallel 8`, `TF_DFLASH2_SUFFIX=1`, Aggregate Completion tok/s):**

| Concurrency | Workload | `A1` (`1b61bf0da`) | `B1` (`8eb4bb5cd`) | `B2` (`8eb4bb5cd`) | `A2` (`1b61bf0da`) | Baseline Mean | Candidate Mean | Delta |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `c=1` | `prose` | `209.056` | `214.933` | `223.782` | `169.927` | `189.492` | `219.358` | `+15.761%` |
| `c=1` | `code` | `159.585` | `153.591` | `156.996` | `153.956` | `156.771` | `155.294` | `-0.942%` |
| `c=1` | `conv` | `203.735` | `203.697` | `181.980` | `206.309` | `205.022` | `192.839` | `-5.942%` |
| `c=4` | `prose` | `350.659` | `344.855` | `369.605` | `368.110` | `359.385` | `357.230` | `-0.600%` |
| `c=4` | `code` | `182.512` | `184.752` | `181.502` | `183.534` | `183.023` | `183.127` | `+0.057%` |
| `c=4` | `conv` | `303.185` | `297.698` | `306.980` | `284.430` | `293.808` | `302.339` | `+2.904%` |
| `c=8` | `prose` | `423.569` | `427.787` | `428.087` | `410.887` | `417.228` | `427.937` | `+2.567%` |
| `c=8` | `code` | `196.892` | `198.719` | `193.921` | `190.989` | `193.941` | `196.320` | `+1.227%` |
| `c=8` | `conv` | `340.457` | `338.835` | `333.179` | `337.005` | `338.731` | `336.007` | `-0.804%` |

- **Long-Context (`--context 73728 --parallel 1`, `TF_DFLASH2_SUFFIX=1`, pinned `v1.0.3` assets):**
  - `16,404` prompt tokens -> `128` completion tokens: **HTTP 200 PASS**, `1.265 s` wall (`101.153` E2E tok/s), `26,076 / 97,887 MiB` VRAM, `63 C`.
  - `32,757` prompt tokens -> `128` completion tokens: **HTTP 200 PASS**, `1.758 s` wall (`72.811` E2E tok/s), `27,948 / 97,887 MiB` VRAM, `64 C`.
- **Soak (`--context 16384 --parallel 4`, 5 consecutive `c=4` mixed-workload waves = `20` requests):**
  - **`20/20` HTTP 200 PASS** (`0` errors, `0` empty/degenerate outputs).
  - Wave aggregate tok/s: `211.365`, `230.849`, `217.099`, `222.901`, `216.497` (mean `219.742 tok/s`).
  - VRAM: `24,620 MiB -> 35,260 MiB` (`97,887 MiB` total, `55 C -> 64 C`, stable).

---

## 3. Setup B — `sm_120` `plain8_u1` `c=1` Direct-Exercise (RTX PRO 6000 Blackwell 96 GB, Stock Clocks, Prior Pack + External BF16 Drafter)

- **Hardware & Clocks:** NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`96 GB`, `sm_120`, `188 SMs`, stock `600.0 W / 3,090 MHz`, `stock: true`, `29 C -> 50 C`).
- **Assets (explicitly distinct from Setup A):** Measured on prior `4.00 bpw` pack (`4067a980`) + external BF16 DFlash2 drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`), `TF_DFLASH2_SUFFIX=1`.
- **Exact Greedy Parity:** **`8/8` cells (`1,024/1,024` tokens, `KL=0.0`, `0` mismatches)** across `prose`, `code`, `conv`, `structured` in both `plain` and `df2_hybrid`.
- **Plain `c=1` ABBA (`8K` calibrated, `reps=3`, `max_tokens=200`, cold server restart per arm):**

| Workload | Baseline `1b61bf0da` (tok/s) | Candidate `8eb4bb5cd` (tok/s) | Delta | Non-Overlapping |
|---|---:|---:|---:|---|
| `prose` | `226.095` (`A=[225.79, 226.40]`) | `229.315` (`B=[229.22, 229.41]`) | **`+1.424%`** | Yes |
| `code` | `226.130` (`A=[226.07, 226.19]`) | `229.470` (`B=[229.20, 229.74]`) | **`+1.477%`** | Yes |
| `conv` | `226.015` (`A=[225.95, 226.08]`) | `229.530` (`B=[229.49, 229.57]`) | **`+1.555%`** | Yes |
| `structured` | `225.970` (`A=[225.82, 226.12]`) | `229.035` (`B=[228.74, 229.33]`) | **`+1.356%`** | Yes |

- **DFlash2 + Hybrid Suffix ON (`df2_hybrid c=1`, `8K` calibrated, `reps=3`, `max_tokens=200`):**

| Workload | Baseline `1b61bf0da` (tok/s) | Candidate `8eb4bb5cd` (tok/s) | Delta | Overlap |
|---|---:|---:|---:|---|
| `prose` | `382.840` (`A1=382.78, A2=382.90`) | `379.570` (`B1=383.01, B2=376.13`) | `-0.854%` | Overlapping (`<1%` guard) |
| `code` | `458.355` (`A1=441.89, A2=474.82`) | `473.225` (`B1=473.70, B2=472.75`) | `+3.244%` | Overlapping |
| `conv` | `410.130` | `409.840` | `-0.071%` | Overlapping (flat) |
| `structured` | `407.820` | `404.670` | `-0.772%` | Overlapping (`<1%` guard) |

---

## 4. Setup C — `sm_121` DGX Spark GB10 Arm (`2,200 MHz` Operating SM Clock Cap Disclosed, `stock: false`, Prior Pack + Prior Drafter)

- **Hardware & Clock Disclosure:** NVIDIA GB10 DGX Spark (`sm_121`, `121 GiB`, `48 SMs`). **Operating SM clock cap: `2,200 MHz` (`stock: false` — not stock clocks;** telemetry `208 MHz -> 2,190 MHz`, `max_sm_mhz=3,003`, `3.79 W -> 8.29 W`, `50 C -> 57 C`).
- **Toolchain (`aarch64`):** `zig 0.17.0`, `nvcc 13.0.88` (`-Dsm=121 -Doptimize=ReleaseFast`).
- **Artifacts & SHA-256s (explicitly prior `4.00 bpw` pack + prior `6.00 bpw` drafter — NOT `v1.0.3` / `47406efe`):**

| Artifact | Commit / Version | Size (Bytes) | SHA-256 |
|---|---|---:|---|
| Baseline `tensorfold-native` (`sm_121a`) | `1b61bf0da` | — | `0f6614a7b3c34485084aa9720db963a8bb3f6376b6e1c40c5b97a2da61998785` |
| Candidate `tensorfold-native` (`sm_121a`) | `8eb4bb5cd` | `188,654,240` | `cab81e60af77adb75ce96c23fbeb53d24bd49c7a4b2f895409a121ba5a58c14e` |
| Prior Model (`model.fitq`) | Prior `4.00 bpw` pack (`4067a980`) | — | `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a` |
| Prior Drafter (`drafter.fitq`) | Prior `6.00 bpw` drafter (`d93c0dcd`) | — | `d93c0dcd9a15c504b8d37e5711d606e96b5907b4be6f27f849ba45ed42f232a1` |

- **Tier-0 `ptxas -v` (`sm_121a`, `nvcc 13.0.88`):** `6` kernel entries checked, `0` register spills, `0 B` stack frame:
  - `tf_fitq_dec_plain8_u1_qtr`: `85` regs / `512 B` SMEM
  - `tf_fitq_dec_plain8_u1_sums`: `124` regs / `4096 B` SMEM
  - `tf_fitq_dec_plain8_u1`: `128` regs / `4096 B` SMEM
- **Exact Greedy Parity:** **`8/8` cells (`1,024/1,024` tokens, `KL=0.0`, `0` mismatches)** across `prose`, `code`, `conv`, `structured` in both `plain` (`--no-drafts`) and `df2_hybrid` (`--drafter`, `TF_DFLASH2_SUFFIX=1`).
- **Plain `c=1` ABBA (`reps=3`, `max_tokens=200`, cold server restart per arm):**

| Workload | Baseline `1b61bf0da` (tok/s) | Candidate `8eb4bb5cd` (tok/s) | Delta | Notes |
|---|---:|---:|---:|---|
| `prose` | `64.933` (`A=[65.365, 64.500]`) | `65.197` (`B=[65.407, 64.988]`) | `+0.407%` | Overlapping |
| `code` | `63.195` (`A=[61.645, 64.746]`) | `64.878` (`B=[64.982, 64.774]`) | **`+2.663%`** | Non-overlapping |
| `conv` | `65.268` | `65.092` | `-0.270%` | Overlapping (`<1%` guard) |
| `structured` | `65.216` | `64.864` | `-0.540%` | Overlapping (`<1%` guard) |

- **DFlash2 + Hybrid Suffix ON (`df2_hybrid c=1`, `reps=3`, `max_tokens=200`, `TF_DFLASH2_SUFFIX=1`):**

| Workload | Baseline `1b61bf0da` (tok/s) | Candidate `8eb4bb5cd` (tok/s) | Delta | Notes |
|---|---:|---:|---:|---|
| `prose` | `118.954` (`A=[119.402, 118.506]`) | `119.500` (`B=[119.949, 119.051]`) | `+0.459%` | Overlapping |
| `code` | `144.579` (`A=[144.079, 145.080]`) | `145.399` (`B=[144.721, 146.077]`) | `+0.567%` | Overlapping |
| `conv` | `107.866` | `107.526` | `-0.315%` | Overlapping (`<1%` guard) |
| `structured` | `107.161` | `107.394` | `+0.217%` | Overlapping |
