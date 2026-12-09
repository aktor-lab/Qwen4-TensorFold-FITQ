# TensorFold `b2e11b03e` Dual-Arch Release Qualification (`sm_121` + `sm_120`, 2026-12-09)

- **Equal Collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)
- **Date:** 2026-12-09
- **Public Engine Pin:** `aktor-lab/TensorFold` `qwen4-fitq` @ `b2e11b03e8e367a04ccc52b1cc8335f7b0685092` (`b2e11b03e`, 4 commits atop previous pin `79c3dcb57a4f1db4420d2a07064074e9aa671ddf`)
- **Pinned Public Assets:**
  - Model: `Qwen4-35B-A3B-FITQ-4.00bpw` (`model.fitq`, `40,005,459,712 B`, SHA-256 `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a`)
  - Drafter: `DFlash2-FITQ-6.00bpw` (`drafter.fitq`, `455,691,840 B`, SHA-256 `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2`)
  - Warm-pinning profile (`sm_120` Phase 1 Offload): `configs/profiles/qwen4exp-40x256.prof` (`40,980 B`, SHA-256 `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a`)
  - Default serving env: `TF_DFLASH2_SUFFIX=1` ON

## 1. 4-Commit Stack (`79c3dcb57..b2e11b03e`), Build & Lint Gates

1. `c908d7ad8` — `fitq(cuda): fuse plain8 hc_up + hc_dense_mix_d2048 for prefill rows>=256 (exact KL=0.0)`
2. `930a91937` — `fitq(cuda): fuse exact-MMA N=4 inject tail into fn_hc_wbn_rows_*_d2048 (+5.14% 32K prefill, exact KL=0.0)`
3. `dd6c1bdac` — `flashnext,fitq(cuda): port c=1 confidence-pruned DFlash2 tree verify onto 79c3dcb57 and enable sm_121`
4. `b2e11b03e` — `flashnext: calibrate GB10 sm_121 DFlash2 adaptive row_cost, skip_ingest, plain crossover and suffix arbitration` (pure-Zig `sm_121`-gated `c>=2` policy preserving `c=1` `row_cost=0.035` and default suffix arbitration)

- **Host Tests:** `zig test` — **`17/17 PASS`** (`cuda_tree.zig` 3/3, `dflash_policy.zig` 5/5, `drafts.zig` 9/9).
- **`ptxas -v` Gate (`sm_120a` & `sm_121a`):** **`0` new spills (`0 B` spill stores, `0 B` spill loads)** across all modified CUDA translation units (`flashnext_attn.cu`, `flashnext_batch.cu`, `flashnext_hc.cu`, `glm_dflash.cu`); `0` `.cu` edits in commit #4 (`b2e11b03e`).
- **Commit Lint:** `4/4` commits PASS (`0` violations).

> **Transparent Provenance Note:** `sm_121` prefill (`4K` / `32K`), `16K` NIAH, and `c=8` soak were measured on the identical prefill commits (`c908d7ad8` + `930a91937`) before the final pure-Zig `c>=2` decode-policy commit (`b2e11b03e`), and `sm_120` was measured on the pre-commit-#4 tree (`4ee19bcde`) whose `sm_120` execution path is 100% identical to `b2e11b03e` because commit #4 is strictly `sm_121`-gated in Zig.

---

## 2. Gate Binaries & Pinned Asset Checksums

| Asset | Target / Role | Size (bytes) | SHA-256 |
| --- | --- | ---: | --- |
| Candidate binary (`b2e11b03e`, `sm_121`) | `zig build native -Doptimize=safe -Dsm=121` | `187,453,552` | `f11c8eb948d653dfee41c9743a49dcad4b844b749d01e94118ea3674e46fe966` |
| Baseline binary (`79c3dcb57`, `sm_121`) | `zig build native -Doptimize=safe -Dsm=121` | `186,524,344` | `d7ee13159f19c6c83037e01897ebe250dd00d48ee536ea63ccee50f35c6369bc` |
| Candidate binary (`4ee19bcde`, `sm_120a`) | `x86_64_v3` stripped (`-Doptimize=safe -Dsm=120`) | `108,518,920` | `bacceebd5edbe7a85782e9121aa8546db8b78f3cc3bb5efebc1e3b848a651858` |
| Baseline binary (`79c3dcb57`, `sm_120a`) | `x86_64_v3` stripped (`-Doptimize=safe -Dsm=120`) | `107,696,392` | `a6f06228a3a1c65048c4e7b136ed766685436ba5eb7772f5ffc8a443ca13f7b7` |
| `Qwen4-35B-A3B-FITQ-4.00bpw` | Canonical pinned `model.fitq` | `40,005,459,712` | `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a` |
| `DFlash2-FITQ-6.00bpw` | Canonical pinned `drafter.fitq` | `455,691,840` | `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2` |
| `qwen4exp-40x256.prof` | Canonical `(layer, expert)` warm-pinning profile | `40,980` | `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a` |

---

## 3. NVIDIA DGX Spark (`GB10`, `sm_121`, `2,200 MHz` GPU Clock Limit Disclosed, `stock: false`)

- **Hardware & Environment:** NVIDIA DGX Spark (GB10, `sm_121`, 48 SMs, 121 GiB LPDDR5X, `2,200 MHz` GPU clock limit disclosed, `stock: false`, `TF_DFLASH2_SUFFIX=1` ON).
- **Greedy Parity (`TF_DFLASH2_SUFFIX=1` ON):** **`640/640` exact `KL=0.0`** (`0` mismatches across `prose` 160/160, `code` 160/160, `conv` 160/160, `structured` 160/160).
- **16K NIAH (`c908d7ad8` + `930a91937` prefill stack):** **PASS** (exact needle `739412` retrieved, HTTP 200).
- **`c=8` Soak (`c908d7ad8` + `930a91937` prefill stack):** **PASS** (`16/16` concurrent requests HTTP 200, `0` errors, `1.68 s`).
- **HTTP 200 / Vision Non-Regression:** **PASS** (`/v1/models` HTTP 200, `/v1/chat/completions` HTTP 200; pinned text-only `4.00 bpw` pack cleanly refuses image parts with HTTP 400).

### 3a. Cold Paired ABBA Decode (`79c3dcb57` vs `b2e11b03e`, `ctx~256`, `max_tokens=128`, aggregate decode tok/s)

| Cell | A1 | A2 | Base Mean | B1 | B2 | Cand Mean | Delta | ABBA Sep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `c=1 prose` | 99.20 | 94.70 | 96.95 | 107.63 | 103.88 | 105.75 | **+9.08%** | ABOVE |
| `c=1 code` | 141.31 | 139.36 | 140.34 | 152.60 | 151.43 | 152.01 | **+8.32%** | ABOVE |
| `c=1 conv` | 92.23 | 91.75 | 91.99 | 102.49 | 101.42 | 101.95 | **+10.83%** | ABOVE |
| `c=1 structured` | 167.05 | 167.51 | 167.28 | 166.29 | 166.37 | 166.33 | -0.57% | BELOW |
| **`c=1 MEAN`** | | | **124.14** | | | **131.51** | **+5.94%** | **3/4 ABOVE** |
| `c=4 prose` | 192.00 | 190.08 | 191.04 | 201.84 | 202.38 | 202.11 | **+5.79%** | ABOVE |
| `c=4 code` | 234.22 | 228.25 | 231.24 | 237.04 | 236.49 | 236.76 | **+2.39%** | ABOVE |
| `c=4 conv` | 201.17 | 196.90 | 199.03 | 202.33 | 206.27 | 204.30 | **+2.65%** | ABOVE |
| `c=4 structured` | 311.61 | 308.51 | 310.06 | 314.11 | 312.75 | 313.43 | **+1.09%** | ABOVE |
| **`c=4 MEAN`** | | | **232.84** | | | **239.15** | **+2.71%** | **4/4 ABOVE** |
| `c=8 prose` | 291.71 | 291.16 | 291.44 | 301.21 | 302.87 | 302.04 | **+3.64%** | ABOVE |
| `c=8 code` | 328.55 | 321.43 | 324.99 | 333.70 | 331.13 | 332.41 | **+2.28%** | ABOVE |
| `c=8 conv` | 284.75 | 283.69 | 284.22 | 296.34 | 294.93 | 295.63 | **+4.02%** | ABOVE |
| `c=8 structured` | 466.35 | 468.62 | 467.49 | 451.90 | 456.12 | 454.01 | -2.88% | BELOW |
| **`c=8 MEAN`** | | | **342.04** | | | **346.02** | **+1.77%** | **3/4 ABOVE** |

### 3b. Cold Paired ABBA Prefill (`79c3dcb57` vs identical prefill commits `c908d7ad8` + `930a91937`, `c=1`, `max_tokens=16`, prefill tok/s)

| Cell | A1 | A2 | Base Mean | B1 | B2 | Cand Mean | Delta | ABBA Sep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `4K prose` | 3,584.0 | 3,609.6 | 3,596.8 | 3,860.6 | 3,989.4 | 3,925.0 | **+9.12%** | ABOVE |
| `4K code` | 4,078.7 | 4,525.4 | 4,302.1 | 4,918.6 | 4,731.5 | 4,825.1 | **+12.16%** | ABOVE |
| `4K conv` | 4,320.7 | 4,008.8 | 4,164.8 | 4,454.7 | 4,667.9 | 4,561.3 | **+9.52%** | ABOVE |
| `4K structured` | 4,453.1 | 4,708.0 | 4,580.6 | 4,848.1 | 5,058.9 | 4,953.5 | **+8.14%** | ABOVE |
| **`4K MEAN`** | | | **4,161.0** | | | **4,566.2** | **+9.74%** | **4/4 ABOVE** |
| `32K prose` | 5,051.8 | 5,096.1 | 5,074.0 | 5,689.7 | 5,661.6 | 5,675.7 | **+11.86%** | ABOVE |
| `32K code` | 5,215.4 | 5,198.0 | 5,206.7 | 5,813.0 | 5,866.6 | 5,839.8 | **+12.16%** | ABOVE |
| `32K conv` | 5,152.5 | 5,148.6 | 5,150.6 | 5,822.7 | 5,835.4 | 5,829.1 | **+13.17%** | ABOVE |
| `32K structured` | 5,196.7 | 5,203.9 | 5,200.3 | 5,865.7 | 5,865.5 | 5,865.6 | **+12.79%** | ABOVE |
| **`32K MEAN`** | | | **5,157.9** | | | **5,802.5** | **+12.50%** | **4/4 ABOVE** |

---

## 4. NVIDIA RTX PRO 4500 32 GB (`Blackwell sm_120`, 82 SMs, Stock `200 W / 3,090 MHz`)

- **Hardware & Environment:** NVIDIA RTX PRO 4500 32 GB (Blackwell `sm_120`, 82 SMs, `32,623 MiB` GDDR7, stock `200.00 W / 3,090 MHz`, temp `35.1–44.4 °C`, `TF_FLASHNEXT_PLE_HOLD=mapped`, `TF_DFLASH2_SUFFIX=1`, `--backend cuda --prompt-cache-gib 0 --no-thinking --no-update-check`).
- **Greedy Parity (Offload OFF):** **`640/640` exact `KL=0.0`** (`plain_c1` 320/320 exact, `df2_c1` 320/320 exact, cross-mode `cand df2_c1 == base plain_c1` 4/4 exact).
- **16K NIAH (`--context 24576`, DFlash2 ON):** **PASS** (`17,091` prompt tokens, TTFT `1,454.3 ms`, exact needle `BLUE-FALCON-8519-QUARTZ` retrieved).
- **`c=8` Soak (4 rounds × 8 concurrent × 128 tok):** **PASS** (`32/32` OK, `4,096` tok, `716.56` agg tok/s, `0` errors).
- **Phase 1 Cold-Expert Offload + DFlash2 (`TF_FITQ_EXPERT_OFFLOAD=1 TF_FITQ_EXPERT_LINES=128 TF_FITQ_EXPERT_PROFILE=qwen4exp-40x256.prof`):**
  - **Greedy Parity vs Offload OFF:** **`320/320` exact `KL=0.0`** (`4/4` workloads exact).
  - **VRAM Reduction:** `24,941 MiB` -> **`18,146 MiB`** (**`-6,795 MiB` saved**).
  - **Cache Telemetry:** `layers=40 cache=128/256 pin=32 scratch=8 calls=4000 hits=99181 misses=17343 hit_rate=85.12% scratch_misses=3876 evictions=13323 wave_calls=18 dma=24.333GiB dma_ms=67.73`.
- **`--vision` Multimodal Smoke Check (`--vision --kv-cache fp8` + DFlash2 6.00 bpw, `26,555 MiB` VRAM):** **PASS** — deterministic `384x256` PNG returned **HTTP 200** in **`0.351 s`**, reply `"The image is a vertical bicolor of red and blue, with a yellow square in the center."`

### 4a. Cold Paired ABBA Decode (`79c3dcb57` vs `4ee19bcde`, `sm_120` execution path identical to `b2e11b03e`, DFlash2 + `TF_DFLASH2_SUFFIX=1`)

| Concurrency | Workload | Base `79c3dcb57` (tok/s) | Cand `4ee19bcde` (tok/s) | Delta |
| --- | --- | ---: | ---: | ---: |
| `c=1` | `prose` | `212.77` | `207.69` | `-2.38%` |
| `c=1` | `code` | `301.59` | `305.12` | `+1.17%` |
| `c=1` | `conv` | `222.16` | `253.54` | **`+14.13%`** |
| `c=1` | `structured` | `424.17` | `466.17` | **`+9.90%`** |
| `c=4` | `prose` | `410.66` | `432.46` | `+5.31%` |
| `c=4` | `code` | `630.58` | `614.89` | `-2.49%` |
| `c=4` | `conv` | `483.99` | `555.41` | **`+14.76%`** |
| `c=4` | `structured` | `879.44` | `910.71` | `+3.56%` |
| `c=8` | `prose` | `646.00` | `705.88` | **`+9.27%`** |
| `c=8` | `code` | `938.32` | `1,049.19` | **`+11.82%`** |
| `c=8` | `conv` | `814.66` | `830.67` | `+1.96%` |
| `c=8` | `structured` | `1,321.12` | `1,426.90` | **`+8.01%`** |

### 4b. Cold Paired ABBA Prefill (`79c3dcb57` vs `4ee19bcde`, `--drafter off --context 24576 --parallel 1`)

| Prompt Length | Workload | Base `79c3dcb57` (tok/s) | Cand `4ee19bcde` (tok/s) | Delta |
| --- | --- | ---: | ---: | ---: |
| `4K` | `prose` | `11,958.9` | `12,306.3` | `+2.90%` |
| `4K` | `code` | `12,381.0` | `12,572.9` | `+1.55%` |
| `4K` | `conv` | `12,420.8` | `12,706.5` | `+2.30%` |
| `4K` | `structured` | `12,363.9` | `12,715.4` | `+2.84%` |
| `4K` | **Mean** | **`12,281.2`** | **`12,575.3`** | **`+2.39%`** |
| `16K` | `prose` | `12,399.7` | `12,633.9` | `+1.89%` |
| `16K` | `code` | `12,382.6` | `12,663.8` | `+2.27%` |
| `16K` | `conv` | `12,480.4` | `12,746.4` | `+2.13%` |
| `16K` | `structured` | `12,475.3` | `12,841.0` | `+2.93%` |
| `16K` | **Mean** | **`12,434.5`** | **`12,721.3`** | **`+2.31%`** |

---

*Equal collaborators: Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).*
