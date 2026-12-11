# TensorFold `1b61bf0da` — Dual-Arch `widecopy-127` (`sm_120` + `sm_121`) Verification (`KL=0.0`)

- **Equal co-authors:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)
- **Date:** 2026-12-11
- **Public Engine Pin:** [`aktor-lab/TensorFold`](https://github.com/aktor-lab/TensorFold/tree/qwen4-fitq) `qwen4-fitq` @ [`1b61bf0dae8deea58670991c32c2a4b65a233d6f`](https://github.com/aktor-lab/TensorFold/commit/1b61bf0dae8deea58670991c32c2a4b65a233d6f) (`1b61bf0da` / `1b61bf0d`, atop `c22110545ac9a245820be93a48bb376b8bfcd354`)
- **Tree identity disclosure:** Public `qwen4-fitq` head `1b61bf0dae8deea58670991c32c2a4b65a233d6f` has byte-identical git tree `1c6818d2d375b2882f7fe44100a86b63f0ed6aa6` to the measured release candidate (`0` source-code or binary differences; only commit-message metadata was cleaned for public release).
- **Verdict:** **`KEEP` / PASS** across all 4 Blackwell GPUs (DGX Spark GB10 `sm_121`, RTX 5090 32 GB `sm_120`, RTX PRO 4500 32 GB `sm_120`, RTX PRO 6000 96 GB `sm_120`) with **`0` parity mismatches (100% bit-identical greedy `KL=0.0`)** and **`0` `.cu`/`.cuh` diffs (`0` `ptxas` spills / `0 B` stack on both `sm_120a` and `sm_121a`)**.

---

## 1. Architecture & Policy Summary

- **Host-only Zig change (`0` CUDA kernel edits):** Widens lone-stream suffix copy windows from `31` up to `127` drafted tokens (`128` rows) when `TF_DFLASH2_SUFFIX=1` is enabled:
  - **`sm_120` (`cap == 120`, `sms >= 80`, single-slot `slots <= 1`):** `mtp.wideCopies` calls `mtp.widen(suffixRows())` (`mtp.window() == 128`, reusing the shared score slab; `wideRowCost(0) = 0.024`; `0.025` lone-stream tree row cost on `113..176`-SM `sm_120` cards). Multi-slot servers (`slots > 1`) stay on the standard `32`-row path with zero overhead.
  - **`sm_121` (DGX Spark GB10, any slot count including 16-slot preset):** `mtp.wideCopiesShared` sets `mtp.lone_rows = 128` while keeping `mtp.window() == 32`. A single `mtp.Wide` buffer set (`cuda_mtp_wide.zig`, `~0.25 GiB`) is lazily allocated on `Cuda.wide` on the first confirmed lone-stream wide copy (`full_copy_streak >= 1`), lent to that stream for `n > 32` verify windows using `wideRowCost(1) = 0.011`, and returned on non-wide windows, tree/batch verify, or `Draft.deinit()`.
- **Safe widening & thinking-ON short-copy guard:**
  - Tracks `full_copy_streak: u8` in `SuffixPolicy` (incremented when `proposed >= 31` and `accepted >= 31`, reset on miss or any non-suffix DFlash2 round via `resetWideStreak()`).
  - Requires `full_copy_streak >= 1` before widening past `31` and collapses wide verify buckets to `{31, 63, 127}` (at most 2 wide verify graphs instead of 4; confirmed sustained copies jump `31 -> 127` in 1 step).
  - Guards `dr.policy.observeTime()` with `dr.last_verify_rows <= df.BLOCK * requests.len`.
- **Host unit tests:** `zig test zig/src/families/flashnext/drafts.zig` (`10/10` PASS) and `zig build test-flashnext-nonfinite-host` (PASS).

---

## 2. Pinned Assets, Builds & Clock/Power Disclosures

- **Pinned FITQ 4.00 bpw pack:** `sha256:4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a` (`40,005,459,712 B`)
- **Pinned DFlash2 6.00 bpw drafter:** `sha256:47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2` (`455,691,840 B`)
- **Build commands:**
  - `sm_121` (ARM64 DGX Spark): `zig build native -Dsm=121 -Doptimize=fast` (Zig `0.17.0`, CUDA `13.0`)
  - `sm_120` (portable `x86_64_v3`): `zig build native -Dnvcc=<nvcc> -Dtarget=x86_64-linux-gnu.2.39 -Dfixed-cpu=true -Dcpu=x86_64_v3 -Doptimize=safe -Dsm=120 -Dstrip=true`
- **Measured binaries (SHA-256):**
  - **DGX Spark GB10 (`sm_121`):** base `c2211054` `ff0d3dd992b7f1bfbf9d856c23c98228be578da4d845159a029638eac6335849` (`188,714,320 B`), candidate `1b61bf0da` `80a3e4a5d05c62d2587eed569c265f756f32838b8e279d569394a875c3da201f` (`188,755,896 B`)
  - **RTX 5090 32 GB (`sm_120`):** base `c2211054` `ab6adea3121d824278bc80b70364454d3017e0afb99bd94eee8c6d55505643af` (`108,690,824 B`), candidate `1b61bf0da` `3b582c3f0691721fea1162bb49baef2f6ae1844f9916a20aa73d6e039cf8b3e8` (`108,697,736 B`)
  - **RTX PRO 4500 32 GB (`sm_120`):** base `c2211054` `e5dbb54dcd03f54aa51d82c3876fbe87254259153be6d741361151a575c344da`, candidate `1b61bf0da` `a8b4e4c5b2af4d2f0c6501a3106445bef15f17564431a52ad9e86e0533142c54`
  - **RTX PRO 6000 96 GB (`sm_120`):** base `c2211054` `9459525f942cbfffc167af1b4ad3dd186806474a8f69904461818dbb23711cd8`, candidate `1b61bf0da` `47fce29bafb62cfbb496984b44053fcc505aa4374fe0c9e0b189d9183927fcca`
- **Clock & power disclosures:**
  - **DGX Spark GB10 (`sm_121`):** `2,200 MHz` GPU clock limit active (`nvidia-smi -lgc`, `stock: false`; max boost `3,003 MHz`).
  - **RTX 5090 32 GB (`sm_120`, 170 SMs):** `450.00 W` power limit untouched (`600 W` default, `3,105 MHz` max SM clock).
  - **RTX PRO 4500 32 GB (`sm_120`, 82 SMs):** stock `200 W / 3,090 MHz` (`stock: true`).
  - **RTX PRO 6000 96 GB (`sm_120`, 188 SMs):** stock `600 W / 3,090 MHz` (`stock: true`).

---

## 3. DGX Spark GB10 (`sm_121`, 16 slots, FP8 KV, 262,144 ctx, `2,200 MHz` cap disclosed)

Cold paired ABBA (`A1-B1-B2-A2`), `TF_DFLASH2_SUFFIX=1`, greedy (`T=0`). **`0 / 8` parity mismatches (`KL=0.0`)**.

| Cell | Prompt Tok | Out Tok | Base `c2211054` (A) | Cand `1b61bf0da` (B) | Delta | A-drift | Exact Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| `verbatim_copy_code` (c=1) | 4,136 | 1,600 | `643.13` | **`977.03`** | **`+51.92%`** | `0.56%` | `EXACT` (`613a6060756b8ba0`) |
| `light_edit` (c=1) | 4,155 | 1,600 | `577.07` | **`670.16`** | **`+16.13%`** | `0.40%` | `EXACT` (`b687fb6bae72a61d`) |
| `thinking_copy` (c=1, thinking ON) | 4,139 | 1,800 | `345.26` | **`403.16`** | **`+16.77%`** | `0.30%` | `EXACT` (`f051fa49e53d4a66`) |
| `copy_112k` (c=1, 171.7K ctx) | 171,693 | 1,200 | `558.03` | **`788.54`** | **`+41.31%`** | `0.22%` | `EXACT` (`fade920e95fcc97f`) |
| `prose` (c=1) | 57 | 512 | `109.57` | `109.31` | `-0.24%` | `0.02%` | `EXACT` (`c3b4c7213f965723`) |
| `code` (c=1) | 66 | 512 | `168.53` | `168.38` | `-0.09%` | `0.42%` | `EXACT` (`6539fd8e01fad987`) |
| `conv` (c=1) | 67 | 512 | `110.36` | `109.63` | `-0.66%` | `0.69%` | `EXACT` (`2cea120c1e4e1ea9`) |
| `c4_concurrent` (c=4 aggregate) | 158 | 1,024 | `234.49` | `234.19` | `-0.13%` | `0.36%` | `EXACT` (`12545e7f970b9417`) |

- Prose / code / conv unweighted mean: `129.49 -> 129.11 tok/s` (`-0.29%`, non-regression).
- 171.7K long-context TTFT: `36.553 s` (base) vs `36.553 s` (cand).

---

## 4. RTX 5090 32 GB (`sm_120`, 170 SMs, `450.00 W` cap disclosed)

### 4.1 Cold Paired ABBA (`TF_DFLASH2_SUFFIX=1`, `TF_FLASHNEXT_PLE_HOLD=mapped`)

**`0 / 15` parity mismatches (`KL=0.0`)**; A-drift `0.01%..0.61%`.

| Cell | Base `c2211054` (A) | Cand `1b61bf0da` (B) | Delta | A-drift | Tokens | Exact Parity |
|---|---:|---:|---:|---:|---:|---|
| `verbatim_copy_code` (c=1, 32K) | `2039.47` | **`2575.66`** | **`+26.29%`** | `0.03%` | 1,600 | `EXACT` (`c715d9695bb0d6b6`) |
| `verbatim_copy_bench` (c=1, 32K) | `1919.95` | **`2345.78`** | **`+22.18%`** | `0.05%` | 1,600 | `EXACT` (`d0a2c0414f9030a7`) |
| `light_edit` (c=1, 32K) | `1977.62` | **`2296.08`** | **`+16.10%`** | `0.11%` | 1,600 | `EXACT` (`85fc789cce68e947`) |
| `heavy_edit` (c=1, 32K) | `662.27` | `674.01` | `+1.77%` | `0.05%` | 1,024 | `EXACT` (`3b81ce8c1dc7210a`) |
| `prose` (c=1, 32K) | `358.44` | `360.40` | `+0.55%` | `0.07%` | 512 | `EXACT` (`2fa564fc88e93636`) |
| `code` (c=1, 32K) | `635.26` | `643.38` | `+1.28%` | `0.03%` | 512 | `EXACT` (`3d8fec8b655fdf27`) |
| `conv` (c=1, 32K) | `362.50` | `365.02` | `+0.70%` | `0.58%` | 512 | `EXACT` (`68cfbf21a9973fca`) |
| `structured` (c=1, 32K) | `629.87` | `623.95` | `-0.94%` | `0.01%` | 512 | `EXACT` (`d798751cf5702a09`) |
| `thinking_short_copy` (c=1, 32K, thinking ON) | `879.28` | `886.17` | `+0.78%` | `0.26%` | 87 | `EXACT` (`cd25ebb2deb0acdb`) |
| `thinking_verbatim_copy` (c=1, 32K, thinking ON) | `1602.22` | **`2044.68`** | **`+27.62%`** | `0.08%` | 1,200 | `EXACT` (`cdbe80bd7efcbbc2`) |
| `thinking_code` (c=1, 32K, thinking ON) | `570.07` | `574.36` | `+0.75%` | `0.17%` | 1,536 | `EXACT` (`b1d3483ee2660b9c`) |
| `thinking_short_quote` (c=1, 32K, thinking ON) | `495.60` | `504.21` | `+1.74%` | `0.61%` | 470 | `EXACT` (`13fd40043589ebbf`) |
| `copy_128k` (c=1, 128K, 104,850 prompt, E2E) | `225.41` | `234.01` | **`+3.82%`** | `0.55%` | 1,200 | `EXACT` (`c48f41f518d255d7`) |
| `c4_standard` (c=4, 32K, aggregate) | `813.88` | `815.13` | `+0.15%` | `0.23%` | 2,048 | `EXACT` (4/4) |
| `c8_standard` (c=8, 16K, aggregate) | `1286.03` | `1288.22` | `+0.17%` | `0.10%` | 4,096 | `EXACT` (8/8) |

### 4.2 3-Way Prompt-Length & Metric Comparison (40 prompts, `--parallel 1 --kv-cache fp8 --prompt-cache-gib 0`, greedy)

**`0` `token_sha256` differences across all 40 prompts × 3 arms (`KL=0.0`).** Compares baseline (`c2211054`, cap 31), unguarded widening (raw 4-bucket rule), and shipped `1b61bf0da` (`full_copy_streak >= 1` + `{31, 63, 127}` + `observeTime` guard). Group decode tok/s = `sum(completion_tokens) / sum(decode_s)`:

| Suite / Group (n) | Base `c2211054` | Unguarded | Shipped `1b61bf0da` | Shipped vs Base |
|---|---:|---:|---:|---:|
| **Fresh (32K, thinking OFF)** `fcopy` pure copy (3) | 2,995.7 | 5,671.7 | **5,747.3** | **`+91.8%`** |
| **Fresh (32K, thinking OFF)** `flight` light edits (2) | 2,716.5 | 4,520.4 | **4,375.0** | **`+61.1%`** |
| **Fresh (32K, thinking OFF)** `fheavy` / `fcode` / `fprose` (10) | 822.4 / 801.2 / 367.0 | 827.1 / 806.9 / 368.4 | 827.1 / 807.5 / 367.5 | `+0.6%` / `+0.8%` / `+0.1%` |
| **Held-out (32K, thinking OFF)** `hcopy` pure copy (3) | 3,049.6 | 6,070.4 | **6,038.9** | **`+98.0%`** |
| **Held-out (32K, thinking OFF)** `hedit` / `hcode` / `hprose` (10) | 1,229.4 / 819.4 / 369.0 | 1,286.7 / 829.8 / 369.6 | 1,265.8 / 829.9 / 369.3 | `+3.0%` / `+1.3%` / `+0.1%` |
| **Thinking ON (32K)** `fcopy` (3) / `flight` (2) / `copy-6bench` (1) | 2,328.5 / 1,635.8 / 1,170.9 | 3,533.6 / 2,022.6 / 1,287.2 | **3,545.7** / **2,020.2** / **1,267.3** | **`+52.3%`** / **`+23.5%`** / **`+8.2%`** |
| **Long Context (128K, 110K–114K prompt)** `hcopy` decode (2) | 2,709.3 | 5,134.1 | **5,071.9** | **`+87.2%`** |
| **Long Context (128K, 110K–114K prompt)** `hcopy` E2E wall (2) | 496.8 | 547.2 | **542.3** | **`+9.2%`** |
| **Long Context (128K)** `hedit` / `hcode` / `hprose` decode (4) | 1,226.5 / 677.0 / 337.0 | 1,261.1 / 689.4 / 342.3 | 1,259.0 / 686.9 / 340.6 | `+2.7%` / `+1.5%` / `+1.1%` |

- **Prompt-length & metric diagnosis:** Short copy prompts (~300–400 completion tokens, e.g. `fcopy-3ts` 319 tok: `2,450.1 -> 3,243.9 tok/s`, `+32.4%`) yield `+22%..+32%` because only a few widecopy rounds occur after ramp-up, whereas long pure copies (`fcopy-1py` 2,027 tok: `3,020.2 -> 6,150.1 tok/s`, `+103.6%`; `hcopy-3slide` 3,539 tok: `3,074.1 -> 6,221.8 tok/s`, `+102.4%`) double decode speed. At `110K–114K` prompt tokens, decode-only improves **`+87.2%`**, whereas E2E wall-clock (dominated by ~5.1 s of 113K prefill) improves **`+9.2%`** (and `+3.82%` on shorter 1,200-token completions).

---

## 5. RTX PRO 4500 32 GB (`sm_120`, 82 SMs, stock `200 W / 3,090 MHz`)

Cold paired ABBA, `TF_DFLASH2_SUFFIX=1`, `TF_FLASHNEXT_PLE_HOLD=mapped`. **`0 / 15` parity mismatches (`KL=0.0`)**.

| Cell | Base `c2211054` (A) | Cand `1b61bf0da` (B) | Delta | A-drift | Tokens | Exact Parity |
|---|---:|---:|---:|---:|---:|---|
| `verbatim_copy_code` (c=1, 32K) | `1375.77` | **`1931.34`** | **`+40.38%`** | `0.03%` | 1,600 | `EXACT` (`3e39b6b27e48014d`) |
| `verbatim_copy_bench` (c=1, 32K) | `1339.16` | **`1841.22`** | **`+37.49%`** | `3.59%` | 1,600 | `EXACT` (`d1d4b3b7ba739c27`) |
| `light_edit` (c=1, 32K) | `1165.90` | **`1410.98`** | **`+21.02%`** | `6.31%` | 1,600 | `EXACT` (`2f3e3c01de15c704`) |
| `heavy_edit` (c=1, 32K) | `406.72` | `410.49` | `+0.93%` | `4.19%` | 1,024 | `EXACT` (`1ba08dec5a41b555`) |
| `prose` (c=1, 32K) | `258.05` | `260.62` | `+1.00%` | `4.07%` | 512 | `EXACT` (`9be2d1e5e939ef44`) |
| `code` (c=1, 32K) | `312.34` | `317.06` | `+1.51%` | `4.50%` | 512 | `EXACT` (`e2ac1f9fc921dc11`) |
| `conv` (c=1, 32K) | `299.81` | `305.14` | `+1.78%` | `4.64%` | 512 | `EXACT` (`9c620daac0241347`) |
| `structured` (c=1, 32K) | `337.37` | `344.10` | `+1.99%` | `4.78%` | 512 | `EXACT` (`ba8dd1d64b4e7ec5`) |
| `thinking_short_copy` (c=1, 32K, thinking ON) | `1293.69` | **`1895.03`** | **`+46.48%`** | `5.13%` | 492 | `EXACT` (`e064a568079d85b9`) |
| `thinking_verbatim_copy` (c=1, 32K, thinking ON) | `1662.72` | **`2586.73`** | **`+55.57%`** | `5.69%` | 1,160 | `EXACT` (`b6f41cf49bfd00a2`) |
| `thinking_code` (c=1, 32K, thinking ON) | `362.53` | `366.88` | `+1.20%` | `4.13%` | 1,536 | `EXACT` (`64ecd879b8a2fe02`) |
| `thinking_short_quote` (c=1, 32K, thinking ON) | `417.83` | `431.62` | `+3.30%` | `6.67%` | 1,536 | `EXACT` (`a8d9abc8b346a54e`) |
| `copy_128k` (c=1, 128K, 111,993 prompt, E2E) | `122.53` | `125.31` | **`+2.26%`** | `0.07%` | 1,200 | `EXACT` (`f0545a8f32516892`) |
| `c4_standard` (c=4, 32K, aggregate) | `528.24` | `530.64` | `+0.45%` | `4.23%` | 2,048 | `EXACT` (4/4) |
| `c8_standard` (c=8, 16K, aggregate) | `834.82` | `823.46` | `-1.36%` | `1.38%` | 4,096 | `EXACT` (8/8) |

---

## 6. RTX PRO 6000 96 GB (`sm_120`, 188 SMs, stock `600 W / 3,090 MHz`)

Cold paired ABBA, `TF_DFLASH2_SUFFIX=1`. **`0 / 15` parity mismatches (`KL=0.0`)**. `copy_128k` ran with `--parallel 1` (`wideCopies=true`), while the 32K (`--parallel 4`) and 16K (`--parallel 8`) groups exercised the `sm_120` multi-slot guard (`slots > 1`, `wideCopies=false`).

| Cell | Server Slots | Base `c2211054` (A) | Cand `1b61bf0da` (B) | Delta | A-drift | Tokens | Exact Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| `copy_128k` (c=1, 128K, 107,029 prompt, E2E) | 1 | `262.66` | **`270.87`** | **`+3.13%`** | `0.70%` | 1,200 | `EXACT` (`b018349d250bfda9`) |
| `verbatim_copy_code` (c=1, 32K) | 4 | `1634.93` | `1632.17` | `-0.17%` | `0.49%` | 1,600 | `EXACT` |
| `verbatim_copy_bench` (c=1, 32K) | 4 | `1915.59` | `1917.44` | `+0.10%` | `0.89%` | 1,600 | `EXACT` |
| `light_edit` (c=1, 32K) | 4 | `1777.00` | `1767.20` | `-0.55%` | `0.07%` | 1,600 | `EXACT` |
| `heavy_edit` (c=1, 32K) | 4 | `590.55` | `586.85` | `-0.63%` | `4.68%` | 1,024 | `EXACT` |
| `prose` (c=1, 32K) | 4 | `353.63` | `354.81` | `+0.33%` | `0.79%` | 512 | `EXACT` |
| `code` (c=1, 32K) | 4 | `508.76` | `507.54` | `-0.24%` | `0.44%` | 512 | `EXACT` |
| `conv` (c=1, 32K) | 4 | `332.10` | `329.23` | `-0.86%` | `0.08%` | 512 | `EXACT` |
| `structured` (c=1, 32K) | 4 | `508.73` | **`578.87`** | **`+13.79%`** | `2.03%` | 512 | `EXACT` (`a1a0d86c133eb42b`) |
| `thinking_short_copy` (c=1, 32K, thinking ON) | 4 | `924.85` | `926.16` | `+0.14%` | `0.92%` | 512 | `EXACT` (`ae5dff9e678b38ec`) |
| `thinking_verbatim_copy` (c=1, 32K, thinking ON) | 4 | `1413.86` | `1415.85` | `+0.14%` | `0.44%` | 1,200 | `EXACT` (`9bacfd339909f705`) |
| `thinking_code` (c=1, 32K, thinking ON) | 4 | `489.72` | `490.00` | `+0.06%` | `0.18%` | 1,536 | `EXACT` (`9f8d3ab05b570341`) |
| `thinking_short_quote` (c=1, 32K, thinking ON) | 4 | `572.00` | `571.93` | `-0.01%` | `0.19%` | 1,536 | `EXACT` (`e49cddf503c0dbff`) |
| `c4_standard` (c=4, 32K, aggregate) | 4 | `873.80` | `853.71` | `-2.30%` | `2.49%` | 2,048 | `EXACT` (4/4) |
| `c8_standard` (c=8, 16K, aggregate) | 8 | `1332.45` | `1348.46` | `+1.20%` | `2.54%` | 4,096 | `EXACT` (8/8) |
