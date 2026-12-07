# Consolidated Release-Gate Qualify — FITQ Head `251bf834c` (B10+B8) vs `b17dea4a8` (B5+B6) on RTX PRO 6000 (`sm_120`)

**Equal collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**Verdict: `KEEP` — RELEASE-READY** (`0` block findings).

- **Scope note:** This release gate covered `4.00` bpw; the `6.00` bpw RTX PRO 6000 table remains on its verified `b17dea4a` receipt (`receipts/rtxpro6000-fitq-b5-b6-b17dea4a8-qualify-20261207/README.md`).
- **Exact Greedy Parity (`4.00` bpw, `plain` & `dflash2`, `c=1/8/16/64`):** `0` mismatches (`KL = 0.0`) across `716/716` Phase 1 streams / `53,504` generated tokens (`712` primary streams / `52,736` tokens + `4` streams / `768` tokens on `4.00 bpw dflash2 c=1` confirmation), plus `6/6` exact TTFT prompts (`96` tokens) and `6/6` exact retrieval prompts, with `0` CUDA graph capture failures across all runs.
- **Prefill TTFT ABBA (`4K` & `32K`, `4.00` bpw, `c=1 plain`, B8 48 KiB `promptCompact direct_w3`):**
  - `4K` (`4,096` tok): **`332.35 ms -> 208.33 ms`** (**`-37.31%` TTFT**, **`+59.53%` prefill tok/s**: `12,324.6 -> 19,660.9` tok/s), `0` parity mismatches.
  - `32K` (`32,768` tok): **`2,715.27 ms -> 1,697.82 ms`** (**`-37.47%` TTFT**, **`+59.93%` prefill tok/s**: `12,068.0 -> 19,300.0` tok/s), `0` parity mismatches.
- **Long-Context Retrieval (`32K` & `128K`, `4.00` bpw):** `6/6` PASS (`3/3` at `32K` / `31,964–31,966` tok, `3/3` at `128K` / `123,972` tok across depths `0.1/0.5/0.9`), `head == baseline` (`100% == 100%`), **`6/6` exact token-ID parity**, `0` graph failures (`1,517` nodes), with `128K` wall time reduced from **`10.49–10.50 s -> 6.68–6.71 s`** (`-36.2%`).
- **Concurrent `c=64` Soak (head `251bf834c`, `4.00` bpw):** `512/512` requests ok (`8/8` rounds cycling `prose`/`code`/`conv`/`structured`), **`0` errors**, **`0` graph failures**, `10` captures / `417` replays at **`1,507..1,517` nodes**, mean **`937.27` tok/s** (`880.48..1,039.17`, drift `-3.96%`, CV `5.56%`; vs `560.50` tok/s on `b17dea4a8`).
- **Throughput ABBA (`32/32` `(mode, c, workload)` cells on `4.00` bpw, stock `600 W / 3,090 MHz` clocks):** Mean stream delta **`+43.54%`** across all 32 cells, with zero regressions outside drift/noise on any workload.
- **`ptxas -v` (`flashnext_batch.cu`, `sm_120`):** Identical register/spill profile to `b17dea4a8` — **`0` new spills** (`0 bytes spill stores, 0 bytes spill loads` across all entry functions).

## 1. Provenance & Pinned Assets

- **Target GPU:** NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB GDDR7, 188 SMs, `sm_120`, stock `600 W` power limit / `3,090 MHz` max SM clock).
- **Head Under Test:** `aktor-lab/TensorFold` branch `qwen4-fitq` @ `251bf834c841c1e06e90e930e3c2c1438dc12add` (stacked B10 64-lane `round_streams`/`attn_lanes`/`PleLanes` + `vm10MaxRows=64`, VRAM-fitted multi-stream prefill chunk up to `8192`, DFlash2 default `plain_streams=5`, and B8 48 KiB `promptCompact direct_w3` prefill on 99 KiB Blackwell GPUs).
- **Baseline:** `aktor-lab/TensorFold` branch `qwen4-fitq` @ `b17dea4a8c864fee67eb439b9e57243137a7bea6` (`receipts/rtxpro6000-fitq-b5-b6-b17dea4a8-qualify-20261207/README.md`).
- **Build Mode:** Both `tf-b17dea4a` and `tf-251bf834` built in identical `-Doptimize=safe` release mode (`tensorfold-native 1.3.7`, `zig 0.17.0`, CUDA `13.1`, `-Dsm=120`).

| Asset | Identity | Size (Bytes) | Verified SHA-256 |
|---|---|---:|---|
| Baseline binary | `tf-b17dea4a` (`qwen4-fitq@b17dea4a8`, `sm_120`, `-Doptimize=safe`) | `182,702,248` | `39a8ea52b53c6c455cf617f56053d45f6f7ccd487cd0f8c19233ed809e0a65dc` |
| Head binary | `tf-251bf834` (`qwen4-fitq@251bf834c`, `sm_120`, `-Doptimize=safe`) | `182,715,416` | `aa70fab3dbff9e153f3b35ab88e432db946aee769782cbfdd1f910ef97eb7e45` |
| FITQ 4.00 bpw pack | `Qwen4-35B-A3B-FITQ-4.00bpw/model.fitq` | `40,005,459,712` | `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a` |
| DFlash2 drafter | `Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw/drafter.fitq` | `455,691,840` | `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2` |

- **Clocks & Power (identical pre-run, post-run, and across all phases):** stock `600 W` power limit / `3,090 MHz` max SM clock (`stock: true`, no clock lock):
  ```json
  {"lock_units": [], "power_limit_w": 600.0, "power_default_w": 600.0, "max_sm_mhz": 3090, "stock": true}
  ```

## 2. Exact Greedy Parity & Decode Graph Integrity

Server flags: `serve <pack> --backend cuda --no-update-check --drafter off|<drafter> --context 8192 --parallel 64 --no-thinking --prompt-cache-gib 0`, greedy (`temperature=0`, `ignore_eos=True`, `return_token_ids=True`), `1,024`-token prompts, decode caps (`192` tok at `c=1`, `96` tok at `c=8/16`, `64` tok at `c=64`). Token IDs compared bit-for-bit across `A1 == B1 == B2 == A2` for every stream and every workload (`prose`, `code`, `conv`, `structured`).

- **Total checked (Phase 1):** `716` streams / `53,504` tokens (`712` primary streams / `52,736` tokens across `c=1/8/16/64` `plain` & `dflash2` + `4` streams / `768` tokens in `4.00 bpw dflash2 c=1` confirmation).
- **Total checked (Phase 2 TTFT + Retrieval):** `6/6` TTFT prompts (`4K`/`32K`, `96` tokens across 4 arms) + `6/6` retrieval prompts (`32K`/`128K`).
- **Mismatches:** **`0`** (`KL = 0.0` on every cell).
- **CUDA Decode Graph Nodes (`plain`, `0` failures across all arms):**
  - `4.00 bpw`: baseline `1,491..1,579` (`23` captures) -> head **`1,491..1,547`** (`14–15` captures, `-32` max nodes at `c=64`).

## 3. Prefill TTFT ABBA (`4K` & `32K`) & Long-Context Retrieval (`32K` & `128K`, `4.00` bpw)

Server flags: `--context 131072 --parallel 1 --drafter off --no-thinking --prompt-cache-gib 0`, greedy (`temperature=0`).

### 3.1 Prefill TTFT ABBA (3 reps/arm, `max_tokens=16`, `prose`)

| Prompt | TTFT A (`A1`/`A2`) ms | TTFT B (`B1`/`B2`) ms | **TTFT Δ** | Prefill A tok/s | Prefill B tok/s | **Prefill Δ** | A Drift / B Spread | Exact |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `4K` (`4,096` tok) | 332.35 (`331.11`/`333.58`) | 208.33 (`208.41`/`208.26`) | **-37.31%** | 12,324.6 | 19,660.9 | **+59.53%** | `+0.75%` / `-0.07%` | PASS |
| `32K` (`32,768` tok) | 2,715.27 (`2,713.88`/`2,716.65`) | 1,697.82 (`1,695.47`/`1,700.17`) | **-37.47%** | 12,068.0 | 19,300.0 | **+59.93%** | `+0.10%` / `+0.28%` | PASS |

### 3.2 Long-Context Needle Retrieval (`32K` & `128K`, `max_tokens=32`)

| Context | Depth | Prompt Tokens | Expected Code | Baseline (`b17dea4a`) | Head (`251bf834`) | Exact IDs | Base / Head Wall (s) |
|---|---:|---:|---|---|---|---|---|
| `32K` | `0.1` | 31,964 | `XK92-7741-BLUE` | PASS (`XK92-7741-BLUE`) | PASS (`XK92-7741-BLUE`) | PASS | 2.74 / 1.75 |
| `32K` | `0.5` | 31,966 | `QM48-3019-JADE` | PASS (`QM48-3019-JADE`) | PASS (`QM48-3019-JADE`) | PASS | 2.73 / 1.73 |
| `32K` | `0.9` | 31,966 | `TR75-8824-AMBER` | PASS (`TR75-8824-AMBER`) | PASS (`TR75-8824-AMBER`) | PASS | 2.72 / 1.73 |
| `128K` | `0.1` | 123,972 | `VN63-5190-COBALT` | PASS (`VN63-5190-COBALT`) | PASS (`VN63-5190-COBALT`) | PASS | 10.50 / 6.68 |
| `128K` | `0.5` | 123,972 | `LP29-6402-SILVER` | PASS (`LP29-6402-SILVER`) | PASS (`LP29-6402-SILVER`) | PASS | 10.49 / 6.69 |
| `128K` | `0.9` | 123,972 | `HD81-9357-CORAL` | PASS (`HD81-9357-CORAL`) | PASS (`HD81-9357-CORAL`) | PASS | 10.49 / 6.71 |

- **Summary:** `32K`: `3/3` baseline == `3/3` head (`3/3` exact IDs); `128K`: `3/3` baseline == `3/3` head (`3/3` exact IDs); `0` graph failures (`1,517` nodes).

## 4. Concurrent `c=64` Soak (Head `251bf834c`, `4.00` bpw)

Server flags: `4.00` bpw, `--context 8192 --parallel 64 --drafter off --no-thinking --prompt-cache-gib 0`, `1,024`-token prompts, `64` decode tokens/stream, 8 rounds cycling `prose`/`code`/`conv`/`structured`.

| Concurrency | Rounds | Requests OK | Errors | Mean Stream tok/s | Min / Max tok/s | 1st-vs-2nd Half Drift | CV | Graph Nodes | Graph Failures |
|---:|---:|---:|---:|---:|---|---:|---:|---|---:|
| `c=64` | `8/8` | `512/512` | `0` | `937.27` | `880.48` / `1,039.17` | `-3.96%` | `5.56%` | `1,507..1,517` (`10` caps / `417` replays) | **`0`** |

## 5. Throughput ABBA (`251bf834c` vs `b17dea4a8`, FITQ `4.00` bpw, Stock `600 W / 3,090 MHz` Clocks)

Interleaved cold `A1 -> B1 -> B2 -> A2` per mode on stock `600 W / 3,090 MHz` clocks, gating `prose`, `code`, `conv`, and `structured` separately (`8K` context, `1,024`-token prompts).

| Mode / `c` | Workload | Stream A (`A1`/`A2`) tok/s | Stream B (`B1`/`B2`) tok/s | **Stream Δ** | A Drift / B Spread | E2E A tok/s | E2E B tok/s | **E2E Δ** | Exact |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| `plain c=1` | `prose` | 162.15 (`161.8`/`162.5`) | 161.91 (`162.5`/`161.4`) | **-0.14%** | `+0.48%` / `-0.68%` | 151.71 | 154.63 | **+1.92%** | PASS |
| `plain c=1` | `code` | 164.00 (`164.3`/`163.7`) | 164.21 (`164.3`/`164.1`) | **+0.13%** | `-0.37%` / `-0.08%` | 153.35 | 156.80 | **+2.25%** | PASS |
| `plain c=1` | `conv` | 164.09 (`164.5`/`163.7`) | 164.05 (`164.2`/`163.9`) | **-0.03%** | `-0.50%` / `-0.16%` | 153.50 | 156.78 | **+2.14%** | PASS |
| `plain c=1` | `structured` | 164.28 (`164.7`/`163.9`) | 164.06 (`164.1`/`164.0`) | **-0.14%** | `-0.52%` / `-0.03%` | 153.60 | 156.77 | **+2.06%** | PASS |
| `plain c=8` | `prose` | 585.62 (`588.0`/`583.3`) | 991.00 (`993.0`/`989.0`) | **+69.22%** | `-0.79%` / `-0.40%` | 536.49 | 664.43 | **+23.85%** | PASS |
| `plain c=8` | `code` | 592.51 (`594.0`/`591.1`) | 1,015.68 (`1,016.4`/`1,014.9`) | **+71.42%** | `-0.49%` / `-0.15%` | 541.93 | 673.92 | **+24.36%** | PASS |
| `plain c=8` | `conv` | 579.89 (`581.0`/`578.8`) | 973.42 (`973.7`/`973.1`) | **+67.86%** | `-0.36%` / `-0.06%` | 531.68 | 656.24 | **+23.43%** | PASS |
| `plain c=8` | `structured` | 599.77 (`601.3`/`598.2`) | 1,034.24 (`1,033.8`/`1,034.7`) | **+72.44%** | `-0.51%` / `+0.09%` | 548.10 | 683.32 | **+24.67%** | PASS |
| `plain c=16` | `prose` | 709.78 (`711.2`/`708.3`) | 1,126.60 (`1,127.5`/`1,125.7`) | **+58.73%** | `-0.41%` / `-0.17%` | 673.32 | 879.71 | **+30.65%** | PASS |
| `plain c=16` | `code` | 737.52 (`739.3`/`735.7`) | 1,197.57 (`1,200.5`/`1,194.7`) | **+62.38%** | `-0.49%` / `-0.48%` | 698.37 | 920.92 | **+31.87%** | PASS |
| `plain c=16` | `conv` | 711.91 (`709.4`/`714.4`) | 1,144.52 (`1,145.3`/`1,143.7`) | **+60.77%** | `+0.70%` / `-0.14%` | 676.00 | 891.37 | **+31.86%** | PASS |
| `plain c=16` | `structured` | 731.87 (`732.0`/`731.7`) | 1,052.45 (`1,199.2`/`905.8`) | **+43.80%** | `-0.04%` / `-24.47%` | 692.60 | 899.90 | **+29.93%** | PASS |
| `plain c=64` | `prose` | 560.65 (`569.3`/`552.0`) | 932.16 (`955.8`/`908.6`) | **+66.26%** | `-3.03%` / `-4.94%` | 557.99 | 922.90 | **+65.40%** | PASS |
| `plain c=64` | `code` | 543.26 (`546.8`/`539.7`) | 1,015.80 (`1,014.4`/`1,017.2`) | **+86.98%** | `-1.31%` / `+0.29%` | 541.52 | 953.91 | **+76.15%** | PASS |
| `plain c=64` | `conv` | 574.33 (`576.2`/`572.5`) | 929.58 (`917.2`/`942.0`) | **+61.85%** | `-0.64%` / `+2.70%` | 570.66 | 916.12 | **+60.54%** | PASS |
| `plain c=64` | `structured` | 550.79 (`539.1`/`562.5`) | 1,005.71 (`991.0`/`1,020.4`) | **+82.59%** | `+4.35%` / `+2.96%` | 549.47 | 968.37 | **+76.24%** | PASS |
| `dflash2 c=1` | `prose` | 171.75 (`172.2`/`171.3`) | 171.44 (`171.3`/`171.5`) | **-0.18%** | `-0.50%` / `+0.11%` | 159.40 | 162.58 | **+1.99%** | PASS |
| `dflash2 c=1` | `code` | 249.45 (`271.7`/`227.2`) | 247.29 (`271.6`/`222.9`) | **-0.87%** | `-16.40%` / `-17.92%` | 222.34 | 227.22 | **+2.19%** | PASS |
| `dflash2 c=1` | `conv` | 195.67 (`196.1`/`195.3`) | 195.81 (`195.8`/`195.8`) | **+0.08%** | `-0.41%` / `-0.03%` | 179.96 | 184.53 | **+2.54%** | PASS |
| `dflash2 c=1` | `structured` | 254.48 (`254.8`/`254.1`) | 255.61 (`256.1`/`255.2`) | **+0.44%** | `-0.27%` / `-0.35%` | 227.71 | 236.07 | **+3.67%** | PASS |
| `dflash2 c=8` | `prose` | 499.13 (`501.1`/`497.1`) | 783.43 (`779.4`/`787.5`) | **+56.96%** | `-0.80%` / `+1.05%` | 453.85 | 550.61 | **+21.32%** | PASS |
| `dflash2 c=8` | `code` | 567.03 (`566.9`/`567.1`) | 951.12 (`964.2`/`938.0`) | **+67.74%** | `+0.04%` / `-2.72%` | 508.28 | 625.67 | **+23.10%** | PASS |
| `dflash2 c=8` | `conv` | 555.57 (`555.5`/`555.7`) | 898.30 (`911.7`/`884.9`) | **+61.69%** | `+0.04%` / `-2.95%` | 498.58 | 603.11 | **+20.97%** | PASS |
| `dflash2 c=8` | `structured` | 575.63 (`574.4`/`576.9`) | 855.45 (`868.7`/`842.2`) | **+48.61%** | `+0.45%` / `-3.04%` | 513.52 | 591.73 | **+15.23%** | PASS |
| `dflash2 c=16` | `prose` | 586.91 (`581.1`/`592.7`) | 814.31 (`812.8`/`815.8`) | **+38.75%** | `+2.00%` / `+0.36%` | 552.71 | 658.26 | **+19.10%** | PASS |
| `dflash2 c=16` | `code` | 671.78 (`670.1`/`673.5`) | 925.17 (`828.9`/`1,021.4`) | **+37.72%** | `+0.50%` / `+23.22%` | 620.89 | 766.67 | **+23.48%** | PASS |
| `dflash2 c=16` | `conv` | 613.33 (`612.7`/`614.0`) | 884.31 (`921.1`/`847.5`) | **+44.18%** | `+0.21%` / `-7.98%` | 573.92 | 690.39 | **+20.29%** | PASS |
| `dflash2 c=16` | `structured` | 653.02 (`645.7`/`660.4`) | 947.18 (`950.7`/`943.7`) | **+45.05%** | `+2.27%` / `-0.74%` | 605.33 | 746.37 | **+23.30%** | PASS |
| `dflash2 c=64` | `prose` | 481.77 (`472.0`/`491.5`) | 707.71 (`719.0`/`696.5`) | **+46.90%** | `+4.13%` / `-3.13%` | 480.78 | 702.11 | **+46.04%** | PASS |
| `dflash2 c=64` | `code` | 492.90 (`494.5`/`491.3`) | 719.33 (`733.6`/`705.1`) | **+45.94%** | `-0.65%` / `-3.88%` | 491.95 | 716.59 | **+45.66%** | PASS |
| `dflash2 c=64` | `conv` | 497.08 (`495.8`/`498.4`) | 719.39 (`732.2`/`706.5`) | **+44.72%** | `+0.52%` / `-3.51%` | 496.56 | 719.16 | **+44.83%** | PASS |
| `dflash2 c=64` | `structured` | 507.39 (`498.6`/`516.2`) | 768.10 (`799.9`/`736.3`) | **+51.38%** | `+3.52%` / `-7.94%` | 506.92 | 740.39 | **+46.06%** | PASS |

*Transparency note on `4.00 bpw dflash2 c=1`:* In the initial sweep, `B1 structured` had a single transient hiccup (`217.9` tok/s vs `B2=254.4`, `A1=251.7`, `A2=252.6`, yielding `-6.34%` with `+16.76%` B spread). A fresh ABBA confirmation resolved cleanly to `prose -0.18%`, `code -0.87%`, `conv +0.08%`, `structured +0.44%` (E2E `+1.99%..+3.67%`) with `0` parity mismatches.
