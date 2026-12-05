# Qwen4-35B-A3B FITQ 1.0 (`<= 4.0 bpw` Spark / 32 GB Tier) — Verification Receipt

**Collaborators:** **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**

## Summary

First end-to-end FITQ 1.0 quantization and independent verification of **`Qwen/Qwen4-35B-A3B`** on **DGX Spark (`DGX Spark #2`, NVIDIA GB10 `sm_121`)**, targeting the `<= 4.0 bpw` Spark / 32 GB tier (`vision int8`, `mtp keep`, `plain8` shared/attention/mixer/PLE/head with `--protect auto` promoting tiny bottlenecks to `exact`, `t3p5`/`t4`/`t5` routed experts, zero `t2`).

## Key Metrics

| Metric | Value |
|---|---|
| Source checkpoint | `Qwen/Qwen4-35B-A3B` (33 shards, 1,466 tensors, 105.84 GiB verified) |
| Converter | `morrowmake/fitq` @ `98378b86789e79057f51df626c98aa53492b758d` |
| `transformers` | `5.27.0.dev0` @ `c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c` |
| Calibration corpus | FITQ bundled 6-domain default corpus (`384x2048` rows) |
| Format | FITQ `1.0` |
| Trunk average width | `4.00 bpw` (total `5.61 bpw` incl. host-side `int8row` PLE table) |
| On-disk size | `40.002 GB` (`40,002,314,240 B`) |
| Text GPU VRAM weights | `17.050 GiB` |
| File SHA-256 | `2bc15c846721d44bbd33d7afda0baca96ff30602d22834a7285c2c49a62bb0a8` |
| Weights SHA-256 | `532eb895bf3bb38fc7623d5f5e8ab064149090a69969ef2c4f1fdb43695e1f5a` |
| `fitq verify` | **PASS** — `33,166 / 33,166` payload hashes, `194,287,600` FP16 scales finite, 0 warnings, 0 errors |
| `reader2/fitq_read.py` | **PASS** — `33,166` tensors, 8 source files, all checks passed in `34.7s` (max RSS `38,280 MB`) |
| Storage kinds | `exact: 855` (`852 BF16`, `3 I64`), `int8row: 240`, `packed: 21,008`, `plain8: 273`, `signs: 10,790` |
| Trellis codes | `t3p5: 7,424`, `t4: 13,072`, `t5: 512` (`0` truncation re-runs) |
| `hout` calibration | `1,819s` (head mean CE `0.9933`, MTP mean CE `1.3832`) |
| Convert + pack | `16,652s` (`34.685e9` weights packed, head LDLQ proxy `2.214e-05`) |
| Total wall time | `18,538s` (`5h 08m 58s`) |
| `memguard` (`2.5/1.0 GiB`) | `min MemAvailable = 71.67 GiB` (`75,147,572 kB`), `0` kills |

## Linked Files

- Recipe config: `configs/qwen4-35b-a3b-fitq-4p0-spark-32gb.json`
- Widthmap: `configs/qwen4-35b-a3b-fitq-4p0-spark-32gb.widthmap.json`
- Planner JSON: `receipts/qwen4-35b-a3b-fitq-4p0-plan.json`
- Verification JSON: `receipts/qwen4-35b-a3b-fitq-4p0-gb10-n2-verify.json`
