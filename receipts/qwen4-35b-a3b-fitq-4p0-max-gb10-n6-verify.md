# Qwen4-35B-A3B FITQ 1.0 (`4.00 bpw`, quantizer settings kept private / 24 GB & Spark Tier) — Verification Receipt

**Collaborators:** **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**

## Summary

End-to-end FITQ 1.0 quantizer settings kept private (full multi-domain sensitivity allocation + two-sided `hout` + `convert` + `verify`) quantization of **`Qwen/Qwen4-35B-A3B`** on **DGX Spark (`DGX Spark #6`, NVIDIA GB10 `sm_121`)**, targeting the `24 GB / <= 4.0 bpw Spark` tier (quantizer settings kept private, quantizer settings kept private, zero `t2`/`t2p5`).

## Key Metrics

| Metric | Value |
|---|---|
| Source checkpoint | `Qwen/Qwen4-35B-A3B` @ `c06f0c19d9411aba77f8d5948f69ae825c7161cb` (33 shards, 105.84 GiB) |
| Converter | `morrowmake/fitq` @ `98378b86789e79057f51df626c98aa53492b758d` |
| Runtime | `torch 2.15.0+cu132`, `transformers 5.26.0.dev0` (`e5f7ee36`), `flash-linear-attention==0.6.1` |
| Quality / calibration | quantizer settings kept private, FITQ bundled 6-domain default corpus (`384x2048` rows) |
| Format | FITQ `1.0` |
| Target trunk width | `4.00 bpw` (quantizer settings kept private, quantizer settings kept private) |
| On-disk size | `39.612 GB` (`39,611,841,216 B`) |
| Text GPU VRAM weights | `17.087 GiB` |
| File SHA-256 | `4f19be43fe4c9dec9b859a6d89188ce5c7275edfbf8b4a27415ae3469cbf8f58` |
| Weights SHA-256 | `70a781a07db3968f0f7208adbfc6cb853187060813dbf529a6491dabbc4c1245` |
| `fitq verify` | **PASS** — `32,357 / 32,357` payload hashes, `193,456,752` FP16 scales finite, 0 warnings, 0 errors |
| Storage kinds | `exact: 842`, `int8row: 240`, `packed: 20,537`, `plain8: 216`, `signs: 10,522` |
| Trellis codes | `t3: 6,364`, `t3p5: 3,876`, `t4: 5,030`, `t5: 4,179`, `t6: 1,088` (`0` truncation re-runs) |
| Convert + pack | `18,686.5s` (`33.827e9` weights packed) |
| `memguard` (`2.5/1.0 GiB`) | `0` kills |

## Linked Files

- Verification JSON: `receipts/qwen4-35b-a3b-fitq-4p0-max-gb10-n6-verify.json`
