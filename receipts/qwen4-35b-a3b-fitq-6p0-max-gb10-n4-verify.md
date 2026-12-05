# Qwen4-35B-A3B FITQ 1.0 (`6.00 bpw`, quantizer settings kept private / 96 GB Tier) — Verification Receipt

**Collaborators:** **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**

## Summary

End-to-end FITQ 1.0 quantizer settings kept private (full multi-domain sensitivity allocation + two-sided `hout` + `convert` + `verify`) quantization of **`Qwen/Qwen4-35B-A3B`** on **DGX Spark (`DGX Spark #4`, NVIDIA GB10 `sm_121`)**, targeting the `96 GB PRO 6000 (<= 6.0 bpw)` tier (quantizer settings kept private, quantizer settings kept private, `t5`/`t6`-dominant).

## Key Metrics

| Metric | Value |
|---|---|
| Source checkpoint | `Qwen/Qwen4-35B-A3B` @ `c06f0c19d9411aba77f8d5948f69ae825c7161cb` (33 shards, 105.84 GiB) |
| Converter | `morrowmake/fitq` @ `98378b86789e79057f51df626c98aa53492b758d` |
| Runtime | `torch 2.15.0+cu132`, `transformers 5.26.0.dev0` (`e5f7ee36`), `flash-linear-attention==0.6.1` |
| Quality / calibration | quantizer settings kept private, FITQ bundled 6-domain default corpus (`384x2048` rows) |
| Format | FITQ `1.0` |
| Target trunk width | `6.00 bpw` (quantizer settings kept private, quantizer settings kept private) |
| On-disk size | `48.431 GB` (`48,431,239,424 B`) |
| Text GPU VRAM weights | `25.302 GiB` |
| File SHA-256 | `7f11e5a3af95a1c2c2de1c0e350dd1f471f0d9ed28ef0325f27245d9a6e80c01` |
| Weights SHA-256 | `020ee0c7ad959cf85b0fca661740d24078d28e7684cd2b5cb6adc48db0b62485` |
| `fitq verify` | **PASS** — `32,196 / 32,196` payload hashes, `192,770,672` FP16 scales finite, 0 warnings, 0 errors |
| Storage kinds | `exact: 1,004`, `int8row: 240`, `packed: 16,128`, `plain8: 4,463`, `signs: 10,361` |
| Trellis codes | `t3: 66`, `t3p5: 462`, `t4: 1,024`, `t5: 4,791`, `t6: 9,785` (`0` truncation re-runs) |
| Convert + pack | `19,581.3s` (`33.471e9` weights packed) |
| `memguard` (`2.5/1.0 GiB`) | `0` kills |

## Linked Files

- Verification JSON: `receipts/qwen4-35b-a3b-fitq-6p0-max-gb10-n4-verify.json`
