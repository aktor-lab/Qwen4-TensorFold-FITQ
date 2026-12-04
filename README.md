# Qwen4 TensorFold FITQ — Verified Serving Recipes & Receipts

Curated, verified FITQ / Trellis serving recipes, launch configurations, and reproducible benchmark receipts for Qwen4 on [TensorFold](https://github.com/Maxrio9/TensorFold) (`qwen4-fitq` branch, upstream [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold)).

## Collaborators

Co-authored equally by **Lasse ([`Maxrio9`](https://github.com/Maxrio9))** and **Niklas Lenz ([`Nipale-ai`](https://github.com/Nipale-ai) / [`@niklaslenz_ai`](https://x.com/niklaslenz_ai))**.

## Release & Verification Policy

This public repository contains **only** curated, verified milestone releases promoted from private lab development:

1. **Greedy Parity Gate:** Exact greedy token parity verified across baseline (`--spec 0`) and speculative (`--spec 8`) decoding modes before promotion.
2. **Stock-Clock ABBA Receipts:** All published throughput, latency, and VRAM figures are backed by stock-clock ABBA benchmark receipts; unverified exploratory runs are never published here.
3. **Clean Separation:** Launch recipes, pinned engine commits, and verified receipts only — no calibration datasets, private quantizer internals, or lab environment details.

## Status

Standing by for Day-0 Qwen4 weights and verified milestone promotion.

## License

Apache-2.0 — see [LICENSE](LICENSE).
