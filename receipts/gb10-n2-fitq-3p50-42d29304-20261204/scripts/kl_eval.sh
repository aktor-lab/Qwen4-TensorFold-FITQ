#!/usr/bin/env bash
# Internal run: BF16 vs FITQ 3.50 bpw KL eval, same methodology as internal runs (fitq eval defaults: bundled 6-domain
# held-out set, 32 x 2048, A8, bf16, qwen4_moe.json settings). FITQ 42d29304 + 0001 patch.
set -euo pipefail
source <work>/runs/20261204/env.sh; cd "$D"
# quantizer settings kept private
tail -n 40 kl_3p5.log
