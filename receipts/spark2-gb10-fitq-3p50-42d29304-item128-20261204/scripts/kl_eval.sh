#!/usr/bin/env bash
# Item #128: BF16 vs FITQ 3.50 bpw KL eval, same methodology as Items #43/#95 (fitq eval defaults: bundled 6-domain
# held-out set, 32 x 2048, A8, bf16, qwen4_moe.json settings). FITQ 42d29304 + 0001 patch.
set -euo pipefail
source /home/lasse/runs/item128-20261204/env.sh; cd "$D"
./guarded.sh kl_3p5 -- "$PY" -u "$C/quant/fitq/run_fitq.py" eval --model "$M" --out "$D/kl_3p5_default6.json" \
  --fitq-root "$FITQ_ROOT" --python "$PY" --fla-site "$FITQ_FLA_SITE" --orig "$M" --quant "$OUT/model.fitq"
tail -n 40 kl_3p5.log
