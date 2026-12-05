#!/usr/bin/env bash
# Item #128: Qwen4-35B-A3B -> FITQ 3.50 bpw (--mtp keep packed4, --vision int8, --quality max), fitq 42d29304+0001 patch.
set -euo pipefail
source /home/lasse/runs/item128-20261204/env.sh; cd "$D"
git -C "$FITQ_ROOT" rev-parse HEAD > fitq_head.txt; git -C "$FITQ_ROOT" diff | sha256sum > fitq_patch_diff.sha256
echo "[$(date -Is)] START convert 3.50 bpw"
./guarded.sh convert -- "$PY" -u "$C/quant/fitq/run_fitq.py" quantize --model "$M" --out "$OUT" --bpw 3.50 \
  --vision int8 --mtp keep --quality max --fitq-root "$FITQ_ROOT" --python "$PY" --fla-site "$FITQ_FLA_SITE" \
  --work "$D/work"
echo "[$(date -Is)] DONE convert"; tail -n 5 convert.log
