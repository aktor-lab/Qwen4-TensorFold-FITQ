#!/usr/bin/env bash
# quantizer settings kept private
set -uo pipefail
source <work>/runs/20261204/env.sh; cd "$D"
export CUDA_VISIBLE_DEVICES=""
PYTHONPATH="$FITQ_ROOT:$PYTHONPATH" ./guarded.sh verify -- "$PY" -m fitq verify "$OUT/model.fitq" --write-sha256; v=$?
FITQ_SRC="$FITQ_ROOT" "$PY" "$C/fleet/run/fitq_meta_audit.py" "$OUT/model.fitq" > meta_audit.json; m=$?
unset CUDA_VISIBLE_DEVICES
./guarded.sh admit -- <work>/qwen4-tf-build/out/bin/tf-fitq-admit "$OUT" --card-cap 24; a=$?
sha256sum "$OUT/model.fitq" > model.fitq.sha256.check
python3 - <<'PY'
# quantizer settings kept private
PY
r=$?
tail -n 8 verify.log admit.log; cat model.fitq.sha256.check
echo "verify=$v meta=$m admit=$a rotguard=$r"
exit $(( v|m|a|r ))
