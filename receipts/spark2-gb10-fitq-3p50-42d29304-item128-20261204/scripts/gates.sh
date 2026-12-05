#!/usr/bin/env bash
# Item #128 post-convert gates: fitq verify --write-sha256, meta audit (max rot_in, MTP), tf-fitq-admit --card-cap 24.
set -uo pipefail
source /home/lasse/runs/item128-20261204/env.sh; cd "$D"
export CUDA_VISIBLE_DEVICES=""
PYTHONPATH="$FITQ_ROOT:$PYTHONPATH" ./guarded.sh verify -- "$PY" -m fitq verify "$OUT/model.fitq" --write-sha256; v=$?
FITQ_SRC="$FITQ_ROOT" "$PY" "$C/fleet/item58/fitq_meta_audit.py" "$OUT/model.fitq" > meta_audit.json; m=$?
unset CUDA_VISIBLE_DEVICES
./guarded.sh admit -- /home/lasse/qwen4-tf-build/out/bin/tf-fitq-admit "$OUT" --card-cap 24; a=$?
sha256sum "$OUT/model.fitq" > model.fitq.sha256.check
python3 - <<'PY'
import json; m=json.load(open("meta_audit.json")); print("max_rot_in",m["max_rot_in"],"n_over_4096",m["n_over_4096"],"mtp",m["mtp_tensors"],"vision",m["vision_tensors"],"wsha",m["weights_sha256"])
assert m["max_rot_in"]<=4096 and m["n_over_4096"]==0, "rot_in guard FAIL"
PY
r=$?
tail -n 8 verify.log admit.log; cat model.fitq.sha256.check
echo "verify=$v meta=$m admit=$a rotguard=$r"
exit $(( v|m|a|r ))
