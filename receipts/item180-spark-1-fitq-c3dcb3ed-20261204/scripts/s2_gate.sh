#!/bin/bash
# Item 180 step b: apply sm121 patch on fitq@c3dcb3ed, golden + Gate 4.2 native MoE (Lasse/Maxrio9 & Niklas Lenz/Nipale-ai)
set -uo pipefail
umask 077
R=$HOME/runs/20261204-item180-fitq-c3dcb3ed
PATCH=$R/control/quant/fitq/patches/0001-qwen4-sm121-42d29304.patch
cd "$R/fitq"
if git diff --quiet; then git apply "$PATCH" || exit 4; fi
git diff --stat; git diff | sha256sum | tee "$R/applied_patch.sha256"
echo "== guards present"
grep -n "sm121\|sm_121\|12, 1\|121" fitq/convert/runtime/build.py | head
grep -n "keep>1024\|keep > 1024\|1024" fitq/format/codes.py | head
grep -rn "rot_in_max\|4096" fitq/convert/driver.py | head
export LC_ALL=C OMP_NUM_THREADS=6 CUDA_HOME=/usr/local/cuda PYTHONUNBUFFERED=1
export PATH="$CUDA_HOME/bin:$HOME/venv-fitq/bin:$PATH"
export FITQ_ROOT="$R/fitq" FITQ_CACHE_DIR="$R/fitq_cache"
export PYTHONPATH="$HOME/transformers-qwen4/site"
py=$HOME/venv-fitq/bin/python
echo "== golden"
( cd "$R/fitq" && "$py" reader2/fitq_golden.py --check vectors/EXPECTED.json ) > "$R/golden_check.log" 2>&1; grc=$?
cat "$R/golden_check.log" | tail -5; echo "golden_rc=$grc"
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]] || { echo "GPU busy"; exit 1; }
guard="$HOME/.local/bin/memguard.sh"
echo $$ > "$R/gate42.pid"
"$guard" start "pidfile:$R/gate42.pid" 2.5 "$R/memguard_gate.log" "$R/memguard_gate.pid" 4 1.0
trap '"$guard" stop "$R/memguard_gate.pid" 2>/dev/null || true' EXIT
cd "$R/control"
rm -rf "$R/work_gate"
"$py" quant/fitq/verify_sm120.py --gate 4.2 --native-moe --work-dir "$R/work_gate" --report-out "$R/gate42_report.json" > "$R/gate42.log" 2>&1
rc=$?; echo "gate42_rc=$rc"; tail -15 "$R/gate42.log"; cat "$R/gate42_report.json"
exit $(( rc || grc ))
