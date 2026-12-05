#!/bin/bash
# Item 180 step c: fitq@c3dcb3ed auto_sensitivity on Qwen4-35B-A3B + 4.00/3.50 bpw plans vs 42d29304 baseline (Lasse/Maxrio9 & Niklas Lenz/Nipale-ai)
set -uo pipefail
umask 077
R=$HOME/runs/20261204-item180-fitq-c3dcb3ed
S=$HOME/runs/20261204-fitq-shared
M=$HOME/models/Qwen--Qwen4-35B-A3B
export LC_ALL=C OMP_NUM_THREADS=6 CUDA_HOME=/usr/local/cuda PYTHONUNBUFFERED=1
export PATH="$CUDA_HOME/bin:$HOME/venv-fitq/bin:$PATH"
export FITQ_ROOT="$R/fitq" FITQ_CACHE_DIR="$R/fitq_cache"
export FITQ_CODE_PATHS=qwen4=quant.fitq.qwen4_family:Qwen4Arch FITQ_FAMILY_MODULES=quant.fitq.qwen4_family
export PYTHONPATH="$HOME/transformers-qwen4/site:$R/control:$R/fitq"
py=$HOME/venv-fitq/bin/python
SET=$R/control/quant/fitq/models/qwen4_moe.json
guard=$HOME/.local/bin/memguard.sh
mkdir -p "$R/sens_c3" "$R/plans"
if [[ ! -s $R/sens_c3/sensitivity.json ]]; then
  [[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]] || { echo "GPU busy"; exit 1; }
  (( $(df -B1 --output=avail "$R"|tail -1) >= 120*1024**3 )) || { echo "disk low"; exit 1; }
  cd "$R/fitq"
  setsid bash -c 'echo $$ > "$1"; shift; exec "$@"' _ "$R/sens.pid" "$py" -m fitq.budget.auto_sensitivity \
    --model "$M" --text "$S/calib" --out "$R/sens_c3" --device cuda --model-settings "$SET" \
    --max-rows 32 --max-tokens 1024 --seed 0 </dev/null > "$R/sens.log" 2>&1 &
  job=$!
  sleep 3
  "$guard" start "pidfile:$R/sens.pid" 2.5 "$R/memguard_sens.log" "$R/memguard_sens.pid" 4 1.0
  trap '"$guard" stop "$R/memguard_sens.pid" 2>/dev/null || true' EXIT
  t0=$(date +%s)
  while kill -0 "$job" 2>/dev/null; do
    if (( $(df -B1 --output=avail "$R"|tail -1) < 104*1024**3 )) || ! kill -0 "$(cat "$R/memguard_sens.pid")" 2>/dev/null; then
      echo "watchdog: disk floor or memguard gone" >> "$R/sens.log"; kill -TERM -- "-$(cat "$R/sens.pid")" || true; break
    fi
    sleep 5
  done
  wait "$job"; rc=$?
  echo "sens_rc=$rc wall_s=$(( $(date +%s) - t0 ))" | tee "$R/sens.rc"
  "$guard" stop "$R/memguard_sens.pid" 2>/dev/null || true; trap - EXIT
  tail -5 "$R/sens.log"
  (( rc == 0 )) || exit $rc
fi
cd "$R/fitq"
for tag in base:$S/sensitivity c3:$R/sens_c3; do
  name=${tag%%:*}; dir=${tag#*:}
  for bpw in 4.00 3.50; do
    "$py" -m fitq.plan --model "$M" --model-settings "$SET" --sensitivity "$dir" --bpw "$bpw" \
      --vision omit --mtp keep --allow-lowbit --write-map "$R/plans/${name}_${bpw}.widthmap.json" --json \
      > "$R/plans/${name}_${bpw}.plan.json" 2> "$R/plans/${name}_${bpw}.err"
    echo "plan $name $bpw rc=$?"; tail -2 "$R/plans/${name}_${bpw}.err"
  done
done
sha256sum "$S/sensitivity/sensitivity.json" "$R/sens_c3/sensitivity.json" "$R"/plans/*.widthmap.json
