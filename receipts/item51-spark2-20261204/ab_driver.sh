#!/usr/bin/env bash
# Item #51 A/B driver: zero code change; env-knob arms, bracketed order A B M S B A + plain ref.
set -uo pipefail
[[ "$(hostname -s)" == nas ]] && { echo refuse; exit 2; }
BIN=/home/lasse/qwen4-tf-build/out-fix/native/bin/tensorfold-native
MODEL=/home/lasse/qwen4-fitq/out/Qwen4-35B-A3B-fitq-4p0-r4096
DRAFTER=/home/lasse/qwen4-fitq/models/RadixArk--Qwen4-35B-A3B-Dflash2
OUT=${1:-/home/lasse/qwen4-fitq/runs/tf-fitq-profile-item51/ab}
PORT=18944; MG=$HOME/qwen4/fleet/memguard.sh; SR=$HOME/qwen4/bench/speed_receipt.py
mkdir -p "$OUT"
arm() { # label drafter envs...
  local label=$1 dr=$2; shift 2
  echo "=== $(date +%T) arm $label drafter=$dr env=$*"
  env TF_FLASHNEXT_DEPTH_LOG=1 "$@" setsid "$BIN" serve "$MODEL" --host 127.0.0.1 --port $PORT --name qwen4-fitq-4p0 \
     --backend cuda --no-update-check --drafter "$dr" --context 16384 --parallel 8 --no-thinking --prompt-cache-gib 0 \
     > "$OUT/srv_$label.log" 2>&1 < /dev/null &
  local spid=$!
  "$MG" start "pid:$spid" 2.5 "$OUT/mg_$label.log" "$OUT/mg_$label.pid" 4 1.0
  local ok=0 t0=$(date +%s)
  for _ in $(seq 1 300); do
    kill -0 $spid 2>/dev/null || { echo "DIED $label"; tail -20 "$OUT/srv_$label.log"; break; }
    curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null && { ok=1; break; }; sleep 1; done
  echo "ready=$ok load_s=$(( $(date +%s)-t0 ))"
  if [[ $ok == 1 ]]; then
    python3 -u "$SR" --base-url http://127.0.0.1:$PORT/v1 --model qwen4-fitq-4p0 --engine tensorfold-fitq \
      --quant fitq-4.00bpw-r4096 --card spark2-gb10 --drafter "$label" --contexts 8192 --concurrency 1,4,8 \
      --workloads code,prose,structured --reps 2 --max-tokens 256 --temperature 0 --calibrate-prompts \
      --nonce-seed 51 --out "$OUT/speed_$label.json" > "$OUT/sr_$label.log" 2>&1 || echo "SR FAIL $label"
    python3 -u "$OUT/../parity_probe.py" http://127.0.0.1:$PORT/v1 "$OUT/parity_$label.json" || echo "PARITY FAIL $label"
    grep -c '\[shm\]\|ple.*hold\|hold=' "$OUT/srv_$label.log" >/dev/null || true
  fi
  kill -TERM -- -$spid 2>/dev/null; wait $spid 2>/dev/null
  "$MG" stop "$OUT/mg_$label.pid"; sleep 5
}
arm A1_default   "$DRAFTER"
arm B1_s8_mapped "$DRAFTER" TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=8 TF_FLASHNEXT_PLE_HOLD=mapped
arm M_mapped     "$DRAFTER" TF_FLASHNEXT_PLE_HOLD=mapped
arm S_s8         "$DRAFTER" TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=8
arm B2_s8_mapped "$DRAFTER" TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=8 TF_FLASHNEXT_PLE_HOLD=mapped
arm A2_default   "$DRAFTER"
arm P_plain      off
echo "=== $(date +%T) ALL DONE"
