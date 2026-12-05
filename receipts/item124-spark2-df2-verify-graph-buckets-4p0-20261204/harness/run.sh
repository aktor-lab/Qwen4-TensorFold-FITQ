#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
model=/home/lasse/qwen4-fitq/out/Qwen4-35B-A3B-fitq-4p0-r4096
draft=/home/lasse/qwen4-fitq/models/RadixArk--Qwen4-35B-A3B-Dflash2
baseline=${ITEM124_BASELINE:-./baseline-native}
candidate=${ITEM124_CANDIDATE:-./tensorfold-native}
server_label=
[[ $(hostname -s) == spark-edf7 ]]
exec 9>/tmp/gpu.lock
flock -w 180 9
server_wrapper=
stop_server() {
  if [[ -z $server_wrapper ]]; then return; fi
  if read -r pid < "$server_label.pgid" && kill -0 "$pid" 2>/dev/null; then
    kill -TERM -- "-$pid"
  fi
  wait "$server_wrapper" || true
  server_wrapper=
  python3 -c 'import json,sys; assert json.load(open(sys.argv[1]))["memguard_triggers"] == 0' "$server_label.summary.json"
}
trap stop_server EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

start_server() {
  server_label=$1-server
  local exe=$2 drafter=$3
  local -a entry=()
  if [[ ${4:-} == trace ]]; then
    entry=(env TF_FLASHNEXT_DEPTH_LOG=2 nsys launch --session-new="$1" --trace=cuda --cuda-graph-trace=node)
  fi
  rm -f "$server_label.pgid"
  env TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=12 TF_FLASHNEXT_PLE_HOLD=anon ./guarded.sh "$server_label" -- "${entry[@]}" "$exe" serve "$model" --host 127.0.0.1 --port 19099     --name qwen4-fitq-4p0 --backend cuda --no-update-check --drafter "$drafter" --context 16384     --parallel 8 --no-thinking --prompt-cache-gib 0 > "$server_label.outer" 2>&1 &
  server_wrapper=$!
  for ((i=0;i<180;i++)); do
    if curl -fsS http://127.0.0.1:19099/v1/models > /dev/null 2>&1; then return; fi
    if ! kill -0 "$server_wrapper" 2>/dev/null; then tail -30 "$server_label.log" >&2; return 1; fi
    sleep 1
  done
  tail -30 "$server_label.log" >&2
  return 1
}

mode=$1
case "$mode" in
  oracle|oracle-repeat|tier1|tier2)
    for d in plain dflash2; do
      drafter=off
      [[ $d == dflash2 ]] && drafter=$draft
      exe=$candidate
      [[ $mode == oracle* ]] && exe=$baseline
      label=$mode-$d
      ref=()
      if [[ $mode == oracle-repeat || $mode == tier1 ]]; then ref=(--reference "oracle-$d-32.json"); fi
      if [[ $mode != tier2 ]]; then
        start_server "$label" "$exe" "$drafter"
        python3 -u gates.py parity --mode "$d" --cap 32 --out "$label-32.json" "${ref[@]}"
      fi
      case "$mode" in
        oracle)
          python3 -u gates.py parity --mode "$d" --cap 128 --out "$label-128.json"
          ;;
        tier2)
          start_server "$label" "$exe" "$drafter"
          python3 -u gates.py parity --mode "$d" --cap 128 --out "$label-128.json" --reference "oracle-$d-128.json"
          ;;
      esac
      stop_server
    done
    ;;
  probe)
    start_server harness-probe "$baseline" "$draft"
    python3 -u gates.py probe --mode dflash2 --out harness-probe.json
    stop_server
    ;;
  profile)
    for arm in a b; do
      label="profile-${arm}-c8"
      start_server "$label" "./trace-$arm" "$draft" trace
      nsys start --session="$label" --output="$PWD/$label" --sample=none --cpuctxsw=none
      python3 -u profile-run.py "$label"
      nsys stop --session="$label"
      stop_server
      nsys export --type sqlite --output "$label.sqlite" "$label.nsys-rep"
      ln -f "$label-server.log" "$label.server.log"
    done
    python3 profile-summary.py profile-{a,b}-c8.sqlite > profile-summary.json
    python3 key-telemetry.py profile-{a,b}-c8.sqlite > key-telemetry.json
    ;;
  abba)
    python3 -c 'import json; assert all((d := json.load(open(f"tier2-{m}-128.json")))["requests"] == 48 and not d["mismatches"] for m in ("plain", "dflash2"))'
    for d in plain dflash2; do
      drafter=off
      [[ $d == dflash2 ]] && drafter=$draft
      for arm in a1 b1 b2 a2; do
        exe=$baseline
        [[ $arm == b* ]] && exe=$candidate
        label=$mode-$d-$arm
        nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,utilization.gpu --format=csv > "$label.gpu.start"
        start_server "$label" "$exe" "$drafter"
        ref=()
        [[ $arm != a1 ]] && ref=(--reference "abba-$d-a1.json")
        python3 -u gates.py speed --mode "$d" --answer-room 0 --prompt-cache 0 --calibrate-prompts --out "$label.json" "${ref[@]}"
        curl -fsS http://127.0.0.1:19099/metrics > "$label.metrics"
        stop_server
        nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,utilization.gpu --format=csv > "$label.gpu.stop"
      done
    done
    ;;
  *) exit 2 ;;
esac
