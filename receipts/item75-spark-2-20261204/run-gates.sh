#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
model=/home/lasse/runs/20261204-qwen4-35b-a3b-24gb-spark/out-r4096
draft=/home/lasse/qwen4-fitq/models/RadixArk--Qwen4-35B-A3B-Dflash2
staged=/home/lasse/runs/item71-20261204
server_label=
server_wrapper=
stop_server() {
  if [[ -z $server_wrapper ]]; then return; fi
  if read -r pid < "$server_label.pgid" && kill -0 "$pid" 2>/dev/null; then
    kill -TERM -- "-$pid"
  fi
  wait "$server_wrapper" || true
  server_wrapper=
}
trap stop_server EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

start_server() {
  server_label=$1-server
  local exe=$2 drafter=$3 context=$4
  rm -f "$server_label.pgid"
  local -a config=(env -u TF_FLASHNEXT_GDN_KHEAD)
  [[ $exe == "$staged/build-b/"* ]] && config+=(TF_FLASHNEXT_GDN_KHEAD=0)
  ./guarded.sh "$server_label" -- "${config[@]}" "$exe" serve "$model" --host 127.0.0.1 --port 19071     --name qwen4-fitq-4p0 --backend cuda --no-update-check --drafter "$drafter" --context "$context"     --parallel 8 --no-thinking --prompt-cache-gib 0 > "$server_label.outer" 2>&1 &
  server_wrapper=$!
  for ((i=0;i<180;i++)); do
    if curl -fsS http://127.0.0.1:19071/v1/models > /dev/null 2>&1; then return; fi
    if ! kill -0 "$server_wrapper" 2>/dev/null; then tail -30 "$server_label.log" >&2; return 1; fi
    sleep 1
  done
  tail -30 "$server_label.log" >&2
  return 1
}

mode=$1
case "$mode" in
  oracle)
    for d in plain dflash2; do
      drafter=off
      [[ $d == dflash2 ]] && drafter=$draft
      name=tier1-$d-a
      start_server "$name" baseline/native/bin/tensorfold-native "$drafter" 16384
      for phase in parity long-parity; do
        python3 -u gates.py "$phase" --cap 32 --out "$name-$phase.json"
      done
      stop_server
    done
    ;;
  tier1|parity128)
    cap=32
    [[ $mode == parity128 ]] && cap=128
    for d in plain dflash2; do
      drafter=off
      [[ $d == dflash2 ]] && drafter=$draft
      for arm in a b; do
        exe=$staged/baseline/native/bin/tensorfold-native
        [[ $arm == b ]] && exe=$staged/build-b/native/bin/tensorfold-native
        name=$mode-$d-$arm
        if [[ $mode == tier1 && $arm == a && -s $name-parity.json && -s $name-long-parity.json ]]; then continue; fi
        start_server "$name" "$exe" "$drafter" 16384
        for phase in parity long-parity; do
          if [[ $mode == parity128 && $phase == long-parity ]]; then continue; fi
          ref=()
          [[ $arm == b ]] && ref=(--reference "$mode-$d-a-$phase.json")
          python3 -u gates.py "$phase" --cap "$cap" --out "$name-$phase.json" "${ref[@]}" || {
            status=$?
            if [[ $status != 3 ]]; then exit "$status"; fi
            touch "$name-$phase.mismatch"
          }
        done
        stop_server
      done
    done
    if compgen -G "$mode-*.mismatch" > /dev/null; then exit 3; fi
    ;;
  abba)
    exec 9>/tmp/gpu.lock
    flock -n 9
    for d in plain dflash2; do
      drafter=off
      [[ $d == dflash2 ]] && drafter=$draft
      for arm in a1 b1 b2 a2; do
        exe=$staged/baseline/native/bin/tensorfold-native
        [[ $arm == b* ]] && exe=$staged/build-b/native/bin/tensorfold-native
        name=$mode-$d-$arm
        nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,utilization.gpu --format=csv > "$name.gpu.start"
        start_server "$name" "$exe" "$drafter" 33792
        python3 -u gates.py warm
        python3 -u gates.py speed --out "$name.jsonl"
        curl -fsS http://127.0.0.1:19071/metrics > "$name.metrics"
        stop_server
        nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,utilization.gpu --format=csv > "$name.gpu.stop"
      done
    done
    ;;
  *) exit 2 ;;
esac
