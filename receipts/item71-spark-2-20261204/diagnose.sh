#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
model=/home/lasse/runs/20261204-qwen4-35b-a3b-24gb-spark/out-r4096
draft=/home/lasse/qwen4-fitq/models/RadixArk--Qwen4-35B-A3B-Dflash2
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
  ./guarded.sh "$server_label" -- "$exe" serve "$model" --host 127.0.0.1 --port 19071     --name qwen4-fitq-4p0 --backend cuda --no-update-check --drafter "$drafter" --context "$context"     --parallel 8 --no-thinking --prompt-cache-gib 0 > "$server_label.outer" 2>&1 &
  server_wrapper=$!
  for ((i=0;i<180;i++)); do
    if curl -fsS http://127.0.0.1:19071/v1/models > /dev/null 2>&1; then return; fi
    if ! kill -0 "$server_wrapper" 2>/dev/null; then tail -30 "$server_label.log" >&2; return 1; fi
    sleep 1
  done
  tail -30 "$server_label.log" >&2
  return 1
}

mode=plain
case $1 in
  parent-repeat)
    start_server parent-repeat baseline/native/bin/tensorfold-native off 16384
    ;;
  candidate-no-khead)
    export TF_FLASHNEXT_GDN_KHEAD=0
    start_server candidate-no-khead build-b/native/bin/tensorfold-native off 16384
    ;;
  candidate-no-khead-dflash2)
    mode=dflash2
    export TF_FLASHNEXT_GDN_KHEAD=0
    start_server candidate-no-khead-dflash2 build-b/native/bin/tensorfold-native "$draft" 16384
    ;;
  *) exit 2 ;;
esac
python3 -u gates.py parity --cap 32 --out "$1-parity.json" --reference "tier1-$mode-a-parity.json" || test "$?" -eq 3
python3 -u gates.py long-parity --cap 32 --out "$1-long-parity.json" --reference "tier1-$mode-a-long-parity.json" || test "$?" -eq 3
stop_server
