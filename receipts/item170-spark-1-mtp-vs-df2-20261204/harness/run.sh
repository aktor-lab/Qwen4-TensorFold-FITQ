#!/usr/bin/env bash
# Item 170 (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai): plain vs native FITQ packed4 MTP vs Morrowmake DFlash2-FITQ-6.00bpw
# on spark-1 (GB10), Item 131 FITQ 5.00-bpw r4096 MTP pack, TensorFold e8d655b38 (Item 131 binary), zero rebuild.
set -euo pipefail
cd "$(dirname "$0")"
model=/home/lasse/runs/20261204-item131-fitq-5p00-serve/pack
draft_d=/home/lasse/models/Morrowmake--Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw-Morrowmake
exe=/home/lasse/runs/20261204-item131-fitq-5p00-serve/bin/tensorfold-native
[[ $(hostname -s) == spark ]]
exec 9>/tmp/gpu.lock
flock -w 180 9
server_wrapper=; server_label=
stop_server() {
  if [[ -z $server_wrapper ]]; then return 0; fi
  if read -r pid < "$server_label.pgid" && kill -0 "$pid" 2>/dev/null; then kill -TERM -- "-$pid"; fi
  wait "$server_wrapper" || true
  server_wrapper=
  python3 -c 'import json,sys; assert json.load(open(sys.argv[1]))["memguard_triggers"] == 0' "$server_label.summary.json"
}
trap stop_server EXIT; trap 'exit 143' TERM; trap 'exit 130' INT
start_server() {
  server_label=$1-server; local drafter=$2; shift 2
  rm -f "$server_label.pgid"
  ./guarded.sh "$server_label" -- "$exe" serve "$model" --host 127.0.0.1 --port 19170 \
    --name qwen4-fitq-5p00 --backend cuda --no-update-check --drafter "$drafter" --context 16384 \
    --parallel 8 --no-thinking --prompt-cache-gib 0 "$@" > "$server_label.outer" 2>&1 &
  server_wrapper=$!
  for ((i=0;i<300;i++)); do
    if curl -fsS http://127.0.0.1:19170/v1/models > /dev/null 2>&1; then return 0; fi
    if ! kill -0 "$server_wrapper" 2>/dev/null; then tail -40 "$server_label.log" >&2; wait "$server_wrapper" || true; server_wrapper=; return 1; fi
    sleep 1
  done
  tail -40 "$server_label.log" >&2; return 1
}
drafter_for() { case $1 in p*) echo off;; m*) echo mtp;; d*) echo "$draft_d";; esac; }
mode_for() { case $1 in p*) echo plain;; m*) echo mtp;; d*) echo dflash2;; esac; }
mode=$1
case "$mode" in
  load)
    { nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv; uname -srm; } > run-environment.txt
    sha256sum "$model/model.fitq" "$exe" "$draft_d"/*.fitq | tee load-digests.txt
    if start_server load-m mtp; then
      grep -i -E 'mtp|draft|fitq|nextn' load-m-server.log | head -60 > load-m-drafter-lines.txt || true
      python3 -u gates.py probe --mode mtp --out load-m-probe.json && echo PROBE_OK || echo PROBE_FAILED
      curl -fsS http://127.0.0.1:19170/metrics > load-m.metrics || true
      grep -i -E 'mtp|draft|spec' load-m.metrics | head -40 || true
      stop_server
      echo LOAD_OK
    else
      echo LOAD_FAILED; grep -i -E 'error|panic|unsupported|mtp|draft|fitq|refus' load-m-server.log | head -80 > load-m-error.txt || true
      cat load-m-error.txt; exit 4
    fi
    ;;
  parity)
    start_server parity-plain off
    python3 -u gates.py parity --mode plain --cap 128 --out parity-plain-128.json
    stop_server
    for arm in m d; do
      start_server parity-$arm "$(drafter_for $arm)"
      ITEM170_COLLECT=1 python3 -u gates.py parity --mode "$(mode_for $arm)" --cap 128 --out parity-$arm-128.json --reference parity-plain-128.json || echo "PARITY_${arm}_RC=$?"
      stop_server
    done
    python3 parity_summary.py | tee parity-summary.json
    ;;
  aba)
    for arm in ${ARMS:-p1 m1 d1 p2}; do
      label=aba-$arm
      nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,utilization.gpu --format=csv > "$label.gpu.start"
      start_server "$label" "$(drafter_for "$arm")"
      ref=(); [[ $arm != p1 ]] && ref=(--reference aba-p1.json)
      python3 -u gates.py speed --mode "$(mode_for $arm)" --max-tokens 400 --answer-room 0 --prompt-cache 0 --calibrate-prompts --out "$label.json" "${ref[@]}"
      curl -fsS http://127.0.0.1:19170/metrics > "$label.metrics"
      stop_server
      nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,utilization.gpu --format=csv > "$label.gpu.stop"
    done
    python3 aba.py | tee aba-summary.json
    ;;
  *) exit 2 ;;
esac
