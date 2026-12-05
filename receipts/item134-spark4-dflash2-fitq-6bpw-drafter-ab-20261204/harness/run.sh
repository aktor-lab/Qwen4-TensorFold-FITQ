#!/usr/bin/env bash
# Item 134 (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai): Morrowmake DFlash2-FITQ-6.00bpw drafter vs BF16 DFlash2
# on the pinned Item 99 KEEP TensorFold binary dd2cfe0a (sha256 b7919e54...), zero rebuild.
set -euo pipefail
cd "$(dirname "$0")"
model=/home/lasse/runs/item66-20261204/serve-model
draft_a=/home/lasse/models/RadixArk--Qwen4-35B-A3B-Dflash2
draft_b=/home/lasse/models/Morrowmake--Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw-Morrowmake
exe=./tensorfold-native
[[ $(hostname -s) == spark4 ]]
exec 9>/tmp/gpu.lock
flock -w 180 9
server_wrapper=
server_label=
stop_server() {
  if [[ -z $server_wrapper ]]; then return 0; fi
  if read -r pid < "$server_label.pgid" && kill -0 "$pid" 2>/dev/null; then kill -TERM -- "-$pid"; fi
  wait "$server_wrapper" || true
  server_wrapper=
  python3 -c 'import json,sys; assert json.load(open(sys.argv[1]))["memguard_triggers"] == 0' "$server_label.summary.json"
}
trap stop_server EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
start_server() {
  server_label=$1-server
  local drafter=$2
  rm -f "$server_label.pgid"
  ./guarded.sh "$server_label" -- "$exe" serve "$model" --host 127.0.0.1 --port 19099 \
    --name qwen4-fitq-6p0 --backend cuda --no-update-check --drafter "$drafter" --context 16384 \
    --parallel 8 --no-thinking --prompt-cache-gib 0 > "$server_label.outer" 2>&1 &
  server_wrapper=$!
  for ((i=0;i<240;i++)); do
    if curl -fsS http://127.0.0.1:19099/v1/models > /dev/null 2>&1; then return 0; fi
    if ! kill -0 "$server_wrapper" 2>/dev/null; then tail -40 "$server_label.log" >&2; wait "$server_wrapper" || true; server_wrapper=; return 1; fi
    sleep 1
  done
  tail -40 "$server_label.log" >&2
  return 1
}
drafter_for() { [[ $1 == a* ]] && echo "$draft_a" || echo "$draft_b"; }
mode=$1
case "$mode" in
  load)
    sha256sum "$exe" "$draft_b"/*.fitq "$draft_a"/model.safetensors | tee load-digests.txt
    if start_server load-b "$draft_b"; then
      python3 -u gates.py probe --mode dflash2 --out load-b-probe.json
      grep -i -E 'draft|fitq|dflash' load-b-server.log | head -40 > load-b-drafter-lines.txt || true
      stop_server
      echo LOAD_OK
    else
      echo LOAD_FAILED; grep -i -E 'error|panic|unsupported|draft|fitq' load-b-server.log | head -60 > load-b-error.txt || true
      exit 4
    fi
    ;;
  parity)
    start_server parity-b "$draft_b"
    ITEM134_COLLECT=1 python3 -u gates.py parity --mode dflash2 --cap 128 --out parity-b-128.json \
      --reference ../item99-20261204/tier2-dflash2-128.json || echo "PARITY_RC=$?"
    stop_server
    ;;
  iterate|qualify)
    arms=(a b); [[ $mode == qualify ]] && arms=(a1 b1 b2 a2)
    ref_arm=${arms[0]}
    for arm in "${arms[@]}"; do
      label=$mode-$arm
      nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,utilization.gpu --format=csv > "$label.gpu.start"
      start_server "$label" "$(drafter_for "$arm")"
      ref=(); [[ $arm != "$ref_arm" ]] && ref=(--reference "$mode-$ref_arm.json")
      python3 -u gates.py speed --mode dflash2 --answer-room 0 --prompt-cache 0 --calibrate-prompts --out "$label.json" "${ref[@]}"
      curl -fsS http://127.0.0.1:19099/metrics > "$label.metrics"
      stop_server
      nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,utilization.gpu --format=csv > "$label.gpu.stop"
    done
    ;;
  *) exit 2 ;;
esac
