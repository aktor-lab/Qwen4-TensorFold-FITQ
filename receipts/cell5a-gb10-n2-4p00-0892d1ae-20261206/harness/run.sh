#!/usr/bin/env bash
# Internal run, 4.00 part (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai): strict 400-ID DF2-vs-plain parity on the PUBLIC
# Qwen4-35B-A3B FITQ 4.00-bpw pack (HF download, model.fitq 4067a980..., plus the private fitq_stats.json, not published)
# on DGX Spark #2 (GB10, sm_121). Internal run GB10 protocol unchanged: TensorFold dd2cfe0a (sha256 5dfa4afc...), 8,192 input IDs,
# 400 output IDs, code/prose/structured x 2 reps, c=1/4/8, greedy, prompt cache 0, --parallel 8, --context 16384, DGX Spark #2 clock lock -lgc 0,2200 (see clock-state.txt).
# Arms: A = plain (--drafter off), B = DFlash2 with the FITQ-6.00 drafter (47406efe...). Cold A1 -> B1 -> B2 -> A2.
set -euo pipefail
cd "$(dirname "$0")"
model=<work>/runs/cell5a-4p00/pack
drafter=<work>/runs/cell5a-4p00/drafter
exe=../bin/tensorfold-native
[[ $(hostname -s) == gb10-n2 ]]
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
  local d=$2
  rm -f "$server_label.pgid"
  ./guarded.sh "$server_label" -- "$exe" serve "$model" --host 127.0.0.1 --port 19348 \
    --name qwen4-fitq-4p00 --backend cuda --no-update-check --drafter "$d" --context 16384 \
    --parallel 8 --no-thinking --prompt-cache-gib 0 > "$server_label.outer" 2>&1 &
  server_wrapper=$!
  for ((i=0;i<400;i++)); do
    if curl -fsS http://127.0.0.1:19348/v1/models > /dev/null 2>&1; then return 0; fi
    if ! kill -0 "$server_wrapper" 2>/dev/null; then tail -40 "$server_label.log" >&2; wait "$server_wrapper" || true; server_wrapper=; return 1; fi
    sleep 1
  done
  tail -40 "$server_label.log" >&2
  return 1
}
arm_drafter() { [[ $1 == a* ]] && echo off || echo "$drafter"; }
arm_mode() { [[ $1 == a* ]] && echo plain || echo dflash2; }
do_load() {
  { nvidia-smi --query-gpu=name,driver_version,compute_cap,clocks.sm,clocks.max.sm,clocks.applications.graphics,power.limit --format=csv; uname -srm; } > run-environment.txt
  sha256sum "$model/model.fitq" "$exe" "$drafter/drafter.fitq" "$drafter/config.json" "$model/tokenizer.json" "$model/chat_template.jinja" "$model/config.json" | tee load-digests.txt
  stat -L -c '%s %n' "$model/model.fitq" "$drafter/drafter.fitq" | tee load-sizes.txt
  if start_server load-b "$drafter"; then
    python3 -u gates.py probe --mode dflash2 --out load-b-probe.json
    grep -i -E 'draft|fitq|dflash' load-b-server.log | head -40 > load-b-drafter-lines.txt || true
    stop_server
    echo LOAD_OK
  else
    echo LOAD_FAILED; grep -i -E 'error|panic|unsupported|draft|fitq' load-b-server.log | head -60 > load-b-error.txt || true
    exit 4
  fi
}
do_parity() {
  start_server parity-plain off
  COLLECT=1 python3 -u gates.py parity --mode plain --cap 128 --out parity-plain-128.json || echo "PARITY_PLAIN_RC=$?"
  stop_server
  start_server parity-df2 "$drafter"
  COLLECT=1 python3 -u gates.py parity --mode dflash2 --cap 128 --out parity-df2-128.json --reference parity-plain-128.json || echo "PARITY_DF2_RC=$?"
  stop_server
  python3 parity_summary.py | tee parity-summary.json
}
do_abba() {
  for arm in a1 b1 b2 a2; do
    label=abba-$arm
    nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,utilization.gpu --format=csv > "$label.gpu.start"
    start_server "$label" "$(arm_drafter "$arm")"
    ref=(); [[ $arm != a1 ]] && ref=(--reference abba-a1.json)
    nvidia-smi --query-gpu=clocks.sm --format=csv,noheader -lms 2000 > "$label.clocks" 2>/dev/null & smi=$!
    python3 -u gates.py speed --mode "$(arm_mode "$arm")" --max-tokens 400 --answer-room 0 --prompt-cache 0 --calibrate-prompts --out "$label.json" "${ref[@]}"
    kill $smi 2>/dev/null || true
    curl -fsS http://127.0.0.1:19348/metrics > "$label.metrics" || true
    stop_server
    nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,utilization.gpu --format=csv > "$label.gpu.stop"
  done
  python3 abba.py | tee abba-summary.json
}
do_splitdiag() {
  start_server split-plain off; python3 -u splitdiag.py plain split-plain.json || echo SPLIT_PLAIN_RC=$?; stop_server
  start_server split-df2 "$drafter"; python3 -u splitdiag.py dflash2 split-df2.json || echo SPLIT_DF2_RC=$?; stop_server
}
case "$1" in
  load) do_load ;;
  parity) do_parity ;;
  abba) do_abba ;;
  splitdiag) do_splitdiag ;;
  run) do_load; do_abba; do_splitdiag; echo 4P00_DONE ;;
  all) do_load; do_parity; do_abba; echo ALL_DONE ;;
  *) exit 2 ;;
esac
