#!/usr/bin/env bash
# Internal run Cell 2 (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai): FITQ 6.00 full 234-stream strict panel on TensorFold 0892d1ae, RTX PRO 6000 box (RTX PRO 6000 Blackwell, sm_120), context 16384 parallel 8, internal run harness unchanged except pack/model name. A = plain, B = DF2 (drafter 47406efe...).
# Cold A1 -> B1 -> B2 -> A2; per arm 78 streams (c=1 6, c=4 24, c=8 48); every B1/B2/A2 stream must match A1 greedy IDs exactly.
set -euo pipefail
R=$HOME/runs/cell2
cd $R/harness
[[ $(hostname -s) == rtxpro6000 ]]
model=$R/models/Qwen4-35B-A3B-FITQ-6.00bpw
drafter=$R/models/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw
exe=$R/bin/tensorfold-native-0892d1ae
unset $(compgen -e | grep '^TF_' || true) 2>/dev/null || true
exec 9>/tmp/gpu.lock
flock -w 180 9
{ nvidia-smi --query-gpu=name,driver_version,compute_cap,clocks.sm,clocks.max.sm,clocks.applications.graphics,power.limit,persistence_mode --format=csv; nvidia-smi -q -d CLOCK,PERFORMANCE; uname -srm; } > run-environment.txt
sha256sum "$exe" "$drafter/drafter.fitq" "$drafter/config.json" "$model/model.fitq" "$model/tokenizer.json" "$model/chat_template.jinja" "$model/config.json" | tee load-digests.txt
stat -L -c '%s %n' "$exe" "$model/model.fitq" "$drafter/drafter.fitq" | tee load-sizes.txt
[[ $(sha256sum "$exe" | cut -c1-8) == 6cc2ab11 ]]
grep -q '^7f11e5a3' <(grep model.fitq load-digests.txt)
grep -q '^47406efe' <(grep drafter.fitq load-digests.txt)
server_wrapper=; server_label=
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
  rm -f "$server_label.pgid"
  ./guarded.sh "$server_label" -- "$exe" serve "$model" --host 127.0.0.1 --port 19348 \
    --name qwen4-fitq-6p00 --backend cuda --no-update-check --drafter "$2" --context 16384 \
    --parallel 8 --no-thinking --prompt-cache-gib 0 > "$server_label.outer" 2>&1 &
  server_wrapper=$!
  for ((i=0;i<900;i++)); do
    if curl -fsS http://127.0.0.1:19348/v1/models > /dev/null 2>&1; then return 0; fi
    if ! kill -0 "$server_wrapper" 2>/dev/null; then tail -40 "$server_label.log" >&2; wait "$server_wrapper" || true; server_wrapper=; return 1; fi
    sleep 1
  done
  tail -40 "$server_label.log" >&2
  return 1
}
for arm in a1 b1 b2 a2; do
  label=abba-$arm
  if [[ $arm == a* ]]; then d=off; mode=plain; else d=$drafter; mode=dflash2; fi
  nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,utilization.gpu --format=csv > "$label.gpu.start"
  start_server "$label" "$d"
  ref=(); [[ $arm != a1 ]] && ref=(--reference abba-a1.json)
  nvidia-smi --query-gpu=clocks.sm --format=csv,noheader -lms 2000 > "$label.clocks" 2>/dev/null & smi=$!
  python3 -u gates.py speed --mode "$mode" --max-tokens 400 --answer-room 0 --prompt-cache 0 --calibrate-prompts --out "$label.json" "${ref[@]}"
  kill $smi 2>/dev/null || true
  curl -fsS http://127.0.0.1:19348/metrics > "$label.metrics" || true
  stop_server
  nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,utilization.gpu --format=csv > "$label.gpu.stop"
done
python3 abba.py > abba-summary.json
python3 -c 'import json;d=json.load(open("abba-summary.json"));print(d["exact_id_streams_vs_a1"], d["mismatches_logged"])'
{ date; nvidia-smi --query-gpu=power.limit,clocks.max.sm,clocks.applications.graphics --format=csv; nvidia-smi -q -d CLOCK,PERFORMANCE,POWER; systemctl list-units --all "*clock*" "*powerlimit*" --no-pager 2>&1; } > clock-state.txt 2>&1 || true
echo CELL2_DONE
