#!/usr/bin/env bash
# Internal run sm_121 c=1 4-workload speed (DGX Spark #5): 0892d1ae vs stock 76055ac6, plain and DF2, FITQ 6.00. Cold ABBA per mode.
# Lasse (Maxrio9) & Niklas Lenz (Nipale-ai).
set -euo pipefail
cd "$(dirname "$0")"
model=<work>/runs/6p0/pack; drafter=<work>/runs/6p0/drafter/
NEW=<work>/runs/full/bin/tf-0892d1ae; STOCK=<work>/runs/full/bin/tf-76055ac6
Q=<work>/runs/run/q
unset $(compgen -e | grep '^TF_' || true) 2>/dev/null || true
exec 9>/tmp/gpu.lock; flock -w 600 9
server_wrapper=; label=
stop_server() {
  [[ -z $server_wrapper ]] && return 0
  if [[ -f "$label.pgid" ]] && read -r pid < "$label.pgid" && kill -0 "$pid" 2>/dev/null; then kill -TERM -- "-$pid"; fi
  wait "$server_wrapper" || true; server_wrapper=
  python3 -c 'import json,sys; assert json.load(open(sys.argv[1]))["memguard_triggers"]==0' "$label.summary.json"
}
trap stop_server EXIT
start_server() { # label exe drafter
  label=$1-server; rm -f "$label.pgid"
  ./guarded.sh "$label" -- "$2" serve "$model" --host 127.0.0.1 --port 19410 --name qwen4-fitq-6p00 --backend cuda \
     --no-update-check --drafter "$3" --context 16384 --parallel 8 --no-thinking --prompt-cache-gib 0 > "$label.outer" 2>&1 &
  server_wrapper=$!
  for ((i=0;i<600;i++)); do
    curl -fsS http://127.0.0.1:19410/v1/models >/dev/null 2>&1 && return 0
    kill -0 "$server_wrapper" 2>/dev/null || { tail -40 "$label.log" >&2; return 1; }
    sleep 1
  done; return 1
}
{ sha256sum "$NEW" "$STOCK" "$model/model.fitq" "$drafter/drafter.fitq"; stat -L -c '%s %n' "$NEW" "$STOCK" "$model/model.fitq" "$drafter/drafter.fitq"; } | tee digests.txt
grep -q '^f6ebf6bb' digests.txt; grep -q '^5577a124' digests.txt
../cell1/clock_state.sh > clock_state.start.json
for mode in plain dflash2; do
  d=off; [[ $mode == dflash2 ]] && d=$drafter
  for arm in stock new new2 stock2; do
    exe=$STOCK; [[ $arm == new* ]] && exe=$NEW
    tag=$mode-$arm
    [[ -s $tag.json ]] && { echo "SKIP_DONE $tag"; continue; }
    start_server "$tag" "$exe" "$d"
    nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw --format=csv > $tag.gpu.start
    python3 -u $Q/bench/speed_receipt.py --base-url http://127.0.0.1:19410/v1 --model qwen4-fitq-6p00 --engine tensorfold-fitq \
      --quant fitq-6.00bpw --card DGX Spark #1 --gpu DGX Spark #5 --drafter $([[ $mode == plain ]] && echo none || echo dflash2) \
      --contexts 8192 --concurrency 1 --workloads prose,code,conv,structured --reps 3 --max-tokens 256 --temperature 0 \
      --calibrate-prompts --no-cal-cache --nonce-seed sm121-c1 --out $tag.json > $tag.bench.log 2>&1
    stop_server
    nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw --format=csv > $tag.gpu.stop
    echo "ARM_DONE $tag"
  done
done
../cell1/clock_state.sh > clock_state.end.json
python3 summarize.py > speed-summary.json
