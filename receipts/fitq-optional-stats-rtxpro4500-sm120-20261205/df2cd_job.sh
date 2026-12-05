#!/usr/bin/env bash
# Internal run (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai, equal co-authors): greedy parity of TensorFold 76055ac6
# (fitq_stats.json optional) against dd2cfe0a on one card. Same pack, drafter and flags for both binaries.
# GPU_WRAP (optional) prefixes each server, e.g. 'desktop-gpu --timeout 2400 --'. Servers: 16K x 8 slots, no thinking, prompt cache off. Order old-plain, new-plain, new-plain2, old-plain2 (ABBA c=1
# decode), new-df2, old-df2. Each server: parity.py run (8 prompts, c=1 and c=8, 64 tokens) + parity.py speed.
set -u
export DIR=${DIR:?} LC_ALL=C PYTHONUNBUFFERED=1
D=$DIR; PACK=${PACK:?}; DRAFTER=${DRAFTER:?}; OLD=${OLD_BIN:?}; NEW=${NEW_BIN:?}; PORT=${PORT:-18940}
cd "$D"; mkdir -p runs; chmod +x guarded.sh
start() { # name bin drafter
  rm -f runs/$1.pgid; nohup ./guarded.sh "$1" -- ${GPU_WRAP:-} "$2" serve "$PACK" --host 127.0.0.1 --port $PORT --name qwen4-fitq-4p0 \
    --backend cuda --no-update-check --drafter "$3" --context 16384 --parallel 8 --no-thinking --prompt-cache-gib 0 >/dev/null 2>&1 &
  sleep 3
  for i in $(seq 1 300); do sleep 3; kill -0 "$(cat runs/$1.pgid 2>/dev/null)" 2>/dev/null || { echo "DIED $1"; tail -20 runs/$1.log; return 1; }
    curl -sf 127.0.0.1:$PORT/v1/models >/dev/null && { echo "UP $1 after $((i*3))s"; return 0; }; done; echo "TIMEOUT $1"; return 1; }
stop() { p=$(cat runs/$1.pgid); kill -TERM -$p 2>/dev/null; for i in $(seq 1 90); do kill -0 $p 2>/dev/null || break; sleep 1; done
  kill -0 $p 2>/dev/null && { kill -KILL -$p; echo "KILLED $1"; }; sleep 3; cat runs/$1.summary.json 2>/dev/null; }
one() { # name bin drafter
  start "$1" "$2" "$3" || return 1
  python3 parity.py run --url http://127.0.0.1:$PORT/v1 --label "$1" --out runs/$1.parity.json
  python3 parity.py speed --url http://127.0.0.1:$PORT/v1 --label "$1" --out runs/$1.speed.json | tail -1
  stop "$1"; }
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm --format=csv > runs/clocks_pre_df2cd.txt 2>&1
one old-df2c "$OLD" "$DRAFTER"; one new-df2c "$NEW" "$DRAFTER"; one new-df2d "$NEW" "$DRAFTER"; one old-df2d "$OLD" "$DRAFTER"
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm --format=csv > runs/clocks_post_df2cd.txt 2>&1
for m in df2c df2d; do python3 parity.py cmp runs/old-$m.parity.json runs/new-$m.parity.json --out runs/cmp-$m.json; done
echo DONE
