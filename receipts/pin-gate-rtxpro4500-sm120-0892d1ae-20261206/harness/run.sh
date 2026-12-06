#!/usr/bin/env bash
# Internal run pin gate, sm_120 leg (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai, equal co-authors).
# Binaries: built on this host (Zen 3) with zig 0.17.0 + nvcc 13.4, `zig build native -Doptimize=safe -Dnvcc=$HOME/.local/bin/nvcc -Dsm=120`.
# Candidate: private private lab engine fix/fitq-parity-verify-on-metal 0892d1ae (Mac series eac0408d + near-tie fix
# a0e1fc3b/8ffeb235, cherry-picked). Stock: public 76055ac6 built from the same toolchain on the same host (see Binaries; the RTX PRO 6000 box
# builds 144e507b/42b1abba target the Xeon CPU and stop with SIGILL here), plus the pinned
# sm_120 gate binary 6e5ec0bd (internal run build) for the reference prompts on 4.00.
# Card: RTX PRO 4500 box, RTX PRO 4500 Blackwell 32 GB, sm_120. Default env (no TF_FLASHNEXT_QSA_TC). Stock clocks, 200 W default.
# Harness: Internal run route 1 / internal run (8,192 input IDs, 400 output IDs, code/prose/structured x 2 reps, c=1/4/8, greedy,
# --context 16384 --parallel 8 --no-thinking --prompt-cache-gib 0, TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS unset so DF2 drafts
# at c=8 too). Every server under desktop-gpu --timeout inside guarded.sh (memguard), TF_FLASHNEXT_PLE_HOLD=mapped.
#   PACK=4p00|5p00|6p00 run.sh load|panel|ref|cost|prefill
#   load    digests + DF2 streaming probe on the candidate
#   panel   candidate cold A1 plain -> B1 DF2 -> B2 DF2 -> A2 plain; counts (B1+B2+A2 vs A1, 400 IDs); splitdiag on a split
#   ref     launcher token_check (f5a9ae8f) + aktor-verify 0.1.6 fixed prompts on candidate and stock (README quick-start
#           server for the pack; DF2 and plain), integer-ID compare
#   cost    candidate vs stock ABBA c1 -> s1 -> s2 -> c2, plain and DF2, gates.py speed cells
#   prefill candidate vs stock ABBA, plain, --context 132096 --parallel 1: 8K and 128K TTFT
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd); B=$(dirname "$H")
PACK=${PACK:?PACK=4p00|5p00|6p00}
OUT=$B/run-$PACK; mkdir -p "$OUT"; cd "$OUT"
ROOT=./qwen4-basalt/qwen4-basalt
case $PACK in
  4p00) model=$ROOT/run/hf-4p00/Qwen4-35B-A3B-FITQ-4.00bpw; qs_ctx=132096; qs_par=1 ;;
  5p00) model=$ROOT/pin/packs/Qwen4-35B-A3B-FITQ-5.00bpw; qs_ctx=32768; qs_par=2 ;;
  6p00) model=$ROOT/pin/packs/Qwen4-35B-A3B-FITQ-6.00bpw; qs_ctx=16384; qs_par=8 ;;
esac
drafter=$ROOT/run/hf-4p00/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw
declare -A EXE=([cand]=$B/bin/cand-0892d1ae/tensorfold-native [stock]=$B/bin/stock-76055ac6/tensorfold-native
                [pin]=$ROOT/run/new/out/native/bin/tensorfold-native)
NAME=qwen4-fitq-$PACK
PORT=19357
AV=$B/av
[[ $(hostname -s) == rtxpro4500 ]]
export TF_FLASHNEXT_PLE_HOLD=mapped LC_ALL=C PYTHONUNBUFFERED=1 GATE_MODEL=$NAME
unset TF_FLASHNEXT_QSA_TC TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS TF_FLASHNEXT_DFLASH2_PLAIN_CONTEXT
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
# start_server LABEL EXE(cand|stock|pin) DRAFTER(off|path) [CONTEXT PARALLEL THINK(no|default) EXTRAENV...]
start_server() {
  server_label=$1-server
  local exe=${EXE[$2]} d=$3 ctx=${4:-16384} par=${5:-8} think=${6:-no}
  local extra=("${@:7}")
  local tflag=(--no-thinking); [[ $think == default ]] && tflag=()
  rm -f "$server_label.pgid"
  local cmd=(env "${extra[@]}" "$exe" serve "$model" --host 127.0.0.1 --port $PORT --name $NAME --backend cuda \
    --no-update-check --drafter "$d" --context "$ctx" --parallel "$par" "${tflag[@]}" --prompt-cache-gib 0)
  { echo "# exe=$2 sha256=$(sha256sum "$exe" | cut -c1-16)"; echo "TF_FLASHNEXT_PLE_HOLD=$TF_FLASHNEXT_PLE_HOLD desktop-gpu --timeout 3600 -- ${cmd[*]}"; } > "$server_label.launch"
  "$H/guarded.sh" "$server_label" -- desktop-gpu --timeout 3600 -- "${cmd[@]}" > "$server_label.outer" 2>&1 &
  server_wrapper=$!
  for ((i=0;i<900;i++)); do
    if curl -fsS http://127.0.0.1:$PORT/v1/models > /dev/null 2>&1; then
      grep -m3 -iE 'GiB|model ' "$server_label.log" > "$server_label.fit" || true
      return 0
    fi
    if ! kill -0 "$server_wrapper" 2>/dev/null; then tail -60 "$server_label.log" > "$server_label.loadfail"; cat "$server_label.loadfail" >&2; wait "$server_wrapper" || true; server_wrapper=; return 1; fi
    sleep 1
  done
  tail -60 "$server_label.log" > "$server_label.loadfail"
  return 1
}
speed_arm() { # LABEL EXE DRAFTER MODE [REF]
  local label=$1
  nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,power.limit,utilization.gpu --format=csv > "$label.gpu.start"
  start_server "$label" "$2" "$3"
  local ref=(); [[ -n ${5:-} ]] && ref=(--reference "$5")
  if [[ ${WARM:-0} == 1 ]]; then
    python3 "$H/warmmaps.py" "$(pgrep -n -f "^/[^ ]*/tensorfold-native serve")" "$label.warm.json" || true
  fi
  grep -E 'MemAvailable|SwapFree|SwapTotal|^Cached' /proc/meminfo > "$label.meminfo.start"
  nvidia-smi --query-gpu=clocks.sm --format=csv,noheader -lms 2000 > "$label.clocks" 2>/dev/null & local smi=$!
  python3 "$H/memlog.py" "$label.memlog.jsonl" & local ml=$!
  vmstat -n -t -w 1 > "$label.vmstat" & local vs=$!
  python3 -u "$H/gates.py" speed --mode "$4" --max-tokens 400 --answer-room 0 --prompt-cache 0 --calibrate-prompts --out "$label.json" "${ref[@]}"
  kill $smi $ml $vs 2>/dev/null || true
  curl -fsS http://127.0.0.1:$PORT/metrics > "$label.metrics" || true
  stop_server
  nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,power.limit,utilization.gpu --format=csv > "$label.gpu.stop"
}
do_load() {
  { nvidia-smi --query-gpu=name,driver_version,compute_cap,clocks.sm,clocks.max.sm,power.limit,power.default_limit,memory.total --format=csv; uname -srm; ls -la "$model"; df -h ./qwen4-basalt; } > run-environment.txt
  sha256sum "$model/model.fitq" "${EXE[cand]}" "${EXE[stock]}" "${EXE[pin]}" "$drafter/drafter.fitq" "$drafter/config.json" "$model/tokenizer.json" "$model/chat_template.jinja" "$model/config.json" | tee load-digests.txt
  stat -L -c '%s %n' "$model/model.fitq" "$drafter/drafter.fitq" "${EXE[cand]}" "${EXE[stock]}" | tee load-sizes.txt
  [[ ! -e $model/fitq_stats.json ]] && echo "no fitq_stats.json in pack folder" | tee -a load-sizes.txt
  if ! start_server load-b cand "$drafter"; then echo "LOAD_FAIL context=16384 parallel=8 drafter=on"; exit 3; fi
  python3 -u "$H/gates.py" probe --mode dflash2 --out load-b-probe.json
  sp=$(pgrep -n -f "^/[^ ]*/tensorfold-native serve"); grep -v '\.so' /proc/$sp/maps | awk '$6 ~ /^\//' > load-b-server.maps || true
  cat /proc/$sp/smaps_rollup > load-b-server.smaps_rollup 2>/dev/null || true
  grep -i -E 'draft|fitq|dflash|qsa|GiB' load-b-server.log | head -60 > load-b-drafter-lines.txt || true
  stop_server
  echo LOAD_OK
}
do_panel() {
  speed_arm abba-a1 cand off plain
  speed_arm abba-b1 cand "$drafter" dflash2 abba-a1.json
  speed_arm abba-b2 cand "$drafter" dflash2 abba-a1.json
  speed_arm abba-a2 cand off plain abba-a1.json
  python3 "$H/abba.py" > abba-summary.json || true
  python3 "$H/counts.py" | tee counts.json
  if ! python3 -c 'import json,sys; sys.exit(0 if json.load(open("counts.json"))["PASS"] else 1)'; then
    start_server split-plain cand off; python3 -u "$H/splitdiag.py" plain split-plain.json || echo SPLIT_PLAIN_RC=$?; stop_server
    start_server split-df2 cand "$drafter"; python3 -u "$H/splitdiag.py" dflash2 split-df2.json || echo SPLIT_DF2_RC=$?; stop_server
  fi
  echo PANEL_DONE
}
do_ref() {
  local exes=(cand stock); [[ $PACK == 4p00 ]] && exes+=(pin)
  for m in df2 plain; do
    local d=off; [[ $m == df2 ]] && d=$drafter
    for e in "${exes[@]}"; do
      start_server ref-$m-$e $e "$d" $qs_ctx $qs_par default TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=8
      python3 -u "$H/refprompts.py" --url http://127.0.0.1:$PORT/v1 --avdir "$AV" --out ref-$m-$e.json
      stop_server
    done
    for e in "${exes[@]:1}"; do python3 "$H/compare_ref.py" ref-$m-cand.json ref-$m-$e.json > ref-$m-cand-vs-$e.json; done
  done
  python3 - <<'EOF' | tee ref-summary.json
import json, glob
print(json.dumps({p: {k: v for k, v in json.load(open(p)).items() if k in ("tc", "av", "all")} for p in sorted(glob.glob("ref-*-cand-vs-*.json"))}, indent=1))
EOF
  echo REF_DONE
}
do_cost() {
  for m in plain df2; do
    d=off; mode=plain; [[ $m == df2 ]] && { d=$drafter; mode=dflash2; }
    speed_arm cost-$m-c1 cand "$d" $mode abba-a1.json
    speed_arm cost-$m-s1 stock "$d" $mode abba-a1.json
    speed_arm cost-$m-s2 stock "$d" $mode abba-a1.json
    speed_arm cost-$m-c2 cand "$d" $mode abba-a1.json
  done
  echo COST_DONE
}
do_prefill() {
  for arm in c1 s1 s2 c2; do
    label=prefill-$arm; e=cand; [[ $arm == s* ]] && e=stock
    start_server "$label" $e off 132096 1
    nvidia-smi --query-gpu=clocks.sm --format=csv,noheader -lms 2000 > "$label.clocks" 2>/dev/null & smi=$!
    python3 -u "$H/prefill.py" --out "$label.json"
    kill $smi 2>/dev/null || true
    stop_server
  done
  python3 "$H/cost.py" | tee cost-summary.json
  echo PREFILL_DONE
}
do_warm() { # Chief: one extra candidate/stock pair per mode with the page cache warm and no other job of this gate running
  for m in plain df2; do
    d=off; mode=plain; [[ $m == df2 ]] && { d=$drafter; mode=dflash2; }
    sync; sleep 20
    WARM=1 speed_arm warm-$m-c cand "$d" $mode abba-a1.json
    WARM=1 speed_arm warm-$m-s stock "$d" $mode abba-a1.json
  done
  python3 "$H/stalls.py" | tee stalls.json
  echo WARM_DONE
}
do_loadmin() { # smallest serving shape, plain, to see whether the weights fit at all
  for shape in "8192 1" "4096 1"; do
    set -- $shape
    if start_server loadmin-$1x$2 cand off $1 $2; then echo "LOADMIN_OK context=$1 parallel=$2"; stop_server; return 0; fi
    echo "LOADMIN_FAIL context=$1 parallel=$2"
  done
}
for ph in "$@"; do
  case "$ph" in
    load) do_load ;; loadmin) do_loadmin ;; panel) do_panel ;; ref) do_ref ;; cost) do_cost ;; prefill) do_prefill ;; warm) do_warm ;; stalls) python3 "$H/stalls.py" | tee stalls.json ;;
    *) exit 2 ;;
  esac
done
echo "ALL_DONE $PACK $*"
