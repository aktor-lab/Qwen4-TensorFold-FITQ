#!/usr/bin/env bash
# Internal run (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai): Cell 6 + sm_120 c=1 4-workload speed on RTX PRO 4500 box.
#   run410.sh cp6 | cell6 | speed
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd); B=$(dirname "$H"); OUT=$B/out; mkdir -p "$OUT"; cd "$OUT"
ROOT=./qwen4-basalt/qwen4-basalt; PIN=$ROOT/pin
P6=$PIN/packs/Qwen4-35B-A3B-FITQ-6.00bpw; P4=$ROOT/run/hf-4p00/Qwen4-35B-A3B-FITQ-4.00bpw
drafter=$ROOT/run/hf-4p00/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw
declare -A EXE=([cand]=$PIN/bin/cand-0892d1ae/tensorfold-native [stock]=$PIN/bin/stock-76055ac6/tensorfold-native)
PORT=19357; NAME=qwen4-fitq
[[ $(hostname -s) == rtxpro4500 ]]
export TF_FLASHNEXT_PLE_HOLD=mapped LC_ALL=C PYTHONUNBUFFERED=1 GATE_MODEL=$NAME
unset TF_FLASHNEXT_QSA_TC TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS TF_FLASHNEXT_DFLASH2_PLAIN_CONTEXT
server_wrapper=; server_label=
stop_server() {
  [[ -z $server_wrapper ]] && return 0
  if read -r pid < "$server_label.pgid" && kill -0 "$pid" 2>/dev/null; then kill -TERM -- "-$pid"; fi
  wait "$server_wrapper" || true; server_wrapper=
  python3 -c 'import json,sys; assert json.load(open(sys.argv[1]))["memguard_triggers"] == 0' "$server_label.summary.json"
}
trap stop_server EXIT
start_server() { # LABEL EXE MODEL DRAFTER CTX PAR
  server_label=$1-server; local exe=${EXE[$2]} model=$3 d=$4 ctx=$5 par=$6
  rm -f "$server_label.pgid"
  local cmd=("$exe" serve "$model" --host 127.0.0.1 --port $PORT --name $NAME --backend cuda --no-update-check --drafter "$d" --context "$ctx" --parallel "$par" --no-thinking --prompt-cache-gib 0)
  { echo "# exe=$2 sha256=$(sha256sum "$exe" | cut -c1-16)"; echo "TF_FLASHNEXT_PLE_HOLD=mapped desktop-gpu --timeout 3600 -- ${cmd[*]}"; } > "$server_label.launch"
  "$PIN/harness/guarded.sh" "$server_label" -- desktop-gpu --timeout 3600 -- "${cmd[@]}" > "$server_label.outer" 2>&1 &
  server_wrapper=$!
  for ((i=0;i<900;i++)); do
    if curl -fsS http://127.0.0.1:$PORT/v1/models > /dev/null 2>&1; then grep -m3 -iE 'GiB|model ' "$server_label.log" > "$server_label.fit" || true; return 0; fi
    if ! kill -0 "$server_wrapper" 2>/dev/null; then tail -60 "$server_label.log" > "$server_label.loadfail"; wait "$server_wrapper" || true; server_wrapper=; return 1; fi
    sleep 1
  done; return 1
}
do_cp6() { :; }  # pack copy step omitted from the receipt (site-specific transport)
digests() { sha256sum "$@" | tee digests.txt; stat -L -c '%s %n' "$@" | tee sizes.txt
  nvidia-smi --query-gpu=name,driver_version,compute_cap,clocks.sm,clocks.max.sm,power.limit,power.default_limit --format=csv > clock_state.txt; cat clock_state.txt; }
do_cell6() {
  digests "$P6/model.fitq" "${EXE[cand]}" "${EXE[stock]}"
  for e in stock cand; do
    start_server cell6-$e $e "$P6" off 8192 1
    python3 -u "$H/g410.py" panel --out cell6-$e.json $([[ $e == cand ]] && echo --reference cell6-stock.json)
    nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,power.limit --format=csv > cell6-$e.gpu.stop
    stop_server
  done
  python3 - <<'PY' | tee cell6-summary.json
import json
s=json.load(open("cell6-stock.json")); c=json.load(open("cell6-cand.json"))
eq=sum(s["rows"][k]["ids"]==c["rows"][k]["ids"] for k in s["rows"]); n=len(s["rows"])
print(json.dumps({"requests":n,"equal":eq,"ids_per_request":400,"identical_ids":sum(len(s["rows"][k]["ids"]) for k in s["rows"] if s["rows"][k]["ids"]==c["rows"][k]["ids"]),"total_ids":sum(len(v["ids"]) for v in s["rows"].values()),"PASS":eq==n and n>0 and not c["mismatches_vs_reference"]}))
PY
}
speed_arm() { # LABEL EXE DRAFTER MODE [REF]
  local label=$1 ref=(); [[ -n ${5:-} ]] && ref=(--reference "$5")
  nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,power.limit,utilization.gpu --format=csv > "$label.gpu.start"
  start_server "$label" "$2" "$P4" "$3" 16384 8
  nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv,noheader -lms 2000 > "$label.clocks" 2>/dev/null & local smi=$!
  python3 -u "$H/g410.py" speed --mode "$4" --out "$label.json" "${ref[@]}"
  kill $smi 2>/dev/null || true
  stop_server
  nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,power.limit,utilization.gpu --format=csv > "$label.gpu.stop"
}
do_speed() {
  digests "$P4/model.fitq" "$drafter/drafter.fitq" "${EXE[cand]}" "${EXE[stock]}"
  for m in plain df2; do
    d=off; mode=plain; [[ $m == df2 ]] && { d=$drafter; mode=dflash2; }
    speed_arm speed-$m-c1 cand "$d" $mode
    speed_arm speed-$m-s1 stock "$d" $mode speed-$m-c1.json
    speed_arm speed-$m-s2 stock "$d" $mode speed-$m-c1.json
    speed_arm speed-$m-c2 cand "$d" $mode speed-$m-c1.json
  done
  python3 - <<'PY' | tee speed-summary.json
import json, statistics as st
out={}
for m in ("plain","df2"):
    arms={a:json.load(open(f"speed-{m}-{a}.json")) for a in ("c1","s1","s2","c2")}
    pw={}
    for wl in ("prose","code","conv","structured"):
        v={a:arms[a]["per_workload_median_tok_s"][wl] for a in arms}
        c=st.median([x["agg_decode_tok_s"] for a in ("c1","c2") for x in arms[a]["samples"] if x["workload"]==wl])
        s=st.median([x["agg_decode_tok_s"] for a in ("s1","s2") for x in arms[a]["samples"] if x["workload"]==wl])
        pw[wl]={"arm_median_tok_s":v,"cand_pooled_median":c,"stock_pooled_median":s,"cand_vs_stock_pct":(c/s-1)*100}
    out[m]={"per_workload":pw,"id_mismatches_vs_c1":{a:len(arms[a]["mismatches_vs_reference"]) for a in ("s1","s2","c2")}}
print(json.dumps(out,indent=1))
PY
}
case "$1" in cp6) do_cp6;; cell6) do_cell6;; speed) do_speed;; esac
echo "DONE $1"
