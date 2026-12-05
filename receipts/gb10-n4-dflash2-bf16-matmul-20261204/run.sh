#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ $(hostname -s) == DGX Spark #4 ]]
model=$HOME/runs/item66-20261204/serve-model
draft=$HOME/models/RadixArk--Qwen4-35B-A3B-Dflash2
binary=$PWD/candidate/native/bin/tensorfold-native
oracle=$HOME/runs/item99-20261204
phase=$1
exec 9>/tmp/gpu.lock
flock -w 180 9
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
nvidia-smi --query-gpu=name,driver_version,pstate,temperature.gpu,clocks.sm,power.draw,utilization.gpu --format=csv > "$phase.gpu.preflight"
wrapper=
label=
trace=
stop_trace() {
    if [[ -z $trace ]]; then return; fi
    nsys stop --session="$trace"
    trace=
}
stop_server() {
    if [[ -z $wrapper ]]; then return; fi
    if [[ -s $label.pgid ]] && read -r pid < "$label.pgid" && kill -0 "$pid" 2>/dev/null; then
        kill -TERM -- "-$pid"
    fi
    wait "$wrapper" || true
    wrapper=
    python3 -c 'import json,sys; g=json.load(open(sys.argv[1])); assert g["memguard_triggers"] == g["rc"] == 0, g' "$label.summary.json"
}
cleanup() {
    set +e
    stop_trace
    stop_server
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

start_server() {
    label=$1-server
    local small_tiles=$2
    local -a entry=()
    if [[ ${3:-} == trace ]]; then
        entry=(nsys launch --session-new="$1" --trace=cuda --cuda-graph-trace=node)
    fi
    rm -f "$label.pgid"
    TF_FLASHNEXT_DFLASH2_SMALL_TILES="$small_tiles" \
        bash guarded.sh "$label" -- "${entry[@]}" "$binary" serve "$model" --host 127.0.0.1 --port 19099 \
        --name qwen4-fitq-6p0 --backend cuda --no-update-check --drafter "$draft" --context 16384 \
        --parallel 8 --no-thinking --prompt-cache-gib 0 > "$label.outer" 2>&1 &
    wrapper=$!
    for ((i=0;i<180;i++)); do
        if curl -fsS http://127.0.0.1:19099/v1/models > /dev/null 2>&1; then return; fi
        if ! kill -0 "$wrapper" 2>/dev/null; then tail -30 "$label.log" >&2; return 1; fi
        sleep 1
    done
    tail -30 "$label.log" >&2
    return 1
}

gpu_state() {
    nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,utilization.gpu --format=csv > "$1"
}

case "$phase" in
    parity)
        for arm in a b; do
            tiles=0; [[ $arm == b ]] && tiles=1
            start_server "parity-$arm" "$tiles"
            for cap in 32 128; do
                python3 -u gates.py parity --mode dflash2 --cap "$cap" --reference "$oracle/oracle-plain-$cap.json" --out "parity-$arm-$cap.json"
            done
            stop_server
        done
        ;;
    profile)
        nsys profile --gpu-metrics-devices=help > evidence/nsys-metrics.txt 2>&1 || true
        for arm in a1 b1 b2 a2; do
            tiles=0; [[ $arm == b* ]] && tiles=1
            prefix="profile-$arm"
            gpu_state "$prefix.gpu.start"
            start_server "$prefix" "$tiles" trace
            python3 -u gates.py probe --mode dflash2 --out "$prefix.warm.json"
            nsys start --session="$prefix" --output="$PWD/$prefix" --sample=none --cpuctxsw=none
            trace=$prefix
            python3 -u profile-run.py "$prefix"
            stop_trace
            stop_server
            nsys export --type sqlite --output "$prefix.sqlite" "$prefix.nsys-rep"
            gpu_state "$prefix.gpu.stop"
        done
        python3 -u profile-parse.py > evidence/profile-summary.json
        ;;
    abba)
        for arm in a1 b1 b2 a2; do
            tiles=0; [[ $arm == b* ]] && tiles=1
            prefix="abba-$arm"
            gpu_state "$prefix.gpu.start"
            start_server "$prefix" "$tiles"
            ref=()
            [[ $arm != a1 ]] && ref=(--reference abba-a1.json)
            python3 -u gates.py speed --mode dflash2 --answer-room 0 --prompt-cache 0 --calibrate-prompts --out "$prefix.json" "${ref[@]}"
            curl -fsS http://127.0.0.1:19099/metrics > "$prefix.metrics"
            stop_server
            gpu_state "$prefix.gpu.stop"
        done
        python3 -u summarize.py > evidence/abba-summary.json
        ;;
    *) exit 2 ;;
esac
