#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ $(hostname -s) == DGX Spark #2 ]]
export DOCKER_HOST=unix:///run/user/$(id -u)/docker.sock
image=ubuntu@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391
home=<work>
bin=$home/runs/item71-20261204/baseline/native/bin/tensorfold-native
model=$home/runs/20261204-qwen4-35b-a3b-24gb-spark/out-r4096
draft=$home/qwen4-fitq/models/RadixArk--Qwen4-35B-A3B-Dflash2
mg=$home/qwen4/fleet/memguard.sh
out=$PWD
port=19086
skip_ingest=0
name=
guard=
sampler=
exec 9>/tmp/gpu.lock
flock -w 2700 9
stop_server() {
    [[ -n $name ]] || return 0
    docker stop -t 25 "$name" >/dev/null 2>&1 || true
    docker inspect --format '{{json .State}}' "$name" > "$out/$arm.state.json" || true
    docker logs "$name" > "$out/$arm.server.log" 2>&1 || true
    docker rm "$name" >/dev/null 2>&1 || true
    [[ -z $sampler ]] || { kill "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true; }
    [[ -z $guard ]] || "$mg" stop "$guard"
    name= guard= sampler=
}
trap stop_server EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
start_server() {
    local drafter=$1 threshold=$2 trace=$3
    name=item86-${arm//_/-}
    guard=$out/$arm.memguard.pid
    local -a entry=()
    local -a extra=()
    if [[ $trace == 1 ]]; then
        local nsys=/opt/nvidia/nsight-systems/2025.3.2/target-linux-sbsa-armv8/nsys
        extra=(-v /opt/nvidia/nsight-systems:/opt/nvidia/nsight-systems:ro -e TF_FLASHNEXT_DEPTH_LOG=2)
        entry=("$nsys" launch --session-new="$name" --trace=cuda,nvtx --cuda-graph-trace=node)
    fi
    docker create --name "$name" --device nvidia.com/gpu=all -p "127.0.0.1:$port:$port" \
        --ulimit memlock=-1 -e HOME=/root -e XDG_CACHE_HOME=/item86/cache \
        -e TF_FLASHNEXT_DFLASH2_SKIP_PLAIN_INGEST="$skip_ingest" \
        -e TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS="$threshold" \
        -v "$home/runs/item71-20261204/baseline/native:$home/runs/item71-20261204/baseline/native:ro" \
        -v "$model:$model:ro" -v "$draft:$draft:ro" -v "$out:/item86" \
        "${extra[@]}" "$image" "${entry[@]}" "$bin" serve "$model" --host 0.0.0.0 --port "$port" \
        --name qwen4-fitq-4p0 --backend cuda --no-update-check --drafter "$drafter" \
        --context 16384 --parallel 8 --no-thinking --prompt-cache-gib 0 >/dev/null
    "$mg" start "$name" 2.5 "$out/$arm.memguard.log" "$guard" 4 1.0
    (
        while :; do
            printf '%s ' "$(date +%s.%N)"
            awk '/^MemAvailable:/{printf "%s ",$2}' /proc/meminfo
            nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu,clocks.sm,power.draw --format=csv,noheader,nounits
            sleep 1
        done
    ) 9>&- > "$out/$arm.gpu.tsv" &
    sampler=$!
    docker start "$name" >/dev/null
    for ((i=0;i<180;i++)); do
        if curl -fsS "http://127.0.0.1:$port/v1/models" > "$arm.models.json" 2>/dev/null; then return; fi
        if [[ $(docker inspect --format '{{.State.Running}}' "$name") != true ]]; then docker logs "$name"; return 1; fi
        sleep 1
    done
    docker logs "$name"
    return 1
}
speed() {
    python3 -u speed_receipt.py --base-url "http://127.0.0.1:$port/v1" --model qwen4-fitq-4p0 \
        --engine tensorfold-e8d655b38 --quant fitq-4.00bpw-r4096 --card gb10-n6-gb10 \
        --drafter "$arm" --contexts 8192 --concurrency "$1" --calibrate-prompts \
        --reps "$2" --max-tokens "$3" --workloads "$4" --nonce-seed item86-fixed --out "$arm.speed.json"
    curl -fsS "http://127.0.0.1:$port/metrics" > "$arm.metrics"
}
case "$1" in
    speed)
        for arm in plain dflash2 guard8; do
            [[ ! -s $arm.speed.json ]] || continue
            drafter=$draft threshold=12
            [[ $arm != plain ]] || drafter=off
            [[ $arm != guard8 ]] || threshold=8
            start_server "$drafter" "$threshold" 0
            speed 1,2,4,8 3 256 code,prose,structured
            stop_server
        done
        ;;
    profile)
        shift
        for arm in "$@"; do
            drafter=$draft
            [[ $arm != profile_plain_* ]] || drafter=off
            conc=${arm##*_c}
            start_server "$drafter" 12 1
            docker exec "$name" /opt/nvidia/nsight-systems/2025.3.2/target-linux-sbsa-armv8/nsys start --session="$name" --output="/item86/$arm" --sample=none --cpuctxsw=none
            speed "$conc" 1 96 code
            docker exec "$name" /opt/nvidia/nsight-systems/2025.3.2/target-linux-sbsa-armv8/nsys stop --session="$name"
            stop_server
        done
        ;;
    refine)
        prefix=${5:-refine}
        arms=("${prefix}_plain" "${prefix}_dflash2")
        if [[ $prefix == boundary ]]; then arms=("${prefix}_dflash2" "${prefix}_plain"); fi
        for arm in "${arms[@]}"; do
            drafter=$draft
            [[ $arm != "${prefix}_plain" ]] || drafter=off
            start_server "$drafter" 12 0
            speed "${2:?concurrencies required}" "${3:-2}" 256 "${4:-code,prose,structured}"
            stop_server
        done
        ;;
    guard-candidate)
        bin="/item86/candidate-build/native/bin/tensorfold-native"
        skip_ingest=1
        arm=skip_ingest8_gate
        start_server "$draft" 8 0
        speed 1,4,8 1 32 code,prose,structured
        python3 guard-gate.py "$arm.speed.raw.jsonl" dflash2.speed.raw.jsonl > "$arm.parity.json"
        stop_server
        arm=skip_ingest8
        start_server "$draft" 8 0
        speed 1,4,8 2 256 code,prose,structured
        stop_server
        ;;
    *) exit 2 ;;
esac
