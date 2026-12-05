#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ $(hostname -s) == DGX Spark #2 ]]
export DOCKER_HOST=unix:///run/user/$(id -u)/docker.sock
image=ubuntu@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391
root=$PWD
baseline=$HOME/runs/item71-20261204/baseline/native
candidate=$root/candidate/native
model=$HOME/runs/20261204-qwen4-35b-a3b-24gb-spark/out-r4096
draft=$HOME/qwen4-fitq/models/RadixArk--Qwen4-35B-A3B-Dflash2
mg=$HOME/qwen4/fleet/memguard.sh
nsys=/opt/nvidia/nsight-systems/2025.3.2/target-linux-sbsa-armv8/nsys
port=19111
base=http://127.0.0.1:$port/v1
name=
guard=
sampler=
exec 9>/tmp/gpu.lock
flock -w 120 9
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
[[ -s $root/evidence/binaries.sha256 ]]
sha256sum --check "$root/evidence/binaries.sha256"
stop_server() {
    [[ -n $name ]] || return 0
    docker stop -t 25 "$name" >/dev/null 2>&1 || true
    docker inspect --format '{{json .State}}' "$name" > "$out.state.json" || true
    docker logs "$name" > "$out.server.log" 2>&1 || true
    docker rm "$name" >/dev/null 2>&1 || true
    [[ -z $sampler ]] || { kill "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true; }
    [[ -z $guard ]] || "$mg" stop "$guard"
    name= guard= sampler=
}
trap stop_server EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
start_server() {
    local native=$1 drafter=$2 phase=$3
    name=item111-$arm
    out=$root/evidence/$arm
    guard=$out.memguard.pid
    local -a entry=() extra=()
    if [[ $phase == profile ]]; then
        extra=(-v /opt/nvidia/nsight-systems:/opt/nvidia/nsight-systems:ro)
        entry=("$nsys" launch --session-new="$name" --trace=cuda,nvtx --cuda-graph-trace=node)
    fi
    docker create --name "$name" --device nvidia.com/gpu=all -p "127.0.0.1:$port:$port" \
        --ulimit memlock=-1 -e HOME=/root -e XDG_CACHE_HOME=/item111/cache \
        -v "$native:$native:ro" -v "$model:$model:ro" -v "$draft:$draft:ro" -v "$root:/item111" \
        "${extra[@]}" "$image" "${entry[@]}" "$native/bin/tensorfold-native" serve "$model" \
        --host 0.0.0.0 --port "$port" --name qwen4-fitq-4p0 --backend cuda --no-update-check \
        --drafter "$drafter" --context 16384 --parallel 8 --no-thinking --prompt-cache-gib 0 >/dev/null
    "$mg" start "$name" 2.5 "$out.memguard.log" "$guard" 4 1.0
    (
        while :; do
            printf '%s ' "$(date +%s.%N)"
            awk '/^MemAvailable:/{printf "%s ",$2}' /proc/meminfo
            nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu,clocks.sm,power.draw --format=csv,noheader,nounits
            sleep 1
        done
    ) 9>&- > "$out.gpu.tsv" &
    sampler=$!
    docker start "$name" >/dev/null
    for ((i=0;i<180;i++)); do
        if curl -fsS "$base/models" > "$out.models.json" 2>/dev/null; then return; fi
        if [[ $(docker inspect --format '{{.State.Running}}' "$name") != true ]]; then docker logs "$name"; return 1; fi
        sleep 1
    done
    docker logs "$name"
    return 1
}
replay() {
    local phase=$1 suffix=$2
    shift 2
    python3 -u replay.py --phase "$phase" --base-url "$base" --calibrate-prompts --out "$out.$suffix.jsonl" "$@"
}
for mode in plain dflash2; do
    drafter=$draft
    [[ $mode == dflash2 ]] || drafter=off
    phase=$1
    case "$phase" in
        parity) arms=(a1 a2 b1) ;;
        profile) arms=(a1 b1 b2 a2) ;;
        speed) arms=(a1 b1 b2 a2) ;;
        *) exit 2 ;;
    esac
    for leg in "${arms[@]}"; do
        native=$baseline
        [[ $leg == a* ]] || native=$candidate
        arm=$phase-$mode-$leg
        if [[ $phase == profile && -s $root/evidence/$arm.shapes.json ]]; then continue; fi
        start_server "$native" "$drafter" "$phase"
        replay warm warm --concurrency 1 4 8 --workloads code --tokens 16
        case "$phase" in
            parity)
                reference=()
                [[ $leg == a1 ]] || reference=(--reference "$root/evidence/$phase-$mode-a1.$phase.jsonl")
                replay parity parity --workloads code "${reference[@]}"
                ;;
            profile)
                docker exec "$name" "$nsys" start --session="$name" --output="/item111/evidence/$arm" --sample=none --cpuctxsw=none
                replay profile profile --workloads code --concurrency 8 --tokens 256
                docker exec "$name" "$nsys" stop --session="$name"
                ;;
            speed)
                reference=()
                [[ $leg == a1 ]] || reference=(--reference "$root/evidence/$phase-$mode-a1.$phase.jsonl")
                replay speed speed --reps 2 "${reference[@]}"
                ;;
        esac
        curl -fsS "http://127.0.0.1:$port/metrics" > "$out.metrics"
        stop_server
        if rg -q 'breached floor' "$out.memguard.log"; then exit 4; fi
        if [[ $phase == profile ]]; then
            "$nsys" export --type=sqlite --force-overwrite=true --quiet=true --output="$out.sqlite" "$out.nsys-rep"
            python3 trace-rows.py "$out.sqlite" "$out.profile.jsonl" > "$out.shapes.json"
        fi
    done
done
