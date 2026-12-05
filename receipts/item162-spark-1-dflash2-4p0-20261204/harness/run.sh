#!/usr/bin/env bash
# Item 162 (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai): self-quantized RadixArk DFlash2 -> FITQ 4.00 bpw (t4) drafter vs
# Morrowmake DFlash2-FITQ-6.00bpw on spark-1, Item 131 FITQ 5.00-bpw r4096 MTP pack, TensorFold e8d655b3 (a7644bd6...), zero rebuild.
# usage: run.sh quant|load|parity|aba
set -euo pipefail
R=/home/lasse/runs/20261204-item162-fitq-df2-4p0-ab
cd "$R"
T=/home/lasse/runs/20261204-item131-fitq-5p00-serve
model=$T/pack
exe=$T/bin/tensorfold-native
src=$T/models/RadixArk--Qwen4-35B-A3B-Dflash2
draft_a=/home/lasse/models/Morrowmake--Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw-Morrowmake
draft_b=$R/drafter-fitq-4p00
G=/home/lasse/runs/20261204-fitq-42d29304-gate42
MG=/home/lasse/qwen4/fleet/memguard.sh
[[ $(hostname -s) == spark ]]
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
  ./guarded.sh "$server_label" -- "$exe" serve "$model" --host 127.0.0.1 --port 19162 \
    --name qwen4-fitq-5p00 --backend cuda --no-update-check --drafter "$drafter" --context 16384 \
    --parallel 8 --no-thinking --prompt-cache-gib 0 > "$server_label.outer" 2>&1 &
  server_wrapper=$!
  for ((i=0;i<300;i++)); do
    if curl -fsS http://127.0.0.1:19162/v1/models > /dev/null 2>&1; then return 0; fi
    if ! kill -0 "$server_wrapper" 2>/dev/null; then tail -40 "$server_label.log" >&2; wait "$server_wrapper" || true; server_wrapper=; return 1; fi
    sleep 1
  done
  tail -40 "$server_label.log" >&2
  return 1
}
gpumem() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1; }
mode=$1
case "$mode" in
  quant)
    [[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]] || { echo "GPU busy"; exit 1; }
    export LC_ALL=C OMP_NUM_THREADS=6 CUDA_HOME=/usr/local/cuda PYTHONUNBUFFERED=1
    export PATH="$CUDA_HOME/bin:$HOME/venv-fitq/bin:$PATH" FITQ_ROOT="$G/fitq" FITQ_CACHE_DIR="$G/fitq_cache"
    export PYTHONPATH="$HOME/transformers-qwen4/site:$G/control:$G/fitq"
    py=$HOME/venv-fitq/bin/python
    { echo "fitq HEAD $(git -C "$G/fitq" rev-parse HEAD)"; git -C "$G/fitq" status --short; git -C "$G/fitq" diff | sha256sum | sed 's/^/fitq worktree diff sha256 /'; } > fitq-provenance.txt
    (cd "$src" && sha256sum -c SHA256SUMS) > src-sha256-check.txt 2>&1 || { cat src-sha256-check.txt; exit 5; }
    rm -rf "$draft_b"
    args=(drafter --model "$src" --target "$model/model.fitq" --out "$draft_b" --linear t4 --rot-in-max 4096 --device cuda)
    printf '%s\n' "${args[@]}" > quant-argv.txt
    t0=$(date +%s)
    (cd "$G/fitq" && setsid bash -c 'echo $$ > "$1"; shift; exec "$@"' _ "$R/quant.pid" "$py" -m fitq "${args[@]}" </dev/null > "$R/quant.log" 2>&1) &
    job=$!; sleep 1
    $MG start "pidfile:$R/quant.pid" 2.5 "$R/quant.memguard.log" "$R/quant.memguard.pid" 4 1.0
    wait "$job" && rc=0 || rc=$?
    $MG stop "$R/quant.memguard.pid" || true
    echo "quant rc=$rc wall_s=$(( $(date +%s)-t0 )) memguard_triggers=$(grep -c killed quant.memguard.log 2>/dev/null || true)"
    tail -30 quant.log
    [[ $rc == 0 ]] || exit 6
    ls -la "$draft_b"
    (cd "$G/fitq" && "$py" -m fitq verify "$draft_b" --write-sha256) > verify.log 2>&1 && vrc=0 || vrc=$?
    echo "verify rc=$vrc"; cat verify.log
    [[ $vrc == 0 ]] || exit 7
    # rot_in<=4096 guard: audit every record's rot_in from the header
    (cd "$G/fitq" && "$py" - "$draft_b" <<'PY') | tee rot-in-audit.json
import json, sys
from pathlib import Path
from fitq.format import container as hx
p = hx.resolve_weights_path(sys.argv[1])
with open(p, "rb") as f:
    _, hdr, _ = hx._read_prefix_header_text(f, p.stat().st_size, str(p))
rot, kinds = [], {}
def walk(o):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == "rot_in" and isinstance(v, int): rot.append(v)
            walk(v)
    elif isinstance(o, list):
        for v in o: walk(v)
walk(hdr["tensors"])
for t in (hdr["tensors"].values() if isinstance(hdr["tensors"], dict) else hdr["tensors"]):
    k = t.get("code") or t.get("kind") or t.get("storage") if isinstance(t, dict) else None
    kinds[str(k)] = kinds.get(str(k), 0) + 1
out = {"file": str(p), "bytes": p.stat().st_size, "records": len(hdr["tensors"]), "max_rot_in": max(rot) if rot else None,
       "n_rot_in_over_4096": sum(r > 4096 for r in rot), "kinds": kinds, "drafter_meta": hdr["meta"].get("drafter")}
print(json.dumps(out, indent=2, default=str))
assert out["n_rot_in_over_4096"] == 0
PY
    sha256sum "$draft_b"/* | tee drafter-sha256.txt
    ;;
  load)
    { nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv; uname -srm; } > run-environment.txt
    sha256sum "$model/model.fitq" "$exe" "$draft_a"/*.fitq "$draft_b"/*.fitq | tee load-digests.txt
    for arm in a b; do
      d=$draft_a; [[ $arm == b ]] && d=$draft_b
      m0=$(gpumem)
      if start_server load-$arm "$d"; then
        echo "{\"arm\":\"$arm\",\"gpu_mem_used_mib_idle\":\"$m0\",\"gpu_mem_used_mib_loaded\":\"$(gpumem)\"}" > load-$arm-mem.json
        python3 -u gates.py probe --mode dflash2 --out load-$arm-probe.json
        grep -i -E 'draft|fitq|dflash' load-$arm-server.log | head -40 > load-$arm-drafter-lines.txt || true
        stop_server
      else
        echo "LOAD_FAILED $arm"; grep -i -E 'error|panic|unsupported|draft|fitq' load-$arm-server.log | head -60 > load-$arm-error.txt || true
        exit 4
      fi
    done
    cat load-a-mem.json load-b-mem.json; cat load-a-drafter-lines.txt load-b-drafter-lines.txt | grep -i dflash2
    echo LOAD_OK
    ;;
  parity)
    start_server parity-plain off
    python3 -u gates.py parity --mode plain --cap 128 --out parity-plain-128.json
    stop_server
    for arm in a b; do
      d=$draft_a; [[ $arm == b ]] && d=$draft_b
      start_server parity-$arm "$d"
      ITEM162_COLLECT=1 python3 -u gates.py parity --mode dflash2 --cap 128 --out parity-$arm-128.json --reference parity-plain-128.json || echo "PARITY_${arm}_RC=$?"
      stop_server
    done
    python3 parity_summary.py | tee parity-summary.json
    set +e
    python3 fast_gate.py --candidate item162-dflash2-fitq-4p00-t4 --track tensorfold --arch sm_121 --tier 1 \
      --parity-first --quality-mode exact --timeout 120 \
      --parity-cmd-spec0 "python3 parity_ids.py parity-b-128.json parity-plain-128.json c1" \
      --parity-cmd-spec8 "python3 parity_ids.py parity-b-128.json parity-plain-128.json cN" \
      --out fast-gate-pass.json; grc=$?
    set -e
    echo "fast_gate rc=$grc"; cat fast-gate-pass.json
    exit $grc
    ;;
  aba)
    arms=(a1 b1 a2)
    for arm in "${arms[@]}"; do
      d=$draft_a; [[ $arm == b* ]] && d=$draft_b
      label=aba-$arm
      nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,utilization.gpu --format=csv > "$label.gpu.start"
      start_server "$label" "$d"
      curl -fsS http://127.0.0.1:19162/metrics > "$label.metrics0"
      python3 -u speed_receipt.py --base-url http://127.0.0.1:19162/v1 --model qwen4-fitq-5p00 \
        --engine tensorfold-fitq-e8d655b3 --quant fitq-5.00bpw-r4096-mtp --card spark-1-gb10 --drafter dflash2 \
        --profile iterate --calibrate-prompts --cal-cache "$R/cal-cache.json" --clocks stock --out "$R/$label.json" 2>&1 | tee "$label.log" | grep -E '"concurrency"|Saved|rror' || true
      [[ -s $R/$label.json ]] || { echo "speed receipt missing for $label"; exit 8; }
      curl -fsS http://127.0.0.1:19162/metrics > "$label.metrics"
      python3 metrics_dl.py "$label.metrics" | tee "$label.dl.json"
      stop_server
      nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,utilization.gpu --format=csv > "$label.gpu.stop"
    done
    ;;
  *) exit 2 ;;
esac
