#!/usr/bin/env bash
# Item 160 (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai): self-quantize RadixArk DFlash2 BF16 drafter to
# FITQ t6 (6.00 bpw, rot_in<=4096); A=BF16 drafter vs B=self-quant t6 drafter on the 4.00-bpw r4096 target,
# one binary (TensorFold dd2cfe0a, b7919e54). Harness = Item 124/137 unchanged.
set -euo pipefail
cd "$(dirname "$0")"
model=/home/lasse/qwen4-fitq/out/Qwen4-35B-A3B-fitq-4p0-r4096
draft_a=/home/lasse/qwen4-fitq/models/RadixArk--Qwen4-35B-A3B-Dflash2
draft_b=/home/lasse/qwen4-fitq/out/Qwen4-35B-A3B-DFlash2-fitq-6p0-self
exe=./tensorfold-native
server_label=
[[ $(hostname -s) == spark-edf7 ]]
exec 9>/tmp/gpu.lock
flock -w 180 9
server_wrapper=
stop_server() {
  if [[ -z $server_wrapper ]]; then return; fi
  if read -r pid < "$server_label.pgid" && kill -0 "$pid" 2>/dev/null; then
    kill -TERM -- "-$pid"
  fi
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
  env TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=12 TF_FLASHNEXT_PLE_HOLD=anon ./guarded.sh "$server_label" -- "$exe" serve "$model" --host 127.0.0.1 --port 19099 \
    --name qwen4-fitq-4p0 --backend cuda --no-update-check --drafter "$drafter" --context 16384 \
    --parallel 8 --no-thinking --prompt-cache-gib 0 > "$server_label.outer" 2>&1 &
  server_wrapper=$!
  for ((i=0;i<180;i++)); do
    if curl -fsS http://127.0.0.1:19099/v1/models > /dev/null 2>&1; then return; fi
    if ! kill -0 "$server_wrapper" 2>/dev/null; then tail -30 "$server_label.log" >&2; return 1; fi
    sleep 1
  done
  tail -30 "$server_label.log" >&2
  return 1
}
drafter_for() { [[ $1 == a* ]] && echo "$draft_a" || echo "$draft_b"; }

case "$1" in
  quant)
    export PATH="/usr/local/cuda/bin:$PATH" CUDA_HOME=/usr/local/cuda
    export PYTHONPATH="/home/lasse/qwen4-fitq:/home/lasse/qwen4-fitq/fitq"
    export FITQ_CODE_PATHS="qwen4=quant.fitq.qwen4_family:Qwen4Arch" FITQ_FAMILY_MODULES="quant.fitq.qwen4_family"
    export FITQ_EXTRA_MODEL_DIRS="/home/lasse/qwen4-fitq/quant/fitq/models"
    py=python3
    ( cd /home/lasse/qwen4-fitq/fitq && git rev-parse HEAD && git status --short && git diff | sha256sum ) > quant-fitq-source.txt
    (cd "$draft_a" && sha256sum -c SHA256SUMS) | tee quant-source-check.txt
    [[ ! -e $draft_b ]]
    ./guarded.sh quant -- "$py" -u -m fitq drafter --model "$draft_a" --target "$model" --out "$draft_b" \
      --linear t6 --rot-in-max 4096 --device cuda
    "$py" -m fitq verify --json "$draft_b" | tee quant-verify.json
    ls -la "$draft_b" > quant-out-ls.txt
    sha256sum "$draft_b"/* | tee quant-digests.txt
    ;;
  stage)
    # TensorFold reads the drafter architecture from <drafter dir>/config.json (byte-identical to the
    # source drafter config, as in the upstream Morrowmake folder); fitq drafter writes only the .fitq.
    cp "$draft_a/config.json" "$draft_b/config.json"
    sha256sum "$draft_a/config.json" "$draft_b/config.json" | tee stage-config.txt
    PYTHONPATH=/home/lasse/qwen4-fitq:/home/lasse/qwen4-fitq/fitq python3 -m fitq verify --json "$draft_b" > quant-verify-staged.json
    python3 -c 'import json; d=json.load(open("quant-verify-staged.json")); assert d["ok"] and not d["errors"], d'
    ;;
  load)
    sha256sum "$exe" "$model/model.fitq" "$draft_b"/*.fitq "$draft_a"/model.safetensors oracle-plain-128.json | tee load-digests.txt
    if start_server load-b "$draft_b"; then
      python3 -u gates.py probe --mode dflash2 --out load-b-probe.json
      grep -i -E 'draft|fitq|dflash|pair' load-b-server.log | head -40 > load-b-drafter-lines.txt || true
      stop_server
    else
      echo LOAD_FAILED; grep -i -E 'error|panic|unsupported|draft|fitq|pair' load-b-server.log | head -60 > load-b-error.txt || true
      exit 4
    fi
    ;;
  parity)
    for arm in b a; do
      start_server "parity-$arm" "$(drafter_for $arm)"
      python3 -u gates.py parity --mode dflash2 --cap 128 --out "parity-$arm-128.json" --reference oracle-plain-128.json
      stop_server
    done
    ;;
  abba)
    python3 -c 'import json; assert all((d := json.load(open(f"parity-{a}-128.json")))["requests"] == 48 and not d["mismatches"] for a in "ab")'
    for arm in a1 b1 b2 a2; do
      label=abba-dflash2-$arm
      nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,utilization.gpu --format=csv > "$label.gpu.start"
      start_server "$label" "$(drafter_for $arm)"
      ref=()
      [[ $arm != a1 ]] && ref=(--reference abba-dflash2-a1.json)
      python3 -u gates.py speed --mode dflash2 --answer-room 0 --prompt-cache 0 --calibrate-prompts --out "$label.json" "${ref[@]}"
      curl -fsS http://127.0.0.1:19099/metrics > "$label.metrics"
      stop_server
      nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,utilization.gpu --format=csv > "$label.gpu.stop"
    done
    python3 summarize137.py > abba-summary.json
    ;;
  *) exit 2 ;;
esac
