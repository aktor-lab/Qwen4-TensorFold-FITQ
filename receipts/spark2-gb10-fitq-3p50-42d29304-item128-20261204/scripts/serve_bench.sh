#!/usr/bin/env bash
# Item #128 serve gate (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai): TensorFold e8d655b38 (sha a7644bd6) on spark-2,
# exact greedy parity plain + DFlash2 (repeat, 6-way concurrent, DFlash2==plain), speed_receipt --profile iterate
# (8K c=1,8 decode; prefill skipped per Owner Directive). Every server under memguard 2.5/4s/1.0 via guarded.sh.
set -uo pipefail
source /home/lasse/runs/item128-20261204/env.sh; cd "$D"
DF=/home/lasse/qwen4-fitq/models/RadixArk--Qwen4-35B-A3B-Dflash2
TF=/home/lasse/qwen4-tf-build/out-fix/native/bin/tensorfold-native
cp -n "$M/tokenizer-compat/tokenizer.json" "$M/tokenizer-compat/chat_template.jinja" "$OUT/" 2>/dev/null || true
{ sha256sum "$TF" /home/lasse/qwen4-tf-build/out/bin/tf-fitq-admit; (cd "$DF" && sha256sum -c SHA256SUMS); } > binaries.sha256 2>&1
rc_all=0
start() { # NAME DRAFTER
  nohup ./guarded.sh "$1" -- ./serve.sh "$2" 16384 8 >/dev/null 2>&1 &
  for i in $(seq 1 200); do
    sleep 3
    [[ -s "$1.pgid" ]] && ! kill -0 "$(cat "$1.pgid")" 2>/dev/null && { echo "$1 DIED"; tail -n 30 "$1.log"; return 1; }
    curl -sf 127.0.0.1:18943/v1/models >/dev/null && { echo "$1 up after $((i*3))s"; return 0; }
  done
  echo "$1 TIMEOUT"; tail -n 30 "$1.log"; return 1
}
stop() {
  p=$(cat "$1.pgid"); kill -TERM -"$p" 2>/dev/null || true
  for i in $(seq 1 60); do kill -0 "$p" 2>/dev/null || break; sleep 1; done
  kill -0 "$p" 2>/dev/null && { kill -KILL -"$p"; echo "$1 KILLED"; }
  sleep 3; cat "$1.summary.json" 2>/dev/null
}
speed() { # LABEL DRAFTER
  python3 -u "$C/bench/speed_receipt.py" --base-url http://127.0.0.1:18943/v1 --model qwen4-fitq-3p5 \
    --engine tensorfold-fitq-a755+e8d655b3 --quant fitq-3.50bpw-42d29304-mtpkeep --card spark-2-gb10 --drafter "$2" \
    --profile iterate --clocks stock --out "speed_$1_8k.json" 2>&1 | tee "speed_$1_8k.log"
}
rm -f srv_plain.pgid srv_dflash2.pgid
if start srv_plain off; then
  python3 -u parity.py --label plain --out parity_plain.json || rc_all=1
  speed plain none || rc_all=1
  stop srv_plain
else rc_all=1; fi
if start srv_dflash2 "$DF"; then
  python3 -u parity.py --label dflash2 --reference parity_plain.json --out parity_dflash2.json || rc_all=1
  speed dflash2 dflash2 || rc_all=1
  stop srv_dflash2
  python3 roundstats.py srv_dflash2.log > dflash2_roundstats.txt 2>&1; cat dflash2_roundstats.txt
else rc_all=1; fi
grep -hE "CUDA sm_121|serving|weights|KV|draft|mtp|MTP" srv_plain.log srv_dflash2.log | head -40 > server_startup.txt
exit $rc_all
