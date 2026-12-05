#!/usr/bin/env bash
# Item 170 job B: exact parity panel -> fast_gate (exact, parity-first) per candidate -> matched P1 M1 D1 P2 speed (passing arms only).
set -uo pipefail
D=/home/lasse/runs/20261204-item170-mtp-vs-df2/harness; cd "$D"
./run.sh parity || { echo PARITY_JOB_FAILED; exit 5; }
arms="p1"
for c in m d; do
  python3 fast_gate.py --candidate "item170-$c" --track tensorfold --arch sm_121 --tier 1 --quality-mode exact --parity-first --timeout 60 \
    --parity-cmd-spec0 "python3 parity_ids.py parity-$c-128.json parity-plain-128.json c1" \
    --parity-cmd-spec8 "python3 parity_ids.py parity-$c-128.json parity-plain-128.json c8" --out "fast-gate-$c.json" > "fast-gate-$c.stdout" 2>&1
  st=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["status"])' "fast-gate-$c.json")
  echo "FAST_GATE_$c=$st"
  [[ $st == PASS ]] && arms="$arms ${c}1"
done
arms="$arms p2"; echo "ARMS=$arms"
ARMS="$arms" ./run.sh aba
