#!/usr/bin/env bash
set -euo pipefail
cd ~/runs/run
cell1/clock_state.sh > cell1/clock_state.start.json
cell1/run.sh abba > cell1/abba.out 2>&1
python3 -c 'import json;d=json.load(open("cell1/abba-summary.json"));e=d["exact_id_streams_vs_a1"];print(e,d["PARITY_PASS"]);assert d["PARITY_PASS"] and e["of"]==234' 
cell1/clock_state.sh > cell1/clock_state.end.json
speed/speed.sh > speed/speed.out 2>&1
echo ALL_DONE
