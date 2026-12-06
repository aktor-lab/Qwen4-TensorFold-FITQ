#!/usr/bin/env bash
set -euo pipefail
cd ~/runs/run
speed/speed.sh > speed/speed2.out 2>&1
cell1/clock_state.sh > cell1/clock_state.end.json
echo SPEED_DONE
