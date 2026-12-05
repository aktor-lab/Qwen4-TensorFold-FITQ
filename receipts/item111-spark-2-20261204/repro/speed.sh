#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec 8>/tmp/item111-speed.lock
flock -n 8
for ((i=0;i<240;i++)); do
    if [[ -s evidence/profile-summary.json ]]; then break; fi
    sleep 5
done
[[ -s evidence/profile-summary.json ]]
python3 audit.py evidence > evidence/screen-audit.json
bash run.sh speed
python3 summarize.py evidence speed > evidence/speed-summary.json
python3 audit.py evidence > evidence/arm-audit.json
