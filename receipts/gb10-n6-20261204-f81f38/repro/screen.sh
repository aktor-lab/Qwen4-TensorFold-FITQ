#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec 8>/tmp/item111-screen.lock
flock -n 8
for ((i=0;i<60;i++)); do
    if [[ -s evidence/binaries.sha256 ]]; then break; fi
    sleep 5
done
[[ -s evidence/binaries.sha256 ]]
(
    exec 9>/tmp/gpu.lock
    flock -w 180 9
    [[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
    cd src
    taskset -c 12-19 "$HOME/runs/item71-20261204/zig-aarch64-linux-0.17.0/zig" build \
        test-flashnext-fitq-host -j6 --summary all > ../evidence/fitq-host-integration.log 2>&1
) || echo 'FITQ host integration failed. See evidence/fitq-host-integration.log.'
bash run.sh parity
python3 summarize.py evidence parity > evidence/parity-summary.json
bash run.sh profile
python3 summarize.py evidence profile > evidence/profile-summary.json
