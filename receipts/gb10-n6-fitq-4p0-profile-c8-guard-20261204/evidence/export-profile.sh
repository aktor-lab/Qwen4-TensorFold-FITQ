#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ $(hostname -s) == DGX Spark #2 ]]
exec 9>/tmp/gpu.lock
flock -w 2700 9
trace=()
for label in profile_plain_c1 profile_dflash2_c1 profile_plain_c8 profile_dflash2_c8; do
    [[ -s $label.nsys-rep ]] || { echo "Missing $label.nsys-rep" >&2; continue; }
    [[ -s $label.sqlite ]] || nsys export --type sqlite "$label.nsys-rep" > "$label.export.log" 2>&1
    trace+=("$label.sqlite")
done
[[ ${#trace[@]} -gt 0 ]]
python3 profile-summary.py "${trace[@]}" > profile-summary.json
[[ ${#trace[@]} -eq 4 ]]
