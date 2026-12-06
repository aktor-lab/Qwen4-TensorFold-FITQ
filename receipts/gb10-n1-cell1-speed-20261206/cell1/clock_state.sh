#!/usr/bin/env bash
python3 - <<'PY'
import json,subprocess
def sh(c): return subprocess.run(c,shell=True,capture_output=True,text=True).stdout.strip()
u=[]
for n in ("gpu-clock-2200.service","gpu-clock-cap.service"):
    u.append({"name":n,"enabled":sh(f"systemctl is-enabled {n} 2>&1"),"active":sh(f"systemctl is-active {n} 2>&1")})
q=sh("nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,clocks.applications.graphics,clocks.default_applications.graphics,power.limit,power.default_limit --format=csv").splitlines()
print(json.dumps({"lock_units":u,"nvidia_smi":q,"nvidia_smi_clock_q":sh("nvidia-smi -q -d CLOCK | grep -i -E 'Applications|Max Clocks|Locked'"),"stock":False if any(x["active"]=="active" for x in u) else None}))
PY
