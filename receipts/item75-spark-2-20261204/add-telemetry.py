#!/usr/bin/env python3
"""Fold GPU watch telemetry into each guarded arm by its server PID."""
import json
from pathlib import Path
import statistics

path = Path("abba-summary.json")
summary = json.loads(path.read_text())
samples = [json.loads(line) for line in Path("gpu_watch.jsonl").read_text().splitlines()]
for mode, arms in summary["memory"].items():
    for arm, result in arms.items():
        name = f"abba-{mode}-{arm}"
        pid = int(Path(f"{name}-server.pgid").read_text())
        rows = [r for r in samples if any(p["pid"] == pid for p in r["procs"])]
        assert rows, name
        active = [r for r in rows if (r.get("gpu_util_pct") or 0) >= 70]
        result["gpu_watch_samples"] = len(rows)
        result["peak_memavailable_gib"] = max(r["mem_available_mib"] for r in rows) / 1024
        result["peak_swap_used_mib"] = max(r["swap_used_mib"] for r in rows)
        result["peak_temp_c"] = max(r["temp_c"] for r in rows if r.get("temp_c") is not None)
        result["active_power_median_w"] = statistics.median(r["power_w"] for r in active if r.get("power_w") is not None)
path.write_text(json.dumps(summary, indent=2) + "\n")
