#!/usr/bin/env python3
"""Summarize nv32 chain launches in a TensorFold Nsight Systems SQLite export."""
import argparse
import json
import sqlite3
import statistics
from collections import defaultdict

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("export")
args = parser.parse_args()
db = sqlite3.connect(f"file:{args.export}?mode=ro", uri=True)
groups = defaultdict(list)
rows = db.execute("""
    SELECT gridZ, registersPerThread, staticSharedMemory, dynamicSharedMemory,
           localMemoryPerThread, (k.end-k.start)/1000.0
       FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
       WHERE s.value = 'fn_gdn_lanes_chain'
           AND gridX=32 AND gridY=8 AND blockX=128
""")
for lanes, registers, static, dynamic, local, elapsed in rows:
    groups[lanes, registers, static, dynamic, local].append(elapsed)
report = {}
for (lanes, registers, static, dynamic, local), elapsed in sorted(groups.items()):
    median_us = statistics.median(elapsed)
    state_io_bytes = lanes * 32 * 128 * 128 * 4 * 2
    report[lanes] = {
        "launches": len(elapsed),
        "mean_us": statistics.mean(elapsed),
        "median_us": median_us,
        "duration_p10_us": statistics.quantiles(elapsed, n=10)[0],
        "duration_p90_us": statistics.quantiles(elapsed, n=10)[8],
        "state_read_plus_write_bytes_if_in_place": state_io_bytes,
        "logical_state_GBps_at_median": state_io_bytes / (median_us * 1000),
        "registers_per_thread": registers,
        "static_shared_bytes_reported_by_nsys": static,
        "dynamic_shared_bytes_reported_by_nsys": dynamic,
        "local_bytes_per_thread": local,
    }
if all(k in report for k in range(4, 9)):
    slope, _ = statistics.linear_regression(range(4, 9), [report[k]["median_us"] for k in range(4, 9)])
    marginal = {"median_us_added_per_lane": slope, "logical_state_GBps": 4 * 1024**2 / (slope * 1000)}
else:
    marginal = None
print(json.dumps({"per_lane_count": report, "linear_fit_lanes_4_to_8": marginal}, indent=2))
