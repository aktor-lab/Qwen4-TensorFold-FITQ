#!/usr/bin/env python3
"""Internal run pin gate (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai): 1 s host memory log with epoch timestamps, so each
gates.py sample (wall_start / wall_decode_window) aligns to its swap and RAM window. Per line (JSONL): t (epoch s),
si / so (KiB/s swapped in / out, vmstat units), bi (KiB/s read from block devices, vmstat units), swpd_kib, free_kib,
avail_kib, cached_kib.  memlog.py OUT.jsonl   (runs until killed)"""
import json, sys, time
def vm():
    d = {}
    for line in open("/proc/vmstat"):
        k, v = line.split(); d[k] = int(v)
    return d
def mi():
    d = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":"); d[k] = int(v.split()[0])
    return d
out = open(sys.argv[1], "a", buffering=1)
pv, pt = vm(), time.time()
while True:
    time.sleep(1.0)
    v, t, m = vm(), time.time(), mi()
    dt = t - pt
    page_kib = 4
    out.write(json.dumps({"t": round(t, 3),
        "si": round((v["pswpin"] - pv["pswpin"]) * page_kib / dt), "so": round((v["pswpout"] - pv["pswpout"]) * page_kib / dt),
        "bi": round((v["pgpgin"] - pv["pgpgin"]) / dt), "swpd_kib": m["SwapTotal"] - m["SwapFree"],
        "free_kib": m["MemFree"], "avail_kib": m["MemAvailable"], "cached_kib": m["Cached"]}) + "\n")
    pv, pt = v, t
