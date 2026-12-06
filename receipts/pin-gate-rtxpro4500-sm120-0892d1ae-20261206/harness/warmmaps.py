#!/usr/bin/env python3
"""Internal run pin gate (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai): warm the page cache for a running server. Reads every
file-backed range the server process maps (pack, drafter, n-gram/PLE tables; shared libraries skipped), so later faults on
those pages are minor faults instead of block reads. Read-only; changes no setting. Skips (and says so) if the ranges do
not fit in MemAvailable minus 3 GiB.  warmmaps.py PID OUT.json"""
import json, os, sys, time
pid, out = int(sys.argv[1]), sys.argv[2]
ranges = {}
for line in open(f"/proc/{pid}/maps"):
    f = line.split()
    if len(f) < 6 or not f[5].startswith("/") or ".so" in f[5] or f[5].startswith(("/dev/", "/usr/", "/memfd")):
        continue
    a, b = (int(x, 16) for x in f[0].split("-"))
    ranges.setdefault(f[5], []).append((int(f[2], 16), int(f[2], 16) + b - a))
merged = {}
for path, rs in ranges.items():
    rs.sort(); m = []
    for s, e in rs:
        if m and s <= m[-1][1]: m[-1][1] = max(m[-1][1], e)
        else: m.append([s, e])
    merged[path] = m
total = sum(e - s for m in merged.values() for s, e in m)
avail = int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) * 1024
res = {"pid": pid, "files": {p: sum(e - s for s, e in m) for p, m in merged.items()}, "total_bytes": total,
       "mem_available_bytes_before": avail}
if total > avail - (3 << 30):
    res["warmed"] = False; res["reason"] = "mapped file ranges larger than MemAvailable - 3 GiB"
else:
    t0 = time.time()
    for p, m in merged.items():
        fd = os.open(p, os.O_RDONLY)
        try:
            for s, e in m:
                off = s
                while off < e:
                    n = len(os.pread(fd, min(64 << 20, e - off), off))
                    if n == 0: break
                    off += n
        finally:
            os.close(fd)
    res["warmed"] = True; res["read_s"] = round(time.time() - t0, 1)
res["mem_available_bytes_after"] = int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) * 1024
json.dump(res, open(out, "w"), indent=1); print(json.dumps(res))
