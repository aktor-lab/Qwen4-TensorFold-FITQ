"""Group Nsight qmmf launches in the saved first-to-last common decode windows."""
import collections
import json
from pathlib import Path
import re
import sqlite3
import sys
import time

boot_epoch = time.time() - time.monotonic()
for path in map(Path, sys.argv[1:]):
    conn = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    epoch, = conn.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()
    windows = []
    for cell in json.loads(path.with_name("speed.json").read_text())["cells"]:
        for sample in cell["samples"]:
            streams = sample["streams"]
            begin = max(s["first_token_clock_s"] for s in streams)
            end = min(s["last_token_clock_s"] for s in streams)
            if begin < end:
                windows.append(tuple(round((v + boot_epoch) * 1e9 - epoch) for v in (begin, end)))
    total = 0
    shapes = collections.defaultdict(collections.Counter)
    for begin, end in windows:
        for start, stop, short, name, gx, gy, gz, bx, smem, regs in conn.execute("""
           select k.start, k.end, short.value, name.value, gridX, gridY, gridZ, blockX,
                  dynamicSharedMemory, registersPerThread
           from CUPTI_ACTIVITY_KIND_KERNEL k
           join StringIds short on k.shortName = short.id
           join StringIds name on k.demangledName = name.id
           where k.end > ? and k.start < ?
           """, (begin, end)):
            duration = min(stop, end) - max(start, begin)
            total += duration
            if short != "qmmf_kernel" and not short.startswith("tf_qmmf_bf16_narrow"):
                continue
            if short == "qmmf_kernel":
                params = re.search(r'qmmf_kernel<(.+?)>', name)[1]
                name = tuple(int(v.strip().split(")")[-1]) for v in params.split(","))
            key = name, (gx, gy, gz), bx, smem, regs
            shapes[key]["ns"] += duration
            shapes[key]["count"] += 1
    print(json.dumps({"trace": path.parent.name, "common_windows": len(windows),
                      "window_alignment_realtime_minus_monotonic_s": boot_epoch,
                      "all_kernel_ns": total,
                      "groups": [{"template": name, "grid": grid, "threads": bx,
                                  "dynamic_smem_bytes": smem, "registers_per_thread": regs,
                                  **values}
                                 for (name, grid, bx, smem, regs), values in sorted(
                                     shapes.items(), key=lambda item: -item[1]["ns"])]}))
