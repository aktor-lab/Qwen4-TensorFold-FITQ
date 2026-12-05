"""Join per-key graph actions to steady decode CUDA API calls in the Nsight clock."""
from bisect import bisect_left
from collections import defaultdict
import json
from pathlib import Path
import re
import sqlite3
import sys

LOG = re.compile(r"item99 graph start=(\d+) t=(\d+) kind=(\w+) op=(\w+) rows=(\d+) captured=(\d+) updated=(\d+) replayed=(\d+) eager=(\d+) mended=(\d+) off=(\d+)")
COUNT_FIELDS = ("captured", "updated", "replayed", "eager", "mended", "off", "launch_calls")

def analyse(path):
    with sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True) as db:
        start_ns = db.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()[0]
        tables = {row[0] for row in db.execute("select name from sqlite_master where type = 'table'")}
        calls = sorted(start for table in sorted(tables & {"CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"})
                       for (start,) in db.execute(f"select a.start from {table} a join StringIds s on a.nameId=s.id "
                                                 "where s.value in ('cuLaunchKernel', 'cuLaunchKernelEx')"))
    batch, = map(json.loads, path.with_suffix(".speed.raw.jsonl").read_text().splitlines())
    def in_trace(t):
        return round(batch["start_epoch"] * 1e9) - start_ns + round((t - batch["start_monotonic"]) * 1e9)
    begin = max(in_trace(row["t_first_tok"]) for row in batch["requests"])
    end = min(in_trace(row["t_end"]) for row in batch["requests"])
    events = []
    stats = defaultdict(lambda: {"passes": 0, **dict.fromkeys(COUNT_FIELDS, 0)})
    log = path.with_suffix(".server.log").read_text()
    for t0, t1, kind, op, rows, *counts in LOG.findall(log):
        lo, hi = int(t0) - start_ns, int(t1) - start_ns
        if hi <= begin or lo >= end:
            continue
        counts = tuple(map(int, counts)) + (bisect_left(calls, min(hi, end)) - bisect_left(calls, max(lo, begin)),)
        event = {"start_ns": lo, "end_ns": hi, "kind": kind, "action": op, "key_rows": int(rows),
                 **dict(zip(COUNT_FIELDS, counts))}
        events.append(event)
        stats[kind]["passes"] += 1
        for k, v in zip(COUNT_FIELDS, counts):
            stats[kind][k] += v
    assert stats["shared"]["passes"] > 0, path
    return {"decode_all_streams_ns": end - begin,
            "total_launch_calls": bisect_left(calls, end) - bisect_left(calls, begin),
            "by_key": stats, "events": events}

print(json.dumps({path.stem: analyse(path) for path in map(Path, sys.argv[1:])}, indent=2))
