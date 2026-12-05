"""Measure lean expert device time per routed row in the common decode window."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sqlite3
import sys

TILE = 16
TOPK = 8
SLOTS = TOPK + 1
EXPERTS_WITH_SKIP = 257
UNITS = {"tf_fitq_moe_gu10_l3": 8, "tf_fitq_moe_dn10_l3": 16}


def summarize(path, requests):
    trace = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    (trace_epoch,) = trace.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()
    totals = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    for batch in requests:
        offset = round(batch["start_epoch"] * 1e9) - trace_epoch
        convert = lambda t: offset + round((t - batch["start_monotonic"]) * 1e9)
        begin = max(convert(row["t_first_tok"]) for row in batch["requests"])
        end = min(convert(row["t_end"]) for row in batch["requests"])
        assert 0 < begin < end
        launches = trace.execute("""
            select s.value, k.gridX, k.blockX, k.dynamicSharedMemory, count(*), sum(k.end - k.start)
            from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName=s.id
            where k.start >= ? and k.end <= ? and s.value in (?, ?)
            group by 1,2,3,4
        """, (begin, end, *UNITS))
        for name, grid, block, dynamic_smem, calls, duration_ns in launches:
            assert block == 128 and dynamic_smem == 16384
            captured = [r for r in range(1, 29) if
                        UNITS[name] * (r * SLOTS + r * SLOTS // TILE) == grid]
            if not captured:
                # After the expert count saturates, multiple row counts can give the same grid.
                print(f"{path.name}: excluded {calls} {name} launches at grid {grid} outside capture range",
                      file=sys.stderr)
                continue
            rows, = captured
            total = totals[name][rows]
            total[0] += calls
            total[1] += calls * rows * TOPK
            total[2] += duration_ns
    return {name: {rows: dict(grid_x=UNITS[name] * (min(rows * SLOTS, EXPERTS_WITH_SKIP) + rows * SLOTS // TILE),
                             calls=calls, routed_rows=routed_rows, total_ns=duration_ns,
                             ns_per_routed_row=duration_ns / routed_rows)
                   for rows, (calls, routed_rows, duration_ns) in sorted(shapes.items())}
            for name, shapes in sorted(totals.items())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("requests", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.trace, map(json.loads, args.requests.read_text().splitlines())), indent=2))
