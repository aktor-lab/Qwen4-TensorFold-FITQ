#!/usr/bin/env python3
"""Internal run: per-cell TTFT and active-span medians for each ABBA arm (A pooled a1+a2, B pooled b1+b2)."""
import json
from pathlib import Path
from statistics import median
import sys

run = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
out = {}
for mode in ("plain", "dflash2"):
    per = {}
    for arm in ("a1", "b1", "b2", "a2"):
        for cell in json.loads((run / f"abba-{mode}-{arm}.json").read_text())["cells"]:
            c = cell["concurrency"]
            d = per.setdefault(c, {"a": {"ttft": [], "span": [], "agg": []}, "b": {"ttft": [], "span": [], "agg": []}})[arm[0]]
            for s in cell["samples"]:
                rows = s["rows"]
                d["ttft"] += [row["first"] - row["start"] for row in rows]
                d["span"].append(max(r["last"] for r in rows) - min(r["first"] for r in rows))
                d["agg"].append(s["agg_decode_tok_s"])
    out[mode] = {c: {arm: {"median_ttft_s": median(v["ttft"]), "median_active_span_s": median(v["span"]),
                           "median_active_span_agg_tok_s": median(v["agg"])} for arm, v in cells.items()}
                 for c, cells in sorted(per.items())}
print(json.dumps(out, indent=2))
