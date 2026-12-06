#!/usr/bin/env python3
"""Internal run pin gate (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai): cost of candidate 0892d1ae vs stock 76055ac6 on sm_120,
same toolchain. ABBA c1 -> s1 -> s2 -> c2 per mode. Decode: pooled median of aggregate continuation tok/s over 2 arms x 6
samples per c, plus c=1 8K TTFT from the same streams. Prefill: median TTFT per arm on a --context 132096 --parallel 1 plain
server. "A-leg spread" = the range of the two stock arms' medians; within_spread = candidate pooled median inside
[min, max] of the stock arms widened by their own gap (|s1 - s2|)."""
import json
from pathlib import Path
from statistics import median
ARMS = ("c1", "s1", "s2", "c2")
out = {"decode": {}, "prefill": {}}
def spread(c, s1, s2):
    lo, hi = min(s1, s2), max(s1, s2); gap = hi - lo
    return {"stock_arm_gap_rel": gap / ((s1 + s2) / 2), "within_spread": lo - gap <= c <= hi + gap}
for m in ("plain", "df2"):
    arms = {a: json.loads(Path(f"cost-{m}-{a}.json").read_text()) for a in ARMS if Path(f"cost-{m}-{a}.json").exists()}
    if len(arms) < 4:
        continue
    for ci, c in enumerate((1, 4, 8)):
        g = {a: [s["agg_decode_tok_s"] for s in arms[a]["cells"][ci]["samples"]] for a in arms}
        cand, stock = median(g["c1"] + g["c2"]), median(g["s1"] + g["s2"])
        am = {a: median(v) for a, v in g.items()}
        row = {"cand_0892d1ae": cand, "stock_76055ac6": stock, "cand_vs_stock": cand / stock - 1, "arm_medians": am,
               **spread(cand, am["s1"], am["s2"]), "c1_vs_c2_drift": am["c2"] / am["c1"] - 1}
        if c == 1:
            tt = {a: [r["first"] - r["start"] for s in arms[a]["cells"][0]["samples"] for r in s["rows"]] for a in arms}
            t = {"cand": median(tt["c1"] + tt["c2"]), "stock": median(tt["s1"] + tt["s2"]),
                 "arm_medians": {a: median(v) for a, v in tt.items()}}
            t["cand_vs_stock"] = t["cand"] / t["stock"] - 1
            t.update(spread(t["cand"], t["arm_medians"]["s1"], t["arm_medians"]["s2"]))
            row["ttft_8k_c1_s"] = t
        row["mismatches_vs_panel_a1"] = {a: len(arms[a]["mismatches_vs_reference"]) for a in arms}
        out["decode"].setdefault(m, {})[c] = row
for n in (8192, 131072):
    t = {}
    for a in ARMS:
        p = Path(f"prefill-{a}.json")
        if p.exists():
            t[a] = [r["ttft_s"] for r in json.loads(p.read_text())["rows"] if r["input_ids"] == n]
    if len(t) == 4:
        cand, stock = median(t["c1"] + t["c2"]), median(t["s1"] + t["s2"])
        am = {a: median(v) for a, v in t.items()}
        out["prefill"][n] = {"ttft_cand_s": cand, "ttft_stock_s": stock, "tok_s_cand": n / cand, "tok_s_stock": n / stock,
                             "cand_vs_stock_ttft": cand / stock - 1, "arm_medians": am, **spread(cand, am["s1"], am["s2"]),
                             "per_arm": t}
print(json.dumps(out, indent=2))
