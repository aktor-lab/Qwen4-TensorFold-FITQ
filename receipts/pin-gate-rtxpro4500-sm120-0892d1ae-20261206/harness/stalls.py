#!/usr/bin/env python3
"""Internal run pin gate (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai): stalled samples, internal run ask 2 rule. A sample is
stalled if its aggregate decode tok/s is below 85% of the median of the same prompt set (mode, c, workload, rep) over all
8 arms of that mode: panel (candidate A1+A2 plain or B1+B2 DF2), cost ABBA (c1, s1, s2, c2) and the warm-cache pair (c, s).
Each sample is aligned by wall clock to its memlog window (1 s samples): swap-in/out and block-in sums over the decode
window, peak si/so/bi, swpd, min MemFree and MemAvailable."""
import json
from pathlib import Path
from statistics import median
ARMS = {"plain": {"panel-a1": "abba-a1", "panel-a2": "abba-a2", "c1": "cost-plain-c1", "s1": "cost-plain-s1",
                  "s2": "cost-plain-s2", "c2": "cost-plain-c2", "warm-c": "warm-plain-c", "warm-s": "warm-plain-s"},
        "df2": {"panel-b1": "abba-b1", "panel-b2": "abba-b2", "c1": "cost-df2-c1", "s1": "cost-df2-s1",
                "s2": "cost-df2-s2", "c2": "cost-df2-c2", "warm-c": "warm-df2-c", "warm-s": "warm-df2-s"}}
def engine(arm): return "stock 76055ac6" if arm.startswith("s") or arm == "warm-s" else "candidate 0892d1ae"
def window(ml, a, b):
    w = [r for r in ml if a - 0.5 <= r["t"] <= b + 1.0]
    if not w: return None
    return {"n": len(w), "si_kib": sum(r["si"] for r in w), "so_kib": sum(r["so"] for r in w), "bi_kib": sum(r["bi"] for r in w),
            "max_si": max(r["si"] for r in w), "max_so": max(r["so"] for r in w), "max_bi": max(r["bi"] for r in w),
            "swpd_gib": round(max(r["swpd_kib"] for r in w) / 2**20, 2), "min_free_gib": round(min(r["free_kib"] for r in w) / 2**20, 2),
            "min_avail_gib": round(min(r["avail_kib"] for r in w) / 2**20, 2)}
out = {"rule": "stalled iff agg_decode_tok_s < 0.85 x median of the same prompt set over the mode's arms", "modes": {}}
for mode, arms in ARMS.items():
    data = {}
    for arm, f in arms.items():
        if Path(f + ".json").exists():
            ml = [json.loads(l) for l in open(f + ".memlog.jsonl")] if Path(f + ".memlog.jsonl").exists() else []
            data[arm] = (json.loads(Path(f + ".json").read_text())["cells"], ml)
    if not data: continue
    per_arm = {a: {"engine": engine(a), "samples": 0, "stalls": 0} for a in data}
    stalls, allwin = [], {"stalled": [], "normal": []}
    for ci, c in enumerate((1, 4, 8)):
        keys = [(s["workload"], s["rep"]) for s in next(iter(data.values()))[0][ci]["samples"]]
        for k, key in enumerate(keys):
            vals = {a: d[0][ci]["samples"][k]["agg_decode_tok_s"] for a, d in data.items()}
            med = median(vals.values())
            for a, v in vals.items():
                s = data[a][0][ci]["samples"][k]
                assert (s["workload"], s["rep"]) == key
                win = window(data[a][1], *s["wall_decode_window"]) if "wall_decode_window" in s else None
                per_arm[a]["samples"] += 1
                bad = v < 0.85 * med
                if win: allwin["stalled" if bad else "normal"].append(win)
                if bad:
                    per_arm[a]["stalls"] += 1
                    stalls.append({"arm": a, "engine": engine(a), "c": c, "workload": key[0], "rep": key[1], "tok_s": round(v, 1),
                                   "median_of_arms": round(med, 1), "n_arms": len(vals), "window": win})
    def agg(ws):
        if not ws: return None
        return {"n": len(ws), "with_si": sum(w["si_kib"] > 0 for w in ws), "with_so": sum(w["so_kib"] > 0 for w in ws),
                "median_bi_kib": median(w["bi_kib"] for w in ws), "min_avail_gib": min(w["min_avail_gib"] for w in ws)}
    out["modes"][mode] = {"arms_present": list(data), "per_arm": per_arm, "stalls": stalls,
                          "windows_stalled": agg(allwin["stalled"]), "windows_normal": agg(allwin["normal"])}
out["stalls_by_engine"] = {e: sum(1 for m in out["modes"].values() for s in m["stalls"] if s["engine"] == e)
                           for e in ("candidate 0892d1ae", "stock 76055ac6")}
out["samples_by_engine"] = {e: sum(v["samples"] for m in out["modes"].values() for v in m["per_arm"].values() if v["engine"] == e)
                            for e in ("candidate 0892d1ae", "stock 76055ac6")}
print(json.dumps(out, indent=1))
