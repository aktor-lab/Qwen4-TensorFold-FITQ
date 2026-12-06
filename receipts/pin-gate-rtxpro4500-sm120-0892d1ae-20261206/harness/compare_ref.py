#!/usr/bin/env python3
"""Internal run pin gate (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai): N/M identical integer output IDs between two
refprompts.py runs.  compare_ref.py CAND.json STOCK.json"""
import json, sys
a, b = (json.load(open(p))["rows"] for p in sys.argv[1:3])
out = {"cand": sys.argv[1], "stock": sys.argv[2], "rows": {}}
for grp in ("tc/", "av/"):
    keys = [k for k in b if k.startswith(grp)]
    eq = 0
    for k in keys:
        x, y = a[k]["ids"], b[k]["ids"]
        same = x == y
        eq += same
        d = None if same else next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
        out["rows"][k] = {"equal": same, "first_diff": d}
    out[grp.rstrip("/")] = f"{eq}/{len(keys)}"
out["all"] = f"{sum(r['equal'] for r in out['rows'].values())}/{len(out['rows'])}"
print(json.dumps(out, indent=1))
