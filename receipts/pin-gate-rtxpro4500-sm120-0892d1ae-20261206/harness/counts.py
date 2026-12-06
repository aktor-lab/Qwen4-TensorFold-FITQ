#!/usr/bin/env python3
"""Internal run route 1 harness, reused by the internal run pin gate (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai): strict 400-ID stream counts per concurrency for the panel
(all servers TF_FLASHNEXT_QSA_TC=0). Every stream of B1, B2 (DF2) and A2 (plain) is compared with plain A1 by integer IDs."""
import json
from pathlib import Path
arms = {a: json.loads(Path(f"abba-{a}.json").read_text())["cells"] for a in ("a1", "b1", "b2", "a2")}
out = {"rule": "stream equal iff all 400 integer output IDs equal A1's", "per_c": {}, "splits": []}
tot = {"equal": 0, "of": 0}
for ci, c in enumerate((1, 4, 8)):
    row = {}
    for a, other in (("b1", "a1"), ("b2", "a1"), ("a2", "a1"), ("b2", "b1")):
        eq = n = 0
        for s, r in zip(arms[a][ci]["samples"], arms[other][ci]["samples"]):
            assert (s["workload"], s["rep"]) == (r["workload"], r["rep"]) and arms[a][ci]["concurrency"] == c
            for lane, (x, y) in enumerate(zip(s["rows"], r["rows"])):
                assert len(x["ids"]) == len(y["ids"]) == 400
                n += 1
                if x["ids"] == y["ids"]:
                    eq += 1
                else:
                    i = next(i for i, (p, q) in enumerate(zip(y["ids"], x["ids"])) if p != q)
                    out["splits"].append({"c": c, "arm": f"{a} vs {other}", "workload": s["workload"], "rep": s["rep"], "lane": lane,
                                          "index": i, "ref": y["ids"][i], "cand": x["ids"][i]})
        row[f"{a}_vs_{other}"] = f"{eq}/{n}"
        if other == "a1":
            tot["equal"] += eq; tot["of"] += n
    out["per_c"][c] = row
out["B1+B2+A2_vs_A1"] = f"{tot['equal']}/{tot['of']}"
out["PASS"] = not out["splits"]
print(json.dumps(out, indent=2))
