#!/usr/bin/env python3
"""Internal run parity summary (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai): native MTP (m) and Morrowmake DFlash2-FITQ-6.00bpw (d)
vs the plain target, all served by TensorFold e8d655b38 on the internal run 5.00-bpw pack, 128 greedy IDs per request."""
import json
from pathlib import Path

plain, m, d = (json.loads(Path(f"parity-{x}-128.json").read_text()) for x in ("plain", "m", "d"))
keys = list(plain["rows"])
assert len(keys) == 48


def cmp(x, y):
    bad = [k for k in keys if k not in y["rows"] or x["rows"][k]["ids"] != y["rows"][k]["ids"]]
    return {"equal": len(keys) - len(bad), "of": len(keys), "ids": sum(len(x["rows"][k]["ids"]) for k in keys), "mismatched": bad}


def acc(run):
    rows = [r for r in run["rows"].values() if r.get("speculative")]
    R = sum(r["speculative"]["rounds"] for r in rows); A = sum(r["speculative"]["accepted"] for r in rows); D = sum(r["speculative"]["drafted"] for r in rows)
    return {"requests": len(rows), "mean_tokens_per_round": (A + R) / R, "acceptance_rate": A / D if D else None,
            "drafted_per_round": D / R, "requests_with_rejections": sum(r["speculative"]["accepted"] < r["speculative"]["drafted"] for r in rows)}


out = {"MTP_vs_plain": cmp(plain, m), "DF2_vs_plain": cmp(plain, d), "MTP_vs_DF2": cmp(m, d),
       "internal_mismatches": {"plain": plain["mismatches"], "m": m["mismatches"], "d": d["mismatches"]},
       "MTP_accept": acc(m), "DF2_accept": acc(d)}
out["MTP_PASS"] = out["MTP_vs_plain"]["equal"] == 48 and not plain["mismatches"] and not m["mismatches"]
out["DF2_PASS"] = out["DF2_vs_plain"]["equal"] == 48 and not plain["mismatches"] and not d["mismatches"]
print(json.dumps(out, indent=2))
