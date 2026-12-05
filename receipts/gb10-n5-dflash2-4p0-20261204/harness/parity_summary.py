#!/usr/bin/env python3
"""Internal run parity summary (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai): B (self-quantized FITQ 4.00-bpw t4 drafter) vs plain
target and vs A (Morrowmake FITQ 6.00-bpw drafter), same e8d655b3 binary, internal run 5.00-bpw pack, 128 greedy IDs per request."""
import json
from pathlib import Path

plain, a, b = (json.loads(Path(f"parity-{x}-128.json").read_text()) for x in ("plain", "a", "b"))
keys = list(plain["rows"])
assert set(keys) == set(a["rows"]) == set(b["rows"]) and len(keys) == 48


def cmp(x, y):
    bad = [k for k in keys if x["rows"][k]["ids"] != y["rows"][k]["ids"]]
    return {"equal": len(keys) - len(bad), "of": len(keys), "ids": sum(len(x["rows"][k]["ids"]) for k in keys), "mismatched": bad}


def acc(run):
    rows = [r for r in run["rows"].values() if r.get("speculative")]
    R = sum(r["speculative"]["rounds"] for r in rows); A = sum(r["speculative"]["accepted"] for r in rows); D = sum(r["speculative"]["drafted"] for r in rows)
    return {"requests": len(rows), "mean_tokens_per_round": (A + R) / R, "acceptance_rate": A / D,
            "requests_with_rejections": sum(r["speculative"]["accepted"] < r["speculative"]["drafted"] for r in rows)}


out = {"B_vs_plain": cmp(plain, b), "B_vs_A": cmp(a, b), "A_vs_plain": cmp(plain, a),
       "internal_mismatches": {"plain": plain["mismatches"], "a": a["mismatches"], "b": b["mismatches"]},
       "A_accept": acc(a), "B_accept": acc(b)}
out["PASS"] = out["B_vs_plain"]["equal"] == out["B_vs_A"]["equal"] == 48 and not any(out["internal_mismatches"].values())
print(json.dumps(out, indent=2))
