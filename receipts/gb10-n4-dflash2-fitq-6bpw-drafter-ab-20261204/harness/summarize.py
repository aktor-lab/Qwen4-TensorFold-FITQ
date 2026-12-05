"""Internal run A/B summary (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai): median aggregate decode tok/s and accept length."""
import json, statistics, sys
mode, arms = sys.argv[1], sys.argv[2:]
out = {}
for arm in arms:
    d = json.load(open(f"{mode}-{arm}.json"))
    summ = json.load(open(f"{mode}-{arm}-server.summary.json"))
    cells = {}
    for c in d["cells"]:
        rows = [r for s in c["samples"] for r in s["rows"]]
        R = sum(r["speculative"]["rounds"] for r in rows); D = sum(r["speculative"]["drafted"] for r in rows); A = sum(r["speculative"]["accepted"] for r in rows)
        cells[f"c{c['concurrency']}"] = {"median_agg_decode_tok_s": round(c["median_agg_decode_tok_s"], 3),
            "samples_tok_s": [round(s["agg_decode_tok_s"], 3) for s in c["samples"]],
            "median_request_ms_per_round": round(c["median_request_ms_per_round"], 3),
            "mean_accepted_per_round": round(A / R, 4), "mean_tokens_per_round": round((A + R) / R, 4), "acceptance_rate": round(A / D, 4)}
    out[arm] = {"cells": cells, "memguard_triggers": summ["memguard_triggers"], "min_memavailable_gib": summ["min_memavailable_gib"]}
print(json.dumps(out, indent=1))
