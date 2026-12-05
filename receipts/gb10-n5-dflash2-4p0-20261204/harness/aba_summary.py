#!/usr/bin/env python3
"""Internal run A->B->A summary (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai). A = Morrowmake DFlash2 FITQ 6.00 bpw (t6),
B = self-quantized RadixArk DFlash2 FITQ 4.00 bpw (t4). Delta is B vs the faster of A1/A2 per cell (conservative for B)."""
import json
from pathlib import Path

S = Path(__file__).resolve().parent.parent / "speed"
arms = {a: json.loads((S / f"aba-{a}.json").read_text()) for a in ("a1", "b1", "a2")}
dl = {a: json.loads((S / f"aba-{a}.dl.json").read_text()) for a in arms}
mem = {a: json.loads((S / f"aba-{a}-server.summary.json").read_text()) for a in arms}
cells = []
for i, c in enumerate(arms["a1"]["cells"]):
    v = {a: arms[a]["cells"][i]["median_agg_decode_tok_s"] for a in arms}
    assert all(arms[a]["cells"][i]["workload"] == c["workload"] and arms[a]["cells"][i]["concurrency"] == c["concurrency"] for a in arms)
    best_a = max(v["a1"], v["a2"])
    cells.append({"workload": c["workload"], "concurrency": c["concurrency"], **{f"{a}_tok_s": v[a] for a in arms},
                  "a_bracket_spread_pct": round(100 * abs(v["a1"] - v["a2"]) / best_a, 3),
                  "b_vs_faster_a_pct": round(100 * (v["b1"] / best_a - 1), 2)})
out = {"profile": arms["a1"]["profile"], "sweep": arms["a1"]["sweep"], "cells": cells,
       "dl_tokens_per_round": {a: round(dl[a]["dl_tokens_per_round"], 4) for a in arms},
       "accept_rate": {a: round(dl[a]["accept_rate"], 4) for a in arms},
       "servers": mem}
print(json.dumps(out, indent=2))
