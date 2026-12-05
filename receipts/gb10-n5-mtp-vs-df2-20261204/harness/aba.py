#!/usr/bin/env python3
"""Internal run (DGX Spark #5, 5.00-bpw target, 400 tok) matched A->B->A summary (internal run method; Lasse / Maxrio9 and Niklas Lenz / Nipale-ai).
P = plain (--drafter off), M = native FITQ packed4 MTP (--drafter mtp), D = Morrowmake DFlash2-FITQ-6.00bpw. Order P1 M1 D1 P2.
Candidates are compared with the faster plain bracket arm; paired bootstrap over (workload, rep)."""
import json
from pathlib import Path
import random
from statistics import median

rng = random.Random(170)
labels = [l for l in ("p1", "m1", "d1", "p2") if Path(f"aba-{l}.json").exists()]
arms = {l: json.loads(Path(f"aba-{l}.json").read_text())["cells"] for l in labels}
report = {"P": "plain --drafter off", "M": "native MTP --drafter mtp (pack's 13 exact + 528 packed4 mtp.* tensors)",
          "D": "Morrowmake/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw-Morrowmake@df32b98", "order": labels, "cells": {}}
exact = 0
for ci, c in enumerate((1, 4, 8)):
    cells = {l: arms[l][ci] for l in labels}
    assert all(cell["concurrency"] == c and len(cell["samples"]) == 6 for cell in cells.values())
    rows = {l: [s["agg_decode_tok_s"] for s in cell["samples"]] for l, cell in cells.items()}
    for l in labels[1:]:
        for s, r in zip(cells[l]["samples"], cells["p1"]["samples"]):
            assert (s["workload"], s["rep"]) == (r["workload"], r["rep"])
            for x, y in zip(s["rows"], r["rows"]):
                assert x["ids"] == y["ids"]; exact += 1

    def ratio(cand, idx):
        return median(rows[cand][i] for i in idx) / max(median(rows["p1"][i] for i in idx), median(rows["p2"][i] for i in idx))

    def accept(cell):
        rr = [x for s in cell["samples"] for x in s["rows"]]
        R = sum(x["speculative"]["rounds"] for x in rr); A = sum(x["speculative"]["accepted"] for x in rr); D = sum(x["speculative"]["drafted"] for x in rr)
        return {"mean_tokens_per_round_dl": (A + R) / R, "drafted_per_round": D / R, "acceptance_rate": A / D if D else None}

    def per_workload(l):
        out = {}
        for w in ("code", "prose", "structured"):
            out[w] = median(s["agg_decode_tok_s"] for s in cells[l]["samples"] if s["workload"] == w)
        return out

    entry = {"arm_median_agg_decode_tok_s": {l: cells[l]["median_agg_decode_tok_s"] for l in labels},
             "arm_ms_per_round": {l: cells[l]["median_request_ms_per_round"] for l in labels},
             "arm_per_workload": {l: per_workload(l) for l in labels},
             "arm_min_max": {l: (min(r), max(r)) for l, r in rows.items()},
             "plain_pooled_median": median(rows["p1"] + rows["p2"]),
             "accept": {l: accept(cells[l]) for l in labels if l[0] != "p"}}
    for cand in [l for l in labels if l[0] != "p"]:
        boot = sorted(ratio(cand, rng.choices(range(6), k=6)) for _ in range(10000))
        entry[f"{cand}_vs_faster_plain"] = ratio(cand, range(6))
        entry[f"{cand}_paired_bootstrap_95pct"] = (boot[250], boot[9749])
    if "m1" in labels and "d1" in labels:
        entry["m1_vs_d1"] = median(rows["m1"]) / median(rows["d1"])
    report["cells"][c] = entry
report["exact_id_comparisons_vs_p1"] = exact
report["servers"] = {l: json.loads(Path(f"aba-{l}-server.summary.json").read_text()) for l in labels}
print(json.dumps(report, indent=2))
