#!/usr/bin/env python3
"""Internal run (DGX Spark #5, 5.00-bpw target, 400 tok) matched ABBA summary (internal run method; Lasse / Maxrio9 and Niklas Lenz / Nipale-ai).
A = BF16 RadixArk DFlash2 drafter, B = Morrowmake FITQ-6.00bpw drafter. Paired bootstrap by workload/repeat."""
import json
from pathlib import Path
import random
from statistics import median

rng = random.Random(150)
labels = ("a1", "b1", "b2", "a2")
arms = [json.loads(Path(f"abba-{arm}.json").read_text())["cells"] for arm in labels]
report = {"A": "RadixArk/Qwen4-35B-A3B-Dflash2 BF16", "B": "Morrowmake/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw-Morrowmake@df32b98", "cells": {}}
exact = 0
for c, cells in zip((1, 4, 8), zip(*arms)):
    assert all(cell["concurrency"] == c and len(cell["samples"]) == 6 for cell in cells)
    rows = [tuple(s["agg_decode_tok_s"] for s in cell["samples"]) for cell in cells]
    keys = [[(s["workload"], s["rep"]) for s in cell["samples"]] for cell in cells]
    assert all(k == keys[0] for k in keys)
    for cell in cells[1:]:
        for s, r in zip(cell["samples"], cells[0]["samples"]):
            for x, y in zip(s["rows"], r["rows"]):
                assert x["ids"] == y["ids"]; exact += 1

    def ratio(idx):
        smp = [[r[i] for i in idx] for r in rows]
        return median(smp[1] + smp[2]) / max(median(smp[0]), median(smp[3]))

    def accept(group):
        rr = [x for cell in group for s in cell["samples"] for x in s["rows"]]
        R = sum(x["speculative"]["rounds"] for x in rr); A = sum(x["speculative"]["accepted"] for x in rr); D = sum(x["speculative"]["drafted"] for x in rr)
        return {"mean_tokens_per_round": (A + R) / R, "mean_accepted_per_round": A / R, "acceptance_rate": A / D}

    boot = sorted(ratio(rng.choices(range(6), k=6)) for _ in range(10000))
    report["cells"][c] = {
        "arm_median_agg_decode_tok_s": dict(zip(labels, (cell["median_agg_decode_tok_s"] for cell in cells))),
        "A_pooled_median": median(rows[0] + rows[3]), "B_pooled_median": median(rows[1] + rows[2]),
        "B_vs_faster_A": ratio(range(6)), "paired_bootstrap_95pct": (boot[250], boot[9749]),
        "A_median_ms_per_round": median(s["median_request_ms_per_round"] for cell in (cells[0], cells[3]) for s in cell["samples"]),
        "B_median_ms_per_round": median(s["median_request_ms_per_round"] for cell in (cells[1], cells[2]) for s in cell["samples"]),
        "arm_min_max_agg_decode_tok_s": {l: (min(r), max(r)) for l, r in zip(labels, rows)},
        "A_accept": accept((cells[0], cells[3])), "B_accept": accept((cells[1], cells[2])),
    }
report["exact_id_comparisons_vs_a1"] = exact
report["servers"] = {l: json.loads(Path(f"abba-{l}-server.summary.json").read_text()) for l in labels}
print(json.dumps(report, indent=2))
