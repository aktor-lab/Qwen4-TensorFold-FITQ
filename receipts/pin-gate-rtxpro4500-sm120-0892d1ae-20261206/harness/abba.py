#!/usr/bin/env python3
"""Internal run (DGX Spark #2, FITQ 4.00-bpw target, 400 tok) matched cold ABBA summary (internal run method; Lasse / Maxrio9 and
Niklas Lenz / Nipale-ai). A = plain (--drafter off), B = DFlash2 with the FITQ-6.00 drafter. Paired bootstrap by
workload/repeat; per-workload medians pooled over A1+A2 and B1+B2 (2 arms x 2 reps = 4 samples each)."""
import json
from pathlib import Path
import random
from statistics import median

rng = random.Random(348)  # Internal run route 1 reuses the internal run seed and method
labels = ("a1", "b1", "b2", "a2")
runs = {arm: json.loads(Path(f"abba-{arm}.json").read_text()) for arm in labels}
arms = [runs[arm]["cells"] for arm in labels]
report = {"A": "plain (--drafter off)", "B": "DFlash2, FITQ-6.00bpw drafter 47406efe on the FITQ 4.00 target", "max_tokens": 400, "context_ids": 8192, "cells": {}}
exact = mism = 0
for c, cells in zip((1, 4, 8), zip(*arms)):
    assert all(cell["concurrency"] == c and len(cell["samples"]) == 6 for cell in cells)
    rows = [tuple(s["agg_decode_tok_s"] for s in cell["samples"]) for cell in cells]
    keys = [[(s["workload"], s["rep"]) for s in cell["samples"]] for cell in cells]
    assert all(k == keys[0] for k in keys)
    for cell in cells[1:]:
        for s, r in zip(cell["samples"], cells[0]["samples"]):
            for x, y in zip(s["rows"], r["rows"]):
                if x["ids"] == y["ids"]:
                    exact += 1
                else:
                    mism += 1

    def ratio(idx):
        smp = [[r[i] for i in idx] for r in rows]
        return median(smp[1] + smp[2]) / max(median(smp[0]), median(smp[3]))

    def accept(group):
        rr = [x for cell in group for s in cell["samples"] for x in s["rows"]]
        R = sum(x["speculative"]["rounds"] for x in rr); A = sum(x["speculative"]["accepted"] for x in rr); D = sum(x["speculative"]["drafted"] for x in rr)
        return {"mean_tokens_per_round": (A + R) / R, "mean_accepted_per_round": A / R, "acceptance_rate": A / D}

    per_wl = {}
    for wl in ("code", "prose", "structured"):
        idx = [i for i, k in enumerate(keys[0]) if k[0] == wl]
        a = [rows[j][i] for j in (0, 3) for i in idx]; b = [rows[j][i] for j in (1, 2) for i in idx]
        per_wl[wl] = {"plain": median(a), "dflash2": median(b), "dflash2_vs_plain": median(b) / median(a) - 1,
                      "plain_samples": a, "dflash2_samples": b}
    boot = sorted(ratio(rng.choices(range(6), k=6)) for _ in range(10000))
    report["cells"][c] = {
        "per_workload_median_agg_decode_tok_s": per_wl,
        "arm_median_agg_decode_tok_s": dict(zip(labels, (cell["median_agg_decode_tok_s"] for cell in cells))),
        "A_pooled_median": median(rows[0] + rows[3]), "B_pooled_median": median(rows[1] + rows[2]),
        "B_vs_faster_A": ratio(range(6)), "paired_bootstrap_95pct": (boot[250], boot[9749]),
        "A1_vs_A2_drift": cells[3]["median_agg_decode_tok_s"] / cells[0]["median_agg_decode_tok_s"] - 1,
        "A_median_ms_per_token": median(s["median_request_ms_per_round"] for cell in (cells[0], cells[3]) for s in cell["samples"]),
        "B_median_ms_per_round": median(s["median_request_ms_per_round"] for cell in (cells[1], cells[2]) for s in cell["samples"]),
        "arm_min_max_agg_decode_tok_s": {l: (min(r), max(r)) for l, r in zip(labels, rows)},
        "B_accept": accept((cells[1], cells[2])),
    }
report["exact_id_streams_vs_a1"] = {"equal": exact, "mismatched": mism, "of": exact + mism, "ids": (exact + mism) * 400}
report["mismatches_logged"] = {l: len(runs[l].get("mismatches_vs_reference", [])) for l in labels[1:]}
report["servers"] = {l: json.loads(Path(f"abba-{l}-server.summary.json").read_text()) for l in labels}
report["PARITY_PASS"] = mism == 0
print(json.dumps(report, indent=2))
