#!/usr/bin/env python3
"""Internal run: drafter ABBA (A=BF16 RadixArk, B=FITQ 6.00-bpw Morrowmake) summary.

Per concurrency cell: active-span aggregate decode, summed per-stream decode, TTFT,
pooled accept length, and a paired bootstrap (workload x rep) on the B / faster-A ratio.
"""
import json
from pathlib import Path
import random
from statistics import median

rng = random.Random(137)
ARMS = ("a1", "b1", "b2", "a2")
arms = {a: json.loads(Path(f"abba-dflash2-{a}.json").read_text())["cells"] for a in ARMS}


def sample_metrics(s):
    rows = s["rows"]
    spec = [r["speculative"] for r in rows]
    return {
        "active": s["agg_decode_tok_s"],
        "summed": sum(127 / (r["last"] - r["first"]) for r in rows),
        "ttft": [r["first"] - r["start"] for r in rows],
        "rounds": sum(x["rounds"] for x in spec),
        "drafted": sum(x["drafted"] for x in spec),
        "accepted": sum(x["accepted"] for x in spec),
        "tokens": sum(len(r["ids"]) for r in rows),
    }


report = {}
for ci, c in enumerate((1, 4, 8)):
    cells = [arms[a][ci] for a in ARMS]
    assert all(cell["concurrency"] == c and len(cell["samples"]) == 6 for cell in cells)
    keys = [[(s["workload"], s["rep"]) for s in cell["samples"]] for cell in cells]
    assert all(k == keys[0] for k in keys)
    m = [[sample_metrics(s) for s in cell["samples"]] for cell in cells]
    out = {"per_arm": {}}
    for name, idx in (("A", (0, 3)), ("B", (1, 2))):
        ss = [x for i in idx for x in m[i]]
        rounds, drafted, accepted, tokens = (sum(x[k] for x in ss) for k in ("rounds", "drafted", "accepted", "tokens"))
        out["per_arm"][name] = {
            "median_active_span_tok_s": median(x["active"] for x in ss),
            "median_summed_decode_tok_s": median(x["summed"] for x in ss),
            "median_ttft_s": median(t for x in ss for t in x["ttft"]),
            "mean_accept_length_tokens_per_round": tokens / rounds,
            "accepted_drafts_per_round": accepted / rounds,
            "draft_acceptance_rate": accepted / drafted,
            "rounds": rounds, "drafted": drafted, "accepted": accepted,
        }
    out["arm_median_active_span_tok_s"] = [cell["median_agg_decode_tok_s"] for cell in cells]
    for metric in ("active", "summed"):
        vals = [[x[metric] for x in arm] for arm in m]

        def ratio(ix):
            s = [[v[i] for i in ix] for v in vals]
            return median(s[1] + s[2]) / max(median(s[0]), median(s[3]))

        boot = sorted(ratio(rng.choices(range(6), k=6)) for _ in range(10000))
        out[f"{metric}_B_vs_faster_A"] = ratio(range(6))
        out[f"{metric}_paired_bootstrap_95pct"] = (boot[250], boot[9749])
    report[c] = out
print(json.dumps(report, indent=2))
