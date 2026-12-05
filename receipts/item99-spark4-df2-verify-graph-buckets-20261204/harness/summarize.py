#!/usr/bin/env python3
"""Summarize matched ABBA medians and a paired bootstrap by workload/repeat."""
import json
from pathlib import Path
import random
from statistics import median

rng = random.Random(74)
report = {}
for mode in ("plain", "dflash2"):
    arms = [json.loads(Path(f"abba-{mode}-{arm}.json").read_text())["cells"] for arm in ("a1", "b1", "b2", "a2")]
    report[mode] = {}
    for c, (a1, b1, b2, a2) in zip((1, 4, 8), zip(*arms)):
        cells = (a1, b1, b2, a2)
        assert all(cell["concurrency"] == c and len(cell["samples"]) == 6 for cell in cells)
        rows = [tuple(s["agg_decode_tok_s"] for s in cell["samples"]) for cell in cells]
        row_keys = [[(s["workload"], s["rep"]) for s in cell["samples"]] for cell in cells]
        assert all(keys == row_keys[0] for keys in row_keys)

        def ratio(indices):
            samples = [[r[i] for i in indices] for r in rows]
            return median(samples[1] + samples[2]) / max(median(samples[0]), median(samples[3]))

        boot = sorted(ratio(rng.choices(range(6), k=6)) for _ in range(10000))
        report[mode][c] = {
            "arm_median_agg_decode_tok_s": [cell["median_agg_decode_tok_s"] for cell in cells],
            "baseline_median_agg_decode_tok_s": median(rows[0] + rows[3]),
            "candidate_median_agg_decode_tok_s": median(rows[1] + rows[2]),
            "relative_to_faster_control": ratio(range(6)),
            "paired_bootstrap_95pct": (boot[250], boot[9749]),
            "baseline_median_ms_per_round": median([s["median_request_ms_per_round"] for cell in (a1, a2) for s in cell["samples"]]),
            "candidate_median_ms_per_round": median([s["median_request_ms_per_round"] for cell in (b1, b2) for s in cell["samples"]]),
        }
print(json.dumps(report, indent=2))
