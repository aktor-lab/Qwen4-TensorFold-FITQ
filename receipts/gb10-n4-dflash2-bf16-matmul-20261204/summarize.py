"""Audit exact IDs and compare matched end-to-end cold and decode ABBA rates."""
import json
from pathlib import Path
from statistics import median
import random

arms = ("a1", "b1", "b2", "a2")
rng = random.Random(121)
read = lambda path: json.loads(Path(path).read_text())
data = [read(f"abba-{arm}.json")["cells"] for arm in arms]
guards = [read(f"abba-{arm}-server.summary.json") for arm in arms]
assert all(g["memguard_triggers"] == g["rc"] == 0 for g in guards)
results = {}
for c, cells in zip((1, 4, 8), zip(*data)):
    assert all(cell["concurrency"] == c and len(cell["samples"]) == 6 for cell in cells)
    sample_keys = [[(s["workload"], s["rep"]) for s in cell["samples"]] for cell in cells]
    assert all(keys == sample_keys[0] for keys in sample_keys)
    rates = {key: [] for key in ("decode_tok_s", "e2e_tok_s", "ttft_s", "decode_ms_per_round")}
    specs = []
    baseline_ids = [[r["ids"] for r in s["rows"]] for s in cells[0]["samples"]]
    for cell in cells:
        samples = cell["samples"]
        arm_rates = {key: [] for key in rates}
        speculative = dict.fromkeys(("drafted", "accepted", "rounds"), 0)
        for index, sample in enumerate(samples):
            rows = sample["rows"]
            assert len(rows) == c and [r["ids"] for r in rows] == baseline_ids[index]
            for row in rows:
                assert all(type(token) is int for token in row["ids"])
                assert row["usage"]["prompt_tokens"] == 8192
                assert row["usage"]["completion_tokens"] == len(row["ids"]) == 128
                assert row["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0) == 0
                assert row["meta"]["sampling"] == "greedy" and row["speculative"]["drafted"] > 0
                for field in speculative:
                    speculative[field] += row["speculative"][field]
            arm_rates["decode_tok_s"].append(sample["agg_decode_tok_s"])
            arm_rates["decode_ms_per_round"].append(sample["median_request_ms_per_round"])
            arm_rates["e2e_tok_s"].append(c * 128 / (max(r["last"] for r in rows) - min(r["start"] for r in rows)))
            arm_rates["ttft_s"].append(median(r["first"] - r["start"] for r in rows))
        for key in rates:
            rates[key].append(arm_rates[key])
        specs.append({**speculative, "acceptance_pct": 100 * speculative["accepted"] / speculative["drafted"]})
    metrics = {}
    for key, batches in rates.items():
        higher = key.endswith("tok_s")
        def ratio(indices):
            a1, b1, b2, a2 = [[batch[i] for i in indices] for batch in batches]
            return median(b1 + b2) / (max if higher else min)(median(a1), median(a2))
        boot = sorted(ratio(rng.choices(range(6), k=6)) for _ in range(10000))
        metrics[key] = {"arm_medians": list(map(median, batches)),
                        "a_median": median(batches[0] + batches[3]),
                        "b_median": median(batches[1] + batches[2]),
                        "delta_vs_best_control_pct": 100 * (ratio(range(6)) - 1),
                        "paired_bootstrap_95pct_delta_vs_best_control": [100 * (boot[i] - 1) for i in (250, 9749)]}
    results[c] = {"metrics": metrics, "speculative": specs, "matched_a1_requests": 18 * c}
print(json.dumps({"arm_order": arms, "guards": guards, "by_concurrency": results}, indent=2))
