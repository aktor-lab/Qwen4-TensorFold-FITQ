"""Validate complete cold arm receipts and retain per-stream decode rates."""
import json
from pathlib import Path
from statistics import median
import sys

run = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
report = {"requests": 0, "matched_a1_requests": 0, "integer_ids_compared": 0, "arms": {}, "sum_of_per_stream_rates_tok_s": {}}
for mode in ("plain", "dflash2"):
    ref = {}
    metrics = {c: [] for c in (1, 4, 8)}
    for arm in ("a1", "b1", "b2", "a2"):
        prefix = f"abba-{mode}-{arm}"
        guard = json.loads((run / f"{prefix}-server.summary.json").read_text())
        assert guard["memguard_triggers"] == 0 and guard["rc"] == 0, guard
        report["arms"][prefix] = guard
        data = json.loads((run / f"{prefix}.json").read_text())
        assert data["context"] == 8192 and data["mode"] == mode
        assert [cell["concurrency"] for cell in data["cells"]] == [1, 4, 8]
        for cell in data["cells"]:
            c = cell["concurrency"]
            assert len(cell["samples"]) == 6
            per_stream_rates = []
            for i, sample in enumerate(cell["samples"]):
                assert len(sample["rows"]) == c
                batch_rates = []
                for lane, row in enumerate(sample["rows"]):
                    ids, usage, spec = row["ids"], row["usage"], row["speculative"]
                    assert all(type(token) is int for token in ids)
                    assert usage["prompt_tokens"] == 8192 and usage["completion_tokens"] == len(ids) == 128
                    assert usage.get("prompt_tokens_details", {}).get("cached_tokens", 0) == 0
                    assert row["meta"]["sampling"] == "greedy"
                    assert (spec["drafted"] > 0) == (mode == "dflash2")
                    key = (c, i, sample["workload"], sample["rep"], lane)
                    if arm == "a1":
                        ref[key] = ids
                    else:
                        assert ref[key] == ids, (mode, arm, key)
                        report["matched_a1_requests"] += 1
                        report["integer_ids_compared"] += len(ids)
                    report["requests"] += 1
                    batch_rates.append(127 / (row["last"] - row["first"]))
                per_stream_rates.append(sum(batch_rates))
            metrics[c].append(per_stream_rates)
    cells = {}
    for c, (a1, b1, b2, a2) in metrics.items():
        cells[c] = {"pooled_a": median(a1 + a2), "pooled_b": median(b1 + b2), "faster_a": max(median(a1), median(a2))}
    report["sum_of_per_stream_rates_tok_s"][mode] = cells
assert report["requests"] == 624 and report["matched_a1_requests"] == 468
print(json.dumps(report, indent=2))
