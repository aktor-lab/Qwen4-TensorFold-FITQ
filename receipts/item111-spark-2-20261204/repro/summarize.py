"""Summarize paired traces and server ABBA trials by concurrency."""
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import median, quantiles
import sys

ROOT = Path(sys.argv[1])
ARMS = ("a1", "b1", "b2", "a2")
MODES = ("plain", "dflash2")


def load(name):
    return json.loads((ROOT / name).read_text())


def profiles():
    result = {}
    for mode in MODES:
        baseline_shapes = load(f"item86-{mode}-shapes.json")
        measured = [load(f"profile-{mode}-{arm}.shapes.json") for arm in ARMS]
        result[mode] = {}
        for kernel, shapes in baseline_shapes.items():
            shared = set(shapes).intersection(*(data[kernel] for data in measured))
            weights = {shape: shapes[shape]["routed_rows"] for shape in shared}
            covered = sum(weights.values())
            assert covered, (mode, kernel, "no common captured shapes")
            means = [
                sum(data[kernel][shape]["ns_per_routed_row"] * weight for shape, weight in weights.items()) / covered
                for data in measured
            ]
            a1, b1, b2, a2 = means
            before, after = min(a1, a2), (b1 + b2) / 2
            result[mode][kernel] = {
                "item86_routed_row_coverage": covered / sum(s["routed_rows"] for s in shapes.values()),
                "shapes": sorted(map(int, shared)),
                "ns_per_routed_row": dict(zip(ARMS, means, strict=True)),
                "before": before, "after": after, "delta_pct": 100 * (after / before - 1),
            }
    return result


def decode_rate(batch):
    requests = batch["requests"]
    tokens = sum(row["completion_tokens"] - 1 for row in requests)
    return tokens / (max(r["t_end"] for r in requests) - min(r["t_first_tok"] for r in requests))


def server(phase):
    parity = defaultdict(dict)
    summaries = {}
    for mode in MODES:
        arms = ARMS if phase == "speed" else ("a1", "a2", "b1")
        panels = {}
        for arm in arms:
            path = ROOT / f"{phase}-{mode}-{arm}.{phase}.jsonl"
            rows = list(map(json.loads, path.read_text().splitlines()))
            panels[arm] = {(r["concurrency"], r["workload"], r["rep"]): r for r in rows}
        assert all(panel.keys() == panels["a1"].keys() for panel in panels.values())
        for width in (1, 4, 8):
            keys = sorted(k for k in panels["a1"] if k[0] == width)
            assert len(keys) == (6 if phase == "speed" else 1)
            for arm, panel in panels.items():
                reference = panels["a1"]
                assert all(panel[k]["prompt_sha256"] == reference[k]["prompt_sha256"] for k in keys)
                parity[mode][f"c{width}_{arm}"] = [
                    sum(x["token_ids"] == y["token_ids"] for k in keys
                        for x, y in zip(panel[k]["requests"], reference[k]["requests"], strict=True)),
                    width * len(keys),
                ]
            if phase == "parity":
                continue
            rates = [[decode_rate(panels[arm][key]) for key in keys] for arm in ARMS]
            a1, b1, b2, a2 = arm_medians = [median(arm) for arm in rates]
            before, after = max(a1, a2), (b1 + b2) / 2
            rng = random.Random(111)
            draws = []
            for _ in range(10_000):
                indices = rng.choices(range(len(keys)), k=len(keys))
                a1_draw, b1_draw, b2_draw, a2_draw = [median(arm[i] for i in indices) for arm in rates]
                draws.append(100 * ((b1_draw + b2_draw) / (2 * max(a1_draw, a2_draw)) - 1))
            p = quantiles(draws, n=100)
            summaries.setdefault(mode, {})[width] = {
                "timed_batches_per_arm": len(keys), "arm_medians_tok_s": dict(zip(ARMS, arm_medians)),
                "before_tok_s": before, "after_tok_s": after, "delta_pct": 100 * (after / before - 1),
                "paired_bootstrap_exploratory_95pct_delta": [p[1], p[97]],
            }
    modes = ["plain", "dflash2"]
    for arm in ("a1", "b1"):
        rows = [list(map(json.loads, (ROOT / f"{phase}-{m}-{arm}.{phase}.jsonl").read_text().splitlines())) for m in modes]
        parity[f"{arm}_draft_vs_plain"] = {
            width: [sum(r["token_ids"] == s["token_ids"] for a, b in zip(*rows, strict=True)
                        if a["concurrency"] == b["concurrency"] == width
                        for r, s in zip(a["requests"], b["requests"], strict=True)),
                    sum(width for a in rows[0] if a["concurrency"] == width)]
            for width in (1, 4, 8)
        }
    return {"parity": parity, "speed": summaries}


if __name__ == "__main__":
    phase = sys.argv[2]
    print(json.dumps(profiles() if phase == "profile" else server(phase), indent=2))
