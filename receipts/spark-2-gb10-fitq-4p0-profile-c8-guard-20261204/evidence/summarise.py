"""Roll up calibrated SSE measurements and join per-request speculative counters."""
import collections
import itertools
import json
from pathlib import Path
import random
import re
import statistics
import sys

DONE = re.compile(
    r"done (\S+) prompt=(\d+) cached=(\d+).*?tokens=(\d+).*?"
    r"rounds=(\d+) accepted=(\d+)/(\d+)"
)


def arm_data(folder, arm):
    raw = folder / f"{arm}.speed.raw.jsonl"
    log = folder / f"{arm}.server.log"
    rows = {}
    finished = {
        request: tuple(map(int, values))
        for request, *values in DONE.findall(log.read_text())
    }
    nvml = list(nvml_samples(folder))
    for line in raw.read_text().splitlines():
        batch = json.loads(line)
        key = (batch["concurrency"], batch["workload"], batch["rep"])
        assert key not in rows
        requests = batch["requests"]
        tokens = [r["completion_tokens"] for r in requests]
        first = [r["t_first_tok"] for r in requests]
        last = [r["t_end"] for r in requests]
        stats = [finished[r["request_id"]] for r in requests]
        assert all(r["prompt_tokens"] == s[0] and s[2] == r["completion_tokens"] for r, s in zip(requests, stats))
        assert all(s[1] == 0 for s in stats)
        assert all(r["engine"]["sampling"] == "greedy" and not r["engine"]["enable_thinking"] for r in requests)
        ids = [r["token_ids"] for r in requests]
        assert all(len(seq) == n and all(type(t) is int for t in seq) for seq, n in zip(ids, tokens))
        start, stop = batch["start_epoch"], batch["start_epoch"] + batch["wall"]
        rows[key] = {
            "nvml_peak_process_mib": max((mib for sec, mib in nvml if start <= sec <= stop), default=None),
            "decode": sum(n - 1 for n in tokens) / (max(last) - min(first)),
            "sum_stream_decode": sum((n - 1) / (end - start) for n, start, end in zip(tokens, first, last)),
            "e2e": sum(tokens) / batch["wall"],
            "accepted": sum(s[4] for s in stats),
            "attempted": sum(s[5] for s in stats),
            "tokens": sum(tokens),
            "rounds": sum(s[3] for s in stats),
            "request_count": len(requests),
            "prompt_tokens": [r["prompt_tokens"] for r in requests],
            "ids": ids,
        }
    return rows


def nvml_samples(folder):
    for line in (folder / "nvml.csv").read_text().splitlines():
        fields = line.split(", ")
        if len(fields) == 4 and fields[3].isdigit() and fields[2].endswith("/tensorfold-native"):
            yield float(fields[0]), int(fields[3])


def memory(folder, arm):
    rows = [line.split(maxsplit=2) for line in (folder / f"{arm}.gpu.tsv").read_text().splitlines()]
    samples = [mib for sec, mib in nvml_samples(folder) if float(rows[0][0]) <= sec <= float(rows[-1][0])]
    guard = (folder / f"{arm}.memguard.log").read_text()
    assert "floor 2.5 GiB for 4s, hard 1.0 GiB" in guard
    state = json.loads((folder / f"{arm}.state.json").read_text())
    return {
        "nvml_peak_process_mib": max(samples, default=None),
        "nvml_samples": len(samples),
        "min_available_gib": min(int(row[1]) for row in rows) / 1048576,
        "memguard_fires": guard.count("breached floor"),
        "exit_code": state["ExitCode"],
        "oom_killed": state["OOMKilled"],
    }


def describe(items):
    def summed(key):
        return sum(item[key] for item in items)

    prompts = list(itertools.chain.from_iterable(item["prompt_tokens"] for item in items))
    return {
        **{f"median_{metric}": statistics.median(item[metric] for item in items)
           for metric in ("decode", "sum_stream_decode", "e2e")},
        **{key: summed(key) for key in ("accepted", "attempted", "rounds", "tokens", "request_count")},
        "prompt_token_range": [min(prompts), max(prompts)],
        "nvml_peak_process_mib": max((item["nvml_peak_process_mib"] for item in items
                                     if item["nvml_peak_process_mib"] is not None), default=None),
        "batches": len(items),
    }


def compare(a, b, keys):
    if not keys:
        return None
    mismatches = []
    comparisons = 0
    for key in keys:
        for i, (x, y) in enumerate(zip(a[key]["ids"], b[key]["ids"])):
            comparisons += 1
            if x != y:
                at = next(j for j, (left, right) in enumerate(zip(x, y)) if left != right)
                mismatches.append({"batch": key, "stream": i, "token_index": at, "left": x[at], "right": y[at]})
    ratios = [b[key]["decode"] / a[key]["decode"] for key in keys]
    rng = random.Random(86)
    draws = sorted(statistics.median(rng.choices(ratios, k=len(ratios))) for _ in range(5000))
    return {"token_id_comparisons": comparisons, "mismatches": mismatches,
            "paired_decode_ratio_median": statistics.median(ratios),
            "paired_ratio_bootstrap_ci95": [draws[125], draws[4875]]}


def main():
    folder = Path(sys.argv[1])
    arms = sys.argv[2:] or ["plain", "dflash2", "guard8"]
    data = {arm: arm_data(folder, arm) for arm in arms}
    by_arm = {}
    for arm, rows in data.items():
        by_cell = collections.defaultdict(list)
        for (c, wl, _), row in rows.items():
            by_cell[f"c{c}:{wl}"].append(row)
            by_cell[f"c{c}:all"].append(row)
        by_arm[arm] = {"memory": memory(folder, arm),
                       "cells": {key: describe(items) for key, items in by_cell.items()}}
    pairs = {}
    for case_a, case_b in itertools.combinations(arms, 2):
        a, b = data[case_a], data[case_b]
        matches = sorted(a.keys() & b.keys())
        pairs[f"{case_a}:{case_b}"] = {
            f"c{c}": compare(a, b, [key for key in matches if key[0] == c])
            for c in sorted({key[0] for key in matches})
        }
    print(json.dumps({"arms": by_arm, "comparisons": pairs}, indent=2))


if __name__ == "__main__":
    main()
