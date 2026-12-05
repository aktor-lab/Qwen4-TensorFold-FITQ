#!/usr/bin/env python3
"""Summarize DGX Spark #6 cold ABBA against the higher control, with matched bootstrap."""
import json
import random
import statistics
from pathlib import Path

ARMS = ("a1", "b1", "b2", "a2")
MODES = ("plain", "dflash2")
CELLS = ((8192, 1), (8192, 8), (32768, 1))
rng = random.Random(75)

def read(path):
    return json.loads(Path(path).read_text())

def summarize(modes=MODES):
    results = []
    memory = {}
    for mode in modes:
        arms = {}
        memory[mode] = {}
        for arm in ARMS:
            name = f"abba-{mode}-{arm}"
            records = [json.loads(line) for line in Path(name + ".jsonl").read_text().splitlines()]
            samples = {(r["context"], r["streams"], r["workload"], r["rep"]): r for r in records}
            assert len(samples) == len(records) == 18, (name, len(records))
            guard = read(name + "-server.summary.json")
            assert guard["memguard_triggers"] == 0 and guard["rc"] in (0, 143), guard
            memory[mode][arm] = guard
            arms[arm] = samples
        assert all(arms["a1"].keys() == samples.keys() for samples in arms.values())
        for context, concurrency in CELLS:
            keys = sorted(key for key in arms["a1"] if key[:2] == (context, concurrency))
            assert len(keys) == 6
            metrics = ["prefill_tok_s", "e2e_tok_s", "ttft_s"]
            if context == 8192:
                metrics.insert(0, "decode_tok_s")
            for metric in metrics:
                series = {arm: [samples[key][metric] for key in keys] for arm, samples in arms.items()}
                def ratio(indices):
                    medians = {arm: statistics.median(values[i] for i in indices) for arm, values in series.items()}
                    control = (min if metric == "ttft_s" else max)(medians["a1"], medians["a2"])
                    return statistics.mean((medians["b1"], medians["b2"])) / control
                bootstrap = sorted(ratio(rng.choices(range(len(keys)), k=len(keys))) for _ in range(10000))
                medians = {arm: statistics.median(values) for arm, values in series.items()}
                control = (min if metric == "ttft_s" else max)(medians["a1"], medians["a2"])
                results.append(dict(
                    mode=mode, context=context, concurrency=concurrency, metric=metric,
                    samples_per_arm=len(keys), median_by_arm=medians, control=control,
                    candidate=statistics.mean((medians["b1"], medians["b2"])),
                    control_drift=abs(medians["a1"] - medians["a2"]) / control,
                    relative_to_control=ratio(range(len(keys))), ci95=[bootstrap[249], bootstrap[9749]],
                ))
    return {"cells": results, "memory": memory}

if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
