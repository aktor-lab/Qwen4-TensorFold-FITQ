#!/usr/bin/env python3
"""Internal run (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai): Cell 6 strict 400-ID plain panel and sm_120 c=1 4-workload speed.
Built on the internal run gates.py primitives (raw calibrated prompts, streamed integer token IDs, greedy, ignore_eos)."""
import argparse, json, statistics, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gates
from prompts import PROMPTS
gates.WORKLOADS["conv"] = ("We're chatting about my home lab. Earlier you said a used workstation GPU is fine for local LLMs. "
    "Follow-up question: why does the chatbot answer slower when I paste a long document, and would buying more RAM help? "
    "Answer conversationally in plain paragraphs, like you're explaining it to a curious friend over coffee, then suggest two practical things I could try tonight.")
WLS = ("prose", "code", "conv", "structured")

def first_diff(a, b):
    return gates.first_diff(a, b)

def panel(a):  # plain decode, 400 IDs, strict
    rows = {}
    for k, p in PROMPTS.items():
        rows[f"short:{k}"] = gates.completion(p, 400, None, True)
    for kind in WLS:
        rows[f"long7424:{kind}"] = gates.completion(gates.raw_prompt(kind, 7424, f"cell6-{kind}"), 400, 7424, True)
    out = {"max_tokens": 400, "context": 8192, "rows": {k: {"ids": v["ids"], "usage": v["usage"]} for k, v in rows.items()}}
    ref = json.loads(a.reference.read_text())["rows"] if a.reference else None
    mism = []
    if ref:
        for k, v in rows.items():
            d = first_diff(ref[k]["ids"], v["ids"])
            if d or len(ref[k]["ids"]) != len(v["ids"]): mism.append({"request": k, **(d or {})})
    out["mismatches_vs_reference"] = mism
    a.out.write_text(json.dumps(out) + "\n")
    print(json.dumps({"requests": len(rows), "mismatches": mism}), flush=True)

def speed(a):
    ref = json.loads(a.reference.read_text())["samples"] if a.reference else None
    gates.completion(gates.raw_prompt("code", 8192, "warmup"), 32, 8192, True)
    samples, mism = [], []
    for kind in WLS:
        for rep in range(a.reps):
            row = gates.concurrent([gates.raw_prompt(kind, 8192, f"{kind}-1-{rep}-0")], 400, 8192, True)[0]
            dur = row["last"] - row["first"]
            spec = row["speculative"]
            if a.mode == "dflash2": assert spec and spec["rounds"] > 0 and spec["drafted"] > 0, spec
            else: assert not spec or not spec.get("drafted"), spec
            s = {"workload": kind, "rep": rep, "agg_decode_tok_s": 399 / dur, "ttft_s": row["first"] - row["start"], "rows": [row]}
            if ref:
                r = ref[len(samples)]
                assert (r["workload"], r["rep"]) == (kind, rep)
                d = first_diff(r["rows"][0]["ids"], row["ids"])
                if d: mism.append({"workload": kind, "rep": rep, **d})
            samples.append(s)
            print(json.dumps({"workload": kind, "rep": rep, "tok_s": round(s["agg_decode_tok_s"], 2)}), flush=True)
    per = {k: statistics.median(s["agg_decode_tok_s"] for s in samples if s["workload"] == k) for k in WLS}
    a.out.write_text(json.dumps({"context": 8192, "max_tokens": 400, "concurrency": 1, "mode": a.mode, "per_workload_median_tok_s": per,
                                 "mismatches_vs_reference": mism, "samples": samples}, indent=1) + "\n")
    print(json.dumps({"per_workload_median_tok_s": per, "mismatches": len(mism)}), flush=True)

p = argparse.ArgumentParser()
p.add_argument("phase", choices=("panel", "speed")); p.add_argument("--mode", default="plain"); p.add_argument("--out", type=Path, required=True)
p.add_argument("--reference", type=Path); p.add_argument("--reps", type=int, default=2)
a = p.parse_args()
(panel if a.phase == "panel" else speed)(a)
