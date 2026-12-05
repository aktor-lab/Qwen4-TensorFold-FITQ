#!/usr/bin/env python3
"""Internal run DGX Spark #6 benchmark and integer token-id gates."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import threading
import time
import urllib.error
import urllib.request

from parity import PROMPTS

BASE = "http://127.0.0.1:19071/v1"
MODEL = "qwen4-fitq-4p0"
WORKLOADS = {
    "code": "Implement a Python bounded producer-consumer queue with tests and explain the synchronization choices.",
    "prose": "Write an extended scene in which a cartographer explores a city after the river changes course.",
    "structured": "Produce a JSON array with 40 detailed fictional research proposals and their costs and concerns.",
}
FILLER = (
    "Archive note. A researcher compared field observations with the expedition's written records. "
    "Date, weather and participants were indexed independently. Conflicting entries were kept with the original wording. "
    "A later review documented which observations could be corroborated and which remained uncertain. "
)


def post(route, data):
    request = urllib.request.Request(
        BASE + route, json.dumps({"model": MODEL, **data}).encode(), {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"{route} HTTP {error.code}: {error.read().decode()}") from error


def completion(prompt, cap, length=None):
    raw = isinstance(prompt, list)
    data = {"prompt": prompt} if raw else {"messages": [{"role": "user", "content": prompt}]}
    reply = post(
        "/completions" if raw else "/chat/completions",
        {**data, "max_tokens": cap, "temperature": 0, "ignore_eos": True, "return_token_ids": True},
    )
    meta = reply["tensorfold"]
    usage = reply["usage"]
    ids = meta["token_ids"]
    assert isinstance(ids, list) and all(type(token) is int for token in ids), meta
    assert len(ids) == usage["completion_tokens"] == cap, (len(ids), usage, reply["choices"][0]["finish_reason"])
    assert meta["sampling"] == "greedy", meta["sampling"]
    if length is not None:
        assert usage["prompt_tokens"] == length, usage
    return {"usage": usage, "meta": meta, "finish": reply["choices"][0]["finish_reason"]}


def raw_prompt(kind, context, nonce):
    message = (
        f"Document identifier {nonce}. Read the reference notes below.\n\n"
        + FILLER * (context // 30 + 1)
        + "\n\nYour assignment follows. " + WORKLOADS[kind]
    )
    ids = post("/tokenize", {"messages": [{"role": "user", "content": message}]})["tokens"]
    assert len(ids) >= context
    # Remove the middle of the repeated notes, preserving the template boundaries and task.
    return ids[:context - 160] + ids[-160:]


def concurrent(prompts, cap, length=None):
    start = threading.Barrier(len(prompts))

    def ask(prompt):
        start.wait()
        return completion(prompt, cap, length)

    with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        return list(pool.map(ask, prompts))


def identity(row):
    return row["meta"]["token_ids"]


def compare(rows, ref):
    mismatches = []
    for key, result in rows.items():
        a, b = identity(ref[key]), identity(result)
        if a != b:
            pos = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
            mismatches.append({"request": key, "index": pos, "reference": a[pos], "candidate": b[pos]})
    return mismatches


def parity(cap, long=False):
    if long:
        prompt_ids = [raw_prompt("code", 8192, f"gate-{i}") for i in range(8)]
        return {
            "long-solo": completion(prompt_ids[0], cap, 8192),
            **{f"long-c8:{i}": row for i, row in enumerate(concurrent(prompt_ids, cap, 8192))},
        }
    solo = {f"solo:{kind}": completion(prompt, cap) for kind, prompt in PROMPTS.items()}
    multi = concurrent(list(PROMPTS.values()), cap)
    return {**solo, **{f"concurrent:{kind}": row for kind, row in zip(PROMPTS, multi)}}


def speed(out):
    # Three workloads, two matched repeats per arm and cell.
    with out.open("w") as evidence:
        for length, streams in ((8192, 1), (8192, 8), (32768, 1)):
            for kind in WORKLOADS:
                for rep in range(2):
                    prompts = [
                        raw_prompt(kind, length, f"{kind}-{length}-{streams}-{rep}-{lane}")
                        for lane in range(streams)
                    ]
                    t0 = time.monotonic()
                    rows = concurrent(prompts, 128 if length == 8192 else 1, length)
                    wall = time.monotonic() - t0
                    meta = [r["meta"] for r in rows]
                    prefill = [r["prefill_seconds"] for r in meta]
                    if any(not value or value <= 0 for value in prefill):
                        raise RuntimeError(f"Native prefill time missing: {prefill}")
                    result = {
                        "context": length, "streams": streams, "workload": kind, "rep": rep,
                        "decode_tok_s": sum(r["tokens_per_second"] for r in meta) if length == 8192 else None,
                        "e2e_tok_s": sum(r["usage"]["completion_tokens"] for r in rows) / wall,
                        "wall_s": wall,
                        "prefill_tok_s": statistics.median(length / elapsed for elapsed in prefill),
                        "ttft_s": statistics.median(r["time_to_first_token"] for r in meta),
                        "samples": rows,
                    }
                    evidence.write(json.dumps(result) + "\n")
                    evidence.flush()
                    print(json.dumps({k: v for k, v in result.items() if k != "samples"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("parity", "long-parity", "speed", "warm"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cap", type=int, default=32)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.phase == "warm":
        completion(raw_prompt("code", 8192, "warmup"), 16, 8192)
        return
    if args.phase == "speed":
        speed(args.out)
        return
    rows = parity(args.cap, long=args.phase == "long-parity")
    mismatches = compare(rows, json.loads(args.reference.read_text())["rows"]) if args.reference else []
    result = {"output_cap": args.cap, "requests": len(rows), "mismatches": mismatches}
    args.out.write_text(json.dumps({**result, "rows": rows}, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    if mismatches:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
