#!/usr/bin/env python3
"""Internal run pin gate, sm_120 (RTX PRO 4500 box; harness from internal run route 1 / internal run): model name from GATE_MODEL. Exact-ID parity and speed receipt.
Internal run harness (internal runs lineage) unchanged except model name, port and mismatch collection. Lasse / Maxrio9 and Niklas Lenz / Nipale-ai."""
import os
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import threading
import time
import urllib.request

from prompts import PROMPTS

BASE = "http://127.0.0.1:19357/v1"
MODEL = os.environ.get("GATE_MODEL", "qwen4-fitq-4p00")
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


def request(route, data):
    return urllib.request.urlopen(urllib.request.Request(
        BASE + route, json.dumps({"model": MODEL, **data}).encode(), {"Content-Type": "application/json"}
    ), timeout=600)


def raw_prompt(kind, context, nonce):
    message = (
        f"Document identifier {nonce}. Read the reference notes below.\n\n"
        + FILLER * (context // 30 + 1)
        + "\n\nYour assignment follows. " + WORKLOADS[kind]
    )
    with request("/tokenize", {"messages": [{"role": "user", "content": message}]}) as response:
        ids = json.load(response)["tokens"]
    assert len(ids) >= context
    return ids[:context - 160] + ids[-160:]


def completion(prompt, cap, length=None, streamed=False):
    raw = isinstance(prompt, list)
    data = {"prompt": prompt} if raw else {"messages": [{"role": "user", "content": prompt}]}
    data.update(max_tokens=cap, temperature=0, ignore_eos=True, return_token_ids=True)
    if streamed:
        data.update(stream=True, stream_options={"include_usage": True, "tensorfold_token_stream_version": 1})
    t0 = time.perf_counter()
    first = last = None
    ids_stream = []
    reply = {}
    with request("/completions" if raw else "/chat/completions", data) as response:
        if streamed:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                event = json.loads(payload)
                if event.get("object") == "tensorfold.token.chunk":
                    assert event["offset"] == len(ids_stream), event
                    ids_stream.extend(event["token_ids"])
                    last = time.perf_counter()
                    if first is None:
                        first = last
                reply.update({k: v for k, v in event.items() if v is not None})
        else:
            reply = json.load(response)
    meta = reply["tensorfold"]
    usage = reply["usage"]
    ids = ids_stream if streamed else meta["token_ids"]
    assert isinstance(ids, list) and all(type(token) is int for token in ids), meta
    assert len(ids) == usage["completion_tokens"] == cap, (len(ids), usage)
    assert meta["sampling"] == "greedy", meta["sampling"]
    assert usage.get("prompt_tokens_details", {}).get("cached_tokens", 0) == 0, usage
    if length is not None:
        assert usage["prompt_tokens"] == length, usage
    spec = reply.get("speculative") or meta.get("speculative")
    return {"ids": ids, "usage": usage, "meta": meta, "speculative": spec,
            "first": first, "last": last, "start": t0}


def concurrent(prompts, cap, length=None, streamed=False):
    start = threading.Barrier(len(prompts))

    def ask(prompt):
        start.wait()
        return completion(prompt, cap, length, streamed)

    with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        return list(pool.map(ask, prompts))


def first_diff(a, b):
    return next((dict(index=i, reference=x, candidate=y) for i, (x, y) in enumerate(zip(a, b)) if x != y), None)


def parity(args):
    # Six panel prompts plus two independent requests to fill all eight slots.
    prompts = {**PROMPTS, "short-filler-a": "Describe how textile dyes work.", "short-filler-b": "List common types of coastal rocks."}
    long_prompts = {f"long-{i}": raw_prompt(kind, 8192, f"parity-{i}")
                    for i, kind in enumerate(("code", "prose", "structured", "code", "prose", "structured", "code", "prose"))}
    rows = {}
    mismatches = []
    ref = json.loads(args.reference.read_text())["rows"] if args.reference else None

    def add(key, row, solo=None):
        rows[key] = row
        for anchor, ids in (("parent", ref[key]["ids"] if ref else None), ("solo", solo)):
            diff = first_diff(ids, row["ids"]) if ids is not None else None
            if diff:
                mismatches.append({"request": key, "anchor": anchor, **diff})
        args.out.write_text(json.dumps({"cap": args.cap, "requests": len(rows), "mismatches": mismatches, "rows": rows}, indent=2) + "\n")
        if mismatches and not os.environ.get("COLLECT"):
            print(json.dumps(mismatches), flush=True)
            raise SystemExit(3)

    for name, items, length in (("short", prompts, None), ("long", long_prompts, 8192)):
        for key, prompt in items.items():
            add(f"{name}-c1:{key}", completion(prompt, args.cap, length))
        item_list = list(items.items())
        for start in range(0, len(item_list), 4):
            group = item_list[start:start + 4]
            for (key, _), row in zip(group, concurrent([prompt for _, prompt in group], args.cap, length)):
                add(f"{name}-c4:{key}", row, rows[f"{name}-c1:{key}"]["ids"])
        for key, row in zip(items, concurrent(list(items.values()), args.cap, length)):
            add(f"{name}-c8:{key}", row, rows[f"{name}-c1:{key}"]["ids"])
    print(json.dumps({"requests": len(rows), "mismatches": mismatches}), flush=True)
    if mismatches:
        raise SystemExit(3)


def speed(args):
    assert args.calibrate_prompts and args.answer_room == 0 and args.prompt_cache == 0
    cells = []
    mismatches = []
    reference = json.loads(args.reference.read_text())["cells"] if args.reference else None
    warmup = raw_prompt("code", 8192, "warmup")
    completion(warmup, 32, 8192, True)
    for cell_index, streams in enumerate((1, 4, 8)):
        samples = []
        for kind in WORKLOADS:
            for rep in range(2):
                prompts = [raw_prompt(kind, 8192, f"{kind}-{streams}-{rep}-{lane}") for lane in range(streams)]
                wall_start, pc_start = time.time(), time.perf_counter()
                rows = concurrent(prompts, args.max_tokens, 8192, True)
                wall_end = time.time()
                duration = max(row["last"] for row in rows) - min(row["first"] for row in rows)
                round_ms = []
                for lane, row in enumerate(rows):
                    spec = row["speculative"]
                    if args.mode == "dflash2":
                        assert spec and spec["rounds"] > 0 and spec["drafted"] > 0, spec
                    else:
                        assert not spec or not spec.get("drafted"), spec
                    rounds = spec["rounds"] if spec and spec.get("rounds") else len(row["ids"])
                    round_ms.append(1000 * (row["last"] - row["first"]) / rounds)
                    if reference:
                        ref = reference[cell_index]["samples"][len(samples)]["rows"][lane]
                        diff = first_diff(ref["ids"], row["ids"])
                        if diff:
                            mismatch = {"streams": streams, "workload": kind, "rep": rep, "lane": lane, **diff}
                            mismatches.append(mismatch)
                            print(json.dumps(mismatch), flush=True)
                samples.append({"workload": kind, "rep": rep, "wall_start": wall_start, "wall_end": wall_end,
                                "wall_decode_window": [wall_start + min(r["first"] for r in rows) - pc_start,
                                                       wall_start + max(r["last"] for r in rows) - pc_start],
                                "agg_decode_tok_s": ((args.max_tokens - 1) * streams) / duration,
                                "median_request_ms_per_round": statistics.median(round_ms), "rows": rows})
        cell = {"concurrency": streams, "median_agg_decode_tok_s": statistics.median(s["agg_decode_tok_s"] for s in samples),
                "median_request_ms_per_round": statistics.median(s["median_request_ms_per_round"] for s in samples), "samples": samples}
        cells.append(cell)
        args.out.write_text(json.dumps({"context": 8192, "max_tokens": args.max_tokens, "mode": args.mode, "mismatches_vs_reference": mismatches, "cells": cells}, indent=2) + "\n")
        print(json.dumps({k: v for k, v in cell.items() if k != "samples"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("parity", "speed", "probe"))
    parser.add_argument("--mode", choices=("plain", "dflash2"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cap", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=400)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--calibrate-prompts", action="store_true")
    parser.add_argument("--answer-room", type=int)
    parser.add_argument("--prompt-cache", type=int)
    args = parser.parse_args()
    if args.phase == "probe":
        row = completion(raw_prompt("code", 8192, "harness-probe"), 32, 8192, True)
        assert row["speculative"]["rounds"] > 0 and row["speculative"]["drafted"] > 0, row
        args.out.write_text(json.dumps(row, indent=2) + "\n")
        print("Streaming harness passed with exact prompt length, integer token IDs and active drafts.")
    elif args.phase == "parity":
        parity(args)
    else:
        speed(args)


if __name__ == "__main__":
    main()
