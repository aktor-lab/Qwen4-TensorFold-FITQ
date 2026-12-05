#!/usr/bin/env python3
"""Replay exact-length greedy requests and retain launch-window timestamps and IDs."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from item68_bench import exact_prompt, parallel
from speed_receipt import chat_once


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:19111/v1")
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 4, 8])
    parser.add_argument("--workloads", nargs="+", default=["code", "prose", "structured"])
    parser.add_argument("--phase", required=True, choices=["warm", "parity", "profile", "speed"])
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--calibrate-prompts", action="store_true", required=True)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    base = args.base_url
    model = "qwen4-fitq-4p0"
    mismatches = []
    references = (list(map(json.loads, args.reference.read_text().splitlines())) if args.reference else None)
    batches = 0

    with args.out.open("w") as out:
        for rep in range(args.reps):
            for workload in args.workloads:
                for width in args.concurrency:
                    nonce = f"item111-{args.phase}-{workload}-c{width}-r{rep}"
                    prompts = [exact_prompt(base, workload, f"{nonce}-s{i}") for i in range(width)]
                    prompt_hashes = [hashlib.sha256(prompt.encode()).hexdigest() for prompt in prompts]
                    epoch = time.time()
                    monotonic = time.perf_counter()
                    replies = parallel(lambda prompt: chat_once(base, model, prompt, args.tokens, 0), prompts)
                    wall = time.perf_counter() - monotonic
                    row = dict(workload=workload, concurrency=width, rep=rep, prompt_sha256=prompt_hashes,
                               start_epoch=epoch, start_monotonic=monotonic, wall=wall, requests=replies)
                    for reply in replies:
                        ids = reply["token_ids"]
                        assert reply["prompt_tokens"] == 8192, reply
                        assert reply["completion_tokens"] == args.tokens, reply
                        assert len(ids) == args.tokens and all(type(token) is int for token in ids), reply
                        assert reply["t_first_tok"] < reply["t_end"], reply
                    print(json.dumps(row), file=out, flush=True)
                    span = max(r["t_end"] for r in replies) - min(r["t_first_tok"] for r in replies)
                    print(nonce, f"{width * (args.tokens - 1) / span:.2f} tok/s", flush=True)
                    if references:
                        control = references[batches]
                        assert control["prompt_sha256"] == prompt_hashes
                        for i, (a, b) in enumerate(zip(control["requests"], replies, strict=True)):
                            if a["token_ids"] != b["token_ids"]:
                                first = next(j for j, (x, y) in enumerate(zip(a["token_ids"], b["token_ids"])) if x != y)
                                mismatches.append((nonce, i, first))
                    batches += 1
    if references:
        assert batches == len(references)
    if mismatches:
        print("Exact token ID mismatches:", mismatches, flush=True)
        raise SystemExit(3)


if __name__ == "__main__":
    main()
