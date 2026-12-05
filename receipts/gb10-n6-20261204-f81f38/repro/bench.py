#!/usr/bin/env python3
"""Internal run exact-token parity and matched cold decode trials."""
import argparse
import concurrent.futures
import json
import statistics
import threading
import time
import urllib.request
from pathlib import Path

from speed_receipt import PROMPTS, _FILLER_TEMPLATE

PARITY_PROMPTS = (
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
    "Explain in two paragraphs why the sky appears blue.",
    "Return a JSON object with keys name, age, city for a fictional person. Only JSON.",
    "Write a bash one-liner that counts lines in all .py files recursively.",
    "Summarize the plot of a heist story in five sentences.",
    "List the first ten prime numbers as a comma-separated list.",
    "Write a SQL query selecting the top 5 customers by total order amount.",
    "Describe the water cycle for a ten-year-old.",
)

def request(base, route, payload):
    payload = {"model": "qwen4-fitq-4p0", **payload}
    return urllib.request.urlopen(urllib.request.Request(
        base + route, json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    ), timeout=600)

def body(prompt):
    return {"messages": [{"role": "user", "content": prompt}], "temperature": 0, "top_p": 1}

def parallel(fn, prompts):
    gate = threading.Barrier(len(prompts))
    def run(prompt):
        gate.wait()
        return fn(prompt)
    with concurrent.futures.ThreadPoolExecutor(len(prompts)) as pool:
        return list(pool.map(run, prompts))

def parity(base, out, ref, tokens, padded):
    def generate(prompt):
        with request(base, "/chat/completions", {
            **body(prompt), "max_tokens": tokens, "return_token_ids": True,
        }) as response:
            result = json.load(response)
        text = result["choices"][0]["message"].get("content") or ""
        ids = result["tensorfold"]["token_ids"]
        if not ids or not all(type(token) is int for token in ids):
            raise ValueError(f"Missing integer token IDs for {prompt!r}")
        return {"text": text, "ids": ids, "usage": result["usage"]}
    prompts = PARITY_PROMPTS
    if padded:
        context = "".join(_FILLER_TEMPLATE.format(idx=idx) for idx in range(1, 21))
        prompts = tuple(f"[Parity Prompt {idx}]\n{context}\n{prompt}" for idx, prompt in enumerate(prompts))
    solo = [generate(prompt) for prompt in prompts]
    conc = parallel(generate, prompts)
    prior = json.loads(ref.read_text()) if ref else None
    tests = {
        "solo_equals_concurrent": [a["ids"] == b["ids"] for a, b in zip(solo, conc, strict=True)],
    }
    if prior:
        tests["solo_equals_reference"] = [
            a["ids"] == b["ids"] for a, b in zip(solo, prior["solo"], strict=True)]
        tests["concurrent_equals_reference"] = [
            a["ids"] == b["ids"] for a, b in zip(conc, prior["conc"], strict=True)]
    bad = sum(not r["text"].strip() or "\ufffd" in r["text"] or len(set(r["text"])) < 8
              for r in solo + conc)
    result = {"tests": tests, "garbage_count": bad, "solo": solo, "conc": conc}
    out.write_text(json.dumps(result, indent=2) + "\n")
    print({key: sum(flags) for key, flags in tests.items()}, "garbage_count", bad, flush=True)
    if bad or any(not all(flags) for flags in tests.values()):
        raise SystemExit(2)

def exact_prompt(base, workload, nonce, target=8192):
    # Leave room to tune in single-token increments while keeping the internal run filler and task.
    prefix = f"[Run-Nonce: {nonce}]\n" + "".join(
        _FILLER_TEMPLATE.format(idx=idx) for idx in range(1, 150))
    suffix = "\nNow complete the following task:\n" + PROMPTS[workload]
    padding = 0
    for _ in range(8):
        prompt = prefix + " detail" * padding + suffix
        with request(base, "/tokenize", body(prompt)) as response:
            count = json.load(response)["count"]
        if count == target:
            return prompt
        padding += target - count
        if padding < 0:
            raise ValueError(f"Initial prompt exceeds target. Tokens {count}, target {target}.")
    raise ValueError(f"Could not calibrate {workload} prompt to {target} tokens, got {count}")

def stream(base, prompt, tokens):
    start = time.perf_counter()
    first = last = None
    usage = None
    with request(base, "/chat/completions", {
        **body(prompt), "max_tokens": tokens, "stream": True,
        "stream_options": {"include_usage": True},
    }) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            stamp = time.perf_counter()
            data = line[6:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices") or ():
                delta = choice.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    if first is None:
                        first = stamp
                    last = stamp
    if not usage or not first or last == first or usage["completion_tokens"] < 2:
        raise ValueError(f"Missing usage or decode timing. Usage {usage}, first {first}, last {last}.")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    if cached:
        raise ValueError(f"Unexpected prompt cache hit of {cached} tokens")
    return {"prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"],
            "ttft_s": first - start, "decode_s": last - first,
            "first_token_clock_s": first, "last_token_clock_s": last,
            "decode_tok_s": (usage["completion_tokens"] - 1) / (last - first)}

def speed(args):
    # Prompt preparation invokes the tokenizer only. The timing excludes it.
    warmup = exact_prompt(args.base, "code", "warm")
    stream(args.base, warmup, 32)
    cells = []
    for workload in args.workloads.split(","):
        for c in args.concurrency:
            samples = []
            for rep in range(args.reps):
                prompts = [exact_prompt(args.base, workload, f"68-{workload}-{c}-{rep:02d}-{i}")
                           for i in range(c)]
                batch_start = time.perf_counter()
                rows = parallel(lambda prompt: stream(args.base, prompt, args.tokens), prompts)
                batch_wall = time.perf_counter() - batch_start
                if any(row["prompt_tokens"] != 8192 for row in rows):
                    raise ValueError(f"Expected 8192 prompt tokens: {rows}")
                span = max(row["last_token_clock_s"] for row in rows) - min(row["first_token_clock_s"] for row in rows)
                samples.append({
                    "decode_tok_s": sum(row["decode_tok_s"] for row in rows),
                    "active_span_tok_s": sum(row["completion_tokens"] - 1 for row in rows) / span,
                    "wall_tok_s": sum(row["completion_tokens"] for row in rows) / batch_wall,
                    "batch_wall_s": batch_wall,
                    "streams": rows,
                })
            cell = {"workload": workload, "concurrency": c, "samples": samples,
                    "median_agg_decode_tok_s": statistics.median(s["decode_tok_s"] for s in samples),
                    "median_agg_wall_tok_s": statistics.median(s["wall_tok_s"] for s in samples),
                    "median_active_span_tok_s": statistics.median(s["active_span_tok_s"] for s in samples),
                    "median_ttft_s": statistics.median(row["ttft_s"] for s in samples for row in s["streams"])}
            print(json.dumps({key: value for key, value in cell.items() if key != "samples"}), flush=True)
            cells.append(cell)
            args.out.write_text(json.dumps({"cells": cells}, indent=2) + "\n")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("parity", "speed"))
    parser.add_argument("--base", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--workloads", default="code,prose,structured")
    parser.add_argument("--reps", type=int, default=6)
    parser.add_argument("--padded", action="store_true")
    parser.add_argument("--tokens", type=int, required=True)
    args = parser.parse_args()
    if args.mode == "parity":
        parity(args.base, args.out, args.reference, args.tokens, args.padded)
    else:
        speed(args)

if __name__ == "__main__":
    main()
