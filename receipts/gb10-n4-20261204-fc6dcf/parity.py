#!/usr/bin/env python3
"""Internal run greedy parity (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai): repeatability, solo vs concurrent and (with
--reference) drafted vs plain, by exact reply text plus completion token count."""
import argparse
import concurrent.futures as cf
import json
import time
import urllib.request

PROMPTS = {
    "code": "Write a Python function that merges two sorted lists into one sorted list, with a docstring and two doctests.",
    "prose": "Explain to a curious teenager how a refrigerator moves heat from inside to outside. Use one paragraph.",
    "structured": "Return only JSON: an array of three objects with keys city, country and population for European capitals.",
    "math": "A train leaves at 9:40 and arrives at 13:05. How long is the trip in minutes? Show the steps briefly.",
    "multilingual": "Translate into German and French: 'The meeting is moved to Thursday afternoon because of the holiday.'",
    "tools": "List the shell commands to create a Python virtual environment, activate it and install requests, one per line.",
}


def ask(url, model, prompt, max_tokens):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0}).encode()
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/chat/completions", body,
                                                                {"Content-Type": "application/json"}), timeout=600))
    c = r["choices"][0]
    text = c["message"].get("content") or ""
    return {"text": text, "tokens": text, "n_tokens": (r.get("usage") or {}).get("completion_tokens"), "finish": c.get("finish_reason"), "usage": r.get("usage"),
            "wall_s": round(time.time() - t, 3)}


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18966/v1")
    ap.add_argument("--model", default="qwen4-fitq-6p0")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--label", required=True)
    ap.add_argument("--reference", help="a plain-decode parity JSON to compare solo outputs against")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    names = list(PROMPTS)
    solo1 = {n: ask(a.url, a.model, PROMPTS[n], a.max_tokens) for n in names}
    solo2 = {n: ask(a.url, a.model, PROMPTS[n], a.max_tokens) for n in names}
    with cf.ThreadPoolExecutor(len(names)) as ex:
        conc = dict(zip(names, ex.map(lambda n: ask(a.url, a.model, PROMPTS[n], a.max_tokens), names)))
    ref = json.load(open(a.reference))["solo"] if a.reference else None
    rows, ok = [], True
    for n in names:
        s1, s2, cc = solo1[n], solo2[n], conc[n]
        nonfinite = any("\ufffd" in x["text"] or not x["text"].strip() for x in (s1, s2, cc))
        row = {"prompt": n, "tokens": s1["n_tokens"], "finish": s1["finish"], "empty_or_replacement_chars": nonfinite,
               "repeat_equal": s1["tokens"] == s2["tokens"] and s1["n_tokens"] == s2["n_tokens"], "repeat_first_diff": first_diff(s1["tokens"], s2["tokens"]),
               "concurrent_equal": s1["tokens"] == cc["tokens"] and s1["n_tokens"] == cc["n_tokens"], "concurrent_first_diff": first_diff(s1["tokens"], cc["tokens"]),
               "text_head": s1["text"][:120]}
        if ref:
            row["vs_reference_equal"] = s1["tokens"] == ref[n]["tokens"]
            row["vs_reference_first_diff"] = first_diff(s1["tokens"], ref[n]["tokens"])
        ok &= row["repeat_equal"] and not nonfinite and len(s1["tokens"]) > 0
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "text_head"}), flush=True)
    summary = {"label": a.label, "max_tokens": a.max_tokens, "prompts": len(names),
               "repeat_equal": sum(r["repeat_equal"] for r in rows),
               "concurrent_equal": sum(r["concurrent_equal"] for r in rows),
               "vs_reference_equal": sum(r.get("vs_reference_equal", False) for r in rows) if ref else None,
               "empty_or_bad": sum(r["empty_or_replacement_chars"] for r in rows), "gate_repeat_finite": ok}
    print(json.dumps(summary), flush=True)
    json.dump({"summary": summary, "rows": rows, "solo": solo1, "concurrent": conc}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
