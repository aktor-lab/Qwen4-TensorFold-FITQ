#!/usr/bin/env python3
"""Internal run greedy parity (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai, equal co-authors).
Runs 8 prompts at c=1 (one at a time) and c=8 (all at once), 64 tokens, temperature 0, and saves the
integer token IDs (tensorfold.token_ids). `cmp` compares two such runs (old vs new binary) exactly.
`speed` measures c=1 streamed decode tok/s (first to last token)."""
import argparse, concurrent.futures as cf, json, sys, time, urllib.request

PROMPTS = {
    "code": "Write a Python function that merges two sorted lists into one sorted list, with a docstring and two doctests.",
    "prose": "Explain to a curious teenager how a refrigerator moves heat from inside to outside. Use one paragraph.",
    "structured": "Return only JSON: an array of three objects with keys city, country and population for European capitals.",
    "math": "A train leaves at 9:40 and arrives at 13:05. How long is the trip in minutes? Show the steps briefly.",
    "multilingual": "Translate into German and French: 'The meeting is moved to Thursday afternoon because of the holiday.'",
    "tools": "List the shell commands to create a Python virtual environment, activate it and install requests, one per line.",
    "filler1": "Describe the water cycle in four short sentences.",
    "filler2": "Write a haiku about a lighthouse, then explain its imagery in two sentences.",
}

def post(url, body, timeout=900):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)

def ask(base, model, prompt, n):
    r = json.load(post(base + "/chat/completions", {"model": model, "messages": [{"role": "user", "content": prompt}],
        "max_tokens": n, "temperature": 0, "return_token_ids": True}))
    ids = (r.get("tensorfold") or {}).get("token_ids")
    if ids is None:
        for v in r.values():
            if isinstance(v, dict) and "token_ids" in v: ids = v["token_ids"]
    return {"ids": ids, "finish": r["choices"][0].get("finish_reason"), "usage": r.get("usage")}

def model_of(base):
    for _ in range(600):
        try:
            d = json.load(urllib.request.urlopen(base + "/models", timeout=10))["data"]
            if d: return d[0]["id"]
        except Exception: pass
        time.sleep(3)
    sys.exit("server not up")

def run(a):
    base = a.url.rstrip("/"); m = model_of(base); names = list(PROMPTS)
    c1 = {n: ask(base, m, PROMPTS[n], a.max_tokens) for n in names}
    with cf.ThreadPoolExecutor(8) as ex:
        c8 = dict(zip(names, ex.map(lambda n: ask(base, m, PROMPTS[n], a.max_tokens), names)))
    bad = sum(1 for d in (c1, c8) for v in d.values() if not v["ids"])
    s = {"label": a.label, "model": m, "max_tokens": a.max_tokens, "prompts": len(names), "missing_ids": bad,
         "c8_equal_c1": sum(c1[n]["ids"] == c8[n]["ids"] for n in names)}
    print(json.dumps(s)); json.dump({"summary": s, "c1": c1, "c8": c8}, open(a.out, "w"), indent=1)

def cmp(a):
    x, y = json.load(open(a.old)), json.load(open(a.new)); out = {"old": a.old, "new": a.new}; ok = True
    for k in ("c1", "c8"):
        eq = [n for n in PROMPTS if x[k][n]["ids"] and x[k][n]["ids"] == y[k][n]["ids"]]
        out[k] = {"requests": len(PROMPTS), "equal": len(eq), "ids_compared": sum(len(x[k][n]["ids"] or []) for n in PROMPTS)}
        ok &= len(eq) == len(PROMPTS)
    out["pass"] = ok; print(json.dumps(out))
    if a.out: json.dump(out, open(a.out, "w"), indent=1)
    return 0 if ok else 1

def speed(a):
    base = a.url.rstrip("/"); m = model_of(base); res = []
    for i in range(a.reps):
        for n in ("code", "prose"):
            r = post(base + "/chat/completions", {"model": m, "messages": [{"role": "user", "content": PROMPTS[n] + f" (run {i})"}],
                "max_tokens": a.max_tokens, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}})
            first = last = None; chunks = 0; usage = None
            for line in r:
                line = line.strip()
                if not line.startswith(b"data:") or line == b"data: [DONE]": continue
                d = json.loads(line[5:]); usage = d.get("usage") or usage
                ch = d.get("choices") or []
                if ch and ((ch[0].get("delta") or {}).get("content") or (ch[0].get("delta") or {}).get("reasoning_content")):
                    t = time.perf_counter(); first = first or t; last = t; chunks += 1
            ct = (usage or {}).get("completion_tokens") or chunks
            res.append({"prompt": n, "rep": i, "completion_tokens": ct, "decode_s": last - first,
                        "decode_tok_s": (ct - 1) / (last - first) if last > first else None})
            print(json.dumps(res[-1]), flush=True)
    v = sorted(r["decode_tok_s"] for r in res if r["decode_tok_s"])
    s = {"label": a.label, "model": m, "max_tokens": a.max_tokens, "median_decode_tok_s": v[len(v)//2], "n": len(v)}
    print(json.dumps(s)); json.dump({"summary": s, "runs": res}, open(a.out, "w"), indent=1)

ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
p = sp.add_parser("run"); p.add_argument("--url", required=True); p.add_argument("--max-tokens", type=int, default=64); p.add_argument("--label", required=True); p.add_argument("--out", required=True)
p = sp.add_parser("cmp"); p.add_argument("old"); p.add_argument("new"); p.add_argument("--out")
p = sp.add_parser("speed"); p.add_argument("--url", required=True); p.add_argument("--max-tokens", type=int, default=256); p.add_argument("--reps", type=int, default=3); p.add_argument("--label", required=True); p.add_argument("--out", required=True)
a = ap.parse_args(); sys.exit({"run": run, "cmp": cmp, "speed": speed}[a.cmd](a) or 0)
