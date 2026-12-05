#!/usr/bin/env python3
"""Internal run greedy integer-ID parity (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai).
6 short prompts + one ~8K-token prompt, temperature 0, return_token_ids=true. Checks: solo repeat, solo vs concurrent,
and (with --reference) drafted vs plain, by exact integer token-ID sequence from the response tensorfold.token_ids."""
import argparse, concurrent.futures as cf, json, time, urllib.request

PROMPTS = {
    "code": "Write a Python function that merges two sorted lists into one sorted list, with a docstring and two doctests.",
    "prose": "Explain to a curious teenager how a refrigerator moves heat from inside to outside. Use one paragraph.",
    "structured": "Return only JSON: an array of three objects with keys city, country and population for European capitals.",
    "math": "A train leaves at 9:40 and arrives at 13:05. How long is the trip in minutes? Show the steps briefly.",
    "multilingual": "Translate into German and French: \x27The meeting is moved to Thursday afternoon because of the holiday.\x27",
    "tools": "List the shell commands to create a Python virtual environment, activate it and install requests, one per line.",
}
PARA = ("Section {i}. The harbour authority logged vessel {i} arriving from port {p} with {c} containers of mixed cargo; "
        "inspectors noted seal number {s}, a draft of {d} metres and berth assignment {b}. ")
def long_prompt(n_sections=170):
    body = "".join(PARA.format(i=i, p=(i * 7) % 41, c=(i * 13) % 97 + 3, s=100000 + i * 37, d=round(6 + (i % 9) * 0.4, 1), b=chr(65 + i % 6) + str(i % 12))
                   for i in range(n_sections))
    return body + "\n\nQuestion: Which vessels carried more than 90 containers? List their section numbers, then summarise the log in three sentences."
PROMPTS["long8k"] = long_prompt()

def ask(url, model, prompt, max_tokens):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
                       "temperature": 0, "return_token_ids": True}).encode()
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/chat/completions", body, {"Content-Type": "application/json"}), timeout=900))
    c = r["choices"][0]
    ids = (r.get("tensorfold") or {}).get("token_ids")
    if ids is None:
        for k, v in r.items():
            if isinstance(v, dict) and "token_ids" in v: ids = v["token_ids"]
    return {"text": c["message"].get("content") or "", "ids": ids, "n_tokens": (r.get("usage") or {}).get("completion_tokens"),
            "prompt_tokens": (r.get("usage") or {}).get("prompt_tokens"), "finish": c.get("finish_reason"), "wall_s": round(time.time() - t, 3)}

def first_diff(a, b):
    if a is None or b is None: return "missing"
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y: return i
    return None if len(a) == len(b) else min(len(a), len(b))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18982/v1"); ap.add_argument("--model", default="qwen4-fitq-4p0")
    ap.add_argument("--max-tokens", type=int, default=128); ap.add_argument("--label", required=True)
    ap.add_argument("--reference"); ap.add_argument("--out", required=True)
    a = ap.parse_args(); names = list(PROMPTS)
    solo1 = {n: ask(a.url, a.model, PROMPTS[n], a.max_tokens) for n in names}
    solo2 = {n: ask(a.url, a.model, PROMPTS[n], a.max_tokens) for n in names}
    with cf.ThreadPoolExecutor(len(names)) as ex:
        conc = dict(zip(names, ex.map(lambda n: ask(a.url, a.model, PROMPTS[n], a.max_tokens), names)))
    ref = json.load(open(a.reference))["solo"] if a.reference else None
    rows = []
    for n in names:
        s1, s2, cc = solo1[n], solo2[n], conc[n]
        bad = any((x["ids"] is None) or not x["text"].strip() or "�" in x["text"] for x in (s1, s2, cc))
        row = {"prompt": n, "prompt_tokens": s1["prompt_tokens"], "completion_tokens": s1["n_tokens"], "n_ids": len(s1["ids"] or []), "finish": s1["finish"],
               "bad": bad, "repeat_equal": s1["ids"] is not None and s1["ids"] == s2["ids"], "repeat_first_diff": first_diff(s1["ids"], s2["ids"]),
               "concurrent_equal": s1["ids"] is not None and s1["ids"] == cc["ids"], "concurrent_first_diff": first_diff(s1["ids"], cc["ids"]),
               "text_head": s1["text"][:120]}
        if ref:
            row["vs_reference_equal"] = s1["ids"] is not None and s1["ids"] == ref[n]["ids"]
            row["vs_reference_first_diff"] = first_diff(s1["ids"], ref[n]["ids"])
        rows.append(row); print(json.dumps({k: v for k, v in row.items() if k != "text_head"}), flush=True)
    s = {"label": a.label, "max_tokens": a.max_tokens, "prompts": len(names), "compare": "integer token ids (tensorfold.token_ids)",
         "repeat_equal": sum(r["repeat_equal"] for r in rows), "concurrent_equal": sum(r["concurrent_equal"] for r in rows),
         "vs_reference_equal": sum(r.get("vs_reference_equal", False) for r in rows) if ref else None, "bad": sum(r["bad"] for r in rows)}
    s["pass"] = s["repeat_equal"] == len(names) and s["concurrent_equal"] == len(names) and s["bad"] == 0 and (ref is None or s["vs_reference_equal"] == len(names))
    print(json.dumps(s), flush=True)
    json.dump({"summary": s, "rows": rows, "solo": solo1, "concurrent": conc}, open(a.out, "w"), indent=1)

if __name__ == "__main__":
    main()
