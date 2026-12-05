#!/usr/bin/env python3
"""Greedy parity probe: 8 fixed prompts, temp 0, run solo (c=1 sequential) and concurrent (c=8); dump texts."""
import json, sys, time, urllib.request, concurrent.futures, math
base, out = sys.argv[1], sys.argv[2]
P = [
 "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
 "Explain in two paragraphs why the sky appears blue.",
 "Return a JSON object with keys name, age, city for a fictional person. Only JSON.",
 "Write a bash one-liner that counts lines in all .py files recursively.",
 "Summarize the plot of a heist story in five sentences.",
 "List the first ten prime numbers as a comma-separated list.",
 "Write a SQL query selecting the top 5 customers by total order amount.",
 "Describe the water cycle for a ten-year-old.",
]
def call(p):
    body = json.dumps({"model":"qwen4-fitq-4p0","messages":[{"role":"user","content":p}],
                       "max_tokens":160,"temperature":0,"top_p":1}).encode()
    r = urllib.request.Request(base+"/chat/completions", body, {"Content-Type":"application/json"})
    d = json.load(urllib.request.urlopen(r, timeout=600))
    return d["choices"][0]["message"].get("content") or "", d.get("usage",{})
res = {"solo":[], "conc":[]}
for p in P: res["solo"].append(call(p)[0])
with concurrent.futures.ThreadPoolExecutor(8) as ex: res["conc"] = [t for t,_ in ex.map(call, P)]
bad = [t for t in res["solo"]+res["conc"] if (not t.strip()) or "nan" == t.strip().lower() or "�" in t or len(set(t))<8]
res["solo_eq_conc"] = [a==b for a,b in zip(res["solo"],res["conc"])]
res["garbage_count"] = len(bad)
json.dump(res, open(out,"w"), indent=1, ensure_ascii=False)
print("parity", out, "solo==conc:", sum(res["solo_eq_conc"]), "/8 garbage:", len(bad))
