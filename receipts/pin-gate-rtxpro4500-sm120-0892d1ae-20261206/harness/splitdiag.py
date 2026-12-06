#!/usr/bin/env python3
"""Internal run, 4.00 part (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai): for every stream where B1, B2 or A2 differ from
plain A1 at 400 IDs, re-tokenize the same 8,192-ID prompt (same nonce) and send it plus A1's first `index` output IDs
as one prefilled (batched) prompt, solo, for 8 greedy IDs. Run once on a fresh plain server and once on a fresh DF2
server. Answers: does the target's batched prefill of the prefix pick A1's token (plain M=1 decode) or the other one?"""
import json, sys
from pathlib import Path
import gates
mode, out = sys.argv[1], Path(sys.argv[2])
a1 = json.loads(Path("abba-a1.json").read_text())["cells"]
cidx = {1: 0, 4: 1, 8: 2}
splits = {}
for arm in ("b1", "b2", "a2"):
    for m in json.loads(Path(f"abba-{arm}.json").read_text())["mismatches_vs_reference"]:
        key = (m["streams"], m["workload"], m["rep"], m["lane"])
        splits.setdefault(key, {"stream": dict(zip(("c", "workload", "rep", "lane"), key)), "arms": {}})["arms"][arm] = {"index": m["index"], "a1": m["reference"], "other": m["candidate"]}
res = {"mode": mode, "splits": []}
for key, sp in sorted(splits.items()):
    c, kind, rep, lane = key
    samples = a1[cidx[c]]["samples"]
    ref = next(s for s in samples if s["workload"] == kind and s["rep"] == rep)["rows"][lane]["ids"]
    prompt = gates.raw_prompt(kind, 8192, f"{kind}-{c}-{rep}-{lane}")
    for idx in sorted({v["index"] for v in sp["arms"].values()}):
        data = {"model": gates.MODEL, "prompt": prompt + ref[:idx], "max_tokens": 8, "temperature": 0, "ignore_eos": True, "return_token_ids": True}
        with gates.request("/completions", data) as resp:
            nxt = json.load(resp)["tensorfold"]["token_ids"]
        sp.setdefault("prefill", {})[str(idx)] = {"a1_next_8": ref[idx:idx + 8], "prefilled_next_8": nxt}
    res["splits"].append(sp)
    out.write_text(json.dumps(res, indent=2) + "\n")
out.write_text(json.dumps(res, indent=2) + "\n")
print(json.dumps(res))
