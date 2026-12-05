#!/usr/bin/env python3
"""Internal run (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai): emit fast_gate.py parity JSON from gates.py parity files.
usage: parity_ids.py CAND.json REF.json c1|cN  -> {token_ids, reference_token_ids} over all matching requests (fixed key order)."""
import json, sys
cand, ref, sel = json.load(open(sys.argv[1]))["rows"], json.load(open(sys.argv[2]))["rows"], sys.argv[3]
keys = sorted(k for k in ref if (("-c1:" in k) == (sel == "c1")))
assert keys and set(keys) <= set(cand), "candidate is missing parity requests"
print(json.dumps({"token_ids": [t for k in keys for t in cand[k]["ids"]],
                  "reference_token_ids": [t for k in keys for t in ref[k]["ids"]], "requests": len(keys)}))
