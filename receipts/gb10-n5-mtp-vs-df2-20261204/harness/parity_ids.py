#!/usr/bin/env python3
"""Internal run fast_gate adapter: emit {token_ids, reference_token_ids} for one concurrency slice (c1 -> spec_0 slot, c8 -> spec_8 slot)
of a candidate parity panel vs the plain reference panel (48 requests x 128 greedy IDs). Lasse / Maxrio9 and Niklas Lenz / Nipale-ai."""
import json, sys
cand, ref, tag = json.load(open(sys.argv[1]))["rows"], json.load(open(sys.argv[2]))["rows"], sys.argv[3]
keys = sorted(k for k in ref if f"-{tag}:" in k)
assert keys and all(k in cand for k in keys)
print(json.dumps({"slice": tag, "requests": len(keys), "token_ids": [t for k in keys for t in cand[k]["ids"]],
                  "reference_token_ids": [t for k in keys for t in ref[k]["ids"]]}))
