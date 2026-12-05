#!/usr/bin/env python3
"""Internal run: accept length dl = (accepted + rounds) / rounds and accept rate from a TensorFold /metrics scrape."""
import json, re, sys
t = open(sys.argv[1]).read()
g = lambda n: float(re.search(rf"^tensorfold:{n} (\S+)$", t, re.M).group(1))
R, A, D = g("decode_rounds_total"), g("spec_decode_num_accepted_tokens_total"), g("spec_decode_num_draft_tokens_total")
print(json.dumps({"rounds": R, "accepted": A, "drafted": D, "dl_tokens_per_round": (A + R) / R, "accept_rate": A / D}))
