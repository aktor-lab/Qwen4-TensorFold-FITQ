#!/usr/bin/env python3
"""Internal run route 1 harness, reused by the internal run pin gate (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai): prefill cost on one plain server (--context 132096
--parallel 1). Streamed greedy request, 2 output IDs; TTFT = first streamed token - request start. One 8K warmup, then
8,192-ID prompts x 3 and 131,072-ID prompts x 2, each with a distinct nonce (prompt cache 0)."""
import argparse, json, time
from pathlib import Path
import gates
ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); args = ap.parse_args()
res = {"rows": []}
gates.completion(gates.raw_prompt("code", 8192, "prefill-warmup"), 2, 8192, True)
for n, reps in ((8192, 3), (131072, 2)):
    for rep in range(reps):
        p = gates.raw_prompt("code", n, f"prefill-{n}-{rep}")
        r = gates.completion(p, 2, n, True)
        ttft = r["first"] - r["start"]
        res["rows"].append({"input_ids": n, "rep": rep, "ttft_s": ttft, "prefill_tok_s": n / ttft, "ids": r["ids"]})
        print(json.dumps(res["rows"][-1]), flush=True)
        args.out.write_text(json.dumps(res, indent=2) + "\n")
