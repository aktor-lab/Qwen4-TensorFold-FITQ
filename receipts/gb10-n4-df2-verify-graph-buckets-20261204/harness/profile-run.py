"""One exact 8K, eight-stream case for Nsight clock correlation and ID comparison."""
import json
from pathlib import Path
import sys
import time

from gates import concurrent, raw_prompt

arm = sys.argv[1]
prompts = [raw_prompt("code", 8192, f"item99-profile-{lane}") for lane in range(8)]
start_epoch = time.time()
start_monotonic = time.perf_counter()
rows = concurrent(prompts, 256, 8192, True)
assert all(row["speculative"]["drafted"] > 0 for row in rows)
requests = [{"prompt_tokens": row["usage"]["prompt_tokens"], "t_first_tok": row["first"],
             "t_end": row["last"], "ids": row["ids"], "speculative": row["speculative"]} for row in rows]
record = {"start_epoch": start_epoch, "start_monotonic": start_monotonic, "requests": requests}
Path(f"{arm}.speed.raw.jsonl").write_text(json.dumps(record) + "\n")
print(f"{arm}: eight exact 8,192-ID prompts and 256 output IDs each, with active drafts", flush=True)
