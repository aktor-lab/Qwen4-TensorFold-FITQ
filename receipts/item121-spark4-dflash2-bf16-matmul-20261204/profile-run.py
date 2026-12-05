"""Capture request timestamps and integer IDs for each profiler window."""
import json
from pathlib import Path
import sys
import time

from gates import concurrent, raw_prompt

prefix = sys.argv[1]
cells = {}
for concurrency in (1, 8):
    prompts = [raw_prompt("code", 8192, f"item121-profile-{concurrency}-{lane}")
               for lane in range(concurrency)]
    epoch, monotonic = time.time_ns(), time.perf_counter()
    rows = concurrent(prompts, 128, 8192, True)
    assert all(r["speculative"]["drafted"] > 0 for r in rows)
    cells[concurrency] = {"epoch": epoch, "monotonic": monotonic, "rows": rows}
    print(f"{prefix} c={concurrency}: exact prompt length and active drafting", flush=True)
Path(f"{prefix}-requests.json").write_text(json.dumps(cells, indent=2) + "\n")
