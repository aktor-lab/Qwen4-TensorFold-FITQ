#!/usr/bin/env python3
"""Verify the SM121a resources for all internal run Qwen4 GDN dispatch targets."""
import json
from pathlib import Path
import re

DYNAMIC = {
    "fn_gdn_chunk_gram_qwen4_moe": 53760,
    "fn_gdn_chunk_scan_khead_v8_k2_qwen4_moe": 79360,
    "fn_gdn_chain_tpr": 82432,
    "fn_gdn_chain_tpr_short": 82432,
}
BLOCK = {
    "fn_gdn_chunk_gram_qwen4_moe": 192,
    "fn_gdn_chunk_scan_khead_v8_k2_qwen4_moe": 128,
    "fn_gdn_chain_tpr": 512,
    "fn_gdn_chain_tpr_short": 512,
    "fn_gdn_norm_shift": 128,
    **{f"fn_gdn_lanes_{stage}{suffix}": threads
       for stage, threads in {"front": 256, "chain": 128, "norm": 128, "keep": 256, "shift": 256}.items()
       for suffix in ("", "_p")},
    "fn_gdn_lanes_roll_p": 256,
}
text = Path("qwen4_moe_batch.ptxas.log").read_text()
result = {}
for name, record in zip(*[iter(re.split(r"Function properties for (\w+)\n", text)[1:])] * 2):
    if name not in BLOCK:
        continue
    spill = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", record)
    registers = int(re.search(r"Used (\d+) registers", record)[1])
    static = re.search(r"(\d+) bytes smem", record)
    static = int(static[1]) if static else 0
    dynamic = DYNAMIC.get(name, 0)
    stack, stores, loads = map(int, spill.groups())
    assert stack == stores == loads == 0, (name, stack, stores, loads)
    assert static + dynamic <= 101376, (name, static, dynamic)
    # Blackwell allocates registers per warp in multiples of 256 (eight per thread).
    allocated = ((registers + 7) // 8) * 8 * BLOCK[name]
    assert allocated <= 65536, (name, allocated)
    result[name] = dict(registers=registers, block_threads=BLOCK[name], registers_per_cta=allocated,
                        static_smem_bytes=static, dynamic_smem_bytes=dynamic,
                        stack_bytes=stack, spill_store_bytes=stores, spill_load_bytes=loads)
assert set(result) == set(BLOCK), set(BLOCK) - set(result)
print(json.dumps(result, indent=2, sort_keys=True))
