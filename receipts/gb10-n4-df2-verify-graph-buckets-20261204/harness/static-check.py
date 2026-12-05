"""Combine ptxas spills with the resource footprint of the staged entry points."""
import json
from pathlib import Path
import re

NAMES = ("fn_gdn_lanes_front_p", "fn_gdn_lanes_chain_p", "fn_gdn_lanes_norm_p", "fn_ple_conv_lanes", "fn_ple_shift_lanes")
ATTN_NAMES = ("fn_attn_prep8_lanes", "fn_qsa_pool_lanes", "fn_qsa_scores_lanes", "fn_qsa_scores_lanes1", "fn_qsa_scores_lanes2", "fn_qsa_scores_lanes4", "fn_attn_chunks_lanes", "fn_attn_chunks_pairs8_lanes", "fn_attn_merge_lanes", "fn_attn_merge_gate_lanes")
PROPS = re.compile(r"Function properties for (\w+)\n\s+(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads")
RES = re.compile(r"Function (\w+):\n\s+REG:(\d+) STACK:(\d+) SHARED:(\d+)")

def resources(log, usage, names):
    ptxas = {name: tuple(map(int, vals)) for name, *vals in PROPS.findall(Path(log).read_text())}
    image = {name: tuple(map(int, vals)) for name, *vals in RES.findall(Path(usage).read_text())}
    out = {}
    for name in names:
        stack, stores, loads = ptxas[name]
        regs, stack_from_image, smem = image[name]
        assert stack == stack_from_image and stores == loads == 0 and smem <= 99 * 1024, (name, ptxas[name], image[name])
        out[name] = dict(registers=regs, stack_bytes=stack, static_smem_bytes=smem, spill_load_bytes=loads, spill_store_bytes=stores)
    return out

result = {f"sm_{arch}": resources(f"qwen4_moe_batch-sm{arch}.ptxas.log", f"qwen4_moe_batch-sm{arch}.resources", NAMES)
          for arch in ("121a", "120a")}
for arch in ("121a", "120a"):
    result[f"sm_{arch}_attention"] = resources(f"flashnext-attn-sm{arch}.ptxas.log", f"flashnext-attn-sm{arch}.resources", ATTN_NAMES)
print(json.dumps(result, indent=2))
