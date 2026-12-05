"""Check static compiler reports and include the actual launch-time shared memory."""
import json
from pathlib import Path
import re

base = Path(__file__).parent / "evidence"
ptxas = (base / "glm-mm.ptxas").read_text()
resources = (base / "glm-mm.resources").read_text()
launches = {
    "glm_mm16_16": (16, 64, 128, 3),
    "glm_mm16_16_two_stage": (16, 64, 128, 2),
    "glm_mm16_64": (64, 64, 256, 3),
    "glm_mm16_64_narrow": (64, 32, 128, 3),
}
audit = {}
for function, (bm, bn, threads, stages) in launches.items():
    record = ptxas.split(f"Compiling entry function '{function}' for 'sm_121a'", 1)[1].split(
        "Compiling entry function", 1
    )[0]
    stack, spill_stores, spill_loads = map(int, re.search(
        r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", record
    ).groups())
    registers, static_smem = map(int, re.search(
        rf"Function {function}:\s+REG:(\d+)\s+STACK:\d+\s+SHARED:(\d+)", resources
    ).groups())
    dynamic_smem = stages * (bm * 128 + bn * 130)
    audit[function] = dict(rows=bm, columns=bn, threads=threads, stages=stages,
                           registers=registers, stack_bytes=stack, spill_store_bytes=spill_stores,
                           spill_load_bytes=spill_loads, static_smem_bytes=static_smem,
                           dynamic_smem_bytes=dynamic_smem, passed=not (stack or spill_stores or spill_loads)
                           and static_smem + dynamic_smem <= 101376)
print(json.dumps(audit, indent=2))
assert all(row["passed"] for row in audit.values())
