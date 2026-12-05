#!/usr/bin/env python3
"""Format the internal run ABBA throughput and headroom tables from the summary."""
import json
from pathlib import Path

summary = json.loads(Path("abba-summary.json").read_text())
cells = {(r["mode"], r["context"], r["concurrency"], r["metric"]): r for r in summary["cells"]}

def change(mode, context, concurrency, metric, precision=2):
    row = cells.get((mode, context, concurrency, metric))
    if row is None:
        return "—"
    percent = 100 * (row["relative_to_control"] - 1)
    return f'{row["control"]:.{precision}f} → {row["candidate"]:.{precision}f} ({percent:+.2f}%)'

print("| Mode | Cell | Decode tok/s | End-to-end generated tok/s | Prefill tok/s |")
print("| --- | --- | ---: | ---: | ---: |")
for mode, label in (("plain", "Plain"), ("dflash2", "DFlash2")):
    for context, concurrency in ((8192, 1), (8192, 8), (32768, 1)):
        decode = change(mode, context, concurrency, "decode_tok_s")
        e2e = change(mode, context, concurrency, "e2e_tok_s", 4 if context == 32768 else 2)
        prefill = change(mode, context, concurrency, "prefill_tok_s")
        print(f"| {label} | {context // 1024}K c={concurrency} | {decode} | {e2e} | {prefill} |")
print()
print("| Mode | Minimum MemAvailable, A1 / B1 / B2 / A2 (GiB) |")
print("| --- | ---: |")
for mode, label in (("plain", "Plain"), ("dflash2", "DFlash2")):
    mins = " / ".join(f'{r["min_memavailable_gib"]:.2f}' for r in summary["memory"][mode].values())
    print(f"| {label} | {mins} |")
print()
print("| Mode | Cell and primary metric | Control drift | Candidate change, matched 95% CI |")
print("| --- | --- | ---: | ---: |")
for mode, label in (("plain", "Plain"), ("dflash2", "DFlash2")):
    for context, concurrency in ((8192, 1), (8192, 8), (32768, 1)):
        metric = "decode_tok_s" if context == 8192 else "prefill_tok_s"
        row = cells[(mode, context, concurrency, metric)]
        lower, upper = [100 * (v - 1) for v in row["ci95"]]
        print(f'| {label} | {context // 1024}K c={concurrency} {"decode" if context == 8192 else "prefill"} | {row["control_drift"]:.2%} | {lower:+.2f}% to {upper:+.2f}% |')
