"""Combine the primary sweep, refinement, and reverse-order repeated boundary."""
import json
from pathlib import Path
import sys

from summarise import arm_data, compare, describe

root = Path(sys.argv[1])
modes = ["plain", "dflash2"]
by_mode = {}
for mode in modes:
    rows = {}
    for trial, prefix in enumerate(("", "refine_", "boundary_")):
        for (c, workload, rep), row in arm_data(root, prefix + mode).items():
            rows[c, workload, 10 * trial + rep] = row
    by_mode[mode] = rows

result = {}
for c in range(1, 9):
    both = {}
    for wl in ("all", "code", "prose", "structured"):
        keys = sorted(k for k in by_mode["plain"] if k[0] == c and (wl == "all" or k[1] == wl))
        assert set(keys) == {k for k in by_mode["dflash2"] if k[0] == c and (wl == "all" or k[1] == wl)}
        both[wl] = {
            **{mode: describe([by_mode[mode][key] for key in keys]) for mode in modes},
            "comparison": compare(by_mode["plain"], by_mode["dflash2"], keys),
        }
    result[str(c)] = both
print(json.dumps(result, indent=2))
