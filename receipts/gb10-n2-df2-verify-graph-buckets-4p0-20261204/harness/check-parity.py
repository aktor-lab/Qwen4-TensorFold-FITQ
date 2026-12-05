"""Check every greedy integer ID and confirm draft acceptance varied in the panel."""
from collections import Counter
import json
from pathlib import Path
import sys

run = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
report = {}
for mode in ("plain", "dflash2"):
    report[mode] = {}
    for tier, cap in (("tier1", 32), ("tier2", 128)):
        control = json.loads((run / f"oracle-{mode}-{cap}.json").read_text())
        candidate = json.loads((run / f"{tier}-{mode}-{cap}.json").read_text())
        assert control["requests"] == candidate["requests"] == 48
        assert not control["mismatches"] and not candidate["mismatches"]
        assert control["rows"].keys() == candidate["rows"].keys()
        by_concurrency = Counter()
        acceptance = set()
        partial = 0
        for key, a in control["rows"].items():
            b = candidate["rows"][key]
            assert all(type(t) is int for t in a["ids"] + b["ids"])
            assert len(a["ids"]) == len(b["ids"]) == cap and a["ids"] == b["ids"], (mode, key)
            by_concurrency[key.partition(":")[0].split("-")[1]] += 1
            spec = b["speculative"]
            assert spec is not None, (mode, key)
            if mode == "dflash2":
                assert spec["drafted"] > 0, (key, spec)
                partial += spec["accepted"] < spec["drafted"]
                acceptance.add((spec["drafted"], spec["accepted"]))
            else:
                assert spec["drafted"] == 0, (key, spec)
        if mode == "dflash2":
            assert partial > 0 and len(acceptance) > 1
        report[mode][cap] = {
            "requests": 48,
            "integer_ids": 48 * cap,
            "exact_by_concurrency": by_concurrency,
            "requests_with_rejected_drafts": partial,
            "distinct_drafted_accepted_pairs": len(acceptance),
        }
print(json.dumps(report, indent=2))
