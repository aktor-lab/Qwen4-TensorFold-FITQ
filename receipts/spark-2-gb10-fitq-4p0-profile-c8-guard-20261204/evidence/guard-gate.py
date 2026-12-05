"""Compare the guarded candidate's 32-token outputs to the calibrated DFlash2 oracle."""
import json
from pathlib import Path
import sys


def load(path):
    data = {}
    for line in Path(path).read_text().splitlines():
        batch = json.loads(line)
        key = (batch["concurrency"], batch["workload"], batch["rep"])
        data[key] = batch["requests"]
    return data


actual, reference = map(load, sys.argv[1:])
diffs = []
compared = 0
for key, requests in actual.items():
    for lane, (candidate, baseline) in enumerate(zip(requests, reference[key], strict=True)):
        compared += 1
        found = candidate["token_ids"]
        expected = baseline["token_ids"]
        assert found and expected and len(found) == 32
        assert candidate["prompt_tokens"] == baseline["prompt_tokens"]
        if found != expected[:len(found)]:
            first = next(i for i, (x, y) in enumerate(zip(found, expected)) if x != y)
            diffs.append({"cell": key, "lane": lane, "token_index": first, "baseline": expected[first], "candidate": found[first]})
print(json.dumps({"requests": compared, "mismatches": diffs}, indent=2))
sys.exit(bool(diffs))
