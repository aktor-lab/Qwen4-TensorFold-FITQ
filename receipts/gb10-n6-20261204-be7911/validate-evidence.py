#!/usr/bin/env python3
"""Check internal run usage, backend and matched outputs, and export a manifest ledger."""
import argparse
import collections
import itertools
import json
import math
from pathlib import Path
import re

MODES = ("plain", "dflash2")
ARMS = ("a1", "b1", "b2", "a2")

def read(path):
    return json.loads(Path(path).read_text())

def validate_arm(mode, arm, ledger):
    name = f"abba-{mode}-{arm}"
    log = Path(name + "-server.log").read_text()
    assert "CUDA sm_121 device" in log and "no prompt cache; own glue kernels" in log, name
    assert "cached=0" in log and not re.search(r"cached=[1-9]", log), name
    assert ("drafts: DFlash2" if mode == "dflash2" else "drafts: off") in log, name
    metrics = Path(name + ".metrics").read_text()
    assert re.search(r"^tensorfold:restore_fallbacks_total 0$", metrics, re.M), name
    stats = re.findall(r"prompt=(\d+) cached=0 .*?tokens=(\d+).*?rounds=(\d+) accepted=(\d+)/(\d+)", log)
    assert len(stats) == 61, (name, len(stats))
    assert collections.Counter((int(p), int(t)) for p, t, *_ in stats) == {
        (8192, 16): 1, (8192, 128): 54, (32768, 1): 6
    }, name
    if mode == "dflash2":
        assert any(int(accepted) > 0 and int(drafted) > 0 for _, _, _, accepted, drafted in stats), name
    else:
        assert all(int(drafted) == 0 for _, _, _, _, drafted in stats), name
    identity = {}
    for line in Path(name + ".jsonl").read_text().splitlines():
        row = json.loads(line)
        context, streams = row["context"], row["streams"]
        cap = 128 if context == 8192 else 1
        assert context in (8192, 32768) and streams in (1, 8)
        assert len(row["samples"]) == streams, name
        assert all(math.isfinite(row[k]) and row[k] > 0 for k in ("wall_s", "ttft_s", "e2e_tok_s", "prefill_tok_s")), name
        if cap > 1:
            assert math.isfinite(row["decode_tok_s"]) and row["decode_tok_s"] > 0, name
        else:
            assert row["decode_tok_s"] is None, name
        for lane, reply in enumerate(row["samples"]):
            usage, meta = reply["usage"], reply["meta"]
            assert usage["prompt_tokens"] == context and usage["completion_tokens"] == cap, name
            assert meta["sampling"] == "greedy" and meta["enable_thinking"] is False, name
            assert meta["drafts"] == (mode == "dflash2"), name
            assert reply["finish"] == "length" and len(meta["token_ids"]) == cap, name
            key = (context, streams, row["workload"], row["rep"], lane)
            assert key not in identity, key
            identity[key] = meta["token_ids"]
            ledger.write(json.dumps(dict(
                arm=name, context=context, streams=streams, lane=lane,
                workload=row["workload"], rep=row["rep"], wall=row["wall_s"], usage=usage,
                output_cap_reached=True, token_sha256=meta["token_sha256"],
            )) + "\n")
    assert len(identity) == 60, name
    return identity

def compare(left, right):
    assert set(left) == set(right)
    mismatches = []
    for key in left:
        if left[key] == right[key]:
            continue
        index = next(i for i, (a, b) in enumerate(zip(left[key], right[key])) if a != b)
        mismatches.append({"request": key, "first_index": index, "left_id": left[key][index], "right_id": right[key][index]})
    return {"requests": len(left), "mismatches": mismatches}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", default="manifest-rows.jsonl")
    args = parser.parse_args()
    evidence = {}
    with Path(args.ledger).open("w") as ledger:
        for mode in MODES:
            parity = read(f"parity128-{mode}-b-parity.json")
            assert parity["requests"] == 12 and parity["output_cap"] == 128 and not parity["mismatches"]
            arms = {arm: validate_arm(mode, arm, ledger) for arm in ARMS}
            evidence[mode] = {f"{a}:{b}": compare(arms[a], arms[b])
                              for a, b in itertools.combinations(ARMS, 2)}
    print(json.dumps(evidence, indent=2))

if __name__ == "__main__":
    main()
