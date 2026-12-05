"""Audit guarded arms, cache state, exact prompt/output sizes and draft activity."""
import json
from pathlib import Path
import re
import sys

DONE = re.compile(r"done (\S+) prompt=(\d+) cached=(\d+) thinking=False .*?tokens=(\d+) "
                  r".*?rounds=(\d+) accepted=(\d+)/(\d+)")
root = Path(sys.argv[1])
rollup = {}
for path in sorted(root.glob("*.state.json")):
    arm = path.name.removesuffix(".state.json")
    phase, mode, _ = arm.split("-")
    guard = (root / f"{arm}.memguard.log").read_text()
    assert "floor 2.5 GiB for 4s, hard 1.0 GiB" in guard and "breached floor" not in guard, arm
    state = json.loads(path.read_text())
    assert state["Running"] is False and state["OOMKilled"] is False, arm
    log = (root / f"{arm}.server.log").read_text()
    done = {key: tuple(map(int, values)) for key, *values in DONE.findall(log)}
    samples = [line.split(maxsplit=2) for line in (root / f"{arm}.gpu.tsv").read_text().splitlines()]
    tested = root / f"{arm}.{phase}.jsonl"
    batches = list(map(json.loads, tested.read_text().splitlines())) if tested.exists() else []
    requests = [r for row in batches for r in row["requests"]]
    accepted = attempted = 0
    assert requests, arm
    for request in requests:
        prompt, cache, out, rounds, accept, attempt = done[request["request_id"]]
        assert cache == 0 and prompt == request["prompt_tokens"] == 8192
        assert out == request["completion_tokens"] and out in (128, 256)
        assert request["engine"]["sampling"] == "greedy" and not request["engine"]["enable_thinking"]
        assert rounds > 0
        accepted += accept
        attempted += attempt
    assert attempted > 0 if mode == "dflash2" else attempted == 0
    rollup[arm] = {
        "guard_fires": 0, "oom_killed": state["OOMKilled"], "main_exit_code": state["ExitCode"],
        "min_available_gib": min(int(row[1]) for row in samples) / 1048576,
        "requests": len(requests), "accepted_drafts": accepted, "attempted_drafts": attempted,
    }
print(json.dumps(rollup, indent=2))
