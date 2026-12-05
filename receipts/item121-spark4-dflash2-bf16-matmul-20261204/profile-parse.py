"""Extract full draft block graph spans and affected matmul launches from Nsight."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
from statistics import median

arms = ("a1", "b1", "b2", "a2")

def signature(rows):
    return [r["ids"] for r in rows]

def read_arm(arm, reference):
    prefix = f"profile-{arm}"
    conn = sqlite3.connect(f"file:{prefix}.sqlite?mode=ro", uri=True)
    (trace_epoch,) = conn.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()
    requests = json.loads(Path(f"{prefix}-requests.json").read_text())
    cell_results = {}
    for c, batch in requests.items():
        rows = batch["rows"]
        assert signature(rows) == reference[c]
        assert len(rows) == int(c)
        wall0 = batch["epoch"] - trace_epoch
        def stamp(t):
            return wall0 + round((t - batch["monotonic"]) * 1e9)
        begin = min(stamp(r["first"]) for r in rows)
        end = max(stamp(r["last"]) for r in rows)
        graphs = defaultdict(list)
        for node in conn.execute(
            """select k.start, k.end, s.value, k.gridX, k.gridY, k.gridZ, k.blockX, k.dynamicSharedMemory,
                      k.graphNodeId, k.correlationId, k.streamId, k.graphNodeId >> 32
               from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName
               where k.start >= ? and k.end <= ? and k.graphNodeId > 0 order by k.start""", (begin, end)
        ):
            graphs[node[9:]].append(node[:9])
        widths = Counter()
        shapes = defaultdict(list)
        expected = {
            "1": "glm_mm16_16_two_stage" if arm.startswith("b") else "glm_mm16_16",
            "8": "glm_mm16_64_narrow" if arm.startswith("b") else "glm_mm16_64",
        }[c]
        for graph in graphs.values():
            width = [k[3] for k in graph if k[2] == "df_stream0"]
            head = [(k[3], k[8]) for k in graph if k[2] == "df_top16_merge"]
            if len(width) != 1 or len(head) != 1:
                continue
            widths[width[0]] += 1
            if width[0] != int(c) * 8:
                continue
            head_rows, merge_node = head[0]
            changed = [k for k in graph if k[2] == expected and k[8] < merge_node]
            if not changed:
                continue
            assert len(changed) == (30 if c == "1" else 20), (arm, c, len(changed))
            key = f"head_rows_{head_rows}"
            shapes[key].append({
                "block_us": (max(k[1] for k in graph) - min(k[0] for k in graph)) / 1000,
                "changed_kernels_us": sum(k[1] - k[0] for k in changed) / 1000,
                "launch_histogram": dict(Counter("x".join(map(str, k[3:8])) for k in changed)),
            })
        assert shapes, (arm, c, widths)
        cell_results[c] = {
            "draft_row_histogram": dict(widths),
            "kernel": expected,
            "speculative": {k: sum(r["speculative"][k] for r in rows) for k in ("drafted", "accepted", "rounds")},
            "by_head_rows": {
                key: {"blocks": len(blocks),
                      "median_block_us": median(b["block_us"] for b in blocks),
                      "median_changed_kernels_us": median(b["changed_kernels_us"] for b in blocks),
                      "launch_histogram": blocks[0]["launch_histogram"]}
                for key, blocks in sorted(shapes.items())
            },
        }
    return cell_results

reference = {c: signature(batch["rows"])
             for c, batch in json.loads(Path("profile-a1-requests.json").read_text()).items()}
data = {arm: read_arm(arm, reference) for arm in arms}
comparison = {}
for c in ("1", "8"):
    cells = [data[arm][c]["by_head_rows"] for arm in arms]
    common = set.intersection(*(set(cell) for cell in cells))
    assert common, (c, cells)
    key = max(sorted(common), key=lambda k: min(cell[k]["blocks"] for cell in cells))
    values = {}
    for metric in ("median_block_us", "median_changed_kernels_us"):
        a1, b1, b2, a2 = (cell[key][metric] for cell in cells)
        values[metric] = {"arms": (a1, b1, b2, a2), "pooled_arm_median_delta_pct": 100 * ((b1 + b2) / (a1 + a2) - 1)}
    comparison[c] = {"matching_shape": key, "blocks_per_arm": [cell[key]["blocks"] for cell in cells], **values}
print(json.dumps({"arms": data, "comparison": comparison}, indent=2))
