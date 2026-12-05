"""Summarize Nsight Systems events in the calibrated request's steady decode window."""
import collections
import json
from pathlib import Path
import re
import sqlite3
import sys


def category(name):
    name = name.lower()
    if name.startswith(("dflash", "df2_", "df_")) or "dflash" in name:
        return "DFlash2-specific kernels"
    if re.search(r"gdn|delta|(^|_)tpr(_|$)", name):
        return "GDN and recurrent state"
    if re.search(r"qsa|attn|attention|(^|_)rope|paged_kv", name):
        return "Attention and KV"
    if re.search(r"(^|_)(route|router)(_|[A-Z])|router|moe_topk|moe_logits", name):
        return "MoE routing"
    if "fitq" in name or "trellis" in name:
        return "FITQ matmul, dequant and rotation"
    if re.search(r"ngram|ple_|embed", name):
        return "PLE and embeddings"
    if re.search(r"argmax|softmax|sample|topk|quant_logits|head", name):
        return "Output and sampling"
    if re.search(r"gemm|matmul|gemv", name):
        return "Other matrix kernels"
    return "Other CUDA kernels"


def busy_time(intervals):
    total = end = 0
    for start, stop in sorted(intervals):
        if stop > end:
            total += stop - max(start, end)
            end = stop
    return total


def combine(path):
    arm = path.stem
    trace = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    table_names = {row[0] for row in trace.execute("select name from sqlite_master where type = 'table'")}
    kernel_table = "CUPTI_ACTIVITY_KIND_KERNEL"
    assert kernel_table in table_names, (arm, "missing CUDA kernels")
    ns0 = trace.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()[0]
    batch, = [json.loads(line) for line in path.with_suffix(".speed.raw.jsonl").read_text().splitlines()]
    requests = batch["requests"]
    wall0 = round(batch["start_epoch"] * 1e9) - ns0

    def trace_clock(t):
        return wall0 + round((t - batch["start_monotonic"]) * 1e9)

    first = [trace_clock(r["t_first_tok"]) for r in requests]
    last = [trace_clock(r["t_end"]) for r in requests]
    assert 0 < wall0 < min(first) < max(last)
    phases = {"timed_prefill_to_first_stream": (wall0, min(first)),
              "decode_any_stream": (min(first), max(last)),
              "decode_all_streams": (max(first), min(last))}
    names = {ident: name for ident, name in trace.execute("select id, value from StringIds")}
    columns = {row[1] for row in trace.execute(f"pragma table_info({kernel_table})")}
    graph_node = "graphNodeId" if "graphNodeId" in columns else "null"
    stages = {}
    for phase, (begin, end) in phases.items():
        assert end > begin, (arm, phase, begin, end)
        bounds = (begin, end)
        kernels = trace.execute(f"""select start, end, shortName, {graph_node} from {kernel_table}
                                    where end > ? and start < ?""", bounds)
        groups = collections.Counter()
        counts = collections.Counter()
        totals = collections.Counter()
        graph_kernels = collections.Counter()
        intervals = []
        for start, stop, name_id, node in kernels:
            start, stop = max(begin, start), min(end, stop)
            name = names.get(name_id, str(name_id))
            duration = stop - start
            intervals.append((start, stop))
            counts[name] += 1
            totals[name] += duration
            groups[category(name)] += duration
            graph_kernels[bool(node)] += duration
        assert totals, (arm, phase, "empty CUDA kernel window")
        kernel_sum = totals.total()
        all_device = list(intervals)
        transfer = {}
        for table in sorted(table_names & {"CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"}):
            spans = [(max(s, begin), min(t, end)) for s, t in trace.execute(
                f"select start, end from {table} where end > ? and start < ?", bounds)]
            all_device.extend(spans)
            transfer[table.rsplit("_", 1)[-1].lower()] = {"count": len(spans), "sum_ns": sum(t-s for s,t in spans)}
        apis = collections.defaultdict(lambda: [0, 0])
        for table in sorted(table_names & {"CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"}):
            for start, stop, name_id in trace.execute(
                f"select start, end, nameId from {table} where end > ? and start < ?", bounds
            ):
                name = names.get(name_id, str(name_id))
                if re.search(r"Launch|Graph|Synchronize|Memcpy|Memset", name):
                    apis[name][0] += 1
                    apis[name][1] += min(stop, end) - max(start, begin)
        stages[phase] = {
            "duration_ns": end - begin,
            "kernel_busy_ns": busy_time(intervals),
            "device_busy_ns": busy_time(all_device),
            "kernel_sum_ns": kernel_sum,
            "graph_kernel_sum_ns": graph_kernels[True] if graph_node != "null" else None,
            "kernel_count": counts.total(),
            "kernel_groups_ns": dict(groups.most_common()),
            "top_kernels": [{"kernel": name, "count": counts[name], "sum_ns": ns}
                            for name, ns in totals.most_common(30)],
            "transfers": transfer,
            "cuda_apis": dict(sorted(apis.items(), key=lambda row: -row[1][1])),
        }
    log = path.with_suffix(".server.log").read_text()
    draft_calls = [
        {"time_ns": int(t) * 1_000_000 - ns0, "streams": int(c), "plain": bool(int(p))}
        for t, c, p in re.findall(r"dflash2 draft call: t (\d+) streams (\d+) mean context \d+ plain (\d+)", log)
    ]
    verify_calls = [
        {"time_ns": int(t) * 1_000_000 - ns0, "windows": int(c), "rows": int(rows)}
        for t, c, rows in re.findall(r"verify pass: t (\d+) windows (\d+) rows (\d+)", log)
    ]
    begin, end = phases["decode_all_streams"]
    drafts = [data for data in draft_calls if begin <= data["time_ns"] <= end]
    verifies = [data for data in verify_calls if begin <= data["time_ns"] <= end]
    return {"arm": arm, "prompt_tokens": [r["prompt_tokens"] for r in requests],
            "steady_draft_width_histogram": dict(collections.Counter(d["streams"] for d in drafts)),
            "steady_verify_rows_histogram": dict(collections.Counter(d["rows"] for d in verifies)),
            "steady_verify_width_histogram": dict(collections.Counter(d["windows"] for d in verifies)),
            "stages": stages}


if __name__ == "__main__":
    print(json.dumps({path.stem: combine(path) for path in map(Path, sys.argv[1:])}, indent=2))
