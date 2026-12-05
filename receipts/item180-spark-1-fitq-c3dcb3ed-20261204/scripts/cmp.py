#!/usr/bin/env python3
"""Item 180: compare 42d29304 vs c3dcb3ed sensitivity + widthmaps (Lasse/Maxrio9 & Niklas Lenz/Nipale-ai)."""
import json, sys, statistics as st, re, collections
R = sys.argv[1]; S = sys.argv[2]
b = json.load(open(f"{S}/sensitivity/sensitivity.json")); c = json.load(open(f"{R}/sens_c3/sensitivity.json"))
out = {"method": {"base": b["method"], "c3": c["method"]}, "units": {"base": len(b["units"]), "c3": len(c["units"])}}
def kl4(doc):
    return {u: float(v.get("4", 0)) for u, v in doc["units"].items()}
kb, kc = kl4(b), kl4(c)
common = sorted(set(kb) & set(kc))
ratios = {u: kc[u] / kb[u] for u in common if kb[u] > 0}
def sub(u): return "mlp" if re.search(r"\.(experts|mlp|shared)", u) else ("head" if u == "head" else "attn")
agg = collections.defaultdict(lambda: [0.0, 0.0])
for u in common:
    agg[sub(u)][0] += kb[u]; agg[sub(u)][1] += kc[u]
out["kl_at_4bit_sum_by_sublayer"] = {k: {"base": round(v[0], 6), "c3": round(v[1], 6), "ratio": round(v[1] / v[0], 4) if v[0] else None} for k, v in agg.items()}
out["kl_at_4bit_total"] = {"base": round(sum(kb[u] for u in common), 6), "c3": round(sum(kc[u] for u in common), 6)}
rs = sorted(ratios.values())
out["unit_ratio_c3_over_base"] = {"median": round(st.median(rs), 4), "p10": round(rs[len(rs)//10], 4), "p90": round(rs[9*len(rs)//10], 4), "min": round(rs[0], 4), "max": round(rs[-1], 4)}
top = sorted(ratios.items(), key=lambda x: x[1])
out["largest_down"] = [(u, round(r, 3)) for u, r in top[:6]]
out["largest_up"] = [(u, round(r, 3)) for u, r in top[-6:]]
# L0/L1 direct cap effect
out["L0L1_kl4"] = {u: {"base": round(kb[u], 5), "c3": round(kc[u], 5)} for u in common if re.match(r"L[01]\.", u)}
lgb, lgc = b.get("layer_gains", {}), c.get("layer_gains", {})
out["layer_gains"] = {l: {"base": round(float(lgb[l]), 4) if not isinstance(lgb[l], dict) else None, "c3": round(float(lgc.get(l, 0)), 4) if not isinstance(lgc.get(l), dict) else None} for l in sorted(lgb, key=int)}
plans = {}
for bpw in ("4.00", "3.50"):
    row = {}
    for n in ("base", "c3"):
        p = json.load(open(f"{R}/plans/{n}_{bpw}.plan.json"))
        wm = json.load(open(f"{R}/plans/{n}_{bpw}.widthmap.json"))
        am = p.get("auto_width_map") or p
        keys = [k for k in am if re.search(r"predicted|kl|bpw|gb|lowbit", k)]
        row[n] = {"summary": {k: am[k] for k in keys if not isinstance(am[k], (dict, list))}, "groups": wm.get("groups", {})}
    gb, gc = row["base"]["groups"], row["c3"]["groups"]
    diff = [k for k in gb if gb.get(k) != gc.get(k)]
    hist = lambda g: dict(collections.Counter(str(v).split(":")[0] for v in g.values()))
    by_sub = collections.Counter(sub(re.sub(r"^(model\.)?(language_model\.)?layers\.(\d+)\.", r"L\3.", k)) for k in diff)
    plans[bpw] = {"base": row["base"]["summary"], "c3": row["c3"]["summary"], "groups": len(gb), "groups_changed": len(diff),
                  "width_hist_base": hist(gb), "width_hist_c3": hist(gc), "changed_by_sublayer": dict(by_sub),
                  "changed_examples": [(k, gb[k], gc.get(k)) for k in diff[:8]]}
out["plans"] = plans
json.dump(out, sys.stdout, indent=1)
