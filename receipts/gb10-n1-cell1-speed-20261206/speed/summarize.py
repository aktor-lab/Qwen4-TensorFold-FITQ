import json, statistics as st
def find(o,k):
    if isinstance(o,dict):
        if k in o: return o[k]
        for v in o.values():
            r=find(v,k)
            if r is not None: return r
    elif isinstance(o,list):
        for v in o:
            r=find(v,k)
            if r is not None: return r
out={}
for mode in ("plain","dflash2"):
    per={}
    for grp,arms in (("stock",("stock","stock2")),("new",("new","new2"))):
        for a in arms:
            r=json.load(open(f"{mode}-{a}.json"))
            pw=find(r,"per_workload")
            for wl,e in pw.items():
                per.setdefault(wl,{}).setdefault(grp,[]).append(e["stream_tok_s"]["c1"])
    out[mode]={wl:{"stock_arms":v["stock"],"new_arms":v["new"],"stock_mean":st.mean(v["stock"]),"new_mean":st.mean(v["new"]),
               "new_vs_stock_pct":round((st.mean(v["new"])/st.mean(v["stock"])-1)*100,2)} for wl,v in per.items()}
print(json.dumps(out,indent=2))
