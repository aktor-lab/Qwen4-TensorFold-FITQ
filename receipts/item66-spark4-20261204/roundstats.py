import re,sys
rows=[]
for l in open(sys.argv[1]):
    m=re.search(r"done \S+ prompt=(\d+).*tokens=(\d+).*rounds=(\d+) accepted=(\d+)/(\d+)",l)
    if m: rows.append(tuple(map(int,m.groups())))
rows=[r for r in rows if r[0]>8000]
tok=sum(r[1] for r in rows); rnd=sum(r[2] for r in rows); acc=sum(r[3] for r in rows); prop=sum(r[4] for r in rows)
if rnd and prop:
    print(f"requests={len(rows)} tokens/round={tok/rnd:.3f} accepted/proposed={acc}/{prop}={acc/prop:.3f}")
else:
    print(f"requests={len(rows)} rnd={rnd} prop={prop}")
