"""Resolve host launch stacks against the pinned unstripped baseline binary."""
from collections import Counter
import json
import re
from pathlib import Path
import subprocess
import sys

binary = sys.argv[1]
for path in map(Path, sys.argv[2:]):
    launches = Counter()
    malformed = 0
    for line in path.read_text().splitlines():
        if not line.startswith("QMMF "):
            continue
        fields = line.split()
        if len(fields) < 10 or not all(v.isdigit() for v in fields[2:9]):
            malformed += 1
            continue
        _, symbol, gx, gy, gz, m, n, k, sk, *stack = fields
        host = tuple(hex(int(addr, 16) - 4) for addr in stack
                     if re.fullmatch(r"0x[0-9a-f]+", addr) and 0x400000 <= int(addr, 16) < 0x10000000)[:11]
        launches[(symbol, (int(gx), int(gy), int(gz)), (int(m), int(n), int(k), int(sk)), host)] += 1
    assert launches, path
    addrs = sorted({addr for _, _, _, host in launches for addr in host})
    results = subprocess.run(["addr2line", "-f", "-e", binary], input="\n".join(addrs),
                             text=True, capture_output=True, check=True).stdout.splitlines()
    symbols = dict(zip(addrs, zip(results[::2], results[1::2]), strict=True))
    groups = Counter()
    for (symbol, grid, dims, host), count in launches.items():
        callers = []
        for address in host:
            name, source = symbols[address]
            if '/families/flashnext/' in source:
                source = source.split('/zig/src/', 1)[-1].split(' (discriminator', 1)[0]
                callers.append((name, source))
        groups[(symbol, grid, dims, tuple(callers[:4]))] += count
    out = [{"symbol": symbol, "grid": grid, "m_n_k_sk": dims,
            "flashnext_callers": callers, "host_launches": count}
           for (symbol, grid, dims, callers), count in sorted(groups.items())]
    print(json.dumps({"mode": path.parent.name, "launch_count": sum(launches.values()), "malformed_lines": malformed, "groups": out}))
