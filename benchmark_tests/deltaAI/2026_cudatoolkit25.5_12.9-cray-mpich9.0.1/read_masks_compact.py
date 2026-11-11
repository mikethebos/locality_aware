#!/usr/bin/env python3
"""Parse srun --cpu-bind=verbose output; print runs of consecutive ranks whose
masks are consecutive blocks of CPUs (same width, each starting right after the
previous one ends), one run per line:  <rank range>  <cpu range>  [xN per task]
Non-contiguous masks are printed on their own line as comma-separated ranges."""
import re, sys

PAT = re.compile(r'task\s+(\d+)\s+\d+\s+\[\d+\]:\s+mask\s+(0x[0-9a-fA-F]+)')

def runs(mask):
    v, out, i = int(mask, 16), [], 0
    while v:
        if v & 1:
            if out and out[-1][1] == i - 1:
                out[-1][1] = i
            else:
                out.append([i, i])
        v >>= 1
        i += 1
    return out

def rng(a, b):
    return str(a) if a == b else f"{a}-{b}"

src = open(sys.argv[1]) if len(sys.argv) > 1 else sys.stdin
rows = {}
for line in src:
    m = PAT.search(line)
    if m:
        rows[int(m.group(1))] = runs(m.group(2))

def emit(r0, r1, rs, width=1):
    lo, hi = rs[0][0], rs[-1][1]
    if len(rs) == 1:
        extra = f"  x{width}/task" if width > 1 and r1 > r0 else ""
        print(rng(r0, r1), rng(lo, hi) + extra)
    else:
        print(rng(r0, r1), ",".join(rng(a, b) for a, b in rs))

def flush(c):
    if len(c[2]) == 1:
        w = c[2][0][1] - c[2][0][0] + 1
        emit(c[0], c[1], [[c[2][0][0], c[3][-1][1]]], w)
    else:
        emit(c[0], c[1], c[2])

cur = None  # [first_rank, last_rank, first_runs, last_runs]
for rank in sorted(rows):
    rs = rows[rank]
    if cur and rank == cur[1] + 1 and len(rs) == 1 and len(cur[3]) == 1 \
       and rs[0][1] - rs[0][0] == cur[3][0][1] - cur[3][0][0] \
       and rs[0][0] == cur[3][0][1] + 1:
        cur[1], cur[3] = rank, rs
    else:
        if cur:
            flush(cur)
        cur = [rank, rank, rs, rs]
if cur:
    flush(cur)