#!/usr/bin/env python3
"""Compare hexqwen --dump output with llama-eval-callback output.

llama.cpp dumps each graph tensor once for the whole prompt batch (sum over all tokens);
hexqwen dumps per position. For each tensor name, the k-th llama occurrence is compared
with the sum over positions of the k-th hexqwen occurrence at each position.

usage: compare_dumps.py llama_log.txt hexqwen_log.txt [--only-last-pos]
"""
import re
import sys
from collections import defaultdict


def parse_llama(path):
    out = []  # (name, sum)
    cur = None
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"common_debug_cb_eval:\s+(\S+) = \(", line)
        if m:
            cur = m.group(1)
            continue
        m = re.match(r"\s+sum = (\S+)", line)
        if m and cur is not None:
            out.append((cur, float(m.group(1))))
            cur = None
    return out


def parse_ours(path, only_last):
    per_pos = defaultdict(list)  # pos -> [(name, sum, first_vals)]
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"DUMP pos=(\d+) (\S+) n=(\d+) sum=(\S+) sumsq=(\S+) \[(.*)\]", line)
        if m:
            per_pos[int(m.group(1))].append((m.group(2), float(m.group(4)), m.group(6)))
    positions = sorted(per_pos)
    if only_last:
        positions = positions[-1:]
    totals = defaultdict(float)  # (name, k) -> sum over positions
    for p in positions:
        seen = defaultdict(int)
        for name, s, _ in per_pos[p]:
            totals[(name, seen[name])] += s
            seen[name] += 1
    return totals, per_pos


def main():
    llama = parse_llama(sys.argv[1])
    ours, _ = parse_ours(sys.argv[2], "--only-last-pos" in sys.argv)
    seen = defaultdict(int)
    worst = 0.0
    rows = []
    for name, s in llama:
        k = seen[name]
        seen[name] += 1
        if (name, k) not in ours:
            continue
        o = ours[(name, k)]
        rel = abs(o - s) / max(abs(s), 1e-3)
        worst = max(worst, rel)
        rows.append((name, k, s, o, rel))
    for name, k, s, o, rel in rows:
        flag = "  <-- DIFF" if rel > 0.02 else ""
        print(f"{name:<28} #{k}  llama={s:16.6f}  ours={o:16.6f}  rel={rel:9.2e}{flag}")
    print(f"\nmatched {len(rows)} tensors, worst rel diff {worst:.3e}")
    missing = sorted({n for n, _ in llama} - {n for n, _ in ours})
    print("llama tensors with no hexqwen counterpart:", len(missing))


if __name__ == "__main__":
    main()
