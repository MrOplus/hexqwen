#!/usr/bin/env python3
"""Per-layer expert cache eviction policies on recorded routing logs (--route-log format:
"<pos> <layer> <e1> ... <e8>"). The engine's GPU-build cache has a fixed number of slots per layer.
Policies: lru, lfu (decayed counts), lru2 (evict the slot whose 2nd-last use is oldest), arc-lite (2Q).
usage: sim_eviction.py <route log> [slots ...]"""
import sys
from collections import OrderedDict, defaultdict


def load(path):
    seq = []
    for line in open(path):
        p = line.split()
        if len(p) >= 10:
            seq.append((int(p[1]), list(map(int, p[2:10]))))
    return seq


def run(seq, slots, policy):
    hits = tot = 0
    caches = defaultdict(OrderedDict)   # layer -> expert -> meta
    freq = defaultdict(lambda: defaultdict(float))
    hist = defaultdict(dict)            # layer -> expert -> (last, prev)
    clock = 0
    for layer, experts in seq:
        clock += 1
        c = caches[layer]
        for e in experts:
            tot += 1
            f = freq[layer]
            f[e] = f[e] * 0.999 + 1.0
            last, prev = hist[layer].get(e, (-1, -1))
            hist[layer][e] = (clock, last)
            if e in c:
                hits += 1
                c.move_to_end(e)
                continue
            if len(c) >= slots:
                pinned = set(experts)   # the current layer's experts are in use
                if policy == 'lru':
                    victim = next(x for x in c if x not in pinned)
                elif policy == 'lfu':
                    victim = min((x for x in c if x not in pinned), key=lambda x: f[x])
                elif policy == 'lru2':
                    victim = min((x for x in c if x not in pinned), key=lambda x: hist[layer][x][1])
                elif policy == 'lfu+lru':  # low frequency first, ties by recency (decayed counts)
                    order = {x: i for i, x in enumerate(c)}
                    victim = min((x for x in c if x not in pinned), key=lambda x: (round(f[x], 1), order[x]))
                del c[victim]
            c[e] = True
    return hits / max(tot, 1)


def main():
    seq = load(sys.argv[1])
    sizes = [int(s) for s in sys.argv[2:]] or [50, 74, 100]
    print(f"{sys.argv[1]}: {len(seq)} layer steps")
    for s in sizes:
        print(f"  {s:3d} slots/layer: " + "  ".join(f"{p} {100 * run(seq, s, p):.1f}%" for p in ('lru', 'lfu', 'lru2', 'lfu+lru')))


if __name__ == '__main__':
    main()
