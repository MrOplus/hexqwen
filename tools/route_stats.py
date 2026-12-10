#!/usr/bin/env python3
"""Expert-cache study from a hexqwen --route-log file.

Log lines: "<pos> <layer> <e1> ... <ek>". Expert sizes come from the GGUF header json
(gguf_inspect.py --json), so each (layer, expert) costs its real byte size.

Policies simulated for each cache budget:
  lru     - least-recently-used over (layer, expert) units
  lfu-pin - pin the most frequent units from a warm-up prefix, no eviction afterwards
Reports hit rate (by bytes) and the flash bytes per token that remain.

usage: route_stats.py route.log header.json [--warmup 0.3]
"""
import json
import math
import sys
from collections import Counter, OrderedDict, defaultdict

BLOCK = {"Q8_0": (34, 32), "Q4_K": (144, 256), "Q5_K": (176, 256), "Q6_K": (210, 256),
         "IQ1_S": (50, 256), "IQ1_M": (56, 256), "IQ2_XXS": (66, 256), "IQ2_XS": (74, 256),
         "IQ2_S": (82, 256), "IQ3_XXS": (98, 256), "IQ3_S": (110, 256), "IQ4_XS": (136, 256),
         "F32": (4, 1), "BF16": (2, 1), "F16": (2, 1)}


def expert_bytes(header):
    per_layer = defaultdict(int)
    n_exp = header["kv"]["qwen4exp.expert_count"]
    for t in header["tensors"]:
        if "_exps." in t["name"]:
            layer = int(t["name"].split(".")[1])
            b, e = BLOCK[t["type"]]
            per_layer[layer] += math.prod(t["dims"]) // e * b // n_exp
    return per_layer


def main():
    log = [tuple(map(int, l.split())) for l in open(sys.argv[1]) if l.strip()]
    header = json.load(open(sys.argv[2], encoding="utf-8"))
    warm = 0.3
    if "--warmup" in sys.argv:
        warm = float(sys.argv[sys.argv.index("--warmup") + 1])
    size = expert_bytes(header)
    n_tok = len({r[0] for r in log})
    accesses = [((r[1], e), size[r[1]]) for r in log for e in r[2:]]
    total = sum(b for _, b in accesses)
    uniq = {u for u, _ in accesses}
    print(f"tokens {n_tok}, accesses {len(accesses)}, distinct (layer,expert) {len(uniq)} "
          f"of {len(size) * header['kv']['qwen4exp.expert_count']}")
    print(f"expert bytes per token: {total / n_tok / 1e6:.1f} MB")

    split = int(len(accesses) * warm)
    freq = Counter(u for u, _ in accesses[:split])
    print(f"\n{'cache GB':>8} {'lru hit%':>9} {'lru MB/tok':>11} {'pin hit%':>9} {'pin MB/tok':>11}")
    for gb in [0.5, 1, 2, 3, 3.6, 4, 5, 6, 8, 10]:
        cap = gb * 1e9
        # LRU
        cache, used, hit_b = OrderedDict(), 0, 0
        for u, b in accesses:
            if u in cache:
                cache.move_to_end(u)
                hit_b += b
            else:
                cache[u] = b
                used += b
                while used > cap:
                    _, ob = cache.popitem(last=False)
                    used -= ob
        # frequency pin from warm-up, measured on the rest
        pinned, pu = set(), 0
        for u, _ in freq.most_common():
            if pu + size[u[0]] > cap:
                break
            pinned.add(u)
            pu += size[u[0]]
        rest = accesses[split:]
        pin_hit = sum(b for u, b in rest if u in pinned)
        rest_b = sum(b for _, b in rest) or 1
        rest_tok = max(1, n_tok * (1 - warm))
        print(f"{gb:8.1f} {100 * hit_b / total:8.1f}% {(total - hit_b) / n_tok / 1e6:10.1f} "
              f"{100 * pin_hit / rest_b:8.1f}% {(rest_b - pin_hit) / rest_tok / 1e6:10.1f}")


if __name__ == "__main__":
    main()
