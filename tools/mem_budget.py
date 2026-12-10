#!/usr/bin/env python3
"""Memory budget for a GGUF dump produced by gguf_inspect.py --json.

Splits bytes into: always-resident (dense/shared, touched every token),
routed experts (only expert_used_count of expert_count touched per token),
embedding table (one row per token), and the MTP head.

usage: mem_budget.py header.json [--skip-mtp]
"""
import json
import math
import re
import sys
from collections import defaultdict

# bytes per block, elements per block
BLOCK = {
    "F32": (4, 1), "F16": (2, 1), "BF16": (2, 1),
    "Q4_0": (18, 32), "Q4_1": (20, 32), "Q5_0": (22, 32), "Q5_1": (24, 32),
    "Q8_0": (34, 32), "Q2_K": (84, 256), "Q3_K": (110, 256), "Q4_K": (144, 256),
    "Q5_K": (176, 256), "Q6_K": (210, 256), "IQ1_S": (50, 256), "IQ1_M": (56, 256),
    "IQ2_XXS": (66, 256), "IQ2_XS": (74, 256), "IQ2_S": (82, 256),
    "IQ3_XXS": (98, 256), "IQ3_S": (110, 256), "IQ4_NL": (18, 32), "IQ4_XS": (136, 256),
}


def nbytes(t):
    n = math.prod(t["dims"])
    b, e = BLOCK[t["type"]]
    return n // e * b


def main():
    info = json.load(open(sys.argv[1], encoding="utf-8"))
    kv = info["kv"]
    arch = kv["general.architecture"]
    n_exp = kv[f"{arch}.expert_count"]
    n_used = kv[f"{arch}.expert_used_count"]
    n_layers = kv[f"{arch}.block_count"]
    n_mtp = kv.get(f"{arch}.nextn_predict_layers", 0)
    mtp_layers = set(range(n_layers - n_mtp, n_layers))

    cat = defaultdict(int)
    per_type = defaultdict(int)
    expert_layer_bytes = {}
    for t in info["tensors"]:
        b = nbytes(t)
        per_type[t["type"]] += b
        m = re.match(r"blk\.(\d+)\.", t["name"])
        layer = int(m.group(1)) if m else None
        if layer in mtp_layers:
            cat["mtp_layer"] += b
        elif "_exps." in t["name"]:
            cat["experts_routed"] += b
            expert_layer_bytes[layer] = expert_layer_bytes.get(layer, 0) + b
        elif t["name"] == "token_embd.weight":
            cat["token_embd"] += b
        elif t["name"] == "output.weight":
            cat["lm_head"] += b
        else:
            cat["dense_other"] += b

    GB = 1e9
    total = sum(cat.values())
    print(f"arch={arch} layers={n_layers} (mtp={n_mtp}) experts={n_used}/{n_exp}")
    print(f"total tensor bytes in this shard: {total/GB:.2f} GB\n")
    for k in ["dense_other", "lm_head", "token_embd", "experts_routed", "mtp_layer"]:
        print(f"  {k:<16} {cat[k]/GB:7.2f} GB")

    exp = cat["experts_routed"]
    one_expert = exp / n_exp  # summed over layers: one expert id in every layer
    per_tok_exp = exp * n_used / n_exp
    row = cat["token_embd"] / kv["tokenizer.ggml.tokens"].__len__() if isinstance(
        kv["tokenizer.ggml.tokens"], list) else 0
    print("\nper-token reads (decode, no cache):")
    print(f"  dense_other + lm_head      {(cat['dense_other'] + cat['lm_head'])/GB:6.3f} GB")
    print(f"  routed experts ({n_used}/{n_exp})     {per_tok_exp/GB:6.3f} GB")
    print(f"  avg bytes per (layer,expert): {exp/(n_exp*len(expert_layer_bytes))/1e6:.2f} MB")

    must = cat["dense_other"] + cat["lm_head"]
    print("\nresident plan (token_embd streamed by row, MTP skipped):")
    print(f"  must-resident dense+lm_head: {must/GB:.2f} GB")
    for ram in (5.0, 6.0, 7.0):
        cache = max(0.0, ram * GB - must - 0.6 * GB)  # 0.6 GB: KV/state/activations/runtime
        frac = min(1.0, cache / exp)
        print(f"  RAM {ram:.0f} GB -> expert cache {cache/GB:5.2f} GB = {frac*100:5.1f}% of experts")

    print("\nbytes by quant type:")
    for k, v in sorted(per_type.items(), key=lambda x: -x[1]):
        print(f"  {k:<8} {v/GB:6.2f} GB")


if __name__ == "__main__":
    main()
