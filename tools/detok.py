#!/usr/bin/env python3
"""Decode token ids with the GGUF vocab (GPT-2 byte-level BPE).

usage: detok.py model.gguf "id id id ..."
"""
import sys

sys.path.insert(0, __file__.rsplit("\\", 1)[0].rsplit("/", 1)[0])
from gguf_inspect import parse  # noqa: E402


def byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def main():
    info = parse(sys.argv[1])
    vocab = info["kv"]["tokenizer.ggml.tokens"]
    dec = byte_decoder()
    ids = [int(t) for t in sys.argv[2].replace(",", " ").split()]
    out = bytearray()
    for i in ids:
        tok = vocab[i]
        if tok.startswith("<|") and tok.endswith("|>"):
            out += tok.encode()
            continue
        for ch in tok:
            out.append(dec.get(ch, ord("?")))
    print(out.decode("utf-8", errors="replace"))


if __name__ == "__main__":
    main()
