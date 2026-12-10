#!/usr/bin/env python3
"""Dump GGUF metadata and tensor table from a local file or an HTTP(S) URL.

For URLs only the header is fetched (HTTP range requests), so a 15 GB model
can be inspected by downloading a few MB.

usage: gguf_inspect.py <path-or-url> [--json out.json] [--kv-only]
"""
import json
import struct
import sys
import urllib.request

GGUF_TYPES = {  # value types for metadata
    0: "u8", 1: "i8", 2: "u16", 3: "i16", 4: "u32", 5: "i32", 6: "f32",
    7: "bool", 8: "str", 9: "arr", 10: "u64", 11: "i64", 12: "f64",
}
SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
          7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

# ggml tensor types (subset is enough for naming; unknown ids are printed raw)
GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
    9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
    15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
    20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16",
    26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0",
    35: "TQ2_0", 39: "MXFP4",
}


class Reader:
    """Sequential reader over a file or an HTTP resource fetched in chunks."""

    CHUNK = 4 << 20

    def __init__(self, src):
        self.src = src
        self.is_url = src.startswith(("http://", "https://"))
        self.buf = b""
        self.base = 0  # file offset of buf[0]
        self.pos = 0
        self.f = None if self.is_url else open(src, "rb")

    def _fill(self, need_end):
        while self.base + len(self.buf) < need_end:
            start = self.base + len(self.buf)
            if self.is_url:
                req = urllib.request.Request(
                    self.src,
                    headers={"Range": f"bytes={start}-{start + self.CHUNK - 1}",
                             "User-Agent": "gguf-inspect/0.1"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
            else:
                self.f.seek(start)
                data = self.f.read(self.CHUNK)
            if not data:
                raise EOFError("unexpected end of GGUF header")
            self.buf += data

    def read(self, n):
        self._fill(self.pos + n)
        off = self.pos - self.base
        out = self.buf[off:off + n]
        self.pos += n
        return out

    def unpack(self, fmt):
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def string(self):
        n = self.unpack("<Q")
        return self.read(n).decode("utf-8", errors="replace")


def read_value(r, t):
    if t in SCALAR:
        return r.unpack(SCALAR[t])
    if t == 8:
        return r.string()
    if t == 9:
        et = r.unpack("<I")
        n = r.unpack("<Q")
        return [read_value(r, et) for _ in range(n)]
    raise ValueError(f"unknown gguf value type {t}")


def parse(src):
    r = Reader(src)
    if r.read(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    version = r.unpack("<I")
    n_tensors = r.unpack("<Q")
    n_kv = r.unpack("<Q")
    kv = {}
    for _ in range(n_kv):
        key = r.string()
        t = r.unpack("<I")
        kv[key] = read_value(r, t)
    tensors = []
    for _ in range(n_tensors):
        name = r.string()
        nd = r.unpack("<I")
        dims = [r.unpack("<Q") for _ in range(nd)]
        tt = r.unpack("<I")
        off = r.unpack("<Q")
        tensors.append({"name": name, "dims": dims,
                        "type": GGML_TYPES.get(tt, f"type{tt}"), "offset": off})
    align = kv.get("general.alignment", 32)
    data_start = (r.pos + align - 1) // align * align
    return {"version": version, "kv": kv, "tensors": tensors,
            "data_start": data_start}


def short(v):
    if isinstance(v, list):
        if len(v) > 8:
            return f"[{len(v)} items: {v[:4]!r} ...]"
        return repr(v)
    return repr(v)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    src = sys.argv[1]
    info = parse(src)
    print(f"GGUF v{info['version']}  tensors={len(info['tensors'])}  "
          f"data_start={info['data_start']}")
    print("\n== metadata ==")
    for k, v in info["kv"].items():
        print(f"{k} = {short(v)}")
    if "--kv-only" not in sys.argv:
        print("\n== tensors ==")
        for t in info["tensors"]:
            print(f"{t['name']:<48} {t['type']:<8} {t['dims']}")
    if "--json" in sys.argv:
        out = sys.argv[sys.argv.index("--json") + 1]
        slim = dict(info)
        slim["kv"] = {k: (v if not (isinstance(v, list) and len(v) > 64)
                          else f"<{len(v)} items>") for k, v in info["kv"].items()}
        with open(out, "w", encoding="utf-8") as f:
            json.dump(slim, f, indent=1)
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
