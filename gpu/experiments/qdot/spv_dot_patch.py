#!/usr/bin/env python3
# Rewrites the placeholder integer ops of the quantized-activation shaders into packed 4x8-bit dot
# products (SPV_KHR_integer_dot_product), which the NDK's glslc cannot emit from GLSL:
#   int % int (OpSMod) -> OpSDotKHR   (4 signed bytes . 4 signed bytes)
#   int / int (OpSDiv) -> OpSUDotKHR  (4 signed bytes . 4 unsigned bytes)
# usage: spv_dot_patch.py in.spvasm out.spvasm   (text from spirv-dis; reassemble with spirv-as)
import re
import sys

src, dst = sys.argv[1], sys.argv[2]
out, n, ext_done = [], 0, False
for l in open(src).read().split("\n"):
    m = re.match(r"(\s*%\S+ = )OpS(Mod|Div)( %\S+ %\S+ %\S+)\s*$", l)
    if m:
        n += 1
        l = m.group(1) + ("OpSDotKHR" if m.group(2) == "Mod" else "OpSUDotKHR") + m.group(3) + " PackedVectorFormat4x8BitKHR"
    s = l.strip()
    if not ext_done and (s.startswith("OpExtension") or s.startswith("%1 = OpExtInstImport") or s.startswith("OpExtInstImport") or s.startswith("OpMemoryModel") or re.match(r"%\S+ = OpExtInstImport", s)):
        out.append("OpCapability DotProductKHR")
        out.append("OpCapability DotProductInput4x8BitPackedKHR")
        out.append('OpExtension "SPV_KHR_integer_dot_product"')
        ext_done = True
    out.append(l)
if not ext_done:
    sys.exit("spv_dot_patch: nothing to patch in " + src)
open(dst, "w").write("\n".join(out))
