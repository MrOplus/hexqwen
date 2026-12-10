#!/usr/bin/env python3
"""SPIR-V binary -> C header with a uint32_t array. usage: spv_to_h.py in.spv name out.h"""
import struct
import sys

data = open(sys.argv[1], 'rb').read()
words = struct.unpack('<%dI' % (len(data) // 4), data)
lines = ['// generated from %s' % sys.argv[1].replace('\\', '/'), '#pragma once', '#include <stdint.h>',
         'static const uint32_t %s[%d] = {' % (sys.argv[2], len(words))]
for i in range(0, len(words), 8):
    lines.append('    ' + ', '.join('0x%08x' % w for w in words[i:i + 8]) + ',')
lines.append('};')
open(sys.argv[3], 'w', newline='\n').write('\n'.join(lines) + '\n')
