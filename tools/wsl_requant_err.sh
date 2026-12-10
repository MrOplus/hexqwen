#!/usr/bin/env bash
set -e
cd /mnt/e/Workspace/temp/hexqwen
gcc -O2 -Isrc tools/requant_err.c src/gguf.c src/quants.c -lm -o /tmp/requant_err
/tmp/requant_err models/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf
