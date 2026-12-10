#!/usr/bin/env bash
# Expert cache buffer reuse must not change results: tiny cache (constant eviction), pool vs no pool.
SRC=/mnt/e/Workspace/temp/hexqwen
MODEL=$SRC/models/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf
IDS=760,6511,314,9338,369,11751,13,561,6511,314,9564,369
for e in X=0 HQ_EC_NOPOOL=1 HQ_EC_ARENA=1; do
    echo "$e: $(env $e OMP_NUM_THREADS=16 "$HOME/src/hexqwen-build/hexqwen" -m "$MODEL" -i "$IDS" -n 5 -c 512 --batch 1 --stream-experts 1.0 2>&1 | grep -E '^GEN|^experts:|arena' | tr '\n' ' ')"
done
