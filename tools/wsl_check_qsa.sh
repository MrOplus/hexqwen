#!/usr/bin/env bash
# QSA check: greedy continuation of a >2048-token prompt, llama.cpp vs hexqwen (QSA on / off).
SRC=/mnt/e/Workspace/temp/hexqwen
M=$SRC/models/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf
P="$(cat $SRC/build/long_prompt.txt)"
N=${N:-16}
OUT=$HOME/src/hexqwen-val/qsa
mkdir -p $OUT
echo "== llama.cpp"
[ -s $OUT/llama.txt ] || (time ~/src/llama.cpp/build/bin/llama-simple -m "$M" -n $N "$P" > $OUT/llama.txt 2> $OUT/llama.err) 2>&1 | grep real
tail -c 400 $OUT/llama.txt; echo
for e in HQ_QSA=1 X=0; do
    echo "== hexqwen $e"
    (time env $e OMP_NUM_THREADS=16 $HOME/src/hexqwen-build/hexqwen -m "$M" -p "$P" -n $N -c 4096 > $OUT/hq_$e.txt 2> $OUT/hq_$e.err) 2>&1 | grep real
    tail -c 400 $OUT/hq_$e.txt; echo
    grep -E "prompt tokens \(|qsa:" $OUT/hq_$e.err | cut -c1-60
done
