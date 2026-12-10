#!/usr/bin/env bash
# Compare hexqwen's tokenizer with llama-tokenize on a set of strings.
SRC=/mnt/e/Workspace/temp/hexqwen
MODEL=$SRC/models/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf
LL=$HOME/src/llama.cpp/build/bin
HQ=$HOME/src/hexqwen-build/hexqwen
pass=0; fail=0
while IFS= read -r s; do
    a=$("$LL/llama-tokenize" -m "$MODEL" -p "$s" --ids --log-disable 2>/dev/null | tail -1 | tr -d ' ')
    b=$("$HQ" -m "$MODEL" -p "$s" --tokenize-only 2>/dev/null | tail -1 | tr -d ' ')
    if [ "$a" = "$b" ]; then pass=$((pass+1)); else fail=$((fail+1)); echo "DIFF: [$s]"; echo "  llama: $a"; echo "  ours : $b"; fi
done <<'EOF'
The capital of France is Paris. The capital of Germany is
Here is a short story about a lighthouse keeper who finds a message in a bottle:
Hello, world! It's a nice day, isn't it? I'll go; you'd stay.
def f(x):\n    return x**2  # comment
Numbers: 12345 and 3.14159, plus 1,000,000 items.
Multiple   spaces   and	tabs.
Ünïcödé café naïve résumé — em dash… “quotes”
中文测试，日本語のテキスト。한국어 문장.
emoji 😀🚀 and symbols © ® ™ € £ ¥
<|im_start|>user
Hi there<|im_end|>
EOF
echo "pass $pass fail $fail"
