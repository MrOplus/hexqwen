#!/usr/bin/env bash
# Run a few chat prompts on the phone and collect the answers + speed lines in build/demo_outputs.txt.
export MSYS_NO_PATHCONV=1
A="/d/AndroidSDK/platform-tools/adb.exe ${ADB_SERIAL:+-s $ADB_SERIAL}"
OUT=${OUT:-build/demo_outputs.txt}
: > "$OUT"
while IFS= read -r q; do
    [ -z "$q" ] && continue
    while :; do
        t=$($A shell 'cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | sort -n | tail -1' < /dev/null | tr -d '\r')
        [ "$t" -lt 52000 ] && break
        sleep 15
    done
    echo "### $q" >> "$OUT"
    $A shell "cd /data/local/tmp/hexqwen && ADSP_LIBRARY_PATH=\$PWD/npu ./hexqwen -m models/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf --chat -p \"$q\" -n 300 -c 2048 --dense-ram --stream-experts 3.0 --npu \$PWD/npu 2>&1" < /dev/null \
        | grep -vE '^(expert cache|hexqwen:|dense weights|npu: [0-9]+ tensors|npu: dspqueue|prompt tokens|profile|  deltanet|expert prediction)' >> "$OUT"
    echo >> "$OUT"
done <<'EOF'
Write a Python function that checks whether a string is a palindrome, ignoring case and spaces.
A farmer has 17 sheep. All but 9 run away. How many sheep are left? Explain briefly.
Translate to French: The phone is running a thirty-five billion parameter model.
EOF
cat "$OUT"
