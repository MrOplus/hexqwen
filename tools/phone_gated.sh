#!/system/bin/sh
# Runs on the phone: A/B arms of hexqwen, each started from the same thermal state
# (prime-core frequency cap >= GATE_CAP kHz, default 90% of that core's maximum, and skin <= GATE_SKIN C,
# default 40, waiting up to 15 min). GATE_PROMPT / GATE_ARGS change the prompt and extra arguments.
# usage: sh phone_gated.sh N "ENV=.. ENV2=..|label[|binary]" ...   (use X=0 for no env; binary default ./hexqwen)
# The screen is woken before each run (the GPU driver stalls while the display is off).
cd /data/local/tmp/hexqwen
N=$1
shift
F=/sys/devices/system/cpu/cpu7/cpufreq
GATE_CAP=${GATE_CAP:-$(($(cat $F/cpuinfo_max_freq) / 10 * 9))}
GATE_SKIN=${GATE_SKIN:-40}
skin() { dumpsys thermalservice | grep -m1 "mName=SKIN" | sed 's/.*mValue=\([0-9]*\).*/\1/'; }
for arm in "$@"; do
    envs=$(echo "$arm" | cut -d'|' -f1)
    label=$(echo "$arm" | cut -d'|' -f2)
    bin=$(echo "$arm" | cut -d'|' -f3)
    [ -z "$bin" ] && bin=./hexqwen
    w=0
    while [ $w -lt 900 ]; do
        cap=$(cat $F/scaling_max_freq)
        s=$(skin)
        [ "$cap" -ge $GATE_CAP ] && [ "$s" -le $GATE_SKIN ] && break
        sleep 15
        w=$((w + 15))
    done
    input keyevent KEYCODE_WAKEUP
    echo "== $label (waited ${w}s, cap $(cat $F/scaling_max_freq), skin $(skin))"
    env $envs $bin -p "${GATE_PROMPT:-Once upon a time}" -n $N -c 512 $GATE_ARGS 2>&1 | grep -E "^gen:|^experts:|expert misses|speculative|DSP busy|profile|gpu experts|^npu:|^mtp:"
    echo "   after: cap $(cat $F/scaling_max_freq), skin $(skin)"
done
