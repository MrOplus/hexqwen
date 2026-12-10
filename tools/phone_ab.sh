#!/usr/bin/env bash
# A/B benchmark on the phone with a thermal cooldown before each run (Git Bash on Windows).
#   tools/phone_ab.sh "<label>|<extra args>" ...
export MSYS_NO_PATHCONV=1
A="/d/AndroidSDK/platform-tools/adb.exe ${ADB_SERIAL:+-s $ADB_SERIAL}"
IDS=${IDS:-8160,369,264,2716,3255,883,264,324,55965,51624,852,13325,264,1876,303,264,16002,25}
N=${N:-64}
MAXT=${MAXT:-45000}
for cfg in "$@"; do
    label=${cfg%%|*}
    extra=${cfg#*|}
    envs=""
    case "$extra" in ENV:*) envs=${extra#ENV:}; envs=${envs%%;*}; extra=${extra#*;};; esac
    while :; do
        t=$($A shell 'cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | sort -n | tail -1' | tr -d '\r')
        # the phone caps the big cores (skin/battery temperature limit, not visible on the chip sensors):
        # also wait until the prime core's frequency cap is back near its hardware maximum
        f=$($A shell 'cat /sys/devices/system/cpu/cpu7/cpufreq/scaling_max_freq' | tr -d '')
        fmax=$($A shell 'cat /sys/devices/system/cpu/cpu7/cpufreq/cpuinfo_max_freq' | tr -d '')
        [ "$t" -lt "$MAXT" ] && [ "$f" -ge $((fmax * 95 / 100)) ] && break
        sleep 15
    done
    echo "== $label (start temp ${t}, cpu7 cap ${f})"
    $A shell "cd /data/local/tmp/hexqwen && ADSP_LIBRARY_PATH=/data/local/tmp/hexqwen/npu $envs ./hexqwen -m models/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf -i $IDS -n $N -c 1024 --dense-ram --io 8 $extra 2>&1 | grep -E 'npu:|prompt:|gen:|profile|deltanet ms|experts:|prediction' | sed 's/^GEN.*gen:/gen:/'"
done
