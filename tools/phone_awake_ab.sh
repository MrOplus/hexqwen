#!/system/bin/sh
# Runs on the phone: phone_gated.sh with the device kept fully awake (on battery Android dozes and
# tries to suspend between wakeups, which starves the engine). Saves and restores the screen timeout
# and Doze state. usage: sh phone_awake_ab.sh <same arguments as phone_gated.sh>
cd /data/local/tmp/hexqwen
old_to=$(settings get system screen_off_timeout)
old_idle=$(dumpsys deviceidle enabled)
restore() {
    settings put system screen_off_timeout "$old_to"
    [ "$old_idle" = "1" ] && dumpsys deviceidle enable > /dev/null
    input keyevent KEYCODE_SLEEP
    echo "restored: screen_off_timeout=$(settings get system screen_off_timeout) doze=$(dumpsys deviceidle enabled)"
}
trap restore EXIT INT TERM HUP
settings put system screen_off_timeout 1800000
dumpsys deviceidle disable > /dev/null
input keyevent KEYCODE_WAKEUP
echo "awake: screen_off_timeout=$(settings get system screen_off_timeout) (was $old_to), doze=$(dumpsys deviceidle enabled), battery $(dumpsys battery | grep -m1 level)"
sh phone_gated.sh "$@"
