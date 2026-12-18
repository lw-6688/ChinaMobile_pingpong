#!/bin/bash
# Install the fixed CPU presets and select NVIDIA's stock closed-loop fan curve.
set -euo pipefail
cd "$(dirname "$0")"
conf=$(readlink -f /etc/nvfancontrol.conf)
status=/var/lib/nvfancontrol/status
backup=/var/lib/eagle-cooling
[[ "$conf" == /etc/nvpower/nvfancontrol/nvfancontrol_p3767_0000.conf ]]
if pgrep -f '[/]eagle_eye/src/replay.py' >/dev/null; then
    echo '请在球桌空闲时运行。'
    exit 1
fi
install -d -m700 "$backup"
if [[ ${1:-} == --restore ]]; then
    test -f "$backup/original.conf"
    target="$backup/original.conf"
else
    grep -Eq '^[[:space:]]*FAN_PROFILE[[:space:]]+cool[[:space:]]' "$conf"
    grep -Eq '^[[:space:]]*FAN_DEFAULT_PROFILE[[:space:]]+(quiet|cool)$' "$conf"
    if [[ ! -f "$backup/original.conf" ]]; then
        cp -p "$conf" "$backup/original.conf"
        if [[ -f "$status" ]]; then cp -p "$status" "$backup/original.status"; fi
    fi
    bash install-power.sh
    target="$backup/cool.conf"
    sed -E 's/^([[:space:]]*FAN_DEFAULT_PROFILE[[:space:]]+)quiet$/\1cool/' "$conf" > "$target"
    grep -Eq '^[[:space:]]*FAN_DEFAULT_PROFILE[[:space:]]+cool$' "$target"
fi
cp -p "$conf" "$backup/before.conf"
rollback() {
    trap - EXIT
    systemctl stop nvfancontrol || true
    cp -p "$backup/before.conf" "$conf"
    rm -f -- "$status"
    systemctl start nvfancontrol
}
trap rollback EXIT
systemctl stop nvfancontrol
install -m644 "$target" "$conf"
rm -f -- "$status"
if [[ ${1:-} == --restore && -f "$backup/original.status" ]]; then
    cp -p "$backup/original.status" "$status"
fi
systemctl start nvfancontrol
sleep 2
systemctl is-active --quiet nvfancontrol
/usr/sbin/nvfancontrol -q
trap - EXIT
