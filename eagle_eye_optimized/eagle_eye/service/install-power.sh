#!/bin/bash
set -eu
cd "$(dirname "$0")"
install -d -m755 /usr/local/lib/eagle-eye
install -m644 power.py /usr/local/lib/eagle-eye/power.py
install -m644 eagle-power.service /etc/systemd/system/eagle-power.service
systemctl daemon-reload
systemctl enable eagle-power.service
systemctl restart eagle-power.service
for ((i=0; i<50; i++)); do
    if [[ -S /run/eagle-power/lease ]]; then break; fi
    sleep 0.1
done
test -S /run/eagle-power/lease
systemctl is-active eagle-power.service
