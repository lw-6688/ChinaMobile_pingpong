#!/bin/bash
# Install the system service first, then activate the matching venue client.
set -euo pipefail
cd "$(dirname "$0")"
if systemctl --user status eagle-eye --no-pager --full | grep -q '[r]eplay.py'; then
    echo '请先结束正在运行的场次。'
    exit 1
fi
sudo bash install-power.sh
if [[ -f pending-maxn/sessions.py && -f pending-maxn/admin.js ]]; then
    install -m644 pending-maxn/sessions.py sessions.py
    install -m644 pending-maxn/admin.js static/admin.js
    rm -f pending-maxn/sessions.py pending-maxn/admin.js
fi
systemctl --user restart eagle-eye
systemctl --user is-active eagle-eye
