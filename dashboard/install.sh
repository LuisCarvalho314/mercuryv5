#!/bin/bash
# Installs or updates the dashboard: copies it out of the checkout (so branch switches cannot break it) and (re)starts the user service.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"; dst="$HOME/.local/share/cscg-dashboard"; unit="$HOME/.config/systemd/user"
mkdir -p "$dst/static" "$unit" "$HOME/mercury/existing-dashboard"
cp "$src/server.py" "$dst/"; cp "$src"/static/* "$dst/static/"; cp "$src/cscg-dashboard.service" "$unit/"
systemctl --user daemon-reload; systemctl --user enable -q cscg-dashboard; systemctl --user restart cscg-dashboard
for _ in $(seq 40); do curl -fs -o /dev/null http://127.0.0.1:8787/api/meta && { echo "running on http://127.0.0.1:8787"; exit 0; }; sleep .5; done
echo "not answering; see: journalctl --user -u cscg-dashboard"; exit 1
