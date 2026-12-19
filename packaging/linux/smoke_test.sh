#!/usr/bin/env bash
# Starts a built Searchingtih binary and checks that it is still running after 20 seconds
# (an import error or missing Qt library makes it exit at once). Used by CI; set
# QT_QPA_PLATFORM=offscreen on machines without a display.
# Usage: bash packaging/linux/smoke_test.sh dist/Searchingtih/Searchingtih
set -euo pipefail

log="$(mktemp)"
"$1" >"$log" 2>&1 &
pid=$!
sleep 20
if ! kill -0 "$pid" 2>/dev/null; then
    status=0
    wait "$pid" || status=$?
    echo "Searchingtih exited early (status $status):" >&2
    cat "$log" >&2
    sed 's/^/::error::/' "$log" | head -20
    exit 1
fi
kill "$pid" 2>/dev/null || true
wait "$pid" 2>/dev/null || true
cat "$log"
rm -f "$log"
echo "Smoke test passed: still running after 20 s"
