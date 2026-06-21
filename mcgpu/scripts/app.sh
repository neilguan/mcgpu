#!/usr/bin/env bash
# Launch mcgpu in Chrome app mode with a temp profile dir.
# ponytail: was --kiosk which suppresses browser UI but also blocks devtools
# (bug_hunt_24: blue screen with no way to see console errors). Reverted to
# --app so DevTools open via F12 or right-click → Inspect. accel keys
# (Ctrl+D, Ctrl+T) still blocked via Keyboard Lock API in main.ts.
set -e
cd "$(dirname "$0")/.."

vite &
VITE_PID=$!
sleep 1

TEMP_WIN=$(cmd.exe /c "echo %TEMP%" 2>/dev/null | tr -d '\r')
[ -z "$TEMP_WIN" ] && TEMP_WIN="C:\\Users\\$USER\\AppData\\Local\\Temp"

mkdir -p "$TEMP_WIN/mcgpu-chrome-profile" 2>/dev/null || true

# bug_hunt_19: chrome already running with this profile → new chrome.exe
# invocation just opens a tab in existing instance, ignores --app. Kill
# any chrome processes whose command line mentions our profile dir first.
powershell.exe -NoProfile -Command \
  "Get-CimInstance Win32_Process -Filter \"Name='chrome.exe'\" | " \
  "Where-Object { \$_.CommandLine -like '*mcgpu-chrome-profile*' } | " \
  "Invoke-CimMethod -MethodName Terminate" 2>/dev/null || true

trap 'kill $VITE_PID 2>/dev/null' EXIT

'/mnt/c/Program Files/Google/Chrome/Application/chrome.exe' \
    --app=http://localhost:5173 \
    --user-data-dir="$TEMP_WIN\\mcgpu-chrome-profile" \
    --no-default-browser-check \
    --no-first-run \
    --disable-extensions \
    --disable-pinch \
    --overscroll-history-navigation=0 \
    --auto-open-devtools-for-tabs

