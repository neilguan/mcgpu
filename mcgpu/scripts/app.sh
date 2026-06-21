#!/usr/bin/env bash
# Launch mcgpu in Chrome --app mode with a temp profile dir.
# ponytail: resolves Windows %TEMP% at runtime so the Chrome profile path
# isn't hardcoded to a specific user. Falls back to $LOCALAPPDATA\\Temp.
set -e
cd "$(dirname "$0")/.."

vite &
VITE_PID=$!
sleep 1

TEMP_WIN=$(cmd.exe /c "echo %TEMP%" 2>/dev/null | tr -d '\r')
[ -z "$TEMP_WIN" ] && TEMP_WIN="C:\\Users\\$USER\\AppData\\Local\\Temp"

mkdir -p "$TEMP_WIN/mcgpu-chrome-profile" 2>/dev/null || true

trap 'kill $VITE_PID 2>/dev/null' EXIT

'/mnt/c/Program Files/Google/Chrome/Application/chrome.exe' \
    --app=http://localhost:5173 \
    --user-data-dir="$TEMP_WIN\\mcgpu-chrome-profile" \
    --no-default-browser-check \
    --no-first-run \
    --disable-extensions

