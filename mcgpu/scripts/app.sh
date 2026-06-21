#!/usr/bin/env bash
# Launch mcgpu in Chrome kiosk mode with a temp profile dir.
# Kiosk: no browser chrome, no keyboard accelerators (Ctrl+T/N/W, F5, F11
# etc. all suppressed). Close via Alt+F4 (OS-level, not Chrome) or pkill.
# ponytail: was --app which still honored Chrome accel keys → accidental
# Ctrl+W closed the window mid-session. Kiosk is simpler than Electron +
# Keyboard Lock API for "block all shortcuts" ask.
set -e
cd "$(dirname "$0")/.."

vite &
VITE_PID=$!
sleep 1

TEMP_WIN=$(cmd.exe /c "echo %TEMP%" 2>/dev/null | tr -d '\r')
[ -z "$TEMP_WIN" ] && TEMP_WIN="C:\\Users\\$USER\\AppData\\Local\\Temp"

mkdir -p "$TEMP_WIN/mcgpu-chrome-profile" 2>/dev/null || true

# bug_hunt_19: chrome already running with this profile → new chrome.exe
# invocation just opens a tab in existing instance, ignores --kiosk. Kill
# any chrome processes whose command line mentions our profile dir first.
# ponytail: powershell Win32_Process filter beats wmic (deprecated) and
# taskkill /F (too broad — would nuke user's normal Chrome).
powershell.exe -NoProfile -Command \
  "Get-CimInstance Win32_Process -Filter \"Name='chrome.exe'\" | " \
  "Where-Object { \$_.CommandLine -like '*mcgpu-chrome-profile*' } | " \
  "Invoke-CimMethod -MethodName Terminate" 2>/dev/null || true

trap 'kill $VITE_PID 2>/dev/null' EXIT

'/mnt/c/Program Files/Google/Chrome/Application/chrome.exe' \
    --kiosk \
    http://localhost:5173 \
    --user-data-dir="$TEMP_WIN\\mcgpu-chrome-profile" \
    --no-default-browser-check \
    --no-first-run \
    --disable-extensions \
    --disable-pinch \
<<<<<<< HEAD
    --overscroll-history-navigation=0 \
    --wm-window-angles-disabled
=======
    --overscroll-history-navigation=0
>>>>>>> 4906741 (fix(noise): PCG hash + 16-grad Perlin table, F3 overlay)

