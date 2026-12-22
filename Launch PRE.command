#!/bin/bash
# ============================================================
#  PRE - Personal Reasoning Engine
#  Double-click this file in Finder to launch PRE.
# ============================================================
#
# Starts what the chosen model needs (Ollama for PRE's own model; nothing extra
# for LM Studio or an API endpoint), launches the web server, and opens your
# browser to http://localhost:7749. All of that is done by web/pre-server.sh,
# the same script the login item uses.
# Close this terminal window or press Ctrl+C to stop.

cd "$(dirname "$0")" || exit 1

# A window opened from Finder gets a short PATH: add the usual homes of
# Node.js and Ollama.
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"

clear

echo ""
echo "  PRE - Personal Reasoning Engine"
echo "  ================================"
echo ""

pause_and_exit() {
    echo ""
    echo "  Press any key to close this window..."
    read -r -n 1 -s || true
    exit "$1"
}

if [ ! -f "web/pre-server.sh" ] || [ ! -f "web/server.js" ]; then
    echo "  ERROR: the web folder is missing next to this file. Run the installer first."
    pause_and_exit 1
fi
if [ ! -d "web/node_modules" ]; then
    echo "  ERROR: PRE's packages are not installed yet. Run 'Install PRE.command' first."
    pause_and_exit 1
fi

# --open: opens the browser once the server answers. If PRE is already running
# it only opens the browser and returns here.
bash "web/pre-server.sh" --open
CODE=$?

# 130 / 143: stopped with Ctrl+C or by closing the window, which is the normal way out
if [ "$CODE" -ne 0 ] && [ "$CODE" -ne 130 ] && [ "$CODE" -ne 143 ]; then
    echo ""
    echo "  PRE stopped with an error (see above)."
fi
pause_and_exit "$CODE"
