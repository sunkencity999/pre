#!/bin/bash
# ============================================================
#  PRE - terminal chat
#  Double-click this file in Finder, or open the "PRE Terminal"
#  app the installer puts in ~/Applications.
# ============================================================
#
# Opens PRE in this terminal window: the native CLI where it has something to
# run on (PRE's own model in Ollama), otherwise the terminal chat, which talks
# to the PRE server and so uses whatever model PRE is set up with. Both start
# what they need. That choice is made by engine/pre-launch.

cd "$(dirname "$0")" || exit 1

# A window opened from Finder gets a short PATH: add the usual homes of
# Node.js and Ollama.
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"

if [ -x "engine/pre-launch" ]; then
    exec "engine/pre-launch" "$@"
fi
if command -v node >/dev/null 2>&1 && [ -f "web/pre-cli.js" ]; then
    exec node "web/pre-cli.js" "$@"
fi

echo ""
echo "  PRE's terminal chat needs Node.js and the web folder next to this file."
echo "  Run the installer first."
echo ""
echo "  Press any key to close this window..."
read -r -n 1 -s || true
exit 1
