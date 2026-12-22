#!/bin/bash
# PRE Desktop.app without the native window: used as the app's program on a
# Mac where the Swift compiler is not installed. It starts PRE if needed and
# opens the GUI in the default browser (web/pre-open.js does both).
# The installer writes PRE's folder into Contents/Resources/pre-home.

HERE="$(cd "$(dirname "$0")" && pwd)"
PRE_HOME="${PRE_HOME:-$(cat "$HERE/../Resources/pre-home" 2>/dev/null)}"

# An app opened from the Dock gets a short PATH: add the usual homes of Node.js.
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"

if [ "${1:-}" = "--print-paths" ]; then
    echo "pre-home: $PRE_HOME"
    [ -f "$PRE_HOME/web/pre-open.js" ] && echo "launcher: $PRE_HOME/web/pre-open.js (found)" && exit 0
    echo "launcher: $PRE_HOME/web/pre-open.js (missing)"
    exit 1
fi

problem() {
    /usr/bin/osascript -e "display alert \"PRE\" message \"$1\"" >/dev/null 2>&1
    exit 1
}

[ -n "$PRE_HOME" ] && [ -f "$PRE_HOME/web/pre-open.js" ] || problem "PRE was not found where this app expects it. Run the PRE installer again."
command -v node >/dev/null 2>&1 || problem "Node.js was not found. Run the PRE installer again."

# The native window app is this very bundle here, so ask for the browser
exec node "$PRE_HOME/web/pre-open.js" gui --browser
