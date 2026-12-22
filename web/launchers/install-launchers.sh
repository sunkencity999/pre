#!/bin/bash
# install-launchers.sh - put PRE's app icons where this system looks for apps.
#
#   macOS   ~/Applications/PRE Desktop.app    the GUI in a window of its own (Dock icon;
#                                             right-click the icon for Terminal Chat)
#           ~/Applications/PRE Terminal.app   the terminal chat, in Terminal
#   Linux   "PRE" and "PRE Terminal" in the app launcher, with their icons
#           (~/.local/share/applications, ~/.local/share/icons/hicolor)
#
# Opening PRE from its icon starts it if it is not running, and switches to its
# window if it is (web/pre-open.js). Windows has install-launchers.ps1.
#
#   install-launchers.sh               install or refresh
#   install-launchers.sh --uninstall   remove what this script installs
#   install-launchers.sh --quiet       print nothing but errors
#
# For tests and unusual setups: PRE_APPS_DIR (macOS, default ~/Applications),
# XDG_DATA_HOME (Linux, default ~/.local/share), PRE_LAUNCHER_NODE (the node
# program the Linux entries start; default: the one on PATH),
# PRE_LAUNCHERS_NO_REGISTER=1 (macOS: do not tell the system about the apps),
# PRE_LAUNCHERS_OS=Linux|Darwin (write that system's files whatever this one is).
#
# Must stay bash 3.2 compatible (macOS).

set -u

HERE="$(cd "$(dirname "$0")" && pwd)"
WEB_DIR="$(cd "$HERE/.." && pwd)"
ROOT_DIR="$(cd "$WEB_DIR/.." && pwd)"
ICON_DIR="$WEB_DIR/public/icons"

UNINSTALL=false
QUIET=false
for arg in "$@"; do
    case "$arg" in
        --uninstall) UNINSTALL=true ;;
        --quiet) QUIET=true ;;
        --help|-h) sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "install-launchers: unknown argument $arg" >&2; exit 2 ;;
    esac
done

say() { [ "$QUIET" = true ] || echo "$@"; }
fail() { echo "install-launchers: $*" >&2; exit 1; }

# ── macOS ────────────────────────────────────────────────────────────────────

LSREGISTER="/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"

# Tell Finder and the Dock about an app (and its new icon) now, not at next login.
# PRE_LAUNCHERS_NO_REGISTER=1 leaves the system's app list alone (tests).
register_app() {
    touch "$1" 2>/dev/null || true
    [ "${PRE_LAUNCHERS_NO_REGISTER:-}" = "1" ] && return 0
    [ -x "$LSREGISTER" ] && "$LSREGISTER" -f "$1" >/dev/null 2>&1 || true
}

install_macos() {
    local apps="${PRE_APPS_DIR:-$HOME/Applications}"
    [ -n "$apps" ] || fail "no folder to install the apps into"
    local gui="$apps/PRE Desktop.app"
    local term="$apps/PRE Terminal.app"

    if [ "$UNINSTALL" = true ]; then
        rm -rf "$gui" "$term"
        say "  Removed PRE Desktop.app and PRE Terminal.app from $apps"
        return 0
    fi

    local src="$ROOT_DIR/engine/PRE Desktop.app"
    local native="$src/Contents/MacOS/pre-desktop"
    local swift_src="$ROOT_DIR/engine/pre-desktop.swift"
    [ -f "$src/Contents/Info.plist" ] || fail "$src is incomplete"
    [ -f "$src/Contents/Resources/AppIcon.icns" ] || fail "the macOS icon is missing from $src"

    # The native window is compiled from engine/pre-desktop.swift. Build it when
    # it is missing or older than its source and the compiler is installed
    # (xcode-select: the swiftc in /usr/bin is a stand-in that opens an install dialog).
    if [ -f "$swift_src" ] && { [ ! -x "$native" ] || [ "$swift_src" -nt "$native" ]; }; then
        if xcode-select -p >/dev/null 2>&1 && command -v swiftc >/dev/null 2>&1; then
            mkdir -p "$src/Contents/MacOS"
            swiftc -O -o "$native" "$swift_src" -framework Cocoa -framework WebKit >/dev/null 2>&1 || rm -f "$native"
        fi
    fi

    mkdir -p "$apps" || fail "cannot create $apps"

    # PRE Desktop.app
    rm -rf "$gui"
    mkdir -p "$gui/Contents/MacOS" "$gui/Contents/Resources"
    cp "$src/Contents/Info.plist" "$gui/Contents/Info.plist"
    cp "$src/Contents/Resources/AppIcon.icns" "$gui/Contents/Resources/AppIcon.icns"
    local kind="native window"
    if [ -x "$native" ] && [ ! "$swift_src" -nt "$native" ]; then
        cp "$native" "$gui/Contents/MacOS/pre-desktop"
    else
        # No compiler here: the app starts PRE and opens the default browser
        cp "$HERE/macos/pre-desktop.sh" "$gui/Contents/MacOS/pre-desktop"
        kind="opens the browser; install the Xcode Command Line Tools and run this again for a window of its own"
    fi
    chmod +x "$gui/Contents/MacOS/pre-desktop"
    printf '%s\n' "$ROOT_DIR" > "$gui/Contents/Resources/pre-home"

    # PRE Terminal.app
    rm -rf "$term"
    cp -R "$HERE/macos/PRE Terminal.app" "$term"
    chmod +x "$term/Contents/MacOS/pre-terminal"
    printf '%s\n' "$ROOT_DIR" > "$term/Contents/Resources/pre-home"

    register_app "$gui"
    register_app "$term"

    say "  PRE Desktop.app  -> $apps  ($kind)"
    say "  PRE Terminal.app -> $apps  (the terminal chat)"
    say "  Find both in Launchpad or Spotlight; drag PRE Desktop to the Dock to keep it there."
}

# ── Linux ────────────────────────────────────────────────────────────────────

# One argument of an Exec line, quoted as the desktop entry format asks: inside
# double quotes \ ` $ " are escaped, the backslash doubled again for the file
# format itself, and % written %%.
exec_arg() {
    # shellcheck disable=SC2016
    printf '%s' "$1" | sed -e 's/\\/\\\\\\\\/g' -e 's/`/\\\\`/g' -e 's/\$/\\\\$/g' -e 's/"/\\\\"/g' -e 's/%/%%/g' -e 's/^/"/' -e 's/$/"/'
}

install_linux() {
    local data="${XDG_DATA_HOME:-$HOME/.local/share}"
    local apps="$data/applications"
    local icons="$data/icons/hicolor"

    if [ "$UNINSTALL" = true ]; then
        rm -f "$apps/pre.desktop" "$apps/pre-terminal.desktop"
        local s
        for s in 16 24 32 48 64 128 256 512; do
            rm -f "$icons/${s}x${s}/apps/pre.png" "$icons/${s}x${s}/apps/pre-terminal.png"
        done
        command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$apps" >/dev/null 2>&1
        say "  Removed PRE and PRE Terminal from the app launcher"
        return 0
    fi

    local node="${PRE_LAUNCHER_NODE:-$(command -v node 2>/dev/null || true)}"
    [ -n "$node" ] || fail "Node.js was not found on PATH; the launcher entries need it"
    [ -f "$ICON_DIR/pre-256.png" ] || fail "the icons are missing from $ICON_DIR"

    # Icons, in the sizes the icon theme spec names
    local s
    for s in 16 24 32 48 64 128 256 512; do
        if [ -f "$ICON_DIR/pre-$s.png" ]; then
            mkdir -p "$icons/${s}x${s}/apps"
            cp "$ICON_DIR/pre-$s.png" "$icons/${s}x${s}/apps/pre.png"
        fi
        if [ -f "$ICON_DIR/pre-terminal-$s.png" ]; then
            mkdir -p "$icons/${s}x${s}/apps"
            cp "$ICON_DIR/pre-terminal-$s.png" "$icons/${s}x${s}/apps/pre-terminal.png"
        fi
    done

    mkdir -p "$apps" || fail "cannot create $apps"
    local q_node q_open q_cli
    q_node="$(exec_arg "$node")"
    q_open="$(exec_arg "$WEB_DIR/pre-open.js")"
    q_cli="$(exec_arg "$WEB_DIR/pre-cli.js")"

    # StartupWMClass is the class pre-open.js gives PRE's window, so the dock
    # shows the window under this entry's icon.
    cat > "$apps/pre.desktop" <<DESKTOPEOF
[Desktop Entry]
Type=Application
Name=PRE
GenericName=Personal Reasoning Engine
Comment=Local AI assistant: open PRE, or switch to its window
Exec=$q_node $q_open gui
Icon=pre
Terminal=false
Categories=Utility;
Keywords=AI;assistant;agent;LLM;chat;
StartupNotify=true
StartupWMClass=pre-reasoning-engine
Actions=terminal;browser;

[Desktop Action terminal]
Name=Terminal Chat
Exec=$q_node $q_open terminal

[Desktop Action browser]
Name=Open in Browser
Exec=$q_node $q_open gui --browser
DESKTOPEOF

    cat > "$apps/pre-terminal.desktop" <<DESKTOPEOF
[Desktop Entry]
Type=Application
Name=PRE Terminal
GenericName=Personal Reasoning Engine
Comment=Chat with PRE in a terminal
Exec=$q_node $q_cli
Icon=pre-terminal
Terminal=true
Categories=Utility;ConsoleOnly;
Keywords=AI;assistant;agent;LLM;chat;terminal;
DESKTOPEOF
    chmod 644 "$apps/pre.desktop" "$apps/pre-terminal.desktop"

    # Let the desktop notice now (both tools are optional)
    command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$apps" >/dev/null 2>&1
    command -v gtk-update-icon-cache >/dev/null 2>&1 && gtk-update-icon-cache -f -t "$icons" >/dev/null 2>&1

    say "  PRE and PRE Terminal -> the app launcher ($apps)"
    say "  Right-click the PRE icon for Terminal Chat and Open in Browser."
    return 0
}

# ── Go ───────────────────────────────────────────────────────────────────────

case "${PRE_LAUNCHERS_OS:-$(uname -s)}" in
    Darwin) install_macos ;;
    Linux) install_linux ;;
    *) fail "this script is for macOS and Linux; on Windows run install-launchers.ps1" ;;
esac
