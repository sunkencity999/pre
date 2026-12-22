#!/usr/bin/env bash
# Shared machine-awareness (Mechanic + Drift) setup.
#
# Called by install.sh, install-linux.sh, AND update.sh so the integration is
# provisioned identically on fresh installs and REFRESHED on updates — otherwise
# the feature ships dark to existing users, who only ever run update.
#
#   • Mechanic — baseline/anomaly daemon ("is this CPU/VRAM normal for me?")
#   • Drift    — operational-state snapshots ("what changed on this box since X?")
#
# Both are local-first MCP servers (macOS/Linux, user-level, no sudo, no cloud).
# PRE consumes them over MCP via ~/.pre/mcp.json — no code is ported into PRE.
#
# Idempotent: re-running fast-forwards existing checkouts and re-registers.
# Non-fatal: missing prereqs or a failed tool degrade gracefully, and a HEALTHY
# tool is still registered even when its sibling fails.
#
# Env:
#   PRE_MA_YES=1     assume yes (non-interactive installs)
#   PRE_MA_QUIET=1   suppress the intro blurb (caller already set context)

set -u

_ma_repo_mechanic="https://github.com/sunkencity999/mechanic"
_ma_repo_drift="https://github.com/sunkencity999/drift"
_ma_dir="$HOME/.pre/integrations"

_ma_info() { printf '  %s\n' "$*"; }
_ma_ok()   { printf '  \033[0;32m%s\033[0m\n' "$*"; }
_ma_warn() { printf '  \033[1;33m%s\033[0m\n' "$*" >&2; }

# ── Prereqs (git + Python 3.11+) — skip cleanly if unmet ──
if ! command -v git >/dev/null 2>&1; then
  _ma_warn "Machine awareness skipped — git not found."
  exit 0
fi
if ! command -v python3 >/dev/null 2>&1; then
  _ma_warn "Machine awareness skipped — python3 not found."
  exit 0
fi
_ma_pyv="$(python3 -c 'import sys;print(f"{sys.version_info[0]}.{sys.version_info[1]}")' 2>/dev/null || echo 0)"
_ma_maj="${_ma_pyv%%.*}"; _ma_min="${_ma_pyv#*.}"
if ! { [ "${_ma_maj:-0}" -gt 3 ] 2>/dev/null || { [ "${_ma_maj:-0}" -eq 3 ] && [ "${_ma_min:-0}" -ge 11 ]; }; } 2>/dev/null; then
  _ma_warn "Machine awareness skipped — needs Python 3.11+ (found ${_ma_pyv})."
  exit 0
fi

# ── Intro + consent ──
if [ "${PRE_MA_QUIET:-0}" != "1" ]; then
  _ma_info "Mechanic learns this machine's normal (CPU/mem/VRAM/Docker/Ollama) so PRE can"
  _ma_info "answer \"is this normal for me?\"; Drift snapshots operational state (ports,"
  _ma_info "services, packages, users, cron) for \"what changed on this box?\". Local-only,"
  _ma_info "user-level daemons — no cloud, no sudo."
fi
if [ "${PRE_MA_YES:-0}" != "1" ]; then
  printf '  Install/refresh Mechanic + Drift? [Y/n] '
  read -r _ma_reply
  case "$_ma_reply" in [Nn]*) _ma_warn "Skipped."; exit 0 ;; esac
fi

mkdir -p "$_ma_dir"

# ── Clone/update + run each tool's own installer (venv + daemon) ──
_ma_mech_ok=0
_ma_drift_ok=0
for _ma in mechanic drift; do
  eval "_ma_repo=\$_ma_repo_${_ma}"
  _ma_t="$_ma_dir/$_ma"
  if [ -d "$_ma_t/.git" ]; then
    _ma_info "Updating $_ma..."
    git -C "$_ma_t" pull --ff-only --quiet 2>/dev/null \
      || _ma_warn "Could not fast-forward $_ma (local changes?) — using existing checkout."
  else
    _ma_info "Cloning $_ma..."
    if ! git clone --depth 1 --quiet "$_ma_repo" "$_ma_t"; then
      _ma_warn "Clone of $_ma failed — skipping it."
      continue
    fi
  fi
  if [ ! -f "$_ma_t/scripts/install.sh" ]; then
    _ma_warn "$_ma has no scripts/install.sh — skipping it."
    continue
  fi
  # SKIP_CLAUDE_WIRE — PRE wires it into ~/.pre/mcp.json, not ~/.claude.json.
  _ma_up="$(echo "$_ma" | tr '[:lower:]' '[:upper:]')"
  if env "${_ma_up}_SKIP_CLAUDE_WIRE=1" bash "$_ma_t/scripts/install.sh" >/dev/null 2>&1; then
    _ma_ok "$_ma installed (venv + daemon)."
    if [ "$_ma" = "mechanic" ]; then _ma_mech_ok=1; else _ma_drift_ok=1; fi
  else
    _ma_warn "$_ma installer errored — check $_ma_t/scripts/install.sh (its sibling, if healthy, is still registered)."
  fi
done

# ── Register each HEALTHY tool independently, verifying the venv binary exists ──
# Per-tool so one failure never suppresses the other; path check so we never
# point mcp.json at a binary the sub-installer didn't actually place.
python3 - "$HOME" "$_ma_mech_ok" "$_ma_drift_ok" <<'PYEOF'
import json, os, sys
home, mech_ok, drift_ok = sys.argv[1], sys.argv[2] == "1", sys.argv[3] == "1"
p = os.path.join(home, ".pre", "mcp.json")
# A file that is there but cannot be read as JSON is left alone, never replaced:
# it may hold the user's other MCP servers.
cfg = {}
if os.path.exists(p):
    try:
        with open(p, encoding="utf-8-sig") as f:
            cfg = json.load(f)
    except Exception:
        cfg = None
    if not isinstance(cfg, dict):
        print("  WARN: ~/.pre/mcp.json is not valid JSON, so it was left alone and nothing was registered")
        sys.exit(0)
if not isinstance(cfg.get("servers"), dict):
    cfg["servers"] = {}

def reg(name, bin_rel, data_rel, env_key):
    binp = os.path.join(home, bin_rel)
    if not os.path.exists(binp):
        print(f"  WARN: {name} binary missing at {binp} — not registering")
        return
    cfg["servers"][name] = {
        "command": binp,
        "args": ["server"],
        "env": {env_key: os.path.join(home, data_rel)},
    }
    print(f"  registered {name} in ~/.pre/mcp.json")

if mech_ok:
    reg("mechanic", ".local/share/mechanic/.venv/bin/mechanic", ".local/share/mechanic-data", "MECHANIC_DATA_DIR")
if drift_ok:
    reg("drift", ".local/share/drift/.venv/bin/drift", ".local/share/drift-data", "DRIFT_DATA_DIR")

os.makedirs(os.path.dirname(p), exist_ok=True)
with open(p, "w") as f:
    json.dump(cfg, f, indent=2)
PYEOF

if [ "$_ma_mech_ok" = "1" ] || [ "$_ma_drift_ok" = "1" ]; then
  _ma_ok "Machine awareness ready (restart PRE to connect). Baselines sharpen the longer they run."
fi
exit 0
