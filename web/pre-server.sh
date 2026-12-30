#!/bin/bash
# pre-server.sh — PRE server launcher (macOS LaunchAgent, Linux service, pre-web)
#
# Starts what the chosen model needs (Ollama for PRE's own model; nothing for
# LM Studio or an API endpoint), warms the model up in the background, then
# exec's the web server so launchd/systemd manage that process directly.
#
# Usage:
#   ./pre-server.sh              Start server (foreground)
#   ./pre-server.sh --open       Start server and open the browser when it answers
#                                (only opens the browser if it is already running)
#   ./pre-server.sh --status     Check if server is running
#   ./pre-server.sh --stop       Stop the server

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PORT="${PRE_PORT:-11434}"
WEB_PORT="${PRE_WEB_PORT:-7749}"

# Read configured context window from ~/.pre/context
MODEL_CTX=131072
CTX_FILE="$HOME/.pre/context"
if [ -f "$CTX_FILE" ]; then
    # "|| true": a file without a final newline makes read report failure
    read -r _ctx < "$CTX_FILE" 2>/dev/null || true
    _ctx="${_ctx//[!0-9]/}"
    if [ -n "$_ctx" ] && [ "$_ctx" -ge 2048 ] 2>/dev/null && [ "$_ctx" -le 16777216 ] 2>/dev/null; then
        MODEL_CTX="$_ctx"
    fi
fi

# Status check
if [ "${1:-}" = "--status" ]; then
    if curl -sf "http://localhost:${WEB_PORT}/api/status" >/dev/null 2>&1; then
        _status_json=$(curl -sf "http://localhost:${WEB_PORT}/api/status" 2>/dev/null || true)
        _status_provider=$(echo "$_status_json" | grep -o '"provider"[[:space:]]*:[[:space:]]*"[^"]*"' | sed 's/.*"\([^"]*\)"$/\1/' 2>/dev/null || echo "ollama")
        echo "PRE server is running on port $WEB_PORT (provider: ${_status_provider})"
        if [ "$_status_provider" = "ollama" ] && ollama ps 2>/dev/null | grep -q "pre-gemma4"; then
            MEM=$(ollama ps 2>/dev/null | grep "pre-gemma4" | awk '{print $3, $4}')
            echo "Model loaded (${MEM}, context: ${MODEL_CTX})"
        fi
        exit 0
    else
        echo "PRE server is not running"
        exit 1
    fi
fi

# The running server's process id. pre-server.sh ends in "exec node server.js",
# so the id it writes to the pid file is the server's own. Falls back to
# whoever listens on the port (lsof, then ss), since neither tool is on every
# Linux install.
PID_FILE="$HOME/.pre/server.pid"

pid_is_node() {
    local cmd=""
    if [ -r "/proc/$1/cmdline" ]; then
        cmd=$(tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null || true)
    else
        cmd=$(ps -p "$1" -o command= 2>/dev/null || true)
    fi
    # Nothing to check against (no /proc, no ps): take the pid file's word for it
    [ -z "$cmd" ] && return 0
    case "$cmd" in *node*) return 0 ;; esac
    return 1
}

server_pid() {
    local pid=""
    if [ -f "$PID_FILE" ]; then
        read -r pid < "$PID_FILE" 2>/dev/null || true
        pid="${pid//[!0-9]/}"
        if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null && pid_is_node "$pid"; then
            echo "$pid"
            return 0
        fi
    fi
    pid=""
    if command -v lsof >/dev/null 2>&1; then
        pid=$(lsof -ti :"$WEB_PORT" -sTCP:LISTEN 2>/dev/null | head -1 || true)
    fi
    if [ -z "$pid" ] && command -v ss >/dev/null 2>&1; then
        pid=$(ss -tlnp "sport = :$WEB_PORT" 2>/dev/null | sed -n 's/.*pid=\([0-9][0-9]*\).*/\1/p' | head -1 || true)
    fi
    [ -n "$pid" ] && echo "$pid"
    return 0
}

server_answers() { curl -sf --max-time 2 "http://localhost:${WEB_PORT}/api/status" >/dev/null 2>&1; }

# Stop
if [ "${1:-}" = "--stop" ]; then
    STOPPED=""
    if [ "$(uname -s)" = "Linux" ]; then
        # Linux: the systemd user service, when that is what runs it
        if systemctl --user is-active pre-server >/dev/null 2>&1; then
            systemctl --user stop pre-server
            STOPPED="systemd user service"
            echo "PRE server stopped (systemd user service)"
            echo "To re-enable: systemctl --user start pre-server"
        fi
    else
        # macOS: the LaunchAgent, when it is loaded
        PLIST="$HOME/Library/LaunchAgents/com.pre.server.plist"
        if [ -f "$PLIST" ] && launchctl list com.pre.server >/dev/null 2>&1; then
            launchctl unload "$PLIST" 2>/dev/null || true
            STOPPED="LaunchAgent"
            echo "PRE server stopped (LaunchAgent unloaded)"
            echo "To re-enable: launchctl load $PLIST"
        fi
    fi

    # A server started by hand (pre-web, Launch PRE, pre-cli) is still there
    PID=$(server_pid)
    if [ -n "$PID" ] && kill -0 "$PID" 2>/dev/null; then
        kill "$PID" 2>/dev/null || true
        for _ in $(seq 1 10); do
            kill -0 "$PID" 2>/dev/null || break
            sleep 1
        done
        if kill -0 "$PID" 2>/dev/null; then
            kill -9 "$PID" 2>/dev/null || true
        fi
        echo "PRE server stopped (PID $PID)"
        STOPPED="pid"
    fi
    rm -f "$PID_FILE"

    if [ -z "$STOPPED" ]; then
        if server_answers; then
            echo "PRE is answering on port $WEB_PORT, but its process could not be found (no pid file, lsof or ss)." >&2
            echo "Stop the 'node server.js' process by hand." >&2
            exit 1
        fi
        echo "PRE server is not running"
    fi
    exit 0
fi

# --- Startup sequence ---

open_browser() {
    local url="http://localhost:${WEB_PORT}"
    # The install token rides in the fragment so the GUI signs in when
    # PRE_REQUIRE_AUTH=1. A fragment is never sent to the server, and the page
    # removes it from the address bar. Harmless when auth is off.
    if [ -s "$HOME/.pre/auth-token" ]; then
        url="${url}/#token=$(tr -d '\r\n' < "$HOME/.pre/auth-token")"
    fi
    if [ "$(uname -s)" = "Darwin" ]; then
        open "$url" >/dev/null 2>&1 || true
    elif command -v xdg-open >/dev/null 2>&1; then
        xdg-open "$url" >/dev/null 2>&1 || true
    else
        echo "Open http://localhost:${WEB_PORT} in a browser."
    fi
}

OPEN_BROWSER=false
if [ "${1:-}" = "--open" ] || [ "${1:-}" = "-open" ]; then
    OPEN_BROWSER=true
    # Already running: show it, and leave the running server alone
    if curl -sf --max-time 3 "http://localhost:${WEB_PORT}/api/status" >/dev/null 2>&1; then
        echo "PRE is already running on port $WEB_PORT."
        open_browser
        exit 0
    fi
fi

if ! command -v node >/dev/null 2>&1; then
    echo "ERROR: Node.js was not found on PATH. Install Node.js 22, or run PRE's installer again." >&2
    exit 1
fi

# Which model provider is configured (~/.pre/connections.json). The helper
# reads it the way the server does; nothing is contacted.
PROVIDER="ollama"
_prov=$(node "$SCRIPT_DIR/setup-provider.js" --current 2>/dev/null </dev/null | sed -n 's/.*"provider":"\([^"]*\)".*/\1/p' | head -1 || true)
[ -n "$_prov" ] && PROVIDER="$_prov"

# ── System memory (for NUM_PARALLEL fallback when VRAM is unknown) ──────────
TOTAL_MEM_GB=0
if [ "$(uname -s)" = "Linux" ]; then
    TOTAL_MEM_GB=$(($(grep MemTotal /proc/meminfo | awk '{print $2}') / 1048576))
else
    TOTAL_MEM_GB=$(($(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824))
fi
# Estimate model size: q8_0 ~28GB on 48GB+ systems, q4_K_M ~15GB otherwise
MODEL_EST_GB=15
[ "$TOTAL_MEM_GB" -ge 48 ] 2>/dev/null && MODEL_EST_GB=28

# ── GPU detection (must precede NUM_PARALLEL so VRAM headroom can be used) ──
# macOS: NVIDIA eGPU via TinyGPU (Docker nvidia-smi) or Apple Silicon (Metal)
# Linux: direct nvidia-smi (no Docker needed)
GPU_BACKEND=""
DETECTED_VRAM_GB=0

if [ "$(uname -s)" = "Linux" ]; then
    # Linux: direct NVIDIA detection
    # (the card with the most memory; rounded, since a "16GB" card reports 16376 MiB)
    if command -v nvidia-smi &>/dev/null; then
        NVRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | tr -cd '0-9\n' | sort -n | tail -1 || true)
        if [ -n "$NVRAM_MIB" ] && [ "$NVRAM_MIB" -gt 0 ] 2>/dev/null; then
            GPU_BACKEND="cuda"
            DETECTED_VRAM_GB=$(( (NVRAM_MIB + 512) / 1024 ))
        fi
    fi
else
    # macOS: Apple Silicon (Metal) or NVIDIA eGPU (CUDA via TinyGPU)
    GPU_BACKEND="metal"
    if systemextensionsctl list 2>/dev/null | grep -qi "tinygpu"; then
        if command -v docker &>/dev/null && docker info &>/dev/null 2>&1; then
            EGPU_VRAM_MIB=$(docker run --rm --gpus all nvidia/cuda:12.6.0-base-ubuntu24.04 \
                nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 || true)
            if [ -n "$EGPU_VRAM_MIB" ] && [ "$EGPU_VRAM_MIB" -gt 0 ] 2>/dev/null; then
                GPU_BACKEND="cuda"
                DETECTED_VRAM_GB=$((EGPU_VRAM_MIB / 1024))
            fi
        fi
    fi
fi

# ── Flash Attention / KV cache (GPU-specific, set before NUM_PARALLEL) ───────
if [ "$GPU_BACKEND" = "cuda" ]; then
    export OLLAMA_FLASH_ATTENTION=1
    if [ "$DETECTED_VRAM_GB" -ge 28 ]; then
        export OLLAMA_KV_CACHE_TYPE=q8_0
    else
        export OLLAMA_KV_CACHE_TYPE=q4_0
    fi
    export OLLAMA_GPU_OVERHEAD=256000000
elif [ "$GPU_BACKEND" = "metal" ]; then
    export OLLAMA_FLASH_ATTENTION=0
    # KV cache: infer from estimated quant (q8_0 on 48GB+ systems, q4_0 otherwise).
    # Explicit here so it always propagates via launchctl setenv to Ollama.app on
    # macOS, even when the LaunchAgent plist or .zshrc env isn't loaded (e.g. cron).
    if [ "$MODEL_EST_GB" -ge 28 ]; then
        export OLLAMA_KV_CACHE_TYPE=q8_0
    else
        export OLLAMA_KV_CACHE_TYPE=q4_0
    fi
fi

# ── Compute dynamic OLLAMA_NUM_PARALLEL ──────────────────────────────────────
# 2 slots when headroom >= 16GB (same heuristic as inference-queue.js).
# For CUDA (eGPU/NVIDIA): headroom from VRAM minus 4 GB driver overhead —
#   model + KV cache live in VRAM so VRAM headroom limits parallel slots.
# For Metal/CPU: headroom from RAM minus 8 GB OS overhead.
if [ "$GPU_BACKEND" = "cuda" ] && [ "$DETECTED_VRAM_GB" -gt 0 ]; then
    HEADROOM_GB=$((DETECTED_VRAM_GB - MODEL_EST_GB - 4))
else
    HEADROOM_GB=$((TOTAL_MEM_GB - MODEL_EST_GB - 8))
fi
if [ "$HEADROOM_GB" -ge 16 ] 2>/dev/null; then
    OLLAMA_NUM_PARALLEL_VAL=2
else
    OLLAMA_NUM_PARALLEL_VAL=1
fi

# ── Set Ollama env vars ───────────────────────────────────────────────────────
# On macOS, `open -g -a Ollama` launches Ollama.app which does NOT inherit
# shell exports — it inherits from the user's launchd session. Use
# `launchctl setenv` to inject all env vars into launchd so Ollama.app sees them.
export OLLAMA_KEEP_ALIVE=24h
export OLLAMA_MAX_LOADED_MODELS=2
export OLLAMA_NUM_PARALLEL="$OLLAMA_NUM_PARALLEL_VAL"

if [ "$(uname -s)" != "Linux" ]; then
    launchctl setenv OLLAMA_KEEP_ALIVE "24h" 2>/dev/null || true
    launchctl setenv OLLAMA_MAX_LOADED_MODELS "2" 2>/dev/null || true
    launchctl setenv OLLAMA_NUM_PARALLEL "$OLLAMA_NUM_PARALLEL_VAL" 2>/dev/null || true
    # Inject FA and KV cache settings so Ollama.app picks them up when launched
    # via `open -g -a Ollama` (Ollama.app is spawned by launchd, not as a child
    # of this script, so it only inherits via launchctl setenv).
    [ -n "${OLLAMA_FLASH_ATTENTION+x}" ] && launchctl setenv OLLAMA_FLASH_ATTENTION "$OLLAMA_FLASH_ATTENTION" 2>/dev/null || true
    [ -n "${OLLAMA_KV_CACHE_TYPE+x}" ]   && launchctl setenv OLLAMA_KV_CACHE_TYPE   "$OLLAMA_KV_CACHE_TYPE"   2>/dev/null || true
    [ -n "${OLLAMA_GPU_OVERHEAD+x}" ]    && launchctl setenv OLLAMA_GPU_OVERHEAD    "$OLLAMA_GPU_OVERHEAD"    2>/dev/null || true
fi

# Ollama: the model itself for the "ollama" provider; embeddings
# (nomic-embed-text) for every other one, so it is started whenever it is
# installed but only PRE's own model depends on it.
HAVE_OLLAMA=false
if command -v ollama >/dev/null 2>&1 || [ -d "/Applications/Ollama.app" ]; then
    HAVE_OLLAMA=true
fi
if [ "$PROVIDER" = "ollama" ] && [ "$HAVE_OLLAMA" = false ]; then
    echo "ERROR: PRE is set to use its Ollama model, but Ollama is not installed." >&2
    echo "       Install it from https://ollama.com/download, or run PRE's installer again to choose another model." >&2
    exit 1
fi

if [ "$HAVE_OLLAMA" = true ]; then
    if ! curl -sf "http://localhost:${PORT}/v1/models" >/dev/null 2>&1; then
        if [ "$(uname -s)" = "Linux" ]; then
            # Linux: try systemd service first, then manual
            if systemctl start ollama &>/dev/null 2>&1; then
                : # started via systemd
            else
                ollama serve >/dev/null 2>&1 &
            fi
        elif [ -d "/Applications/Ollama.app" ]; then
            # macOS: prefer Ollama.app (handles updates, UI icon)
            open -g -a Ollama 2>/dev/null || true
        else
            ollama serve >/dev/null 2>&1 &
        fi
        # Wait for the Ollama API: as long as it takes for PRE's own model,
        # briefly when Ollama only provides embeddings
        _wait=30
        [ "$PROVIDER" = "ollama" ] || _wait=8
        for _ in $(seq 1 "$_wait"); do
            if curl -sf "http://localhost:${PORT}/v1/models" >/dev/null 2>&1; then break; fi
            sleep 1
        done
        if ! curl -sf "http://localhost:${PORT}/v1/models" >/dev/null 2>&1; then
            if [ "$PROVIDER" = "ollama" ]; then
                echo "ERROR: Ollama failed to start within 30 seconds" >&2
                exit 1
            else
                echo "WARNING: Ollama not available (embeddings may be limited)" >&2
            fi
        fi
    fi

    # Load the model into memory (only when Ollama serves PRE's model). In the
    # background, so the server and the browser do not wait a minute for it;
    # the extra parentheses detach it from the server process started below.
    if [ "$PROVIDER" = "ollama" ]; then
        if ! ollama ps 2>/dev/null | grep -q "pre-gemma4"; then
            ( curl -sf --max-time 300 "http://localhost:${PORT}/api/chat" \
                -d "{\"model\":\"pre-gemma4\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"keep_alive\":\"24h\",\"options\":{\"num_predict\":1,\"num_ctx\":${MODEL_CTX}}}" \
                >/dev/null 2>&1 & )
        fi
    fi
fi

# Open the browser once the server answers (--open)
if [ "$OPEN_BROWSER" = true ]; then
    (
        for _ in $(seq 1 60); do
            if curl -sf --max-time 2 "http://localhost:${WEB_PORT}/api/status" >/dev/null 2>&1; then
                open_browser
                exit 0
            fi
            sleep 1
        done
    ) >/dev/null 2>&1 &
fi

# Start web server — exec replaces this process so launchd/systemd manage it directly
# (and so the id written here is the server's own, for --stop)
mkdir -p "$HOME/.pre"
echo "$$" > "$PID_FILE" 2>/dev/null || true
cd "$SCRIPT_DIR"
exec node server.js
