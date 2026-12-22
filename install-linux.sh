#!/bin/bash
# install-linux.sh — Full setup for PRE (Personal Reasoning Engine) on Linux
#
# What it does, in order:
#   0.  Checks the machine (distro, GPU/VRAM, RAM)
#   0a. Checks Node.js (everything after it needs Node)
#   0b. Asks where PRE's model runs:
#         1) Ollama         Gemma 4 downloaded to this machine
#         2) llama.cpp      Gemma 4 downloaded to this machine, served by llama-server
#         3) LM Studio      a model already loaded in LM Studio
#         4) API endpoint   OpenAI-compatible, Azure, or Anthropic
#   1.  Installs/starts Ollama (required for 1 and 2; optional otherwise, for embeddings)
#   1b. Installs llama.cpp (choice 2)
#   2.  Pulls the base model (q8_0 ~28GB or q4_K_M ~15GB) and the embedding model
#   2b. Configures Ollama (Flash Attention, KV cache, keep-alive)
#   3.  Creates the custom model (pre-gemma4) and the optional extra models
#   4.  Installs the Web GUI's packages (npm install)
#   5.  Creates ~/.pre/ and saves the model choice
#   6+. Optional: voice tools, GNOME calendar/contacts, desktop automation,
#       auto-start, tinygrad, machine awareness
#   Last: pre-warms the model, creates the launchers (pre-web, pre-cli, pre-computer)
#
# Target distros: Ubuntu/Debian (primary), Fedora/RHEL (secondary), Arch (best-effort)
#
# Usage:
#   ./install-linux.sh                 Interactive install
#   ./install-linux.sh --yes           No questions: take every default
#   ./install-linux.sh --ollama        Model: Gemma 4 through Ollama
#   ./install-linux.sh --llamacpp      Model: Gemma 4 through llama.cpp
#   ./install-linux.sh --lmstudio      Model: the one loaded in LM Studio on this machine
#   ./install-linux.sh --endpoint URL  Model: an API endpoint. With it:
#        --endpoint-type openai|azure|anthropic   (default: worked out from the address)
#        --endpoint-model NAME                    model or deployment name
#        --endpoint-api-version VERSION           Azure only
#        --endpoint-context TOKENS                context window, if the server does not report it
#      The API key is read from the environment variable PRE_PROVIDER_API_KEY, or
#      asked for without being shown. It is never taken from the command line.

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
DIM='\033[2m'
RESET='\033[0m'

REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
ENGINE_DIR="$REPO_DIR/engine"
WEB_DIR="$REPO_DIR/web"
PRE_DATA="$HOME/.pre"
PROVIDER_HELPER="$WEB_DIR/setup-provider.js"
CUSTOM_MODEL="pre-gemma4"
PORT="${PRE_PORT:-11434}"
WEB_PORT="${PRE_WEB_PORT:-7749}"

usage() {
    sed -n '/^# Usage:/,/^$/p' "$0" | sed 's/^# \{0,1\}//'
}

# --- Flag parsing ---
AUTO_YES=false
FORCE_BACKEND=""          # ollama | llamacpp | lmstudio | endpoint
ENDPOINT_URL=""
ENDPOINT_TYPE=""
ENDPOINT_MODEL=""
ENDPOINT_API_VERSION=""
ENDPOINT_CONTEXT=""

need_value() {
    if [ $# -lt 2 ] || [ -z "$2" ]; then
        echo "Option $1 needs a value." >&2
        exit 2
    fi
}

while [ $# -gt 0 ]; do
    case "$1" in
        --yes|-y) AUTO_YES=true ;;
        --ollama) FORCE_BACKEND="ollama" ;;
        --llamacpp) FORCE_BACKEND="llamacpp" ;;
        --lmstudio) FORCE_BACKEND="lmstudio" ;;
        --endpoint) need_value "$@"; ENDPOINT_URL="$2"; FORCE_BACKEND="endpoint"; shift ;;
        --endpoint=*) ENDPOINT_URL="${1#*=}"; FORCE_BACKEND="endpoint" ;;
        --endpoint-type) need_value "$@"; ENDPOINT_TYPE="$2"; shift ;;
        --endpoint-type=*) ENDPOINT_TYPE="${1#*=}" ;;
        --endpoint-model) need_value "$@"; ENDPOINT_MODEL="$2"; shift ;;
        --endpoint-model=*) ENDPOINT_MODEL="${1#*=}" ;;
        --endpoint-api-version) need_value "$@"; ENDPOINT_API_VERSION="$2"; shift ;;
        --endpoint-api-version=*) ENDPOINT_API_VERSION="${1#*=}" ;;
        --endpoint-context) need_value "$@"; ENDPOINT_CONTEXT="$2"; shift ;;
        --endpoint-context=*) ENDPOINT_CONTEXT="${1#*=}" ;;
        --help|-h) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; echo "" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

if [ "$FORCE_BACKEND" != "endpoint" ] && [ "$FORCE_BACKEND" != "lmstudio" ] && [ -n "$ENDPOINT_TYPE$ENDPOINT_MODEL$ENDPOINT_API_VERSION$ENDPOINT_CONTEXT" ]; then
    echo "The --endpoint-... options need --endpoint URL (or --lmstudio) beside them." >&2
    exit 2
fi

step() { echo -e "\n${BOLD}${CYAN}=== $1 ===${RESET}\n"; }
ok()   { echo -e "${GREEN}$1${RESET}"; }
warn() { echo -e "${YELLOW}$1${RESET}"; }
fail() { echo -e "${RED}$1${RESET}"; exit 1; }

# Nobody to ask (piped in, or started by another program): take the defaults
# instead of stopping at the first question.
if [ "$AUTO_YES" = false ] && [ ! -t 0 ]; then
    warn "No terminal to ask questions on: taking the default answer everywhere (same as --yes)."
    AUTO_YES=true
fi

ask_yn() {
    local prompt="$1" default="$2" reply=""
    if [ "$AUTO_YES" = true ]; then
        [ "$default" = "Y" ]
        return
    fi
    if ! read -r -p "$prompt" -n 1 reply; then reply=""; fi
    echo ""
    if [ "$default" = "Y" ]; then
        [[ ! $reply =~ ^[Nn]$ ]]
    else
        [[ $reply =~ ^[Yy]$ ]]
    fi
}

trap 'echo -e "\n${RED}Installation failed at line $LINENO.${RESET}\n${DIM}Re-run the script to retry — it will pick up where it left off.${RESET}"' ERR

# ── Root, sudo, packages ──
# Root needs no sudo (and a container usually has none).
if [ "$(id -u)" -eq 0 ]; then
    SUDO=""
elif command -v sudo >/dev/null 2>&1; then
    SUDO="sudo"
else
    SUDO="none"
fi

as_root() {
    if [ -z "$SUDO" ]; then "$@"
    elif [ "$SUDO" = "none" ]; then return 1
    else sudo "$@"
    fi
}

PKG_MGR="unknown"
if command -v apt-get >/dev/null 2>&1; then PKG_MGR="apt"
elif command -v dnf >/dev/null 2>&1; then PKG_MGR="dnf"
elif command -v pacman >/dev/null 2>&1; then PKG_MGR="pacman"
fi

pkg_update() {
    case "$PKG_MGR" in
        apt) as_root apt-get update -qq >/dev/null 2>&1 || true ;;
        dnf) as_root dnf -q makecache >/dev/null 2>&1 || true ;;
        pacman) as_root pacman -Sy --noconfirm >/dev/null 2>&1 || true ;;
    esac
}

# pkg_install NAME...   Non-zero when the package manager failed; its last
# lines are shown then (a failure used to be reported as "installed").
pkg_install() {
    local log rc=0
    log=$(mktemp)
    case "$PKG_MGR" in
        apt) as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y "$@" >"$log" 2>&1 || rc=$? ;;
        dnf) as_root dnf install -y "$@" >"$log" 2>&1 || rc=$? ;;
        pacman) as_root pacman -S --noconfirm --needed "$@" >"$log" 2>&1 || rc=$? ;;
        *) rc=1; echo "no supported package manager" >"$log" ;;
    esac
    if [ "$rc" -ne 0 ]; then tail -5 "$log" | sed 's/^/    /'; fi
    rm -f "$log"
    return "$rc"
}

# Shell profile for PATH and Ollama settings
SHELL_RC=""
if [ -f "$HOME/.bashrc" ]; then SHELL_RC="$HOME/.bashrc"
elif [ -f "$HOME/.zshrc" ]; then SHELL_RC="$HOME/.zshrc"
elif [ -f "$HOME/.profile" ]; then SHELL_RC="$HOME/.profile"
fi

# download URL FILE   A dropped connection is picked up where it stopped, up
# to three times.
download() {
    local attempt show="--progress-bar"
    [ -t 1 ] || show="-sS"
    for attempt in 1 2 3; do
        if curl -fL -C - "$show" -o "$2" "$1" </dev/null; then return 0; fi
        if [ "$attempt" -lt 3 ]; then
            echo "  Download interrupted — trying again..."
            sleep 2
        fi
    done
    rm -f "$2"
    return 1
}

# One field of a JSON line on stdin (the helpers answer in JSON)
json_field() {
    node -e 'let d="";process.stdin.on("data",c=>d+=c).on("end",()=>{try{const v=JSON.parse(d.trim().split("\n").pop())[process.argv[1]];process.stdout.write(v===undefined||v===null?"":String(v))}catch(e){}})' "$1"
}

# ============================================================================
# Step 0: The machine
# ============================================================================
step "Checking system requirements"

OS=$(uname -s)
if [ "$OS" != "Linux" ]; then
    fail "This installer is for Linux. Detected: $OS. Use install.sh for macOS."
fi

if [ -f /etc/os-release ]; then
    # shellcheck disable=SC1091
    . /etc/os-release
    DISTRO_NAME="${NAME:-Linux}"
    DISTRO_VER="${VERSION_ID:-}"
    ok "  Distro: $DISTRO_NAME $DISTRO_VER"
else
    DISTRO_NAME="Unknown"
    warn "  Unable to detect distro (no /etc/os-release)"
fi

ARCH=$(uname -m)
if [ "$ARCH" = "x86_64" ] || [ "$ARCH" = "aarch64" ]; then
    ok "  Architecture: $ARCH"
else
    fail "Unsupported architecture: $ARCH (need x86_64 or aarch64)"
fi

if ! command -v curl >/dev/null 2>&1; then
    echo "  curl is needed for the downloads."
    if [ "$PKG_MGR" != "unknown" ] && ask_yn "  Install curl? [Y/n] " "Y"; then
        pkg_update
        pkg_install curl ca-certificates || true
    fi
    command -v curl >/dev/null 2>&1 || fail "curl is not installed. Install it with your package manager and run the installer again."
fi

# ── GPU ── (with several NVIDIA cards, the one with the most memory)
GPU_BACKEND=""
GPU_NAME=""
GPU_VRAM_GB=0
NV_DRIVER=""

if command -v nvidia-smi >/dev/null 2>&1; then
    NVOUT=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits 2>/dev/null || true)
    BEST_MIB=0
    while IFS=',' read -r _nv_name _nv_mem _nv_drv; do
        _nv_mem=$(printf '%s' "$_nv_mem" | tr -cd '0-9')
        [ -n "$_nv_mem" ] || continue
        if [ "$_nv_mem" -gt "$BEST_MIB" ]; then
            BEST_MIB="$_nv_mem"
            GPU_NAME=$(printf '%s' "$_nv_name" | sed 's/^ *//; s/ *$//')
            NV_DRIVER=$(printf '%s' "$_nv_drv" | tr -cd '0-9.')
        fi
    done <<< "$NVOUT"
    if [ "$BEST_MIB" -gt 0 ]; then
        GPU_BACKEND="cuda"
        # Rounded, not cut off: a "16GB" card reports 16376 MiB
        GPU_VRAM_GB=$(( (BEST_MIB + 512) / 1024 ))
        ok "  GPU: $GPU_NAME (NVIDIA CUDA), ${GPU_VRAM_GB}GB VRAM${NV_DRIVER:+, driver $NV_DRIVER}"
    fi
fi

# AMD GPU (ROCm)
if [ -z "$GPU_BACKEND" ] && command -v rocm-smi >/dev/null 2>&1; then
    AMD_NAME=$(rocm-smi --showproductname 2>/dev/null | grep -i "card" | head -1 | sed 's/.*: //' || true)
    if [ -n "$AMD_NAME" ]; then
        GPU_BACKEND="rocm"
        GPU_NAME="$AMD_NAME"
        AMD_VRAM=$(rocm-smi --showmeminfo vram 2>/dev/null | grep "Total" | head -1 | grep -oE '[0-9]+' | tail -1 || true)
        if [ -n "$AMD_VRAM" ] && [ "$AMD_VRAM" -gt 0 ] 2>/dev/null; then
            GPU_VRAM_GB=$(( (AMD_VRAM + 536870912) / 1073741824 ))
        fi
        if [ "$GPU_VRAM_GB" -gt 0 ]; then
            ok "  GPU: $GPU_NAME (AMD ROCm), ${GPU_VRAM_GB}GB VRAM"
        else
            ok "  GPU: $GPU_NAME (AMD ROCm)"
        fi
    fi
fi

if [ -z "$GPU_BACKEND" ]; then
    LSPCI_GPU=$(lspci 2>/dev/null | grep -i 'vga\|3d\|display' | head -1 || true)
    if [ -n "$LSPCI_GPU" ]; then
        echo -e "  ${DIM}Graphics: $LSPCI_GPU (no CUDA/ROCm driver detected)${RESET}"
    else
        echo -e "  ${DIM}No GPU detected.${RESET}"
    fi
fi

# ── RAM ── The installed amount, not MemTotal: the kernel keeps some back, so a
# 16GB machine reports 15.5 and used to be turned away as "15GB".
RAM_KB=$(grep MemTotal /proc/meminfo | awk '{print $2}')
RAM_GB=$(( (RAM_KB + 1048575) / 1048576 ))
if [ -r /sys/devices/system/memory/block_size_bytes ]; then
    _blk_hex=$(cat /sys/devices/system/memory/block_size_bytes 2>/dev/null || echo 0)
    _blk_bytes=$(( 16#${_blk_hex:-0} ))
    _blk_online=$(grep -l '^online' /sys/devices/system/memory/memory*/state 2>/dev/null | wc -l || echo 0)
    _phys_gb=$(( (_blk_bytes * _blk_online + 536870912) / 1073741824 ))
    # Trust it only when it agrees with MemTotal (a container sees the host's blocks)
    if [ "$_phys_gb" -ge "$((RAM_GB - 1))" ] && [ "$_phys_gb" -le "$((RAM_GB + 2))" ]; then
        RAM_GB="$_phys_gb"
    fi
fi
ok "  RAM: ${RAM_GB}GB"

# ── The model PRE would download, and its context window ──
if [ "$GPU_VRAM_GB" -ge 28 ]; then
    BASE_MODEL="gemma4:26b-a4b-it-q8_0"; QUANT="q8_0"; MODEL_SIZE_GB=28
    QUANT_NOTE="q8_0 (near-lossless, ~28GB) — fits in ${GPU_VRAM_GB}GB VRAM"
elif [ "$GPU_VRAM_GB" -gt 0 ]; then
    BASE_MODEL="gemma4:26b-a4b-it-q4_K_M"; QUANT="q4_K_M"; MODEL_SIZE_GB=15
    QUANT_NOTE="q4_K_M (~15GB) — fits in ${GPU_VRAM_GB}GB VRAM for full GPU acceleration"
elif [ "$RAM_GB" -ge 32 ]; then
    BASE_MODEL="gemma4:26b-a4b-it-q8_0"; QUANT="q8_0"; MODEL_SIZE_GB=28
    QUANT_NOTE="q8_0 (~28GB, CPU mode — slow without a GPU)"
else
    BASE_MODEL="gemma4:26b-a4b-it-q4_K_M"; QUANT="q4_K_M"; MODEL_SIZE_GB=15
    QUANT_NOTE="q4_K_M (~15GB, CPU mode, limited RAM)"
fi

# Context window from the memory left beside the model (same thresholds as macOS/Windows)
HEADROOM=$((RAM_GB - MODEL_SIZE_GB))
if [ "$HEADROOM" -ge 68 ]; then OPTIMAL_CTX=131072
elif [ "$HEADROOM" -ge 36 ]; then OPTIMAL_CTX=65536
elif [ "$HEADROOM" -ge 20 ]; then OPTIMAL_CTX=32768
elif [ "$HEADROOM" -ge 8 ]; then OPTIMAL_CTX=16384
elif [ "$HEADROOM" -ge 4 ]; then OPTIMAL_CTX=8192
else OPTIMAL_CTX=4096
fi
CTX_HUMAN="$(( OPTIMAL_CTX / 1024 ))K"

# What stops a downloaded model from running here. LM Studio and API endpoints
# are not affected, so this is only an error once one of the first two is chosen.
LOCAL_BLOCKER=""
if [ "$RAM_GB" -lt 16 ]; then
    LOCAL_BLOCKER="this machine has ${RAM_GB}GB of RAM and the downloaded model needs at least 16GB"
fi

# ============================================================================
# Step 0a: Node.js (the model choice below and everything after it need it)
# ============================================================================
step "Checking Node.js"

# none | old (PRE does not start) | partial (PRE runs, the page reader falls back) | ok
node_state() {
    command -v node >/dev/null 2>&1 || { echo none; return; }
    node -e '
        const [M, m] = process.versions.node.split(".").map(Number);
        const runs = (M === 20 && m >= 16) || (M === 22 && m >= 3) || M >= 23;
        const full = (M === 20 && m >= 19) || (M === 22 && m >= 13) || M >= 24;
        console.log(full ? "ok" : runs ? "partial" : "old");
    ' 2>/dev/null || echo old
}

node_hint() {
    echo "  Install Node.js 22 (LTS), then run this installer again:"
    case "$PKG_MGR" in
        apt)
            echo "    curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -"
            echo "    sudo apt-get install -y nodejs" ;;
        dnf)
            echo "    curl -fsSL https://rpm.nodesource.com/setup_22.x | sudo bash -"
            echo "    sudo dnf install -y nodejs" ;;
        pacman)
            echo "    sudo pacman -S nodejs npm" ;;
    esac
    echo "    — or, without root —"
    echo "    curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.1/install.sh | bash"
    echo "    nvm install 22"
}

# Node.js 22 from NodeSource (apt, dnf) or the distro (pacman)
install_node() {
    local script rc=0
    case "$PKG_MGR" in
        apt|dnf)
            script=$(mktemp)
            local url="https://deb.nodesource.com/setup_22.x"
            [ "$PKG_MGR" = "dnf" ] && url="https://rpm.nodesource.com/setup_22.x"
            if ! curl -fsSL "$url" -o "$script"; then rm -f "$script"; return 1; fi
            as_root bash "$script" >/dev/null 2>&1 || rc=$?
            rm -f "$script"
            [ "$rc" -eq 0 ] || return 1
            pkg_install nodejs ;;
        pacman)
            pkg_install nodejs npm ;;
        *) return 1 ;;
    esac
}

NODE_STATE=$(node_state)
if [ "$NODE_STATE" = "none" ] || [ "$NODE_STATE" = "old" ]; then
    if [ "$NODE_STATE" = "none" ]; then
        echo "  Node.js is not installed."
    else
        warn "  Node.js $(node --version 2>/dev/null) is too old for PRE (needs 20.16+, 22.3+, or newer)."
    fi
    if [ "$PKG_MGR" != "unknown" ] && [ "$SUDO" != "none" ] && ask_yn "  Install Node.js 22 now? [Y/n] " "Y"; then
        echo "  Installing Node.js 22..."
        install_node || warn "  The Node.js install did not finish."
        hash -r 2>/dev/null || true
        NODE_STATE=$(node_state)
    fi
fi

case "$NODE_STATE" in
    none|old)
        node_hint
        exit 1 ;;
    partial)
        ok "  Node.js: $(node --version)"
        warn "  PRE runs on this version. Reading web pages that are built by JavaScript needs"
        warn "  Node.js 20.19+, 22.13+ or 24+; until then PRE uses its simpler page reader." ;;
    ok)
        ok "  Node.js: $(node --version)" ;;
esac

if ! command -v npm >/dev/null 2>&1; then
    echo "  npm (Node's package installer) is missing."
    [ "$PKG_MGR" != "unknown" ] && pkg_install npm >/dev/null 2>&1 || true
    command -v npm >/dev/null 2>&1 || fail "npm is not installed. Install it (it normally comes with Node.js) and run the installer again."
fi

# ============================================================================
# Step 0b: Where the model runs
# ============================================================================
step "Where PRE's model runs"

[ -f "$PROVIDER_HELPER" ] || fail "web/setup-provider.js is missing. Download PRE again: the copy in $REPO_DIR is incomplete."

# What PRE is set to use now. Running the installer again must not undo a
# working LM Studio or endpoint setup.
read_current() {
    local line
    line=$(node "$PROVIDER_HELPER" --current 2>/dev/null </dev/null || true)
    CUR_BUILTIN=$(printf '%s' "$line" | json_field builtin)
    CUR_LABEL=$(printf '%s' "$line" | json_field label)
    CUR_MODEL=$(printf '%s' "$line" | json_field model)
    CUR_URL=$(printf '%s' "$line" | json_field base_url)
}
read_current
HAS_EXTERNAL=false
CURRENT_TEXT=""
if [ "$CUR_BUILTIN" = "false" ]; then
    HAS_EXTERNAL=true
    CURRENT_TEXT="$CUR_LABEL${CUR_MODEL:+, model $CUR_MODEL}${CUR_URL:+ at $CUR_URL}"
fi

# The recommendation among the models PRE downloads itself
if [ "$GPU_BACKEND" = "cuda" ]; then
    SMART_DEFAULT="llamacpp"
    SMART_REASON="NVIDIA GPU detected — llama.cpp gives Flash Attention and grammar-constrained output."
elif [ "$GPU_BACKEND" = "rocm" ]; then
    SMART_DEFAULT="ollama"
    SMART_REASON="AMD GPU detected — Ollama has the better ROCm support."
else
    SMART_DEFAULT="ollama"
    SMART_REASON="No NVIDIA GPU detected — Ollama is the simpler setup."
fi
backend_label() { [ "$1" = "llamacpp" ] && echo "llama.cpp" || echo "Ollama"; }

# BACKEND: ollama | llamacpp | external (LM Studio, an endpoint, or the setting
# that was already there)
BACKEND=""

# run_helper ARGS...  The helper asks its questions on this terminal (the API
# key is typed without being shown), so its output is not captured.
run_helper() {
    local rc=0
    node "$PROVIDER_HELPER" "$@" || rc=$?
    return "$rc"
}

if [ "$FORCE_BACKEND" = "endpoint" ] || [ "$FORCE_BACKEND" = "lmstudio" ]; then
    HELPER_ARGS=()
    if [ "$FORCE_BACKEND" = "endpoint" ]; then
        HELPER_ARGS+=(--kind endpoint --base-url "$ENDPOINT_URL")
        [ -n "$ENDPOINT_TYPE" ] && HELPER_ARGS+=(--type "$ENDPOINT_TYPE")
        [ -n "$ENDPOINT_API_VERSION" ] && HELPER_ARGS+=(--api-version "$ENDPOINT_API_VERSION")
    else
        HELPER_ARGS+=(--kind lmstudio)
    fi
    [ -n "$ENDPOINT_MODEL" ] && HELPER_ARGS+=(--model "$ENDPOINT_MODEL")
    [ -n "$ENDPOINT_CONTEXT" ] && HELPER_ARGS+=(--context "$ENDPOINT_CONTEXT")
    # Everything given, or nobody to ask: no questions
    if [ "$AUTO_YES" = true ] || [ -n "$ENDPOINT_MODEL" ]; then HELPER_ARGS+=(--yes); fi
    if ! run_helper "${HELPER_ARGS[@]}"; then
        fail "The model endpoint was not set up (see above). Nothing else was changed."
    fi
    BACKEND="external"
elif [ "$FORCE_BACKEND" = "ollama" ] || [ "$FORCE_BACKEND" = "llamacpp" ]; then
    BACKEND="$FORCE_BACKEND"
    ok "  Backend: $(backend_label "$BACKEND") (--$FORCE_BACKEND flag)"
elif [ "$AUTO_YES" = true ]; then
    if [ "$HAS_EXTERNAL" = true ]; then
        BACKEND="external"
        ok "  Keeping the current model setting: $CURRENT_TEXT"
    else
        BACKEND="$SMART_DEFAULT"
        ok "  Backend: $(backend_label "$BACKEND") (auto — $SMART_REASON)"
    fi
else
    RECOMMENDED=1
    [ "$SMART_DEFAULT" = "llamacpp" ] && RECOMMENDED=2
    DEFAULT_CHOICE="$RECOMMENDED"
    [ -n "$LOCAL_BLOCKER" ] && DEFAULT_CHOICE=4
    [ "$HAS_EXTERNAL" = true ] && DEFAULT_CHOICE=5
    LAST_CHOICE=4
    [ "$HAS_EXTERNAL" = true ] && LAST_CHOICE=5

    while [ -z "$BACKEND" ]; do
        MARK1=""; MARK2=""
        if [ -z "$LOCAL_BLOCKER" ]; then
            [ "$RECOMMENDED" = 1 ] && MARK1=" (recommended)"
            [ "$RECOMMENDED" = 2 ] && MARK2=" (recommended)"
        fi
        echo ""
        echo -e "  ${BOLD}PRE can download and run its own model, or use one you already have:${RESET}"
        echo ""
        echo -e "  ${CYAN}1)${RESET} ${BOLD}Ollama${RESET}$MARK1"
        echo -e "     Gemma 4 on this machine (~${MODEL_SIZE_GB}GB download). Easiest to live with."
        echo ""
        echo -e "  ${CYAN}2)${RESET} ${BOLD}llama.cpp${RESET}$MARK2"
        echo -e "     Gemma 4 on this machine (~${MODEL_SIZE_GB}GB download), served by llama-server:"
        echo -e "     Flash Attention and grammar-constrained output on NVIDIA GPUs."
        echo ""
        echo -e "  ${CYAN}3)${RESET} ${BOLD}LM Studio${RESET}"
        echo -e "     A model you have loaded in LM Studio on this machine. Nothing is downloaded."
        echo ""
        echo -e "  ${CYAN}4)${RESET} ${BOLD}An API endpoint${RESET}"
        echo -e "     OpenAI-compatible, Azure, or Anthropic. You give the address, key and model."
        if [ "$HAS_EXTERNAL" = true ]; then
            echo ""
            echo -e "  ${CYAN}5)${RESET} ${BOLD}Keep the current setting${RESET}"
            echo -e "     $CURRENT_TEXT"
        fi
        echo ""
        if [ -n "$LOCAL_BLOCKER" ]; then
            warn "  1 and 2 are not available here: $LOCAL_BLOCKER."
        else
            echo -e "  ${DIM}$SMART_REASON${RESET}"
        fi
        REPLY_CHOICE=""
        if ! read -r -p "  Choice [1-$LAST_CHOICE, Enter = $DEFAULT_CHOICE]: " REPLY_CHOICE; then
            echo ""
            fail "No answer could be read. Run the installer again with --yes, --ollama, --llamacpp, --lmstudio or --endpoint."
        fi
        REPLY_CHOICE=$(printf '%s' "$REPLY_CHOICE" | tr -d '[:space:]')
        [ -z "$REPLY_CHOICE" ] && REPLY_CHOICE="$DEFAULT_CHOICE"

        case "$REPLY_CHOICE" in
            1|2)
                if [ -n "$LOCAL_BLOCKER" ]; then
                    warn "  Not on this machine: $LOCAL_BLOCKER."
                elif [ "$REPLY_CHOICE" = 1 ]; then BACKEND="ollama"
                else BACKEND="llamacpp"
                fi ;;
            3|4)
                KIND="endpoint"
                [ "$REPLY_CHOICE" = 3 ] && KIND="lmstudio"
                echo ""
                HELPER_RC=0
                run_helper --kind "$KIND" || HELPER_RC=$?
                if [ "$HELPER_RC" -eq 0 ]; then
                    BACKEND="external"
                elif [ "$HELPER_RC" -ne 3 ]; then
                    warn "  That did not work. Choose again, or another option."
                fi ;;
            5)
                if [ "$HAS_EXTERNAL" = true ]; then
                    BACKEND="external"
                    ok "  Keeping the current model setting: $CURRENT_TEXT"
                else
                    warn "  Enter a number from 1 to $LAST_CHOICE."
                fi ;;
            *)
                warn "  Enter a number from 1 to $LAST_CHOICE." ;;
        esac
    done
    [ "$BACKEND" = "external" ] || ok "  Backend: $(backend_label "$BACKEND")"
fi

LOCAL_MODEL=false
if [ "$BACKEND" = "ollama" ] || [ "$BACKEND" = "llamacpp" ]; then LOCAL_MODEL=true; fi

# What the chosen external model is, for the messages further down
EXTERNAL_LABEL=""
EXTERNAL_MODEL=""
EXTERNAL_URL=""
if [ "$BACKEND" = "external" ]; then
    read_current
    EXTERNAL_LABEL="${CUR_LABEL:-the configured endpoint}"
    EXTERNAL_MODEL="$CUR_MODEL"
    EXTERNAL_URL="$CUR_URL"
fi

# ---- A model on this machine: can it run, and is there room for it? ----------
if [ "$LOCAL_MODEL" = true ]; then
    if [ -n "$LOCAL_BLOCKER" ]; then
        fail "A downloaded model cannot run here: $LOCAL_BLOCKER. Run the installer again and choose LM Studio or an API endpoint (--lmstudio, or --endpoint <address>)."
    fi
    echo ""
    ok "  Model: $QUANT_NOTE"
    ok "  Context window: ${CTX_HUMAN} (${OPTIMAL_CTX} tokens, ${HEADROOM}GB of memory left beside the model)"
    if [ "$OPTIMAL_CTX" -lt 16384 ]; then
        warn "  That is a small window: PRE's own instructions and tools take about 11,000 tokens,"
        warn "  so long conversations will be cut short. More RAM, or an endpoint, lifts the limit."
        warn "  To choose a size yourself afterwards: echo 16384 > ~/.pre/context"
    fi
    if [ "$RAM_GB" -lt 32 ]; then
        warn "  RAM: ${RAM_GB}GB — functional, but 32GB+ is recommended."
    fi
    if [ -z "$GPU_BACKEND" ]; then
        warn "  No GPU driver found: the model will run on the CPU, which is slow (about 3-6 tokens a second)."
        if ! ask_yn "  Continue without a GPU? [Y/n] " "Y"; then exit 1; fi
    fi

    # Disk space, on the filesystem Ollama keeps its models on
    MODELS_FS="${OLLAMA_MODELS:-}"
    if [ -z "$MODELS_FS" ]; then
        if [ -d /usr/share/ollama/.ollama ]; then MODELS_FS="/usr/share/ollama/.ollama"
        elif [ -d "$HOME/.ollama" ]; then MODELS_FS="$HOME/.ollama"
        elif [ -d /run/systemd/system ]; then MODELS_FS="/usr/share"     # where the Ollama service will keep them
        else MODELS_FS="$HOME"
        fi
    fi
    while [ ! -d "$MODELS_FS" ] && [ "$MODELS_FS" != "/" ]; do MODELS_FS=$(dirname "$MODELS_FS"); done
    AVAIL_KB=$(df -Pk "$MODELS_FS" 2>/dev/null | tail -1 | awk '{print $4}')
    AVAIL_GB=$(( ${AVAIL_KB:-0} / 1048576 ))
    DISK_NEEDED=$((MODEL_SIZE_GB + 5))
    if [ "$AVAIL_GB" -lt "$DISK_NEEDED" ]; then
        warn "  Disk: ${AVAIL_GB}GB free under $MODELS_FS — the ${QUANT} model needs about ${MODEL_SIZE_GB}GB."
        if ! ask_yn "  Continue anyway? (fine if the model is already downloaded) [y/N] " "N"; then exit 1; fi
    else
        ok "  Disk: ${AVAIL_GB}GB free under $MODELS_FS"
    fi
fi

# ============================================================================
# Step 1: Ollama (the model for the two local choices; embeddings for the others)
# ============================================================================
ollama_up() { curl -sf --max-time 3 "http://127.0.0.1:${PORT}/api/tags" >/dev/null 2>&1; }

install_ollama() {
    local script rc=0
    script=$(mktemp)
    if ! curl -fsSL https://ollama.com/install.sh -o "$script"; then
        rm -f "$script"
        return 1
    fi
    sh "$script" || rc=$?
    rm -f "$script"
    hash -r 2>/dev/null || true
    [ "$rc" -eq 0 ] && command -v ollama >/dev/null 2>&1
}

start_ollama() {
    ollama_up && return 0
    echo "  Starting Ollama..."
    if command -v systemctl >/dev/null 2>&1 && systemctl list-unit-files ollama.service 2>/dev/null | grep -q '^ollama\.service'; then
        systemctl --no-ask-password start ollama >/dev/null 2>&1 || as_root systemctl start ollama >/dev/null 2>&1 || true
    else
        if [ -n "${PRE_PORT:-}" ] && [ -z "${OLLAMA_HOST:-}" ]; then
            OLLAMA_HOST="127.0.0.1:${PORT}" nohup ollama serve >/dev/null 2>&1 &
        else
            nohup ollama serve >/dev/null 2>&1 &
        fi
    fi
    for _ in $(seq 1 20); do
        ollama_up && return 0
        sleep 1
    done
    return 1
}

OLLAMA_READY=false
if [ "$LOCAL_MODEL" = true ]; then
    if [ "$BACKEND" = "llamacpp" ]; then
        step "Checking Ollama (model download and embeddings)"
        echo -e "  ${DIM}llama.cpp serves the model; Ollama downloads it and provides embeddings.${RESET}"
    else
        step "Checking Ollama"
    fi
    if command -v ollama >/dev/null 2>&1; then
        ok "  Ollama installed: $(ollama --version 2>&1 | grep -oE '[0-9]+\.[0-9]+(\.[0-9]+)*' | head -1)"
    else
        echo "  Ollama is not installed."
        if ask_yn "  Install Ollama with its official installer? [Y/n] " "Y"; then
            echo "  Installing Ollama..."
            install_ollama || fail "Ollama could not be installed. Install it by hand (https://ollama.com/download), then run this installer again."
            ok "  Ollama installed."
        else
            echo ""
            echo "  PRE's downloaded model needs Ollama. Install it:"
            echo "    curl -fsSL https://ollama.com/install.sh | sh"
            echo "  or run this installer again and choose LM Studio or an API endpoint."
            exit 1
        fi
    fi
    if start_ollama; then
        OLLAMA_READY=true
        ok "  Ollama running on port $PORT."
    else
        warn "  Ollama did not start."
        echo "  Run 'ollama serve' in another terminal, then run this installer again."
        exit 1
    fi
else
    step "Ollama (optional: embeddings)"
    echo -e "  ${DIM}The model runs elsewhere ($EXTERNAL_LABEL). PRE's memory search and file indexes${RESET}"
    echo -e "  ${DIM}use a small embedding model that always runs on this machine, through Ollama.${RESET}"
    if ! command -v ollama >/dev/null 2>&1; then
        if ask_yn "  Install Ollama for that (about 300MB with the embedding model)? [y/N] " "N"; then
            echo "  Installing Ollama..."
            install_ollama && ok "  Ollama installed." || warn "  Ollama could not be installed. PRE works without it; memory search falls back to keywords."
        else
            ok "  Skipping Ollama. Memory search falls back to keywords."
        fi
    else
        ok "  Ollama installed: $(ollama --version 2>&1 | grep -oE '[0-9]+\.[0-9]+(\.[0-9]+)*' | head -1)"
    fi
    if command -v ollama >/dev/null 2>&1; then
        if start_ollama; then
            OLLAMA_READY=true
            ok "  Ollama running on port $PORT."
        else
            warn "  Ollama did not start. PRE works without it; memory search falls back to keywords."
        fi
    fi
fi

# has_model NAME   Is this exact model in Ollama? (NAME without a tag means :latest)
has_model() {
    local want="$1"
    case "$want" in *:*) ;; *) want="$want:latest" ;; esac
    ollama list 2>/dev/null | awk 'NR>1 {print $1}' | grep -qxF "$want"
}

# ============================================================================
# Step 1b: llama.cpp server (llama.cpp choice only)
# Before the Ollama settings below, because this step can fall back to Ollama.
# ============================================================================
LLAMA_HOME="$HOME/.local/share/pre/llama.cpp"
LLAMA_CMD="$HOME/.local/bin/llama-server"
LLAMACPP_PORT=8080

llama_runs() { "$1" --version >/dev/null 2>&1; }

if [ "$BACKEND" = "llamacpp" ]; then
    step "Installing llama.cpp"

    LLAMA_PROBLEM=""
    EXISTING_LLAMA=$(command -v llama-server 2>/dev/null || true)
    if [ -z "$EXISTING_LLAMA" ] && [ -x "$LLAMA_CMD" ]; then EXISTING_LLAMA="$LLAMA_CMD"; fi

    if [ -n "$EXISTING_LLAMA" ] && llama_runs "$EXISTING_LLAMA"; then
        ok "  llama-server already installed: $EXISTING_LLAMA"
    else
        # Which files: the server build and, with an NVIDIA GPU, the CUDA
        # libraries it needs (the driver does not include them).
        echo "  Looking up the current llama.cpp build..."
        LLAMA_ARCH="x64"
        [ "$ARCH" = "aarch64" ] && LLAMA_ARCH="arm64"
        REL_ARGS=(--os linux --arch "$LLAMA_ARCH" --plain)
        if [ "$GPU_BACKEND" = "cuda" ]; then
            REL_ARGS+=(--gpu cuda)
            [ -n "$NV_DRIVER" ] && REL_ARGS+=(--driver "$NV_DRIVER")
        fi
        REL_OUT=$(node "$WEB_DIR/llamacpp-release.js" "${REL_ARGS[@]}" 2>/dev/null || true)
        REL_TAG=$(printf '%s\n' "$REL_OUT" | awk -F'\t' '$1=="tag" {print $2}')
        REL_NOTE=$(printf '%s\n' "$REL_OUT" | awk -F'\t' '$1=="note" {print $2}')
        REL_FILES=$(printf '%s\n' "$REL_OUT" | awk -F'\t' '$1=="file"')

        if [ -z "$REL_FILES" ]; then
            LLAMA_PROBLEM="${REL_NOTE:-No Linux build of llama.cpp was found.}"
        else
            REL_TOTAL=$(printf '%s\n' "$REL_FILES" | awk -F'\t' '{s+=$4} END {print s+0}')
            REL_NAMES=$(printf '%s\n' "$REL_FILES" | awk -F'\t' '{print $2}' | paste -sd' ' -)
            echo "  llama.cpp $REL_TAG: $REL_NAMES (${REL_TOTAL}MB)"
            [ -n "$REL_NOTE" ] && warn "  $REL_NOTE"

            STAGE=$(mktemp -d)
            rm -rf "$LLAMA_HOME"
            mkdir -p "$LLAMA_HOME" "$(dirname "$LLAMA_CMD")"
            PART=0
            while IFS=$'\t' read -r _kind _name _url _size; do
                [ -n "$_url" ] || continue
                PART=$((PART + 1))
                if ! download "$_url" "$STAGE/part$PART.tar.gz"; then
                    LLAMA_PROBLEM="The download of $_name failed."
                    break
                fi
                mkdir -p "$STAGE/part$PART"
                if ! tar xzf "$STAGE/part$PART.tar.gz" -C "$STAGE/part$PART" 2>/dev/null; then
                    LLAMA_PROBLEM="$_name could not be unpacked."
                    break
                fi
                rm -f "$STAGE/part$PART.tar.gz"
                # The server build keeps its libraries beside llama-server; the
                # CUDA package is a set of libraries that belong beside it too.
                _srv=$(find "$STAGE/part$PART" -name 'llama-server' -type f 2>/dev/null | head -1)
                if [ -n "$_srv" ]; then
                    cp -a "$(dirname "$_srv")/." "$LLAMA_HOME/"
                else
                    find "$STAGE/part$PART" \( -type f -o -type l \) -name '*.so*' -exec cp -a {} "$LLAMA_HOME/" \;
                fi
            done <<< "$REL_FILES"
            rm -rf "$STAGE"

            if [ -z "$LLAMA_PROBLEM" ] && [ ! -f "$LLAMA_HOME/llama-server" ]; then
                LLAMA_PROBLEM="The download did not contain llama-server."
            fi
            if [ -z "$LLAMA_PROBLEM" ]; then
                chmod +x "$LLAMA_HOME/llama-server"
                # A small wrapper, so the server finds the libraries beside it
                # however it is started.
                cat > "$LLAMA_CMD" <<WRAPEOF
#!/bin/bash
# llama-server, installed by PRE in $LLAMA_HOME
export LD_LIBRARY_PATH="$LLAMA_HOME\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
exec "$LLAMA_HOME/llama-server" "\$@"
WRAPEOF
                chmod +x "$LLAMA_CMD"

                # The official builds use the OpenMP runtime (libgomp), which a
                # small install may not have yet: add it and look again.
                if ! llama_runs "$LLAMA_CMD" && "$LLAMA_CMD" --version 2>&1 | grep -q 'libgomp\.so'; then
                    echo "  llama-server needs the OpenMP runtime library (libgomp). Installing it..."
                    pkg_update
                    case "$PKG_MGR" in
                        apt)    pkg_install libgomp1 || true ;;
                        dnf)    pkg_install libgomp || true ;;
                        pacman) pkg_install gcc-libs || true ;;
                    esac
                fi

                # Does it run here, and does it see the GPU?
                if ! llama_runs "$LLAMA_CMD"; then
                    _err=$("$LLAMA_CMD" --version 2>&1 | tail -1)
                    case "$_err" in
                        *GLIBC_*)
                            # Built for a newer distribution than this one
                            _need=$(printf '%s' "$_err" | sed -n 's/.*GLIBC_\([0-9.]*\).*/\1/p')
                            _have=$(ldd --version 2>/dev/null | head -1 | grep -oE '[0-9]+\.[0-9]+$' || true)
                            LLAMA_PROBLEM="The llama.cpp build needs a newer system library than this distribution has (glibc ${_need:-2.38 or later}; this machine has ${_have:-an older one})." ;;
                        *)
                            LLAMA_PROBLEM="llama-server does not start on this machine: $_err" ;;
                    esac
                elif [ "$GPU_BACKEND" = "cuda" ]; then
                    if DEV_OUT=$("$LLAMA_CMD" --list-devices 2>&1) && ! printf '%s' "$DEV_OUT" | grep -qi 'cuda'; then
                        LLAMA_PROBLEM="llama-server runs but does not see the NVIDIA GPU (a newer NVIDIA driver usually fixes this)."
                    fi
                fi
            fi
            if [ -n "$LLAMA_PROBLEM" ]; then
                rm -rf "$LLAMA_HOME"
                rm -f "$LLAMA_CMD"
            else
                ok "  llama-server installed in $LLAMA_HOME"
                echo -e "  ${DIM}Command: $LLAMA_CMD${RESET}"
            fi
        fi
    fi

    if [ -n "$LLAMA_PROBLEM" ]; then
        warn "  $LLAMA_PROBLEM"
        warn "  Using Ollama as the backend instead. It runs the same model."
        echo -e "  ${DIM}To switch to llama.cpp later, run this installer again with --llamacpp.${RESET}"
        BACKEND="ollama"
    fi
fi

# ============================================================================
# Step 2: Pull the base model (Ollama downloads it for both local choices)
# ============================================================================
if [ "$LOCAL_MODEL" = true ]; then
    step "Pulling base model ($BASE_MODEL)"

    if has_model "$BASE_MODEL"; then
        ok "  Base model already available."
    else
        echo "  Downloading ~${MODEL_SIZE_GB}GB model ($QUANT). This may take a while..."
        echo "  (Download is resumable — safe to interrupt and re-run)"
        ollama pull "$BASE_MODEL" || fail "Failed to pull $BASE_MODEL. Check the network connection and run the installer again; the download resumes."
        ok "  Base model downloaded."
    fi

    # llama.cpp reads the file straight out of Ollama's store. Right after a
    # first Ollama install that store belongs to the 'ollama' user, and this
    # account can only read it after logging in again.
    if [ "$BACKEND" = "llamacpp" ]; then
        MODEL_FILE=$(cd "$WEB_DIR" && node -e "process.stdout.write(require('./src/llamacpp-model').resolveModelPath(process.argv[1]) || '')" "$BASE_MODEL" 2>/dev/null || true)
        if [ -n "$MODEL_FILE" ] && [ -r "$MODEL_FILE" ]; then
            ok "  llama.cpp will serve $MODEL_FILE"
        else
            warn "  llama.cpp cannot read the model in Ollama's store from this login session."
            warn "  Using Ollama as the backend instead. It runs the same model."
            echo -e "  ${DIM}If Ollama was installed just now: log out and back in (your account was added to${RESET}"
            echo -e "  ${DIM}the 'ollama' group), then run this installer again with --llamacpp.${RESET}"
            BACKEND="ollama"
        fi
    fi
fi

# ============================================================================
# Step 2b: Ollama settings (Ollama choice only)
# ============================================================================
if [ "$BACKEND" = "ollama" ]; then
    step "Configuring Ollama environment"

    # Flash Attention: ON for CUDA (NVIDIA benefits), OFF if no GPU / ROCm (safe default)
    FA_VAL=0
    [ "$GPU_BACKEND" = "cuda" ] && FA_VAL=1

    KV_CACHE_TYPE="q8_0"
    [ "$QUANT" = "q4_K_M" ] && KV_CACHE_TYPE="q4_0"

    # Match OLLAMA_NUM_PARALLEL to inference-queue slot count
    NUM_PARALLEL=1
    [ "$HEADROOM" -ge 16 ] && NUM_PARALLEL=2

    # A systemd service does not read the shell profile: give it an override file
    OLLAMA_SERVICE_DIR="/etc/systemd/system/ollama.service.d"
    if command -v systemctl >/dev/null 2>&1 && systemctl is-enabled ollama >/dev/null 2>&1 && [ -d /etc/systemd/system ]; then
        OVERRIDE_TEXT="[Service]
Environment=\"OLLAMA_FLASH_ATTENTION=${FA_VAL}\"
Environment=\"OLLAMA_KV_CACHE_TYPE=${KV_CACHE_TYPE}\"
Environment=\"OLLAMA_KEEP_ALIVE=24h\"
Environment=\"OLLAMA_NUM_PARALLEL=${NUM_PARALLEL}\"
Environment=\"OLLAMA_MAX_LOADED_MODELS=1\""
        if [ "$(cat "$OLLAMA_SERVICE_DIR/pre-environment.conf" 2>/dev/null)" = "$OVERRIDE_TEXT" ]; then
            ok "  Ollama service settings already in place (FA=${FA_VAL}, KV=${KV_CACHE_TYPE}, PARALLEL=${NUM_PARALLEL})"
        elif as_root mkdir -p "$OLLAMA_SERVICE_DIR" \
            && printf '%s\n' "$OVERRIDE_TEXT" | as_root tee "$OLLAMA_SERVICE_DIR/pre-environment.conf" >/dev/null \
            && as_root systemctl daemon-reload \
            && as_root systemctl restart ollama; then
            for _ in $(seq 1 20); do ollama_up && break; sleep 1; done
            ok "  Ollama service configured (FA=${FA_VAL}, KV=${KV_CACHE_TYPE}, PARALLEL=${NUM_PARALLEL})"
        else
            warn "  The Ollama service settings could not be written (needs root). PRE still works;"
            warn "  the model just runs with Ollama's own defaults."
        fi
    fi

    # The shell profile too, for an Ollama started by hand
    if [ -n "$SHELL_RC" ]; then
        CHANGED=false
        for entry in "OLLAMA_FLASH_ATTENTION:${FA_VAL}" "OLLAMA_KV_CACHE_TYPE:${KV_CACHE_TYPE}" "OLLAMA_KEEP_ALIVE:24h" "OLLAMA_NUM_PARALLEL:${NUM_PARALLEL}" "OLLAMA_MAX_LOADED_MODELS:1"; do
            KEY="${entry%%:*}"
            VAL="${entry#*:}"
            if grep -q "^export ${KEY}=" "$SHELL_RC" 2>/dev/null; then
                if ! grep -q "^export ${KEY}=${VAL}\$" "$SHELL_RC"; then
                    sed -i "s|^export ${KEY}=.*|export ${KEY}=${VAL}|" "$SHELL_RC"
                    CHANGED=true
                fi
            else
                echo "export ${KEY}=${VAL}" >> "$SHELL_RC"
                CHANGED=true
            fi
        done
        if [ "$CHANGED" = true ]; then
            ok "  Ollama settings written to $SHELL_RC"
        else
            ok "  Ollama settings already in $SHELL_RC"
        fi
    fi
fi

# ============================================================================
# Step 2c: Embedding model
# ============================================================================
if [ "$OLLAMA_READY" = true ]; then
    step "Pulling embedding model (nomic-embed-text — experience ledger + RAG)"

    if has_model "nomic-embed-text"; then
        ok "  Embedding model already available."
    else
        echo "  Downloading nomic-embed-text (~274MB)..."
        if ollama pull nomic-embed-text && has_model "nomic-embed-text"; then
            ok "  Embedding model downloaded."
        else
            warn "  Failed to pull nomic-embed-text — memory search and RAG fall back to keywords."
        fi
    fi
fi

# ============================================================================
# Step 3: Create custom model from Modelfile (Ollama choice only)
# ============================================================================
if [ "$BACKEND" = "ollama" ]; then
step "Creating optimized model ($CUSTOM_MODEL)"

EFFECTIVE_MODELFILE="$ENGINE_DIR/Modelfile"
if [ ! -f "$EFFECTIVE_MODELFILE" ]; then
    fail "Modelfile not found at $EFFECTIVE_MODELFILE"
fi
TEMP_MODELFILE=""
if [ "$QUANT" != "q8_0" ]; then
    TEMP_MODELFILE=$(mktemp)
    sed "s|FROM gemma4:26b-a4b-it-q8_0|FROM $BASE_MODEL|" "$EFFECTIVE_MODELFILE" > "$TEMP_MODELFILE"
    EFFECTIVE_MODELFILE="$TEMP_MODELFILE"
    ok "  Using modified Modelfile with $QUANT base"
fi

if has_model "$CUSTOM_MODEL"; then
    ok "  Custom model already exists."
    if ask_yn "  Recreate from Modelfile? [y/N] " "N"; then
        ollama create "$CUSTOM_MODEL" -f "$EFFECTIVE_MODELFILE" || fail "Failed to create $CUSTOM_MODEL"
        ok "  Custom model recreated."
    fi
else
    ollama create "$CUSTOM_MODEL" -f "$EFFECTIVE_MODELFILE" || fail "Failed to create $CUSTOM_MODEL"
    ok "  Custom model created ($QUANT, dynamic context, optimized batch size)."
fi
[ -n "$TEMP_MODELFILE" ] && rm -f "$TEMP_MODELFILE"

# Fast tier model — Gemma 4 E2B for quick questions
FAST_MODEL="pre-gemma4-fast"
FAST_MODELFILE="$ENGINE_DIR/Modelfile.fast"
if [ -f "$FAST_MODELFILE" ]; then
    if has_model "$FAST_MODEL"; then
        ok "  Fast tier model already exists ($FAST_MODEL)"
    elif ask_yn "  Add the small fast model for quick questions (gemma4:e2b, ~6GB download)? [Y/n] " "Y"; then
        echo -e "  ${DIM}Pulling fast tier base model (gemma4:e2b, ~6GB)...${RESET}"
        ollama pull gemma4:e2b || warn "  Failed to pull gemma4:e2b — fast tier will be unavailable"
        if has_model "gemma4:e2b"; then
            if ollama create "$FAST_MODEL" -f "$FAST_MODELFILE" >/dev/null 2>&1; then
                ok "  Fast tier model created ($FAST_MODEL — Gemma 4 E2B)"
            else
                warn "  Failed to create $FAST_MODEL — fast tier will fall back to main model"
            fi
        fi
    else
        ok "  Skipping the fast model. Every question goes to the main model."
    fi
fi

fi  # end of the Ollama-only model steps

# ============================================================================
# Step 3.5: Optional escalation model (eGPU offload via Ollama)
# ============================================================================
# On Linux/Windows, Ollama already drives the GPU directly — escalation just
# registers a second, larger Ollama model alongside pre-gemma4 that the user
# can route to per-message via /escalate or the ↑GPU toggle in the chat.

if [ "$GPU_VRAM_GB" -ge 16 ] && [ "$OLLAMA_READY" = true ]; then
    step "Optional: escalation model (eGPU offload)"

    ESC_REPO=""; ESC_FILE=""; ESC_LABEL=""; ESC_SIZE_GB=0; ESC_GATED=false
    if [ "$GPU_VRAM_GB" -ge 80 ]; then
        ESC_REPO="bartowski/Llama-3.3-70B-Instruct-GGUF"
        ESC_FILE="Llama-3.3-70B-Instruct-Q6_K.gguf"
        ESC_LABEL="Llama-3.3-70B Q6_K"
        ESC_SIZE_GB=57; ESC_GATED=true
    elif [ "$GPU_VRAM_GB" -ge 48 ]; then
        ESC_REPO="bartowski/Llama-3.3-70B-Instruct-GGUF"
        ESC_FILE="Llama-3.3-70B-Instruct-Q4_K_M.gguf"
        ESC_LABEL="Llama-3.3-70B Q4_K_M"
        ESC_SIZE_GB=42; ESC_GATED=true
    elif [ "$GPU_VRAM_GB" -ge 24 ]; then
        ESC_REPO="bartowski/THUDM_GLM-4-32B-0414-GGUF"
        ESC_FILE="THUDM_GLM-4-32B-0414-Q4_K_M.gguf"
        ESC_LABEL="GLM-4-32B Q4_K_M"
        ESC_SIZE_GB=20; ESC_GATED=false
    else
        ESC_REPO="bartowski/DeepSeek-Coder-V2-Lite-Instruct-GGUF"
        ESC_FILE="DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf"
        ESC_LABEL="DeepSeek-Coder-V2-Lite Q4_K_M"
        ESC_SIZE_GB=10; ESC_GATED=false
    fi

    ESC_OLLAMA_NAME="pre-escalate"

    echo "  Detected ${GPU_VRAM_GB}GB GPU VRAM"
    echo "  Recommended escalation model: $ESC_LABEL (~${ESC_SIZE_GB}GB)"
    echo "  Runtime: Ollama on the GPU as '$ESC_OLLAMA_NAME'. Triggered by /escalate or the ↑GPU toggle."
    if [ "$ESC_GATED" = true ]; then
        echo "  Note: this model requires accepting Meta's Llama license on HuggingFace."
    fi

    # Offered by default beside a downloaded model; a deliberate choice otherwise
    ESC_DEFAULT="Y"; ESC_PROMPT="[Y/n]"
    if [ "$LOCAL_MODEL" = false ]; then ESC_DEFAULT="N"; ESC_PROMPT="[y/N]"; fi

    if has_model "$ESC_OLLAMA_NAME"; then
        ok "  Escalation model already installed ($ESC_OLLAMA_NAME)."
    elif ask_yn "  Install escalation model? $ESC_PROMPT " "$ESC_DEFAULT"; then
        _esc_ready=false
        while true; do
            _missing=""
            if ! command -v hf >/dev/null 2>&1; then
                _missing="${_missing}  • HuggingFace CLI ('hf') is not installed.\n"
            fi
            _hf_token="${HF_TOKEN:-}"
            if [ -z "$_hf_token" ] && [ -f "$HOME/.cache/huggingface/token" ]; then
                _hf_token="$(cat "$HOME/.cache/huggingface/token")"
            fi
            if [ -z "$_hf_token" ] && [ "$ESC_GATED" = true ]; then
                _missing="${_missing}  • HuggingFace auth token not found (required for gated model).\n"
            fi
            if [ -z "$_missing" ]; then
                [ -n "$_hf_token" ] && export HF_TOKEN="$_hf_token"
                _esc_ready=true
                break
            fi
            echo ""
            warn "  Missing prerequisites:"
            printf '%b' "$_missing"
            echo ""
            echo "  To fix, run:"
            if ! command -v hf >/dev/null 2>&1; then
                echo "    pip install --upgrade huggingface_hub"
            fi
            if [ -z "$_hf_token" ] && [ "$ESC_GATED" = true ]; then
                echo "    hf auth login    # paste token from https://huggingface.co/settings/tokens"
            fi
            echo ""
            # Nobody to wait for: asking again would go round forever
            if [ "$AUTO_YES" = true ]; then
                warn "  Skipping escalation model. Run the installer again once the above is in place."
                break
            fi
            if ask_yn "  Press Y to re-check, or N to skip the escalation model [Y/n] " "Y"; then
                export PATH="$HOME/.local/bin:$HOME/bin:$PATH"
                continue
            else
                warn "  Skipping escalation model."
                break
            fi
        done

        if [ "$_esc_ready" = true ]; then
            ESC_DIR="$PRE_DATA/models/escalation"
            mkdir -p "$ESC_DIR"

            _esc_dl_log="$(mktemp)"
            hf download "$ESC_REPO" "$ESC_FILE" --local-dir "$ESC_DIR" 2>&1 | tee "$_esc_dl_log" || true
            if [ ! -f "$ESC_DIR/$ESC_FILE" ] && grep -qiE "403|gated|access denied|restricted" "$_esc_dl_log"; then
                warn "  This model is gated — you need to accept the license on HuggingFace."
                echo "    GGUF mirror: https://huggingface.co/$ESC_REPO"
                if [ "$AUTO_YES" = false ]; then
                    xdg-open "https://huggingface.co/$ESC_REPO" >/dev/null 2>&1 || true
                    read -r -p "  Press Enter once you've accepted the license to retry, or Ctrl+C to skip: " _ || true
                    hf download "$ESC_REPO" "$ESC_FILE" --local-dir "$ESC_DIR" || \
                        warn "  Download still failed — escalation model not installed."
                fi
            fi
            rm -f "$_esc_dl_log"

            ESC_GGUF_PATH="$ESC_DIR/$ESC_FILE"
            if [ -f "$ESC_GGUF_PATH" ]; then
                # Register with Ollama
                ESC_MODELFILE="$(mktemp)"
                cat > "$ESC_MODELFILE" <<MODELFILE
FROM $ESC_GGUF_PATH
PARAMETER num_ctx 8192
PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER repeat_penalty 1.1
MODELFILE
                if ollama create "$ESC_OLLAMA_NAME" -f "$ESC_MODELFILE"; then
                    ok "  Ollama escalation model created: $ESC_OLLAMA_NAME"

                    # Record it under _provider.escalation in connections.json.
                    # A file that cannot be read is left alone, never replaced.
                    mkdir -p "$PRE_DATA"
                    if node - "$PRE_DATA/connections.json" "$ESC_OLLAMA_NAME" "$ESC_LABEL" <<'JSEOF'
const fs = require('fs');
const [p, name, label] = process.argv.slice(2);
let data = {};
if (fs.existsSync(p)) {
  try { data = JSON.parse(fs.readFileSync(p, 'utf-8').replace(/^\uFEFF/, '')); }
  catch (e) { console.error('  ' + p + ' is not valid JSON; it was left alone.'); process.exit(1); }
}
if (!data._provider || typeof data._provider !== 'object') data._provider = {};
data._provider.escalation = { enabled: true, runtime: 'ollama', model_name: name, label };
fs.writeFileSync(p, JSON.stringify(data, null, 2) + '\n', { mode: 0o600 });
JSEOF
                    then
                        ok "  Escalation model registered: $ESC_LABEL"
                    else
                        warn "  The escalation model is in Ollama but could not be recorded in connections.json."
                    fi
                else
                    warn "  ollama create failed. The GGUF is at $ESC_GGUF_PATH — retry manually."
                fi
                rm -f "$ESC_MODELFILE"
            else
                warn "  Escalation GGUF not found at $ESC_GGUF_PATH — skipping registration."
            fi
        fi
    fi
fi

# ============================================================================
# Step 4: Web GUI packages
# ============================================================================
step "Setting up Web GUI"

[ -f "$WEB_DIR/package.json" ] || fail "The Web GUI is missing ($WEB_DIR/package.json). Download PRE again: the copy in $REPO_DIR is incomplete."

echo "  Installing web dependencies (a few minutes the first time)..."
NPM_LOG=$(mktemp)
npm_install() { (cd "$WEB_DIR" && npm install --no-audit --no-fund --loglevel=error) >"$NPM_LOG" 2>&1; }
if ! npm_install; then
    warn "  npm install failed. Trying once more..."
    if ! npm_install; then
        echo ""
        tail -25 "$NPM_LOG" | sed 's/^/    /'
        rm -f "$NPM_LOG"
        echo ""
        fail "The Web GUI's packages could not be installed (npm's last lines are above). Fix that and run the installer again; everything done so far is kept."
    fi
fi
rm -f "$NPM_LOG"
ok "  Web GUI dependencies installed"

# Which page reader web_fetch will use
READER_JSON=$(cd "$WEB_DIR" && node -e "console.log(JSON.stringify(require('./src/tools/web-reader').summary()))" 2>/dev/null || true)
READER_ENGINE=$(printf '%s' "$READER_JSON" | json_field engine)
if [ "$READER_ENGINE" = "stealth-siphon" ]; then
    ok "  Page reader: full (clean text, and pages built by JavaScript)"
elif [ -n "$READER_ENGINE" ]; then
    READER_REASON=$(printf '%s' "$READER_JSON" | json_field reason)
    warn "  Page reader: basic${READER_REASON:+ ($READER_REASON)}. PRE works; pages built by JavaScript may come back empty."
fi

# ============================================================================
# Step 5: ~/.pre/ and the model choice
# ============================================================================
step "Setting up data directories"

mkdir -p "$PRE_DATA"/{sessions,memory/experience,artifacts,rag,workflows,custom_tools,training/exports,agent-checkpoints,logs}
ok "  ~/.pre/ directory structure created"

if [ "$LOCAL_MODEL" = true ]; then
    echo "$OPTIMAL_CTX" > "$PRE_DATA/context"
    ok "  Context window set to ${CTX_HUMAN} (${OPTIMAL_CTX} tokens)"

    if [ "$BACKEND" = "llamacpp" ]; then
        if run_helper --kind llamacpp --model "$BASE_MODEL" --port "$LLAMACPP_PORT" --context "$OPTIMAL_CTX" </dev/null; then
            ok "  PRE starts llama-server by itself when it needs the model."
        else
            fail "The llama.cpp setting could not be saved to ~/.pre/connections.json (see above)."
        fi
    else
        # Back to PRE's own Ollama model if another provider was active
        if ! run_helper --use ollama </dev/null; then
            fail "The model setting could not be saved to ~/.pre/connections.json (see above)."
        fi
    fi
else
    ok "  Model: $EXTERNAL_LABEL${EXTERNAL_MODEL:+ ($EXTERNAL_MODEL)} — saved in ~/.pre/connections.json"
    echo -e "  ${DIM}The context window is read from the endpoint each time PRE starts.${RESET}"
fi

# ============================================================================
# Step 6: Optional — voice tools
# ============================================================================
step "Optional: Voice Tools"

if ask_yn "  Install voice tools (Whisper STT + espeak-ng TTS + FFmpeg)? [y/N] " "N"; then
    if [ "$PKG_MGR" != "unknown" ]; then
        echo "  Installing FFmpeg and espeak-ng..."
        pkg_update
        if pkg_install ffmpeg espeak-ng; then
            ok "  FFmpeg and espeak-ng installed"
        else
            warn "  FFmpeg / espeak-ng were not installed (see above). Install them by hand to use voice."
        fi
    else
        warn "  Unknown package manager — install ffmpeg and espeak-ng manually."
    fi
    echo ""
    echo "  For Whisper STT, install via pip:"
    echo "    pip install openai-whisper"
    echo "  (requires Python 3.9+ and ~1GB disk for the base model)"
else
    ok "  Skipping voice tools."
fi

# ============================================================================
# Step 7: Optional — GNOME PIM integration
# ============================================================================
step "Optional: GNOME Calendar/Contacts/Reminders"

GNOME_DETECTED=false
if [ -n "${GNOME_DESKTOP_SESSION_ID:-}" ] || echo "${XDG_CURRENT_DESKTOP:-}" | grep -qi "gnome"; then
    GNOME_DETECTED=true
fi

if [ "$GNOME_DETECTED" = true ]; then
    if command -v gdbus >/dev/null 2>&1; then
        ok "  GNOME desktop detected with gdbus — Calendar/Contacts/Reminders will work via Evolution Data Server."
    else
        warn "  GNOME detected but gdbus not found."
        if [ "$PKG_MGR" != "unknown" ] && ask_yn "  Install evolution-data-server for calendar/contacts/reminders? [Y/n] " "Y"; then
            pkg_install evolution-data-server && ok "  evolution-data-server installed" || warn "  evolution-data-server was not installed (see above)."
        fi
    fi
else
    ok "  Non-GNOME desktop detected. Calendar/Contacts/Reminders require GNOME Evolution Data Server."
    if [ "$PKG_MGR" != "unknown" ]; then
        if ask_yn "  Install evolution-data-server anyway? (works if GNOME libs are available) [y/N] " "N"; then
            pkg_install evolution-data-server && ok "  evolution-data-server installed" || warn "  evolution-data-server was not installed (see above)."
        else
            ok "  Skipping — PRE will show a helpful message if you try to use these tools."
        fi
    fi
fi

# ============================================================================
# Step 8: Optional — desktop automation deps
# ============================================================================
step "Optional: Desktop Automation (Computer Use)"

if ask_yn "  Install desktop automation tools (xdotool, scrot, xclip, wmctrl, AT-SPI)? [y/N] " "N"; then
    if [ "$PKG_MGR" != "unknown" ]; then
        pkg_update
        NOTIFY_PKG="libnotify"
        [ "$PKG_MGR" = "apt" ] && NOTIFY_PKG="libnotify-bin"
        if pkg_install xdotool scrot xclip wmctrl "$NOTIFY_PKG"; then
            ok "  Desktop automation tools installed (X11)"
        else
            warn "  Some desktop automation tools were not installed (see above)."
        fi

        # Element-level control (AT-SPI): lets PRE act on an app's buttons,
        # fields and menus by name instead of by screen position. Installed on
        # its own line so a missing package here cannot stop the tools above.
        case "$PKG_MGR" in
            apt) pkg_install python3-gi gir1.2-atspi-2.0 at-spi2-core >/dev/null 2>&1 || true ;;
            dnf) pkg_install python3-gobject at-spi2-core >/dev/null 2>&1 || true ;;
            pacman) pkg_install python-gobject at-spi2-core >/dev/null 2>&1 || true ;;
        esac
        if python3 -c "import gi; gi.require_version('Atspi', '2.0'); from gi.repository import Atspi" 2>/dev/null; then
            ok "  Element-level control ready (AT-SPI)"
        else
            warn "  AT-SPI bindings not found. Computer Use will work in screenshot mode."
            warn "  To enable control by name, install the Python GObject bindings and the Atspi typelib."
        fi
    else
        warn "  Unknown package manager. Install manually: xdotool scrot xclip wmctrl python3-gi gir1.2-atspi-2.0 at-spi2-core"
    fi
else
    ok "  Skipping desktop automation tools."
fi

# ============================================================================
# Step 9: Launchers
# (before auto-start, which runs the same launcher)
# ============================================================================
step "Setting up launcher"

LAUNCHER_DIR="$HOME/.local/bin"
mkdir -p "$LAUNCHER_DIR"
LAUNCHER="$LAUNCHER_DIR/pre-web"
NODE_DIR="$(dirname "$(command -v node)")"

# pre-web starts whatever the chosen model needs, then the server. The folder
# node is in goes on PATH: a desktop launcher or a service does not read the
# shell profile, so a Node.js from nvm would otherwise not be found.
cat > "$LAUNCHER" <<LAUNCHEOF
#!/bin/bash
# pre-web — start the PRE Web GUI.   pre-web --open   also opens the browser
#           pre-web --status | --stop
export PATH="$NODE_DIR:$LAUNCHER_DIR:\$PATH"
exec bash "$WEB_DIR/pre-server.sh" "\$@"
LAUNCHEOF
chmod +x "$LAUNCHER"
ok "  Launcher created at $LAUNCHER"

# Terminal commands: a chat prompt (pre-cli) and direct desktop control (pre-computer)
cat > "$LAUNCHER_DIR/pre-cli" <<LAUNCHEOF
#!/bin/bash
# pre-cli — chat with PRE from the terminal (starts the server if needed)
export PATH="$NODE_DIR:$LAUNCHER_DIR:\$PATH"
exec node "$WEB_DIR/pre-cli.js" "\$@"
LAUNCHEOF
cat > "$LAUNCHER_DIR/pre-computer" <<LAUNCHEOF
#!/bin/bash
# pre-computer — operate desktop apps from the terminal
export PATH="$NODE_DIR:$LAUNCHER_DIR:\$PATH"
exec node "$WEB_DIR/pre-computer.js" "\$@"
LAUNCHEOF
chmod +x "$LAUNCHER_DIR/pre-cli" "$LAUNCHER_DIR/pre-computer"
ok "  Terminal commands created: pre-cli, pre-computer"

# Add ~/.local/bin to PATH if not already there
PATH_NOTE=""
case ":$PATH:" in
    *":$LAUNCHER_DIR:"*) ;;
    *)
        if [ -n "$SHELL_RC" ]; then
            if ! grep -q '\.local/bin' "$SHELL_RC" 2>/dev/null; then
                # shellcheck disable=SC2016
                echo 'export PATH="$HOME/.local/bin:$PATH"' >> "$SHELL_RC"
                ok "  Added ~/.local/bin to PATH in $SHELL_RC"
            fi
            PATH_NOTE="Open a new terminal first (or: source $SHELL_RC) so the commands are found."
        else
            PATH_NOTE="Add $LAUNCHER_DIR to your PATH so the commands are found."
        fi ;;
esac

# App launcher entries, with icons: PRE (the GUI; starts PRE if needed, or
# switches to its window) and PRE Terminal (the terminal chat)
if bash "$WEB_DIR/launchers/install-launchers.sh" --quiet; then
    ok "  PRE and PRE Terminal added to the app launcher, with icons"
    echo -e "  ${DIM}Right-click the PRE icon for Terminal Chat and Open in Browser.${RESET}"
else
    warn "  The app launcher entries could not be created. PRE still starts with: pre-web --open"
fi

# ============================================================================
# Step 10: Optional — auto-start (systemd user service)
# ============================================================================
step "Optional: Auto-start at Login"

if ask_yn "  Set up PRE web server to start automatically at login? [y/N] " "N"; then
    SYSTEMD_USER_DIR="$HOME/.config/systemd/user"
    mkdir -p "$SYSTEMD_USER_DIR"

    cat > "$SYSTEMD_USER_DIR/pre-server.service" <<SVCEOF
[Unit]
Description=PRE Personal Reasoning Engine — Web GUI
After=network.target

[Service]
Type=simple
WorkingDirectory=$WEB_DIR
ExecStart="$LAUNCHER"
Environment=PRE_WEB_PORT=$WEB_PORT
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
SVCEOF

    if systemctl --user daemon-reload >/dev/null 2>&1 && systemctl --user enable pre-server >/dev/null 2>&1; then
        ok "  systemd user service created and enabled"
        ok "  PRE will auto-start at login on port $WEB_PORT"
        echo -e "  ${DIM}Manage: systemctl --user start|stop|status pre-server${RESET}"
    else
        warn "  The service file was written, but systemd's user session is not reachable from here"
        warn "  (common over SSH or in a container). From a desktop login, run:"
        echo "    systemctl --user daemon-reload && systemctl --user enable --now pre-server"
    fi
else
    ok "  Skipping auto-start."
fi

# ============================================================================
# Step 10b: tinygrad setup (optional — NVIDIA GPU inference + training)
# ============================================================================
if [ "$GPU_BACKEND" = "cuda" ]; then
    step "tinygrad Setup (optional: extra GPU models + LoRA training)"

    echo -e "  ${BOLD}tinygrad${RESET} enables Llama model inference and LoRA fine-tuning on your NVIDIA GPU."
    echo -e "  PRE auto-detects your GPU at runtime — tinygrad activates when available."
    echo ""

    TG_DEFAULT="Y"; TG_PROMPT="[Y/n]"
    if [ "$LOCAL_MODEL" = false ]; then TG_DEFAULT="N"; TG_PROMPT="[y/N]"; fi

    if ask_yn "  Set up tinygrad? $TG_PROMPT " "$TG_DEFAULT"; then
        # Check for Python 3.11+
        TINYGRAD_PYTHON=""
        for PY_CMD in python3.13 python3.12 python3.11 python3; do
            if command -v "$PY_CMD" >/dev/null 2>&1; then
                PY_VER=$($PY_CMD --version 2>&1 | grep -oE '[0-9]+\.[0-9]+' | head -1)
                PY_MAJOR=$(echo "$PY_VER" | cut -d. -f1)
                PY_MINOR=$(echo "$PY_VER" | cut -d. -f2)
                if [ "${PY_MAJOR:-0}" -ge 3 ] && [ "${PY_MINOR:-0}" -ge 11 ]; then
                    TINYGRAD_PYTHON=$(command -v "$PY_CMD")
                    break
                fi
            fi
        done

        if [ -z "$TINYGRAD_PYTHON" ]; then
            warn "  Python 3.11+ not found — tinygrad requires Python 3.11 or newer."
            echo -e "  ${DIM}Install via your package manager, e.g.: sudo apt install python3.12${RESET}"
        else
            ok "  Python: $($TINYGRAD_PYTHON --version 2>&1) ($TINYGRAD_PYTHON)"

            if "$TINYGRAD_PYTHON" -c "import tinygrad" 2>/dev/null; then
                TINYGRAD_VER=$("$TINYGRAD_PYTHON" -c "import tinygrad; print(tinygrad.__version__)" 2>/dev/null || echo "unknown")
                ok "  tinygrad already installed (v${TINYGRAD_VER})"
            else
                echo "  Installing tinygrad..."
                TG_LOG=$(mktemp)
                if "$TINYGRAD_PYTHON" -m pip install tinygrad --quiet >"$TG_LOG" 2>&1 && "$TINYGRAD_PYTHON" -c "import tinygrad" 2>/dev/null; then
                    TINYGRAD_VER=$("$TINYGRAD_PYTHON" -c "import tinygrad; print(tinygrad.__version__)" 2>/dev/null || echo "unknown")
                    ok "  tinygrad installed (v${TINYGRAD_VER})"
                else
                    warn "  tinygrad was not installed:"
                    tail -3 "$TG_LOG" | sed 's/^/    /'
                    if grep -q "externally-managed-environment" "$TG_LOG"; then
                        echo -e "  ${DIM}This Python is managed by the system. Use a virtual environment, then point PRE at it${RESET}"
                        echo -e "  ${DIM}(Settings > tinygrad > Python path):${RESET}"
                        echo "    python3 -m venv ~/.pre/tinygrad-venv && ~/.pre/tinygrad-venv/bin/pip install tinygrad"
                    fi
                fi
                rm -f "$TG_LOG"
            fi

            # Verify GPU access
            if "$TINYGRAD_PYTHON" -c "import tinygrad" 2>/dev/null; then
                TINYGRAD_DEV=$(DEV=NV "$TINYGRAD_PYTHON" -c "from tinygrad import Device; print(Device.DEFAULT)" 2>/dev/null || true)
                if echo "$TINYGRAD_DEV" | grep -qi "NV\|CUDA"; then
                    ok "  GPU access verified via tinygrad (device: $TINYGRAD_DEV)"
                    echo "{\"tinygrad\":true,\"python\":\"$TINYGRAD_PYTHON\",\"device\":\"$TINYGRAD_DEV\",\"verified\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\"}" \
                        > "$PRE_DATA/tinygrad-status.json"
                else
                    warn "  tinygrad installed but GPU not accessible via DEV=NV"
                    echo -e "  ${DIM}Ensure NVIDIA drivers and CUDA toolkit are installed: nvidia-smi${RESET}"
                fi
            fi
        fi
    else
        ok "  Skipping tinygrad."
    fi
fi

# ============================================================================
# Step 10c: Machine awareness — Mechanic + Drift (optional)
# ============================================================================
# Local-first MCP servers that give PRE memory of the machine:
#   • Mechanic — baseline/anomaly ("is this normal for me?")
#   • Drift    — operational-state snapshots ("what changed since X?")
# User-level (no sudo), local-only, read-only. Consumed over MCP via
# ~/.pre/mcp.json — no code is ported into PRE.
if [ -f "$REPO_DIR/scripts/setup-machine-awareness.sh" ]; then
    step "Machine Awareness Setup (optional — Mechanic + Drift)"

    # Shared with install.sh and update.sh so fresh installs and updates provision
    # this identically. AUTO_YES → PRE_MA_YES for non-interactive installs.
    PRE_MA_YES=$([ "$AUTO_YES" = true ] && echo 1 || echo 0) \
        bash "$REPO_DIR/scripts/setup-machine-awareness.sh" || true
fi

# ============================================================================
# Step 11: Pre-warm model (Ollama choice only)
# ============================================================================
if [ "$BACKEND" = "ollama" ]; then
    step "Pre-warming model into memory"

    if ollama ps 2>/dev/null | grep -q "$CUSTOM_MODEL"; then
        ok "  Model already loaded."
    else
        echo "  Loading the model (context: ${OPTIMAL_CTX} tokens)..."
        curl -sf --max-time 300 "http://127.0.0.1:${PORT}/api/chat" \
            -d "{\"model\":\"${CUSTOM_MODEL}\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"keep_alive\":\"24h\",\"options\":{\"num_predict\":1,\"num_ctx\":${OPTIMAL_CTX}}}" \
            >/dev/null 2>&1 || true
        if ollama ps 2>/dev/null | grep -q "$CUSTOM_MODEL"; then
            ok "  Model loaded and warm."
        else
            warn "  Model may not have fully loaded. First request may be slow."
        fi
    fi
fi

# ============================================================================
# Done!
# ============================================================================
echo ""
echo -e "${BOLD}${GREEN}═══════════════════════════════════════════════════════════${RESET}"
echo -e "${BOLD}${GREEN}  PRE is installed and ready!${RESET}"
echo -e "${BOLD}${GREEN}═══════════════════════════════════════════════════════════${RESET}"
echo ""
echo -e "  ${BOLD}Start PRE:${RESET}"
echo -e "    pre-web --open    ${DIM}starts the server and opens ${RESET}${CYAN}http://localhost:${WEB_PORT}${RESET}"
echo -e "    pre-web           ${DIM}server only   (pre-web --status, pre-web --stop)${RESET}"
echo -e "    pre-cli           ${DIM}chat in the terminal — same agent and tools as the web GUI${RESET}"
echo -e "    pre-computer      ${DIM}operate desktop apps by hand, e.g. pre-computer see${RESET}"
if [ -n "$PATH_NOTE" ]; then
    echo -e "    ${YELLOW}$PATH_NOTE${RESET}"
fi
echo ""
echo -e "  ${BOLD}Model:${RESET}"
if [ "$BACKEND" = "external" ]; then
    echo -e "    $EXTERNAL_LABEL${EXTERNAL_MODEL:+, $EXTERNAL_MODEL}${EXTERNAL_URL:+  ($EXTERNAL_URL)}"
    echo -e "    ${DIM}Change it in Settings, or run this installer again.${RESET}"
    if [ "$OLLAMA_READY" != true ]; then
        echo -e "    ${DIM}No Ollama: memory search and file indexes use keywords instead of embeddings.${RESET}"
    fi
else
    echo -e "    Gemma 4 ${QUANT} through $(backend_label "$BACKEND")  |  Context: ${CTX_HUMAN}"
    if [ "$GPU_VRAM_GB" -gt 0 ]; then
        echo -e "    GPU: ${GPU_NAME}  |  VRAM: ${GPU_VRAM_GB}GB  |  RAM: ${RAM_GB}GB"
    else
        echo -e "    GPU: ${GPU_NAME:-none (CPU)}  |  RAM: ${RAM_GB}GB"
    fi
    if [ -n "$GPU_BACKEND" ]; then
        echo -e "    ${DIM}Expect ~30-70+ tok/s with GPU acceleration.${RESET}"
    else
        echo -e "    ${YELLOW}No GPU detected — expect ~3-6 tok/s (CPU mode).${RESET}"
        echo -e "    ${DIM}Install NVIDIA drivers for GPU acceleration, then run the installer again.${RESET}"
    fi
    if [ "$BACKEND" = "llamacpp" ]; then
        echo -e "    ${DIM}PRE starts llama-server itself; the first answer waits for the model to load.${RESET}"
    fi
fi
echo ""
