#!/bin/bash
# install.sh — Full setup for PRE (Personal Reasoning Engine)
#
# This script handles everything from Ollama to ready-to-run:
#   0. Checks system requirements (macOS, arch, RAM, eGPU/VRAM, disk)
#   0b. Asks where PRE's model runs: Ollama or llama.cpp (Gemma 4 downloaded to
#       this Mac), LM Studio, or an API endpoint (OpenAI-compatible, Azure, Anthropic)
#   1. Installs/verifies Ollama (required for the downloaded model; optional
#      otherwise, for embeddings)
#   1b. Configures Ollama environment (FA, keep-alive, parallelism)
#   2. Pulls the base model (q8_0 ~28GB or q4_K_M ~15GB, auto-selected)
#   2b. Pulls embedding model (nomic-embed-text for experience ledger + RAG)
#   3. Creates optimized custom model (pre-gemma4) from Modelfile
#   4. Installs Xcode CLI tools if needed
#   5. Compiles PRE CLI binary
#   6. Sets up Web GUI (npm install, terminal-notifier)
#   6b. Configures MCP integration (Claude, Codex, Antigravity)
#   7. Installs pre-launch command to ~/.local/bin
#   8. Sets up ~/.pre/ directories (sessions, memory, rag, workflows, triggers)
#   8b. Optional: ComfyUI image generation setup
#   8c. Optional: cliclick for Computer Use (desktop automation)
#   8d. Optional: Whisper + FFmpeg for voice interface
#   9. Pre-warms model into GPU memory
#   10. Optional: auto-start at login (LaunchAgent)
#
# Run time: 5-20 minutes depending on internet speed.
# Disk space required: ~28GB for model + negligible for binaries.
#
# Usage:
#   ./install.sh                 Interactive install (prompts for optional steps)
#   ./install.sh --yes           No questions: take every default
#   ./install.sh --q4            Use q4_K_M quantization (~15GB, lighter on RAM)
#   ./install.sh --q8            Use q8_0 quantization (~28GB, near-lossless)
#   ./install.sh --ollama        Model: Gemma 4 through Ollama
#   ./install.sh --llamacpp      Model: Gemma 4 through llama.cpp (Homebrew)
#   ./install.sh --lmstudio      Model: the one loaded in LM Studio on this Mac
#   ./install.sh --endpoint URL  Model: an API endpoint. With it:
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
# BASE_MODEL is set dynamically in Step 0 based on VRAM/RAM detection
CUSTOM_MODEL="pre-gemma4"

WEB_DIR="$REPO_DIR/web"
PROVIDER_HELPER="$WEB_DIR/setup-provider.js"

usage() {
    sed -n '/^# Usage:/,/^$/p' "$0" | sed 's/^# \{0,1\}//'
}

# --- Flag parsing ---
AUTO_YES=false
FORCE_Q4=false
FORCE_Q8=false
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
        --q4) FORCE_Q4=true ;;
        --q8) FORCE_Q8=true ;;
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

# Nobody to ask (piped in, or started by another program): take the defaults
# instead of stopping at the first question.
if [ "$AUTO_YES" = false ] && [ ! -t 0 ]; then
    echo "No terminal to ask questions on: taking the default answer everywhere (same as --yes)."
    AUTO_YES=true
fi

# In --yes mode, prompts auto-accept Y/n defaults and skip y/N defaults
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

# One field of a JSON line on stdin (the helpers answer in JSON)
json_field() {
    node -e 'let d="";process.stdin.on("data",c=>d+=c).on("end",()=>{try{const v=JSON.parse(d.trim().split("\n").pop())[process.argv[1]];process.stdout.write(v===undefined||v===null?"":String(v))}catch(e){}})' "$1"
}

backend_label() { [ "$1" = "llamacpp" ] && echo "llama.cpp" || echo "Ollama"; }

# The file new terminals read. A new macOS account has none yet; its login
# shell's own file is named then (and created by the first line appended to it),
# so the commands installed below are found.
shell_rc_file() {
    if [ -f "$HOME/.zshrc" ]; then echo "$HOME/.zshrc"
    elif [ -f "$HOME/.bash_profile" ]; then echo "$HOME/.bash_profile"
    elif [ -f "$HOME/.bashrc" ]; then echo "$HOME/.bashrc"
    else
        case "${SHELL:-/bin/zsh}" in
            */zsh)  echo "$HOME/.zshrc" ;;
            */bash) echo "$HOME/.bash_profile" ;;
            *)      echo "" ;;
        esac
    fi
}

step() { echo -e "\n${BOLD}${CYAN}=== $1 ===${RESET}\n"; }
ok()   { echo -e "${GREEN}$1${RESET}"; }
warn() { echo -e "${YELLOW}$1${RESET}"; }
fail() { echo -e "${RED}$1${RESET}"; exit 1; }

# Error trap — show which step failed
trap 'echo -e "\n${RED}Installation failed at line $LINENO.${RESET}\n${DIM}Re-run the script to retry — it will pick up where it left off.${RESET}"' ERR

# ============================================================================
# Step 0: System requirements
# ============================================================================
step "Checking system requirements"

# macOS version
OS=$(uname -s)
if [ "$OS" != "Darwin" ]; then
    fail "PRE requires macOS. Detected: $OS"
fi
MACOS_VER=$(sw_vers -productVersion)
MACOS_MAJOR=$(echo "$MACOS_VER" | cut -d. -f1)
ok "  macOS: $MACOS_VER"

# Architecture detection
ARCH=$(uname -m)
IS_APPLE_SILICON=false
IS_INTEL=false
if [ "$ARCH" = "arm64" ]; then
    IS_APPLE_SILICON=true
    ok "  Architecture: Apple Silicon ($ARCH)"
elif [ "$ARCH" = "x86_64" ]; then
    IS_INTEL=true
    ok "  Architecture: Intel ($ARCH)"
else
    fail "Unsupported architecture: $ARCH"
fi

# ── eGPU detection (TinyGPU: NVIDIA/AMD via Thunderbolt/USB4) ──
# TinyGPU is Tiny Corp's Apple-signed driver enabling NVIDIA Ampere+ and
# AMD RDNA3+ eGPUs for compute on macOS. Ollama 0.4+ auto-detects it.
EGPU_DETECTED=false
EGPU_VENDOR=""
EGPU_NAME=""
EGPU_VRAM_GB=0
GPU_BACKEND="metal"   # metal (Apple Silicon) or cuda (NVIDIA eGPU)

# Method 1: Check if TinyGPU driver extension is loaded
TINYGPU_LOADED=false
if systemextensionsctl list 2>/dev/null | grep -qi "tinygpu"; then
    TINYGPU_LOADED=true
fi

# Method 2: Check for TinyGPU.app
TINYGPU_APP=false
if [ -d "/Applications/TinyGPU.app" ] || [ -d "$HOME/Applications/TinyGPU.app" ]; then
    TINYGPU_APP=true
fi

# Method 3: Check system_profiler for Thunderbolt GPU devices
THUNDERBOLT_GPU=""
THUNDERBOLT_GPU=$(system_profiler SPThunderboltDataType 2>/dev/null | grep -i "NVIDIA\|GeForce\|RTX\|Radeon\|RX " | head -1 | sed 's/.*: //' || true)

if [ "$TINYGPU_LOADED" = true ] || [ "$TINYGPU_APP" = true ] || [ -n "$THUNDERBOLT_GPU" ]; then
    EGPU_DETECTED=true

    # Determine vendor from Thunderbolt info or Docker nvidia-smi
    if [ -n "$THUNDERBOLT_GPU" ]; then
        EGPU_NAME="$THUNDERBOLT_GPU"
        if echo "$THUNDERBOLT_GPU" | grep -qi "NVIDIA\|GeForce\|RTX"; then
            EGPU_VENDOR="nvidia"
        elif echo "$THUNDERBOLT_GPU" | grep -qi "AMD\|Radeon\|RX"; then
            EGPU_VENDOR="amd"
        fi
    fi

    # NVIDIA VRAM detection via Docker nvidia-smi (CUDA path requires Docker)
    if [ "$EGPU_VENDOR" = "nvidia" ] || [ "$EGPU_VENDOR" = "" ]; then
        if command -v docker &>/dev/null && docker info &>/dev/null 2>&1; then
            NVOUT=$(docker run --rm --gpus all nvidia/cuda:12.6.0-base-ubuntu24.04 \
                nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true)
            if [ -n "$NVOUT" ]; then
                EGPU_VENDOR="nvidia"
                [ -z "$EGPU_NAME" ] && EGPU_NAME=$(echo "$NVOUT" | cut -d',' -f1 | xargs)
                VRAM_MIB=$(echo "$NVOUT" | grep -oE '[0-9]+' | tail -1)
                if [ -n "$VRAM_MIB" ] && [ "$VRAM_MIB" -gt 0 ] 2>/dev/null; then
                    EGPU_VRAM_GB=$((VRAM_MIB / 1024))
                fi
            fi
        fi
    fi

    if [ "$EGPU_VENDOR" = "nvidia" ]; then
        GPU_BACKEND="cuda"
    fi

    ok "  eGPU: ${EGPU_NAME:-detected} (${EGPU_VENDOR:-unknown}, TinyGPU)"
    if [ "$EGPU_VRAM_GB" -gt 0 ]; then
        ok "  eGPU VRAM: ${EGPU_VRAM_GB}GB"
    fi
fi

# ── What stops a downloaded model from running here ──
# LM Studio and API endpoints are not affected, so these are only errors once
# Ollama or llama.cpp is chosen (Step 0b).
LOCAL_BLOCKER=""
LOCAL_BLOCKER_HINT=""
if [ "$IS_INTEL" = true ] && [ "$EGPU_DETECTED" = false ]; then
    LOCAL_BLOCKER="an Intel Mac needs an eGPU (NVIDIA Ampere+ or AMD RDNA3+) with the TinyGPU driver to run the downloaded model"
    LOCAL_BLOCKER_HINT="  Install TinyGPU: curl -fsSL https://raw.githubusercontent.com/tinygrad/tinygrad/master/extra/setup_tinygpu_osx.sh | sh
  More info: https://docs.tinygrad.org/tinygpu/"
fi

# macOS version: Apple Silicon needs 14+, Intel eGPU needs 12.1+ (TinyGPU minimum)
if [ "$IS_APPLE_SILICON" = true ] && [ "$MACOS_MAJOR" -lt 14 ]; then
    fail "Apple Silicon PRE requires macOS 14 (Sonoma) or later. Detected: $MACOS_VER"
elif [ "$IS_INTEL" = true ] && [ "$MACOS_MAJOR" -lt 12 ]; then
    fail "Intel eGPU PRE requires macOS 12.1 (Monterey) or later. Detected: $MACOS_VER"
fi

# Check Docker for NVIDIA eGPU (required for CUDA compilation)
if [ "$EGPU_VENDOR" = "nvidia" ]; then
    if ! command -v docker &>/dev/null; then
        warn "  Docker Desktop not found. Required for NVIDIA eGPU CUDA path."
        warn "  Install from: https://www.docker.com/products/docker-desktop/"
        if ! ask_yn "  Continue without Docker? (eGPU may not work) [y/N] " "N"; then exit 1; fi
    elif ! docker info &>/dev/null 2>&1; then
        warn "  Docker Desktop is installed but not running. Start it for NVIDIA eGPU support."
    else
        ok "  Docker: running (required for NVIDIA CUDA on macOS)"
    fi
fi

# Internal GPU info (Apple Silicon Metal)
GPU_INFO=$(system_profiler SPDisplaysDataType 2>/dev/null | grep "Chipset Model" | head -1 | sed 's/.*: //')
if [ -n "$GPU_INFO" ]; then
    ok "  GPU: $GPU_INFO (Metal)"
fi

# RAM
RAM_BYTES=$(sysctl -n hw.memsize)
RAM_GB=$((RAM_BYTES / 1073741824))

# RAM a downloaded model needs:
#   Apple Silicon (unified memory): model + KV cache + OS all share RAM → 32GB+
#   Intel + eGPU: model lives on eGPU VRAM, RAM just for KV cache + OS → 16GB+
ok "  RAM: ${RAM_GB}GB"
if [ -z "$LOCAL_BLOCKER" ]; then
    if [ "$IS_APPLE_SILICON" = true ] && [ "$RAM_GB" -lt 32 ]; then
        LOCAL_BLOCKER="this Mac has ${RAM_GB}GB of memory and the downloaded model needs at least 32GB"
    elif [ "$IS_INTEL" = true ] && [ "$RAM_GB" -lt 16 ]; then
        LOCAL_BLOCKER="this Mac has ${RAM_GB}GB of RAM and the downloaded model needs at least 16GB"
    fi
fi

# ============================================================================
# Step 0a: Node.js (the Web GUI and the model choices below need it)
# ============================================================================
step "Checking Node.js"

# none | old (the Web GUI does not start) | partial (runs; the page reader falls back) | ok
node_state() {
    command -v node >/dev/null 2>&1 || { echo none; return; }
    node -e '
        const [M, m] = process.versions.node.split(".").map(Number);
        const runs = (M === 20 && m >= 16) || (M === 22 && m >= 3) || M >= 23;
        const full = (M === 20 && m >= 19) || (M === 22 && m >= 13) || M >= 24;
        console.log(full ? "ok" : runs ? "partial" : "old");
    ' 2>/dev/null || echo old
}

NODE_STATE=$(node_state)
if [ "$NODE_STATE" = "none" ] || [ "$NODE_STATE" = "old" ]; then
    if [ "$NODE_STATE" = "none" ]; then
        echo "  Node.js is not installed."
    else
        warn "  Node.js $(node --version 2>/dev/null) is too old for PRE's Web GUI (needs 20.16+, 22.3+, or newer)."
    fi
    if command -v brew >/dev/null 2>&1; then
        if ask_yn "  Install Node.js with Homebrew? [Y/n] " "Y"; then
            echo "  Installing Node.js..."
            BREW_LOG=$(mktemp)
            if ! brew install node >"$BREW_LOG" 2>&1; then
                tail -5 "$BREW_LOG" | sed 's/^/    /'
            fi
            rm -f "$BREW_LOG"
            hash -r 2>/dev/null || true
            NODE_STATE=$(node_state)
        fi
    else
        echo -e "  ${DIM}Install it from https://nodejs.org (the LTS installer), or with Homebrew (https://brew.sh): brew install node${RESET}"
    fi
fi

HAVE_NODE=false
case "$NODE_STATE" in
    ok)
        HAVE_NODE=true
        ok "  Node.js: $(node --version)" ;;
    partial)
        HAVE_NODE=true
        ok "  Node.js: $(node --version)"
        warn "  PRE runs on this version. Reading web pages that are built by JavaScript needs"
        warn "  Node.js 20.19+, 22.13+ or 24+; until then PRE uses its simpler page reader." ;;
    *)
        warn "  Without a current Node.js there is no Web GUI, and LM Studio or an API endpoint cannot be chosen."
        if [ "$IS_APPLE_SILICON" = true ]; then
            echo -e "  ${DIM}The terminal CLI with PRE's own Ollama model still works.${RESET}"
        fi ;;
esac

# ============================================================================
# Step 0b: Where the model runs
# ============================================================================
step "Where PRE's model runs"

# What PRE is set to use now. Running the installer again must not undo a
# working LM Studio or endpoint setup.
CUR_BUILTIN=""; CUR_LABEL=""; CUR_MODEL=""; CUR_URL=""
read_current() {
    local line
    [ "$HAVE_NODE" = true ] && [ -f "$PROVIDER_HELPER" ] || return 0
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

# LM Studio and endpoints are set up by a Node.js helper
EXTERNAL_BLOCKER=""
if [ "$HAVE_NODE" = false ]; then
    EXTERNAL_BLOCKER="they need a current Node.js (see above)"
elif [ ! -f "$PROVIDER_HELPER" ]; then
    EXTERNAL_BLOCKER="web/setup-provider.js is missing from this copy of PRE"
fi
if [ -n "$LOCAL_BLOCKER" ] && [ -n "$EXTERNAL_BLOCKER" ]; then
    fail "PRE cannot be set up yet. A downloaded model is ruled out: $LOCAL_BLOCKER. LM Studio and API endpoints are ruled out: $EXTERNAL_BLOCKER."
fi

# The recommendation among the models PRE downloads itself:
# NVIDIA eGPU (CUDA) → llama.cpp for Flash Attention + grammar;
# Apple Silicon (Metal) → Ollama (simpler, similar performance on unified memory).
if [ "$GPU_BACKEND" = "cuda" ]; then
    SMART_DEFAULT="llamacpp"
    SMART_REASON="NVIDIA GPU detected — llama.cpp gives Flash Attention and grammar-constrained output."
else
    SMART_DEFAULT="ollama"
    SMART_REASON="Apple Silicon detected — Ollama gives similar performance with simpler model management."
fi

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
    if [ -n "$EXTERNAL_BLOCKER" ]; then
        fail "LM Studio and API endpoints cannot be set up here: $EXTERNAL_BLOCKER."
    fi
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
        echo -e "     Gemma 4 on this Mac (15-28GB download). Easiest to live with."
        echo ""
        echo -e "  ${CYAN}2)${RESET} ${BOLD}llama.cpp${RESET}$MARK2"
        echo -e "     Gemma 4 on this Mac (15-28GB download), served by llama-server:"
        echo -e "     lower overhead, grammar-constrained output. Requires Homebrew."
        echo ""
        echo -e "  ${CYAN}3)${RESET} ${BOLD}LM Studio${RESET}"
        echo -e "     A model you have loaded in LM Studio on this Mac. Nothing is downloaded."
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
        elif [ -n "$EXTERNAL_BLOCKER" ]; then
            warn "  3 and 4 are not available here: $EXTERNAL_BLOCKER."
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
                    warn "  Not on this Mac: $LOCAL_BLOCKER."
                elif [ "$REPLY_CHOICE" = 1 ]; then BACKEND="ollama"
                else BACKEND="llamacpp"
                fi ;;
            3|4)
                if [ -n "$EXTERNAL_BLOCKER" ]; then
                    warn "  Not available: $EXTERNAL_BLOCKER."
                else
                    KIND="endpoint"
                    [ "$REPLY_CHOICE" = 3 ] && KIND="lmstudio"
                    echo ""
                    HELPER_RC=0
                    run_helper --kind "$KIND" || HELPER_RC=$?
                    if [ "$HELPER_RC" -eq 0 ]; then
                        BACKEND="external"
                    elif [ "$HELPER_RC" -ne 3 ]; then
                        warn "  That did not work. Choose again, or another option."
                    fi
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

# Xcode Command Line Tools. /usr/bin/clang and /usr/bin/swiftc always exist on
# macOS (they are stand-ins that offer to install the tools), so ask xcode-select
# whether the tools are really there.
HAVE_CLT=false
if xcode-select -p >/dev/null 2>&1 && xcrun --find clang >/dev/null 2>&1; then
    HAVE_CLT=true
fi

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

# ---- A model on this Mac: which build, how much context, is there room? ------
if [ "$LOCAL_MODEL" = true ]; then
    if [ -n "$LOCAL_BLOCKER" ]; then
        [ -n "$LOCAL_BLOCKER_HINT" ] && echo "$LOCAL_BLOCKER_HINT"
        fail "A downloaded model cannot run here: $LOCAL_BLOCKER. Run the installer again and choose LM Studio or an API endpoint (--lmstudio, or --endpoint <address>)."
    fi
    # The native CLI is built for a model on this Mac: ask for the tools now,
    # before the model download, not after it.
    if [ "$IS_APPLE_SILICON" = true ] && [ "$HAVE_CLT" = false ]; then
        echo ""
        warn "  Xcode Command Line Tools not found — they build PRE's native CLI."
        xcode-select --install 2>/dev/null || true
        echo "  Finish the installation in the window that opened (a few minutes),"
        echo "  then run this installer again. Nothing has been downloaded yet."
        exit 1
    fi
    echo ""

# ── Quantization selection ──
# Apple Silicon: unified memory, use RAM-based selection (current behavior)
# eGPU systems: model must fit in eGPU VRAM for full GPU acceleration
if [ "$EGPU_DETECTED" = true ] && [ "$EGPU_VRAM_GB" -gt 0 ]; then
    # eGPU with known VRAM — same logic as Windows installer
    if [ "$EGPU_VRAM_GB" -ge 28 ]; then
        BASE_MODEL="gemma4:26b-a4b-it-q8_0"
        QUANT="q8_0"
        MODEL_SIZE_GB=28
        ok "  Quant: q8_0 (near-lossless, ~28GB) — fits in ${EGPU_VRAM_GB}GB eGPU VRAM"
    else
        BASE_MODEL="gemma4:26b-a4b-it-q4_K_M"
        QUANT="q4_K_M"
        MODEL_SIZE_GB=15
        ok "  Quant: q4_K_M (~15GB) — fits in ${EGPU_VRAM_GB}GB eGPU VRAM for full acceleration"
    fi
elif [ "$EGPU_DETECTED" = true ]; then
    # eGPU detected but VRAM unknown (no Docker or AMD) — default to q4_K_M (safe)
    BASE_MODEL="gemma4:26b-a4b-it-q4_K_M"
    QUANT="q4_K_M"
    MODEL_SIZE_GB=15
    warn "  Quant: q4_K_M (~15GB) — eGPU VRAM unknown, using safe default"
    warn "  To use q8_0, ensure Docker is running and re-run the installer."
else
    # Apple Silicon unified memory — user chooses, with smart default.
    # Below 48GB the default is q4_K_M: q8_0's ~28GB leaves too little for macOS
    # and a usable context window (pre-server.sh assumes q4 there too). A q8_0
    # already downloaded by an earlier run stays the default.
    DEFAULT_QUANT_CHOICE=1
    Q8_MANIFEST="${OLLAMA_MODELS:-$HOME/.ollama/models}/manifests/registry.ollama.ai/library/gemma4/26b-a4b-it-q8_0"
    if [ "$RAM_GB" -lt 48 ] && [ ! -f "$Q8_MANIFEST" ]; then
        DEFAULT_QUANT_CHOICE=2
    fi
    if [ "$FORCE_Q4" = true ]; then
        BASE_MODEL="gemma4:26b-a4b-it-q4_K_M"
        QUANT="q4_K_M"
        MODEL_SIZE_GB=15
        ok "  Quant: q4_K_M (~15GB) — selected via --q4 flag"
    elif [ "$FORCE_Q8" = true ]; then
        BASE_MODEL="gemma4:26b-a4b-it-q8_0"
        QUANT="q8_0"
        MODEL_SIZE_GB=28
        ok "  Quant: q8_0 (near-lossless, ~28GB) — selected via --q8 flag"
    elif [ "$AUTO_YES" = true ] && [ "$DEFAULT_QUANT_CHOICE" = 2 ]; then
        BASE_MODEL="gemma4:26b-a4b-it-q4_K_M"
        QUANT="q4_K_M"
        MODEL_SIZE_GB=15
        ok "  Quant: q4_K_M (~15GB) — default for ${RAM_GB}GB of memory (--q8 to override)"
    elif [ "$AUTO_YES" = true ]; then
        BASE_MODEL="gemma4:26b-a4b-it-q8_0"
        QUANT="q8_0"
        MODEL_SIZE_GB=28
        ok "  Quant: q8_0 (near-lossless, ~28GB)"
    else
        echo ""
        echo -e "  ${BOLD}Choose model quantization:${RESET}"
        echo ""
        echo -e "  ${CYAN}1)${RESET} ${BOLD}q8_0${RESET} (~28GB) — Near-lossless (<1% quality loss)"
        echo -e "     Best reasoning accuracy. Uses more RAM, may cause pressure on 64GB systems."
        echo ""
        echo -e "  ${CYAN}2)${RESET} ${BOLD}q4_K_M${RESET} (~15GB) — Good quality (~3% quality loss)"
        echo -e "     Lighter on RAM, faster decode. Good choice if you multitask heavily."
        echo ""
        QUANT_CHOICE=""
        read -r -p "  Choice [1/2, default=${DEFAULT_QUANT_CHOICE}]: " -n 1 QUANT_CHOICE || true
        echo ""
        if [ "${QUANT_CHOICE:-$DEFAULT_QUANT_CHOICE}" = "2" ]; then
            BASE_MODEL="gemma4:26b-a4b-it-q4_K_M"
            QUANT="q4_K_M"
            MODEL_SIZE_GB=15
            ok "  Quant: q4_K_M (~15GB)"
        else
            BASE_MODEL="gemma4:26b-a4b-it-q8_0"
            QUANT="q8_0"
            MODEL_SIZE_GB=28
            ok "  Quant: q8_0 (near-lossless, ~28GB)"
        fi
    fi
fi

# Auto-size context window based on memory headroom after model weights.
# On eGPU systems (VRAM known): model + KV cache live in VRAM → headroom from VRAM.
# On Apple Silicon (unified memory): headroom from total RAM.
# This matches the Windows installer which already uses VRAM headroom for NVIDIA GPUs.
if [ "$EGPU_DETECTED" = true ] && [ "$EGPU_VRAM_GB" -gt 0 ]; then
    HEADROOM=$((EGPU_VRAM_GB - MODEL_SIZE_GB))
    # Parallel-slot headroom: subtract 4 GB GPU driver overhead (same as Windows / pre-server.sh CUDA path)
    PARALLEL_HEADROOM=$((EGPU_VRAM_GB - MODEL_SIZE_GB - 4))
    HEADROOM_SOURCE="${EGPU_VRAM_GB}GB eGPU VRAM"
else
    HEADROOM=$((RAM_GB - MODEL_SIZE_GB))
    # Parallel-slot headroom: subtract 8 GB OS overhead so NUM_PARALLEL matches
    # what pre-server.sh and inference-queue.js compute at runtime.
    PARALLEL_HEADROOM=$((RAM_GB - MODEL_SIZE_GB - 8))
    HEADROOM_SOURCE="${RAM_GB}GB RAM"
fi
if [ "$HEADROOM" -ge 68 ]; then
    OPTIMAL_CTX=131072   # 128K
elif [ "$HEADROOM" -ge 36 ]; then
    OPTIMAL_CTX=65536    # 64K
elif [ "$HEADROOM" -ge 20 ]; then
    OPTIMAL_CTX=32768    # 32K
elif [ "$HEADROOM" -ge 8 ]; then
    OPTIMAL_CTX=16384    # 16K
elif [ "$HEADROOM" -ge 4 ]; then
    OPTIMAL_CTX=8192     # 8K
else
    OPTIMAL_CTX=4096     # 4K
fi
CTX_HUMAN="$(( OPTIMAL_CTX / 1024 ))K"
ok "  Context window: ${CTX_HUMAN} (${OPTIMAL_CTX} tokens, ${HEADROOM}GB headroom from ${HEADROOM_SOURCE} after ${QUANT} model)"
if [ "$OPTIMAL_CTX" -lt 16384 ]; then
    warn "  That is a small window: PRE's own instructions and tools take about 11,000 tokens,"
    warn "  so long conversations will be cut short. The smaller model (--q4) leaves more room."
    warn "  To choose a size yourself afterwards: echo 16384 > ~/.pre/context"
fi
if [ "$RAM_GB" -lt 64 ]; then
    warn "  RAM: ${RAM_GB}GB — functional, but 64GB+ recommended for large context windows."
fi

# Disk space, on the volume Ollama keeps its models on
MODELS_FS="${OLLAMA_MODELS:-$HOME/.ollama}"
while [ ! -d "$MODELS_FS" ] && [ "$MODELS_FS" != "/" ]; do MODELS_FS=$(dirname "$MODELS_FS"); done
AVAIL_KB=$(df -k "$MODELS_FS" | tail -1 | awk '{print $4}')
AVAIL_GB=$((AVAIL_KB / 1048576))
DISK_NEEDED=$((MODEL_SIZE_GB + 5))
if [ "$AVAIL_GB" -lt "$DISK_NEEDED" ]; then
    warn "  Disk: ${AVAIL_GB}GB available — need ~${MODEL_SIZE_GB}GB for ${QUANT} model download."
    if ! ask_yn "  Continue anyway? (fine if the model is already downloaded) [y/N] " "N"; then exit 1; fi
else
    ok "  Disk: ${AVAIL_GB}GB available"
fi
else
    # The model runs elsewhere: nothing to size. These only feed the Ollama
    # settings written for the embedding model.
    BASE_MODEL=""
    QUANT="q4_K_M"
    MODEL_SIZE_GB=0
    HEADROOM="$RAM_GB"
    PARALLEL_HEADROOM=0
    OPTIMAL_CTX=0
    CTX_HUMAN=""
fi

# Ollama optimization settings derived from hardware — computed unconditionally
# so that Step 10's LaunchAgent plist always has valid values regardless of
# which backend (ollama vs llamacpp) was chosen.  Step 1b re-applies them via
# launchctl and shell profile when BACKEND=ollama.
FA_VAL=0
[ "$GPU_BACKEND" = "cuda" ] && FA_VAL=1
KV_CACHE_TYPE="q8_0"
[ "$QUANT" = "q4_K_M" ] && KV_CACHE_TYPE="q4_0"
NUM_PARALLEL=1
[ "$PARALLEL_HEADROOM" -ge 16 ] 2>/dev/null && NUM_PARALLEL=2

# ============================================================================
# Step 1: Ollama (the model for the two local choices; embeddings for the others)
# ============================================================================
PORT="${PRE_PORT:-11434}"
ollama_up() { curl -sf --max-time 3 "http://localhost:${PORT}/v1/models" >/dev/null 2>&1; }

start_ollama() {
    ollama_up && return 0
    echo "  Starting Ollama..."
    if [ -d "/Applications/Ollama.app" ]; then
        open -g -a Ollama 2>/dev/null || true
    else
        ollama serve >/dev/null 2>&1 &
    fi
    for _ in $(seq 1 20); do
        ollama_up && return 0
        sleep 1
    done
    return 1
}

# has_model NAME   Is this exact model in Ollama? (NAME without a tag means :latest)
has_model() {
    local want="$1"
    case "$want" in *:*) ;; *) want="$want:latest" ;; esac
    ollama list 2>/dev/null | awk 'NR>1 {print $1}' | grep -qxF "$want"
}

OLLAMA_READY=false
if [ "$LOCAL_MODEL" = true ]; then
    if [ "$BACKEND" = "llamacpp" ]; then
        step "Checking Ollama (model download and embeddings)"
        echo -e "  ${DIM}llama.cpp serves the model; Ollama downloads it and provides embeddings.${RESET}"
    else
        step "Checking Ollama"
    fi

    if command -v ollama &>/dev/null; then
        ok "  Ollama installed: $(ollama --version 2>&1 | grep -oE '[0-9]+\.[0-9]+(\.[0-9]+)*' | head -1)"
    else
        echo "  Ollama is not installed."
        if command -v brew &>/dev/null && ask_yn "  Install Ollama via Homebrew? [Y/n] " "Y"; then
            echo "  Installing Ollama..."
            brew install ollama || true
            hash -r 2>/dev/null || true
            command -v ollama &>/dev/null || fail "Ollama could not be installed with Homebrew. Download it from https://ollama.com/download, then run this installer again."
            ok "  Ollama installed."
        else
            echo ""
            echo "  PRE's downloaded model needs Ollama. Install it:"
            echo "    Download from https://ollama.com/download"
            echo "    — or —"
            echo "    brew install ollama   (Homebrew: https://brew.sh)"
            echo "  or run this installer again and choose LM Studio or an API endpoint."
            exit 1
        fi
    fi

    if start_ollama; then
        OLLAMA_READY=true
        ok "  Ollama running on port $PORT."
    else
        warn "  Could not start Ollama automatically."
        echo "  Please start Ollama.app or run 'ollama serve' in another terminal, then re-run this script."
        exit 1
    fi
else
    step "Ollama (optional: embeddings)"
    echo -e "  ${DIM}The model runs elsewhere ($EXTERNAL_LABEL). PRE's memory search and file indexes${RESET}"
    echo -e "  ${DIM}use a small embedding model that always runs on this Mac, through Ollama.${RESET}"
    if command -v ollama &>/dev/null; then
        ok "  Ollama installed: $(ollama --version 2>&1 | grep -oE '[0-9]+\.[0-9]+(\.[0-9]+)*' | head -1)"
    elif command -v brew &>/dev/null; then
        if ask_yn "  Install Ollama for that (about 300MB with the embedding model)? [y/N] " "N"; then
            echo "  Installing Ollama..."
            brew install ollama || true
            hash -r 2>/dev/null || true
            if command -v ollama &>/dev/null; then
                ok "  Ollama installed."
            else
                warn "  Ollama could not be installed. PRE works without it; memory search falls back to keywords."
            fi
        else
            ok "  Skipping Ollama. Memory search falls back to keywords."
        fi
    else
        ok "  Ollama is not installed. PRE works without it; memory search falls back to keywords."
    fi
    if command -v ollama &>/dev/null; then
        if start_ollama; then
            OLLAMA_READY=true
            ok "  Ollama running on port $PORT."
        else
            warn "  Ollama did not start. PRE works without it; memory search falls back to keywords."
        fi
    fi
fi

# ============================================================================
# Step 1b: llama.cpp server (llama.cpp choice only)
# Before the Ollama settings further down, because this step can fall back to Ollama.
# ============================================================================
if [ "$BACKEND" = "llamacpp" ]; then
    step "Installing llama.cpp"

    LLAMA_PROBLEM=""
    if command -v llama-server &>/dev/null; then
        ok "  llama-server already installed: $(command -v llama-server)"
    elif command -v brew &>/dev/null; then
        echo "  Installing llama.cpp via Homebrew..."
        BREW_LOG=$(mktemp)
        if brew install llama.cpp >"$BREW_LOG" 2>&1 && command -v llama-server &>/dev/null; then
            ok "  llama.cpp installed (llama-server ready)"
        else
            tail -5 "$BREW_LOG" | sed 's/^/    /'
            LLAMA_PROBLEM="llama.cpp could not be installed with Homebrew (brew install llama.cpp)."
        fi
        rm -f "$BREW_LOG"
    else
        LLAMA_PROBLEM="llama.cpp is installed through Homebrew, which this Mac does not have (https://brew.sh)."
    fi

    if [ -z "$LLAMA_PROBLEM" ] && ! llama-server --version >/dev/null 2>&1; then
        LLAMA_PROBLEM="llama-server is installed but does not start."
    fi

    if [ -n "$LLAMA_PROBLEM" ]; then
        warn "  $LLAMA_PROBLEM"
        warn "  Using Ollama as the backend instead. It runs the same model."
        echo -e "  ${DIM}To switch to llama.cpp later, run this installer again with --llamacpp.${RESET}"
        BACKEND="ollama"
    else
        # Also install ggml (separate Homebrew formula, provides libggml for CLI build)
        if command -v brew &>/dev/null && ! brew --prefix ggml &>/dev/null; then
            echo "  Installing ggml library..."
            brew install ggml --quiet 2>&1 | tail -3 || true
        fi
        LLAMACPP_PORT=8080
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

    # llama.cpp reads the file straight out of Ollama's store: make sure it is
    # where PRE will look for it.
    if [ "$BACKEND" = "llamacpp" ] && [ "$HAVE_NODE" = true ]; then
        MODEL_FILE=$(cd "$WEB_DIR" && node -e "process.stdout.write(require('./src/llamacpp-model').resolveModelPath(process.argv[1]) || '')" "$BASE_MODEL" 2>/dev/null || true)
        if [ -n "$MODEL_FILE" ] && [ -r "$MODEL_FILE" ]; then
            ok "  llama.cpp will serve $MODEL_FILE ($(du -sh "$MODEL_FILE" | cut -f1))"
        else
            warn "  The downloaded model was not found in Ollama's store, so llama.cpp has nothing to serve."
            warn "  Using Ollama as the backend instead. It runs the same model."
            BACKEND="ollama"
        fi
    fi
fi

# ============================================================================
# Step 2b: Ollama environment optimizations for Gemma 4 MoE (Ollama choice only)
# ============================================================================
if [ "$BACKEND" = "ollama" ]; then
step "Configuring Ollama environment"

# Settings tuned for Gemma 4 26B MoE:
#   FA:              0 for Metal (hybrid attention is slower/unstable), 1 for CUDA (eGPU benefits)
#   KV_CACHE_TYPE:   Match KV cache precision to model quant
#   KEEP_ALIVE=24h:  Keep model loaded in GPU memory between requests
#   NUM_PARALLEL:    Dynamic — 2 when headroom >= 16GB (concurrent background agents), else 1
#   MAX_LOADED=2:    Inference model + nomic-embed-text stay resident

# Flash Attention: off for Metal (Apple Silicon), on for CUDA (NVIDIA eGPU)
FA_VAL=0
if [ "$GPU_BACKEND" = "cuda" ]; then
    FA_VAL=1
fi

# KV cache type: match to model quant for best quality/memory tradeoff
KV_CACHE_TYPE="q8_0"
if [ "$QUANT" = "q4_K_M" ]; then
    KV_CACHE_TYPE="q4_0"
fi

# Match OLLAMA_NUM_PARALLEL to the inference-queue slot count
# 2 parallel when headroom (after 8 GB OS overhead) >= 16 GB — same
# threshold used by pre-server.sh and inference-queue.js at runtime.
NUM_PARALLEL=1
if [ "$PARALLEL_HEADROOM" -ge 16 ] 2>/dev/null; then
    NUM_PARALLEL=2
fi

OLLAMA_ENVS=(
    "OLLAMA_FLASH_ATTENTION:${FA_VAL}"
    "OLLAMA_KV_CACHE_TYPE:${KV_CACHE_TYPE}"
    "OLLAMA_KEEP_ALIVE:24h"
    "OLLAMA_NUM_PARALLEL:${NUM_PARALLEL}"
    "OLLAMA_MAX_LOADED_MODELS:2"
)
# CUDA eGPU: reserve 256MB overhead so Ollama doesn't over-commit VRAM
if [ "$GPU_BACKEND" = "cuda" ]; then
    OLLAMA_ENVS+=("OLLAMA_GPU_OVERHEAD:256000000")
fi

# Set via launchctl for the macOS Ollama.app
NEEDS_RESTART=false
for entry in "${OLLAMA_ENVS[@]}"; do
    KEY="${entry%%:*}"
    VAL="${entry#*:}"
    CURRENT=$(launchctl getenv "$KEY" 2>/dev/null || echo "")
    if [ "$CURRENT" != "$VAL" ]; then
        launchctl setenv "$KEY" "$VAL"
        NEEDS_RESTART=true
    fi
done
ok "  launchctl environment set (FA=${FA_VAL}, KV=${KV_CACHE_TYPE}, KEEP_ALIVE=24h)"

# Persist in shell profile so new terminals inherit the values
SHELL_RC=$(shell_rc_file)

if [ -n "$SHELL_RC" ]; then
    CHANGED=false
    for entry in "${OLLAMA_ENVS[@]}"; do
        KEY="${entry%%:*}"
        VAL="${entry#*:}"
        if ! grep -q "^export ${KEY}=" "$SHELL_RC" 2>/dev/null; then
            echo "export ${KEY}=${VAL}" >> "$SHELL_RC"
            CHANGED=true
        fi
    done
    if [ "$CHANGED" = true ]; then
        ok "  Ollama env vars added to $SHELL_RC"
    else
        ok "  Ollama env vars already in $SHELL_RC"
    fi
fi

# Restart Ollama if env vars changed and it's running
if [ "$NEEDS_RESTART" = true ]; then
    if pgrep -f "Ollama.app" >/dev/null 2>&1; then
        echo "  Restarting Ollama to pick up new environment..."
        pkill -f "Ollama.app" 2>/dev/null
        sleep 3
        open -a Ollama 2>/dev/null || ollama serve >/dev/null 2>&1 &
        # Wait for API
        for _ in $(seq 1 30); do
            if curl -sf "http://localhost:${PORT}/v1/models" >/dev/null 2>&1; then break; fi
            sleep 1
        done
        ok "  Ollama restarted with optimized settings"
    fi
fi
fi  # end BACKEND=ollama check for Step 1b

# ============================================================================
# Step 2c: Pull embedding model (for experience ledger semantic search)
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
            warn "  Failed to pull nomic-embed-text — experience ledger and RAG will use keyword search fallback."
        fi
    fi
fi

# ============================================================================
# Step 3: Create custom model from Modelfile (Ollama backend only)
# ============================================================================
if [ "$BACKEND" = "ollama" ] && command -v ollama &>/dev/null; then
step "Creating optimized model ($CUSTOM_MODEL)"

# The Modelfile uses q8_0 as its FROM line. If we're using q4_K_M, generate
# a modified Modelfile with the correct base model.
EFFECTIVE_MODELFILE="$ENGINE_DIR/Modelfile"
if [ ! -f "$EFFECTIVE_MODELFILE" ]; then
    fail "Modelfile not found at $EFFECTIVE_MODELFILE"
fi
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

# Fast tier model — Gemma 4 E2B for quick Q&A (~140 tok/s, 2x main model)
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

fi

# ============================================================================
# Step 3.5: Optional escalation model (eGPU offload via tinygrad)
# ============================================================================
# Installs a second, larger model that PRE can route to per-message via the
# /escalate command or the ↑GPU toggle in the chat input. macOS uses tinygrad
# as the runtime (because Ollama's Gemma path holds the eGPU). VRAM headroom
# picks the recommended tier; the user can decline or pick differently.

if [ "$EGPU_DETECTED" = true ] && [ "$EGPU_VRAM_GB" -ge 16 ]; then
    step "Optional: escalation model (eGPU offload)"

    ESC_REPO=""; ESC_FILE=""; ESC_LABEL=""; ESC_TOKENIZER=""; ESC_SIZE_GB=0; ESC_GATED=false
    if [ "$EGPU_VRAM_GB" -ge 80 ]; then
        ESC_REPO="bartowski/Llama-3.3-70B-Instruct-GGUF"
        ESC_FILE="Llama-3.3-70B-Instruct-Q6_K.gguf"
        ESC_TOKENIZER="meta-llama/Llama-3.3-70B-Instruct"
        ESC_LABEL="Llama-3.3-70B Q6_K"
        ESC_SIZE_GB=57; ESC_GATED=true
    elif [ "$EGPU_VRAM_GB" -ge 48 ]; then
        ESC_REPO="bartowski/Llama-3.3-70B-Instruct-GGUF"
        ESC_FILE="Llama-3.3-70B-Instruct-Q4_K_M.gguf"
        ESC_TOKENIZER="meta-llama/Llama-3.3-70B-Instruct"
        ESC_LABEL="Llama-3.3-70B Q4_K_M"
        ESC_SIZE_GB=42; ESC_GATED=true
    elif [ "$EGPU_VRAM_GB" -ge 24 ]; then
        ESC_REPO="bartowski/THUDM_GLM-4-32B-0414-GGUF"
        ESC_FILE="THUDM_GLM-4-32B-0414-Q4_K_M.gguf"
        ESC_TOKENIZER="THUDM/GLM-4-32B-0414"
        ESC_LABEL="GLM-4-32B Q4_K_M"
        ESC_SIZE_GB=20; ESC_GATED=false
    else
        ESC_REPO="bartowski/DeepSeek-Coder-V2-Lite-Instruct-GGUF"
        ESC_FILE="DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf"
        ESC_TOKENIZER="deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct"
        ESC_LABEL="DeepSeek-Coder-V2-Lite Q4_K_M"
        ESC_SIZE_GB=10; ESC_GATED=false
    fi

    echo "  Detected ${EGPU_VRAM_GB}GB eGPU VRAM"
    echo "  Recommended escalation model: $ESC_LABEL (~${ESC_SIZE_GB}GB)"
    echo "  Runtime: tinygrad on the eGPU. Triggered by /escalate or the ↑GPU toggle."
    if [ "$ESC_GATED" = true ]; then
        echo "  Note: this model requires accepting Meta's Llama license on HuggingFace."
    fi

    if ask_yn "  Install escalation model? [Y/n] " "Y"; then
        # hf CLI + HF_TOKEN check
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
            printf "$_missing"
            echo ""
            echo "  To fix, open another terminal and run:"
            if ! command -v hf >/dev/null 2>&1; then
                echo "    pip install --upgrade huggingface_hub    # install the hf CLI"
            fi
            if [ -z "$_hf_token" ] && [ "$ESC_GATED" = true ]; then
                echo "    hf auth login                            # paste token from https://huggingface.co/settings/tokens"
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
            ESC_DIR="$HOME/.pre/models/escalation"
            mkdir -p "$ESC_DIR"

            # First attempt — may fail with 403 on gated models the user hasn't accepted
            _esc_dl_log="$(mktemp)"
            hf download "$ESC_REPO" "$ESC_FILE" --local-dir "$ESC_DIR" 2>&1 | tee "$_esc_dl_log" || true
            if [ ! -f "$ESC_DIR/$ESC_FILE" ]; then
                if grep -qiE "403|gated|access denied|restricted" "$_esc_dl_log"; then
                    warn "  This model is gated — you need to accept the license on HuggingFace."
                    echo "    GGUF mirror: https://huggingface.co/$ESC_REPO"
                    echo "    Upstream:    https://huggingface.co/$ESC_TOKENIZER"
                    open "https://huggingface.co/$ESC_TOKENIZER" 2>/dev/null || true
                    read -r -p "  Press Enter once you've accepted the license to retry, or Ctrl+C to skip: " _ || true
                    hf download "$ESC_REPO" "$ESC_FILE" --local-dir "$ESC_DIR" || \
                        warn "  Download still failed — escalation model not installed."
                fi
            fi
            rm -f "$_esc_dl_log"

            ESC_GGUF_PATH="$ESC_DIR/$ESC_FILE"
            if [ -f "$ESC_GGUF_PATH" ]; then
                # Write _provider.escalation to ~/.pre/connections.json (tinygrad runtime)
                mkdir -p "$HOME/.pre"
                CONN_JSON="$HOME/.pre/connections.json"
                # A connections.json that cannot be read is left alone, never
                # replaced: it holds every saved credential.
                if python3 - "$CONN_JSON" "$ESC_GGUF_PATH" "$ESC_TOKENIZER" "$ESC_LABEL" <<'PYEOF'
import json, os, sys
p, gguf, tok, label = sys.argv[1:5]
data = {}
if os.path.exists(p):
    try:
        with open(p, encoding="utf-8-sig") as f: data = json.load(f)
    except Exception:
        sys.stderr.write("  %s is not valid JSON; it was left alone.\n" % p)
        sys.exit(1)
if not isinstance(data, dict):
    sys.exit(1)
prov = data.setdefault("_provider", {})
prov["escalation"] = {
    "enabled": True,
    "runtime": "tinygrad",
    "model_path": gguf,
    "tokenizer_name": tok,
    "label": label,
}
os.makedirs(os.path.dirname(p), exist_ok=True)
fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, "w") as f: json.dump(data, f, indent=2)
PYEOF
                then
                    ok "  Escalation model registered: $ESC_LABEL"
                else
                    warn "  The escalation model was downloaded but could not be recorded in connections.json."
                fi
                echo "    GGUF: $ESC_GGUF_PATH"
                echo "    Tokenizer (downloads on first use): $ESC_TOKENIZER"
            else
                warn "  Escalation GGUF not found at $ESC_GGUF_PATH — skipping registration."
            fi
        fi
    fi
fi

# ============================================================================
# Step 4: Xcode Command Line Tools
# ============================================================================
step "Checking build tools"

# (HAVE_CLT was worked out before the model choice, so that a model on this Mac
# does not get downloaded before finding out the tools are missing.)

# The native CLI is built on Apple Silicon only
BUILD_CLI=false
[ "$IS_APPLE_SILICON" = true ] && BUILD_CLI=true

if [ "$HAVE_CLT" = true ]; then
    ok "  Compiler: $(clang --version 2>/dev/null | head -1)"
elif [ "$BUILD_CLI" = true ] && [ "$LOCAL_MODEL" = true ]; then
    warn "  Xcode Command Line Tools not found. Installing..."
    xcode-select --install 2>/dev/null || true
    echo "  Finish the Xcode Command Line Tools installation (a window has opened),"
    echo "  then run this installer again. Everything done so far is kept."
    exit 1
else
    BUILD_CLI=false
    warn "  Xcode Command Line Tools not found — the native CLI, the menu bar app and PRE's own window will not be built."
    echo -e "  ${DIM}PRE works without them: the Web GUI and the terminal chat (pre-cli) need only Node.js,${RESET}"
    echo -e "  ${DIM}and the PRE Desktop icon opens the GUI in your browser.${RESET}"
    echo -e "  ${DIM}To add them later: xcode-select --install, then run this installer again.${RESET}"
fi

# Swift compiler (needed for EventKit-based Calendar/Reminders tools)
if [ "$HAVE_CLT" = true ] && xcrun --find swiftc >/dev/null 2>&1; then
    ok "  Swift: $(swiftc --version 2>&1 | head -1 | sed 's/.*version: //')"
else
    warn "  swiftc not found — the Calendar, Reminders and desktop-control helpers cannot be compiled."
    warn "  Install the Xcode Command Line Tools to resolve: xcode-select --install"
fi

# Check for Metal framework (Apple Silicon only)
if [ "$BUILD_CLI" = true ]; then
    if ! xcrun --sdk macosx --show-sdk-path &>/dev/null; then
        warn "  macOS SDK not found. You may need to run: xcode-select --install"
    fi
fi

# ============================================================================
# Step 5: Build PRE
# ============================================================================
if [ "$BUILD_CLI" = true ]; then
    step "Building PRE"

    cd "$ENGINE_DIR"
    make clean 2>/dev/null || true
    make pre telegram menubar desktop 2>&1 | tail -5 || true
    if [ -x "$ENGINE_DIR/pre" ]; then
        ok "  Built: pre ($(du -sh pre | cut -f1))"
    elif [ "$BACKEND" = "ollama" ]; then
        fail "Build failed — 'pre' binary not found. Run 'make -C \"$ENGINE_DIR\" pre' to see the full output."
    else
        warn "  The native CLI did not build (run 'make -C \"$ENGINE_DIR\" pre' to see why)."
        warn "  pre-launch opens the terminal chat instead, which is what this model choice uses anyway."
    fi
    if [ -x "$ENGINE_DIR/pre-telegram" ]; then
        ok "  Built: pre-telegram ($(du -sh pre-telegram | cut -f1))"
    fi
    if [ -x "$ENGINE_DIR/PRE.app/Contents/MacOS/pre-menubar" ]; then
        ok "  Built: PRE.app (menu bar helper)"
    fi
    if [ -x "$ENGINE_DIR/PRE Desktop.app/Contents/MacOS/pre-desktop" ]; then
        ok "  Built: PRE Desktop.app (native desktop wrapper)"
    fi
    cd "$REPO_DIR"
elif [ "$IS_APPLE_SILICON" = true ]; then
    step "Skipping the native build (no Xcode Command Line Tools)"
    ok "  The Web GUI and the terminal chat (pre-cli) will be your interfaces."
else
    step "Skipping CLI build (Intel — Web GUI only)"
    ok "  CLI requires Apple Silicon (arm64). Web GUI will be your interface."
    ok "  Access PRE at http://localhost:7749 after installation."

    # Still build the desktop app and menu bar — they work on Intel
    if [ "$HAVE_CLT" = true ] && xcrun --find swiftc >/dev/null 2>&1; then
        cd "$ENGINE_DIR"
        make menubar desktop 2>&1 | tail -3 || true
        if [ -x "$ENGINE_DIR/PRE.app/Contents/MacOS/pre-menubar" ]; then
            ok "  Built: PRE.app (menu bar helper)"
        fi
        if [ -x "$ENGINE_DIR/PRE Desktop.app/Contents/MacOS/pre-desktop" ]; then
            ok "  Built: PRE Desktop.app (native desktop wrapper)"
        fi
        cd "$REPO_DIR"
    fi
fi

# ============================================================================
# Step 6: Web GUI dependencies
# ============================================================================
step "Setting up Web GUI"

WEB_READY=false
if [ ! -f "$WEB_DIR/package.json" ]; then
    warn "  Web GUI not found at $WEB_DIR — skipping."
elif [ "$HAVE_NODE" = false ]; then
    warn "  No current Node.js — the Web GUI was not set up."
    warn "  Install Node.js (brew install node) and run this installer again to add it."
    echo -e "  ${DIM}The CLI works without Node.js. Web GUI is optional.${RESET}"
else
    echo "  Installing web dependencies (a minute or two the first time)..."
    NPM_LOG=$(mktemp)
    npm_install() { (cd "$WEB_DIR" && npm install --no-audit --no-fund --loglevel=error) >"$NPM_LOG" 2>&1; }
    if npm_install; then
        WEB_READY=true
    else
        warn "  npm install failed. Trying once more..."
        if npm_install; then WEB_READY=true; fi
    fi
    if [ "$WEB_READY" = true ]; then
        ok "  Web GUI dependencies installed"
    else
        echo ""
        tail -25 "$NPM_LOG" | sed 's/^/    /'
        echo ""
        if [ "$LOCAL_MODEL" = true ] && [ "$IS_APPLE_SILICON" = true ]; then
            warn "  The Web GUI's packages could not be installed (npm's last lines are above)."
            warn "  The terminal CLI still works. Fix the above and run the installer again for the Web GUI."
        else
            rm -f "$NPM_LOG"
            fail "The Web GUI's packages could not be installed (npm's last lines are above). Fix that and run the installer again; everything done so far is kept."
        fi
    fi
    rm -f "$NPM_LOG"

    if [ "$WEB_READY" = true ]; then
        # Which page reader web_fetch will use
        READER_JSON=$(cd "$WEB_DIR" && node -e "console.log(JSON.stringify(require('./src/tools/web-reader').summary()))" 2>/dev/null || true)
        READER_ENGINE=$(printf '%s' "$READER_JSON" | json_field engine)
        if [ "$READER_ENGINE" = "stealth-siphon" ]; then
            ok "  Page reader: full (clean text, and pages built by JavaScript)"
        elif [ -n "$READER_ENGINE" ]; then
            READER_REASON=$(printf '%s' "$READER_JSON" | json_field reason)
            warn "  Page reader: basic${READER_REASON:+ ($READER_REASON)}. PRE works; pages built by JavaScript may come back empty."
        fi
    fi

    # Install terminal-notifier for clickable cron notifications
    if ! command -v terminal-notifier &>/dev/null; then
        if command -v brew &>/dev/null; then
            echo "  Installing terminal-notifier (clickable cron notifications)..."
            brew install terminal-notifier --quiet 2>&1 | tail -1 || true
            if command -v terminal-notifier &>/dev/null; then
                ok "  terminal-notifier installed"
            else
                warn "  terminal-notifier was not installed — cron notifications will use basic osascript."
            fi
        else
            warn "  terminal-notifier not found — cron notifications will use basic osascript."
            echo -e "  ${DIM}Install later with: brew install terminal-notifier${RESET}"
        fi
    else
        ok "  terminal-notifier available (clickable cron notifications)"
    fi
fi
cd "$REPO_DIR"

# ============================================================================
# Step 6b: MCP integration (Claude Code / Claude Desktop / Codex / Antigravity)
# ============================================================================
step "MCP Integration (use PRE from Claude, Codex, Antigravity, or other AI tools)"

if [ "$HAVE_NODE" = false ]; then
    warn "  Skipped: the MCP server runs on Node.js. Install it and run the installer again."
else

MCP_STDIO_PATH="$WEB_DIR/mcp-stdio.js"

# What the other tools are told about PRE's model
if [ "$LOCAL_MODEL" = true ]; then
    PRE_MODEL_SENTENCE="PRE is a local AI agent running on this machine ($(backend_label "$BACKEND") + Gemma 4, ${CTX_HUMAN} context).
It is available as an MCP tool to offload execution-heavy tasks at zero API token cost."
    PRE_COST_NOTE="execution-heavy tasks to your local model ${BOLD}at zero token cost${RESET}."
else
    PRE_MODEL_SENTENCE="PRE is an AI agent running on this machine; its model is ${EXTERNAL_LABEL}${EXTERNAL_MODEL:+ ($EXTERNAL_MODEL)}.
It is available as an MCP tool to offload execution-heavy tasks."
    PRE_COST_NOTE="execution-heavy tasks to PRE and its tools (model: ${EXTERNAL_LABEL})."
fi

# add_mcp_server FILE   Adds PRE under mcpServers and keeps everything else. A
# file that cannot be read as JSON is left untouched (it used to be replaced,
# losing every other server in it).
add_mcp_server() {
    node - "$1" "$MCP_STDIO_PATH" <<'JSEOF'
const fs = require('fs');
const [p, entry] = process.argv.slice(2);
let cfg = {};
if (fs.existsSync(p)) {
  const text = fs.readFileSync(p, 'utf-8').replace(/^\uFEFF/, '');
  if (text.trim()) {
    try { cfg = JSON.parse(text); } catch (e) { process.exit(1); }
  }
}
if (!cfg || typeof cfg !== 'object' || Array.isArray(cfg)) process.exit(1);
if (!cfg.mcpServers || typeof cfg.mcpServers !== 'object') cfg.mcpServers = {};
cfg.mcpServers.pre = { command: 'node', args: [entry] };
fs.writeFileSync(p, JSON.stringify(cfg, null, 2) + '\n');
JSEOF
}
MCP_SNIPPET="{\"mcpServers\":{\"pre\":{\"command\":\"node\",\"args\":[\"$MCP_STDIO_PATH\"]}}}"
MCP_TOOLS_CONFIGURED=0

# Shared delegation instructions — written to each tool's instructions file
PRE_DELEGATION_BLOCK="## PRE — Local AI Agent (MCP)

${PRE_MODEL_SENTENCE}

### When to delegate to PRE (\`pre_agent\` or \`pre_chat\`):
- System info, disk, network, process checks
- File search, reading, and directory listing
- Git operations and status checks
- Shell command execution
- Summarization, translation, data formatting
- Simple factual questions
- Memory search (\`pre_memory_search\`)

### When to handle directly (do NOT delegate):
- Complex code generation and software architecture
- Security reviews and vulnerability analysis
- Nuanced multi-factor analysis and bug reasoning
- Any task where frontier reasoning quality is critical

### MCP tools:
- \`pre_agent\` — Full agentic task with 70+ tools (file I/O, shell, web, macOS apps, RAG, etc.)
- \`pre_chat\` — Quick Q&A without tools (fastest)
- \`pre_memory_search\` — Search PRE's persistent memory store
- \`pre_sessions\` — List recent PRE sessions"

# Helper: append PRE delegation instructions to a file if not already present
write_delegation_instructions() {
    local target_file="$1"
    local tool_name="$2"
    if [ -f "$target_file" ] && grep -q "## PRE — Local AI Agent" "$target_file" 2>/dev/null; then
        ok "  PRE delegation instructions already in $tool_name instructions."
    else
        # Append with a blank line separator
        if [ -f "$target_file" ] && [ -s "$target_file" ]; then
            printf '\n\n%s\n' "$PRE_DELEGATION_BLOCK" >> "$target_file"
        else
            printf '%s\n' "$PRE_DELEGATION_BLOCK" > "$target_file"
        fi
        ok "  Wrote PRE delegation guidelines to $tool_name instructions."
    fi
}

# ── Claude ──────────────────────────────────────────────────────────────────

CLAUDE_DESKTOP_CONFIG="$HOME/Library/Application Support/Claude/claude_desktop_config.json"
CLAUDE_DETECTED=0

# Claude Desktop
if [ -d "$HOME/Library/Application Support/Claude" ]; then
    CLAUDE_DETECTED=1
    echo "  Claude Desktop detected."
    echo ""
    echo -e "  PRE can serve as an MCP tool for Claude, letting Claude delegate"
    echo -e "  $PRE_COST_NOTE"
    echo ""
    if ask_yn "  Add PRE to Claude Desktop? [Y/n] " "Y"; then
        if [ -f "$CLAUDE_DESKTOP_CONFIG" ]; then
            if grep -q '"pre"' "$CLAUDE_DESKTOP_CONFIG" 2>/dev/null; then
                ok "  PRE already configured in Claude Desktop."
            else
                if add_mcp_server "$CLAUDE_DESKTOP_CONFIG"; then
                    ok "  PRE added to Claude Desktop config."
                    warn "  Restart Claude Desktop to activate."
                else
                    warn "  Claude Desktop's config could not be read as JSON, so it was left alone."
                    warn "  Add PRE by hand: $CLAUDE_DESKTOP_CONFIG"
                fi
            fi
        else
            mkdir -p "$(dirname "$CLAUDE_DESKTOP_CONFIG")"
            echo "$MCP_SNIPPET" | node -e "process.stdout.write(JSON.stringify(JSON.parse(require('fs').readFileSync('/dev/stdin','utf-8')),null,2)+'\n')" > "$CLAUDE_DESKTOP_CONFIG" 2>/dev/null \
                || echo "$MCP_SNIPPET" > "$CLAUDE_DESKTOP_CONFIG"
            ok "  Created Claude Desktop config with PRE."
            warn "  Restart Claude Desktop to activate."
        fi
        MCP_TOOLS_CONFIGURED=$((MCP_TOOLS_CONFIGURED + 1))
    else
        echo "  Skipped. You can add it later — see the README."
    fi
fi

# Claude Code
if [ -d "$HOME/.claude" ]; then
    CLAUDE_DETECTED=1
    ok "  Claude Code detected."
    echo ""
    echo -e "  ${BOLD}To use PRE from Claude Code:${RESET}"
    echo -e "  Add to your project ${CYAN}.mcp.json${RESET} or global settings:"
    echo ""
    echo -e "    ${DIM}{${RESET}"
    echo -e "    ${DIM}  \"mcpServers\": {${RESET}"
    echo -e "    ${DIM}    \"pre\": {${RESET}"
    echo -e "    ${DIM}      \"command\": \"node\",${RESET}"
    echo -e "    ${DIM}      \"args\": [\"${MCP_STDIO_PATH}\"]${RESET}"
    echo -e "    ${DIM}    }${RESET}"
    echo -e "    ${DIM}  }${RESET}"
    echo -e "    ${DIM}}${RESET}"
    echo ""
fi

# Write delegation instructions for Claude (CLAUDE.md in home dir)
if [ "$CLAUDE_DETECTED" -eq 1 ]; then
    CLAUDE_MD="$HOME/CLAUDE.md"
    write_delegation_instructions "$CLAUDE_MD" "CLAUDE.md"
fi

# ── Codex (OpenAI) ──────────────────────────────────────────────────────────

CODEX_CONFIG="$HOME/.codex/config.toml"
if [ -d "$HOME/.codex" ] || command -v codex &>/dev/null; then
    echo ""
    echo "  Codex detected."
    echo ""
    if ask_yn "  Add PRE as an MCP server for Codex? [Y/n] " "Y"; then
        # Add MCP server to config.toml
        if [ -f "$CODEX_CONFIG" ] && grep -q '\[mcp_servers\.pre\]' "$CODEX_CONFIG" 2>/dev/null; then
            ok "  PRE already configured in Codex."
        else
            # Append TOML block to config
            {
                echo ""
                echo "[mcp_servers.pre]"
                echo "command = \"node\""
                echo "args = [\"$MCP_STDIO_PATH\"]"
            } >> "$CODEX_CONFIG"
            ok "  PRE added to Codex config ($CODEX_CONFIG)."
            MCP_TOOLS_CONFIGURED=$((MCP_TOOLS_CONFIGURED + 1))
        fi

        # Write delegation instructions to Codex instructions file
        CODEX_INSTRUCTIONS="$HOME/.codex/instructions.md"
        write_delegation_instructions "$CODEX_INSTRUCTIONS" "Codex (instructions.md)"
    else
        echo "  Skipped. Add manually to ~/.codex/config.toml — see the README."
    fi
fi

# ── Antigravity (Google) ────────────────────────────────────────────────────

ANTIGRAVITY_SETTINGS="$HOME/.gemini/settings.json"
if [ -d "$HOME/.gemini" ] || [ -d "$HOME/.antigravity" ] || command -v agy &>/dev/null; then
    echo ""
    echo "  Antigravity detected."
    echo ""
    if ask_yn "  Add PRE as an MCP server for Antigravity? [Y/n] " "Y"; then
        # Merge PRE into settings.json mcpServers
        if [ -f "$ANTIGRAVITY_SETTINGS" ] && grep -q '"pre"' "$ANTIGRAVITY_SETTINGS" 2>/dev/null; then
            ok "  PRE already configured in Antigravity."
        else
            mkdir -p "$(dirname "$ANTIGRAVITY_SETTINGS")"
            if add_mcp_server "$ANTIGRAVITY_SETTINGS"; then
                ok "  PRE added to Antigravity settings ($ANTIGRAVITY_SETTINGS)."
                MCP_TOOLS_CONFIGURED=$((MCP_TOOLS_CONFIGURED + 1))
            else
                warn "  Antigravity's settings could not be read as JSON, so they were left alone."
                warn "  Add PRE by hand: $ANTIGRAVITY_SETTINGS"
            fi
        fi

        # Write delegation instructions to GEMINI.md
        GEMINI_MD="$HOME/.gemini/GEMINI.md"
        write_delegation_instructions "$GEMINI_MD" "Antigravity (GEMINI.md)"
    else
        echo "  Skipped. Add manually to ~/.gemini/settings.json — see the README."
    fi
fi

# ── Summary ─────────────────────────────────────────────────────────────────

echo ""
if [ "$MCP_TOOLS_CONFIGURED" -gt 0 ]; then
    ok "  Configured PRE as MCP tool for $MCP_TOOLS_CONFIGURED AI tool(s)."
fi
echo -e "  The MCP server auto-starts the inference backend and PRE — no manual launch needed."
echo -e "  See ${CYAN}web/README.md${RESET} for delegation guidelines and cost savings data."

fi  # end of the MCP step (needs Node.js)

# ============================================================================
# Step 7: Install pre-launch command + menu bar app
# ============================================================================
step "Installing pre-launch command + apps"

# Links are made here, not with 'make install': that target rebuilds the native
# CLI first, which is not built on every Mac (Intel, or no Xcode tools).
mkdir -p "$HOME/.local/bin"
chmod +x "$ENGINE_DIR/pre-launch" "$WEB_DIR/pre-computer.js" "$WEB_DIR/pre-cli.js" 2>/dev/null || true
ln -sf "$ENGINE_DIR/pre-launch" "$HOME/.local/bin/pre-launch"
ln -sf "$WEB_DIR/pre-cli.js" "$HOME/.local/bin/pre-cli"
ln -sf "$WEB_DIR/pre-computer.js" "$HOME/.local/bin/pre-computer"
# pre-web: the server launcher under a name that is on the PATH (as on Linux).
# A small script, not a link: pre-server.sh finds its folder from its own path.
rm -f "$HOME/.local/bin/pre-web"
cat > "$HOME/.local/bin/pre-web" <<LAUNCHEOF
#!/bin/bash
# pre-web — start the PRE Web GUI.   pre-web --open   also opens the browser
#           pre-web --status | --stop
exec bash "$WEB_DIR/pre-server.sh" "\$@"
LAUNCHEOF
chmod +x "$HOME/.local/bin/pre-web"
ok "  Installed pre-launch, pre-web, pre-cli, pre-computer → ~/.local/bin/"
if [ "$BACKEND" != "ollama" ] || [ ! -x "$ENGINE_DIR/pre" ]; then
    echo -e "  ${DIM}pre-launch opens the terminal chat on this setup (same as pre-cli).${RESET}"
fi

# Install PRE.app menu bar helper
if [ -d "$ENGINE_DIR/PRE.app" ] && [ -x "$ENGINE_DIR/PRE.app/Contents/MacOS/pre-menubar" ]; then
    mkdir -p "$HOME/Applications"
    rm -rf "$HOME/Applications/PRE.app"
    cp -R "$ENGINE_DIR/PRE.app" "$HOME/Applications/PRE.app"
    ok "  Installed PRE.app → ~/Applications/ (menu bar helper)"
    echo -e "  ${DIM}Start/stop PRE from the menu bar — no terminal needed.${RESET}"
fi

# App icons: PRE Desktop.app (the GUI in a window of its own; where the Swift
# compiler is missing it opens the browser instead) and PRE Terminal.app (the
# terminal chat). Opening PRE from its icon starts it if needed and switches to
# its window if it is already open.
if bash "$WEB_DIR/launchers/install-launchers.sh" --quiet; then
    ok "  Installed PRE Desktop.app and PRE Terminal.app → ~/Applications/"
    echo -e "  ${DIM}Open PRE from Launchpad, Spotlight or the Dock; right-click its Dock icon for Terminal Chat.${RESET}"
else
    warn "  The app icons could not be installed. PRE still starts with: pre-web --open"
fi

# Ensure ~/.local/bin is in PATH
if ! echo "$PATH" | grep -q "$HOME/.local/bin"; then
    SHELL_RC=$(shell_rc_file)
    if [ -n "$SHELL_RC" ]; then
        if ! grep -q '.local/bin' "$SHELL_RC" 2>/dev/null; then
            echo 'export PATH="$HOME/.local/bin:$PATH"' >> "$SHELL_RC"
            ok "  Added ~/.local/bin to PATH in $SHELL_RC"
            warn "  Run 'source $SHELL_RC' or open a new terminal to use pre-launch."
        fi
    else
        warn "  Add to your shell profile: export PATH=\"\$HOME/.local/bin:\$PATH\""
    fi
fi

# ============================================================================
# Step 8: Set up ~/.pre/ directories
# ============================================================================
step "Setting up PRE data directories"

mkdir -p "$HOME/.pre/sessions"
mkdir -p "$HOME/.pre/memory"
mkdir -p "$HOME/.pre/memory/experience"
mkdir -p "$HOME/.pre/checkpoints"
mkdir -p "$HOME/.pre/artifacts"
mkdir -p "$HOME/.pre/rag"
mkdir -p "$HOME/.pre/workflows"
mkdir -p "$HOME/.pre/custom_tools"
mkdir -p "$HOME/.pre/training/exports"
mkdir -p "$HOME/.pre/agent-checkpoints"
ok "  Created ~/.pre/sessions/"
ok "  Created ~/.pre/memory/"
ok "  Created ~/.pre/memory/experience/"
ok "  Created ~/.pre/checkpoints/"
ok "  Created ~/.pre/artifacts/"
ok "  Created ~/.pre/rag/"
ok "  Created ~/.pre/workflows/"
ok "  Created ~/.pre/custom_tools/"
ok "  Created ~/.pre/training/exports/"
ok "  Created ~/.pre/agent-checkpoints/"

# The context window and the model choice
if [ "$LOCAL_MODEL" = true ]; then
    # Read at runtime by constants.js and pre-launch
    echo "$OPTIMAL_CTX" > "$HOME/.pre/context"
    ok "  Context window: ${CTX_HUMAN} → ~/.pre/context"

    if [ "$HAVE_NODE" = true ]; then
        if [ "$BACKEND" = "llamacpp" ]; then
            if run_helper --kind llamacpp --model "$BASE_MODEL" --port "${LLAMACPP_PORT:-8080}" --context "$OPTIMAL_CTX" </dev/null; then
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
    elif [ "$BACKEND" = "llamacpp" ]; then
        warn "  Node.js is needed to save the llama.cpp setting — choose it in the Web GUI's Settings once Node.js is installed."
    fi
else
    ok "  Model: $EXTERNAL_LABEL${EXTERNAL_MODEL:+ ($EXTERNAL_MODEL)} — saved in ~/.pre/connections.json"
    echo -e "  ${DIM}The context window is read from the endpoint each time PRE starts.${RESET}"
fi

# Create default config files if they don't exist
if [ ! -f "$HOME/.pre/hooks.json" ]; then
    echo '{"hooks":[]}' > "$HOME/.pre/hooks.json"
    ok "  Created ~/.pre/hooks.json"
fi
if [ ! -f "$HOME/.pre/mcp.json" ]; then
    echo '{"servers":{}}' > "$HOME/.pre/mcp.json"
    ok "  Created ~/.pre/mcp.json"
fi
if [ ! -f "$HOME/.pre/cron.json" ]; then
    echo '[]' > "$HOME/.pre/cron.json"
    ok "  Created ~/.pre/cron.json"
fi
if [ ! -f "$HOME/.pre/triggers.json" ]; then
    echo '[]' > "$HOME/.pre/triggers.json"
    ok "  Created ~/.pre/triggers.json"
fi

# Migrate from old Flash-MoE layout if present
if [ -d "$HOME/.flash-moe" ] && [ ! -f "$HOME/.pre/.migrated" ]; then
    if [ -f "$HOME/.flash-moe/pre_history" ]; then
        cp "$HOME/.flash-moe/pre_history" "$HOME/.pre/pre_history" 2>/dev/null || true
        ok "  Migrated command history from ~/.flash-moe/"
    fi
    touch "$HOME/.pre/.migrated"
fi

# ============================================================================
# Step 8b: ComfyUI setup (optional — local image generation)
# ============================================================================
step "Image Generation Setup (optional)"

COMFYUI_DIR="$HOME/.pre/comfyui"
COMFYUI_VENV="$HOME/.pre/comfyui-venv"
COMFYUI_CONFIG="$HOME/.pre/comfyui.json"

# download_file URL DEST  Downloads to DEST.part and renames on success, so a
# failed or interrupted download is never mistaken for a finished checkpoint.
download_file() {
    curl -fL -C - --progress-bar -o "$2.part" "$1" && mv -f "$2.part" "$2"
}

# Checkpoint options
TURBO_CHECKPOINT="sd_xl_turbo_1.0_fp16.safetensors"
TURBO_URL="https://huggingface.co/stabilityai/sdxl-turbo/resolve/main/sd_xl_turbo_1.0_fp16.safetensors"
QUALITY_CHECKPOINT="Juggernaut-XL_v9_RunDiffusionPhoto_v2.safetensors"
QUALITY_REPO="RunDiffusion/Juggernaut-XL-v9"

if [ -f "$COMFYUI_CONFIG" ]; then
    ok "  ComfyUI already configured — skipping."
else
    # Check available RAM
    RAM_GB=$(sysctl -n hw.memsize 2>/dev/null | awk '{printf "%.0f", $1/1073741824}')
    if [ "$RAM_GB" -lt 64 ] 2>/dev/null; then
        warn "  Note: Your system has ${RAM_GB}GB RAM. Image generation (SDXL + Gemma 4 q8_0) works"
        warn "  best with 64GB+. You can skip this and add it later with /connections."
    fi

    echo ""
    echo -e "  ${BOLD}Install local image generation?${RESET}"
    echo -e "  This sets up ComfyUI + Stable Diffusion XL for generating images from text."
    echo -e "  ${DIM}Requires: ~8GB disk, Python 3.10-3.13 (PyTorch), ~6.5GB model download${RESET}"
    echo ""
    if ask_yn "  Install ComfyUI? [y/N] " "N"; then
        # Find a compatible Python (3.10-3.13; 3.14+ lacks PyTorch support)
        COMFYUI_PYTHON=""
        for pyver in python3.12 python3.13 python3.11 python3.10; do
            if command -v "$pyver" &>/dev/null; then
                COMFYUI_PYTHON="$pyver"
                break
            fi
        done
        # Fallback to python3 if it's in the supported range
        if [ -z "$COMFYUI_PYTHON" ] && command -v python3 &>/dev/null; then
            PY_MINOR=$(python3 -c 'import sys; print(sys.version_info.minor)')
            if [ "$PY_MINOR" -ge 10 ] && [ "$PY_MINOR" -le 13 ]; then
                COMFYUI_PYTHON="python3"
            fi
        fi

        if [ -z "$COMFYUI_PYTHON" ]; then
            warn "  Python 3.10-3.13 not found — skipping ComfyUI. PyTorch requires Python <=3.13."
            warn "  Install Python 3.12 (brew install python@3.12) and re-run."
        else
            PYTHON_VERSION=$($COMFYUI_PYTHON -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
            ok "  Python $PYTHON_VERSION found ($COMFYUI_PYTHON)"

            # Create virtual environment
            VENV_OK=true
            echo "  Creating Python virtual environment..."
            $COMFYUI_PYTHON -m venv "$COMFYUI_VENV" || { warn "  Failed to create venv — skipping."; VENV_OK=false; }

            if [ "$VENV_OK" = true ]; then
                # PyTorch (with MPS support), ComfyUI, then its requirements.
                # Any failure skips the rest of this optional step.
                echo "  Installing PyTorch (Metal/MPS)..."
                if ! "$COMFYUI_VENV/bin/pip" install --quiet torch torchvision torchaudio; then
                    COMFY_PROBLEM="PyTorch could not be installed."
                else
                    ok "  PyTorch installed with MPS support"
                    if [ ! -f "$COMFYUI_DIR/main.py" ]; then
                        echo "  Cloning ComfyUI..."
                        git clone --depth 1 https://github.com/comfyanonymous/ComfyUI "$COMFYUI_DIR" || true
                    fi
                    if [ ! -f "$COMFYUI_DIR/requirements.txt" ]; then
                        COMFY_PROBLEM="ComfyUI could not be cloned."
                    else
                        ok "  ComfyUI cloned"
                        echo "  Installing ComfyUI dependencies..."
                        if "$COMFYUI_VENV/bin/pip" install --quiet -r "$COMFYUI_DIR/requirements.txt"; then
                            ok "  Dependencies installed"
                        else
                            COMFY_PROBLEM="ComfyUI's dependencies could not be installed."
                        fi
                    fi
                fi
            fi

            if [ -n "${COMFY_PROBLEM:-}" ]; then
                warn "  $COMFY_PROBLEM Skipping image generation; re-run the installer to retry."
            elif [ "$VENV_OK" = true ]; then
                # Choose checkpoint: Quality (Juggernaut XL) or Speed (SDXL Turbo)
                CKPT_DIR="$COMFYUI_DIR/models/checkpoints"
                mkdir -p "$CKPT_DIR"

                echo ""
                echo -e "  ${BOLD}Choose image model:${RESET}"
                echo -e "  ${CYAN}1)${RESET} ${BOLD}Juggernaut XL${RESET} (recommended) — Photorealistic, excellent faces"
                echo -e "     ~30-45s per image, 25 steps at 1024x1024"
                echo -e "  ${CYAN}2)${RESET} ${BOLD}SDXL Turbo${RESET} — Fast but lower quality"
                echo -e "     ~5s per image, 4 steps at 512x512"
                echo ""
                IMG_CHOICE="1"
                if [ "$AUTO_YES" = false ]; then
                    read -p "  Choice [1/2, default=1]: " -n 1 -r IMG_CHOICE
                    echo ""
                fi

                SELECTED_CHECKPOINT=""
                if [ "$IMG_CHOICE" = "2" ]; then
                    # SDXL Turbo (speed)
                    if [ -f "$CKPT_DIR/$TURBO_CHECKPOINT" ]; then
                        ok "  SDXL Turbo checkpoint already downloaded"
                    else
                        echo "  Downloading SDXL Turbo (~6.5GB)..."
                        download_file "$TURBO_URL" "$CKPT_DIR/$TURBO_CHECKPOINT" || true
                    fi
                    if [ -f "$CKPT_DIR/$TURBO_CHECKPOINT" ]; then
                        CKPT_SIZE=$(du -sh "$CKPT_DIR/$TURBO_CHECKPOINT" | cut -f1)
                        ok "  SDXL Turbo downloaded ($CKPT_SIZE)"
                        SELECTED_CHECKPOINT="$TURBO_CHECKPOINT"
                    else
                        warn "  Download failed — you can download manually later."
                    fi
                else
                    # Juggernaut XL (quality — default)
                    if [ -f "$CKPT_DIR/$QUALITY_CHECKPOINT" ]; then
                        ok "  Juggernaut XL checkpoint already downloaded"
                    else
                        echo "  Downloading Juggernaut XL v9 (~6.6GB)..."
                        if command -v hf &>/dev/null \
                            && hf download "$QUALITY_REPO" "$QUALITY_CHECKPOINT" --local-dir "$CKPT_DIR"; then
                            rm -rf "$CKPT_DIR/.cache" 2>/dev/null || true
                        else
                            download_file "https://huggingface.co/$QUALITY_REPO/resolve/main/$QUALITY_CHECKPOINT" \
                                "$CKPT_DIR/$QUALITY_CHECKPOINT" || true
                        fi
                    fi
                    if [ -f "$CKPT_DIR/$QUALITY_CHECKPOINT" ]; then
                        CKPT_SIZE=$(du -sh "$CKPT_DIR/$QUALITY_CHECKPOINT" | cut -f1)
                        ok "  Juggernaut XL downloaded ($CKPT_SIZE)"
                        SELECTED_CHECKPOINT="$QUALITY_CHECKPOINT"
                    else
                        warn "  Download failed — falling back to SDXL Turbo..."
                        echo "  Downloading SDXL Turbo (~6.5GB)..."
                        if download_file "$TURBO_URL" "$CKPT_DIR/$TURBO_CHECKPOINT"; then
                            SELECTED_CHECKPOINT="$TURBO_CHECKPOINT"
                            ok "  SDXL Turbo downloaded as fallback"
                        else
                            warn "  Both downloads failed. You can download manually later."
                        fi
                    fi
                fi

                if [ -n "$SELECTED_CHECKPOINT" ]; then

                    # Create config file
                    cat > "$COMFYUI_CONFIG" << CFGEOF
{
  "installed": true,
  "port": 8188,
  "checkpoint": "$SELECTED_CHECKPOINT",
  "venv": "~/.pre/comfyui-venv",
  "comfyui_dir": "~/.pre/comfyui"
}
CFGEOF
                    ok "  ComfyUI configuration saved (using $SELECTED_CHECKPOINT)"
                    echo ""
                    ok "  Image generation ready! PRE will start ComfyUI automatically when needed."
                    echo -e "  ${DIM}Tip: To switch models later, edit ~/.pre/comfyui.json${RESET}"
                fi
            fi
        fi
    else
        echo "  Skipped. You can install later by re-running this script."
    fi
fi

# ============================================================================
# Step 8c: Computer Use setup (optional — desktop automation)
# ============================================================================
step "Desktop Automation Setup (optional)"

echo -e "  ${BOLD}Computer Use${RESET} lets PRE see your screen and control any application"
echo -e "  — click, type, scroll, drag, press key combos. It uses ${CYAN}cliclick${RESET}"
echo -e "  for mouse/keyboard control and ${CYAN}screencapture${RESET} (built-in) for screenshots."
echo ""

if command -v cliclick &>/dev/null; then
    ok "  cliclick already installed: $(cliclick -V 2>&1 | head -1)"
    echo -e "  ${DIM}macOS will prompt for Accessibility permissions on first use.${RESET}"
else
    if command -v brew &>/dev/null; then
        if ask_yn "  Install cliclick for desktop automation? [Y/n] " "Y"; then
            echo "  Installing cliclick..."
            brew install cliclick --quiet 2>&1 | tail -1
            if command -v cliclick &>/dev/null; then
                ok "  cliclick installed."
                echo -e "  ${DIM}macOS will prompt for Accessibility permissions on first use.${RESET}"
            else
                warn "  cliclick install failed — Computer Use will be unavailable."
                echo -e "  ${DIM}Install later with: brew install cliclick${RESET}"
            fi
        else
            echo "  Skipped. Install later with: brew install cliclick"
        fi
    else
        warn "  Homebrew not found — install cliclick manually for Computer Use."
        echo -e "  ${DIM}brew install cliclick${RESET}"
    fi
fi

# ============================================================================
# Step 8d: Voice interface setup (optional — speech-to-text)
# ============================================================================
step "Voice Interface Setup (optional)"

echo -e "  ${BOLD}Voice input${RESET} lets you talk to PRE — hold the microphone button in the"
echo -e "  web GUI to record, release to transcribe. Uses ${CYAN}OpenAI Whisper${RESET} (local,"
echo -e "  no cloud API) for speech-to-text and macOS ${CYAN}say${RESET} for text-to-speech."
echo ""

VOICE_CHANGED=false

if command -v whisper &>/dev/null; then
    ok "  Whisper already installed: $(whisper --version 2>&1 || echo 'available')"
else
    if command -v brew &>/dev/null; then
        if ask_yn "  Install Whisper for voice input? [Y/n] " "Y"; then
            echo "  Installing OpenAI Whisper via Homebrew (~46MB + dependencies)..."
            echo -e "  ${DIM}This may take a minute — Homebrew manages the Python environment.${RESET}"
            brew install openai-whisper --quiet 2>&1 | tail -3
            if command -v whisper &>/dev/null; then
                ok "  Whisper installed."
                VOICE_CHANGED=true
            else
                warn "  Whisper install failed."
                echo -e "  ${DIM}Install later with: brew install openai-whisper${RESET}"
            fi
        else
            echo "  Skipped. Install later with: brew install openai-whisper"
        fi
    else
        warn "  Homebrew not found — install Whisper manually for voice input."
        echo -e "  ${DIM}brew install openai-whisper${RESET}"
    fi
fi

# FFmpeg improves audio format handling (WebM → WAV conversion)
if command -v ffmpeg &>/dev/null; then
    ok "  FFmpeg available (audio format conversion)"
else
    if command -v brew &>/dev/null; then
        if ask_yn "  Install FFmpeg for audio format conversion? [Y/n] " "Y"; then
            echo "  Installing FFmpeg..."
            brew install ffmpeg --quiet 2>&1 | tail -1
            if command -v ffmpeg &>/dev/null; then
                ok "  FFmpeg installed."
                VOICE_CHANGED=true
            else
                warn "  FFmpeg install failed — voice input will still work, but some audio formats may not convert."
            fi
        else
            echo "  Skipped. Voice input works without FFmpeg, but some audio formats may not convert."
        fi
    fi
fi

if [ "$VOICE_CHANGED" = true ]; then
    echo ""
    ok "  Voice interface ready! Look for the microphone icon in the web GUI."
    echo -e "  ${DIM}Whisper downloads its model (~140MB) on first transcription.${RESET}"
fi

# ============================================================================
# Step 8e: tinygrad setup (optional — eGPU inference + training)
# ============================================================================
if [ "$EGPU_DETECTED" = true ] && [ "$EGPU_VENDOR" = "nvidia" ]; then
    step "tinygrad Setup (eGPU inference + training)"

    echo -e "  ${BOLD}tinygrad${RESET} enables GGUF model inference (Llama, Qwen, DeepSeek) and LoRA fine-tuning on your eGPU."
    echo -e "  PRE auto-detects your eGPU at runtime — tinygrad activates when GPU is available."
    echo ""

    # Check for Python 3.11+ (tinygrad requirement)
    TINYGRAD_PYTHON=""
    for PY_CMD in python3.13 python3.12 python3.11 python3; do
        if command -v "$PY_CMD" &>/dev/null; then
            PY_VER=$($PY_CMD --version 2>&1 | grep -oE '[0-9]+\.[0-9]+')
            PY_MAJOR=$(echo "$PY_VER" | cut -d. -f1)
            PY_MINOR=$(echo "$PY_VER" | cut -d. -f2)
            if [ "$PY_MAJOR" -ge 3 ] && [ "$PY_MINOR" -ge 11 ]; then
                TINYGRAD_PYTHON=$(command -v "$PY_CMD")
                break
            fi
        fi
    done

    if [ -z "$TINYGRAD_PYTHON" ]; then
        warn "  Python 3.11+ not found — tinygrad requires Python 3.11 or newer."
        echo -e "  ${DIM}Install via: brew install python@3.12${RESET}"
        echo -e "  ${DIM}Then re-run the installer to set up tinygrad.${RESET}"
    else
        ok "  Python: $($TINYGRAD_PYTHON --version 2>&1) ($TINYGRAD_PYTHON)"

        # Check if tinygrad is already installed
        if $TINYGRAD_PYTHON -c "import tinygrad" 2>/dev/null; then
            TINYGRAD_VER=$($TINYGRAD_PYTHON -c "import tinygrad; print(tinygrad.__version__)" 2>/dev/null || echo "unknown")
            ok "  tinygrad already installed (v${TINYGRAD_VER})"
        else
            echo "  Installing tinygrad..."
            $TINYGRAD_PYTHON -m pip install tinygrad --quiet 2>&1 | tail -3
            if $TINYGRAD_PYTHON -c "import tinygrad" 2>/dev/null; then
                TINYGRAD_VER=$($TINYGRAD_PYTHON -c "import tinygrad; print(tinygrad.__version__)" 2>/dev/null || echo "unknown")
                ok "  tinygrad installed (v${TINYGRAD_VER})"
            else
                warn "  tinygrad installation failed. Install manually: pip3 install tinygrad"
            fi
        fi

        # Install server dependencies (transformers for tokenizer, bottle for HTTP, jinja2 for chat templates)
        echo "  Installing tinygrad server dependencies..."
        $TINYGRAD_PYTHON -m pip install transformers bottle jinja2 --quiet 2>&1 | tail -3
        if $TINYGRAD_PYTHON -c "import transformers, bottle, jinja2" 2>/dev/null; then
            ok "  Server dependencies installed (transformers, bottle, jinja2)"
        else
            warn "  Some dependencies missing. Install manually: pip3 install transformers bottle jinja2"
        fi

        # Verify GPU access via tinygrad
        TINYGRAD_DEV=$(DEV=NV $TINYGRAD_PYTHON -c "from tinygrad import Device; print(Device.DEFAULT)" 2>/dev/null || true)
        if echo "$TINYGRAD_DEV" | grep -qi "NV\|CUDA"; then
            ok "  GPU access verified via tinygrad (device: $TINYGRAD_DEV)"
            # Write status marker for PRE runtime
            echo "{\"tinygrad\":true,\"python\":\"$TINYGRAD_PYTHON\",\"device\":\"$TINYGRAD_DEV\",\"verified\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\"}" \
                > "$HOME/.pre/tinygrad-status.json"
        else
            warn "  tinygrad installed but GPU not accessible via DEV=NV (device: ${TINYGRAD_DEV:-none})"
            echo -e "  ${DIM}Ensure Docker Desktop is running (required for NVIDIA CUDA via TinyGPU on macOS).${RESET}"
        fi
    fi
fi

# ============================================================================
# Step 8f: Machine awareness — Mechanic + Drift (optional)
# ============================================================================
# Two local-first MCP servers that give PRE memory of the machine:
#   • Mechanic — baseline/anomaly daemon ("is this CPU/VRAM normal for me?")
#   • Drift    — operational-state snapshots ("what changed on this box since X?")
# Both are user-level (no sudo), local-only (no cloud), read-only, macOS/Linux.
# PRE consumes them over MCP via ~/.pre/mcp.json — no code is ported into PRE.
step "Machine Awareness Setup (optional — Mechanic + Drift)"

# Shared with install-linux.sh and update.sh so fresh installs and updates
# provision this identically. AUTO_YES → PRE_MA_YES for non-interactive installs.
PRE_MA_YES=$([ "$AUTO_YES" = true ] && echo 1 || echo 0) \
    bash "$REPO_DIR/scripts/setup-machine-awareness.sh" || true

# ============================================================================
# Step 9: Pre-warm the model
# ============================================================================
if [ "$BACKEND" = "ollama" ] && command -v ollama &>/dev/null; then
step "Pre-warming model into GPU memory"

echo "  Loading $CUSTOM_MODEL into GPU with ${CTX_HUMAN} context (this takes 30-60 seconds)..."
# Send a real message with full num_ctx to force Ollama to allocate the complete KV cache.
# An empty messages array defers KV allocation to the first real request.
curl -sf --max-time 300 "http://localhost:${PORT}/api/chat" \
    -d "{\"model\":\"$CUSTOM_MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"keep_alive\":\"24h\",\"options\":{\"num_predict\":1,\"num_ctx\":$OPTIMAL_CTX}}" \
    >/dev/null 2>&1 || true

for _ in $(seq 1 60); do
    if ollama ps 2>/dev/null | grep -q "$CUSTOM_MODEL"; then
        MEM=$(ollama ps 2>/dev/null | grep "$CUSTOM_MODEL" | awk '{print $3, $4}')
        ok "  Model loaded into GPU memory (${MEM})."
        break
    fi
    sleep 1
done

if ! ollama ps 2>/dev/null | grep -q "$CUSTOM_MODEL"; then
    warn "  Model may not be fully loaded yet — it will load on first launch."
fi
fi

# ============================================================================
# Step 10: Auto-start at login (optional LaunchAgent)
# ============================================================================
step "Auto-start at login (optional)"

PLIST_LABEL="com.pre.server"
PLIST_PATH="$HOME/Library/LaunchAgents/${PLIST_LABEL}.plist"
PRE_SERVER_SH="$WEB_DIR/pre-server.sh"
NODE_BIN=$(command -v node 2>/dev/null || echo "/opt/homebrew/bin/node")
NODE_DIR=$(dirname "$NODE_BIN")

if [ "$WEB_READY" != true ]; then
    warn "  Skipped: the Web GUI was not set up (see above), so there is no server to start."
    SKIP_LAUNCHAGENT=true
else
echo -e "  PRE can start automatically when you log in, so the server and"
echo -e "  model are always ready. The web GUI, MCP server, and cron jobs"
echo -e "  will all be available immediately — no manual launch needed."
echo ""
fi

if [ "${SKIP_LAUNCHAGENT:-}" != "true" ] && [ -f "$PLIST_PATH" ]; then
    ok "  LaunchAgent already installed ($PLIST_LABEL)."
    if ask_yn "  Reinstall with current paths? [y/N] " "N"; then
        launchctl unload "$PLIST_PATH" 2>/dev/null || true
    else
        echo "  Keeping existing LaunchAgent."
        # A server that is already running still has the old code and settings loaded
        if launchctl kickstart -k "gui/$(id -u)/${PLIST_LABEL}" >/dev/null 2>&1; then
            ok "  Restarted the PRE server so it picks up this install."
        fi
        # Skip to Done
        SKIP_LAUNCHAGENT=true
    fi
fi

if [ "${SKIP_LAUNCHAGENT:-}" != "true" ]; then
    if ask_yn "  Start PRE automatically at login? [Y/n] " "Y"; then
        chmod +x "$PRE_SERVER_SH"
        mkdir -p "$HOME/Library/LaunchAgents"

        # Build optional CUDA env var block for LaunchAgent plist
        PLIST_GPU_OVERHEAD=""
        if [ "$GPU_BACKEND" = "cuda" ]; then
            PLIST_GPU_OVERHEAD="
        <key>OLLAMA_GPU_OVERHEAD</key>
        <string>256000000</string>"
        fi

        cat > "$PLIST_PATH" << PLISTEOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>${PLIST_LABEL}</string>
    <key>ProgramArguments</key>
    <array>
        <string>/bin/bash</string>
        <string>${PRE_SERVER_SH}</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <dict>
        <key>SuccessfulExit</key>
        <false/>
    </dict>
    <key>WorkingDirectory</key>
    <string>${WEB_DIR}</string>
    <key>StandardOutPath</key>
    <string>/tmp/pre-server.log</string>
    <key>StandardErrorPath</key>
    <string>/tmp/pre-server.log</string>
    <key>EnvironmentVariables</key>
    <dict>
        <key>PATH</key>
        <string>${NODE_DIR}:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin</string>
        <key>HOME</key>
        <string>${HOME}</string>
        <key>OLLAMA_FLASH_ATTENTION</key>
        <string>${FA_VAL}</string>
        <key>OLLAMA_KV_CACHE_TYPE</key>
        <string>${KV_CACHE_TYPE}</string>
        <key>OLLAMA_KEEP_ALIVE</key>
        <string>24h</string>
        <key>OLLAMA_NUM_PARALLEL</key>
        <string>${NUM_PARALLEL}</string>
        <key>OLLAMA_MAX_LOADED_MODELS</key>
        <string>2</string>${PLIST_GPU_OVERHEAD}
    </dict>
</dict>
</plist>
PLISTEOF

        # Load the LaunchAgent (starts immediately)
        launchctl load "$PLIST_PATH" 2>/dev/null || true

        ok "  LaunchAgent installed — PRE will start automatically at login."
        echo -e "  ${DIM}Server log: /tmp/pre-server.log${RESET}"
        echo -e "  ${DIM}To stop:    pre-web --stop${RESET}"
        echo -e "  ${DIM}To disable: launchctl unload ~/Library/LaunchAgents/${PLIST_LABEL}.plist${RESET}"
    else
        echo "  Skipped. Launch PRE manually with: pre-launch"
    fi
fi

# ============================================================================
# Done!
# ============================================================================
echo ""
echo -e "${BOLD}${GREEN}╔══════════════════════════════════════════════════════════╗${RESET}"
echo -e "${BOLD}${GREEN}║${RESET}${BOLD}  PRE installation complete!                              ${GREEN}║${RESET}"
echo -e "${BOLD}${GREEN}╚══════════════════════════════════════════════════════════╝${RESET}"
echo ""
# The native CLI runs on PRE's own Ollama model; every other setup chats through the server
NATIVE_CLI=false
if [ "$BACKEND" = "ollama" ] && [ -x "$ENGINE_DIR/pre" ]; then NATIVE_CLI=true; fi

if [ -f "$HOME/Library/LaunchAgents/${PLIST_LABEL}.plist" ]; then
echo -e "  ${BOLD}Launch:${RESET}  ${GREEN}PRE starts automatically at login${RESET}"
echo -e "    Web GUI is at ${CYAN}http://localhost:7749${RESET}"
if [ "$NATIVE_CLI" = true ]; then
echo -e "    ${CYAN}pre-launch${RESET}                  Open CLI (server already running)"
echo -e "    ${CYAN}pre-launch --show-think${RESET}     CLI with visible reasoning"
else
echo -e "    ${CYAN}pre-cli${RESET}                     Chat in the terminal — same agent and tools as the Web GUI"
fi
echo -e "    ${CYAN}pre-web --status${RESET}            Check server status"
echo -e "    ${CYAN}pre-web --stop${RESET}              Stop the server"
elif [ "$NATIVE_CLI" = true ]; then
echo -e "  ${BOLD}Launch:${RESET}"
echo -e "    ${CYAN}pre-launch${RESET}                  Start PRE (CLI + Web GUI)"
echo -e "    ${CYAN}pre-launch --show-think${RESET}     Start with visible reasoning"
echo -e "    Web GUI auto-starts at ${CYAN}http://localhost:7749${RESET}"
else
echo -e "  ${BOLD}Launch:${RESET}"
echo -e "    ${CYAN}pre-web --open${RESET}              Start PRE and open ${CYAN}http://localhost:7749${RESET}"
echo -e "    ${CYAN}pre-cli${RESET}                     Chat in the terminal (starts the server if needed)"
echo -e "    ${DIM}Or double-click \"Launch PRE.command\" in the PRE folder.${RESET}"
fi
if [ -d "$HOME/Applications/PRE.app" ]; then
echo -e "    ${GREEN}PRE.app${RESET}                     Menu bar helper (~/Applications/)"
echo -e "    ${DIM}Start, stop, restart, and open PRE from the menu bar.${RESET}"
fi
if [ -d "$HOME/Applications/PRE Desktop.app" ]; then
echo -e "    ${GREEN}PRE Desktop.app${RESET}             The app icon: opens PRE, or switches to its window"
echo -e "    ${DIM}Launch from Spotlight, Launchpad, or the Dock.${RESET}"
fi
if [ -d "$HOME/Applications/PRE Terminal.app" ]; then
echo -e "    ${GREEN}PRE Terminal.app${RESET}            The terminal chat, in Terminal"
fi
echo ""
echo -e "  ${BOLD}Model:${RESET}"
if [ "$LOCAL_MODEL" = true ]; then
echo -e "    Gemma 4 ${QUANT} through $(backend_label "$BACKEND")"
echo -e "    ${RAM_GB}GB memory → ${GREEN}${CTX_HUMAN} context window${RESET} (${OPTIMAL_CTX} tokens)"
echo -e "    ${DIM}To change: edit ~/.pre/context and restart PRE${RESET}"
if [ "$BACKEND" = "llamacpp" ]; then
echo -e "    ${DIM}PRE starts llama-server itself; the first answer waits for the model to load.${RESET}"
echo -e "    ${DIM}pre-launch opens the terminal chat (the native CLI is for the Ollama model).${RESET}"
fi
else
echo -e "    ${EXTERNAL_LABEL}${EXTERNAL_MODEL:+, $EXTERNAL_MODEL}${EXTERNAL_URL:+  ($EXTERNAL_URL)}"
echo -e "    ${DIM}Change it in the Web GUI's Settings, or run this installer again.${RESET}"
echo -e "    ${DIM}pre-launch opens the terminal chat (the native CLI is for the Ollama model).${RESET}"
if [ "$OLLAMA_READY" != true ]; then
echo -e "    ${DIM}No Ollama: memory search and file indexes use keywords instead of embeddings.${RESET}"
fi
fi
echo ""
echo -e "  ${BOLD}First Launch:${RESET}"
echo -e "    PRE will ask you to name your agent and optionally"
echo -e "    configure cloud connections via ${BOLD}/connections${RESET} or Web GUI Settings."
echo ""
echo -e "  ${BOLD}Native macOS (works immediately — no setup):${RESET}"
echo -e "    • ${GREEN}Mail, Calendar, Contacts, Reminders, Notes, Spotlight${RESET}"
echo -e "    ${DIM}Uses your existing macOS accounts (iCloud, Gmail, Exchange, etc.)${RESET}"
echo -e "    ${DIM}macOS will prompt for Automation permissions on first use.${RESET}"
echo ""
echo -e "  ${BOLD}Cloud Connections (optional):${RESET}"
echo -e "    Type ${BOLD}/connections${RESET} inside PRE or use the Web GUI Settings to set up:"
echo -e "    • ${DIM}Google         — Gmail, Drive, Docs (built-in OAuth)${RESET}"
echo -e "    • ${DIM}Microsoft      — SharePoint, OneDrive (Azure AD OAuth)${RESET}"
echo -e "    • ${DIM}Slack          — channel messaging${RESET}"
echo -e "    • ${DIM}Telegram       — chat from your phone + cron delivery${RESET}"
echo -e "    • ${DIM}GitHub         — repos, issues, PRs${RESET}"
echo -e "    • ${DIM}Jira           — issues, projects, transitions${RESET}"
echo -e "    • ${DIM}Confluence     — wiki pages, search${RESET}"
echo -e "    • ${DIM}Smartsheet     — spreadsheets, rows, search${RESET}"
echo -e "    • ${DIM}Linear         — issue tracking, projects, cycles${RESET}"
echo -e "    • ${DIM}Zoom           — meetings, recordings${RESET}"
echo -e "    • ${DIM}Figma          — design files, comments, export${RESET}"
echo -e "    • ${DIM}Asana          — tasks, projects, search${RESET}"
echo -e "    • ${DIM}Brave Search   — web search${RESET}"
echo -e "    • ${DIM}Wolfram Alpha  — computation${RESET}"
if [ -f "$HOME/.pre/comfyui.json" ]; then
echo -e "    • ${GREEN}ComfyUI        — image generation (installed ✓)${RESET}"
else
echo -e "    • ${DIM}ComfyUI        — image generation (re-run install.sh to add)${RESET}"
fi
echo ""
echo -e "  ${BOLD}Features:${RESET}"
echo -e "    70+ tools including computer use (desktop automation), local RAG,"
echo -e "    event-driven triggers, voice interface, workflow capture and replay,"
echo -e "    sub-agents, browser automation, document export, hooks, experience"
echo -e "    ledger, and temporal memory awareness."
echo ""
echo -e "  ${BOLD}MCP Integration:${RESET}"
echo -e "    PRE serves as an MCP tool for Claude, Codex, Antigravity, and other AI tools."
if [ "$LOCAL_MODEL" = true ]; then
echo -e "    Delegate execution-heavy tasks to your local model at ${GREEN}zero token cost${RESET}."
else
echo -e "    Delegate execution-heavy tasks to PRE and its tools."
fi
echo -e "    Delegation instructions auto-written to CLAUDE.md, instructions.md, GEMINI.md."
echo -e "    See ${CYAN}web/README.md${RESET} for setup and cost savings data."
echo ""
echo -e "  ${BOLD}Data:${RESET}"
echo -e "    ${DIM}~/.pre/identity.json${RESET}      Agent name"
echo -e "    ${DIM}~/.pre/sessions/${RESET}          Session history (shared by CLI + Web)"
echo -e "    ${DIM}~/.pre/memory/${RESET}            Persistent memory"
echo -e "    ${DIM}~/.pre/memory/experience/${RESET} Experience ledger (lessons learned)"
echo -e "    ${DIM}~/.pre/artifacts/${RESET}         Generated documents, images & artifacts"
echo -e "    ${DIM}~/.pre/cron.json${RESET}          Scheduled recurring tasks"
echo -e "    ${DIM}~/.pre/hooks.json${RESET}         Pre/post tool execution hooks"
echo -e "    ${DIM}~/.pre/mcp.json${RESET}           MCP server configuration"
echo -e "    ${DIM}~/.pre/triggers.json${RESET}      Event-driven triggers"
echo -e "    ${DIM}~/.pre/argus.json${RESET}         Argus companion config"
echo -e "    ${DIM}~/.pre/custom_tools/${RESET}      Dynamic virtual tool definitions"
echo -e "    ${DIM}~/.pre/rag/${RESET}               RAG indexes (semantic search)"
echo -e "    ${DIM}~/.pre/workflows/${RESET}          Recorded workflow sequences"
echo -e "    ${DIM}~/.pre/telegram.log${RESET}       Telegram bot log"
if ! command -v cliclick &>/dev/null || ! command -v whisper &>/dev/null; then
echo -e "  ${BOLD}Skipped Optional Features:${RESET}"
if ! command -v cliclick &>/dev/null; then
echo -e "    ${DIM}brew install cliclick${RESET}           Desktop automation (Computer Use)"
fi
if ! command -v whisper &>/dev/null; then
echo -e "    ${DIM}brew install openai-whisper${RESET}     Voice input (speech-to-text)"
fi
if ! command -v ffmpeg &>/dev/null; then
echo -e "    ${DIM}brew install ffmpeg${RESET}             Audio format conversion"
fi
echo -e "    ${DIM}Re-run install.sh to add these interactively.${RESET}"
fi
echo ""
echo -e "  Type ${BOLD}/help${RESET} inside PRE for all commands."
echo ""

# Keep Terminal window open if launched via Finder double-click
if [ "$AUTO_YES" = false ] && [ -t 0 ]; then
    read -n 1 -s -r -p "  Press any key to close this window."
    echo ""
fi