#!/bin/bash
# PRE Model Switcher — Double-click to change model size
# Uses native macOS dialogs so no Terminal knowledge is needed.

set -e

REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
ENGINE_DIR="$REPO_DIR/engine"
MODELFILE="$ENGINE_DIR/Modelfile"
PORT="${PRE_PORT:-11434}"

# ── Native macOS dialog helpers ──

dialog_choice() {
    osascript -e '
    tell application "System Events"
        set choice to display dialog "PRE currently uses the '"$1"' model ('$2').

Choose a quantization:

  q8_0 (~28 GB) — Best quality, uses more RAM
  q4_K_M (~15 GB) — Good quality, lighter on RAM

Recommended: q4_K_M if you multitask or have 64 GB RAM." buttons {"Cancel", "q8_0 (28 GB)", "q4_K_M (15 GB)"} default button "q4_K_M (15 GB)" with title "PRE Model Switcher" with icon note
        return button returned of choice
    end tell' 2>/dev/null
}

dialog_confirm() {
    osascript -e '
    tell application "System Events"
        display dialog "'"$1"'" buttons {"OK"} default button "OK" with title "PRE Model Switcher" with icon note
    end tell' 2>/dev/null
}

dialog_error() {
    osascript -e '
    tell application "System Events"
        display dialog "'"$1"'" buttons {"OK"} default button "OK" with title "PRE Model Switcher" with icon stop
    end tell' 2>/dev/null
}

# ── Preflight checks ──

if ! command -v ollama &>/dev/null; then
    dialog_error "Ollama is not installed. Please run install.sh first."
    exit 1
fi

if ! curl -sf "http://localhost:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "Starting Ollama..."
    ollama serve >/dev/null 2>&1 &
    sleep 3
    if ! curl -sf "http://localhost:${PORT}/v1/models" >/dev/null 2>&1; then
        dialog_error "Cannot connect to Ollama. Please start Ollama.app and try again."
        exit 1
    fi
fi

# ── Detect current model ──

CURRENT="not installed"
CURRENT_SIZE=""
if ollama list 2>/dev/null | grep -q "pre-gemma4"; then
    MODEL_GB=$(ollama list 2>/dev/null | grep "pre-gemma4" | awk '{print $3}')
    if [ "$MODEL_GB" -ge 25 ] 2>/dev/null; then
        CURRENT="q8_0"
        CURRENT_SIZE="~28 GB"
    elif [ "$MODEL_GB" -ge 12 ] 2>/dev/null; then
        CURRENT="q4_K_M"
        CURRENT_SIZE="~15 GB"
    else
        CURRENT="unknown"
        CURRENT_SIZE="${MODEL_GB} GB"
    fi
fi

# ── Ask user ──

CHOICE=$(dialog_choice "$CURRENT" "$CURRENT_SIZE") || exit 0

case "$CHOICE" in
    "q4_K_M (15 GB)")
        TARGET_BASE="gemma4:26b-a4b-it-q4_K_M"
        TARGET_QUANT="q4_K_M"
        TARGET_SIZE_GB=15
        ;;
    "q8_0 (28 GB)")
        TARGET_BASE="gemma4:26b-a4b-it-q8_0"
        TARGET_QUANT="q8_0"
        TARGET_SIZE_GB=28
        ;;
    *)
        exit 0
        ;;
esac

if [ "$CURRENT" = "$TARGET_QUANT" ]; then
    dialog_confirm "Already running $TARGET_QUANT — no changes needed."
    exit 0
fi

# ── Switch model ──

echo ""
echo "╔══════════════════════════════════════════╗"
echo "║  Switching PRE to $TARGET_QUANT                  ║"
echo "╚══════════════════════════════════════════╝"
echo ""

# Pull base model if needed
MODEL_TAG=$(echo "$TARGET_BASE" | sed 's/.*://')
if ollama list 2>/dev/null | grep -q "gemma4.*${MODEL_TAG}"; then
    echo "✓ Base model already downloaded."
else
    echo "Downloading $TARGET_QUANT model (~${TARGET_SIZE_GB} GB)..."
    echo "This may take several minutes. Do not close this window."
    echo ""
    ollama pull "$TARGET_BASE" || {
        dialog_error "Download failed. Check your internet connection and try again."
        exit 1
    }
    echo ""
    echo "✓ Download complete."
fi

# Build custom model
echo "Building PRE model..."
EFFECTIVE_MODELFILE="$MODELFILE"
if [ "$TARGET_QUANT" != "q8_0" ]; then
    EFFECTIVE_MODELFILE="/tmp/pre-Modelfile-${TARGET_QUANT}"
    sed "s|FROM gemma4:26b-a4b-it-q8_0|FROM $TARGET_BASE|" "$MODELFILE" > "$EFFECTIVE_MODELFILE"
fi
ollama create pre-gemma4 -f "$EFFECTIVE_MODELFILE" || {
    dialog_error "Failed to build model. Try running install.sh instead."
    exit 1
}
echo "✓ Model built."

# Recalculate context window
RAM_BYTES=$(sysctl -n hw.memsize 2>/dev/null || echo 0)
RAM_GB=$((RAM_BYTES / 1073741824))
HEADROOM=$((RAM_GB - TARGET_SIZE_GB))
if [ "$HEADROOM" -ge 68 ]; then OPTIMAL_CTX=131072
elif [ "$HEADROOM" -ge 36 ]; then OPTIMAL_CTX=65536
elif [ "$HEADROOM" -ge 20 ]; then OPTIMAL_CTX=32768
elif [ "$HEADROOM" -ge 8 ]; then OPTIMAL_CTX=16384
elif [ "$HEADROOM" -ge 4 ]; then OPTIMAL_CTX=8192
else OPTIMAL_CTX=4096; fi
echo "$OPTIMAL_CTX" > "$HOME/.pre/context"
CTX_K="$((OPTIMAL_CTX / 1024))K"
echo "✓ Context window: ${CTX_K}"

# Reload model
echo "Loading model into GPU..."
curl -sf --max-time 300 "http://localhost:${PORT}/api/chat" \
    -d "{\"model\":\"pre-gemma4\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"keep_alive\":\"24h\",\"options\":{\"num_predict\":1,\"num_ctx\":$OPTIMAL_CTX}}" \
    >/dev/null 2>&1 || true
sleep 3
echo "✓ Model loaded."

# Done
echo ""
echo "════════════════════════════════════════════"
echo "  PRE is now running $TARGET_QUANT (~${TARGET_SIZE_GB} GB)"
echo "  Context window: ${CTX_K} (${OPTIMAL_CTX} tokens)"
echo "════════════════════════════════════════════"

dialog_confirm "PRE switched to $TARGET_QUANT (~${TARGET_SIZE_GB} GB).

Context window: ${CTX_K} (${OPTIMAL_CTX} tokens)

You can close this window."
