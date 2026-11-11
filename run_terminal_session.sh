#!/usr/bin/env bash
# ==============================================================================
# VERSORC-MOE CONTIGUOUS TERMINAL WORKSPACE ORCHESTRATOR
# Automated side-by-side terminal deployment with lifecycle & environment hooks
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$SCRIPT_DIR/target/release/versorc-moe"
[ ! -f "$BIN" ] && BIN="$SCRIPT_DIR/target/release/versorc-ai"
[ ! -f "$BIN" ] && BIN="$SCRIPT_DIR/target/release/versorc"
MODEL_TAG="${1:-deepseek-moe-16b-base-q4_k_m.gguf}"
PORT="${2:-11434}"
HEALTH_URL="http://127.0.0.1:${PORT}/health"
SESSION_NAME="versorc-workspace"

# ------------------------------------------------------------------------------
# HOOK 0: Binary Verification
# ------------------------------------------------------------------------------
if [[ ! -x "$BIN" ]]; then
    echo -e "\x1b[33m[HOOK:PREFLIGHT] Building release binary...\x1b[0m"
    cargo build --release --manifest-path "$SCRIPT_DIR/Cargo.toml"
fi

# ------------------------------------------------------------------------------
# HOOK 1: Port Availability & Cleanup
# ------------------------------------------------------------------------------
if lsof -iTCP:"$PORT" -sTCP:LISTEN -t >/dev/null 2>&1; then
    EXISTING_PID=$(lsof -iTCP:"$PORT" -sTCP:LISTEN -t | head -n1)
    echo -e "\x1b[33m[HOOK:PORT] Port $PORT in use by PID $EXISTING_PID. Cleaning up...\x1b[0m"
    kill -15 "$EXISTING_PID" 2>/dev/null || true
    sleep 0.5
fi

# ------------------------------------------------------------------------------
# HOOK 2: Mode Detection (tmux vs gnome-terminal)
# ------------------------------------------------------------------------------
HAS_TMUX=false
if command -v tmux >/dev/null 2>&1; then
    HAS_TMUX=true
fi

# Helper script for the client pane with all hooks
CLIENT_SCRIPT="$SCRIPT_DIR/scratch/client_hook_runner.sh"
mkdir -p "$SCRIPT_DIR/scratch"

cat <<EOF > "$CLIENT_SCRIPT"
#!/usr/bin/env bash
set -e
export OLLAMA_HOST="http://127.0.0.1:${PORT}"
export OPENAI_API_BASE="http://127.0.0.1:${PORT}/v1"
export OPENAI_API_KEY="none"

echo -e "\x1b[38;2;0;225;255m[HOOK:BARRIER] Waiting for VersorC Server at ${HEALTH_URL}...\x1b[0m"
READY=false
for i in \$(seq 1 50); do
    if curl -s -f "${HEALTH_URL}" >/dev/null 2>&1; then
        READY=true
        break
    fi
    sleep 0.1
done

if [[ "\$READY" != "true" ]]; then
    echo -e "\x1b[31m[HOOK:ERROR] Server readiness probe timed out after 5s.\x1b[0m"
    exit 1
fi

echo -e "\x1b[32m[HOOK:READY] VersorC Server is UP and Healthy!\x1b[0m"
echo -e "\x1b[36m* Hooks Injected:\x1b[0m"
echo -e "  - OLLAMA_HOST=\$OLLAMA_HOST"
echo -e "  - OPENAI_API_BASE=\$OPENAI_API_BASE"
echo ""

echo -e "\x1b[1;32m=== VERSORC NATIVE 64-BIT DOP AGENTIC WORKSPACE ===\x1b[0m"
echo -e "\x1b[90mRunning directly on local silicon | In-Process Tools | Background Wire Bridge: http://127.0.0.1:${PORT}/v1\x1b[0m\n"
exec "$BIN" agent --model "$MODEL_TAG" --port "$PORT" --no-server
EOF
chmod +x "$CLIENT_SCRIPT"

# ------------------------------------------------------------------------------
# HOOK 3: Launch Contiguous Split Terminal (tmux side-by-side)
# ------------------------------------------------------------------------------
if [[ "$HAS_TMUX" == "true" ]]; then
    echo -e "\x1b[32m[HOOK:LAUNCH] Spawning contiguous side-by-side panes via tmux...\x1b[0m"
    
    # Kill any existing session with the same name
    tmux kill-session -t "$SESSION_NAME" 2>/dev/null || true
    
    # Create new detached session running the server in the left pane
    tmux new-session -d -s "$SESSION_NAME" -n "versorc" \
        "\"$BIN\" serve --model \"$MODEL_TAG\" --port $PORT"
    
    # Split window horizontally to create contiguous right pane (55% width)
    tmux split-window -h -t "$SESSION_NAME:0" -p 55 \
        "\"$CLIENT_SCRIPT\""
    
    # Configure mouse support and clean status bar
    tmux set-option -t "$SESSION_NAME" mouse on
    tmux set-option -t "$SESSION_NAME" status-style "bg=colour235,fg=colour45"
    tmux set-option -t "$SESSION_NAME" pane-active-border-style "fg=colour45"
    
    # Hook: Focus on the right (interactive client) pane
    tmux select-pane -t "$SESSION_NAME:0.1"
    
    # Attach to the session in the current terminal window
    exec tmux attach-session -t "$SESSION_NAME"
else
    # Fallback to GNOME Terminal contiguous window if tmux is not present
    echo -e "\x1b[32m[HOOK:LAUNCH] Spawning contiguous GNOME Terminal window...\x1b[0m"
    gnome-terminal --title="VersorC Client" -- "$CLIENT_SCRIPT" &
    exec "$BIN" serve --model "$MODEL_TAG" --port "$PORT"
fi
