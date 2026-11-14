#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
unset LD_PRELOAD
export OMP_WAIT_POLICY=PASSIVE
export GOMP_SPINCOUNT=0
export OMP_NUM_THREADS=4
export GGML_CPU_MAX_THREADS=4
PORT="${VERSORC_PORT:-11434}"
BIN="$SCRIPT_DIR/target/release/versorc-moe"
[ ! -f "$BIN" ] && BIN="$SCRIPT_DIR/target/release/versorc"
if [ $# -eq 0 ]; then
    if [ -n "${VERSORC_MODEL_PATH:-}" ]; then
        exec "$BIN" serve --model "$VERSORC_MODEL_PATH" --port "$PORT"
    else
        exec "$BIN" serve --port "$PORT"
    fi
elif [[ "$1" == -* ]]; then
    exec "$BIN" serve "$@"
else
    MODEL="$1"
    shift
    if [ $# -gt 0 ] && [[ "$1" != -* ]]; then
        PORT="$1"
        shift
    fi
    exec "$BIN" serve --model "$MODEL" --port "$PORT" "$@"
fi
