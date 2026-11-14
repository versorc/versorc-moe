#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
unset LD_PRELOAD 2>/dev/null || true
export OMP_WAIT_POLICY=PASSIVE
export GOMP_SPINCOUNT=0
export OMP_NUM_THREADS=4
export GGML_CPU_MAX_THREADS=4

BIN="$SCRIPT_DIR/target/release/versorc-moe"
[ ! -f "$BIN" ] && BIN="$SCRIPT_DIR/target/release/versorc-ai"
[ ! -f "$BIN" ] && BIN="$SCRIPT_DIR/target/release/versorc"
if [ $# -eq 0 ]; then
    if [ -n "${VERSORC_MODEL_PATH:-}" ]; then
        exec "$BIN" chat -m "$VERSORC_MODEL_PATH"
    else
        exec "$BIN" chat
    fi
elif [[ "$1" == -* ]]; then
    exec "$BIN" chat "$@"
else
    MODEL="$1"
    shift
    exec "$BIN" chat -m "$MODEL" "$@"
fi
