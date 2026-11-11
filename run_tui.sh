#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
unset LD_PRELOAD 2>/dev/null || true
export OMP_WAIT_POLICY=PASSIVE
export GOMP_SPINCOUNT=0
export OMP_NUM_THREADS=8
export GGML_CPU_MAX_THREADS=8

BIN="$SCRIPT_DIR/target/release/versorc-moe"
[ ! -f "$BIN" ] && BIN="$SCRIPT_DIR/target/release/versorc-ai"
[ ! -f "$BIN" ] && BIN="$SCRIPT_DIR/target/release/versorc"

if [ $# -eq 0 ]; then
    exec "$BIN" tui -m "Huihui-Qwen3-Coder-Next-abliterated.Q4_K_M.gguf"
else
    exec "$BIN" tui "$@"
fi
