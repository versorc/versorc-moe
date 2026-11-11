#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
unset LD_PRELOAD 2>/dev/null || true
export OMP_WAIT_POLICY=PASSIVE
export GOMP_SPINCOUNT=0
export OMP_NUM_THREADS=4
export GGML_CPU_MAX_THREADS=4

MODEL="${1:-${VERSORC_MODEL_PATH:-"$SCRIPT_DIR/models/deepseek-moe-16b-base-q4_k_m.gguf"}}"
BIN="$SCRIPT_DIR/target/release/versorc-moe"
[ ! -f "$BIN" ] && BIN="$SCRIPT_DIR/target/release/versorc-ai"
[ ! -f "$BIN" ] && BIN="$SCRIPT_DIR/target/release/versorc"
exec "$BIN" chat -m "$MODEL"
