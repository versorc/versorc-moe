#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
unset LD_PRELOAD
export OMP_WAIT_POLICY=PASSIVE
export GOMP_SPINCOUNT=0
export OMP_NUM_THREADS=4
export GGML_CPU_MAX_THREADS=4
MODEL="${1:-${VERSORC_MODEL_PATH:-"$SCRIPT_DIR/models/deepseek-moe-16b-base-q4_k_m.gguf"}}"
PORT="${2:-${VERSORC_PORT:-11434}}"
BIN="$SCRIPT_DIR/target/release/versorc-moe"
[ ! -f "$BIN" ] && BIN="$SCRIPT_DIR/target/release/versorc"
exec "$BIN" serve --model "$MODEL" --port "$PORT"
