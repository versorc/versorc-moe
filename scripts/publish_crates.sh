#!/usr/bin/env bash
# ==============================================================================
# VersorC MoE - Single-Crate Crates.io Packaging & Publication Orchestrator
# ==============================================================================

set -euo pipefail

MODE="${1:-check}"
CRATE="versorc-moe"

echo "===================================================================="
echo "VersorC MoE - Crates.io Packaging & Publication Tool ($CRATE)"
echo "Mode: $MODE"
echo "===================================================================="

if [ "$MODE" == "--help" ] || [ "$MODE" == "-h" ]; then
    echo "Usage: $0 [check|dry-run|publish]"
    echo ""
    echo "  check      Verify compilation and build .crate package locally (default)"
    echo "  dry-run    Execute 'cargo publish --dry-run' against crates.io index"
    echo "  publish    Publish versorc-moe to crates.io (requires cargo login / CARGO_REGISTRY_TOKEN)"
    exit 0
fi

ALLOW_DIRTY=""
if [ "${ALLOW_DIRTY_FLAG:-0}" == "1" ]; then
    ALLOW_DIRTY="--allow-dirty"
fi

case "$MODE" in
    check)
        cargo check --locked -p "$CRATE"
        cargo check --locked -p "$CRATE" --features moe
        cargo package --locked -p "$CRATE" $ALLOW_DIRTY
        echo "[+] $CRATE packaged cleanly."
        ;;
    dry-run)
        cargo publish --dry-run --locked -p "$CRATE" $ALLOW_DIRTY
        echo "[+] Dry-run publish succeeded for $CRATE."
        ;;
    publish)
        echo "[!] WARNING: You are about to publish $CRATE to crates.io."
        read -r -p "Are you sure you want to proceed? (y/N): " confirm
        if [[ "$confirm" != "y" && "$confirm" != "Y" ]]; then
            echo "Aborted."
            exit 0
        fi
        cargo publish --locked -p "$CRATE" $ALLOW_DIRTY
        echo "[+] Published $CRATE to crates.io."
        ;;
    *)
        echo "Unknown mode: $MODE (expected check | dry-run | publish)" >&2
        exit 1
        ;;
esac
