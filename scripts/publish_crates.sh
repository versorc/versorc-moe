#!/usr/bin/env bash
# ==============================================================================
# VersorC MoE - Topological Crates.io Publishing & Verification Orchestrator
# Enforces strict topological publishing order across the workspace crates.
# ==============================================================================

set -euo pipefail

MODE="${1:-check}"

PUBLISH_ORDER=(
    "versorc-core"
    "versorc-libdis"
    "versorc-tiering"
    "versorc-sys"
    "versorc-arx-hash"
    "versorc-compiler"
    "versorc-runtime"
    "versorc-bridge-ffi"
    "versorc-cli"
)

echo "===================================================================="
echo "VersorC MoE - Workspace Packaging & Publication Tool"
echo "Mode: $MODE"
echo "===================================================================="

if [ "$MODE" == "--help" ] || [ "$MODE" == "-h" ]; then
    echo "Usage: $0 [check|dry-run|publish]"
    echo ""
    echo "  check      Verify that all packages compile and package cleanly (default)"
    echo "  dry-run    Execute 'cargo publish --dry-run' where possible"
    echo "  publish    Publish crates in topological order to crates.io (requires CARGO_REGISTRY_TOKEN)"
    exit 0
fi

if [ "$MODE" == "publish" ]; then
    echo "[!] WARNING: You are about to publish to crates.io."
    read -p "Are you sure you want to proceed? (y/N): " confirm
    if [[ "$confirm" != "y" && "$confirm" != "Y" ]]; then
        echo "Aborted."
        exit 0
    fi
fi

for crate in "${PUBLISH_ORDER[@]}"; do
    echo ""
    echo "--------------------------------------------------------------------"
    echo ">>> Processing crate: $crate"
    echo "--------------------------------------------------------------------"

    ALLOW_DIRTY=""
    if [ "${ALLOW_DIRTY_FLAG:-0}" == "1" ]; then
        ALLOW_DIRTY="--allow-dirty"
    fi

    if [ "$MODE" == "check" ]; then
        cargo check --locked -p "$crate"
        if [ "$crate" == "versorc-core" ] || [ "$crate" == "versorc-libdis" ] || [ "$crate" == "versorc-tiering" ] || [ "$crate" == "versorc-sys" ]; then
            cargo package --locked -p "$crate" $ALLOW_DIRTY
        fi
        echo "[+] Crate $crate successfully verified and checked."
    elif [ "$MODE" == "dry-run" ]; then
        if [ "$crate" == "versorc-core" ] || [ "$crate" == "versorc-libdis" ] || [ "$crate" == "versorc-tiering" ] || [ "$crate" == "versorc-sys" ]; then
            cargo publish --dry-run -p "$crate" $ALLOW_DIRTY
            echo "[+] Dry-run publish succeeded for $crate."
        else
            echo "[i] Skipping remote index dry-run for $crate (requires prior publication of dependencies on crates.io)."
            cargo check -p "$crate"
            echo "[+] Local verification succeeded for $crate."
        fi
    elif [ "$MODE" == "publish" ]; then
        echo "Publishing $crate to crates.io..."
        cargo publish -p "$crate" $ALLOW_DIRTY
        echo "[+] Published $crate! Sleeping 20 seconds for crates.io index propagation..."
        sleep 20
    fi
done

echo ""
echo "===================================================================="
echo "[SUCCESS] Crates orchestration completed successfully in mode: $MODE"
echo "===================================================================="
