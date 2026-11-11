#!/usr/bin/env bash
# Deterministic verification for the MoE feature set.
#
# Why the clean is here: versorc-bridge-ffi declares crate-type = ["cdylib", "rlib"].
# Switching a feature set (moe on/off) changes the metadata hash, so target/ ends up
# holding two rlibs/rmeta for the same crate and cargo fails with either
#   E0460: found possibly newer version of crate versorc_bridge_ffi
#   E0463: can't find crate for versorc_audit
# Clearing just that package fixes it without recompiling the workspace.
#
# Also note: `cargo test --features moe` builds in DEBUG, where the model-backed
# DeepSeek tests run at ~6 GB RSS and take >20 minutes. Use the release path below.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== clearing stale bridge-ffi artifacts =="
cargo clean -p versorc-bridge-ffi

# The moe feature set builds into its OWN target dir. Putting both feature sets in one
# target/ makes cargo intermittently fail with
#   E0463: can't find crate for `versorc_audit`      (cargo issue 6313)
#   found possibly newer version of crate versorc_bridge_ffi / panic strategy abort vs unwind
# on targets the change never touched, so the gate passed or failed depending on retries.
# Separate dirs make it deterministic. Override with MOE_TARGET_DIR if disk matters.
MOE_TARGET_DIR="${MOE_TARGET_DIR:-target-moe}"

echo "== build (release, both feature sets) =="
cargo build --release --workspace
CARGO_TARGET_DIR="$MOE_TARGET_DIR" cargo build --release --workspace --features moe

# Zero-warning gate. `cargo check` emits .rmeta only, so two dedicated check dirs cost a few
# hundred MB and keep RUSTFLAGS from re-fingerprinting the build/test dirs (which is what
# makes cargo re-emit E0463 when a build and a check share a target dir).
WARN_TARGET_DIR="${WARN_TARGET_DIR:-target-warn}"

echo "== zero-warning gate: -D warnings, default features =="
RUSTFLAGS="-D warnings" CARGO_TARGET_DIR="$WARN_TARGET_DIR" cargo check --workspace --all-targets

echo "== zero-warning gate: -D warnings, --features moe =="
RUSTFLAGS="-D warnings" CARGO_TARGET_DIR="$WARN_TARGET_DIR-moe" \
  cargo check --workspace --all-targets --features moe

echo "== default suite =="
cargo test --workspace

echo "== moe suite (release: the DeepSeek tests are unusable in debug) =="
# Compile the test binaries as a separate, retryable step. The FIRST build into a target
# dir whose artifacts were produced under different RUSTFLAGS can die while linking the
# test targets with "E0463: can't find crate for versorc_audit"; the identical invocation
# then succeeds because the artifact state is consistent. The retry is restricted to that
# one signature and to the compile step only -- a real build error or any test failure is
# never retried.
moe_compile_log="$(mktemp)"
if ! CARGO_TARGET_DIR="$MOE_TARGET_DIR" cargo test --release --features moe \
      -p versorc-runtime -p versorc-audit --no-run >"$moe_compile_log" 2>&1; then
  if grep -q 'E0463' "$moe_compile_log"; then
    echo "   cargo artifact race (E0463) on first build in $MOE_TARGET_DIR -- retrying once"
    CARGO_TARGET_DIR="$MOE_TARGET_DIR" cargo test --release --features moe \
      -p versorc-runtime -p versorc-audit --no-run
  else
    cat "$moe_compile_log"
    rm -f "$moe_compile_log"
    exit 1
  fi
fi
rm -f "$moe_compile_log"

CARGO_TARGET_DIR="$MOE_TARGET_DIR" cargo test --release --features moe \
  -p versorc-runtime -p versorc-audit --no-fail-fast
echo "== done =="
