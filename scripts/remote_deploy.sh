#!/usr/bin/env bash
# remote_deploy.sh — provision a clean Ubuntu/Debian HPC instance for versorc-moe.
#
# Idempotent: every step checks before it acts, so re-running is safe.
# Non-interactive: no prompts, no editors, DEBIAN_FRONTEND=noninteractive.
# No credentials: this script never reads, writes or forwards a secret. Access is whatever
# the calling SSH session already grants.
#
# Modes
#   --check            preflight only: report RAM/CPU/disk/limits, change nothing
#   --build            preflight + build  (skip package installation)
#   (default)          preflight + install + build + smoke test
#
# Usage
#   scp scripts/remote_deploy.sh server:~/
#   ssh server 'bash remote_deploy.sh --check'          # look before you leap
#   ssh server 'bash remote_deploy.sh'                  # full provision
#
# Environment overrides
#   REPO_URL   git remote to clone (default: the origin recorded in this file's header)
#   REPO_DIR   where to place the checkout (default: ~/versorc-moe)
#   MODEL_DIR  where the GGUF lives (default: $REPO_DIR/models)
#   MIN_RAM_GIB hard floor for the preflight (default: 32)
set -euo pipefail

REPO_URL="${REPO_URL:-}"
REPO_DIR="${REPO_DIR:-$HOME/versorc-moe}"
MODEL_DIR="${MODEL_DIR:-$REPO_DIR/models}"
MIN_RAM_GIB="${MIN_RAM_GIB:-32}"
TARGET_DIR="target-hpc"
MODE=full

usage() { sed -n '2,28p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

say()  { printf '\n== %s\n' "$*"; }
ok()   { printf '   [ok]   %s\n' "$*"; }
warn() { printf '   [warn] %s\n' "$*" >&2; }
die()  { printf '   [FAIL] %s\n' "$*" >&2; exit "${2:-1}"; }

case "${1:-}" in
  --check) MODE=check ;;
  --build) MODE=build ;;
  -h|--help) usage 0 ;;
  "") ;;
  *) die "unknown argument: $1 (try --help)" 64 ;;
esac

# --------------------------------------------------------------------------
# 1. preflight — measure before touching anything
# --------------------------------------------------------------------------
say "preflight: host"
. /etc/os-release 2>/dev/null || true
printf '   os        : %s %s\n' "${PRETTY_NAME:-unknown}" "$(uname -r)"
printf '   arch      : %s\n' "$(uname -m)"
printf '   cpus      : %s (nproc), %s threads available to rayon by default\n' \
  "$(nproc)" "$(nproc)"

RAM_KIB="$(awk '/^MemTotal:/{print $2}' /proc/meminfo)"
RAM_GIB=$((RAM_KIB / 1024 / 1024))
printf '   ram       : %s GiB total, %s GiB available\n' "$RAM_GIB" \
  "$(awk '/^MemAvailable:/{print int($2/1024/1024)}' /proc/meminfo)"
if (( RAM_GIB < MIN_RAM_GIB )); then
  die "RAM ${RAM_GIB} GiB is below the ${MIN_RAM_GIB} GiB floor: this is not the target instance.
       Cross-building with -C target-cpu=<server> from a smaller host is NOT a workaround:
       build scripts are executed locally and die with SIGILL (measured on the reference laptop)."
fi
ok "RAM floor satisfied (${RAM_GIB} >= ${MIN_RAM_GIB} GiB)"

say "preflight: SIMD"
FLAGS="$(grep -m1 '^flags' /proc/cpuinfo || true)"
for f in avx2 avx512f avx512vnni avx512_bf16 f16c; do
  if grep -qw "$f" <<<"$FLAGS"; then printf '   %-12s present\n' "$f"; else printf '   %-12s absent\n' "$f"; fi
done
if ! grep -qw avx512f <<<"$FLAGS"; then
  warn "no AVX-512 on this CPU: the build below is still correct, but the AVX-512 comparison
       row in HPC_VS_LAPTOP_BENCHMARK.md cannot be filled from this machine"
fi

say "preflight: disk"
AVAIL_GIB="$(df -Pk "$HOME" | awk 'NR==2{print int($4/1024/1024)}')"
printf '   %s GiB free under %s\n' "$AVAIL_GIB" "$HOME"
(( AVAIL_GIB >= 40 )) || die "need >= 40 GiB free (toolchain + target + a 10.85 GB model); have ${AVAIL_GIB}"

say "preflight: memlock limits"
printf '   soft  RLIMIT_MEMLOCK : %s\n' "$(ulimit -l)"
printf '   hard  RLIMIT_MEMLOCK : %s\n' "$(ulimit -Hl)"
# The hard limit cannot be raised by an unprivileged process; only root or a systemd unit can.
if [[ "$(ulimit -Hl)" == "unlimited" ]]; then
  ulimit -l unlimited && ok "memlock pinned to unlimited (soft), hard already unlimited"
else
  warn "hard RLIMIT_MEMLOCK=$(ulimit -Hl) KiB: 'ulimit -l unlimited' will be refused.
       Pinning is therefore capped at that value. Run under root, or set
       LimitMEMLOCK=infinity in the systemd unit, or accept page-cache residency instead
       of mlock. This script does not fake it."
fi

if [[ "$MODE" == "check" ]]; then
  say "--check complete: nothing was installed or built"
  exit 0
fi

# --------------------------------------------------------------------------
# 2. toolchain
# --------------------------------------------------------------------------
if [[ "$MODE" == "full" ]]; then
  say "toolchain: base packages"
  if command -v apt-get >/dev/null 2>&1; then
    MISSING=()
    for pkg in build-essential clang cmake git pkg-config libssl-dev curl; do
      dpkg -s "$pkg" >/dev/null 2>&1 || MISSING+=("$pkg")
    done
    if (( ${#MISSING[@]} )); then
      printf '   installing: %s\n' "${MISSING[*]}"
      export DEBIAN_FRONTEND=noninteractive
      if [[ "$(id -u)" == "0" ]]; then
        apt-get update -qq && apt-get install -y -qq --no-install-recommends "${MISSING[@]}"
      else
        sudo -n apt-get update -qq && sudo -n apt-get install -y -qq --no-install-recommends "${MISSING[@]}" \
          || die "package install needs root and passwordless sudo; re-run as root or install manually"
      fi
      ok "packages installed"
    else
      ok "all base packages already present (idempotent no-op)"
    fi
  else
    warn "apt-get not found: install build-essential clang cmake git pkg-config libssl-dev yourself"
  fi
fi

say "toolchain: rust"
if command -v cargo >/dev/null 2>&1; then
  ok "cargo $(cargo -V | awk '{print $2}') present, skipping rustup"
else
  command -v curl >/dev/null 2>&1 || die "curl missing, cannot install rustup"
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable --profile minimal
  # shellcheck disable=SC1091
  . "$HOME/.cargo/env"
  ok "rustup stable installed"
fi
# shellcheck disable=SC1091
[[ -f "$HOME/.cargo/env" ]] && . "$HOME/.cargo/env"

# --------------------------------------------------------------------------
# 3. repository
# --------------------------------------------------------------------------
say "repository"
if [[ -d "$REPO_DIR/.git" ]]; then
  ok "existing checkout at $REPO_DIR (not pulling; pass a fresh REPO_DIR to update)"
elif [[ -n "$REPO_URL" ]]; then
  git clone --depth 1 "$REPO_URL" "$REPO_DIR" || die "clone failed: $REPO_URL"
  ok "cloned into $REPO_DIR"
else
  die "no checkout at $REPO_DIR and REPO_URL is empty.
       Either: REPO_URL=git@host:repo.git bash $0
       or:     tar -C \"$(dirname "$REPO_DIR")\" -xzf versorc-ai.tar.gz   (then re-run)"
fi
cd "$REPO_DIR"

# --------------------------------------------------------------------------
# 4. build with native microarchitecture
# --------------------------------------------------------------------------
say "build: RUSTFLAGS=-C target-cpu=native -C opt-level=3"
export RUSTFLAGS="-C target-cpu=native -C opt-level=3"
export CARGO_TARGET_DIR="$TARGET_DIR"
cargo build --release --workspace --features moe
ok "built into $REPO_DIR/$TARGET_DIR/release"

# --------------------------------------------------------------------------
# 5. smoke test (must not need the model)
# --------------------------------------------------------------------------
say "smoke test"
"$CARGO_TARGET_DIR/release/versorc-ai" --help >/dev/null && ok "versorc-ai runs"
"$CARGO_TARGET_DIR/release/versorc-audit" --help >/dev/null && ok "versorc-audit runs"

say "model"
if [[ -d "$MODEL_DIR" ]] && compgen -G "$MODEL_DIR/*.gguf" >/dev/null; then
  ok "GGUF present in $MODEL_DIR: $(du -sh "$MODEL_DIR" 2>/dev/null | cut -f1)"
else
  warn "no .gguf in $MODEL_DIR. The DeepSeek benchmark needs one:
       rsync -avP laptop:$HOME/versorc-ai/models/deepseek-moe-16b-base-q4_k_m.gguf $MODEL_DIR/"
fi

cat <<EOF

== provisioned
   repo    : $REPO_DIR
   target  : $REPO_DIR/$TARGET_DIR/release
   next    :
     cd $REPO_DIR
     ./scripts/hpc_benchmark_matrix.sh --threads "8 16 32 64"
EOF
