#!/usr/bin/env bash
# hpc_benchmark_matrix.sh — thread-scaling and residency matrix for the DeepSeek-MoE decode.
#
# Runs the 32-token deterministic decode at several rayon thread counts, each in a fresh
# process (rayon reads RAYON_NUM_THREADS once, at pool creation). For every run it records
# getrusage(RUSAGE_CHILDREN) faults, tok/s, ms/token and the generated text, then asserts
# determinism across the whole matrix and reports whether full residency was achieved.
#
# Usage
#   ./scripts/hpc_benchmark_matrix.sh                          # 8 16 <nproc>
#   ./scripts/hpc_benchmark_matrix.sh --threads "8 16 32 64"
#   ./scripts/hpc_benchmark_matrix.sh --threads 4 --tokens 64 --out /tmp/run
#   ./scripts/hpc_benchmark_matrix.sh --summarize /tmp/run     # re-print an existing matrix
#
# Requires the model-backed test binary:
#   RUSTFLAGS="-C target-cpu=native -C opt-level=3" CARGO_TARGET_DIR=target-hpc \
#     cargo test --release --workspace --features moe --no-run
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd -- "$HERE/.." && pwd)"
PY="${PYTHON:-python3}"
RUNNER="$HERE/hpc_run_one.py"

THREADS=""
TOKENS=32
OUT=""
SUMMARIZE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --threads)   THREADS="${2:?--threads needs a list like \"8 16 32 64\"}"; shift 2 ;;
    --tokens)    TOKENS="${2:?}"; shift 2 ;;
    --out)       OUT="${2:?}"; shift 2 ;;
    --summarize) SUMMARIZE="${2:?}"; shift 2 ;;
    -h|--help)   sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) printf 'unknown argument: %s\n' "$1" >&2; exit 64 ;;
  esac
done

command -v "$PY" >/dev/null 2>&1 || { echo "python3 required" >&2; exit 70; }
[[ -f "$RUNNER" ]] || { echo "missing $RUNNER" >&2; exit 70; }

if [[ -n "$SUMMARIZE" ]]; then
  exec "$PY" "$RUNNER" --summarize "$SUMMARIZE"
fi

NPROC="$(nproc)"
if [[ -z "$THREADS" ]]; then
  # the default matrix is the one a sizing decision actually needs: below saturating,
  # at the core count, and at the thread count
  if (( NPROC > 8 )); then THREADS="8 $NPROC"; else THREADS="$NPROC"; fi
fi

if [[ -z "$OUT" ]]; then
  OUT="$REPO/target-hpc/bench-$(date +%Y%m%d-%H%M%S)"
fi
mkdir -p "$OUT"

printf '== host\n'
printf '   cpu   : %s\n' "$(awk -F: '/model name/{print $2; exit}' /proc/cpuinfo | sed 's/^ //')"
printf '   nproc : %s\n' "$NPROC"
printf '   ram   : %s GiB total / %s GiB available\n' \
  "$(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo)" \
  "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)"
printf '   simd  : %s\n' "$(grep -m1 '^flags' /proc/cpuinfo | tr ' ' '\n' | grep -E '^(avx2|avx512f|avx512vnni|avx512_bf16|f16c)$' | sort -u | tr '\n' ' ')"
printf '== matrix: threads=[%s] tokens=%s out=%s\n' "$THREADS" "$TOKENS" "$OUT"

RC=0
for t in $THREADS; do
  [[ "$t" =~ ^[0-9]+$ ]] || { echo "not a thread count: $t" >&2; exit 64; }
  printf -- '-- %s threads\n' "$t"
  if ! "$PY" "$RUNNER" --threads "$t" --out "$OUT/t${t}.json" \
        >"$OUT/t${t}.log" 2>&1; then
    printf '   run failed; see %s\n' "$OUT/t${t}.log" >&2
    tail -3 "$OUT/t${t}.log" >&2 || true
    RC=1
    continue
  fi
  "$PY" - "$OUT/t${t}.json" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
p = r["parsed"]
print(f"   {p.get('tok_s', 0):.3f} tok/s  {p.get('ms_per_token', 0):.1f} ms/token  "
      f"majflt/token {p.get('majflt_per_token', 0):.0f}  ru_majflt {r['rusage']['majflt']}  "
      f"wall {r['wall_s']}s")
EOF
done

printf '\n'
"$PY" "$RUNNER" --summarize "$OUT" | tee "$OUT/matrix.md" || RC=1

printf '\n== raw records in %s\n' "$OUT"
exit "$RC"
