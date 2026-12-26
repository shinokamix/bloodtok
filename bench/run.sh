#!/usr/bin/env bash
# Runs native (Rust + Blood) and Python benchmarks, verifies FNV-1a parity,
# and regenerates bench/benchmarks-{dark,light}.svg plus Markdown tables.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

ITERS="${1:-5}"
OS="$(uname -s)"
ARCH="$(uname -m)"
if [ "$OS" = "Darwin" ]; then
  LIB_EXT="dylib"
  CPU="$(sysctl -n machdep.cpu.brand_string)"
  THREADS="$(sysctl -n hw.ncpu)"
else
  LIB_EXT="so"
  CPU="$(lscpu | awk -F: '/Model name/{gsub(/^[ \t]+/,"",$2); print $2; exit}')"
  THREADS="$(nproc)"
fi

TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT

BIN="$TMPDIR/bloodtok_bench"
LIB="$TMPDIR/libbloodtok.${LIB_EXT}"
RESULTS="$TMPDIR/results.txt"

echo "Building bloodtok_bench and bloodtok_ffi (--opt 3 --lto full)..." >&2
blood build bloodtok_bench.main --opt 3 --lto full -o "$BIN"
blood build bloodtok_ffi --emit cdylib --opt 3 --lto full -o "$LIB"

{
  echo "META cpu $CPU"
  echo "META os $OS $ARCH"
  echo "META threads $THREADS"
  echo "META date $(date +%Y-%m-%d)"
  (cd bench/rust && cargo run --release --bin bench)
  "$BIN" suite data "$ITERS"
  if python3 -c "import tiktoken, tokenizers" 2>/dev/null; then
    BLOODTOK_LIB_PATH="$LIB" python3 bench/python.py "$ITERS"
  elif command -v uv >/dev/null 2>&1; then
    BLOODTOK_LIB_PATH="$LIB" uv run --with tiktoken --with tokenizers python3 bench/python.py "$ITERS"
  else
    echo "error: tiktoken and tokenizers are required for Python benchmarks (install them or uv)" >&2
    exit 1
  fi
} > "$RESULTS"

echo "Verifying parity and generating SVGs..." >&2
"$BIN" chart "$RESULTS" bench
echo "Wrote bench/benchmarks-dark.svg and bench/benchmarks-light.svg" >&2
