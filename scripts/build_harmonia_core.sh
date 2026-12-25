#!/usr/bin/env bash
# Build the native C++ MxHarmonia core (compiled from source, no third-party deps).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/src/mxharmonia/csrc/harmonia_core.cpp"
OUT_DIR="$ROOT/src/mxharmonia/_native"
mkdir -p "$OUT_DIR"
CXX="${CXX:-g++}"
OUT="$OUT_DIR/libharmonia_core.so"
"$CXX" -O3 -march=native -fopenmp -std=c++17 -shared -fPIC "$SRC" -o "$OUT"
echo "built $OUT ($(stat -c%s "$OUT" 2>/dev/null || stat -f%z "$OUT") bytes)"
