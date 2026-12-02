#!/usr/bin/env bash
# Rebuilds build/pixel-sorter using a profile recorded from a short run (profile-guided optimization).
#
#   tools/pgo.sh [input.npy] [seconds]
#
# Going back to a normal build: cmake -S . -B build -DPIXEL_SORTER_PGO=OFF && cmake --build build
# A stale profile (a "coverage-mismatch" error) means the sources changed: run this script again.
set -euo pipefail

input=${1:-input_npy/1080x2340_palette.npy}
seconds=${2:-20}

rm -rf build/pgo
cmake -S . -B build -DPIXEL_SORTER_PGO=generate
cmake --build build --parallel 4 --target pixel-sorter
timeout --signal=INT "$seconds" build/pixel-sorter "$input" build/pgo/output.npy --kernel-radius 200 || test $? -eq 124
cmake -S . -B build -DPIXEL_SORTER_PGO=use
cmake --build build --parallel 4 --target pixel-sorter
