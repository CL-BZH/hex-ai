#!/bin/sh
# Builds the web version of Hex in Web/site/: the page, the engines compiled
# to WebAssembly (hex.wasm) and the AlphaZero models.
# Needs Zig's C++ compiler: pip install ziglang
# Test: node Web/test_wasm.mjs, then serve Web/site/ (for example
# python3 -m http.server -d Web/site) and open http://localhost:8000
set -e
cd "$(dirname "$0")/.."
ZIG="${ZIG:-python3 -m ziglang}"
OUT=Web/site
mkdir -p "$OUT/models"
# No threads, no files and no exception handling in WASI's C++ library:
# HEX_SINGLE_THREAD and HEX_NO_FILES leave them out; Web/wasm_runtime.cpp
# reports a thrown error and stops
$ZIG c++ -target wasm32-wasi -O2 -s -std=c++20 \
  -DHEX_SINGLE_THREAD -DHEX_NO_FILES -fexceptions -mexec-model=reactor \
  -I. Web/hex_web.cpp Web/wasm_runtime.cpp -o "$OUT/hex.wasm"
cp Web/index.html Web/style.css Web/app.mjs Web/worker.mjs Web/hex_engine.mjs Web/analysis.mjs "$OUT/"
cp Models/alphazero_4x4.bin Models/alphazero_5x5.bin Models/alphazero_7x7.bin Models/alphazero_9x9.bin "$OUT/models/"
echo "Built $OUT ($(wc -c < "$OUT/hex.wasm") bytes of WebAssembly)"
