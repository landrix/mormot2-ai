#!/usr/bin/env bash
set -euo pipefail

# Generates the embedding reference (step 1 of docs/native-embeddings.md): embeds
# the German test corpus with the ORACLE sqlite-lembed + bge-m3 and writes
# tests/data/embed-de/reference/ (manifest.json, docs.f32, queries.f32).
#
#   embed-reference.sh                 # default corpus tests/data/embed-de
#   embed-reference.sh <datadir>       # another corpus in the same format
#   LEMBED_MODEL=<gguf> embed-reference.sh
#
# Needs the gitignored runtime artifacts under vendor/ (sqlite-ext/<arch>-linux,
# models/bge-m3-q8_0.gguf). The generated reference is checked in so that later
# parity/quality tests run WITHOUT lembed. Regenerate only if the corpus,
# model or lembed build changes - and then state the metrics in the commit.

LAI="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$LAI/scripts/fpc-env.sh"
ARCH="${ARCH:-$("$FPC" -iTP)}"

"$LAI/scripts/build-demo.sh" rag/embed-reference.lpr

export SQLITE_EXT_DIR="${SQLITE_EXT_DIR:-$LAI/vendor/sqlite-ext/$ARCH-linux}"
export LEMBED_MODEL="${LEMBED_MODEL:-$LAI/vendor/models/bge-m3-q8_0.gguf}"
export LD_LIBRARY_PATH="$SQLITE_EXT_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f "$SQLITE_EXT_DIR/lembed0.so" ] || { echo "FAIL: $SQLITE_EXT_DIR/lembed0.so is missing" >&2; exit 2; }
[ -f "$LEMBED_MODEL" ] || { echo "FAIL: model $LEMBED_MODEL is missing" >&2; exit 2; }

cd "$LAI"
# llama.cpp writes its load log to stderr - show only our own lines
"$LAI/bin/fpc/demos/embed-reference" "${1:-tests/data/embed-de}" 2> "$LAI/bin/fpc/demos/embed-reference.stderr.log"
