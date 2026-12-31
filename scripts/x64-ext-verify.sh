#!/usr/bin/env bash
# One-time verification of the x86_64-linux vec0/lembed0 extensions (Docker deploy
# target) against mORMot's STATIC SQLite (not the distro CLI). Builds rag-spike natively for
# x86_64-linux with FPC and runs it with the x86_64-linux extensions. Intended for
# an amd64 container (QEMU) on an aarch64 host. Output in /tmp (no interference
# with the aarch64 unit cache under bin/fpc).
set -euo pipefail

ROOT="${ROOT:-/work}"
# mORMot2 source tree: MORMOT2_ROOT as in the other scripts, else the consumer layout.
MORMOT2="${MORMOT2_ROOT:-$ROOT/shared/delphi/libs/_git_Synopse2}"
SRC="$MORMOT2/src"
STATIC="$MORMOT2/static"
LAI="${LAI_ROOT:-$ROOT/shared/delphi/landrixai}"
# Compiler pinned to the baseline (sets $FPC/$FPC_VERSION, override: FPC=<compiler>).
source "$LAI/scripts/fpc-env.sh"
LIB_SRC="$LAI/src"
DEMO_SRC="$LAI/demos"
VENDOR="$LAI/vendor"
ARCH="x86_64"
OUT="/tmp/x64-ext"
UNIT_OUT="$OUT/lib/$FPC_VERSION"
mkdir -p "$UNIT_OUT"

UNITS="$SRC/app;$SRC/core;$SRC/crypt;$SRC/db;$SRC/lib;$SRC/net;$SRC/orm;$SRC/rest;$SRC/soa;$SRC/script;$SRC/misc;$SRC/tools/mget"
INCLUDES="$SRC;$SRC/core;$SRC/net"

echo ">>> fpc $FPC_VERSION ($FPC) target=$ARCH-linux"
"$FPC" -MDelphi -Sci -Ci -O2 -Tlinux -P"$ARCH" \
  -Fi"$INCLUDES;$VENDOR" \
  -Fu"$LIB_SRC;$DEMO_SRC;$VENDOR;$UNITS" \
  -Fl"$STATIC/$ARCH-linux" \
  -FU"$UNIT_OUT" \
  -FE"$OUT" \
  -o"$OUT/rag-spike" \
  "$DEMO_SRC/rag/rag-spike.lpr" > "$OUT/build.log" 2>&1 \
  || { echo "FAIL(compile)"; tail -25 "$OUT/build.log"; exit 1; }
echo "OK build: $OUT/rag-spike"

export SQLITE_EXT_DIR="$VENDOR/sqlite-ext/x86_64-linux"
export LEMBED_MODEL="$VENDOR/models/all-MiniLM-L6-v2.e4ce9877.f16.gguf"
export LEMBED_DIM=384
export LD_LIBRARY_PATH="$SQLITE_EXT_DIR"
echo ">>> run rag-spike (x86_64, mORMot static SQLite + x86_64 vec0/lembed0)"
"$OUT/rag-spike"
