#!/usr/bin/env bash
set -euo pipefail

# Builds one (or all) LandrixAI MCP demo(s) under Linux/FPC (usually via WSL).
# Shares the mORMot unit cache (bin/fpc/lib) with run-fpc-tests.sh -> follow-up
# builds are fast.
#
#   build-demo.sh                         # ALL demos (MCP transports + LLM + RAG)
#   build-demo.sh mcp.examples.lpr        # one demo (path relative to demos/)
#   build-demo.sh stdio/demo.mcp.stdio.lpr
#   VERBOSE=1 build-demo.sh ...           # show the full compiler log
#
# Lock + snapshot (build-snapshot.sh): one build/test run per checkout at a time; on
# /mnt/<drive> (WSL) the build runs from an rsync copy under ~/mormot2-ai-build and the program
# is copied back to bin/fpc. LAI_BUILD_IN_PLACE=1 builds in the checkout.

# Root of this extension (scripts/..) - independent of where it is embedded.
LAI="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Compiler pinned to the baseline (sets $FPC/$FPC_VERSION, override: FPC=<compiler>).
source "$LAI/scripts/fpc-env.sh"
# Consumer repo: in the submodule case the extension lives under
# <consumer>/shared/delphi/landrixai, i.e. three levels above LAI. Only still
# relevant for the mORMot2 default below.
ROOT="$(cd "$LAI/../../.." && pwd)"
# mORMot2 source tree: freely settable via MORMOT2_ROOT (standalone clone of this
# extension); without an override the submodule path in the consumer repo applies.
MORMOT2="${MORMOT2_ROOT:-$ROOT/shared/delphi/libs/_git_Synopse2}"
SRC="$MORMOT2/src"
STATIC="$MORMOT2/static"
LIB_SRC="$LAI/src"
DEMO_SRC="$LAI/demos"
OUT="$LAI/bin/fpc"
DEMO_OUT="$OUT/demos"
UNIT_OUT="$OUT/lib/$FPC_VERSION"      # shared with run-fpc-tests.sh (mORMot cache)
TARGET="${TARGET:-linux}"
ARCH="${ARCH:-$("$FPC" -iTP)}"

UNITS="$SRC/app;$SRC/core;$SRC/crypt;$SRC/db;$SRC/lib;$SRC/net;$SRC/orm;$SRC/rest;$SRC/soa;$SRC/script;$SRC/misc;$SRC/tools/mget"
INCLUDES="$SRC;$SRC/core;$SRC/net"

# Lock + snapshot (build-snapshot.sh): may repoint the source paths, UNIT_OUT and EXE_DIR
VENDOR="$LAI/vendor"
source "$LAI/scripts/build-snapshot.sh"
build_prepare
mkdir -p "$OUT" "$UNIT_OUT" "$DEMO_OUT" "$EXE_DIR/demos"

if [ "$#" -ge 1 ] && [ "$1" != "all" ]; then
  DEMOS=("$1")
else
  # IMPORTANT: list ALL demos here, otherwise the "all" build wrongly reports
  # "ALL DEMOS OK" although LLM/RAG demos were never built (and may be broken).
  DEMOS=(mcp.examples.lpr stdio/demo.mcp.stdio.lpr http/demo.mcp.http.lpr \
         jsonrpc/demo.mcp.jsonrpc.lpr streamable/demo.mcp.streamable.lpr \
         llm/llm-chat.lpr llm/llm-agent.lpr llm/llm-structured.lpr \
         llm/llm-embed.lpr llm/llm-vision.lpr llm/llm-anthropic.lpr \
         rag/rag-spike.lpr rag/rag-chat.lpr rag/rag-agent.lpr \
         rag/embed-reference.lpr rag/vector-bench.lpr infer/embed-bench.lpr \
         infer/llm-bench.lpr infer/linear-bench.lpr infer/cpu-bench.lpr llm/llm-quickstart.lpr \
         infer/json-bench.lpr telemetry/telemetry-probe.lpr asr/transcribe.lpr \
         asr/window-bench.lpr asr/dictate.lpr)
fi

build_one() {
  local lpr="$1"
  local name; name="$(basename "$lpr" .lpr)"
  local log="$DEMO_OUT/$name.buildlog"
  echo ">>> demo $name ($ARCH-$TARGET, FPC $FPC_VERSION)"
  set +e
  "$FPC" -MDelphi -Sci -Ci -O2 -g -gl -gw2 \
    -T"$TARGET" -P"$ARCH" \
    -Fi"$INCLUDES;$VENDOR" \
    -Fu"$LIB_SRC;$LIB_SRC/infer;$DEMO_SRC;$VENDOR;$UNITS" \
    -Fl"$STATIC/$ARCH-$TARGET" \
    -FU"$UNIT_OUT" \
    -FE"$EXE_DIR/demos" \
    -o"$EXE_DIR/demos/$name" \
    "$DEMO_SRC/$lpr" > "$log" 2>&1
  local rc=$?
  set -e
  if [ $rc -eq 0 ]; then build_copy_back "$EXE_DIR/demos/$name" "$DEMO_OUT/$name" || rc=91; fi
  if [ "${VERBOSE:-0}" = "1" ]; then
    cat "$log"
  else
    grep -E '(Warning|Error|Fatal):' "$log" | grep -vE '^mormot\..*Warning:' || true
  fi
  if [ $rc -ne 0 ]; then
    echo "FAIL(compile): $name (rc=$rc) - $log" >&2
    tail -20 "$log" >&2
    return $rc
  fi
  echo "OK: $DEMO_OUT/$name"
}

fail=0
for d in "${DEMOS[@]}"; do
  build_one "$d" || fail=1
done
[ "$fail" -eq 0 ] && echo "ALL DEMOS OK" || { echo "SOME DEMOS FAILED" >&2; exit 1; }
