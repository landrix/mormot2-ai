#!/usr/bin/env bash
set -euo pipefail

# Baut eine (oder alle) LandrixAI-MCP-Demo(s) unter Linux/FPC (i.d.R. ueber WSL).
# Teilt den mORMot-Unit-Cache (bin/fpc/lib) mit run-fpc-tests.sh -> Folgebuilds
# sind schnell.
#
#   build-demo.sh                         # ALLE Demos (MCP-Transporte + LLM + RAG)
#   build-demo.sh mcp.examples.lpr        # eine Demo (Pfad relativ zu demos/)
#   build-demo.sh stdio/demo.mcp.stdio.lpr
#   VERBOSE=1 build-demo.sh ...           # vollen Compilerlog zeigen

# Wurzel dieser Extension (scripts/..) - unabhaengig vom Einbindungsort.
LAI="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Compiler fest auf die Baseline (setzt $FPC/$FPC_VERSION, Override: FPC=<compiler>).
source "$LAI/scripts/fpc-env.sh"
# Konsumenten-Repo: im Submodul-Fall liegt die Extension unter
# <konsument>/shared/delphi/landrixai, also drei Ebenen ueber LAI. Nur noch
# fuer den mORMot2-Default unten relevant.
ROOT="$(cd "$LAI/../../.." && pwd)"
# mORMot2-Quellbaum: per MORMOT2_ROOT frei setzbar (Standalone-Klon dieser
# Extension); ohne Override gilt der Submodul-Pfad im Konsumenten-Repo.
MORMOT2="${MORMOT2_ROOT:-$ROOT/shared/delphi/libs/_git_Synopse2}"
SRC="$MORMOT2/src"
STATIC="$MORMOT2/static"
LIB_SRC="$LAI/src"
DEMO_SRC="$LAI/demos"
OUT="$LAI/bin/fpc"
DEMO_OUT="$OUT/demos"
UNIT_OUT="$OUT/lib/$FPC_VERSION"      # geteilt mit run-fpc-tests.sh (mORMot-Cache)
TARGET="${TARGET:-linux}"
ARCH="${ARCH:-$("$FPC" -iTP)}"

UNITS="$SRC/app;$SRC/core;$SRC/crypt;$SRC/db;$SRC/lib;$SRC/net;$SRC/orm;$SRC/rest;$SRC/soa;$SRC/script;$SRC/misc;$SRC/tools/mget"
INCLUDES="$SRC;$SRC/core;$SRC/net"

mkdir -p "$UNIT_OUT" "$DEMO_OUT"

if [ "$#" -ge 1 ] && [ "$1" != "all" ]; then
  DEMOS=("$1")
else
  # WICHTIG: hier ALLE Demos auflisten, sonst meldet der "all"-Build faelschlich
  # "ALL DEMOS OK", obwohl LLM-/RAG-Demos nie gebaut (und evtl. kaputt) sind.
  DEMOS=(mcp.examples.lpr stdio/demo.mcp.stdio.lpr http/demo.mcp.http.lpr \
         jsonrpc/demo.mcp.jsonrpc.lpr streamable/demo.mcp.streamable.lpr \
         llm/llm-chat.lpr llm/llm-agent.lpr llm/llm-structured.lpr \
         llm/llm-embed.lpr llm/llm-vision.lpr llm/llm-anthropic.lpr \
         rag/rag-spike.lpr rag/rag-chat.lpr rag/rag-agent.lpr \
         rag/embed-reference.lpr rag/vector-bench.lpr infer/embed-bench.lpr \
         infer/llm-bench.lpr infer/linear-bench.lpr llm/llm-quickstart.lpr \
         infer/json-bench.lpr telemetry/telemetry-probe.lpr)
fi

build_one() {
  local lpr="$1"
  local name; name="$(basename "$lpr" .lpr)"
  local log="$DEMO_OUT/$name.buildlog"
  echo ">>> demo $name ($ARCH-$TARGET, FPC $FPC_VERSION)"
  set +e
  "$FPC" -MDelphi -Sci -Ci -O2 -g -gl -gw2 \
    -T"$TARGET" -P"$ARCH" \
    -Fi"$INCLUDES;$LAI/vendor" \
    -Fu"$LIB_SRC;$LIB_SRC/infer;$DEMO_SRC;$LAI/vendor;$UNITS" \
    -Fl"$STATIC/$ARCH-$TARGET" \
    -FU"$UNIT_OUT" \
    -FE"$DEMO_OUT" \
    -o"$DEMO_OUT/$name" \
    "$DEMO_SRC/$lpr" > "$log" 2>&1
  local rc=$?
  set -e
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
