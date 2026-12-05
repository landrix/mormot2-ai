#!/usr/bin/env bash
set -euo pipefail

# Builds + runs the mORMot test suite of the native inference engine (src/infer,
# docs/native-inference.md) under Linux/FPC, usually via WSL. Modeled after
# run-fpc-llm-tests.sh; the runner is mORMot TSynTests (infer.tests.lpr). Needs
# no model weights: all reference data is checked in under
# tests/data/infer-ref/ (tools/infer-ref/make_reference.py).
#
#   run-fpc-infer-tests.sh            # build + run
#   VERBOSE=1 run-fpc-infer-tests.sh  # show the full compiler/test log
#   LAI_INFER_GATE=1 run-fpc-infer-tests.sh  # + corpus gate BGE-M3 Q8 (nDCG@10,
#                                    # scalar about 1 h; needs the lembed GGUF)
#
# With models present (vendor/models/bge-m3/, vendor/models/bge-m3-q8_0.gguf)
# the tests against the real BGE-M3 run as well, otherwise SKIP;
# LAI_REQUIRE_MODEL=1 turns a missing model into a failure.
#
# Logs: bin/fpc/infer.tests.buildlog (compiler)
#       bin/fpc/infer.tests.log      (test run)
# Exit code <> 0 on compile or test failures.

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
TEST_SRC="$LAI/tests"
OUT="$LAI/bin/fpc"
UNIT_OUT="$OUT/lib/$FPC_VERSION"
TARGET="${TARGET:-linux}"
ARCH="${ARCH:-$("$FPC" -iTP)}"

UNITS="$SRC/app;$SRC/core;$SRC/crypt;$SRC/db;$SRC/lib;$SRC/net;$SRC/orm;$SRC/rest;$SRC/soa;$SRC/script;$SRC/misc;$SRC/tools/mget"
INCLUDES="$SRC;$SRC/core;$SRC/net"

PROG="infer.tests"
BUILDLOG="$OUT/$PROG.buildlog"
TESTLOG="$OUT/$PROG.log"

mkdir -p "$UNIT_OUT"

# ALWAYS recompile our own units. FPC does not reliably detect a changed .pas
# next to an existing .ppu in $UNIT_OUT here: a change to src/mormot.ai.mcp.pas
# demonstrably ran through against the old binary (the test stayed green although
# the fix was removed), only a change under tests/ triggered the rebuild. A gate
# that ignores source changes is worse than none at all - it proves fixes that
# are not in there.
# Discard only our own units: the mORMot2 cache stays, otherwise every run
# costs minutes instead of seconds.
rm -f "$UNIT_OUT"/mormot.ai.*.ppu "$UNIT_OUT"/mormot.ai.*.o
rm -f "$UNIT_OUT"/test.*.ppu "$UNIT_OUT"/test.*.o

echo ">>> $PROG ($ARCH-$TARGET, FPC $FPC_VERSION)"
set +e
"$FPC" -MDelphi -Sci -Ci -O2 -g -gl -gw2 \
  -T"$TARGET" -P"$ARCH" \
  -Fi"$INCLUDES" \
  -Fu"$LIB_SRC;$LIB_SRC/infer;$TEST_SRC;$UNITS" \
  -Fl"$STATIC/$ARCH-$TARGET" \
  -FU"$UNIT_OUT" \
  -FE"$OUT" \
  -o"$OUT/$PROG" \
  "$TEST_SRC/$PROG.lpr" > "$BUILDLOG" 2>&1
rc=$?
set -e

if [ "${VERBOSE:-0}" = "1" ]; then
  cat "$BUILDLOG"
else
  grep -E '(Warning|Error|Fatal):' "$BUILDLOG" | grep -vE '^mormot\..*Warning:' || true
fi

if [ $rc -ne 0 ]; then
  echo "FAIL(compile): $PROG (rc=$rc) - details: $BUILDLOG" >&2
  tail -25 "$BUILDLOG" >&2
  exit $rc
fi

set +e
LD_LIBRARY_PATH="$OUT${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$OUT/$PROG" > "$TESTLOG" 2>&1
run_rc=$?
set -e

if [ "${VERBOSE:-0}" = "1" ]; then
  cat "$TESTLOG"
fi

if [ "$run_rc" -eq 0 ] && grep -qiE 'Failed +0|0 +failed|Assertion' "$TESTLOG"; then
  echo "PASS: $PROG (rc=0). (Log: $TESTLOG)"
  grep -iE 'Tests passed|Assertion|Failed' "$TESTLOG" | tail -3 || true
  exit 0
fi

echo "FAIL: $PROG (run_rc=$run_rc). (full log: $TESTLOG)" >&2
tail -40 "$TESTLOG" >&2 || true
exit 1
