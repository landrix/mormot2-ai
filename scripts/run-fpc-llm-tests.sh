#!/usr/bin/env bash
set -euo pipefail

# Builds + runs the mORMot test suite of the LLM client (mormot.ai.llm.*) under
# Linux/FPC, usually via WSL. Modeled after run-fpc-tests.sh (same
# mORMot path/static wiring); the runner is mORMot TSynTests (llm.tests.lpr).
#
#   run-fpc-llm-tests.sh            # build + run
#   VERBOSE=1 run-fpc-llm-tests.sh  # show the full compiler/test log
#   run-fpc-llm-tests.sh --test TTestLlmResponses   # arguments go to the test program
#
# Logs: bin/fpc/llm.tests.buildlog (compiler)
#       bin/fpc/llm.tests.log      (test run)
# Exit code <> 0 on compile or test failures.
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
TEST_SRC="$LAI/tests"
OUT="$LAI/bin/fpc"
UNIT_OUT="$OUT/lib/$FPC_VERSION"
TARGET="${TARGET:-linux}"
ARCH="${ARCH:-$("$FPC" -iTP)}"

# Find vec0 ourselves. The extension lives (gitignored) in the repo, but the
# vectorstore test silently skips itself without SQLITE_EXT_DIR - and reports
# "1 assertion passed" while doing so, i.e. it looks like a run. Same class as
# the missing rebuild: a gate that checks less than it could, and does not say
# so. An explicitly set SQLITE_EXT_DIR still wins.
if [ -z "${SQLITE_EXT_DIR:-}" ] && [ -d "$LAI/vendor/sqlite-ext/$ARCH-$TARGET" ]; then
  export SQLITE_EXT_DIR="$LAI/vendor/sqlite-ext/$ARCH-$TARGET"
  echo ">>> SQLITE_EXT_DIR=$SQLITE_EXT_DIR (vec0 found)"
fi

UNITS="$SRC/app;$SRC/core;$SRC/crypt;$SRC/db;$SRC/lib;$SRC/net;$SRC/orm;$SRC/rest;$SRC/soa;$SRC/script;$SRC/misc;$SRC/tools/mget"
INCLUDES="$SRC;$SRC/core;$SRC/net"

PROG="llm.tests"
BUILDLOG="$OUT/$PROG.buildlog"
TESTLOG="$OUT/$PROG.log"

# Lock + snapshot (build-snapshot.sh): may repoint the source paths, UNIT_OUT and EXE_DIR
VENDOR="$LAI/vendor"
source "$LAI/scripts/build-snapshot.sh"
build_prepare
mkdir -p "$OUT" "$UNIT_OUT" "$EXE_DIR"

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
  -Fu"$LIB_SRC;$TEST_SRC;$UNITS" \
  -Fl"$STATIC/$ARCH-$TARGET" \
  -FU"$UNIT_OUT" \
  -FE"$EXE_DIR" \
  -o"$EXE_DIR/$PROG" \
  "$TEST_SRC/$PROG.lpr" > "$BUILDLOG" 2>&1
rc=$?
set -e
if [ $rc -eq 0 ]; then build_copy_back "$EXE_DIR/$PROG" "$OUT/$PROG" || rc=91; fi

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
  "$OUT/$PROG" "$@" > "$TESTLOG" 2>&1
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
