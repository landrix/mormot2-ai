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
#   LAI_TESTS=TTestInferAudio run-fpc-infer-tests.sh  # only these test classes or
#                                    # class.method names (comma-separated)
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

UNITS="$SRC/app;$SRC/core;$SRC/crypt;$SRC/db;$SRC/lib;$SRC/net;$SRC/orm;$SRC/rest;$SRC/soa;$SRC/script;$SRC/misc;$SRC/tools/mget"
INCLUDES="$SRC;$SRC/core;$SRC/net"

PROG="infer.tests"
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
  -Fu"$LIB_SRC;$LIB_SRC/infer;$TEST_SRC;$UNITS" \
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

# without arguments the runner runs everything; --test restricts it (the
# ${a[@]+...} form keeps an empty array legal under set -u on bash < 4.4)
RUN_ARGS=()
if [ -n "${LAI_TESTS:-}" ]; then
  # one --test per name: the runner takes a single class or method per switch
  IFS=, read -r -a LAI_TEST_NAMES <<< "$LAI_TESTS"
  for t in "${LAI_TEST_NAMES[@]}"; do
    if [ -n "$t" ]; then RUN_ARGS+=(--test "$t"); fi
  done
fi
set +e
LD_LIBRARY_PATH="$OUT${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$OUT/$PROG" ${RUN_ARGS[@]+"${RUN_ARGS[@]}"} > "$TESTLOG" 2>&1
run_rc=$?
set -e

if [ "${VERBOSE:-0}" = "1" ]; then
  cat "$TESTLOG"
fi

# PASS needs the runner's summary with no failure among more than zero
# assertions: a --test filter that matches nothing must not pass
if [ "$run_rc" -eq 0 ] && grep -qE 'failed for all test suits: +0 / [1-9]' "$TESTLOG"; then
  echo "PASS: $PROG (rc=0). (Log: $TESTLOG)"
  grep -iE 'Tests passed|Assertion|Failed' "$TESTLOG" | tail -3 || true
  exit 0
fi

echo "FAIL: $PROG (run_rc=$run_rc). (full log: $TESTLOG)" >&2
tail -40 "$TESTLOG" >&2 || true
exit 1
