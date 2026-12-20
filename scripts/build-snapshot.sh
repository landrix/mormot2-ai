# shellcheck shell=bash
# Build lock and source snapshot for the FPC build scripts of this extension
# (run-fpc-tests.sh, run-fpc-llm-tests.sh, run-fpc-infer-tests.sh, build-demo.sh).
# Sourced after $LAI, $FPC_VERSION, $OUT, $SRC, $STATIC, $ARCH and $TARGET are set.
#
#   build_prepare   1. Lock: flock on ~/mormot2-ai-build/<checkout>-<hash>/mormot2-ai.lock (fd 9,
#                      held until the script ends, i.e. for build AND test run). A second run
#                      waits up to LAI_LOCK_WAIT seconds (default 1800) and names the last
#                      registered holder. Without flock (macOS) the run goes on unlocked.
#                   2. Snapshot: if this checkout lives under /mnt/<drive> (WSL on a Windows
#                      drive), rsync mirrors the sources (*.pas, *.inc, *.lpr of src, tests,
#                      demos, vendor and mORMot2 src, plus static/<arch>-<target>) to
#                      ~/mormot2-ai-build/<checkout>-<hash>/mormot2-ai/src and points LIB_SRC,
#                      TEST_SRC, DEMO_SRC, VENDOR, SRC, STATIC, UNITS, INCLUDES, UNIT_OUT and
#                      EXE_DIR there. rsync keeps the timestamps. Elsewhere (Linux file system,
#                      macOS) or with LAI_BUILD_IN_PLACE=1 everything stays in the checkout
#                      and EXE_DIR=$OUT.
#   build_copy_back <exe> <target>   copy a built program from the snapshot into the checkout.
#
# Programs are copied back to bin/fpc and run from there: the tests find tests/data and
# vendor/models relative to the executable, so nothing changes for them. Stack traces show
# paths under ~/mormot2-ai-build.
#
# Why: FPC reads every file of a checkout on /mnt/<drive> through the WSL 9P file system;
# measured on 2026-12-20 in the consumer repo, a warm test build took 11.6 s there and 1.8 s
# from the snapshot. Why the lock: unit cache, programs and logs under bin/fpc are shared,
# two concurrent runs silently break each other's .ppu/.o files or overwrite a running program.

lai_hash() {
  if command -v sha256sum >/dev/null 2>&1; then
    printf '%s' "$1" | sha256sum | cut -c1-8
  elif command -v shasum >/dev/null 2>&1; then
    printf '%s' "$1" | shasum -a 256 | cut -c1-8
  else
    printf '%s' "$1" | cksum | cut -d' ' -f1
  fi
}

# Folder name plus hash of the path: two checkouts never share a work folder.
BUILD_BASE="${LAI_BUILD_DIR:-$HOME/mormot2-ai-build}/$(basename "$LAI" | tr -c 'A-Za-z0-9_.\n-' '_')-$(lai_hash "$LAI")"

lai_lock() {
  local lock="$BUILD_BASE/mormot2-ai.lock"
  mkdir -p "$BUILD_BASE"
  if ! command -v flock >/dev/null 2>&1; then
    return 0
  fi
  exec 9>>"$lock"
  if ! flock -n 9; then
    echo ">>> waiting for another run in this checkout: $(cat "$lock.holder" 2>/dev/null || echo unknown)"
    if ! flock -w "${LAI_LOCK_WAIT:-1800}" 9; then
      echo "FAIL: checkout still busy after ${LAI_LOCK_WAIT:-1800} s ($(cat "$lock.holder" 2>/dev/null || echo unknown))" >&2
      exit 3
    fi
  fi
  printf 'PID %s, %s, since %s\n' "$$" "${0#"$LAI"/}" "$(date '+%Y-%m-%d %H:%M:%S')" > "$lock.holder"
}

# lai_sync <source dir> <target dir>: only Pascal sources, keeps timestamps
lai_sync() {
  mkdir -p "$2"
  rsync -a --delete --prune-empty-dirs --exclude='/models/' --exclude='/sqlite-ext/' \
    --include='*/' --include='*.pas' --include='*.inc' --include='*.lpr' --exclude='*' \
    "$1/" "$2/"
}

build_prepare() {
  lai_lock
  EXE_DIR="$OUT"
  [ "${LAI_BUILD_IN_PLACE:-0}" = "1" ] && return 0
  case "$LAI" in /mnt/*) ;; *) return 0 ;; esac
  if ! command -v rsync >/dev/null 2>&1; then
    echo ">>> note: rsync missing, building in the checkout" >&2
    return 0
  fi
  local work="$BUILD_BASE/mormot2-ai" b
  b="$work/src"
  lai_sync "$LAI/src" "$b/lai/src"
  lai_sync "$LAI/tests" "$b/lai/tests"
  lai_sync "$LAI/demos" "$b/lai/demos"
  lai_sync "$LAI/vendor" "$b/lai/vendor"
  lai_sync "$SRC" "$b/mormot2/src"
  mkdir -p "$b/mormot2/static"
  rsync -a --delete "$STATIC/$ARCH-$TARGET" "$b/mormot2/static/"
  LIB_SRC="$b/lai/src"; TEST_SRC="$b/lai/tests"; DEMO_SRC="$b/lai/demos"; VENDOR="$b/lai/vendor"
  SRC="$b/mormot2/src"; STATIC="$b/mormot2/static"
  UNITS="$SRC/app;$SRC/core;$SRC/crypt;$SRC/db;$SRC/lib;$SRC/net;$SRC/orm;$SRC/rest;$SRC/soa;$SRC/script;$SRC/misc;$SRC/tools/mget"
  INCLUDES="$SRC;$SRC/core;$SRC/net"
  UNIT_OUT="$work/lib/$FPC_VERSION"
  EXE_DIR="$work/bin/$FPC_VERSION"
}

build_copy_back() {
  [ "$1" = "$2" ] && return 0
  cp -f "$1" "$2.tmp" && mv -f "$2.tmp" "$2"
}
