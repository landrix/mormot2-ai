# shellcheck shell=bash
# Selects the FPC compiler for the build/test scripts of this extension. Included via
# `source` and sets $FPC (invocation) + $FPC_VERSION (banner/logs and the
# version-separated unit cache lib/$FPC_VERSION of the build scripts).
#
# Why not simply `fpc` from the PATH: development machines often have several
# FPCs side by side (release, release candidate, trunk). Which one is called `fpc`
# is decided by the shell startup chain - a trunk default would otherwise silently switch the build.
#
# Baseline: FPC 3.2.4 (since 2026-09-30; the release candidate, until 3.2.4 final is released).
# Resolution:
#   1. $FPC set     -> exactly this compiler, without baseline check (deliberate counter-check,
#                     e.g. `FPC=fpc322 scripts/run-fpc-tests.sh`); FPC_EXPECT=<version>
#                     still demands a specific version in that case
#   2. fpc324       -> wrapper in the PATH, if present (custom build with isolated config);
#                      without a login shell (`wsl -e bash ...`) directly $HOME/.local/bin/fpc324
#   3. fpc          -> PATH default (e.g. distribution FPC in the container)
# In cases 2/3 the version must match the baseline, otherwise the build aborts.

FPC_BASELINE="3.2.4"

if [ -n "${FPC:-}" ]; then
  FPC_CHECK=0
elif command -v fpc324 >/dev/null 2>&1; then
  FPC="fpc324"
  FPC_CHECK=1
# Also look in ~/.local/bin without a login shell (wsl -e bash ...), where the wrapper lives.
elif [ -x "$HOME/.local/bin/fpc324" ]; then
  FPC="$HOME/.local/bin/fpc324"
  FPC_CHECK=1
else
  FPC="fpc"
  FPC_CHECK=1
fi

if ! FPC_VERSION="$("$FPC" -iV 2>/dev/null)"; then
  echo "FAIL: FPC compiler '$FPC' not executable - set FPC=<compiler> or install FPC $FPC_BASELINE" >&2
  exit 127
fi

if [ -n "${FPC_EXPECT:-}" ] && [ "$FPC_VERSION" != "$FPC_EXPECT" ]; then
  echo "FAIL: '$FPC' is FPC $FPC_VERSION, FPC_EXPECT requires $FPC_EXPECT." >&2
  exit 1
fi

if [ "$FPC_CHECK" = "1" ] && [ "$FPC_VERSION" != "$FPC_BASELINE" ]; then
  echo "FAIL: '$FPC' is FPC $FPC_VERSION, baseline is $FPC_BASELINE." \
       "Override deliberately with FPC=<compiler>." >&2
  exit 1
fi
