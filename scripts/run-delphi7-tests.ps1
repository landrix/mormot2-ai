<#
  Builds and runs the test suites of this extension with Delphi 7 (dcc32, Win32).
  Counterpart of run-delphi-tests.ps1 (Delphi 13, Win64).

  Delphi 7 is the oldest Delphi version that mORMot2 supports. The extension
  builds there without generics: registries via TSynDictionary, typed tools via
  TMcpRecordTool (TMcpToolBase<T> exists only with HASGENERICS). The run here
  proves that at run time, not only at compile time - RTTI from
  Rtti.RegisterFromText, AnsiString text I/O and Win32 behave differently.

  Examples:
    .\scripts\run-delphi7-tests.ps1                 # all suites (MCP, LLM, inference)
    .\scripts\run-delphi7-tests.ps1 -Suite mcp      # one suite
    .\scripts\run-delphi7-tests.ps1 -ShowAll        # full compiler + test log
    .\scripts\run-delphi7-tests.ps1 -Delphi7 'C:\Borland\Delphi7' -FastMM4 'C:\lib\FastMM4'

  Delphi 7: -Delphi7 / $env:DELPHI7 (installation folder with Bin\DCC32.EXE and
  Lib). The installed Bin\dcc32.cfg is not needed: all paths come from here
  (it often points to an old installation location).
  FastMM4: -FastMM4 / $env:FASTMM4 (folder with FastMM4.pas, FastMM4Messages.pas,
  FastMM4Options.inc). Under Delphi 7, mORMot2 pulls in the memory manager via
  mormot.uses.inc; it is a separate library and is not part of this repo.
  mORMot2: $env:MORMOT2_ROOT, otherwise the submodule layout of the consumer.
  Output: bin\delphi7\ (gitignored).
#>
[CmdletBinding()]
param(
  [ValidateSet('all', 'mcp', 'llm', 'infer')]
  [string]$Suite = 'all',
  [string]$Delphi7 = $env:DELPHI7,
  [string]$FastMM4 = $env:FASTMM4,
  [switch]$ShowAll,
  # compile only, do not run (e.g. to test the binary on another machine;
  # under x64 emulation the suite takes hours)
  [switch]$BuildOnly,
  # only these test classes, e.g. TTestInferFast,TTestInferGguf (with one -Suite);
  # the test runner matches parts of names
  [string[]]$Tests = @()
)

$ErrorActionPreference = 'Stop'
# -Tests a,b arrives as one string when called through "pwsh -File"
$Tests = @($Tests | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
if ($Tests -and ($Suite -eq 'all')) { throw '-Tests needs one -Suite: mcp, llm or infer.' }
$testArgs = @($Tests | ForEach-Object { '--test'; $_ })

$lai = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$mormot2 = if ($env:MORMOT2_ROOT) { $env:MORMOT2_ROOT } else { Join-Path $lai '..\..\..\shared\delphi\libs\_git_Synopse2' }
if (-not (Test-Path (Join-Path $mormot2 'src\mormot.defines.inc'))) {
  throw "mORMot2 source tree not found at '$mormot2' - set MORMOT2_ROOT."
}
$mormot2 = (Resolve-Path $mormot2).Path

if ([string]::IsNullOrWhiteSpace($Delphi7)) {
  # location on the development machine; elsewhere set -Delphi7 or DELPHI7
  $Delphi7 = Join-Path $lai '..\..\..\..\Borland\Delphi7'
}
$Dcc = Join-Path $Delphi7 'Bin\DCC32.EXE'
if (-not (Test-Path $Dcc)) {
  throw "DCC32.EXE not found at '$Dcc' - set -Delphi7 or DELPHI7."
}
$Delphi7 = (Resolve-Path $Delphi7).Path
$banner = (& $Dcc 2>&1 | Select-Object -First 1 | Out-String).Trim()
if ($banner -notmatch 'Version 15\.0') {
  throw "'$Dcc' is not Delphi 7 (compiler 15.0): $banner"
}

if ([string]::IsNullOrWhiteSpace($FastMM4) -or
    -not (Test-Path (Join-Path $FastMM4 'FastMM4.pas'))) {
  throw "FastMM4.pas not found ('$FastMM4') - set -FastMM4 or FASTMM4."
}
$FastMM4 = (Resolve-Path $FastMM4).Path

$src = Join-Path $mormot2 'src'
$units = @((Join-Path $Delphi7 'Lib'), (Join-Path $Delphi7 'Lib\Obj'), $FastMM4, $src) +
  @('core', 'lib', 'crypt', 'net', 'db', 'orm', 'rest', 'soa', 'app', 'misc', 'script', 'tools\mget' |
    ForEach-Object { Join-Path $src $_ }) +
  @((Join-Path $lai 'src'), (Join-Path $lai 'src\infer'), (Join-Path $lai 'tests'), (Join-Path $lai 'vendor'))
$inc = @($src, (Join-Path $src 'core'), (Join-Path $src 'net'), $FastMM4)
$out = Join-Path $lai 'bin\delphi7'
$dcu = Join-Path $out 'dcu'
New-Item -ItemType Directory -Force -Path $dcu | Out-Null

# vec0 exists only as a 64-bit library: a Win32 process cannot load it.
# An (inherited) SQLITE_EXT_DIR only counts here if it points to an i386-win32
# bundle; otherwise the vec0 test skips itself, and that is reported.
$extDirBefore = $env:SQLITE_EXT_DIR
if ($env:SQLITE_EXT_DIR -and ($env:SQLITE_EXT_DIR -notmatch 'i386-win32')) {
  Write-Host ">>> SQLITE_EXT_DIR=$($env:SQLITE_EXT_DIR) is not a Win32 bundle - ignored for this run"
  $env:SQLITE_EXT_DIR = $null
}
$ext = Join-Path $lai 'vendor\sqlite-ext\i386-win32'
if (-not $env:SQLITE_EXT_DIR -and (Test-Path $ext)) {
  $env:SQLITE_EXT_DIR = $ext
  Write-Host ">>> SQLITE_EXT_DIR=$ext (vec0 found)"
}
if (-not $env:SQLITE_EXT_DIR) {
  Write-Host '>>> no Win32 vec0: the vec0 test of the LLM suite is skipped'
}

$suites = if ($Suite -eq 'all') { @('mcp', 'llm', 'infer') } else { @($Suite) }
$failed = 0
foreach ($s in $suites) {
  $prog = "$s.tests"
  $dpr = Join-Path $out "$prog.dpr"
  $buildLog = Join-Path $out "$prog.buildlog"
  $testLog = Join-Path $out "$prog.log"
  Copy-Item (Join-Path $lai "tests\$prog.lpr") $dpr -Force
  # an old program must never run for a new build: remove both possible
  # names beforehand (Delphi 7 shortens "mcp.tests" to mcp.exe)
  Remove-Item (Join-Path $out "$s.exe"), (Join-Path $out "$prog.exe") -ErrorAction SilentlyContinue

  Write-Host ">>> $prog (i386-win32, Delphi 7)"
  # -B: always recompile everything (see run-delphi-tests.ps1). -N: unit output
  # (Delphi 7 does not know -NU yet). -GD: map file for mORMot stack traces.
  # dcc32 reads paths with spaces only in quotes.
  & $Dcc -B -Q -GD "-U$($units -join ';')" "-I$($inc -join ';')" "-R$($units -join ';')" `
    "-O$(Join-Path $mormot2 'static\delphi')" "-N$dcu" "-E$out" $dpr *> $buildLog
  $rc = $LASTEXITCODE

  if ($ShowAll) {
    Get-Content $buildLog
  } else {
    Select-String -Path $buildLog -Pattern '(Error|Fatal):' | ForEach-Object Line
    Select-String -Path $buildLog -Pattern 'Warning:' |
      Where-Object { $_.Line -notmatch '\\mormot\.(core|net|db|orm|rest|crypt|lib|soa|app|misc|script|tools)\.' } |
      ForEach-Object Line
  }
  if ($rc -ne 0) {
    Write-Host "FAIL(compile): $prog (rc=$rc) - details: $buildLog" -ForegroundColor Red
    Get-Content $buildLog -Tail 15
    $failed++
    continue
  }

  if ($BuildOnly) {
    Write-Host "BUILT: $prog -> $out"
    continue
  }

  # Delphi 7 does not allow dots in the program name: "mcp.tests" becomes mcp.exe
  $exe = Join-Path $out "$s.exe"
  if (-not (Test-Path $exe)) { $exe = Join-Path $out "$prog.exe" }
  $runOut = & $exe @testArgs 2>&1
  $runRc = $LASTEXITCODE
  $runOut | Set-Content -Path $testLog -Encoding utf8
  if ($ShowAll) { $runOut }
  $summary = $runOut | Select-String -Pattern 'Total assertions failed for all test suits' | Select-Object -Last 1
  # more than zero assertions: a name in -Tests that matches nothing must not pass
  if (($runRc -eq 0) -and ($summary -match ':\s+0 / [1-9]')) {
    Write-Host "PASS: $prog - $($summary.Line.Trim()) (Log: $testLog)"
  } else {
    Write-Host "FAIL: $prog (rc=$runRc) - full log: $testLog" -ForegroundColor Red
    $runOut | Select-String -Pattern '(^!|FAILED|Exception)' | Select-Object -First 30 | ForEach-Object Line
    $failed++
  }
}
$env:SQLITE_EXT_DIR = $extDirBefore
if ($failed -gt 0) { exit 1 }
exit 0
