<#
  Builds and runs the test suites of this extension with Delphi (dcc64, Win64).
  Counterpart of scripts/run-fpc-tests.sh and scripts/run-fpc-llm-tests.sh.

  FPC is the reference compiler. The extension builds with Delphi 7 to 13; this
  script checks the upper end, Delphi 13 (compiler version 37.0). The lower end,
  Delphi 7 (Win32), is checked by run-delphi7-tests.ps1.

  Examples:
    .\scripts\run-delphi-tests.ps1                  # all suites (MCP, LLM, inference)
    .\scripts\run-delphi-tests.ps1 -Suite mcp       # one suite
    .\scripts\run-delphi-tests.ps1 -Suite infer -Tests TTestInferFast   # one class
    .\scripts\run-delphi-tests.ps1 -ShowAll         # full compiler + test log
    .\scripts\run-delphi-tests.ps1 -Dcc 'C:\...\dcc64.exe'   # explicit compiler, no version check

  mORMot2: $env:MORMOT2_ROOT, otherwise the submodule layout of the consumer
  (<consumer>\shared\delphi\libs\_git_Synopse2, three levels above this repo).
  Output: bin\delphi\ (gitignored). The .lpr programs are placed there as .dpr
  - dcc accepts only a .dpr as project file.
  On ARM64 Windows the x64 test programs run under emulation (Prism).
#>
[CmdletBinding()]
param(
  [ValidateSet('all', 'mcp', 'llm', 'infer')]
  [string]$Suite = 'all',
  # path to dcc64.exe; if set = without version check (deliberate counter-check)
  [string]$Dcc = $env:DCC64,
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
$baseline = '37.0'   # Delphi 13

$lai = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$mormot2 = if ($env:MORMOT2_ROOT) { $env:MORMOT2_ROOT } else { Join-Path $lai '..\..\..\shared\delphi\libs\_git_Synopse2' }
if (-not (Test-Path (Join-Path $mormot2 'src\mormot.defines.inc'))) {
  throw "mORMot2 source tree not found at '$mormot2' - set MORMOT2_ROOT."
}
$mormot2 = (Resolve-Path $mormot2).Path

# --- Compiler: explicit (without check) or the installed Delphi 13 ---
if ([string]::IsNullOrWhiteSpace($Dcc)) {
  $bds = if ($env:BDS) { $env:BDS } else { Join-Path ${env:ProgramFiles(x86)} "Embarcadero\Studio\$baseline" }
  $Dcc = Join-Path $bds 'bin\dcc64.exe'
  if (-not (Test-Path $Dcc)) {
    throw "dcc64.exe not found at '$Dcc' - install Delphi 13 or pass -Dcc."
  }
  $banner = (& $Dcc --version 2>&1 | Out-String).Trim()
  if ($banner -notmatch "version $([regex]::Escape($baseline))") {
    throw "'$Dcc' is not Delphi 13 (compiler $baseline): $banner. Override deliberately with -Dcc."
  }
} else {
  if (-not (Test-Path $Dcc)) { throw "dcc64.exe not found: '$Dcc'" }
  $bds = Split-Path -Parent (Split-Path -Parent $Dcc)
}
$compilerVersion = if ((& $Dcc --version 2>&1 | Out-String) -match 'version (\d+\.\d+)') { $Matches[1] } else { '?' }

$src = Join-Path $mormot2 'src'
$units = @((Join-Path $bds 'lib\win64\release'), $src) +
  @('core', 'lib', 'crypt', 'net', 'db', 'orm', 'rest', 'soa', 'app', 'misc', 'script', 'tools\mget' |
    ForEach-Object { Join-Path $src $_ }) +
  @((Join-Path $lai 'src'), (Join-Path $lai 'src\infer'), (Join-Path $lai 'tests'), (Join-Path $lai 'vendor'))
$inc = @($src, (Join-Path $src 'core'), (Join-Path $src 'net'))
$out = Join-Path $lai 'bin\delphi'
$dcu = Join-Path $out 'dcu'
New-Item -ItemType Directory -Force -Path $dcu | Out-Null

# find vec0 ourselves (like run-fpc-llm-tests.sh): without SQLITE_EXT_DIR the
# vectorstore test silently skips itself and still looks like a run
$ext = Join-Path $lai 'vendor\sqlite-ext\x86_64-win64'
# for this run only: restored at the end, otherwise a later run in the same
# PowerShell (e.g. the Win32 run with Delphi 7) inherits the 64-bit vec0
$extDirBefore = $env:SQLITE_EXT_DIR
if (-not $env:SQLITE_EXT_DIR -and (Test-Path $ext)) {
  $env:SQLITE_EXT_DIR = $ext
  Write-Host ">>> SQLITE_EXT_DIR=$ext (vec0 found)"
}

$suites = if ($Suite -eq 'all') { @('mcp', 'llm', 'infer') } else { @($Suite) }
$failed = 0
foreach ($s in $suites) {
  $prog = "$s.tests"
  $dpr = Join-Path $out "$prog.dpr"
  $buildLog = Join-Path $out "$prog.buildlog"
  $testLog = Join-Path $out "$prog.log"
  Copy-Item (Join-Path $lai "tests\$prog.lpr") $dpr -Force

  Write-Host ">>> $prog (x86_64-win64, Delphi $compilerVersion)"
  # -B: always recompile everything - same lesson as in run-fpc-tests.sh: a
  # gate that tests a stale compiled-unit cache proves fixes that are not in
  # there. -GD: map file, so that mORMot resolves exception addresses to unit/line.
  & $Dcc -B -Q -GD "-U$($units -join ';')" "-I$($inc -join ';')" "-R$src" `
    "-O$(Join-Path $mormot2 'static\delphi')" '-NSSystem;Winapi;System.Win;Data;Data.Win;Xml' `
    "-NU$dcu" "-E$out" $dpr *> $buildLog
  $rc = $LASTEXITCODE

  if ($ShowAll) {
    Get-Content $buildLog
  } else {
    # Messages are localized (English/German). Always show errors, warnings
    # only from our own sources - those from mORMot2 itself are not ours.
    Select-String -Path $buildLog -Pattern '(Error|Fatal|Fehler|Schwerwiegend):' | ForEach-Object Line
    Select-String -Path $buildLog -Pattern '(Warning|Warnung):' |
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

  # mORMot TSynTests: without parameters -> Run; exit code reflects failed assertions
  $runOut = & (Join-Path $out "$prog.exe") @testArgs 2>&1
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
