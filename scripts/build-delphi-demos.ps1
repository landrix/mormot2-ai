<#
  Builds the demos of this extension with Delphi: Delphi 13 (dcc64, Win64) or,
  with -Delphi7, Delphi 7 (dcc32, Win32). Counterpart of scripts/build-demo.sh
  (FPC); same demo list.

  FPC is the reference compiler. This script checks that the demos also compile
  with the upper and the lower end of the Delphi range - the tests are covered
  by run-delphi-tests.ps1 and run-delphi7-tests.ps1.

  Examples:
    .\scripts\build-delphi-demos.ps1                       # all demos, Delphi 13
    .\scripts\build-delphi-demos.ps1 -Demo infer\llm-bench.lpr
    .\scripts\build-delphi-demos.ps1 -ShowAll              # full compiler log
    .\scripts\build-delphi-demos.ps1 -Dcc 'C:\...\dcc64.exe'   # explicit compiler, no version check
    .\scripts\build-delphi-demos.ps1 -Delphi7 -FastMM4 'C:\lib\FastMM4'

  Delphi 7: -Delphi7Root / $env:DELPHI7 (installation folder with Bin\DCC32.EXE
  and Lib) and -FastMM4 / $env:FASTMM4 (folder with FastMM4.pas), as in
  run-delphi7-tests.ps1.
  mORMot2: $env:MORMOT2_ROOT, otherwise the submodule layout of the consumer
  (<consumer>\shared\delphi\libs\_git_Synopse2, three levels above this repo).
  Output: bin\delphi\demos\ or bin\delphi7\demos\ (gitignored). The
  .lpr programs are placed there as .dpr - dcc accepts only a .dpr
  as project file.
#>
[CmdletBinding()]
param(
  # one demo, path relative to demos\ (e.g. infer\llm-bench.lpr); empty = all
  [string]$Demo = '',
  # path to dcc64.exe; if set = without version check (deliberate counter-check)
  [string]$Dcc = $env:DCC64,
  # Delphi 7 (Win32) instead of Delphi 13
  [switch]$Delphi7,
  [string]$Delphi7Root = $env:DELPHI7,
  [string]$FastMM4 = $env:FASTMM4,
  [switch]$ShowAll
)

$ErrorActionPreference = 'Stop'
$baseline = '37.0'   # Delphi 13

$lai = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$mormot2 = if ($env:MORMOT2_ROOT) { $env:MORMOT2_ROOT } else { Join-Path $lai '..\..\..\shared\delphi\libs\_git_Synopse2' }
if (-not (Test-Path (Join-Path $mormot2 'src\mormot.defines.inc'))) {
  throw "mORMot2 source tree not found at '$mormot2' - set MORMOT2_ROOT."
}
$mormot2 = (Resolve-Path $mormot2).Path
$src = Join-Path $mormot2 'src'
$mormotUnits = @($src) +
  @('core', 'lib', 'crypt', 'net', 'db', 'orm', 'rest', 'soa', 'app', 'misc', 'script', 'tools\mget' |
    ForEach-Object { Join-Path $src $_ })
$laiUnits = @((Join-Path $lai 'src'), (Join-Path $lai 'src\infer'), (Join-Path $lai 'demos'),
  (Join-Path $lai 'vendor'))
$inc = @($src, (Join-Path $src 'core'), (Join-Path $src 'net'), (Join-Path $lai 'vendor'))

if ($Delphi7) {
  # --- Delphi 7: as in run-delphi7-tests.ps1 ---
  if ([string]::IsNullOrWhiteSpace($Delphi7Root)) {
    # location on the development machine; elsewhere set -Delphi7Root or DELPHI7
    $Delphi7Root = Join-Path $lai '..\..\..\..\Borland\Delphi7'
  }
  $Dcc = Join-Path $Delphi7Root 'Bin\DCC32.EXE'
  if (-not (Test-Path $Dcc)) {
    throw "DCC32.EXE not found at '$Dcc' - set -Delphi7Root or DELPHI7."
  }
  $Delphi7Root = (Resolve-Path $Delphi7Root).Path
  $banner = (& $Dcc 2>&1 | Select-Object -First 1 | Out-String).Trim()
  if ($banner -notmatch 'Version 15\.0') {
    throw "'$Dcc' is not Delphi 7 (compiler 15.0): $banner"
  }
  if ([string]::IsNullOrWhiteSpace($FastMM4) -or
      -not (Test-Path (Join-Path $FastMM4 'FastMM4.pas'))) {
    throw "FastMM4.pas not found ('$FastMM4') - set -FastMM4 or FASTMM4."
  }
  $FastMM4 = (Resolve-Path $FastMM4).Path
  $label = 'i386-win32, Delphi 7'
  $units = @((Join-Path $Delphi7Root 'Lib'), (Join-Path $Delphi7Root 'Lib\Obj'), $FastMM4) +
    $mormotUnits + $laiUnits
  $inc += @($FastMM4)
  $out = Join-Path $lai 'bin\delphi7\demos'
} else {
  # --- Delphi 13: explicit (without check) or the installed one ---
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
  $label = "x86_64-win64, Delphi $compilerVersion"
  $units = @((Join-Path $bds 'lib\win64\release')) + $mormotUnits + $laiUnits
  $out = Join-Path $lai 'bin\delphi\demos'
}
$dcu = Join-Path $out 'dcu'
New-Item -ItemType Directory -Force -Path $dcu | Out-Null

# IMPORTANT: list ALL demos here (like build-demo.sh), otherwise the overall
# run wrongly reports success for demos that were never built
$demos = if ($Demo) { @($Demo) } else {
  @('mcp.examples.lpr', 'stdio\demo.mcp.stdio.lpr', 'http\demo.mcp.http.lpr',
    'jsonrpc\demo.mcp.jsonrpc.lpr', 'streamable\demo.mcp.streamable.lpr',
    'llm\llm-chat.lpr', 'llm\llm-agent.lpr', 'llm\llm-structured.lpr',
    'llm\llm-embed.lpr', 'llm\llm-vision.lpr', 'llm\llm-anthropic.lpr',
    'rag\rag-spike.lpr', 'rag\rag-chat.lpr', 'rag\rag-agent.lpr',
    'rag\embed-reference.lpr', 'rag\vector-bench.lpr', 'infer\embed-bench.lpr',
    'infer\llm-bench.lpr', 'infer\linear-bench.lpr', 'infer\cpu-bench.lpr', 'llm\llm-quickstart.lpr',
    'infer\json-bench.lpr', 'telemetry\telemetry-probe.lpr', 'asr\transcribe.lpr',
    'asr\window-bench.lpr', 'asr\dictate.lpr')
}

$failed = 0
foreach ($d in $demos) {
  $lpr = Join-Path (Join-Path $lai 'demos') $d
  if (-not (Test-Path $lpr)) { throw "Demo not found: '$lpr'" }
  $name = [IO.Path]::GetFileNameWithoutExtension($lpr)
  $dpr = Join-Path $out "$name.dpr"
  $buildLog = Join-Path $out "$name.buildlog"
  Copy-Item $lpr $dpr -Force
  # Delphi 7 takes the program name without the last dot part
  # (demo.mcp.http -> demo.mcp.exe, mcp.examples -> mcp.exe): remove both names
  # beforehand, never report an old program
  $short = [IO.Path]::GetFileNameWithoutExtension($name)
  Remove-Item (Join-Path $out "$name.exe"), (Join-Path $out "$short.exe") -ErrorAction SilentlyContinue

  Write-Host ">>> demo $name ($label)"
  # plus the demo's directory: FPC finds units next to the program on its own,
  # dcc does not (the .dpr lives in the output folder)
  $demoUnits = @($units) + @(Split-Path -Parent $lpr)
  # -B: always recompile everything (no stale compiled-unit cache), -GD: map file
  if ($Delphi7) {
    # -N: unit output (Delphi 7 does not know -NU yet); paths also as -R
    & $Dcc -B -Q -GD "-U$($demoUnits -join ';')" "-I$($inc -join ';')" "-R$($demoUnits -join ';')" `
      "-O$(Join-Path $mormot2 'static\delphi')" "-N$dcu" "-E$out" $dpr *> $buildLog
  } else {
    & $Dcc -B -Q -GD "-U$($demoUnits -join ';')" "-I$($inc -join ';')" "-R$src" `
      "-O$(Join-Path $mormot2 'static\delphi')" '-NSSystem;Winapi;System.Win;Data;Data.Win;Xml' `
      "-NU$dcu" "-E$out" $dpr *> $buildLog
  }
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
    Write-Host "FAIL(compile): $name (rc=$rc) - details: $buildLog" -ForegroundColor Red
    Get-Content $buildLog -Tail 15
    $failed++
    continue
  }
  # store under the full name: otherwise the transport demos (demo.mcp.*)
  # overwrite each other under Delphi 7
  $exe = Join-Path $out "$name.exe"
  if (-not (Test-Path $exe) -and (Test-Path (Join-Path $out "$short.exe"))) {
    Move-Item (Join-Path $out "$short.exe") $exe -Force
  }
  if (-not (Test-Path $exe)) {
    Write-Host "FAIL: $name - no program produced ($exe)" -ForegroundColor Red
    $failed++
    continue
  }
  Write-Host "OK: $exe"
}
if ($failed -gt 0) {
  Write-Host "SOME DEMOS FAILED ($failed)" -ForegroundColor Red
  exit 1
}
Write-Host 'ALL DEMOS OK'
exit 0
