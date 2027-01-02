<#
  Builds and runs the test suites of this extension with FPC for Windows x64.
  Counterpart of scripts/run-fpc-tests.sh and its siblings, which run under Linux.

  Examples:
    .\scripts\run-fpc-win64-tests.ps1 -Suite infer -Tests TTestInferFast,TTestInferGguf
    .\scripts\run-fpc-win64-tests.ps1 -Suite infer -Lanes     # whole suite, parts side by side
    .\scripts\run-fpc-win64-tests.ps1 -Suite infer -Lanes -Exe bin\delphi\infer.tests.exe

  -Tests: only these classes. The test runner matches parts of names: TTestInferQwen3
  also runs TTestInferQwen35 and TTestInferQwen38Chat.
  -Lanes: splits the inference suite into processes that run at the same time; the GPU
  lane starts once the big models of the CPU lane have left the memory. Needs about 64 GB
  with all models present. Classes that no lane names run in the lane "small", and the
  script fails if a class of the program is missing in the results.
  -Exe: runs this program instead of building one, e.g. that of run-delphi-tests.ps1 -BuildOnly.

  Compiler: -Fpc / $env:FPC_WIN64 (ppcx64.exe or ppcrossx64.exe, FPC 3.2.4), otherwise
  ppcx64.exe from the PATH; -FpcConfig / $env:FPC_WIN64_CFG names its configuration file.
  mORMot2: $env:MORMOT2_ROOT, otherwise the submodule layout of the consumer.
  Output: bin\fpc-win64\<suite>\ and bin\lanes\ (gitignored).
#>
[CmdletBinding()]
param(
  [ValidateSet('mcp', 'llm', 'infer')]
  [string]$Suite = 'infer',
  [string[]]$Tests = @(),
  [switch]$Lanes,
  [string]$Exe,
  [string]$Fpc = $env:FPC_WIN64,
  [string]$FpcConfig = $env:FPC_WIN64_CFG,
  [switch]$BuildOnly
)

$ErrorActionPreference = 'Stop'
$baseline = '3.2.4'

$lai = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if ($Lanes -and (($Suite -ne 'infer') -or $Tests)) { throw '-Lanes runs the whole inference suite: no -Tests, no other -Suite.' }
if ($Exe -and $BuildOnly) { throw '-Exe and -BuildOnly exclude each other.' }
# -Tests a,b arrives as one string when called through "pwsh -File"
$Tests = @($Tests | ForEach-Object { $_ -split ',' } | Where-Object { $_ })

# --- build ---
if ($Exe) {
  $Exe = (Resolve-Path $Exe).Path
} else {
  $mormot2 = if ($env:MORMOT2_ROOT) { $env:MORMOT2_ROOT } else { Join-Path $lai '..\..\..\shared\delphi\libs\_git_Synopse2' }
  if (-not (Test-Path (Join-Path $mormot2 'src\mormot.defines.inc'))) {
    throw "mORMot2 source tree not found at '$mormot2' - set MORMOT2_ROOT."
  }
  $mormot2 = (Resolve-Path $mormot2).Path
  if (-not $Fpc) { $Fpc = 'ppcx64.exe' }
  if (-not (Get-Command $Fpc -ErrorAction Ignore)) { throw "FPC not found: '$Fpc' - pass -Fpc or set FPC_WIN64." }
  $version = (& $Fpc -iV | Out-String).Trim()
  if ($version -ne $baseline) { throw "'$Fpc' is FPC $version, expected $baseline." }

  $src = Join-Path $mormot2 'src'
  $units = @('src', 'src\infer', 'tests', 'vendor' | ForEach-Object { Join-Path $lai $_ }) +
    @('app', 'core', 'crypt', 'db', 'lib', 'net', 'orm', 'rest', 'soa', 'script', 'misc', 'tools\mget' |
      ForEach-Object { Join-Path $src $_ })
  $inc = @($src, (Join-Path $src 'core'), (Join-Path $src 'net'), (Join-Path $lai 'vendor'))
  $static = Join-Path $mormot2 'static'
  $out = Join-Path $lai "bin\fpc-win64\$Suite"
  New-Item -ItemType Directory -Force -Path "$out\lib" | Out-Null
  $buildLog = Join-Path $out 'build.log'
  $Exe = Join-Path $out "$Suite.tests.exe"
  Remove-Item $Exe -ErrorAction Ignore
  $a = @()
  if ($FpcConfig) { $a += '-n', "@$FpcConfig" }
  # no -B: only changed units are recompiled, which keeps the loop of
  # editing and testing short; delete bin\fpc-win64 for a build from scratch
  $a += '-Twin64', '-Px86_64', '-MDelphi', '-Sci', '-Ci', '-O2', '-g', '-gl', '-gw2',
    "-Fi$($inc -join ';')", "-Fu$($units -join ';')", "-Fl$static\x86_64-win64;$static\delphi",
    "-FU$out\lib", "-FE$out", "$lai\tests\$Suite.tests.lpr"
  Write-Host ">>> $Suite.tests (x86_64-win64, FPC $version)"
  & $Fpc @a *> $buildLog
  if (($LASTEXITCODE -ne 0) -or -not (Test-Path $Exe)) {
    Write-Host "FAIL(compile): $Suite.tests - details: $buildLog" -ForegroundColor Red
    Get-Content $buildLog -Tail 15
    exit 1
  }
  if ($BuildOnly) { Write-Host "BUILT: $Exe"; exit 0 }
}

# --- run ---
function Start-Lane([string]$Name, [string[]]$Classes) {
  # a folder per lane below the checkout: separate logs, test data still found upwards
  $dir = Join-Path $lai "bin\lanes\$((Split-Path (Split-Path $Exe) -Leaf))\$Name"
  New-Item -ItemType Directory -Force $dir | Out-Null
  Copy-Item $Exe "$dir\tests.exe" -Force
  $a = @('--noenter') + @($Classes | Where-Object { $_ } | ForEach-Object { '--test'; $_ })
  $p = Start-Process "$dir\tests.exe" -ArgumentList $a -WorkingDirectory $dir -NoNewWindow -PassThru `
    -RedirectStandardOutput "$dir\run.log" -RedirectStandardError "$dir\err.log"
  $null = $p.Handle   # keeps ExitCode readable
  [pscustomobject]@{ Name = $Name; Proc = $p; Log = "$dir\run.log" }
}

$extDirBefore = $env:SQLITE_EXT_DIR
$ext = Join-Path $lai 'vendor\sqlite-ext\x86_64-win64'
if (-not $env:SQLITE_EXT_DIR -and (Test-Path $ext)) { $env:SQLITE_EXT_DIR = $ext }
$t0 = Get-Date
$run = @()
try {
  $expected = 0
  if ($Lanes) {
    $plan = [ordered]@{
      heavy    = 'TTestInferQwen3', 'TTestInferGemma4', 'TTestInferHarmony'
      parakeet = , 'TTestInferParakeet'
      gpu      = 'TTestInferVulkan', 'TTestInferCuda', 'TTestInferAsr', 'TTestAsrApi', 'TTestInferLlmNative'
    }
    $all = @((& $Exe --tests) -replace "`0", '' | Where-Object { $_ -match '^\s*TTest\w+\s*$' } | ForEach-Object Trim)
    $expected = $all.Count
    if ($expected -eq 0) { throw "'$Exe --tests' lists no test class." }
    $named = @($plan.Values | ForEach-Object { $_ })
    $small = @($all | Where-Object { $c = $_; -not ($named | Where-Object { $c -like "*$_*" }) })
    $run += Start-Lane 'heavy' $plan.heavy
    $run += Start-Lane 'parakeet' $plan.parakeet
    $run += Start-Lane 'small' $small
    $run[0].Proc.WaitForExit()
    $run += Start-Lane 'gpu' $plan.gpu
  } else {
    $run += Start-Lane $Suite $Tests
  }
  $run | ForEach-Object { $_.Proc.WaitForExit() }
} finally {
  # also on Ctrl+C: only the programs started here
  $run | Where-Object { -not $_.Proc.HasExited } | ForEach-Object { $_.Proc.Kill() }
  $env:SQLITE_EXT_DIR = $extDirBefore
}

$failed = 0; $sum = 0; $classes = 0
foreach ($r in $run) {
  $txt = (Get-Content $r.Log -Raw) -replace "`0", ''
  $m = [regex]::Match($txt, 'failed for all test suits:\s+([\d,]+) / ([\d,]+)')
  $n = [int]('0' + ($m.Groups[2].Value -replace ',', ''))
  $sum += $n
  $classes += [regex]::Matches($txt, 'Total failed: ').Count
  # more than zero assertions: a name that matches nothing must not pass
  $ok = ($r.Proc.ExitCode -eq 0) -and ($m.Groups[1].Value -eq '0') -and ($n -gt 0)
  if (-not $ok) { $failed++ }
  '{0}: {1} - {2} / {3} failed, {4:n1} min (Log: {5})' -f $(if ($ok) { 'PASS' } else { 'FAIL' }), $r.Name,
    $m.Groups[1].Value, $m.Groups[2].Value, ($r.Proc.ExitTime - $r.Proc.StartTime).TotalMinutes, $r.Log
  [regex]::Matches($txt, '(?m)^.*(SKIP|FAILED|Exception).*$') | Select-Object -First 25 | ForEach-Object { "    $($_.Value.Trim())" }
}
if ($Lanes) {
  '{0:n0} assertions in {1} of {2} classes, {3:n1} min' -f $sum, $classes, $expected, ((Get-Date) - $t0).TotalMinutes
  if ($classes -ne $expected) { Write-Host 'FAIL: not every class ran exactly once' -ForegroundColor Red; $failed++ }
}
if ($failed -gt 0) { exit 1 }
exit 0
