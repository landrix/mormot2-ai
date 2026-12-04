// LandrixAI - telemetry probe (mormot.ai.telemetry, backlog B12)
// - prints the layout of the NVML records it uses, the boards found, the step
//   of their energy counter, a second reader opened and closed beside the
//   first one, then one line a second with a UTC time stamp - to lay beside
//   nvidia-smi --query-gpu=timestamp,... -l 1 or another counter of the same
//   seconds
//
//   usage: telemetry-probe [seconds=10] [busy threads=0]
//   - busy threads: that many threads spin for the whole run - a known load
//     for the CPU share where no other counter can be read beside it
program telemetry.probe;

{$I mormot.defines.inc}

{$ifdef OSWINDOWS}
  {$apptype console}
{$endif OSWINDOWS}

uses
  {$I mormot.uses.inc}
  sysutils,
  mormot.core.base,
  mormot.core.os,
  mormot.core.text,
  mormot.core.datetime,
  mormot.core.threads,
  mormot.ai.telemetry;

type
  /// spins until told to stop
  TBusyThread = class(TThreadAbstract)
  protected
    procedure Execute; override;
  end;

var
  StopBusy: boolean;

procedure TBusyThread.Execute;
var
  x: cardinal;
begin
  x := 1;
  while not StopBusy do
    x := x * 1664525 + 1013904223;
  if x = 0 then
    StopBusy := true; // keeps the loop from being optimized away
end;

procedure Line(const aSample: TTelemetrySample);
var
  i: integer;
  s: RawUtf8;
  g: ^TTelemetryGpu;
begin
  s := DateTimeToIso8601Text(NowUtc, 'T', true);
  if tvCpuBusy in aSample.Has then
    s := s + FormatUtf8(' cpu % pct', [Round(aSample.CpuBusyPercent * 10) / 10]);
  if tvCpuMhz in aSample.Has then
    s := s + FormatUtf8(' % of % MHz (% of % cpus)', [aSample.CpuMhz,
      aSample.CpuMaxMhz, aSample.CpuClockCpus, aSample.CpuCount]);
  if tvCpuTemp in aSample.Has then
    s := s + FormatUtf8(' % C', [aSample.CpuTempC]);
  for i := 0 to high(aSample.Gpus) do
  begin
    // only the values read: a failed call is no measured zero
    g := @aSample.Gpus[i];
    s := s + FormatUtf8(' | gpu %', [g^.Index]);
    if tvGpuPower in g^.Has then
      s := s + FormatUtf8(' % W', [Round(g^.PowerW * 100) / 100]);
    if tvGpuPowerLimit in g^.Has then
      s := s + FormatUtf8(' limit % W', [Round(g^.PowerLimitW)]);
    if tvGpuTemp in g^.Has then
      s := s + FormatUtf8(' % C', [g^.TempC]);
    if tvGpuBusy in g^.Has then
      s := s + FormatUtf8(' % pct', [g^.BusyPercent]);
    if tvGpuMhz in g^.Has then
      s := s + FormatUtf8(' % MHz', [g^.Mhz]);
    if tvGpuEnergy in g^.Has then
      s := s + FormatUtf8(' % mJ', [g^.EnergyMilliJoules]);
  end;
  if aSample.Missing <> '' then
    s := s + ' | missing: ' + aSample.Missing;
  ConsoleWrite(s);
end;

var
  t, second: TTelemetry;
  rec: TTelemetryRecorder;
  s: TTelemetrySample;
  seconds, i, busy, started, expected: integer;
  t0, t1: Int64;
  burners: array of TBusyThread;
  boards: TTelemetryGpuDynArray;
begin
  seconds := 10;
  if ParamCount >= 1 then
    seconds := StrToIntDef(ParamStr(1), 10);
  busy := 0;
  if ParamCount >= 2 then
    busy := StrToIntDef(ParamStr(2), 0);
  ConsoleWrite('records: TNvmlPciInfo % bytes, TNvmlUtilization % bytes, ' +
    'pointer % bytes', [SizeOf(TNvmlPciInfo), SizeOf(TNvmlUtilization),
    SizeOf(pointer)]);
  t := TTelemetry.Create;
  try
    if t.Capability <> '' then
      ConsoleWrite('capability: %', [t.Capability]);
    boards := t.Gpus;
    for i := 0 to high(boards) do
      ConsoleWrite('board %: % uuid % pci %', [boards[i].Index, boards[i].Name,
        boards[i].Uuid, boards[i].PciBusId]);
    // a second reader beside the first one, freed first
    second := TTelemetry.Create([tvGpuPower]);
    try
      second.Sample(s);
      ConsoleWrite('second reader: % boards, missing "%"', [length(s.Gpus), s.Missing]);
    finally
      second.Free;
    end;
    QueryPerformanceMicroSeconds(t0);
    t.Sample(s);
    QueryPerformanceMicroSeconds(t1);
    ConsoleWrite('first reader after the second one closed: % boards, ' +
      'sample in % us, missing "%"', [length(s.Gpus), t1 - t0, s.Missing]);
    rec := TTelemetryRecorder.Create(t, false);
    try
      if rec.CalibrateEnergy(1500) then
        ConsoleWrite('energy counter: largest step % us (of the boards measured)',
          [rec.EnergyStepUs])
      else
        ConsoleWrite('energy counter: no step measured');
    finally
      rec.Free;
    end;
    if busy > 0 then
    begin
      expected := busy * 100 div integer(CpuThreads);
      if expected > 100 then
        expected := 100; // more threads than cpus: all of them busy
      ConsoleWrite('% busy threads of % logical cpus: % pct expected beside ' +
        'the rest of the machine', [busy, CpuThreads, expected]);
      SetLength(burners, busy);
    end;
    started := 0; // created threads: the finally stops and joins exactly these
    try
      while started < busy do
      begin
        burners[started] := TBusyThread.Create(false); // running at once
        inc(started);
      end;
      if busy > 0 then
        SleepHiRes(500);
      t.Sample(s); // a baseline for the CPU share of the first second
      for i := 1 to seconds do
      begin
        SleepHiRes(1000);
        t.Sample(s);
        Line(s);
      end;
    finally
      StopBusy := true;
      for i := 0 to started - 1 do
      begin
        burners[i].WaitFor;
        burners[i].Free;
      end;
    end;
  finally
    t.Free;
  end;
end.
