/// LandrixAI - tests of the telemetry (mormot.ai.telemetry)
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - the arithmetic on injected counters and samples, the sysfs readers on a
//   fake tree, NVML through a fake function table (failures, recovery, two
//   readers), the recorder with a sample in flight at the end of a phase;
//   one live sample of this machine (NVML required with LAI_REQUIRE_NVML=1)
unit test.telemetry;

interface

{$I mormot.defines.inc}

uses
  sysutils,
  mormot.core.base,
  mormot.core.os,
  mormot.core.text,
  mormot.core.test,
  mormot.ai.telemetry;

type
  /// tests of mormot.ai.telemetry
  TTestTelemetry = class(TSynTestCase)
  protected
    procedure WriteSys(const aRoot, aPath: TFileName; const aText: RawUtf8);
  published
    /// CpuBusyOf and ParseProcStatCpu on injected counters
    procedure CpuBusy;
    /// ParsePciBusId, SamePciBusId, FindGpuByPci
    procedure PciAddress;
    /// ReadCpuClockIn on a fake tree
    procedure CpuClockTree;
    /// a reader on scripted CPU counters: a failed read, an inconsistent one
    procedure ReaderCpu;
    /// a reader on a fake NVML: identity, a failing then recovering value, a
    // missing export, a failed init, two readers
    procedure ReaderNvml;
    /// TTelemetryStats and TokensPerJoule on injected samples
    procedure PhaseStats;
    /// TTelemetryRecorder: phases with a sample in flight at their end
    procedure Recorder;
    /// a live sample of this machine
    procedure LiveSample;
  end;


implementation

{ fake NVML: two boards; board 1 fails its temperature on the first read }

var
  FakeInits, FakeShutdowns, FakeTempReads: integer;
  FakeInitResult: integer;
  FakeEnergy: QWord;
  FakeMoving: boolean; // board 0 counts up at every read, board 1 stands
  FakeGroups: integer = 1; // the processor groups TScriptedTelemetry reports
  FakeScript: array of Int64; // else board 0 reads these (-1 = an error)
  FakeScriptPos: integer;
  FakeScriptReads: integer; // the script entries read, at most all of them
  FakeBoards: cardinal = 2; // the boards FakeCount reports

function FakeInit: integer; cdecl;
begin
  inc(FakeInits);
  result := FakeInitResult;
end;

function FakeShutdown: integer; cdecl;
begin
  inc(FakeShutdowns);
  result := 0;
end;

function FakeCount(var aCount: cardinal): integer; cdecl;
begin
  aCount := FakeBoards;
  result := 0;
end;

function FakeHandle(aIndex: cardinal; var aDevice: pointer): integer; cdecl;
begin
  aDevice := pointer(PtrUInt(aIndex + 1));
  result := 0;
end;

function FakeName(aDevice: pointer; aName: PAnsiChar; aLength: cardinal): integer; cdecl;
var
  s: AnsiString;
begin
  s := AnsiString('Fake ' + IntToStr(PtrUInt(aDevice)));
  MoveFast(pointer(s)^, aName^, length(s) + 1);
  result := 0;
end;

function FakePci(aDevice: pointer; var aInfo: TNvmlPciInfo): integer; cdecl;
var
  s: AnsiString;
begin
  FillCharFast(aInfo, SizeOf(aInfo), 0);
  s := AnsiString('00000000:0' + IntToStr(PtrUInt(aDevice)) + ':00.0');
  MoveFast(pointer(s)^, aInfo.busId[0], length(s));
  result := 0;
end;

function FakePower(aDevice: pointer; var aMilliWatts: cardinal): integer; cdecl;
begin
  aMilliWatts := 100000 * PtrUInt(aDevice);
  result := 0;
end;

function FakeTemp(aDevice: pointer; aSensor: integer; var aCelsius: cardinal): integer; cdecl;
begin
  inc(FakeTempReads);
  if (PtrUInt(aDevice) = 2) and (FakeTempReads <= 2) then
  begin
    result := 3; // the first read of board 1 fails
    exit;
  end;
  aCelsius := 40 + PtrUInt(aDevice);
  result := 0;
end;

function FakeEnergyRead(aDevice: pointer; var aMilliJoules: QWord): integer; cdecl;
begin
  if (FakeScript <> nil) and (PtrUInt(aDevice) = 1) then
  begin
    // the last value of the script repeats
    aMilliJoules := FakeScript[FakeScriptPos];
    if FakeScriptReads < length(FakeScript) then
      inc(FakeScriptReads);
    if FakeScriptPos < high(FakeScript) then
      inc(FakeScriptPos);
    result := 0;
    if Int64(aMilliJoules) < 0 then
      result := 999;
    exit;
  end;
  if FakeMoving and (PtrUInt(aDevice) = 1) then
    inc(FakeEnergy, 7);
  aMilliJoules := FakeEnergy;
  if FakeMoving and (PtrUInt(aDevice) = 2) then
    aMilliJoules := 5000;
  result := 0;
end;

function FakeApi(aWithEnergy: boolean): TNvmlApi;
begin
  FillCharFast(result, SizeOf(result), 0);
  result.Init := FakeInit;
  result.Shutdown := FakeShutdown;
  result.GetCount := FakeCount;
  result.GetHandle := FakeHandle;
  result.GetName := FakeName;
  result.GetPciInfo := FakePci;
  result.GetPower := FakePower;
  result.GetTemperature := FakeTemp;
  if aWithEnergy then
    result.GetEnergy := FakeEnergyRead;
end;


{ scripted CPU counters }

type
  TScriptedTelemetry = class(TTelemetry)
  protected
    function ReadCpuTimes(out aTimes: TCpuTimes): boolean; override;
    function ProcessorGroupCount: integer; override;
  public
    Script: array of TCpuTimes; // Idle < 0: a failed read
    Step: integer;
    Calls: integer; // every read, the constructor's too
  end;

function TScriptedTelemetry.ProcessorGroupCount: integer;
begin
  result := FakeGroups; // not the machine's: the script runs everywhere
end;

function TScriptedTelemetry.ReadCpuTimes(out aTimes: TCpuTimes): boolean;
begin
  inc(Calls);
  if Script = nil then
  begin
    FillCharFast(aTimes, SizeOf(aTimes), 0); // the constructor's read
    result := false;
    exit;
  end;
  if Step > high(Script) then
    aTimes := Script[high(Script)]
  else
    aTimes := Script[Step];
  inc(Step);
  result := aTimes.Idle >= 0;
end;

function Times(aIdle, aKernel, aUser: Int64): TCpuTimes;
begin
  result.Idle := aIdle;
  result.Kernel := aKernel;
  result.User := aUser;
end;


{ a reader for the recorder: numbered samples, one of them slow }

type
  TSlowTelemetry = class(TTelemetry)
  public
    Count: integer;
    SlowAt: integer; // this sample signals Entered, then takes SlowMs
    SlowMs: integer;
    RaiseAt: integer; // this sample raises
    LastAtUs: Int64; // the stamps rise strictly, also within one microsecond
    WithGpu: boolean; // one board whose energy counter rises 1 J a sample
    Entered: TSynEvent;
    procedure Sample(out aSample: TTelemetrySample); override;
  end;

  /// the fake NVML reader, with another UUID on board 0 when Swap is set,
  // another board number when SwapIndex is set
  TSwapTelemetry = class(TTelemetry)
  public
    Swap, SwapIndex: boolean;
    procedure Sample(out aSample: TTelemetrySample); override;
  end;

procedure TSwapTelemetry.Sample(out aSample: TTelemetrySample);
begin
  inherited Sample(aSample);
  if Swap and (aSample.Gpus <> nil) then
    aSample.Gpus[0].Uuid := 'GPU-other';
  if SwapIndex and (aSample.Gpus <> nil) then
    aSample.Gpus[0].Index := 7;
end;

procedure TSlowTelemetry.Sample(out aSample: TTelemetrySample);
begin
  inc(Count);
  if Count = RaiseAt then
    raise ESynException.CreateUtf8('sample % failed', [Count]);
  if Count = SlowAt then
  begin
    Entered.SetEvent;
    SleepHiRes(SlowMs);
  end;
  Finalize(aSample);
  FillCharFast(aSample, SizeOf(aSample), 0);
  aSample.Has := [tvCpuTemp];
  aSample.CpuTempC := Count; // the order of the samples
  if Count = SlowAt then
    aSample.CpuTempC := 1000; // the slow one, to find in the phase
  QueryPerformanceMicroSeconds(aSample.AtUs);
  if aSample.AtUs <= LastAtUs then
    aSample.AtUs := LastAtUs + 1;
  LastAtUs := aSample.AtUs;
  if WithGpu then
  begin
    SetLength(aSample.Gpus, 1);
    aSample.Gpus[0].Name := 'b';
    aSample.Gpus[0].Has := [tvGpuEnergy];
    aSample.Gpus[0].EnergyMilliJoules := Count * 1000;
    aSample.Gpus[0].EnergyAtUs := aSample.AtUs;
  end;
end;


{ TTestTelemetry }

function Sys(const aPath: TFileName): TFileName;
var
  i: integer;
begin
  result := aPath;
  for i := 1 to length(result) do
    if result[i] = '/' then
      result[i] := PathDelim;
end;

procedure TTestTelemetry.WriteSys(const aRoot, aPath: TFileName;
  const aText: RawUtf8);
var
  f: TFileName;
begin
  f := aRoot + Sys(aPath);
  ForceDirectories(ExtractFilePath(f));
  FileFromString(aText + #10, f);
end;

procedure TTestTelemetry.CpuBusy;
var
  b: double;
  t: TCpuTimes;
begin
  // kernel includes idle: 90 of which 80 idle, 10 user -> 20 % busy
  Check(CpuBusyOf(Times(0, 0, 0), Times(80, 90, 10), b), 'consistent');
  CheckSame(b, 20, 1e-9, 'busy 20 %');
  Check(CpuBusyOf(Times(0, 0, 0), Times(0, 50, 50), b), 'all busy');
  CheckSame(b, 100, 1e-9, 'busy 100 %');
  // counters in any unit: no 64-bit overflow in the sum or the scaling
  Check(CpuBusyOf(Times(0, 0, 0), Times(0, 0, Int64(1) shl 57), b), 'large user');
  CheckSame(b, 100, 1e-9, 'large user: 100 %');
  Check(CpuBusyOf(Times(0, 0, 0), Times(Int64(1) shl 61, Int64(1) shl 62,
    Int64(1) shl 62), b), 'sum above 63 bits');
  CheckSame(b, 75, 1e-9, 'sum above 63 bits: 75 %');
  // one busy tick beside a huge idle time: not rounded away
  Check(CpuBusyOf(Times(0, 0, 0), Times(Int64(1) shl 57, Int64(1) shl 57, 1), b),
    'one busy tick');
  Check(b > 0, 'one busy tick: above 0');
  Check(not CpuBusyOf(Times(4, 0, 0), Times(0, 10, 10), b), 'idle went back');
  Check(not CpuBusyOf(Times(0, 0, 0), Times(20, 10, 10), b), 'idle above kernel');
  Check(not CpuBusyOf(Times(5, 5, 5), Times(5, 5, 5), b), 'no time passed');
  Check(not CpuBusyOf(Times(0, 10, 10), Times(0, 10, 5), b), 'user went back');
  // /proc/stat: user nice system idle iowait irq softirq steal guest guest_nice
  Check(ParseProcStatCpu('cpu  40 0 0 40 0 0 20 0 0 0', t), 'proc stat line');
  Check(CpuBusyOf(Times(0, 0, 0), t, b), 'proc stat busy');
  CheckSame(b, 60, 1e-9, '40 user, 40 idle, 20 softirq: 60 %');
  Check(ParseProcStatCpu('cpu  10 5 7 100 3 1 2 4 9 9', t), 'all columns');
  CheckEqual(t.Idle, 103, 'idle + iowait');
  CheckEqual(t.User, 15, 'user + nice');
  CheckEqual(t.Kernel, 7 + 1 + 2 + 4 + 103, 'system irq softirq steal + idle');
  Check(ParseProcStatCpu('cpu 1 2 3 4', t), 'four columns');
  Check(not ParseProcStatCpu('cpu 1 2 3', t), 'three columns');
  Check(not ParseProcStatCpu('cpu 1 2 3 4 5 6 7 8 bad 0', t), 'a guest column no counter');
  Check(not ParseProcStatCpu('cpu 1 2 3 4 5 6 7 8 9 5x', t), 'a guest counter with a tail');
  Check(not ParseProcStatCpu('cpu 1 2 3 4 5 6 7 8 9 99999999999999999999', t),
    'a guest counter beyond Int64');
  Check(ParseProcStatCpu('cpu 1 2 3 4 5 6 7 8 9 10', t), 'guest columns');
  CheckEqual(t.User, 3, 'guest columns not summed');
  Check(not ParseProcStatCpu('cpu 10 0 0 90 bad 7 3 0', t), 'a column no counter');
  Check(not ParseProcStatCpu('cpu 10 0 0 90 5x 7 3 0', t), 'a counter with a tail');
  Check(not ParseProcStatCpu('cpu 10 0 0 90' + #0 + ' 5 7 3 0', t), 'an embedded zero');
  Check(not ParseProcStatCpu('cpu 10 0 0 90 5 7 3 0' + #0 + ' 0 0', t),
    'an embedded zero after all counters');
  Check(not ParseProcStatCpu('cpu 9223372036854775807 1 0 0', t), 'a sum beyond Int64');
  Check(not ParseProcStatCpu('cpu 9223372036854775808 0 0 0', t), 'a counter beyond Int64');
  Check(ParseProcStatCpu('cpu 9223372036854775807 0 0 0', t), 'the largest counter');
  CheckEqual(t.User, High(Int64), 'the largest counter: kept');
  Check(ParseProcStatCpu('cpu 1 2 3 4  ', t), 'four columns, trailing blanks');
  Check(not ParseProcStatCpu('cpu0 1 2 3 4', t), 'a single cpu line');
  Check(not ParseProcStatCpu('', t), 'nothing');
end;

procedure TTestTelemetry.PciAddress;
var
  a: TPciAddress;
  gpus: TTelemetryGpuDynArray;
  why: RawUtf8;
begin
  Check(ParsePciBusId('00000000:01:00.0', a), 'nvml form');
  Check((a.Domain = 0) and (a.Bus = 1) and (a.Device = 0) and (a.Func = 0), 'fields');
  Check(SamePciBusId('00000000:0A:00.0', '0000:0a:00.0'), 'width and case');
  Check(not SamePciBusId('00010000:0a:00.0', '0000:0a:00.0'), 'domain counts');
  Check(not SamePciBusId('0000:0a:00.1', '0000:0a:00.0'), 'function counts');
  Check(not ParsePciBusId('01:00.0', a), 'no domain');
  Check(not ParsePciBusId('0000:01:00.0' + #0 + 'junk', a), 'an embedded zero');
  Check(not ParsePciBusId('0000:01:00', a), 'no function');
  Check(not ParsePciBusId('0000:01:20.0', a), 'device above 1f');
  Check(not ParsePciBusId('0000:01:00.8', a), 'function above 7');
  Check(not ParsePciBusId('000000000:01:00.0', a), 'domain of 9 digits');
  Check(not ParsePciBusId('0000:01:00.0 ', a), 'trailing text');
  SetLength(gpus, 3);
  gpus[0].PciBusId := '00000000:01:00.0';
  gpus[1].PciBusId := '00000000:02:00.0';
  gpus[2].PciBusId := '';
  CheckEqual(FindGpuByPci(gpus, '0000:02:00.0', why), 1, 'one match');
  CheckEqual(FindGpuByPci(gpus, '0000:03:00.0', why), -1, 'no match');
  Check(why <> '', 'no match: why');
  gpus[2].PciBusId := '0000:02:00.0';
  CheckEqual(FindGpuByPci(gpus, '0000:02:00.0', why), -1, 'two matches');
  Check(PosEx('2 boards', why) > 0, 'two matches: why');
  CheckEqual(FindGpuByPci(gpus, 'garbage', why), -1, 'unparsable');
end;

procedure TTestTelemetry.CpuClockTree;
var
  root: TFileName;
  mhz, mx, covered, count: integer;
  {$ifdef OSLINUX}
  none: TNvmlApi;
  r: TTelemetry;
  st: TTelemetryStats;
  smp: TTelemetrySample;
  {$endif OSLINUX}
begin
  root := TemporaryFileName + '.sys' + PathDelim;
  try
    Check(not ReadCpuClockIn(root, mhz, mx, covered, count), 'empty tree');
    CheckEqual(count, 0, 'no cpu');
    CheckEqual(CpuClockNote(covered, count), 'cpu clock: no cpufreq files',
      'empty tree: the note');
    // a cpu with its current frequency only: seen, not read, and said so
    WriteSys(root, 'devices/system/cpu/cpu2/cpufreq/scaling_cur_freq', '9000000');
    Check(not ReadCpuClockIn(root, mhz, mx, covered, count), 'no max: no clock');
    CheckEqual(count, 1, 'no max: the cpu seen');
    CheckEqual(CpuClockNote(covered, count),
      'cpu clock: none of 1 cpus gave a current and maximum frequency',
      'no max: the note');
    {$ifdef OSLINUX}
    FillCharFast(none, SizeOf(none), 0);
    r := TTelemetry.CreateWith([tvCpuMhz], none, root);
    try
      r.Sample(smp);
      Check(not (tvCpuMhz in smp.Has), 'no max: no clock in the sample');
      Check(PosEx('none of 1 cpus gave', smp.Missing) > 0,
        'no max: the note in the sample');
    finally
      r.Free;
    end;
    {$endif OSLINUX}
    // kHz to MHz rounded: 499 kHz is 0 MHz, 500 kHz 1 MHz - still a reading
    WriteSys(root, 'devices/system/cpu/cpu0/cpufreq/scaling_cur_freq', '499');
    WriteSys(root, 'devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq', '4000000');
    Check(ReadCpuClockIn(root, mhz, mx, covered, count), '499 kHz: read');
    CheckEqual(mhz, 0, '499 kHz: 0 MHz');
    CheckEqual(mx, 4000, '499 kHz: max');
    WriteSys(root, 'devices/system/cpu/cpu0/cpufreq/scaling_cur_freq', '500');
    Check(ReadCpuClockIn(root, mhz, mx, covered, count), '500 kHz: read');
    CheckEqual(mhz, 1, '500 kHz: 1 MHz');
    WriteSys(root, 'devices/system/cpu/cpu0/cpufreq/scaling_cur_freq', '2000000');
    WriteSys(root, 'devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq', '4000000');
    WriteSys(root, 'devices/system/cpu/cpu1/cpufreq/scaling_cur_freq', '3000000');
    WriteSys(root, 'devices/system/cpu/cpu1/cpufreq/cpuinfo_max_freq', '4000000');
    // the cpu without its max (above): not counted; cpufreq and cpuidle: no
    // cpus
    WriteSys(root, 'devices/system/cpu/cpufreq/boost', '1');
    WriteSys(root, 'devices/system/cpu/cpuidle/current_driver', 'none');
    Check(ReadCpuClockIn(root, mhz, mx, covered, count), 'two cpus with clocks');
    CheckEqual(mhz, 2500, 'mean current');
    CheckEqual(mx, 4000, 'mean max');
    CheckEqual(covered, 2, 'covered');
    CheckEqual(count, 3, 'cpus seen');
    CheckEqual(CpuClockNote(covered, count), 'cpu clock: 2 of 3 cpus', 'the note');
    CheckEqual(CpuClockNote(3, 3), '', 'all cpus: no note');
    // a value with a tail is no reading: that cpu not covered
    WriteSys(root, 'devices/system/cpu/cpu1/cpufreq/scaling_cur_freq', '2500000junk');
    Check(ReadCpuClockIn(root, mhz, mx, covered, count), 'one cpu left');
    CheckEqual(covered, 1, 'the tail: not covered');
    CheckEqual(mhz, 2000, 'cpu0 only');
    // an implausible clock: that cpu not covered either
    WriteSys(root, 'devices/system/cpu/cpu1/cpufreq/scaling_cur_freq', '9223372036854775');
    Check(ReadCpuClockIn(root, mhz, mx, covered, count), 'one cpu left again');
    CheckEqual(covered, 1, 'oversized: not covered');
    CheckEqual(mhz, 2000, 'cpu0 only again');
    WriteSys(root, 'devices/system/cpu/cpu1/cpufreq/scaling_cur_freq', '3000000');
    {$ifdef OSLINUX}
    // a reader on the tree: the note reaches the sample and the phase text
    FillCharFast(none, SizeOf(none), 0);
    r := TTelemetry.CreateWith([tvCpuMhz], none, root);
    st := TTelemetryStats.Create;
    try
      r.Sample(smp);
      Check(PosEx('cpu clock: 2 of 3 cpus', smp.Missing) > 0, 'in the sample');
      st.Add(smp);
      Check(PosEx('cpu clock: 2 of 3 cpus',
        TelemetryPhaseText(st.Phase, -1, 0)) > 0, 'in the phase text');
    finally
      st.Free;
      r.Free;
    end;
    {$endif OSLINUX}
  finally
    DirectoryDeleteAll(root);
  end;
end;

procedure TTestTelemetry.ReaderCpu;
var
  r: TScriptedTelemetry;
  s: TTelemetrySample;
  base: Int64;
  none: TNvmlApi;
  rec: TTelemetryRecorder;
  ph: TTelemetryPhase;
begin
  FillCharFast(none, SizeOf(none), 0);
  // more than one processor group: no CPU busy, the capability says why
  FakeGroups := 2;
  try
    r := TScriptedTelemetry.CreateWith([tvCpuBusy], none, '');
  finally
    FakeGroups := 1;
  end;
  try
    CheckEqual(r.Calls, 0, 'two groups: no baseline read');
    SetLength(r.Script, 2);
    r.Script[0] := Times(0, 0, 0);
    r.Script[1] := Times(80, 90, 10);
    r.Sample(s);
    r.Sample(s);
    Check(not (tvCpuBusy in s.Has), 'two groups: no busy value');
    CheckEqual(r.Calls, 0, 'two groups: the counters not read');
    Check(PosEx('cpu busy: not decided for 2 processor groups', r.Capability) > 0,
      'two groups: named');
    Check(PosEx('not decided for 2 processor groups', s.Missing) > 0,
      'two groups: in the sample');
  finally
    r.Free;
  end;
  r := TScriptedTelemetry.CreateWith([tvCpuBusy], none, '');
  try
    // the constructor read before the script was set: no baseline
    SetLength(r.Script, 8);
    r.Script[0] := Times(0, 0, 0);
    r.Script[1] := Times(80, 90, 10);     // 20 %
    r.Script[2] := Times(-1, 0, 0);       // failed read
    r.Script[3] := Times(100, 120, 20);   // new baseline after the failure
    r.Script[4] := Times(90, 130, 30);    // idle went back: rebased
    r.Script[5] := Times(110, 150, 50);   // 20 of 40 idle: 50 %
    r.Script[6] := Times(110, 150, 50);   // no tick: the baseline stays
    r.Script[7] := Times(130, 190, 70);   // since [5]: 20 of 60 idle
    r.Sample(s);
    Check(not (tvCpuBusy in s.Has), 'first: no baseline');
    Check(PosEx('cpu busy', s.Missing) > 0, 'first: missing says why');
    r.Sample(s);
    Check(tvCpuBusy in s.Has, 'second: busy');
    CheckSame(s.CpuBusyPercent, 20, 1e-9, 'second: 20 %');
    Check(s.CpuIntervalUs >= 0, 'interval');
    r.Sample(s);
    Check(not (tvCpuBusy in s.Has), 'failed read');
    r.Sample(s);
    Check(not (tvCpuBusy in s.Has), 'after a failure: a baseline only');
    r.Sample(s);
    Check(not (tvCpuBusy in s.Has), 'inconsistent: rebased');
    Check(PosEx('inconsistent', s.Missing) > 0, 'inconsistent: why');
    r.Sample(s);
    Check(tvCpuBusy in s.Has, 'after the rebase');
    CheckSame(s.CpuBusyPercent, 50, 1e-9, 'after the rebase: 50 %');
    base := s.CpuAtUs; // the baseline [5]
    Check(base > 0, 'the counters read: their time');
    SleepHiRes(2);
    r.Sample(s);
    Check(not (tvCpuBusy in s.Has), 'no tick: no value');
    Check(PosEx('no counter tick', s.Missing) > 0, 'no tick: why');
    Check(PosEx('inconsistent', s.Missing) = 0, 'no tick: not inconsistent');
    r.Sample(s);
    Check(tvCpuBusy in s.Has, 'after no tick');
    CheckSame(s.CpuBusyPercent, 66.6666666667, 1e-6, 'measured from the kept baseline');
    CheckEqual(s.CpuIntervalUs, s.CpuAtUs - base, 'the interval from the kept baseline too');
    Check(s.Gpus = nil, 'no boards asked for');
  finally
    r.Free;
  end;
  // a phase whose opening sample took a while (idle, [0] to [1]) before a
  // fully busy span ([1] to [2]): the baseline is taken after the opening
  // sample's other reads - 100 %, not the 10 % of the whole time; the
  // recorder's own samples come only after its interval (a minute)
  r := TScriptedTelemetry.CreateWith([tvCpuBusy], none, '');
  rec := TTelemetryRecorder.Create(r, true, 60000);
  try
    SetLength(r.Script, 3);
    r.Script[0] := Times(0, 0, 0);
    r.Script[1] := Times(90, 90, 0);    // 90 idle: the opening sample's reads
    r.Script[2] := Times(90, 100, 0);   // 10 busy: the phase
    rec.BeginPhase;
    CheckEqual(r.Step, 2, 'the opening: a sample and the late baseline');
    ph := rec.EndPhase;
    CheckEqual(ph.CpuBusy.Count, 1, 'one busy value');
    // the value itself (the mean weighs by time, which may be zero here)
    CheckSame(ph.CpuBusy.Peak, 100, 1e-9, 'the phase alone: 100 %');
    // the late read fails: no baseline from before the reads - the end
    // sample takes one, the phase has no busy value
    SetLength(r.Script, 3);
    r.Script[0] := Times(200, 200, 0);
    r.Script[1] := Times(-1, 0, 0);
    r.Script[2] := Times(290, 300, 0);
    r.Step := 0;
    rec.BeginPhase;
    ph := rec.EndPhase;
    CheckEqual(ph.CpuBusy.Count, 0, 'late read failed: no busy value');
    // the opening read fails, the late one works: it is the baseline (the
    // end sample measures from it)
    r.Script[0] := Times(-1, 0, 0);
    r.Script[1] := Times(390, 390, 0);
    r.Script[2] := Times(390, 400, 0);
    r.Step := 0;
    rec.BeginPhase;
    ph := rec.EndPhase;
    CheckEqual(ph.CpuBusy.Count, 1, 'late read only: a busy value');
    CheckSame(ph.CpuBusy.Peak, 100, 1e-9, 'late read only: 100 %');
  finally
    rec.Free;
  end;
end;

procedure TTestTelemetry.ReaderNvml;
var
  a, b: TTelemetry;
  s: TTelemetrySample;
  api: TNvmlApi;
begin
  // a table given in part: not started, no call through nil, named
  FakeInits := 0;
  FakeShutdowns := 0;
  FakeInitResult := 0;
  api := FakeApi(true);
  api.GetCount := nil;
  a := TTelemetry.CreateWith([tvGpuEnergy], api, '');
  try
    CheckEqual(FakeInits, 0, 'part of a table: not started');
    Check(PosEx('nvml: an entry point to start it is missing', a.Capability) > 0,
      'part of a table: named');
    a.Sample(s);
    CheckEqual(length(s.Gpus), 0, 'part of a table: no board');
  finally
    a.Free;
  end;
  CheckEqual(FakeShutdowns, 0, 'part of a table: no shutdown');
  // an optional entry only: also a table in part, not an empty one
  FillCharFast(api, SizeOf(api), 0);
  api.GetTemperature := FakeTemp;
  a := TTelemetry.CreateWith([tvGpuTemp], api, '');
  try
    Check(PosEx('nvml: an entry point to start it is missing', a.Capability) > 0,
      'an optional entry only: named');
    Check(PosEx('no library given', a.Capability) = 0, 'an optional entry only: given');
  finally
    a.Free;
  end;
  FakeInits := 0;
  FakeShutdowns := 0;
  FakeTempReads := 0;
  FakeInitResult := 0;
  FakeEnergy := 5000;
  a := TTelemetry.CreateWith([tvGpuPower, tvGpuTemp, tvGpuEnergy, tvGpuBusy],
    FakeApi(false), '');
  try
    CheckEqual(length(a.Gpus), 2, 'two boards');
    CheckEqual(a.Gpus[1].Name, 'Fake 2', 'name');
    CheckEqual(a.Gpus[1].PciBusId, '00000000:02:00.0', 'pci');
    a.Sample(s);
    CheckEqual(length(s.Gpus), 2, 'sample: two boards');
    Check(tvGpuPower in s.Gpus[0].Has, 'power');
    CheckSame(s.Gpus[1].PowerW, 200, 1e-9, 'power in W');
    Check(tvGpuTemp in s.Gpus[0].Has, 'board 0 temperature');
    Check(not (tvGpuTemp in s.Gpus[1].Has), 'board 1 temperature failed');
    Check(PosEx('gpu 1: temperature error 3', s.Missing) > 0, 'failure named');
    Check(not (tvGpuEnergy in s.Gpus[0].Has), 'no energy export');
    Check(PosEx('no energy in this nvml', s.Missing) > 0, 'missing export named');
    Check(PosEx('no utilization in this nvml', s.Missing) > 0, 'utilization named');
    a.Sample(s);
    Check(tvGpuTemp in s.Gpus[1].Has, 'board 1 temperature recovered');
    CheckEqual(s.Gpus[1].TempC, 42, 'temperature');
    Check(PosEx('temperature error', s.Missing) = 0, 'recovered: not missing');
    // a second reader while the first one is open, the first one freed first
    b := TTelemetry.CreateWith([tvGpuEnergy], FakeApi(true), '');
    try
      CheckEqual(FakeInits, 2, 'two inits');
      FreeAndNil(a);
      CheckEqual(FakeShutdowns, 1, 'one shutdown per reader');
      b.Sample(s);
      Check(tvGpuEnergy in s.Gpus[0].Has, 'second reader still reads');
      CheckEqual(s.Gpus[0].EnergyMilliJoules, 5000, 'energy');
      Check(not (tvGpuPower in s.Gpus[0].Has), 'only what was asked');
      Check(PosEx('power', s.Missing) = 0, 'unrequested values not missing');
    finally
      b.Free;
    end;
    CheckEqual(FakeShutdowns, 2, 'both shut down');
  finally
    a.Free;
  end;
  // a failing init: no boards, no shutdown, the reason kept
  FakeInitResult := 9;
  a := TTelemetry.CreateWith([tvGpuPower], FakeApi(false), '');
  try
    CheckEqual(length(a.Gpus), 0, 'failed init: no boards');
    Check(PosEx('init error 9', a.Capability) > 0, 'failed init named');
    a.Sample(s);
    Check(PosEx('init error 9', s.Missing) > 0, 'in every sample');
  finally
    a.Free;
  end;
  CheckEqual(FakeShutdowns, 2, 'no shutdown after a failed init');
  FakeInitResult := 0;
end;

function GpuSample(aAtMs: Int64; aPowerW: double; aEnergy: Int64;
  aWithEnergy: boolean = true; aBusy: double = -1): TTelemetrySample;
begin
  Finalize(result); // the result may be the caller's populated variable
  FillCharFast(result, SizeOf(result), 0);
  result.AtUs := aAtMs * 1000;
  result.CpuAtUs := result.AtUs; // the counters read with the sample
  SetLength(result.Gpus, 1);
  result.Gpus[0].Name := 'b';
  result.Gpus[0].PciBusId := '0000:01:00.0';
  result.Gpus[0].Has := [tvGpuPower];
  result.Gpus[0].PowerW := aPowerW;
  if aWithEnergy then
  begin
    include(result.Gpus[0].Has, tvGpuEnergy);
    result.Gpus[0].EnergyMilliJoules := aEnergy;
    result.Gpus[0].EnergyAtUs := result.AtUs;
  end;
  if aBusy >= 0 then
  begin
    include(result.Has, tvCpuBusy);
    result.CpuBusyPercent := aBusy;
  end;
end;

procedure TTestTelemetry.PhaseStats;
var
  st: TTelemetryStats;
  p: TTelemetryPhase;
  s: TTelemetrySample;
  tpj: double;
  why: RawUtf8;
begin
  st := TTelemetryStats.Create;
  try
    // CPU busy weighted by the interval it covers: 1 s at 100 %, 9 s at 0 %
    st.Reset;
    st.Add(GpuSample(0, 0, 0));
    s := GpuSample(1000, 0, 0, true, 100);
    s.CpuIntervalUs := 1000000;
    st.Add(s);
    s := GpuSample(10000, 0, 0, true, 0);
    s.CpuIntervalUs := 9000000;
    st.Add(s);
    CheckSame(StatMean(st.Phase.CpuBusy), 10, 1e-9, 'busy weighted: 10 %');
    CheckSame(st.Phase.CpuBusy.Peak, 100, 1e-9, 'busy peak');
    // the opening sample's busy share lies before the phase: 9 s at 100 %,
    // then 1 s at 0 % within the phase
    st.Reset;
    s := GpuSample(0, 0, 0, true, 100);
    s.CpuIntervalUs := 9000000;
    st.Add(s);
    s := GpuSample(1000, 0, 0, true, 0);
    s.CpuIntervalUs := 1000000;
    st.Add(s);
    CheckSame(StatMean(st.Phase.CpuBusy), 0, 1e-9, 'opening busy: not in the mean');
    CheckSame(st.Phase.CpuBusy.Peak, 0, 1e-9, 'opening busy: not the peak');
    CheckEqual(st.Phase.CpuBusy.Count, 1, 'opening busy: not counted');
    // an opening busy value over no time at all: not the peak either
    st.Reset;
    s := GpuSample(0, 0, 0, true, 100);
    st.Add(s);
    s := GpuSample(1000, 0, 0, true, 0);
    s.CpuIntervalUs := 1000000;
    st.Add(s);
    CheckSame(st.Phase.CpuBusy.Peak, 0, 1e-9, 'opening busy over 0 us: not the peak');
    // a phase opened on a sample without a tick: the next interval reaches
    // back to the reader's older baseline (0 ms) - not the phase's; the one
    // after it lies within the phase
    st.Reset;
    st.Add(GpuSample(8, 0, 0));
    s := GpuSample(10, 0, 0, true, 100);
    s.CpuIntervalUs := 10000;
    st.Add(s);
    s := GpuSample(12, 0, 0, true, 50);
    s.CpuIntervalUs := 2000;
    st.Add(s);
    CheckEqual(st.Phase.CpuBusy.Count, 1, 'older baseline: not counted');
    CheckSame(st.Phase.CpuBusy.Peak, 50, 1e-9, 'older baseline: not the peak');
    Check(PosEx('an interval began before the phase', st.Phase.Missing) > 0,
      'older baseline: named');
    // power held from its sample to the next: 100 W 1 s, 300 W 3 s
    st.Reset;
    st.Add(GpuSample(0, 100, 0));
    st.Add(GpuSample(1000, 300, 0));
    st.Add(GpuSample(4000, 500, 0));
    CheckSame(StatMean(st.Phase.Gpus[0].Power), 250, 1e-9, 'power mean');
    CheckSame(st.Phase.Gpus[0].Power.Peak, 500, 1e-9, 'power peak of the last sample');
    CheckEqual(st.Phase.Gpus[0].Power.Count, 3, 'three power readings');
    // a caller reusing its sample: the held reading is the one added
    st.Reset;
    s := GpuSample(0, 100, 0);
    st.Add(s);
    s.AtUs := 1000000;
    s.Gpus[0].PowerW := 300;
    st.Add(s);
    st.Add(GpuSample(2000, 0, 0));
    CheckSame(StatMean(st.Phase.Gpus[0].Power), 200, 1e-9, 'reused sample: 100 W, then 300 W');
    // reasons kept whole: 'error 9' is not part of 'error 999'
    st.Reset;
    s := GpuSample(0, 0, 0);
    s.Missing := 'gpu 0 temperature: error 999';
    st.Add(s);
    s.Missing := 'gpu 0 temperature: error 9';
    st.Add(s);
    Check(PosEx('error 999; gpu 0 temperature: error 9', st.Phase.Missing) > 0,
      'both reasons');
    // a reading at the end only: counted and its peak shown, no mean
    st.Reset;
    s := GpuSample(0, 0, 0);
    s.Gpus[0].Has := [];
    st.Add(s);
    s := GpuSample(1000, 0, 0);
    s.Gpus[0].Has := [tvGpuTemp];
    s.Gpus[0].TempC := 90;
    st.Add(s);
    CheckEqual(st.Phase.Gpus[0].Temp.Count, 1, 'end-only temperature counted');
    CheckSame(st.Phase.Gpus[0].Temp.Peak, 90, 1e-9, 'end-only temperature peak');
    Check(PosEx('temperature sampled peak 90.0 C', TelemetryPhaseText(st.Phase, -1, 0)) > 0,
      'end-only temperature in the text');
    // a mean-only value read at the end only: not in the text at all
    st.Reset;
    s := GpuSample(0, 0, 0);
    s.Gpus[0].Has := [];
    st.Add(s);
    s := GpuSample(1000, 0, 0);
    s.Gpus[0].Has := [tvGpuBusy];
    s.Gpus[0].BusyPercent := 50;
    st.Add(s);
    Check(PosEx('busy', TelemetryPhaseText(st.Phase, -1, 0)) = 0,
      'end-only busy: no bare label');
    // the slot taken by another board: nothing of the newcomer on the old one
    st.Reset;
    st.Add(GpuSample(0, 100, 0));
    s := GpuSample(1000, 300, 0);
    s.Gpus[0].PciBusId := '0000:02:00.0';
    st.Add(s);
    s := GpuSample(4000, 500, 0);
    s.Gpus[0].PciBusId := '0000:02:00.0';
    st.Add(s);
    Check(st.Phase.Gpus[0].Lost, 'replaced: lost');
    CheckSame(StatMean(st.Phase.Gpus[0].Power), 100, 1e-9, 'replaced: its own mean');
    CheckSame(st.Phase.Gpus[0].Power.Peak, 100, 1e-9, 'replaced: its own peak');
    CheckEqual(st.Phase.Gpus[0].Power.Count, 1, 'replaced: its own reading');
    // the same model at the same (unknown) address, another UUID: another board
    st.Reset;
    s := GpuSample(0, 100, 0);
    s.Gpus[0].PciBusId := '';
    s.Gpus[0].Uuid := 'GPU-a';
    st.Add(s);
    s.AtUs := 1000000;
    s.Gpus[0].Uuid := 'GPU-b';
    st.Add(s);
    Check(st.Phase.Gpus[0].Lost, 'another uuid: lost');
    // two boards of one model, no address, no UUID: the board number tells
    st.Reset;
    s := GpuSample(0, 100, 0);
    s.Gpus[0].PciBusId := '';
    st.Add(s);
    s.AtUs := 1000000;
    s.Gpus[0].Index := 1;
    st.Add(s);
    Check(st.Phase.Gpus[0].Lost, 'another board number: lost');
    // a sample that could not be taken: named, the counter not continuous
    st.Reset;
    st.Add(GpuSample(0, 0, 100));
    st.SampleFailed('sample x failed');
    st.Add(GpuSample(1000, 0, 140));
    Check(not st.Phase.Gpus[0].Energy.Continuous, 'failed sample: not continuous');
    CheckEqual(st.Phase.Missing, 'sample x failed', 'failed sample: named');
    // the opening sample failed: the boards that come later are not continuous
    st.Reset;
    st.SampleFailed('opening failed');
    st.Add(GpuSample(1, 0, 100));
    st.Add(GpuSample(1000, 0, 140));
    Check(not st.Phase.Gpus[0].Energy.Continuous, 'failed opening: not continuous');
    st.Reset;
    st.Add(GpuSample(1, 0, 100));
    Check(st.Phase.Gpus[0].Energy.Continuous, 'after a Reset: continuous again');
    // a counter reset in the middle: not continuous
    st.Reset;
    st.Add(GpuSample(0, 0, 100));
    st.Add(GpuSample(1000, 0, 10));
    st.Add(GpuSample(2000, 0, 140));
    p := st.Phase;
    p.Gpus[0].Energy.StepUs := 10;
    p.BenchStartUs := 0;
    p.BenchEndUs := 2000000;
    Check(not p.Gpus[0].Energy.Continuous, 'reset: not continuous');
    Check(not TokensPerJoule(p, 0, 50, tpj, why), 'reset: no tokens per joule');
    Check(PosEx('went back', why) > 0, 'reset: why');
    // after a reset the readings go on: the last one and its time, the
    // changes between successive readings (10 -> 20)
    st.Reset;
    st.Add(GpuSample(0, 0, 100));
    st.Add(GpuSample(1000, 0, 10));
    st.Add(GpuSample(2000, 0, 20));
    p := st.Phase;
    Check(p.Gpus[0].Energy.WentBack, 'reset: went back');
    CheckEqual(p.Gpus[0].Energy.LastMilliJoules, 20, 'reset: the last reading');
    CheckEqual(p.Gpus[0].Energy.LastAtUs, 2000000, 'reset: its time');
    CheckEqual(p.Gpus[0].Energy.Changes, 1, 'reset: 10 to 20 a change');
    Check(PosEx('board energy: energy counter went back',
      TelemetryPhaseText(p, -1, 0)) > 0, 'reset: named for a board without the model');
    // the opening energy read failed: the first good reading seeds the
    // counter, no change counted, not continuous
    st.Reset;
    st.Add(GpuSample(0, 0, 0, false));
    st.Add(GpuSample(1000, 0, 100));
    p := st.Phase;
    Check(not p.Gpus[0].Energy.Continuous, 'late first reading: not continuous');
    CheckEqual(p.Gpus[0].Energy.Changes, 0, 'late first reading: no change');
    CheckEqual(p.Gpus[0].Energy.FirstAtUs, 1000000, 'late first reading: its time');
    // a missing middle reading: not continuous
    st.Reset;
    st.Add(GpuSample(0, 0, 100));
    st.Add(GpuSample(1000, 0, 0, false));
    st.Add(GpuSample(2000, 0, 140));
    Check(not st.Phase.Gpus[0].Energy.Continuous, 'gap: not continuous');
    // a phase taken earlier keeps its boards as they were
    st.Reset;
    st.Add(GpuSample(0, 100, 0));
    p := st.Phase;
    st.Add(GpuSample(1000, 300, 0));
    CheckEqual(p.Gpus[0].Power.Count, 1, 'an earlier phase: its own boards');
    CheckEqual(st.Phase.Gpus[0].Power.Count, 2, 'the stats went on');
    // equal ends: no energy
    st.Reset;
    st.Add(GpuSample(0, 0, 100));
    st.Add(GpuSample(3000, 0, 100));
    p := st.Phase;
    p.Gpus[0].Energy.StepUs := 100000;
    p.BenchStartUs := 1;
    p.BenchEndUs := 3000000;
    Check(not TokensPerJoule(p, 0, 50, tpj, why), 'equal ends');
    Check(PosEx('did not change', why) > 0, 'equal ends: why');
    // 100,000 mJ over 50 tokens in 3 s, counter step 100 ms: 0.5 tokens/J
    st.Reset;
    st.Add(GpuSample(0, 0, 1000));
    st.Add(GpuSample(1000, 0, 40000));
    st.Add(GpuSample(3000, 0, 101000));
    p := st.Phase;
    p.Gpus[0].Energy.StepUs := 100000;
    p.BenchStartUs := 1;
    p.BenchEndUs := 2999990;
    Check(TokensPerJoule(p, 0, 50, tpj, why), 'tokens per joule');
    CheckEqual(why, '', 'tokens per joule: no reason');
    CheckSame(tpj, 0.5, 1e-9, '0.5 tokens per joule');
    Check(PosEx('board energy during the phase 100.0 J, 0.50 tokens per joule',
      TelemetryPhaseText(p, 0, 50)) > 0, 'text: energy and tokens per joule');
    // the same, but the end sample 100 ms after the phase
    p.BenchEndUs := 2900000;
    Check(not TokensPerJoule(p, 0, 50, tpj, why), 'delayed end sample');
    Check(PosEx('off the phase ends', why) > 0, 'delayed: why');
    // the counter read late although the sample stamp is in time (a slow
    // board read after it): the reading counts, not the stamp
    p.BenchEndUs := 2999990;
    p.Gpus[0].Energy.LastAtUs := 3100000;
    Check(not TokensPerJoule(p, 0, 50, tpj, why), 'counter read late');
    Check(PosEx('off the phase ends', why) > 0, 'late read: why');
    // the opening counter read took 150 ms (the thread descheduled inside
    // it, the stamp taken after it): the value may be from 150 ms before
    // the phase - more than 1 % of it
    st.Reset;
    s := GpuSample(0, 0, 1000);
    s.Gpus[0].EnergyReadUs := 150000;
    st.Add(s);
    st.Add(GpuSample(1000, 0, 40000));
    s := GpuSample(8000, 0, 101000);
    s.Gpus[0].EnergyReadUs := 20;
    st.Add(s);
    p := st.Phase;
    CheckEqual(p.Gpus[0].Energy.FirstReadUs, 150000, 'the opening read time kept');
    CheckEqual(p.Gpus[0].Energy.LastReadUs, 20, 'the closing read time kept');
    p.Gpus[0].Energy.StepUs := 100000;
    p.BenchStartUs := 1;
    p.BenchEndUs := 7999990;
    Check(not TokensPerJoule(p, 0, 50, tpj, why), 'a slow opening read');
    Check(PosEx('off the phase ends', why) > 0, 'slow opening read: why');
    // a quick one is fine
    p.Gpus[0].Energy.FirstReadUs := 30;
    Check(TokensPerJoule(p, 0, 50, tpj, why), 'a quick opening read');
    // a 42 ms prefill with warm-up power at both ends: too short
    st.Reset;
    st.Add(GpuSample(0, 300, 1000));
    st.Add(GpuSample(42, 300, 1500));
    p := st.Phase;
    p.Gpus[0].Energy.StepUs := 100000;
    p.BenchStartUs := 1;
    p.BenchEndUs := 42001; // the timed span: 42 ms
    Check(not TokensPerJoule(p, 0, 200, tpj, why), 'short phase');
    Check(PosEx('shorter than 20 counter steps', why) > 0, 'short: why');
    // ... and the text shows no energy for it: one counter step is no energy
    Check(PosEx('board energy during', TelemetryPhaseText(p, 0, 200)) = 0,
      'short: no energy in the text');
    Check(PosEx('board energy and tokens per joule: phase of 42000 us',
      TelemetryPhaseText(p, 0, 200)) > 0, 'short: the reason in the text');
    Check(PosEx('board energy: phase of 42000 us', TelemetryPhaseText(p, -1, 200)) > 0,
      'short, no model board: the reason in the text');
    // just below 20 steps of 100.1 ms: the numbers in the reason agree
    p.Gpus[0].Energy.StepUs := 100100;
    p.BenchStartUs := 1;
    p.BenchEndUs := 2001001;
    Check(not TokensPerJoule(p, 0, 200, tpj, why), 'just short');
    CheckEqual(why, 'phase of 2001000 us shorter than 20 counter steps of 100100 us',
      'just short: why');
    // without a measured step: none
    p.Gpus[0].Energy.StepUs := 0;
    Check(not TokensPerJoule(p, 0, 200, tpj, why), 'no step measured');
    // a board that changed its identity: lost
    st.Reset;
    st.Add(GpuSample(0, 0, 100));
    s := GpuSample(1000, 0, 200);
    s.Gpus[0].PciBusId := '0000:02:00.0';
    st.Add(s);
    Check(st.Phase.Gpus[0].Lost, 'identity changed: lost');
    // a second phase starts clean
    st.Reset;
    CheckEqual(st.Phase.Samples, 0, 'reset');
    Check(st.Phase.Gpus = nil, 'reset: no boards');
    Check(TelemetryPhaseText(p, 0, 200) <> '', 'text');
  finally
    st.Free;
  end;
end;

procedure TTestTelemetry.Recorder;
var
  r: TSlowTelemetry;
  rec: TTelemetryRecorder;
  p1, p2: TTelemetryPhase;
  none: TNvmlApi;
  t, nt: TTelemetry;
  t0, t1: Int64;
  boards: TTelemetryGpuDynArray;
  tpj: double;
  why: RawUtf8;
begin
  FillCharFast(none, SizeOf(none), 0);
  r := TSlowTelemetry.CreateWith([], none, '');
  r.Entered := TSynEvent.Create;
  rec := TTelemetryRecorder.Create(r, false, 10);
  try
    // a short phase: its two ends only (the thread may add a few)
    QueryPerformanceMicroSeconds(t0);
    rec.BeginPhase;
    QueryPerformanceMicroSeconds(t1);
    p1 := rec.EndPhase(t0, t1);
    Check(p1.Samples >= 2, 'both ends of a short phase');
    // a sample in flight when the phase ends: counted before the end sample;
    // armed before the phase (BeginPhase takes Count + 1, the thread + 2)
    r.SlowMs := 150;
    r.SlowAt := r.Count + 2;
    rec.BeginPhase;
    Check(r.Entered.WaitFor(5000), 'the slow sample started');
    p1 := rec.EndPhase;
    Check(r.Count >= r.SlowAt + 1, 'the end sample after the slow one');
    CheckSame(p1.CpuTemp.Peak, 1000, 1e-9, 'the slow sample counted');
    // a second EndPhase: the same phase, nothing changed
    p2 := rec.EndPhase(1, 2);
    CheckEqual(p2.Samples, p1.Samples, 'second EndPhase: the same phase');
    CheckEqual(p2.BenchEndUs, p1.BenchEndUs, 'second EndPhase: its first readings');
    // the next phase right after: nothing of the first one
    rec.BeginPhase;
    p2 := rec.EndPhase;
    Check(p2.FirstUs > p1.LastUs, 'second phase after the first');
    Check(p2.Samples >= 2, 'second phase: its ends');
  finally
    rec.Free;
    r.Entered.Free;
    r.Free;
  end;
  // a reader that raises: in a periodic sample the thread goes on and the
  // phase names the gap; at the end the phase stays open for a retry
  r := TSlowTelemetry.CreateWith([], none, '');
  rec := TTelemetryRecorder.Create(r, false, 10);
  try
    r.RaiseAt := r.Count + 2; // the first periodic sample
    rec.BeginPhase;
    t0 := GetTickCount64;
    while (r.Count < r.RaiseAt + 3) and (GetTickCount64 - t0 < 5000) do
      SleepHiRes(5);
    p1 := rec.EndPhase;
    Check(p1.Samples >= 3, 'sampling went on after the failure');
    Check(PosEx('a periodic sample failed', p1.Missing) > 0, 'the gap named');
  finally
    rec.Free;
    r.Free;
  end;
  r := TSlowTelemetry.CreateWith([], none, '');
  rec := TTelemetryRecorder.Create(r, false, 60000); // no periodic sample
  try
    r.WithGpu := true;
    rec.BeginPhase;
    p1 := rec.EndPhase;
    rec.BeginPhase;
    SleepHiRes(5); // a span of 5 ms at least
    r.RaiseAt := r.Count + 1; // the end sample of the second phase
    try
      rec.EndPhase;
      Check(false, 'the end sample raised');
    except
      on ESynException do
        Check(true);
    end;
    p2 := rec.EndPhase; // the retry ends the second phase
    Check(p2.FirstUs > p1.LastUs, 'retry: the second phase, not the first');
    CheckEqual(p2.Samples, 2, 'retry: its begin and its end');
    Check(PosEx('the end sample failed', p2.Missing) > 0, 'retry: the gap named');
    Check(not p2.Gpus[0].Energy.Continuous, 'retry: the counter not continuous');
    // otherwise the phase qualifies: timer readings at its counter readings,
    // a step of 1 us over a span of at least 5 ms
    p2.BenchStartUs := p2.Gpus[0].Energy.FirstAtUs;
    p2.BenchEndUs := p2.Gpus[0].Energy.LastAtUs;
    p2.Gpus[0].Energy.StepUs := 1;
    Check(not TokensPerJoule(p2, 0, 10, tpj, why), 'retry: no tokens per joule');
    CheckEqual(why, 'no continuous energy counter', 'retry: why');
    p2.Gpus[0].Energy.Continuous := true;
    Check(TokensPerJoule(p2, 0, 10, tpj, why), 'retry: only the gap rejects it');
    // a failed opening sample leaves no phase open: the end returns the last
    // closed phase, never one without its beginning
    rec.BeginPhase;
    r.RaiseAt := r.Count + 1;
    try
      rec.BeginPhase;
      Check(false, 'the opening sample raised');
    except
      on ESynException do
        Check(true);
    end;
    p1 := rec.EndPhase;
    CheckEqual(p1.LastUs, p2.LastUs, 'failed begin: the last closed phase');
  finally
    rec.Free;
    r.Free;
  end;
  // the energy step per board: board 0 counts up, board 1 stands still
  FakeInits := 0;
  FakeShutdowns := 0;
  FakeInitResult := 0;
  FakeTempReads := 0;
  FakeEnergy := 5000;
  FakeMoving := true;
  t := TSwapTelemetry.CreateWith([tvGpuEnergy], FakeApi(true), '');
  rec := TTelemetryRecorder.Create(t, true, 1000);
  try
    // the boards of the reader are a copy: a caller cannot reorder its handles
    boards := t.Gpus;
    boards[0].Name := 'changed';
    Check(t.Gpus[0].Name <> 'changed', 'Gpus: a copy');
    Check(rec.CalibrateEnergy(300), 'board 0 measured');
    Check(rec.EnergyStepUs > 0, 'a step');
    QueryPerformanceMicroSeconds(t0);
    rec.BeginPhase;
    QueryPerformanceMicroSeconds(t1);
    p1 := rec.EndPhase(t0, t1);
    CheckEqual(length(p1.Gpus), 2, 'two boards in the phase');
    Check(p1.Gpus[0].Energy.StepUs > 0, 'board 0: its step');
    CheckEqual(p1.Gpus[1].Energy.StepUs, 0, 'board 1: not measured');
    // a phase closed before a calibration keeps its steps
    FakeMoving := false;
    FakeEnergy := 5000;
    QueryPerformanceMicroSeconds(t0);
    rec.BeginPhase;
    QueryPerformanceMicroSeconds(t1);
    p1 := rec.EndPhase(t0, t1);
    Check(not rec.CalibrateEnergy(50), 'standing counters: not measured');
    p2 := rec.EndPhase(t0, t1);
    Check(p2.Gpus[0].Energy.StepUs > 0, 'closed phase: the step it had');
    // the same board with another board number: no step for it either
    FakeMoving := true;
    Check(rec.CalibrateEnergy(300), 'measured again');
    TSwapTelemetry(t).SwapIndex := true;
    QueryPerformanceMicroSeconds(t0);
    rec.BeginPhase;
    QueryPerformanceMicroSeconds(t1);
    p1 := rec.EndPhase(t0, t1);
    CheckEqual(p1.Gpus[0].Energy.StepUs, 0, 'another board number: not its step');
    TSwapTelemetry(t).SwapIndex := false;
    FakeMoving := false;
    // another board in slot 0 after the calibration: no step for it
    FakeMoving := true;
    Check(rec.CalibrateEnergy(300), 'measured again');
    TSwapTelemetry(t).Swap := true;
    QueryPerformanceMicroSeconds(t0);
    rec.BeginPhase;
    QueryPerformanceMicroSeconds(t1);
    p1 := rec.EndPhase(t0, t1);
    CheckEqual(p1.Gpus[0].Energy.StepUs, 0, 'another board: not its step');
    TSwapTelemetry(t).Swap := false;
    FakeMoving := false;
  finally
    rec.Free;
    FakeMoving := false;
    FakeScript := nil;
  end;
  // scripted counters on one board: the calibration ends once the board
  // changed five times; a budget well above the reads needed (a slow
  // scheduler does not end it early)
  FakeBoards := 1;
  nt := TTelemetry.CreateWith([tvGpuEnergy], FakeApi(true), '');
  rec := TTelemetryRecorder.Create(nt, true, 1000);
  try
    CheckEqual(length(nt.Gpus), 1, 'one board');
    // a failed first read is no baseline: unavailable then four increments
    SetLength(FakeScript, 6);
    FakeScript[0] := -1;
    FakeScript[1] := 100;
    FakeScript[2] := 110;
    FakeScript[3] := 120;
    FakeScript[4] := 130;
    FakeScript[5] := 140;
    FakeScriptPos := 0;
    FakeScriptReads := 0;
    Check(not rec.CalibrateEnergy(2000), 'failed read then four changes: not measured');
    CheckEqual(FakeScriptReads, length(FakeScript), 'failed read: the script read');
    // a counter that went back starts the measure again
    SetLength(FakeScript, 8);
    FakeScript[0] := 100;
    FakeScript[1] := 110;
    FakeScript[2] := 120;
    FakeScript[3] := 50;
    FakeScript[4] := 60;
    FakeScript[5] := 70;
    FakeScript[6] := 80;
    FakeScript[7] := 90;
    FakeScriptPos := 0;
    FakeScriptReads := 0;
    Check(not rec.CalibrateEnergy(2000), 'reset then four changes: not measured');
    CheckEqual(FakeScriptReads, length(FakeScript), 'reset: the script read');
    // five increments from a good first reading: measured
    SetLength(FakeScript, 6);
    FakeScript[0] := 100;
    FakeScript[1] := 110;
    FakeScript[2] := 120;
    FakeScript[3] := 130;
    FakeScript[4] := 140;
    FakeScript[5] := 150;
    FakeScriptPos := 0;
    FakeScriptReads := 0;
    Check(rec.CalibrateEnergy(2000), 'five changes: measured');
    CheckEqual(FakeScriptReads, length(FakeScript), 'five changes: the script read');
  finally
    rec.Free;
    FakeBoards := 2;
    FakeScript := nil;
  end;
  // no board: the calibration returns at once
  nt := TTelemetry.CreateWith([tvGpuEnergy], none, '');
  rec := TTelemetryRecorder.Create(nt, true, 1000);
  try
    Check(PosEx('nvml: no library given', nt.Capability) > 0, 'no board: named');
    QueryPerformanceMicroSeconds(t0);
    Check(not rec.CalibrateEnergy(5000), 'no board: nothing measured');
    QueryPerformanceMicroSeconds(t1);
    Check(t1 - t0 < 1000000, 'no board: no wait');
  finally
    rec.Free;
  end;
  // a board but no energy export: returns at once too
  nt := TTelemetry.CreateWith([tvGpuEnergy], FakeApi(false), '');
  rec := TTelemetryRecorder.Create(nt, true, 1000);
  try
    Check(nt.Gpus <> nil, 'a board');
    Check(not nt.CanReadEnergy, 'no energy export');
    QueryPerformanceMicroSeconds(t0);
    Check(not rec.CalibrateEnergy(5000), 'no export: nothing measured');
    QueryPerformanceMicroSeconds(t1);
    Check(t1 - t0 < 1000000, 'no export: no wait');
  finally
    rec.Free;
  end;
end;

procedure TTestTelemetry.LiveSample;
var
  t: TTelemetry;
  s: TTelemetrySample;
  t0, t1: Int64;
  i: integer;
  a: TPciAddress;
  line: RawUtf8;
begin
  t := TTelemetry.Create;
  try
    SleepHiRes(200);
    QueryPerformanceMicroSeconds(t0);
    t.Sample(s);
    QueryPerformanceMicroSeconds(t1);
    if tvCpuBusy in s.Has then
      Check((s.CpuBusyPercent >= 0) and (s.CpuBusyPercent <= 100), 'cpu busy range')
    else
      Check(s.Missing <> '', 'cpu busy absent: named');
    if tvCpuTemp in s.Has then
      Check((s.CpuTempC >= 0) and (s.CpuTempC <= 200), 'cpu temperature range');
    if tvCpuMhz in s.Has then
      Check((s.CpuMhz >= 0) and (s.CpuMaxMhz >= 0) and (s.CpuClockCpus > 0),
        'cpu clock');
    // only the values read: an absent one is no measured zero
    line := '';
    if tvCpuBusy in s.Has then
      line := line + FormatUtf8(' cpu busy %', [s.CpuBusyPercent]);
    if tvCpuMhz in s.Has then
      line := line + FormatUtf8(' clock %/% MHz', [s.CpuMhz, s.CpuMaxMhz]);
    if tvCpuTemp in s.Has then
      line := line + FormatUtf8(' temp %', [s.CpuTempC]);
    AddConsole('sample in % us:%; % boards', [t1 - t0, line, length(s.Gpus)]);
    for i := 0 to high(s.Gpus) do
    begin
      FormatUtf8('  gpu % % at %:', [s.Gpus[i].Index, s.Gpus[i].Name,
        s.Gpus[i].PciBusId], line);
      if tvGpuPower in s.Gpus[i].Has then
        line := line + FormatUtf8(' % W', [s.Gpus[i].PowerW]);
      if tvGpuPowerLimit in s.Gpus[i].Has then
        line := line + FormatUtf8(' of % W', [s.Gpus[i].PowerLimitW]);
      if tvGpuTemp in s.Gpus[i].Has then
        line := line + FormatUtf8(' % C', [s.Gpus[i].TempC]);
      if tvGpuBusy in s.Gpus[i].Has then
        line := line + FormatUtf8(' % pct', [s.Gpus[i].BusyPercent]);
      if tvGpuMhz in s.Gpus[i].Has then
        line := line + FormatUtf8(' % MHz', [s.Gpus[i].Mhz]);
      if tvGpuEnergy in s.Gpus[i].Has then
        line := line + FormatUtf8(' % mJ', [s.Gpus[i].EnergyMilliJoules]);
      AddConsole('%', [line]);
      if tvGpuTemp in s.Gpus[i].Has then
        Check((s.Gpus[i].TempC > 0) and (s.Gpus[i].TempC < 120), 'gpu temperature');
      if tvGpuPower in s.Gpus[i].Has then
        Check(s.Gpus[i].PowerW >= 0, 'gpu power');
      // the PCI address is optional (its export may be missing): checked
      // when there, required only with LAI_REQUIRE_NVML
      if s.Gpus[i].PciBusId <> '' then
        Check(ParsePciBusId(s.Gpus[i].PciBusId, a), 'gpu pci address');
    end;
    if s.Missing <> '' then
      AddConsole('  missing: %', [s.Missing]);
    if GetEnvironmentVariable('LAI_REQUIRE_NVML') = '1' then
    begin
      Check(length(s.Gpus) > 0, 'LAI_REQUIRE_NVML: a board');
      if s.Gpus <> nil then
      begin
        Check(s.Gpus[0].Name <> '', 'board name');
        Check(s.Gpus[0].PciBusId <> '', 'board pci address');
        Check([tvGpuPower, tvGpuTemp, tvGpuBusy, tvGpuMhz, tvGpuEnergy,
          tvGpuPowerLimit] <= s.Gpus[0].Has, 'every board value');
        Check(s.Gpus[0].PowerW > 0, 'board power');
      end;
    end;
    {$ifdef CPU32}
    Check(PosEx('32-bit', t.Capability) > 0, '32-bit: nvml not opened, named');
    {$endif CPU32}
  finally
    t.Free;
  end;
end;

end.
