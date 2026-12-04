/// LandrixAI - tests of the load governor (mormot.ai.governor)
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - the whole logic runs on a fake clock, a recorded pause and a scripted
//   sensor: no test waits for real
// - the sensor reading runs on a fake /sys tree (folders linked like sysfs on
//   POSIX) and, on Linux, against the real /sys: sysfs reports 4096 bytes for
//   every attribute, which a size-trusting reader turns into empty strings
unit test.llm.governor;

interface

{$I mormot.defines.inc}

uses
  sysutils,
  {$ifdef FPC}
  {$ifdef OSPOSIX}
  baseunix,
  {$endif OSPOSIX}
  {$endif FPC}
  mormot.core.base,
  mormot.core.os,
  mormot.core.text,
  mormot.core.test,
  mormot.ai.llm.types,
  mormot.ai.embeddings,
  mormot.ai.telemetry,
  mormot.ai.governor;

type
  /// a governor on a fake clock: Pause advances the clock, the sensor is a
  // script of temperatures (the last one repeats; empty = no sensor), the GPU
  // one too
  /// the default GPU reader, called directly
  TDefaultGpuGovernor = class(TLoadGovernor)
  public
    function Read: integer;
  end;

  /// a reader whose Sample raises when GovRaiseNext was set at its creation
  TRaisingTelemetry = class(TTelemetry)
  public
    Raises: boolean;
    procedure Sample(out aSample: TTelemetrySample); override;
  end;

  TFakeGovernor = class(TLoadGovernor)
  protected
    fClock: Int64;
    fTemps, fGpuTemps: TIntegerDynArray;
    fTempIndex, fGpuTempIndex: integer;
    function NowUs: Int64; override;
    procedure Pause(aMs: integer); override;
    function ReadTempC: integer; override;
    function ReadGpuTempC: integer; override;
    function NewGpuReader: TTelemetry; override;
  public
    /// the default ReadGpuTempC over a fake NVML (GovNvml*) instead of the
    // script
    UseNvml: boolean;
    /// the next NewGpuReader raises (once)
    FailNextReader: boolean;
    /// the pauses so far, in ms
    Paused: Int64;
    /// how often each sensor was read
    Reads, GpuReads: integer;
    /// one unit of work: the clock moves on by aBusyUs, then Account
    procedure Work(aBusyUs, aUnits: Int64);
    /// the sensor script
    procedure SetTemps(const aTemps: array of integer);
    /// the GPU sensor script
    procedure SetGpuTemps(const aTemps: array of integer);
  end;

  /// a fixed vector per text, counting its calls; the text 'boom' raises
  TFakeEmbedder = class(TInterfacedObject, IEmbedder)
  public
    Calls, BatchCalls: integer;
    function Embed(const aText: RawUtf8): TLlmEmbedding;
    function EmbedBatch(const aTexts: TRawUtf8DynArray): TLlmEmbeddingDynArray;
    function Model: RawUtf8;
  end;

  /// mormot.ai.governor tests
  TTestLoadGovernor = class(TSynTestCase)
  protected
    procedure WriteSys(const aRoot, aPath: TFileName; const aText: RawUtf8);
  published
    procedure DutyCycle;
    procedure TemperatureThreshold;
    procedure GpuTemperatureThreshold;
    procedure ThroughputHeuristic;
    procedure AbortEndsPauses;
    procedure GovernedEmbedder;
    procedure SensorTree;
    procedure CpuTemperature;
  end;


implementation

{ TFakeGovernor }

function TFakeGovernor.NowUs: Int64;
begin
  result := fClock;
end;

procedure TFakeGovernor.Pause(aMs: integer);
begin
  inc(Paused, aMs);
  inc(fClock, Int64(aMs) * 1000);
end;

function TFakeGovernor.ReadTempC: integer;
begin
  inc(Reads);
  if fTemps = nil then
    result := -1
  else
  begin
    result := fTemps[fTempIndex];
    if fTempIndex < high(fTemps) then
      inc(fTempIndex);
  end;
end;

procedure TFakeGovernor.SetTemps(const aTemps: array of integer);
var
  i: PtrInt;
begin
  SetLength(fTemps, length(aTemps));
  for i := 0 to high(aTemps) do
    fTemps[i] := aTemps[i];
  fTempIndex := 0;
end;

var
  GovNvmlInit: integer; // the result of the fake nvmlInit
  GovNvmlTemp: cardinal = 50; // board 1; board 0 reads 50
  GovNvmlCount: cardinal = 1;
  GovBoard0Temp: cardinal = 50; // board 0 when there are two
  GovHandle0FailFrom: integer; // > 0: board 0 gives no handle from this init on
  GovOnceFrom: integer; // > 0: the handles from this init on read once a board
  GovOnceReads: array[0..15] of integer; // their reads, by board number + 1
  GovMissBoard1: integer; // > 0: so many temperature reads of board 1 fail
  GovMissBoard0: integer; // > 0: so many temperature reads of board 0 fail
  GovNewFrom: integer; // > 0: board 0 of two reads GovNewBoard0Temp through
  GovNewBoard0Temp: cardinal; // the handles from this init on
  GovBoard2Temp: cardinal; // > 0: board 2 (of three) reads this
  GovBoard2Gone: boolean; // board 2 removed: its handles read nothing
  // the physical board at each enumeration index (a removed board shifts the
  // ones after it); handles, PCI addresses and temperatures follow the board
  GovSlot: array[0..3] of integer = (0, 1, 2, 3);
  GovGoneMask: integer; // bit n: physical board n removed, its handles fail
  GovCountFail: boolean; // the count query fails
  GovCountCalls: integer; // the count queries so far
  GovCountFailFrom: integer; // > 0: the queries from this one on fail
  GovCountRaiseFrom: integer; // > 0: the queries from this one on raise
  GovHandleFail: boolean; // board 1 gives no handle
  GovPciFail: boolean; // no board gives its PCI address
  GovUuidOn: boolean; // the boards give a UUID
  GovRaiseNext: boolean; // the next reader created raises in Sample
  GovSampleRaises: integer; // the samples that raised
  GovShutdownRaise: boolean; // the shutdown of a reader raises
  GovPciNewFrom: integer; // > 0: handles from this init on give other PCI addresses
  GovUuidOffFrom: integer; // > 0: handles from this init on give no UUID
  GovUuidOnAgainFrom: integer; // > 0: ... until this init (UUIDs again from it)
  GovUuidMask: integer; // bit n: physical board n gives no UUID
  GovPciShortFrom: integer; // > 0: handles from this init on: a 4-digit domain
  GovUuid1NewFrom: integer; // > 0: board 1 handles from this init on: another UUID
  GovPciNum: array[0..3] of integer = (1, 2, 3, 4); // the address of each board
  GovHandleFailGen: integer; // > 0: board index 1 gives no handle in this init
  GovNew1MissFrom: integer; // > 0: board 1 handles from this init on read nothing
  GovNew0MissFrom: integer; // > 0: board 0 handles from this init on read nothing
  GovOnce1From: integer; // > 0: board 1 handles from this init on read once in all
  GovOnce1Reads: integer; // the reads of those so far
  GovOnce0From: integer; // > 0: board 0 handles from this init on read once in all
  GovOnce0Reads: integer;
  GovUuidGen: array[0..3] of integer; // a board replaced in its slot: another UUID
  GovInits: integer; // the inits so far: the generation of the handles
  GovStaleBefore: integer; // board 1 handles of older generations fail

function GovInit: integer; cdecl;
begin
  inc(GovInits);
  result := GovNvmlInit;
end;

function GovShutdown: integer; cdecl;
begin
  result := 0;
  if GovShutdownRaise then
    raise ESynException.Create('shutdown raised');
end;

function GovCount(var aCount: cardinal): integer; cdecl;
begin
  inc(GovCountCalls);
  if (GovCountRaiseFrom > 0) and (GovCountCalls >= GovCountRaiseFrom) then
    raise ESynException.Create('count raised');
  aCount := GovNvmlCount;
  result := 0;
  if GovCountFail or
     ((GovCountFailFrom > 0) and (GovCountCalls >= GovCountFailFrom)) then
    result := 999;
end;

function GovHandle(aIndex: cardinal; var aDevice: pointer): integer; cdecl;
begin
  aDevice := nil;
  result := 999;
  if GovHandleFail and (aIndex = 1) then
    exit;
  if (GovHandleFailGen > 0) and (aIndex = 1) and (GovInits = GovHandleFailGen) then
    exit;
  if (aIndex = 0) and (GovHandle0FailFrom > 0) and
     (GovInits >= GovHandle0FailFrom) then
    exit;
  // the generation in the upper bits, the physical board number + 1 in the
  // lower 4
  aDevice := pointer(PtrUInt(GovInits) * 16 + PtrUInt(GovSlot[aIndex]) + 1);
  result := 0;
end;

function GovPci(aDevice: pointer; var aInfo: TNvmlPciInfo): integer; cdecl;
var
  s: AnsiString;
begin
  FillCharFast(aInfo, SizeOf(aInfo), 0);
  result := 999;
  if GovPciFail then
    exit;
  if (GovPciShortFrom > 0) and
     (integer(PtrUInt(aDevice) shr 4) >= GovPciShortFrom) then
    s := AnsiString('0000:0' +
      IntToStr(GovPciNum[(PtrUInt(aDevice) and 15) - 1]) + ':00.0')
  else if (GovPciNewFrom > 0) and
     (integer(PtrUInt(aDevice) shr 4) >= GovPciNewFrom) then
    s := AnsiString('00000000:1' +
      IntToStr(GovPciNum[(PtrUInt(aDevice) and 15) - 1]) + ':00.0')
  else
    s := AnsiString('00000000:0' +
      IntToStr(GovPciNum[(PtrUInt(aDevice) and 15) - 1]) + ':00.0');
  MoveFast(pointer(s)^, aInfo.busId[0], length(s));
  result := 0;
end;

function GovUuid(aDevice: pointer; aUuid: PAnsiChar;
  aLength: cardinal): integer; cdecl;
var
  s: AnsiString;
  b: PtrUInt;
begin
  result := 999;
  if not GovUuidOn then
    exit;
  if (GovUuidOffFrom > 0) and
     (integer(PtrUInt(aDevice) shr 4) >= GovUuidOffFrom) and
     ((GovUuidOnAgainFrom = 0) or
      (integer(PtrUInt(aDevice) shr 4) < GovUuidOnAgainFrom)) then
    exit;
  b := (PtrUInt(aDevice) and 15) - 1;
  if (GovUuidMask and (1 shl b)) <> 0 then
    exit;
  if (b = 1) and (GovUuid1NewFrom > 0) and
     (integer(PtrUInt(aDevice) shr 4) >= GovUuid1NewFrom) then
    s := AnsiString('GPU-1-new')
  else
    s := AnsiString('GPU-' + IntToStr(b) + '-' + IntToStr(GovUuidGen[b]));
  FillCharFast(aUuid^, aLength, 0);
  MoveFast(pointer(s)^, aUuid^, length(s));
  result := 0;
end;

function GovTemp(aDevice: pointer; aSensor: integer; var aCelsius: cardinal): integer; cdecl;
var
  b: PtrUInt;
begin
  result := 999;
  b := PtrUInt(aDevice) and 15;
  if (GovGoneMask and (1 shl (b - 1))) <> 0 then
    exit; // a removed board
  if (b = 2) and (GovMissBoard1 > 0) then
  begin
    dec(GovMissBoard1);
    exit; // one missed read, the handle still works
  end;
  if (b = 3) and GovBoard2Gone then
    exit;
  if (b = 1) and (GovNew0MissFrom > 0) and
     (integer(PtrUInt(aDevice) shr 4) >= GovNew0MissFrom) then
    exit;
  if (b = 2) and (GovNew1MissFrom > 0) and
     (integer(PtrUInt(aDevice) shr 4) >= GovNew1MissFrom) then
    exit;
  if (b = 1) and (GovOnce0From > 0) and
     (integer(PtrUInt(aDevice) shr 4) >= GovOnce0From) then
  begin
    inc(GovOnce0Reads);
    if GovOnce0Reads > 1 then
      exit;
  end;
  if (b = 2) and (GovOnce1From > 0) and
     (integer(PtrUInt(aDevice) shr 4) >= GovOnce1From) then
  begin
    inc(GovOnce1Reads);
    if GovOnce1Reads > 1 then
      exit;
  end;
  if (b = 1) and (GovMissBoard0 > 0) then
  begin
    dec(GovMissBoard0);
    exit;
  end;
  if (GovOnceFrom > 0) and
     (integer(PtrUInt(aDevice) shr 4) >= GovOnceFrom) then
  begin
    inc(GovOnceReads[b]);
    if GovOnceReads[b] > 1 then
      exit; // read once, then the handle fails
  end;
  if ((PtrUInt(aDevice) and 15) = 2) and
     (integer(PtrUInt(aDevice) shr 4) < GovStaleBefore) then
    exit; // a handle of board 1 that stopped working
  if (GovNvmlCount > 1) and ((PtrUInt(aDevice) and 15) = 1) then
    if (GovNewFrom > 0) and
       (integer(PtrUInt(aDevice) shr 4) >= GovNewFrom) then
      aCelsius := GovNewBoard0Temp
    else
      aCelsius := GovBoard0Temp // board 0 of two: cool by default
  else if ((PtrUInt(aDevice) and 15) = 3) and (GovBoard2Temp > 0) then
    aCelsius := GovBoard2Temp
  else
    aCelsius := GovNvmlTemp;
  result := 0;
end;

function TFakeGovernor.NewGpuReader: TTelemetry;
var
  api: TNvmlApi;
begin
  if FailNextReader then
  begin
    FailNextReader := false;
    raise ESynException.Create('no reader this time');
  end;
  FillCharFast(api, SizeOf(api), 0);
  api.Init := GovInit;
  api.Shutdown := GovShutdown;
  api.GetCount := GovCount;
  api.GetHandle := GovHandle;
  api.GetTemperature := GovTemp;
  api.GetPciInfo := GovPci;
  api.GetUuid := GovUuid;
  result := TRaisingTelemetry.CreateWith([tvGpuTemp], api, '');
  TRaisingTelemetry(result).Raises := GovRaiseNext;
  GovRaiseNext := false;
end;

procedure TRaisingTelemetry.Sample(out aSample: TTelemetrySample);
begin
  if Raises then
  begin
    inc(GovSampleRaises);
    raise ESynException.Create('sample failed');
  end;
  inherited Sample(aSample);
end;

function TFakeGovernor.ReadGpuTempC: integer;
begin
  inc(GpuReads);
  if UseNvml then
  begin
    result := inherited ReadGpuTempC;
    exit;
  end;
  if fGpuTemps = nil then
    result := -1
  else
  begin
    result := fGpuTemps[fGpuTempIndex];
    if fGpuTempIndex < high(fGpuTemps) then
      inc(fGpuTempIndex);
  end;
end;

procedure TFakeGovernor.SetGpuTemps(const aTemps: array of integer);
var
  i: PtrInt;
begin
  SetLength(fGpuTemps, length(aTemps));
  for i := 0 to high(aTemps) do
    fGpuTemps[i] := aTemps[i];
  fGpuTempIndex := 0;
end;

procedure TFakeGovernor.Work(aBusyUs, aUnits: Int64);
begin
  inc(fClock, aBusyUs);
  Account(aBusyUs, aUnits);
end;


{ TFakeEmbedder }

function TFakeEmbedder.Embed(const aText: RawUtf8): TLlmEmbedding;
begin
  inc(Calls);
  if aText = 'boom' then
    raise ESynException.Create('boom');
  SetLength(result, 2);
  result[0] := length(aText);
  result[1] := 1;
end;

function TFakeEmbedder.EmbedBatch(const aTexts: TRawUtf8DynArray): TLlmEmbeddingDynArray;
var
  i: PtrInt;
begin
  inc(BatchCalls);
  SetLength(result, length(aTexts));
  for i := 0 to high(aTexts) do
    result[i] := Embed(aTexts[i]);
end;

function TFakeEmbedder.Model: RawUtf8;
begin
  result := 'fake';
end;


{ TTestLoadGovernor }

/// a sysfs-style path with this OS's delimiter
function Sys(const aPath: TFileName): TFileName;
var
  i: PtrInt;
begin
  result := aPath;
  for i := 1 to length(result) do
    if result[i] = '/' then
      result[i] := PathDelim;
end;

procedure TTestLoadGovernor.WriteSys(const aRoot, aPath: TFileName;
  const aText: RawUtf8);
var
  f: TFileName;
begin
  f := aRoot + Sys(aPath);
  ForceDirectories(ExtractFilePath(f));
  FileFromString(aText + #10, f);
end;

procedure TTestLoadGovernor.DutyCycle;
var
  g: TFakeGovernor;
  i: integer;
begin
  // 100 %: never a pause
  g := TFakeGovernor.Create(LoadGovernorSettings(100));
  try
    for i := 1 to 10 do
      g.Work(5000, 1);
    CheckEqual(g.Paused, 0, 'duty 100: no pause');
  finally
    g.Free;
  end;
  // 50 %: as long a pause as the work; 25 %: three times as long
  g := TFakeGovernor.Create(LoadGovernorSettings(50));
  try
    g.Work(10000, 1);
    CheckEqual(g.Paused, 10, 'duty 50: 10 ms of work, 10 ms of pause');
  finally
    g.Free;
  end;
  g := TFakeGovernor.Create(LoadGovernorSettings(25));
  try
    g.Work(3000, 1);
    CheckEqual(g.Paused, 9, 'duty 25: 3 ms of work, 9 ms of pause');
    CheckEqual(g.PausedMs, 9, 'PausedMs');
  finally
    g.Free;
  end;
  // short units: the fractions of a millisecond add up, nothing is lost
  g := TFakeGovernor.Create(LoadGovernorSettings(50));
  try
    for i := 1 to 10 do
      g.Work(300, 1);
    CheckEqual(g.Paused, 3, 'duty 50: 10 x 0.3 ms of work, 3 ms of pause');
  finally
    g.Free;
  end;
  // a unit of two days: counted as one day of work, no overflow, no negative
  g := TFakeGovernor.Create(LoadGovernorSettings(50));
  try
    g.Work(Int64(2) * 86400 * 1000000, 1);
    CheckEqual(g.Paused, Int64(86400) * 1000, 'duty 50: clamped to one day of work');
  finally
    g.Free;
  end;
  // out-of-range settings are clamped
  g := TFakeGovernor.Create(LoadGovernorSettings(0));
  try
    CheckEqual(g.EffectiveDuty, 1, 'duty 0 -> 1');
  finally
    g.Free;
  end;
  g := TFakeGovernor.Create(LoadGovernorSettings(250));
  try
    CheckEqual(g.EffectiveDuty, 100, 'duty 250 -> 100');
  finally
    g.Free;
  end;
end;

procedure TTestLoadGovernor.TemperatureThreshold;
var
  g: TFakeGovernor;
  s: TLoadGovernorSettings;
begin
  // 90 >= 85: wait in steps of TempCheckMs (2 s); 88 is still above the resume
  // point 80, 79 below it
  g := TFakeGovernor.Create(LoadGovernorSettings(100, 85));
  try
    g.SetTemps([90, 88, 79]);
    g.Work(1000, 1);
    CheckEqual(g.CoolWaits, 1, 'one cool-down');
    CheckEqual(g.Paused, 4000, 'two steps of two seconds');
    CheckEqual(g.Temperature, 79, 'temperature after the wait');
    // within TempCheckMs: no new read
    g.Work(1000, 1);
    CheckEqual(g.Reads, 3, 'sensor read at most every TempCheckMs');
    g.Work(2000000, 1);
    CheckEqual(g.Reads, 4, 'and again after it');
    CheckEqual(g.CoolWaits, 1, 'cool: no further wait');
  finally
    g.Free;
  end;
  // a sensor that stays hot: the wait stops exactly at MaxCoolWaitMs
  s := LoadGovernorSettings(100, 85);
  s.MaxCoolWaitMs := 5000;
  g := TFakeGovernor.Create(s);
  try
    g.SetTemps([95]);
    g.Work(1000, 1);
    CheckEqual(g.Paused, 5000, 'the wait stops at MaxCoolWaitMs');
  finally
    g.Free;
  end;
  // still hot after a capped wait: the next unit waits again, even without a
  // new read (another worker arriving between two reads must not run on)
  s := LoadGovernorSettings(100, 85);
  s.MaxCoolWaitMs := 2000;
  s.TempCheckMs := 10000;
  g := TFakeGovernor.Create(s);
  try
    g.SetTemps([95]);
    g.Work(1000, 1);
    CheckEqual(g.Paused, 2000, 'first unit: capped wait');
    g.Work(1000, 1);
    CheckEqual(g.Reads, 1, 'no read before TempCheckMs has passed, waits included');
    CheckEqual(g.Paused, 4000, 'second unit waits too: still hot');
    CheckEqual(g.CoolWaits, 2, 'two waits');
  finally
    g.Free;
  end;
  // two workers: A just read "cool" and cleared the shared state, B ends its
  // wait with a hot read - the shared state is hot again, the next unit waits
  s := LoadGovernorSettings(100, 85);
  s.MaxCoolWaitMs := 2000;
  g := TFakeGovernor.Create(s);
  try
    g.SetTemps([60]);
    g.Work(1000, 1); // a fresh read: cool
    CheckEqual(g.Paused, 0, 'cool: no wait');
    g.SetTemps([95]);
    g.CoolDown; // worker B, already waiting: its read is hot
    CheckEqual(g.Paused, 2000, 'B waited its budget');
    g.Work(1000, 1); // no fresh read (TempCheckMs): the shared state rules
    CheckEqual(g.Paused, 4000, 'the next unit waits: hot again for everyone');
  finally
    g.Free;
  end;
  // MaxCoolWaitMs = 0: never wait
  s := LoadGovernorSettings(100, 85);
  s.MaxCoolWaitMs := 0;
  g := TFakeGovernor.Create(s);
  try
    g.SetTemps([95]);
    g.Work(1000, 1);
    CheckEqual(g.Paused, 0, 'MaxCoolWaitMs 0: no wait');
    CheckEqual(g.CoolWaits, 0, 'and no cool-down counted');
  finally
    g.Free;
  end;
  // no sensor: the threshold cannot apply, the job runs on
  g := TFakeGovernor.Create(LoadGovernorSettings(100, 85));
  try
    g.Work(1000, 1);
    CheckEqual(g.Paused, 0, 'no sensor, no wait');
    CheckEqual(g.Temperature, -1, 'no temperature');
  finally
    g.Free;
  end;
  // an explicit resume point above the threshold is corrected to 80
  s := LoadGovernorSettings(100, 85);
  s.ResumeTempC := 90;
  g := TFakeGovernor.Create(s);
  try
    g.SetTemps([86, 84, 80]);
    g.Work(1000, 1);
    CheckEqual(g.Settings.ResumeTempC, 80, 'resume point corrected');
    CheckEqual(g.Paused, 4000, 'waited down to 80');
  finally
    g.Free;
  end;
  // a tiny threshold keeps a positive resume point
  g := TFakeGovernor.Create(LoadGovernorSettings(100, 3));
  try
    CheckEqual(g.Settings.ResumeTempC, 1, 'resume point at least 1');
  finally
    g.Free;
  end;
end;

function TDefaultGpuGovernor.Read: integer;
begin
  result := ReadGpuTempC; // one thread here: the lock is not needed
end;

procedure TTestLoadGovernor.GpuTemperatureThreshold;
var
  g: TFakeGovernor;
  s, s2: TLoadGovernorSettings;
  smp: TTelemetrySample;
  why, cap, note: RawUtf8;
  i, j, k: integer;
  t: TTelemetry;
  dg: TDefaultGpuGovernor;
begin
  // the default reader: the capability of the machine once in the note
  t := TTelemetry.Create([tvGpuTemp]);
  try
    cap := t.Capability;
  finally
    t.Free;
  end;
  dg := TDefaultGpuGovernor.Create(LoadGovernorSettings);
  try
    if dg.Read < 0 then
    begin
      note := dg.GpuNote;
      Check(note <> '', 'nothing read: a note');
      if cap <> '' then
      begin
        Check(PosEx(cap, note) > 0, 'the capability in the note');
        CheckEqual(PosEx(cap, note, PosEx(cap, note) + 1), 0, 'the capability once');
      end;
    end;
  finally
    dg.Free;
  end;
  // the default reader: NVML not ready at first, then a board at 90 C - the
  // reader is created again after its retry time and the GPU throttles
  s := LoadGovernorSettings(100);
  s.MaxGpuTempC := 80;
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovNvmlInit := 999; // the driver not ready
    GovNvmlTemp := 90;
    GovInits := 0;
    g.Work(1000, 1);
    CheckEqual(g.CoolWaits, 0, 'no board yet: no wait');
    Check(PosEx('init error 999', g.GpuNote) > 0, 'no board yet: why');
    GovNvmlInit := 0; // the driver up now
    g.Work(10000000, 1); // 10 s: the old reader kept
    CheckEqual(g.CoolWaits, 0, 'before the retry time: the old reader');
    g.Work(25000000, 1); // 35 s after the first reader: created again
    Check(g.CoolWaits >= 1, 'after the retry time: the board, a cool-down');
    CheckEqual(GovInits, 2, 'one reader, then one more (none beside it)');
    CheckEqual(g.GpuTemperature, 90, 'the board read');
  finally
    g.Free;
    GovNvmlInit := 0;
    GovNvmlTemp := 50;
  end;
  // two boards, the hot one without a handle at first: the cool one is read,
  // the reader is created again after its retry time and finds the hot one
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovNvmlCount := 2;
    GovHandleFail := true;
    GovNvmlTemp := 90;
    g.Work(1000, 1);
    CheckEqual(g.CoolWaits, 0, 'one board missing: the cool one read');
    CheckEqual(g.GpuTemperature, 50, 'one board missing: 50 C');
    GovHandleFail := false;
    g.Work(35000000, 1);
    Check(g.CoolWaits >= 1, 'the missing board found: a cool-down');
  finally
    g.Free;
    GovNvmlCount := 1;
    GovHandleFail := false;
    GovNvmlTemp := 50;
  end;
  // the board selected by its address, which NVML does not give at first:
  // not found, then found by the reader created after the retry time
  s.GpuPciBusId := '0000:01:00.0';
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovPciFail := true;
    GovNvmlTemp := 90;
    g.Work(1000, 1);
    CheckEqual(g.CoolWaits, 0, 'address not known: no board, no wait');
    GovPciFail := false;
    g.Work(35000000, 1);
    Check(g.CoolWaits >= 1, 'address known again: a cool-down');
  finally
    g.Free;
    GovPciFail := false;
    GovNvmlTemp := 50;
    s.GpuPciBusId := '';
  end;
  // a handle that stops working: board 1 (hot now) fails on its old handle,
  // board 0 still reads - the gap makes the reader new after the retry time
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovNvmlCount := 2;
    GovNvmlTemp := 50;
    g.Work(1000, 1);
    CheckEqual(g.CoolWaits, 0, 'both boards cool');
    GovStaleBefore := GovInits + 1; // the handles of this reader stop working
    GovNvmlTemp := 90;
    g.Work(35000000, 1); // the gap seen: board 0 still read (50 C)
    CheckEqual(g.CoolWaits, 0, 'a stale handle: the cool board read');
    g.Work(3000000, 1); // the next read: a new reader
    Check(g.CoolWaits >= 1, 'a stale handle: the new reader sees the hot board');
  finally
    g.Free;
    GovNvmlCount := 1;
    GovStaleBefore := 0;
    GovNvmlTemp := 50;
  end;
  // a board added later, none selected: one board at 50 C, then NVML reports
  // a second one at 90 C - the count checked after the retry time finds it
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovNvmlTemp := 50;
    g.Work(1000, 1);
    CheckEqual(g.CoolWaits, 0, 'one board, cool');
    GovNvmlCount := 2;
    GovNvmlTemp := 90;
    g.Work(10000000, 1);
    CheckEqual(g.CoolWaits, 0, 'a board added: not checked before the time');
    g.Work(25000000, 1);
    Check(g.CoolWaits >= 1, 'a board added: found, a cool-down');
  finally
    g.Free;
    GovNvmlCount := 1;
    GovNvmlTemp := 50;
  end;
  // the count query fails later while the board still reads 90 C: no change,
  // the reader stays and the cool-down goes on
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovNvmlTemp := 90;
    GovInits := 0;
    g.Work(1000, 1);
    Check(g.CoolWaits >= 1, 'a hot board: a cool-down');
    GovCountFail := true;
    g.Work(35000000, 1);
    g.Work(35000000, 1);
    CheckEqual(GovInits, 1, 'a failed count: the reader kept');
    CheckEqual(g.GpuTemperature, 90, 'a failed count: the board still read');
  finally
    g.Free;
    GovCountFail := false;
    GovNvmlTemp := 50;
  end;
  // a board added while one reads 90 C, but the new reader fails its count:
  // the reader in use is kept, the cool-down goes on, no sensor lost
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovNvmlTemp := 90;
    GovInits := 0;
    GovCountCalls := 0;
    g.Work(1000, 1);
    Check(g.CoolWaits >= 1, 'one hot board: a cool-down');
    GovNvmlCount := 2;
    GovBoard0Temp := 90; // the board in use stays hot
    // the next query sees two boards, the new reader's own one fails
    GovCountFailFrom := GovCountCalls + 2;
    i := g.CoolWaits;
    g.Work(35000000, 1); // the clock runs on in the cool-down waits too:
    g.Work(35000000, 1); // the count check falls in one of these reads
    CheckEqual(GovInits, 2, 'a new reader tried once');
    CheckEqual(g.GpuTemperature, 90, 'the reader in use kept');
    Check(g.CoolWaits > i, 'the cool-down goes on');
    CheckEqual(g.SensorsLost, 0, 'no sensor lost');
  finally
    g.Free;
    GovNvmlCount := 1;
    GovBoard0Temp := 50;
    GovCountFailFrom := 0;
    GovNvmlTemp := 50;
  end;
  // a board added at 50 C while board 0 reads 90 C, but the new reader gets
  // no handle for board 0: it reads 50 C with a gap - it must not take over
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovNvmlTemp := 90;
    GovInits := 0;
    g.Work(1000, 1);
    Check(g.CoolWaits >= 1, 'one hot board: a cool-down');
    GovNvmlCount := 2;
    GovBoard0Temp := 90; // the board in use stays hot
    GovNvmlTemp := 50; // the added board is cool
    GovHandle0FailFrom := GovInits + 1; // the new readers miss board 0
    i := g.CoolWaits;
    g.Work(35000000, 1);
    g.Work(35000000, 1);
    Check(GovInits >= 2, 'a new reader tried');
    // a tie (one board each): the new reader is kept and reads the cool board
    // - the hot one is known but not read, so the latch is not cleared
    CheckEqual(g.GpuTemperature, 50, 'a partial new reader: its reading');
    Check(g.CoolWaits > i, 'a partial new reader: the cool-down goes on');
    CheckEqual(g.SensorsLost, 0, 'a partial new reader: no sensor lost');
  finally
    g.Free;
    GovNvmlCount := 1;
    GovBoard0Temp := 50;
    GovNvmlTemp := 50;
    GovHandle0FailFrom := 0;
  end;
  // the reverse: board 0 reads 50 C, an added board at 90 C, the new reader
  // gets no handle for board 0 but reads the hot one - a tie, the new reader
  // is kept
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovNvmlTemp := 50;
    GovInits := 0;
    g.Work(1000, 1);
    CheckEqual(g.CoolWaits, 0, 'one cool board');
    GovNvmlCount := 2;
    GovBoard0Temp := 50;
    GovNvmlTemp := 90; // the added board is hot
    GovHandle0FailFrom := GovInits + 1; // the new readers miss board 0
    g.Work(10000000, 1);
    g.Work(25000000, 1); // the count check: the partial new reader
    Check(g.CoolWaits >= 1, 'the new reader sees the hot board: a cool-down');
    CheckEqual(g.GpuTemperature, 90, 'the hot board read');
    i := g.CoolWaits;
    g.Work(3000000, 1); // the following poll
    Check(g.CoolWaits > i, 'the new reader kept: the cool-down goes on');
    CheckEqual(g.SensorsLost, 0, 'the new reader: no sensor lost');
    // the reader misses one poll: nothing read is a lost sensor (as for the
    // CPU), the reader is kept and reads again
    GovMissBoard1 := 1;
    g.Work(3000000, 1); // the poll that misses board 1
    g.Work(3000000, 1); // the next poll, before a renewal
    CheckEqual(GovMissBoard1, 0, 'the missed read happened');
    CheckEqual(g.SensorsLost, 1, 'one missed poll: the whole source unread once');
    CheckEqual(g.GpuTemperature, 90, 'one missed poll: the hot board read again');
    // a renewal whose new reader does not start: the reader kept is read
    GovNvmlInit := 999;
    i := GovInits;
    g.Work(35000000, 1);
    g.Work(35000000, 1);
    Check(GovInits > i, 'a renewal tried, its start failed');
    CheckEqual(g.GpuTemperature, 90, 'a failed renewal: the reader kept still read');
    // a renewal whose new reader gets board 0 only (no handle for the hot
    // board): a tie, the new reader reads 50 C - the hot board is known but
    // not read, so the cool-down is not ended (the known limit: the hot board
    // is not read until a renewal reads it again)
    GovNvmlInit := 0;
    GovHandle0FailFrom := 0;
    GovHandleFail := true;
    i := GovInits;
    g.Work(35000000, 1);
    j := g.CoolWaits;
    g.Work(35000000, 1);
    Check(GovInits > i, 'a renewal with board 0 only');
    CheckEqual(g.GpuTemperature, 50, 'the new reader: board 0 only');
    Check(g.CoolWaits > j, 'a known board not read: the cool-down goes on');
    CheckEqual(g.SensorsLost, 1, 'the renewals: no further sensor lost');
  finally
    g.Free;
    GovNvmlCount := 1;
    GovNvmlTemp := 50;
    GovHandle0FailFrom := 0;
    GovNvmlInit := 0;
    GovHandleFail := false;
    GovMissBoard1 := 0;
  end;
  // two boards, none selected, the hot one stops giving its temperature while
  // the other reads 50 C: a known board not read - the cool-down goes on
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovNvmlCount := 2;
    GovBoard0Temp := 50;
    GovNvmlTemp := 92;
    g.Work(1000, 1);
    Check(g.CoolWaits >= 1, 'board 1 at 92 C: a cool-down');
    GovStaleBefore := MaxInt; // board 1 reads no temperature any more
    i := g.CoolWaits;
    g.Work(3000000, 1);
    g.Work(3000000, 1);
    CheckEqual(g.GpuTemperature, 50, 'only board 0 read');
    Check(g.CoolWaits > i, 'the hot board unread: the cool-down goes on');
    CheckEqual(g.SensorsLost, 0, 'board 0 read: no sensor lost');
  finally
    g.Free;
    GovNvmlCount := 1;
    GovStaleBefore := 0;
    GovNvmlTemp := 50;
  end;
  // board 0 turns hot exactly at a renewal whose new reader misses it and
  // reads the cool added board: the hotter reading of both sets the latch
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovNvmlTemp := 50;
    g.Work(1000, 1);
    GovNvmlCount := 2;
    GovBoard0Temp := 50;
    GovNvmlTemp := 50; // the added board, cool
    GovHandle0FailFrom := GovInits + 1; // new readers miss board 0
    g.Work(10000000, 1);
    CheckEqual(g.CoolWaits, 0, 'all cool');
    GovBoard0Temp := 92; // board 0 hot now
    g.Work(25000000, 1); // the count check: the renewal
    Check(g.CoolWaits >= 1, 'board 0 hot at the renewal: a cool-down');
  finally
    g.Free;
    GovNvmlCount := 1;
    GovBoard0Temp := 50;
    GovNvmlTemp := 50;
    GovHandle0FailFrom := 0;
  end;
  // a renewal after a missed poll: the old reader reads board 0 at 79 C and
  // board 1, the new one board 0 at 80 C only - the old reader is kept (two
  // boards), but the new reader's 80 C counts too
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovNvmlCount := 2;
    GovBoard0Temp := 79;
    GovNvmlTemp := 50;
    g.Work(1000, 1);
    CheckEqual(g.CoolWaits, 0, '79 C: no wait');
    GovMissBoard1 := 1;
    g.Work(35000000, 1); // the missed poll: the renewal is due
    GovHandleFail := true; // new readers get no board 1
    GovNewFrom := GovInits + 1;
    GovNewBoard0Temp := 80;
    g.Work(3000000, 1); // the renewal
    Check(g.CoolWaits >= 1, 'the rejected reader at 80 C: a cool-down');
  finally
    g.Free;
    GovNvmlCount := 1;
    GovBoard0Temp := 50;
    GovNvmlTemp := 50;
    GovMissBoard1 := 0;
    GovHandleFail := false;
    GovNewFrom := 0;
  end;
  // board 0 gave no temperature before the renewal and board 1 is added;
  // there the old reader reads board 0 at 92 C, the new one misses it and
  // reads board 1 (a tie, the new one kept): board 0 is known from then on
  // and holds the latch
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovNvmlTemp := 50;
    GovMissBoard0 := MaxInt; // board 0 not read at first
    g.Work(1000, 1);
    CheckEqual(g.GpuTemperature, -1, 'board 0 not read yet');
    GovNvmlCount := 2; // board 1 added, 50 C
    GovMissBoard0 := 0;
    GovBoard0Temp := 92;
    GovHandle0FailFrom := GovInits + 1; // new readers miss board 0
    g.Work(35000000, 1); // the renewal
    Check(g.CoolWaits >= 1, 'board 0 first seen hot: a cool-down');
    i := g.CoolWaits;
    g.Work(3000000, 1); // board 1 only
    CheckEqual(g.GpuTemperature, 50, 'the kept reader: board 1');
    Check(g.CoolWaits > i, 'board 0 known, not read: the cool-down goes on');
  finally
    g.Free;
    GovNvmlCount := 1;
    GovBoard0Temp := 50;
    GovNvmlTemp := 50;
    GovMissBoard0 := 0;
    GovHandle0FailFrom := 0;
  end;
  // a hot board 2 added, seen only by a partial new reader (the old reader,
  // two boards, is kept): a cool-down; board 2 removed before the next count
  // check - the old reader reads its two boards without a gap, but board 2
  // is known and unread: that asks for a renewal, whose complete new reader
  // forgets board 2, and the cool-down ends
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovNvmlCount := 2;
    GovBoard0Temp := 50;
    GovNvmlTemp := 50;
    g.Work(1000, 1);
    GovNvmlCount := 3;
    GovBoard2Temp := 92;
    GovHandle0FailFrom := GovInits + 1; // new readers: no board 0
    GovHandleFail := true; // and no board 1
    g.Work(10000000, 1);
    g.Work(25000000, 1); // the count check: the partial new reader of board 2
    Check(g.CoolWaits >= 1, 'board 2 hot: a cool-down');
    GovNvmlCount := 2; // board 2 removed
    GovBoard2Temp := 0;
    GovHandle0FailFrom := 0;
    GovHandleFail := false;
    g.Work(35000000, 1);
    g.Work(35000000, 1); // a renewal: the complete reader of boards 0 and 1
    i := g.CoolWaits;
    g.Work(3000000, 1);
    g.Work(3000000, 1);
    CheckEqual(g.CoolWaits, i, 'board 2 forgotten: no wait');
  finally
    g.Free;
    GovNvmlCount := 1;
    GovBoard2Temp := 0;
    GovHandle0FailFrom := 0;
    GovHandleFail := false;
  end;
  // three boards: 0 at 50 C, 1 never gives a temperature, 2 at 92 C; board 2
  // removed - a new reader lists boards 0 and 1 (board 1 still without a
  // temperature, so never a complete reading): the known board 2 is gone
  // from the list, forgotten, and the cool-down ends
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovNvmlCount := 3;
    GovBoard0Temp := 50;
    GovMissBoard1 := MaxInt;
    GovBoard2Temp := 92;
    g.Work(1000, 1);
    Check(g.CoolWaits >= 1, 'board 2 at 92 C: a cool-down');
    GovNvmlCount := 2;
    GovBoard2Gone := true;
    g.Work(35000000, 1);
    g.Work(35000000, 1); // a renewal: boards 0 and 1 listed
    i := g.CoolWaits;
    g.Work(3000000, 1);
    g.Work(3000000, 1);
    CheckEqual(g.GpuTemperature, 50, 'board 0 read');
    CheckEqual(g.CoolWaits, i, 'board 2 no longer listed: forgotten, no wait');
  finally
    g.Free;
    GovNvmlCount := 1;
    GovMissBoard1 := 0;
    GovBoard2Temp := 0;
    GovBoard2Gone := false;
  end;
  // two boards known by their PCI address, board 1 at 92 C stops giving its
  // temperature and the new readers lose the PCI addresses: the listing
  // cannot tell board 1 absent, it stays known, the cool-down goes on
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovNvmlCount := 2;
    GovBoard0Temp := 50;
    GovNvmlTemp := 92;
    g.Work(1000, 1);
    Check(g.CoolWaits >= 1, 'board 1 at 92 C: a cool-down');
    GovMissBoard1 := MaxInt;
    GovPciFail := true;
    g.Work(35000000, 1);
    g.Work(35000000, 1); // a renewal: boards listed by index only
    i := g.CoolWaits;
    g.Work(3000000, 1);
    g.Work(3000000, 1);
    CheckEqual(g.GpuTemperature, 50, 'board 0 read');
    Check(g.CoolWaits > i, 'board 1 not told absent: the cool-down goes on');
  finally
    g.Free;
    GovNvmlCount := 1;
    GovNvmlTemp := 50;
    GovMissBoard1 := 0;
    GovPciFail := false;
  end;
  // the first reader gets no PCI addresses (boards not told apart, so not
  // tracked), a later one does: board 1 (92 C) stops reading - it was never
  // known, its gap is a lost sensor: the cool-down ends (a known limit); it
  // reads again at 50 C - no wait
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovNvmlCount := 2;
    GovBoard0Temp := 50;
    GovNvmlTemp := 92;
    GovPciFail := true;
    g.Work(1000, 1);
    Check(g.CoolWaits >= 1, 'board 1 at 92 C: a cool-down');
    GovPciFail := false;
    GovMissBoard1 := MaxInt;
    g.Work(35000000, 1);
    g.Work(35000000, 1); // a renewal: boards listed with their PCI address
    g.Work(3000000, 1);
    i := g.CoolWaits;
    g.Work(3000000, 1);
    CheckEqual(g.CoolWaits, i, 'board 1 never told apart: the cool-down ends');
    GovMissBoard1 := 0;
    GovNvmlTemp := 50;
    g.Work(35000000, 1);
    g.Work(3000000, 1);
    i := g.CoolWaits;
    g.Work(3000000, 1);
    g.Work(3000000, 1);
    CheckEqual(g.CoolWaits, i, 'board 1 read again, cool: no wait');
  finally
    g.Free;
    GovNvmlCount := 1;
    GovNvmlTemp := 50;
    GovMissBoard1 := 0;
    GovPciFail := false;
  end;
  // board 2 (92 C) removed between the two samples of a renewal: the old
  // reader still reads it, the new one lists boards 0 and 1 - its reading
  // counts once, but it is not known any more: the cool-down ends at once
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovNvmlCount := 3;
    GovBoard0Temp := 50;
    GovNvmlTemp := 50;
    GovBoard2Temp := 92;
    g.Work(1000, 1);
    Check(g.CoolWaits >= 1, 'board 2 at 92 C: a cool-down');
    GovNvmlCount := 2; // the old reader's handle of board 2 still reads
    g.Work(35000000, 1); // the count check: the renewal
    GovBoard2Gone := true;
    i := g.CoolWaits;
    g.Work(3000000, 1);
    g.Work(3000000, 1);
    CheckEqual(g.GpuTemperature, 50, 'boards 0 and 1');
    CheckEqual(g.CoolWaits, i, 'board 2 not added back: no wait');
  finally
    g.Free;
    GovNvmlCount := 1;
    GovBoard2Temp := 0;
    GovBoard2Gone := false;
  end;
  // A (board 0) at 92 C, B (board 1) never a temperature, C (board 2) at
  // 50 C; A removed, B takes its index 0 - A's PCI address is not listed any
  // more: A is gone with all its forms, the cool-down ends
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovNvmlCount := 3;
    GovBoard0Temp := 92;
    GovMissBoard1 := MaxInt;
    GovBoard2Temp := 50;
    g.Work(1000, 1);
    Check(g.CoolWaits >= 1, 'A at 92 C: a cool-down');
    GovNvmlCount := 2;
    GovSlot[0] := 1;
    GovSlot[1] := 2;
    GovGoneMask := 1; // A removed
    g.Work(35000000, 1);
    g.Work(35000000, 1); // a renewal: B at index 0, C at index 1
    i := g.CoolWaits;
    g.Work(3000000, 1);
    g.Work(3000000, 1);
    CheckEqual(g.GpuTemperature, 50, 'C read');
    CheckEqual(g.CoolWaits, i, 'A gone, its index taken by B: no wait');
  finally
    g.Free;
    GovNvmlCount := 1;
    GovBoard0Temp := 50;
    GovMissBoard1 := 0;
    GovBoard2Temp := 0;
    GovSlot[0] := 0;
    GovSlot[1] := 1;
    GovGoneMask := 0;
  end;
  // three boards: board 0 never a temperature, board 1 at 92 C, board 2 at
  // 50 C; board 1 stops reading; then board 0 is removed and board 1 moves
  // to index 0: still known by its address, not read - the cool-down goes on
  // (board 2 at index 1 does not stand for it)
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovNvmlCount := 3;
    GovMissBoard0 := MaxInt;
    GovNvmlTemp := 92;
    GovBoard2Temp := 50;
    g.Work(1000, 1);
    Check(g.CoolWaits >= 1, 'board 1 at 92 C: a cool-down');
    GovMissBoard1 := MaxInt;
    g.Work(35000000, 1);
    g.Work(35000000, 1); // a renewal: board 1 not read
    GovNvmlCount := 2;
    GovSlot[0] := 1;
    GovSlot[1] := 2;
    GovGoneMask := 1; // board 0 removed
    g.Work(35000000, 1);
    g.Work(35000000, 1); // a renewal: board 1 at index 0, board 2 at index 1
    i := g.CoolWaits;
    g.Work(3000000, 1);
    CheckEqual(g.GpuTemperature, 50, 'board 2 read');
    Check(g.CoolWaits > i, 'board 1 known by its address: the cool-down goes on');
  finally
    g.Free;
    GovNvmlCount := 1;
    GovPciFail := false;
    GovMissBoard0 := 0;
    GovMissBoard1 := 0;
    GovNvmlTemp := 50;
    GovBoard2Temp := 0;
    GovSlot[0] := 0;
    GovSlot[1] := 1;
    GovGoneMask := 0;
  end;
  // board 1 (92 C) replaced in its slot by a board that gives no
  // temperature: the same PCI address, another UUID - the listing does not
  // have the hot board any more, its latch is not inherited: the cool-down
  // ends
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovUuidOn := true;
    GovNvmlCount := 2;
    GovBoard0Temp := 50;
    GovNvmlTemp := 92;
    g.Work(1000, 1);
    Check(g.CoolWaits >= 1, 'board 1 at 92 C: a cool-down');
    GovUuidGen[1] := 1;
    GovMissBoard1 := MaxInt;
    g.Work(35000000, 1);
    g.Work(35000000, 1); // a renewal: board 1 listed with another UUID
    g.Work(3000000, 1);
    i := g.CoolWaits;
    g.Work(3000000, 1);
    g.Work(3000000, 1);
    CheckEqual(g.GpuTemperature, 50, 'board 0 read');
    CheckEqual(g.CoolWaits, i, 'another UUID in the slot: no wait');
  finally
    g.Free;
    GovUuidOn := false;
    GovUuidGen[1] := 0;
    GovNvmlCount := 1;
    GovNvmlTemp := 50;
    GovMissBoard1 := 0;
  end;
  // board 1 (92 C) first known by its PCI address only; it stops reading and
  // a listing gives its UUID - learnt; then it is replaced in its slot by a
  // board without temperature and another UUID: no wait
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovNvmlCount := 2;
    GovBoard0Temp := 50;
    GovNvmlTemp := 92;
    g.Work(1000, 1);
    Check(g.CoolWaits >= 1, 'board 1 at 92 C: a cool-down');
    GovUuidOn := true;
    GovMissBoard1 := MaxInt;
    g.Work(35000000, 1);
    g.Work(35000000, 1); // a renewal: board 1 listed with its UUID
    g.Work(3000000, 1);
    i := g.CoolWaits;
    g.Work(3000000, 1);
    Check(g.CoolWaits > i, 'the UUID learnt, not read: the cool-down goes on');
    GovUuidGen[1] := 1;
    g.Work(35000000, 1);
    g.Work(35000000, 1); // a renewal: another UUID in the slot
    g.Work(3000000, 1);
    i := g.CoolWaits;
    g.Work(3000000, 1);
    g.Work(3000000, 1);
    CheckEqual(g.CoolWaits, i, 'replaced after its UUID was learnt: no wait');
  finally
    g.Free;
    GovUuidOn := false;
    GovUuidGen[1] := 0;
    GovNvmlCount := 1;
    GovNvmlTemp := 50;
    GovMissBoard1 := 0;
  end;
  // board 1 (92 C) moves to another PCI address; a renewal where both
  // readers read it keeps the new reader - the old reader's address does not
  // overwrite the new one; board 1 stops reading right after it and the next
  // listing gives no UUID: still known by its new address, the cool-down
  // goes on
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovUuidOn := true;
    GovNvmlCount := 2;
    GovBoard0Temp := 50;
    GovNvmlTemp := 92;
    g.Work(1000, 1);
    Check(g.CoolWaits >= 1, 'board 1 at 92 C: a cool-down');
    GovPciNewFrom := GovInits + 1; // the next readers: other addresses
    GovOnce1From := GovInits + 1; // board 1 read once by them, then not
    GovUuidOffFrom := GovInits + 2; // the reader after the next: no UUID
    GovMissBoard0 := 1; // a gap: the renewal is due
    g.Work(35000000, 1);
    g.Work(35000000, 1); // the renewal: both read both boards, the new kept
    Check(GovOnce1Reads > 0, 'board 1 read by the new reader');
    g.Work(35000000, 1);
    g.Work(35000000, 1); // a renewal: listed by address only
    g.Work(3000000, 1);
    i := g.CoolWaits;
    g.Work(3000000, 1);
    CheckEqual(g.GpuTemperature, 50, 'board 0 read');
    Check(g.CoolWaits > i, 'known by its new address: the cool-down goes on');
  finally
    g.Free;
    GovUuidOn := false;
    GovPciNewFrom := 0;
    GovOnce1From := 0;
    GovOnce1Reads := 0;
    GovUuidOffFrom := 0;
    GovNvmlCount := 1;
    GovNvmlTemp := 50;
    GovMissBoard0 := 0;
    GovMissBoard1 := 0;
  end;
  // A (92 C, UUID) alone; B (50 C, no UUID) added at A's old address, A
  // moves and stops reading; the listing has B first: A is found by its
  // UUID over the whole listing, not B by the address - the cool-down goes
  // on
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovUuidOn := true;
    GovUuidMask := 2; // B (board 1) gives no UUID
    GovNvmlTemp := 92; // A, alone
    g.Work(1000, 1);
    Check(g.CoolWaits >= 1, 'A at 92 C: a cool-down');
    GovNvmlCount := 2;
    GovNvmlTemp := 50; // B
    GovPciNum[0] := 2;
    GovPciNum[1] := 1;
    GovSlot[0] := 1;
    GovSlot[1] := 0;
    GovMissBoard0 := MaxInt;
    g.Work(35000000, 1);
    g.Work(35000000, 1); // a renewal: B listed first at A's old address
    g.Work(3000000, 1);
    i := g.CoolWaits;
    g.Work(3000000, 1);
    CheckEqual(g.GpuTemperature, 50, 'B read');
    Check(g.CoolWaits > i, 'A found by its UUID: the cool-down goes on');
  finally
    g.Free;
    GovUuidOn := false;
    GovUuidMask := 0;
    GovNvmlCount := 1;
    GovBoard0Temp := 50;
    GovNvmlTemp := 50;
    GovPciNum[0] := 1;
    GovPciNum[1] := 2;
    GovSlot[0] := 0;
    GovSlot[1] := 1;
    GovMissBoard0 := 0;
  end;
  // A (board 0, 92 C) moves to another address and stops reading; a renewal
  // lists A by its UUID but not board 1 (no handle): not every board, still
  // A learns its address; the next renewal lists all, without UUIDs - A known
  // by its new address, the cool-down goes on
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovUuidOn := true;
    GovNvmlCount := 2;
    GovBoard0Temp := 92;
    GovNvmlTemp := 50;
    g.Work(1000, 1);
    Check(g.CoolWaits >= 1, 'A at 92 C: a cool-down');
    GovPciNewFrom := GovInits + 1;
    GovHandleFailGen := GovInits + 1; // the next reader lists board 0 only
    GovUuidOffFrom := GovInits + 2; // the one after it gives no UUID
    GovMissBoard0 := MaxInt;
    g.Work(35000000, 1);
    g.Work(35000000, 1);
    g.Work(35000000, 1); // the two renewals
    Check(GovInits >= GovUuidOffFrom, 'both renewals done');
    g.Work(3000000, 1);
    i := g.CoolWaits;
    g.Work(3000000, 1);
    CheckEqual(g.GpuTemperature, 50, 'board 1 read');
    Check(g.CoolWaits > i, 'the address learnt from a partial listing: the cool-down goes on');
  finally
    g.Free;
    GovUuidOn := false;
    GovPciNewFrom := 0;
    GovHandleFailGen := 0;
    GovUuidOffFrom := 0;
    GovNvmlCount := 1;
    GovBoard0Temp := 50;
    GovMissBoard0 := 0;
  end;
  // A (board 1) first read at 92 C during a renewal by the old reader, which
  // has no UUIDs; the new reader lists A with its UUID, reads only board 0
  // (50 C) and is kept: A's new record takes the UUID of the listing; A is
  // replaced in its slot by an unreadable board with another UUID: no wait
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovNvmlCount := 2;
    GovBoard0Temp := 50;
    GovNvmlTemp := 92;
    GovMissBoard1 := 1; // the first reading misses A: the renewal is due
    g.Work(1000, 1);
    GovUuidOn := true; // the next readers give UUIDs
    GovMissBoard0 := 1; // the old reader misses board 0 in the renewal
    GovNew1MissFrom := GovInits + 1; // the new readers do not read A
    GovUuid1NewFrom := GovInits + 2; // A replaced before the next renewal
    g.Work(35000000, 1); // the renewal: old reads A, new reads board 0
    Check(g.CoolWaits >= 1, 'A at 92 C: a cool-down');
    g.Work(35000000, 1);
    g.Work(35000000, 1); // a renewal: another UUID in A's slot
    g.Work(3000000, 1);
    i := g.CoolWaits;
    g.Work(3000000, 1);
    g.Work(3000000, 1);
    CheckEqual(g.GpuTemperature, 50, 'board 0 read');
    CheckEqual(g.CoolWaits, i, 'A known by the UUID listed: replaced, no wait');
  finally
    g.Free;
    GovUuidOn := false;
    GovUuid1NewFrom := 0;
    GovNew1MissFrom := 0;
    GovNvmlCount := 1;
    GovNvmlTemp := 50;
    GovMissBoard0 := 0;
    GovMissBoard1 := 0;
  end;
  // board 1 (92 C) known by its PCI address only; it stops reading and the
  // renewal lists the same address with a 4-digit domain: the same board,
  // the cool-down goes on
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovNvmlCount := 2;
    GovBoard0Temp := 50;
    GovNvmlTemp := 92;
    g.Work(1000, 1);
    Check(g.CoolWaits >= 1, 'board 1 at 92 C: a cool-down');
    GovPciShortFrom := GovInits + 1;
    GovMissBoard1 := MaxInt;
    g.Work(35000000, 1);
    g.Work(35000000, 1); // a renewal: the short spelling
    Check(GovInits >= GovPciShortFrom, 'renewed');
    g.Work(3000000, 1);
    i := g.CoolWaits;
    g.Work(3000000, 1);
    CheckEqual(g.GpuTemperature, 50, 'board 0 read');
    Check(g.CoolWaits > i, 'the same address spelt otherwise: the cool-down goes on');
  finally
    g.Free;
    GovPciShortFrom := 0;
    GovNvmlCount := 1;
    GovNvmlTemp := 50;
    GovMissBoard1 := 0;
  end;
  // A (board 0, 92 C) and C known by UUID and PCI; a reader without UUIDs
  // takes over; A moves to another address and cools; the next renewal lists
  // both with UUIDs at their new addresses but reads only A, so the reader
  // without UUIDs (it reads both at their old addresses) is kept: its
  // readings still match the known boards, the cool-down ends
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovUuidOn := true;
    GovNvmlCount := 2;
    GovBoard0Temp := 92;
    GovNvmlTemp := 50;
    g.Work(1000, 1);
    Check(g.CoolWaits >= 1, 'A at 92 C: a cool-down');
    GovUuidOffFrom := GovInits + 1; // the next reader: no UUIDs
    GovUuidOnAgainFrom := GovInits + 2; // the ones after it: UUIDs again
    GovPciNewFrom := GovInits + 2; // ... and the new addresses
    GovNew1MissFrom := GovInits + 2; // ... and C not read
    GovMissBoard0 := 1; // a gap: the first renewal
    g.Work(35000000, 1);
    g.Work(35000000, 1);
    Check(GovInits >= GovUuidOffFrom, 'the reader without UUIDs');
    GovBoard0Temp := 50;
    GovMissBoard0 := 1; // a gap: the second renewal
    g.Work(35000000, 1);
    g.Work(35000000, 1);
    Check(GovInits >= GovUuidOnAgainFrom, 'the second renewal');
    g.Work(35000000, 1);
    i := g.CoolWaits;
    g.Work(3000000, 1);
    g.Work(3000000, 1);
    CheckEqual(g.GpuTemperature, 50, 'both at 50 C');
    CheckEqual(g.CoolWaits, i, 'the old addresses still known: no wait');
  finally
    g.Free;
    GovUuidOn := false;
    GovUuidOffFrom := 0;
    GovUuidOnAgainFrom := 0;
    GovPciNewFrom := 0;
    GovNew1MissFrom := 0;
    GovNvmlCount := 1;
    GovBoard0Temp := 50;
    GovMissBoard0 := 0;
  end;
  // A (92 C) alone at address 1; A moves to address 2 and stops reading, B
  // is added at address 1, listed first; a complete listing with UUIDs gives
  // address 1 to B: A forgets it; a later reader without UUIDs reads B at
  // address 1 - not A: the cool-down goes on
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovUuidOn := true;
    GovNvmlTemp := 92; // A, alone
    g.Work(1000, 1);
    Check(g.CoolWaits >= 1, 'A at 92 C: a cool-down');
    GovUuidOffFrom := GovInits + 2; // the reader after the next: no UUIDs
    GovNvmlCount := 2;
    GovNvmlTemp := 50; // B
    GovPciNum[0] := 2;
    GovPciNum[1] := 1;
    GovSlot[0] := 1;
    GovSlot[1] := 0;
    GovMissBoard0 := MaxInt;
    g.Work(35000000, 1);
    g.Work(35000000, 1);
    g.Work(35000000, 1); // the two renewals
    Check(GovInits >= GovUuidOffFrom, 'the reader without UUIDs');
    g.Work(3000000, 1);
    i := g.CoolWaits;
    g.Work(3000000, 1);
    CheckEqual(g.GpuTemperature, 50, 'B read');
    Check(g.CoolWaits > i, 'B at A''s old address is not A: the cool-down goes on');
  finally
    g.Free;
    GovUuidOn := false;
    GovUuidOffFrom := 0;
    GovNvmlCount := 1;
    GovNvmlTemp := 50;
    GovPciNum[0] := 1;
    GovPciNum[1] := 2;
    GovSlot[0] := 0;
    GovSlot[1] := 1;
    GovMissBoard0 := 0;
  end;
  // A (92 C) alone at address 1; B is added at address 1 and A moves to
  // address 2; the renewal reads A through the move (the old reader at the
  // old address, the new one at the new) - B's address is not A's; A stops
  // reading, a reader without UUIDs lists B first: not A, the cool-down goes
  // on
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovUuidOn := true;
    GovNvmlTemp := 92; // A, alone
    g.Work(1000, 1);
    Check(g.CoolWaits >= 1, 'A at 92 C: a cool-down');
    GovOnce0From := GovInits + 1; // the new readers read A once in all
    GovUuidOffFrom := GovInits + 2; // the reader after the next: no UUIDs
    GovNvmlCount := 2;
    GovBoard0Temp := 92; // A
    GovNvmlTemp := 50; // B
    GovPciNum[0] := 2;
    GovPciNum[1] := 1;
    GovSlot[0] := 1;
    GovSlot[1] := 0;
    g.Work(35000000, 1);
    g.Work(35000000, 1);
    g.Work(35000000, 1); // the two renewals
    Check(GovInits >= GovUuidOffFrom, 'the reader without UUIDs');
    Check(GovOnce0Reads > 1, 'A read once by the new reader');
    g.Work(3000000, 1);
    i := g.CoolWaits;
    g.Work(3000000, 1);
    CheckEqual(g.GpuTemperature, 50, 'B read');
    Check(g.CoolWaits > i, 'A read through the move, B is not A: the cool-down goes on');
  finally
    g.Free;
    GovUuidOn := false;
    GovUuidOffFrom := 0;
    GovOnce0From := 0;
    GovOnce0Reads := 0;
    GovNvmlCount := 1;
    GovNvmlTemp := 50;
    GovBoard0Temp := 50;
    GovPciNum[0] := 1;
    GovPciNum[1] := 2;
    GovSlot[0] := 0;
    GovSlot[1] := 1;
  end;
  // A (92 C) at address 1 and B at 2, known by UUID; a reader without UUIDs
  // takes over; both cool, A moves to 3 and B to 1; the next renewal lists
  // both with UUIDs but reads only A, so the reader without UUIDs is kept -
  // its links stay: both read, the cool-down ends
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovUuidOn := true;
    GovNvmlCount := 2;
    GovBoard0Temp := 92;
    GovNvmlTemp := 50;
    g.Work(1000, 1);
    Check(g.CoolWaits >= 1, 'A at 92 C: a cool-down');
    GovUuidOffFrom := GovInits + 1; // the next reader: no UUIDs
    GovUuidOnAgainFrom := GovInits + 2; // the ones after it: UUIDs again
    GovNew1MissFrom := GovInits + 2; // ... and B not read
    GovMissBoard0 := 1; // a gap: the first renewal
    g.Work(35000000, 1);
    g.Work(35000000, 1);
    Check(GovInits >= GovUuidOffFrom, 'the reader without UUIDs');
    GovBoard0Temp := 50;
    GovPciNum[0] := 3;
    GovPciNum[1] := 1;
    GovMissBoard0 := 1; // a gap: the second renewal
    g.Work(35000000, 1);
    g.Work(35000000, 1);
    Check(GovInits >= GovUuidOnAgainFrom, 'the second renewal');
    g.Work(35000000, 1);
    i := g.CoolWaits;
    g.Work(3000000, 1);
    g.Work(3000000, 1);
    CheckEqual(g.GpuTemperature, 50, 'both at 50 C');
    CheckEqual(g.CoolWaits, i, 'B at A''s old address, the old links kept: no wait');
  finally
    g.Free;
    GovUuidOn := false;
    GovUuidOffFrom := 0;
    GovUuidOnAgainFrom := 0;
    GovNew1MissFrom := 0;
    GovNvmlCount := 1;
    GovBoard0Temp := 50;
    GovMissBoard0 := 0;
    GovPciNum[0] := 1;
    GovPciNum[1] := 2;
  end;
  // Y (board 1) first read at 92 C by the discarded reader of a renewal; the
  // kept reader lists Y unread; Y cools and the kept reader reads it: linked
  // to the known board, not a second one - the cool-down ends (a short
  // wait, so no further renewal in between)
  s2 := s;
  s2.MaxCoolWaitMs := 2000;
  g := TFakeGovernor.Create(s2);
  try
    g.UseNvml := true;
    GovNvmlCount := 2;
    GovBoard0Temp := 50;
    GovNvmlTemp := 92;
    GovMissBoard1 := 1; // the first reading misses Y: the renewal is due
    g.Work(1000, 1);
    GovMissBoard0 := 1; // the old reader misses board 0 in the renewal
    GovNew1MissFrom := GovInits + 1; // the new reader does not read Y yet
    g.Work(35000000, 1); // the renewal: old reads Y, new reads board 0
    Check(g.CoolWaits >= 1, 'Y at 92 C: a cool-down');
    GovNvmlTemp := 50;
    GovNew1MissFrom := 0; // the kept reader reads Y now
    i := g.CoolWaits;
    g.Work(3000000, 1); // its first reading of Y
    CheckEqual(g.GpuTemperature, 50, 'both at 50 C');
    CheckEqual(g.CoolWaits, i, 'Y linked by the kept reader: no wait at once');
  finally
    g.Free;
    GovNew1MissFrom := 0;
    GovNvmlCount := 1;
    GovNvmlTemp := 50;
    GovMissBoard0 := 0;
    GovMissBoard1 := 0;
  end;
  // A and C known by UUID; B replaces A in its slot and a reader without
  // UUIDs links B to A's entry; a complete renewal with UUIDs drops A but
  // reads only C, the reader without UUIDs is kept - its link to A goes
  // too, B becomes known; B gets hot and stops reading: the cool-down goes
  // on
  s2 := s;
  s2.MaxCoolWaitMs := 2000;
  g := TFakeGovernor.Create(s2);
  try
    g.UseNvml := true;
    GovUuidOn := true;
    GovNvmlCount := 2;
    GovBoard0Temp := 50;
    GovNvmlTemp := 50;
    g.Work(1000, 1);
    GovUuidGen[0] := 1; // B in A's slot
    GovUuidOffFrom := GovInits + 1; // the next reader: no UUIDs
    GovUuidOnAgainFrom := GovInits + 2; // the ones after it: UUIDs again
    GovNew0MissFrom := GovInits + 2; // ... and B not read
    GovMissBoard0 := 1; // a gap: the first renewal
    g.Work(35000000, 1);
    g.Work(35000000, 1);
    Check(GovInits >= GovUuidOffFrom, 'the reader without UUIDs');
    GovMissBoard0 := 1; // a gap: the second renewal
    g.Work(35000000, 1);
    g.Work(3000000, 1);
    Check(GovInits >= GovUuidOnAgainFrom, 'the second renewal');
    GovBoard0Temp := 92;
    g.Work(3000000, 1);
    Check(g.CoolWaits >= 1, 'B at 92 C: a cool-down');
    GovMissBoard0 := MaxInt;
    i := g.CoolWaits;
    g.Work(3000000, 1);
    CheckEqual(g.GpuTemperature, 50, 'C read');
    Check(g.CoolWaits > i, 'B known, not read: the cool-down goes on');
  finally
    g.Free;
    GovUuidOn := false;
    GovUuidGen[0] := 0;
    GovUuidOffFrom := 0;
    GovUuidOnAgainFrom := 0;
    GovNew0MissFrom := 0;
    GovNvmlCount := 1;
    GovBoard0Temp := 50;
    GovMissBoard0 := 0;
  end;
  // the same, but B is hot before the second renewal and neither reader
  // reads it in that renewal: B takes the place of A's entry at once, the
  // cool-down goes on in the renewal call itself
  s2 := s;
  s2.MaxCoolWaitMs := 2000;
  g := TFakeGovernor.Create(s2);
  try
    g.UseNvml := true;
    GovUuidOn := true;
    GovNvmlCount := 2;
    GovBoard0Temp := 50;
    GovNvmlTemp := 50;
    g.Work(1000, 1);
    GovUuidGen[0] := 1; // B in A's slot
    GovUuidOffFrom := GovInits + 1; // the next reader: no UUIDs
    GovUuidOnAgainFrom := GovInits + 2; // the ones after it: UUIDs again
    GovMissBoard0 := 1; // a gap: the first renewal
    g.Work(35000000, 1);
    g.Work(35000000, 1);
    Check(GovInits >= GovUuidOffFrom, 'the reader without UUIDs');
    GovBoard0Temp := 92;
    g.Work(3000000, 1);
    Check(g.CoolWaits >= 1, 'B at 92 C: a cool-down');
    GovMissBoard0 := MaxInt; // B not read any more
    g.Work(3000000, 1);
    i := g.CoolWaits;
    g.Work(35000000, 1); // the renewal: only C read by both
    Check(GovInits >= GovUuidOnAgainFrom, 'the second renewal');
    CheckEqual(g.GpuTemperature, 50, 'C read');
    Check(g.CoolWaits > i, 'B in the place of A, not read: the cool-down goes on');
  finally
    g.Free;
    GovUuidOn := false;
    GovUuidGen[0] := 0;
    GovUuidOffFrom := 0;
    GovUuidOnAgainFrom := 0;
    GovNvmlCount := 1;
    GovBoard0Temp := 50;
    GovMissBoard0 := 0;
  end;
  // the reader in use raises in Sample: no exception out of the governor, a
  // gap - the renewal after the retry time reads the board (92 C): a
  // cool-down
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovNvmlTemp := 92;
    GovRaiseNext := true;
    g.Work(1000, 1);
    CheckEqual(g.GpuTemperature, -1, 'the raising reader: nothing read');
    Check(PosEx('sample failed', g.GpuNote) > 0, 'the note names it');
    CheckEqual(g.CoolWaits, 0, 'no reading: no cool-down');
    g.Work(35000000, 1); // the renewal
    CheckEqual(g.GpuTemperature, 92, 'the new reader reads');
    Check(g.CoolWaits >= 1, 'a cool-down');
  finally
    g.Free;
    GovRaiseNext := false;
    GovNvmlTemp := 50;
  end;
  // the same with a board selected that the reader does not list: the note
  // names the exception beside the lookup reason
  s2 := s;
  s2.GpuPciBusId := '00000000:09:00.0';
  g := TFakeGovernor.Create(s2);
  try
    g.UseNvml := true;
    GovRaiseNext := true;
    g.Work(1000, 1);
    CheckEqual(g.GpuTemperature, -1, 'nothing read');
    Check(PosEx('sample failed', g.GpuNote) > 0, 'the exception in the note');
  finally
    g.Free;
    GovRaiseNext := false;
  end;
  // A (board 0, 92 C) and B (board 1, 50 C); A removed: the reader in use
  // reads B only (a gap), the renewal's new reader lists B alone and raises
  // in Sample: its listing still tells A is gone - the cool reading frees the
  // latch (a short cool-down budget: its waits do not reach the next retry)
  s2 := s;
  s2.MaxCoolWaitMs := 2000;
  g := TFakeGovernor.Create(s2);
  try
    try
      g.UseNvml := true;
      GovNvmlCount := 2;
      GovBoard0Temp := 92;
      GovNvmlTemp := 50;
      g.Work(1000, 1);
      Check(g.CoolWaits >= 1, 'A at 92 C: a cool-down');
      GovNvmlCount := 1;
      GovSlot[0] := 1;
      GovGoneMask := 1; // A removed
      GovRaiseNext := true;
      i := GovInits;
      j := GovSampleRaises;
      k := 0;
      while (GovInits = i) and (k < 5) do
      begin
        g.Work(35000000, 1);
        inc(k);
      end;
      CheckEqual(GovInits, i + 1, 'one new reader');
      CheckEqual(GovSampleRaises, j + 1, 'its sample raised');
      i := GovInits;
      j := g.CoolWaits;
      g.Work(3000000, 1);
      CheckEqual(GovInits, i, 'no renewal since');
      CheckEqual(g.GpuTemperature, 50, 'B read');
      CheckEqual(g.CoolWaits, j, 'A gone by the listing: no wait');
    finally
      g.Free;
    end;
  finally
    GovRaiseNext := false;
    GovNvmlCount := 1;
    GovBoard0Temp := 50;
    GovNvmlTemp := 50;
    GovSlot[0] := 0;
    GovGoneMask := 0;
  end;
  // a renewal keeps the reader in use (it reads both boards, the new one
  // only board 0) and frees the new one, whose shutdown raises: the reading
  // (92 C) still counts, a cool-down
  g := TFakeGovernor.Create(s);
  try
    try
      g.UseNvml := true;
      GovNvmlCount := 2;
      GovBoard0Temp := 50;
      GovNvmlTemp := 50;
      g.Work(1000, 1);
      GovMissBoard0 := 1; // a gap: the renewal is due
      g.Work(3000000, 1);
      GovNvmlTemp := 92;
      GovNew1MissFrom := GovInits + 1; // the new reader does not read board 1
      GovShutdownRaise := true;
      i := GovInits;
      g.Work(35000000, 1); // the renewal: the new reader freed
      Check(GovInits > i, 'a new reader was made');
      Check(g.CoolWaits >= 1, 'the reading counts: a cool-down');
    finally
      g.Free; // its own reader's shutdown raises too: nothing escapes
    end;
  finally
    GovShutdownRaise := false;
    GovNew1MissFrom := 0;
    GovNvmlCount := 1;
    GovNvmlTemp := 50;
    GovMissBoard0 := 0;
  end;
  // the periodic count query raises: no exception out of the governor, the
  // reader in use is still read (92 C): a cool-down
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    g.Work(1000, 1);
    CheckEqual(g.CoolWaits, 0, '50 C: no cool-down');
    GovCountRaiseFrom := GovCountCalls + 1;
    GovNvmlTemp := 92;
    i := GovInits;
    g.Work(35000000, 1); // the count check raises
    Check(GovCountCalls >= GovCountRaiseFrom, 'the count was queried');
    CheckEqual(GovInits, i, 'a failed count is no change: no new reader');
    CheckEqual(g.GpuTemperature, 92, 'the reader in use read');
    Check(g.CoolWaits >= 1, 'a cool-down');
  finally
    g.Free;
    GovCountRaiseFrom := 0;
    GovNvmlTemp := 50;
  end;
  // the same with the same UUID (the board only stopped reading): still the
  // hot board, the cool-down goes on
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovUuidOn := true;
    GovNvmlCount := 2;
    GovBoard0Temp := 50;
    GovNvmlTemp := 92;
    g.Work(1000, 1);
    Check(g.CoolWaits >= 1, 'board 1 at 92 C: a cool-down');
    GovMissBoard1 := MaxInt;
    g.Work(35000000, 1);
    g.Work(35000000, 1); // a renewal: board 1 listed with its UUID
    g.Work(3000000, 1);
    i := g.CoolWaits;
    g.Work(3000000, 1);
    Check(g.CoolWaits > i, 'the same UUID, not read: the cool-down goes on');
  finally
    g.Free;
    GovUuidOn := false;
    GovNvmlCount := 1;
    GovNvmlTemp := 50;
    GovMissBoard1 := 0;
  end;
  // the new reader of a renewal cannot be created: the reading of the reader
  // in use (92 C) stands and sets the latch, no exception
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovNvmlTemp := 50;
    g.Work(1000, 1);
    GovNvmlCount := 2;
    GovBoard0Temp := 50;
    g.Work(10000000, 1);
    GovBoard0Temp := 92;
    g.FailNextReader := true;
    g.Work(25000000, 1); // the count check: the renewal fails to create
    Check(not g.FailNextReader, 'the renewal tried to create a reader');
    Check(g.CoolWaits >= 1, 'the reading in use stands: a cool-down');
  finally
    g.Free;
    GovNvmlCount := 1;
    GovBoard0Temp := 50;
  end;
  // the hot board removed: its handle fails, NVML reports one board - the
  // complete new reader starts the known boards anew, the cool-down can end
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovNvmlCount := 2;
    GovBoard0Temp := 50;
    GovNvmlTemp := 92;
    g.Work(1000, 1);
    Check(g.CoolWaits >= 1, 'board 1 at 92 C: a cool-down');
    GovNvmlCount := 1;
    GovStaleBefore := MaxInt; // the removed board's handle fails
    GovNvmlTemp := 50; // board 0, alone now
    g.Work(35000000, 1);
    g.Work(3000000, 1); // the renewal: one board, complete
    i := g.CoolWaits;
    g.Work(3000000, 1);
    g.Work(3000000, 1);
    CheckEqual(g.GpuTemperature, 50, 'board 0 alone');
    CheckEqual(g.CoolWaits, i, 'the removed board no longer known: no wait');
  finally
    g.Free;
    GovNvmlCount := 1;
    GovStaleBefore := 0;
    GovNvmlTemp := 50;
  end;
  // the driver fails at first, then a renewal enumerates the board but reads
  // no temperature: the note gives the newer reason, not the init error
  s.GpuPciBusId := '';
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovNvmlInit := 999;
    g.Work(1000, 1);
    Check(PosEx('init error 999', g.GpuNote) > 0, 'first: the init error');
    GovNvmlInit := 0;
    GovStaleBefore := MaxInt;
    GovNvmlCount := 2;
    GovBoard0Temp := 50;
    GovMissBoard0 := MaxInt; // board 0 gives no temperature either
    g.Work(35000000, 1);
    g.Work(3000000, 1);
    CheckEqual(g.GpuTemperature, -1, 'no temperature yet');
    CheckEqual(PosEx('init error', g.GpuNote), 0, 'the note is the newer reason');
  finally
    g.Free;
    GovNvmlInit := 0;
    GovStaleBefore := 0;
    GovNvmlCount := 1;
    GovMissBoard0 := 0;
  end;
  // the first reader cannot be created once: no reader is left half made,
  // the next read creates one
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    g.FailNextReader := true;
    try
      g.Work(1000, 1);
    except
      on ESynException do
        ; // the factory's raise may come through Account
    end;
    g.Work(3000000, 1); // the next sensor read
    CheckEqual(g.GpuTemperature, 50, 'a reader after a failed creation');
  finally
    g.Free;
  end;
  // the new reader reads once, then its handles fail: the reading that made
  // it take over is the governor's reading (not a second sample)
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovNvmlTemp := 70;
    GovInits := 0;
    FillCharFast(GovOnceReads, SizeOf(GovOnceReads), 0);
    g.Work(1000, 1);
    CheckEqual(g.GpuTemperature, 70, 'one board, 70 C');
    GovNvmlCount := 2;
    GovBoard0Temp := 70;
    GovOnceFrom := GovInits + 1;
    g.Work(10000000, 1);
    g.Work(25000000, 1); // the count check: a new reader takes over
    CheckEqual(GovInits, 2, 'the new reader');
    CheckEqual(g.GpuTemperature, 70, 'its first sample is the reading');
    CheckEqual(GovOnceReads[1] + GovOnceReads[2], 2, 'one sample of it');
  finally
    g.Free;
    GovNvmlCount := 1;
    GovBoard0Temp := 50;
    GovNvmlTemp := 50;
    GovOnceFrom := 0;
  end;
  // board 0 selected, board 1 never reads its temperature: the selected board
  // is read, the reader stays (no new init every 30 s for the other board)
  s.GpuPciBusId := '0000:01:00.0';
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovNvmlCount := 2;
    GovStaleBefore := MaxInt; // board 1 fails on every handle
    GovInits := 0;
    g.Work(1000, 1);
    g.Work(35000000, 1);
    g.Work(35000000, 1);
    CheckEqual(GovInits, 1, 'another board failing: one reader');
    CheckEqual(g.GpuTemperature, 50, 'the selected board read');
  finally
    g.Free;
    GovNvmlCount := 1;
    GovStaleBefore := 0;
    s.GpuPciBusId := '';
  end;
  // the same stale handle, but the new reader gets no handle for board 0: it
  // reads the hot board only - the older reader once read that board too,
  // yet only a reader reading it now may make the new one go
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovNvmlCount := 2;
    GovNvmlTemp := 50;
    g.Work(1000, 1);
    GovStaleBefore := GovInits + 1; // board 1 handles of this reader fail
    GovHandle0FailFrom := GovInits + 1; // new readers miss board 0
    GovNvmlTemp := 90;
    g.Work(35000000, 1); // the gap seen
    g.Work(3000000, 1); // the renewal: a partial reader of the hot board
    Check(g.CoolWaits >= 1, 'a partial new reader of the hot board: a cool-down');
    i := g.CoolWaits;
    g.Work(3000000, 1); // the next poll
    CheckEqual(g.GpuTemperature, 90, 'the reader of the hot board kept');
    Check(g.CoolWaits > i, 'the cool-down goes on');
  finally
    g.Free;
    GovNvmlCount := 1;
    GovStaleBefore := 0;
    GovHandle0FailFrom := 0;
    GovNvmlTemp := 50;
  end;
  // the selected board misses one poll, recovers, and the new reader of the
  // renewal does not start: the reader kept is read first and still counts
  s.GpuPciBusId := '0000:01:00.0';
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovNvmlTemp := 70;
    GovInits := 0;
    g.Work(1000, 1);
    CheckEqual(g.GpuTemperature, 70, 'the selected board, 70 C');
    GovMissBoard0 := 1;
    g.Work(35000000, 1); // the missed poll
    CheckEqual(g.GpuTemperature, -1, 'the missed poll');
    GovNvmlInit := 999; // the new reader will not start
    g.Work(3000000, 1); // the renewal
    CheckEqual(GovInits, 2, 'a new reader tried');
    CheckEqual(g.GpuTemperature, 70, 'the recovered reader kept');
  finally
    g.Free;
    GovMissBoard0 := 0;
    GovNvmlInit := 0;
    GovNvmlTemp := 50;
    s.GpuPciBusId := '';
  end;
  // no PCI address from NVML, no board selected: everything needed is read,
  // the reader stays (no new init every 30 s)
  g := TFakeGovernor.Create(s);
  try
    g.UseNvml := true;
    GovPciFail := true;
    GovInits := 0;
    g.Work(1000, 1);
    g.Work(35000000, 1);
    g.Work(35000000, 1);
    CheckEqual(GovInits, 1, 'no address needed: one reader');
  finally
    g.Free;
    GovPciFail := false;
  end;
  // GPU alone: 85 >= 80 waits, 78 is above the resume point 75, 74 below it;
  // the CPU sensor is never read
  s := LoadGovernorSettings(100);
  s.MaxGpuTempC := 80;
  g := TFakeGovernor.Create(s);
  try
    CheckEqual(g.Settings.ResumeGpuTempC, 75, 'GPU resume point 80 - 5');
    g.SetTemps([99]);
    g.SetGpuTemps([85, 78, 74]);
    g.Work(1000, 1);
    CheckEqual(g.CoolWaits, 1, 'GPU only: one cool-down');
    CheckEqual(g.Paused, 4000, 'GPU only: two steps');
    CheckEqual(g.GpuTemperature, 74, 'GPU temperature after the wait');
    CheckEqual(g.Reads, 0, 'no CPU threshold: CPU sensor not read');
    CheckEqual(g.Temperature, -1, 'no CPU temperature');
  finally
    g.Free;
  end;
  // a hot GPU beside a cool CPU still waits, and the other way round
  s := LoadGovernorSettings(100, 85);
  s.MaxGpuTempC := 80;
  g := TFakeGovernor.Create(s);
  try
    g.SetTemps([60]);
    g.SetGpuTemps([85, 85, 70]);
    g.Work(1000, 1);
    CheckEqual(g.Paused, 4000, 'hot GPU, cool CPU: waits');
    CheckEqual(g.Reads, g.GpuReads, 'both sensors read together');
  finally
    g.Free;
  end;
  s := LoadGovernorSettings(100, 85);
  s.MaxGpuTempC := 80;
  g := TFakeGovernor.Create(s);
  try
    g.SetTemps([90, 79]);
    g.SetGpuTemps([50]);
    g.Work(1000, 1);
    CheckEqual(g.Paused, 2000, 'hot CPU, cool GPU: waits');
  finally
    g.Free;
  end;
  // both stay hot: one budget for the combined wait, not one per source
  s := LoadGovernorSettings(100, 85);
  s.MaxGpuTempC := 80;
  s.MaxCoolWaitMs := 5000;
  g := TFakeGovernor.Create(s);
  try
    g.SetTemps([95, 70]);
    g.SetGpuTemps([95]);
    g.Work(1000, 1);
    CheckEqual(g.Paused, 5000, 'shared budget');
    CheckEqual(g.CoolWaits, 1, 'one wait');
  finally
    g.Free;
  end;
  // the GPU sensor lost while hot: its latch is cleared and the loss counted
  s := LoadGovernorSettings(100);
  s.MaxGpuTempC := 80;
  g := TFakeGovernor.Create(s);
  try
    g.SetGpuTemps([85, -1]);
    g.Work(1000, 1);
    CheckEqual(g.Paused, 2000, 'released at the first unreadable value');
    CheckEqual(g.SensorsLost, 1, 'loss counted');
    CheckEqual(g.GpuTemperature, -1, 'no GPU temperature');
    g.Work(3000000, 1);
    CheckEqual(g.Paused, 2000, 'no further wait');
    CheckEqual(g.SensorsLost, 1, 'counted once');
  finally
    g.Free;
  end;
  // a second worker arriving during the wait: B ends its wait hot, the next
  // unit of A waits without a fresh read
  s := LoadGovernorSettings(100);
  s.MaxGpuTempC := 80;
  s.MaxCoolWaitMs := 2000;
  g := TFakeGovernor.Create(s);
  try
    g.SetGpuTemps([60]);
    g.Work(1000, 1);
    CheckEqual(g.Paused, 0, 'cool GPU: no wait');
    g.SetGpuTemps([95]);
    g.CoolDown;
    CheckEqual(g.Paused, 2000, 'B waited its budget');
    g.Work(1000, 1);
    CheckEqual(g.Paused, 4000, 'A waits too: the GPU latch is shared');
  finally
    g.Free;
  end;
  // heuristic: off while the GPU sensor is in charge, back once it is lost -
  // unless the CPU threshold is set and readable
  s := LoadGovernorSettings(100);
  s.MaxGpuTempC := 80;
  s.WindowSeconds := 1;
  g := TFakeGovernor.Create(s);
  try
    g.SetGpuTemps([60]);
    for i := 1 to 20 do
      g.Work(100000, 100);
    for i := 1 to 40 do
      g.Work(100000, 10);
    CheckEqual(g.EffectiveDuty, 100, 'GPU sensor in charge: heuristic off');
  finally
    g.Free;
  end;
  s := LoadGovernorSettings(100);
  s.MaxGpuTempC := 80;
  s.WindowSeconds := 1;
  s.TempCheckMs := 100;
  g := TFakeGovernor.Create(s);
  try
    g.SetGpuTemps([60, -1]);
    for i := 1 to 20 do
      g.Work(100000, 100);
    for i := 1 to 40 do
      g.Work(100000, 10);
    Check(g.EffectiveDuty < 100, 'GPU sensor lost: heuristic back');
  finally
    g.Free;
  end;
  s := LoadGovernorSettings(100, 85);
  s.MaxGpuTempC := 80;
  s.WindowSeconds := 1;
  s.TempCheckMs := 100;
  g := TFakeGovernor.Create(s);
  try
    g.SetTemps([60]);
    g.SetGpuTemps([60, -1]);
    for i := 1 to 20 do
      g.Work(100000, 100);
    for i := 1 to 40 do
      g.Work(100000, 10);
    CheckEqual(g.EffectiveDuty, 100, 'GPU lost, CPU sensor in charge: heuristic off');
  finally
    g.Free;
  end;
  // normalization of the GPU resume point
  s := LoadGovernorSettings(100);
  s.MaxGpuTempC := 80;
  s.ResumeGpuTempC := 90;
  g := TFakeGovernor.Create(s);
  try
    CheckEqual(g.Settings.ResumeGpuTempC, 75, 'GPU resume point corrected');
  finally
    g.Free;
  end;
  s := LoadGovernorSettings(100);
  s.MaxGpuTempC := 3;
  g := TFakeGovernor.Create(s);
  try
    CheckEqual(g.Settings.ResumeGpuTempC, 1, 'GPU resume point at least 1');
  finally
    g.Free;
  end;
  // the defaults over a populated record: every field set again
  s.GpuPciBusId := '0000:01:00.0';
  s.MaxGpuTempC := 7;
  s.ResumeGpuTempC := 5;
  s := LoadGovernorSettings(50);
  CheckEqual(s.GpuPciBusId, '', 'defaults: no board selected');
  CheckEqual(s.MaxGpuTempC, 0, 'defaults: no GPU threshold');
  CheckEqual(s.ResumeGpuTempC, 0, 'defaults: no GPU resume point');
  CheckEqual(s.DutyPercent, 50, 'defaults: duty');
  // the board selection of the default reader
  FillCharFast(smp, SizeOf(smp), 0);
  CheckEqual(GpuTempOf(smp, '', why), -1, 'no board');
  CheckEqual(why, 'no board');
  SetLength(smp.Gpus, 3);
  smp.Gpus[0].PciBusId := '00000000:01:00.0';
  smp.Gpus[0].Has := [tvGpuTemp];
  smp.Gpus[0].TempC := 50;
  smp.Gpus[1].PciBusId := '00000000:02:00.0';
  smp.Gpus[1].Has := [tvGpuTemp];
  smp.Gpus[1].TempC := 70;
  smp.Gpus[2].PciBusId := '00000000:03:00.0';
  smp.Gpus[2].TempC := 99; // not read: does not count
  CheckEqual(GpuTempOf(smp, '', why), 70, 'the hottest board read');
  CheckEqual(GpuTempOf(smp, '0000:01:00.0', why), 50, 'the selected board');
  CheckEqual(GpuTempOf(smp, '0000:03:00.0', why), -1, 'selected board unread');
  CheckEqual(why, 'no temperature of the board');
  smp.Missing := 'gpu 2 temperature: error 999';
  GpuTempOf(smp, '0000:03:00.0', why);
  CheckEqual(why, 'no temperature of the board (gpu 2 temperature: error 999)',
    'the reason of the sample appended');
  CheckEqual(GpuTempOf(smp, '0000:01:00.0', why), 50, 'read beside a failure');
  CheckEqual(why, '', 'the failure of another board: no reason');
  CheckEqual(GpuTempOf(smp, '0000:09:00.0', why), -1, 'no such board');
  Check(why <> '', 'reason given');
  CheckEqual(GpuTempOf(smp, 'nonsense', why), -1, 'malformed address');
  smp.Gpus[0].Has := [];
  smp.Gpus[1].Has := [];
  CheckEqual(GpuTempOf(smp, '', why), -1, 'no board read');
  Check(PosEx('no board temperature', why) = 1, 'reason: no board temperature');
end;

procedure TTestLoadGovernor.ThroughputHeuristic;
var
  g: TFakeGovernor;
  s: TLoadGovernorSettings;
  i: integer;
begin
  s := LoadGovernorSettings(100);
  s.WindowSeconds := 1;
  g := TFakeGovernor.Create(s);
  try
    // fast windows: 1000 units per busy second (10 units of 0.1 s per window)
    for i := 1 to 20 do
      g.Work(100000, 100);
    CheckEqual(g.EffectiveDuty, 100, 'steady: full duty');
    // one slow window alone changes nothing
    for i := 1 to 10 do
      g.Work(100000, 50);
    CheckEqual(g.EffectiveDuty, 100, 'one slow window: no change');
    // a second one in a row lowers the duty by 10
    for i := 1 to 10 do
      g.Work(100000, 50);
    CheckEqual(g.EffectiveDuty, 90, 'two slow windows: duty 90');
    // recovered windows raise it again, 5 per window, up to the setting
    for i := 1 to 10 do
      g.Work(100000, 100);
    CheckEqual(g.EffectiveDuty, 95, 'recovering: 95');
    for i := 1 to 30 do
      g.Work(100000, 100);
    CheckEqual(g.EffectiveDuty, 100, 'recovered: 100');
    // a lasting drop goes down to 25 at most
    for i := 1 to 400 do
      g.Work(100000, 10);
    CheckEqual(g.EffectiveDuty, 25, 'floor of 25');
    Check(g.DutyChanges > 0, 'duty changes counted');
  finally
    g.Free;
  end;
  // the floor never raises a configured duty below it
  s := LoadGovernorSettings(10);
  s.WindowSeconds := 1;
  g := TFakeGovernor.Create(s);
  try
    for i := 1 to 20 do
      g.Work(100000, 100);
    for i := 1 to 100 do
      g.Work(100000, 10);
    CheckEqual(g.EffectiveDuty, 10, 'duty 10 stays 10');
  finally
    g.Free;
  end;
  // one fast outlier window, then a normal rate: the reference ages, the
  // duty comes back instead of staying throttled for good
  s := LoadGovernorSettings(100);
  s.WindowSeconds := 1;
  g := TFakeGovernor.Create(s);
  try
    for i := 1 to 10 do
      g.Work(100000, 200);
    for i := 1 to 800 do
      g.Work(100000, 100);
    CheckEqual(g.EffectiveDuty, 100, 'outlier forgotten');
  finally
    g.Free;
  end;
  // with a readable sensor and a threshold, the heuristic stays out
  s := LoadGovernorSettings(100, 85);
  s.WindowSeconds := 1;
  g := TFakeGovernor.Create(s);
  try
    g.SetTemps([60]);
    for i := 1 to 20 do
      g.Work(100000, 100);
    for i := 1 to 40 do
      g.Work(100000, 10);
    CheckEqual(g.EffectiveDuty, 100, 'sensor in charge: heuristic off');
  finally
    g.Free;
  end;
  // no sensor reading: the heuristic lowers the duty; then the sensor reads
  // (cool): the threshold rules, the configured duty is back although the
  // rate stays low
  s := LoadGovernorSettings(100, 85);
  s.WindowSeconds := 1;
  g := TFakeGovernor.Create(s);
  try
    g.SetTemps([-1]);
    for i := 1 to 20 do
      g.Work(100000, 100);
    for i := 1 to 20 do
      g.Work(100000, 50);
    CheckEqual(g.EffectiveDuty, 90, 'no sensor: the heuristic lowered it');
    g.SetTemps([50]);
    for i := 1 to 20 do
      g.Work(100000, 50);
    CheckEqual(g.EffectiveDuty, 100, 'sensor back: the configured duty');
  finally
    g.Free;
  end;
  // switched off
  s := LoadGovernorSettings(100);
  s.WindowSeconds := 1;
  s.ThroughputHeuristic := false;
  g := TFakeGovernor.Create(s);
  try
    for i := 1 to 20 do
      g.Work(100000, 100);
    for i := 1 to 40 do
      g.Work(100000, 10);
    CheckEqual(g.EffectiveDuty, 100, 'heuristic off');
  finally
    g.Free;
  end;
end;

procedure TTestLoadGovernor.AbortEndsPauses;
var
  g: TFakeGovernor;
begin
  g := TFakeGovernor.Create(LoadGovernorSettings(50));
  try
    g.Work(10000, 1);
    CheckEqual(g.Paused, 10, 'before Abort: paused');
    g.Abort;
    Check(g.Aborted, 'Aborted');
    g.Work(10000, 1);
    CheckEqual(g.Paused, 10, 'after Abort: no further pause');
  finally
    g.Free;
  end;
end;

procedure TTestLoadGovernor.GovernedEmbedder;
var
  fake: TFakeEmbedder;
  inner, emb: IEmbedder;
  gov: TFakeGovernor;
  wrapper: TGovernedEmbedder;
  v: TLlmEmbedding;
  vs: TLlmEmbeddingDynArray;
  texts: TRawUtf8DynArray;
  i: integer;
  raised: boolean;
begin
  fake := TFakeEmbedder.Create;
  inner := fake;
  gov := TFakeGovernor.Create(LoadGovernorSettings(100));
  wrapper := TGovernedEmbedder.Create(inner, gov); // owns gov
  emb := wrapper;
  v := emb.Embed('abc');
  CheckUtf8((length(v) = 2) and (v[0] = 3), 'Embed passes through', []);
  // a batch of 5 in slices of 2: three inner calls, results in order
  wrapper.BatchSlice := 2;
  SetLength(texts, 5);
  for i := 0 to 4 do
    texts[i] := RawUtf8(StringOfChar('x', i + 1));
  vs := emb.EmbedBatch(texts);
  CheckEqual(fake.BatchCalls, 3, 'three slices');
  CheckEqual(length(vs), 5, 'five vectors');
  for i := 0 to 4 do
    CheckUtf8(vs[i][0] = i + 1, 'vector % in order', [i]);
  CheckUtf8(emb.Model = 'fake', 'Model passes through', []);
  // a failing text is still accounted for
  raised := false;
  try
    emb.Embed('boom');
  except
    on E: ESynException do
      raised := true;
  end;
  Check(raised, 'inner exception passes through');
  CheckEqual(gov.fWinUnits, 3 + 15 + 4, 'every unit accounted, the failed one too');
  emb := nil; // frees the governor too
  // nil inner: refused, and the handed-over governor is not leaked
  raised := false;
  try
    TGovernedEmbedder.Create(nil, TLoadGovernor.Create(LoadGovernorSettings));
  except
    on E: ESynException do
      raised := true;
  end;
  Check(raised, 'nil inner refused');
end;

procedure TTestLoadGovernor.SensorTree;
var
  root, chip: TFileName;
  {$ifdef FPC}
  {$ifdef OSPOSIX}
  link: TFileName;
  {$endif OSPOSIX}
  {$endif FPC}
begin
  root := TemporaryFileName + '.sys' + PathDelim;
  try
    // nothing at all
    CheckEqual(ReadCpuTemperatureIn(root), -1, 'empty tree');
    // a foreign chip only: ignored
    WriteSys(root, 'class/hwmon/hwmon0/name', 'acpitz');
    WriteSys(root, 'class/hwmon/hwmon0/temp1_input', '90000');
    CheckEqual(ReadCpuTemperatureIn(root), -1, 'foreign chip ignored');
    // the thermal zone fallback
    WriteSys(root, 'class/thermal/thermal_zone3/type', 'x86_pkg_temp');
    WriteSys(root, 'class/thermal/thermal_zone3/temp', '61000');
    CheckEqual(ReadCpuTemperatureIn(root), 61, 'thermal zone');
    // the zone counts beside hwmon too (the hottest wins): 0 C from here on,
    // so the hwmon cases below decide
    WriteSys(root, 'class/thermal/thermal_zone3/temp', '0');
    // coretemp beyond hwmon31: the package value, not the hottest core
    chip := 'class/hwmon/hwmon40/';
    WriteSys(root, chip + 'name', 'coretemp');
    WriteSys(root, chip + 'temp1_input', '52400');
    WriteSys(root, chip + 'temp1_label', 'Package id 0');
    WriteSys(root, chip + 'temp2_input', '60000');
    WriteSys(root, chip + 'temp2_label', 'Core 0');
    CheckEqual(ReadCpuTemperatureIn(root), 52, 'coretemp package');
    // no package value: the hottest of all inputs, also past temp64
    DirectoryDeleteAll(root + Sys(chip));
    WriteSys(root, chip + 'name', 'coretemp');
    WriteSys(root, chip + 'temp2_input', '50000');
    WriteSys(root, chip + 'temp65_input', '92000');
    WriteSys(root, chip + 'temp65_label', 'Core 63');
    WriteSys(root, chip + 'temp7_input.bak', '99000');
    WriteSys(root, chip + 'tempx_input', '98000');
    CheckEqual(ReadCpuTemperatureIn(root), 92, 'temp65 read, other files not');
    // a value that is not only digits is no reading
    WriteSys(root, chip + 'temp65_input', '95000junk');
    CheckEqual(ReadCpuTemperatureIn(root), 50, 'temp65 with a tail: not read');
    WriteSys(root, chip + 'temp65_input', '95000' + #0);
    CheckEqual(ReadCpuTemperatureIn(root), 50, 'temp65 with a zero byte: not read');
    WriteSys(root, chip + 'temp65_input', '95000' + #10);
    CheckEqual(ReadCpuTemperatureIn(root), 95, 'temp65 with a line end: read');
    WriteSys(root, chip + 'temp65_input', '95000junk');
    // two sockets: a cool package on one, a hot core on the other (its
    // package unreadable): the hot socket counts
    DirectoryDeleteAll(root + Sys(chip));
    WriteSys(root, chip + 'name', 'coretemp');
    WriteSys(root, chip + 'temp1_input', '52000');
    WriteSys(root, chip + 'temp1_label', 'Package id 0');
    WriteSys(root, 'class/hwmon/hwmon41/name', 'coretemp');
    WriteSys(root, 'class/hwmon/hwmon41/temp1_label', 'Package id 1');
    WriteSys(root, 'class/hwmon/hwmon41/temp2_input', '92000');
    WriteSys(root, 'class/hwmon/hwmon41/temp2_label', 'Core 0');
    CheckEqual(ReadCpuTemperatureIn(root), 92, 'the hot socket');
    // an implausible value on the cool socket: not read, the hot one counts
    WriteSys(root, chip + 'temp1_input', '4294967321000');
    CheckEqual(ReadCpuTemperatureIn(root), 92, 'an oversized value: not read');
    // the bounds: 200 C read, just above not; 0 C read
    WriteSys(root, 'class/hwmon/hwmon41/temp2_input', '200000');
    CheckEqual(ReadCpuTemperatureIn(root), 200, '200 C: read');
    WriteSys(root, 'class/hwmon/hwmon41/temp2_input', '200001');
    WriteSys(root, chip + 'temp1_input', '0');
    CheckEqual(ReadCpuTemperatureIn(root), 0, '200.001 C: not read (0 C beside it)');
    WriteSys(root, 'class/hwmon/hwmon41/temp2_input', '0');
    CheckEqual(ReadCpuTemperatureIn(root), 0, '0 C: read');
    // socket B's hwmon unreadable, its package zone hot: the zone counts
    // beside socket A's cool package
    WriteSys(root, chip + 'temp1_input', '52000');
    WriteSys(root, 'class/hwmon/hwmon41/temp2_input', 'none');
    WriteSys(root, 'class/thermal/thermal_zone3/temp', '92000');
    CheckEqual(ReadCpuTemperatureIn(root), 92, 'the hot socket by its zone');
    // socket B with no hwmon entry at all, only its zone: the same
    DirectoryDeleteAll(root + Sys('class/hwmon/hwmon41/'));
    CheckEqual(ReadCpuTemperatureIn(root), 92, 'a socket by its zone only');
    WriteSys(root, 'class/thermal/thermal_zone3/temp', '0');
    // and in a thermal zone
    WriteSys(root, 'class/thermal/thermal_zone3/temp', '4294967321000');
    DirectoryDeleteAll(root + Sys(chip));
    DirectoryDeleteAll(root + Sys('class/hwmon/hwmon41/'));
    CheckEqual(ReadCpuTemperatureIn(root), -1, 'an oversized zone: not read');
    WriteSys(root, 'class/thermal/thermal_zone3/temp', '0');
    DirectoryDeleteAll(root + Sys('class/hwmon/hwmon41/'));
    // k10temp: Tdie preferred over the offset Tctl
    DirectoryDeleteAll(root + Sys(chip));
    chip := 'class/hwmon/hwmon2/';
    WriteSys(root, chip + 'name', 'k10temp');
    WriteSys(root, chip + 'temp1_input', '75000');
    WriteSys(root, chip + 'temp1_label', 'Tctl');
    WriteSys(root, chip + 'temp2_input', '55000');
    WriteSys(root, chip + 'temp2_label', 'Tdie');
    CheckEqual(ReadCpuTemperatureIn(root), 55, 'k10temp Tdie');
    {$ifdef FPC}
    {$ifdef OSPOSIX}
    // sysfs links its hwmon folders: the scan follows them
    DirectoryDeleteAll(root + Sys(chip));
    WriteSys(root, 'devices/cpu0/hwmon/name', 'coretemp');
    WriteSys(root, 'devices/cpu0/hwmon/temp1_input', '47000');
    link := root + 'class/hwmon/hwmon5';
    Check(fpSymlink(pchar(root + 'devices/cpu0/hwmon'), pchar(link)) = 0, 'symlink');
    CheckEqual(ReadCpuTemperatureIn(root), 47, 'linked hwmon folder');
    {$endif OSPOSIX}
    {$endif FPC}
  finally
    DirectoryDeleteAll(root);
    RemoveDir(root);
  end;
end;

procedure TTestLoadGovernor.CpuTemperature;
var
  t, i, seen: integer;
  f: TFileName;
begin
  // whatever the machine exposes: -1 or a plausible value
  t := ReadCpuTemperature;
  CheckUtf8((t = -1) or ((t >= 0) and (t <= 200)), 'temperature % plausible', [t]);
  if t < 0 then
    AddConsole('no CPU temperature readable here')
  else
    AddConsole('CPU temperature: % C', [t]);
  // the real sysfs: every hwmon chip has a name - read past its 4096-byte size
  seen := 0;
  for i := 0 to 15 do
  begin
    f := '/sys/class/hwmon/hwmon' + IntToStr(i) + '/name';
    if not FileExists(f) then
      continue;
    inc(seen);
    CheckUtf8(SysFileText(f) <> '', 'sysfs % read', [f]);
  end;
  if seen = 0 then
    AddConsole('no /sys/class/hwmon here');
end;

end.
