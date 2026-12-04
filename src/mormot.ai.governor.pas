/// LandrixAI - a load governor for bulk embedding (or any bulk CPU work)
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - a first indexing of millions of texts keeps every core busy for hours;
//   TLoadGovernor paces such a job without touching fans or power limits (they
//   stay with firmware and BIOS):
//   - a duty cycle: after each unit of work, pause in proportion to its busy time
//     (DutyPercent = 80 keeps each worker busy about 80 % of the wall time)
//   - a temperature threshold where a sensor is readable (Linux hwmon, also
//     inside a container): at MaxTempC the job waits until ResumeTempC, at most
//     MaxCoolWaitMs per wait
//   - the same for the GPU (NVML, see mormot.ai.telemetry): at MaxGpuTempC the
//     job waits until ResumeGpuTempC; one latch per source, a worker waits while
//     either is set, both share the one wait budget
//   - while no threshold is active (none set, or no sensor readable), a
//     heuristic on the throughput: work units per busy second, window by window,
//     against a reference that slowly ages; a lasting drop - throttling, or just
//     competing load or a different mix of texts - lowers the duty cycle, a
//     recovery raises it again. A heuristic, not a measurement
// - pauses happen outside the lock, so workers sharing a governor pause side by
//   side; Abort ends every pause at once (e.g. on shutdown)
// - TGovernedEmbedder wraps any IEmbedder: a bulk job uses the wrapped one,
//   interactive callers keep the plain one
// - the clock, the pause and the sensor are virtual methods: tests run the whole
//   logic on a fake clock
unit mormot.ai.governor;

{
  *****************************************************************************

    - TLoadGovernor: duty cycle, CPU and GPU temperature thresholds, throughput
      heuristic
    - TGovernedEmbedder: an IEmbedder paced by a TLoadGovernor
    - ReadCpuTemperature: the CPU temperature where the OS exposes it

  *****************************************************************************
}

interface

{$I mormot.defines.inc}

uses
  sysutils,
  mormot.core.base,
  mormot.core.os,
  mormot.core.text,
  mormot.ai.llm.types,
  mormot.ai.embeddings,
  mormot.ai.telemetry;

type
  /// how a TLoadGovernor paces a job
  TLoadGovernorSettings = record
    /// share of the wall time each worker may compute, 1..100 (100 = no pause)
    DutyPercent: integer;
    /// wait from this CPU temperature on (degrees Celsius), 0 = no threshold
    MaxTempC: integer;
    /// ... until the temperature is down to this one (0 = MaxTempC - 5)
    ResumeTempC: integer;
    /// wait from this GPU temperature on (degrees Celsius), 0 = no threshold
    MaxGpuTempC: integer;
    /// ... until the GPU temperature is down to this one (0 = MaxGpuTempC - 5)
    ResumeGpuTempC: integer;
    /// the board whose temperature counts, as a PCI bus id such as
    // '0000:01:00.0' ('' = the hottest board)
    GpuPciBusId: RawUtf8;
    /// longest single wait for the temperatures, in ms (0 = never wait)
    MaxCoolWaitMs: integer;
    /// read the sensors at most this often, in ms (also the step of a wait)
    TempCheckMs: integer;
    /// lower the duty cycle on a lasting throughput drop - used only while no
    // temperature threshold is active (none set, or no sensor readable)
    ThroughputHeuristic: boolean;
    /// the length of one throughput window, in busy seconds
    WindowSeconds: integer;
  end;

  /// paces a bulk job: call Account after every unit of work
  // - thread-safe: several workers may share one governor; each pauses for its
  // own work, side by side
  TLoadGovernor = class
  protected
    fSettings: TLoadGovernorSettings;
    fLock: TOSLightLock;
    fAborted: boolean;
    fDuty: integer;
    fDebtUs: Int64;
    fTemp, fGpuTemp: integer;
    fTempAt: Int64; // the last read of the selected sensors, both together
    fSensor, fGpuSensor: integer; // -1 unknown yet, 0 none, 1 readable
    // too hot, one latch per source: set at the maximum, cleared at the resume
    // point - shared by all workers, so a worker arriving between two sensor
    // reads waits too
    fCpuHot, fGpuHot: boolean;
    fSensorsLost: integer;
    fGpuReader: TTelemetry;
    fGpuReaderAt: Int64; // NowUs when fGpuReader was created or renewed
    // no board selected: the boards that gave a temperature so far (each with
    // its forms: 'uuid ...', 'pci ...', and an id), the link of each board of
    // fGpuReader to its known board (the id, 0 when none), and whether the
    // last reading missed one of them
    fGpuKnown: array of TRawUtf8DynArray;
    fGpuKnownId: TIntegerDynArray;
    fGpuNextId: integer;
    fGpuMap: TIntegerDynArray;
    fGpuIncomplete: boolean;
    fGpuCountAt: Int64; // NowUs when its board count was checked last
    fGpuReaderFailed: boolean; // its last sample read nothing or named a gap
    fGpuReaderNote: RawUtf8;
    fPausedUs: Int64;
    fCoolWaits: integer;
    fDutyChanges: integer;
    fWinBusyUs, fWinUnits: Int64;
    fRefRate: double;
    fSlowWindows: integer;
    procedure Heuristic(aBusyUs, aUnits: Int64);
    procedure ResetHeuristic;
    /// read the selected sensors into the shared state (fLock held): the
    // hysteresis lives here only, so every read - fresh or during a wait, by
    // any worker - leaves the same verdict for all of them
    procedure ReadSensors;
    /// ReadSensors if TempCheckMs has passed since the last read (fLock held)
    procedure RefreshSensors;
    /// a threshold is set and its sensor readable (fLock held)
    function ThresholdActive: boolean;
    /// either latch is set (fLock held)
    function AnyHot: boolean;
    procedure CoolDown;
    /// sleep aMs, in slices, until done or aborted
    procedure Wait(aMs: Int64);
    /// the clock in microseconds - virtual for tests
    function NowUs: Int64; virtual;
    /// pause the calling thread (at most a few seconds) - virtual for tests
    procedure Pause(aMs: integer); virtual;
    /// the CPU temperature in degrees Celsius, -1 if unknown - virtual for tests
    function ReadTempC: integer; virtual;
    /// the GPU temperature in degrees Celsius, -1 if unknown - virtual for tests
    // - default: an owned TTelemetry reading tvGpuTemp, the board at GpuPciBusId
    // or else the hottest one
    function ReadGpuTempC: integer; virtual;
    /// the reader of the default ReadGpuTempC - virtual for tests
    function NewGpuReader: TTelemetry; virtual;
    /// the known boards after a reading (none selected): a new reader (aBoth,
    // its sample aListing) links its boards to the known boards; a listing of
    // every board present (aListed) drops the boards it lacks; fGpuIncomplete
    // when a known board is not read in aKept (the new reader's sample when
    // aFreshKept); the boards read are learnt
    procedure UpdateKnownGpus(const aKept, aOther, aListing: TTelemetrySample;
      aBoth, aListed, aFreshKept: boolean);
  public
    /// a governor with these settings
    constructor Create(const aSettings: TLoadGovernorSettings);
    destructor Destroy; override;
    /// one unit of work took aBusyUs microseconds and did aUnits units (texts,
    // bytes or tokens - only compared with each other): pause as required
    procedure Account(aBusyUs, aUnits: Int64);
    /// end every running and future pause at once (e.g. on shutdown)
    procedure Abort;
    /// the settings in force (after their normalization)
    property Settings: TLoadGovernorSettings
      read fSettings;
    /// the duty cycle in force, below DutyPercent after a throughput drop
    property EffectiveDuty: integer
      read fDuty;
    /// how often the heuristic changed the duty cycle
    property DutyChanges: integer
      read fDutyChanges;
    /// the last CPU temperature read, -1 if none
    property Temperature: integer
      read fTemp;
    /// the last GPU temperature read, -1 if none
    property GpuTemperature: integer
      read fGpuTemp;
    /// how often a sensor in use went unreadable (its latch was cleared)
    property SensorsLost: integer
      read fSensorsLost;
    /// why the default ReadGpuTempC read nothing ('' while it reads) - a
    // copy taken under the lock: workers change it
    function GpuNote: RawUtf8;
    /// how often a worker waited for the temperature
    property CoolWaits: integer
      read fCoolWaits;
    /// true once Abort was called
    property Aborted: boolean
      read fAborted;
    /// the time paused so far, in ms (all workers together)
    function PausedMs: Int64;
  end;

  /// an IEmbedder whose work is paced by a TLoadGovernor
  // - the units are the bytes of the texts: the throughput heuristic compares
  // windows of many texts, in which the mix of lengths evens out
  // - EmbedBatch works in slices of BatchSlice texts, each one accounted for
  // (also when the inner embedder raises), so a large batch is paced as it goes
  TGovernedEmbedder = class(TInterfacedObject, IEmbedder)
  protected
    fInner: IEmbedder;
    fGovernor: TLoadGovernor;
    fOwnsGovernor: boolean;
    fBatchSlice: integer;
  public
    /// wrap aInner; aOwnsGovernor: free aGovernor with this instance (also
    // when this constructor raises)
    constructor Create(const aInner: IEmbedder; aGovernor: TLoadGovernor;
      aOwnsGovernor: boolean = true); reintroduce;
    destructor Destroy; override;
    function Embed(const aText: RawUtf8): TLlmEmbedding;
    function EmbedBatch(const aTexts: TRawUtf8DynArray): TLlmEmbeddingDynArray;
    function Model: RawUtf8;
    /// the governor in use
    property Governor: TLoadGovernor
      read fGovernor;
    /// texts per inner EmbedBatch call (default 16)
    property BatchSlice: integer
      read fBatchSlice write fBatchSlice;
  end;

/// the default settings: no pause, no threshold, the heuristic on
// - every field is set, GpuPciBusId to '' (also over a populated record)
// - MaxCoolWaitMs 60000, TempCheckMs 2000, WindowSeconds 30
function LoadGovernorSettings(aDutyPercent: integer = 100;
  aMaxTempC: integer = 0): TLoadGovernorSettings;

/// the GPU temperature of aSample in degrees Celsius: the board at aPciBusId,
// or the hottest board for aPciBusId = ''; -1 and aWhy if none is read
function GpuTempOf(const aSample: TTelemetrySample; const aPciBusId: RawUtf8;
  out aWhy: RawUtf8): integer;

/// the CPU temperature in degrees Celsius, -1 where it is not read - see
// mormot.ai.telemetry.ReadCpuTemperature (kept here for existing callers)
function ReadCpuTemperature: integer;

/// ReadCpuTemperature below another root than '/sys' - for tests
function ReadCpuTemperatureIn(const aSysRoot: TFileName): integer;

/// the trimmed text of a small system file such as /sys/.../name
// - sysfs and procfs report a size of 4096 or 0, whatever they hold: read
// without trusting it (StringFromFile would return '' for them)
function SysFileText(const aFileName: TFileName): RawUtf8;


implementation

function GpuTempOf(const aSample: TTelemetrySample; const aPciBusId: RawUtf8;
  out aWhy: RawUtf8): integer;
var
  i, b: integer;
begin
  result := -1;
  aWhy := '';
  if aPciBusId <> '' then
  begin
    b := FindGpuByPci(aSample.Gpus, aPciBusId, aWhy);
    if b < 0 then
      exit;
    if tvGpuTemp in aSample.Gpus[b].Has then
    begin
      result := aSample.Gpus[b].TempC;
      exit; // the failures of other boards are no reason here
    end;
    aWhy := 'no temperature of the board';
  end
  else
  begin
    for i := 0 to high(aSample.Gpus) do
      if (tvGpuTemp in aSample.Gpus[i].Has) and
         (aSample.Gpus[i].TempC > result) then
        result := aSample.Gpus[i].TempC;
    if result >= 0 then
      exit;
    if aSample.Gpus = nil then
      aWhy := 'no board'
    else
      aWhy := 'no board temperature';
  end;
  if aSample.Missing <> '' then
    aWhy := aWhy + ' (' + aSample.Missing + ')';
end;

function LoadGovernorSettings(aDutyPercent, aMaxTempC: integer): TLoadGovernorSettings;
begin
  Finalize(result); // the result may be the caller's populated variable
  FillCharFast(result, SizeOf(result), 0);
  result.DutyPercent := aDutyPercent;
  result.MaxTempC := aMaxTempC;
  result.MaxCoolWaitMs := 60000;
  result.TempCheckMs := 2000;
  result.ThroughputHeuristic := true;
  result.WindowSeconds := 30;
end;

function SysFileText(const aFileName: TFileName): RawUtf8;
begin
  result := mormot.ai.telemetry.SysFileText(aFileName);
end;

function ReadCpuTemperatureIn(const aSysRoot: TFileName): integer;
begin
  result := mormot.ai.telemetry.ReadCpuTemperatureIn(aSysRoot);
end;

function ReadCpuTemperature: integer;
begin
  result := mormot.ai.telemetry.ReadCpuTemperature;
end;


{ TLoadGovernor }

constructor TLoadGovernor.Create(const aSettings: TLoadGovernorSettings);
begin
  inherited Create;
  fLock.Init;
  fSettings := aSettings;
  if fSettings.DutyPercent < 1 then
    fSettings.DutyPercent := 1
  else if fSettings.DutyPercent > 100 then
    fSettings.DutyPercent := 100;
  if fSettings.MaxTempC < 0 then
    fSettings.MaxTempC := 0;
  if fSettings.MaxTempC > 0 then
  begin
    if (fSettings.ResumeTempC <= 0) or (fSettings.ResumeTempC > fSettings.MaxTempC) then
      fSettings.ResumeTempC := fSettings.MaxTempC - 5;
    if fSettings.ResumeTempC < 1 then
      fSettings.ResumeTempC := 1;
  end;
  if fSettings.MaxGpuTempC < 0 then
    fSettings.MaxGpuTempC := 0;
  if fSettings.MaxGpuTempC > 0 then
  begin
    if (fSettings.ResumeGpuTempC <= 0) or
       (fSettings.ResumeGpuTempC > fSettings.MaxGpuTempC) then
      fSettings.ResumeGpuTempC := fSettings.MaxGpuTempC - 5;
    if fSettings.ResumeGpuTempC < 1 then
      fSettings.ResumeGpuTempC := 1;
  end;
  if fSettings.MaxCoolWaitMs < 0 then
    fSettings.MaxCoolWaitMs := 0;
  if fSettings.TempCheckMs < 100 then
    fSettings.TempCheckMs := 100;
  if fSettings.WindowSeconds < 1 then
    fSettings.WindowSeconds := 1;
  fDuty := fSettings.DutyPercent;
  fTemp := -1;
  fGpuTemp := -1;
  fTempAt := -1;
  fSensor := -1;
  fGpuSensor := -1;
end;

destructor TLoadGovernor.Destroy;
begin
  fGpuReader.Free;
  fLock.Done;
  inherited Destroy;
end;

function TLoadGovernor.NowUs: Int64;
begin
  QueryPerformanceMicroSeconds(result);
end;

procedure TLoadGovernor.Pause(aMs: integer);
begin
  if aMs > 0 then
    SleepHiRes(aMs);
end;

function TLoadGovernor.ReadTempC: integer;
begin
  result := ReadCpuTemperature;
end;

const
  /// the time after which the reader is checked (and created again if needed)
  GPU_READER_RETRY_US = 30000000;

/// the boards of a sample that gave a temperature
function ReadCount(const aSample: TTelemetrySample): integer;
var
  i: integer;
begin
  result := 0;
  for i := 0 to high(aSample.Gpus) do
    if tvGpuTemp in aSample.Gpus[i].Has then
      inc(result);
end;

function HasForm(const aForms: TRawUtf8DynArray; const aForm: RawUtf8): boolean;
var
  i: integer;
begin
  result := false;
  for i := 0 to high(aForms) do
    if aForms[i] = aForm then
    begin
      result := true;
      exit;
    end;
end;

/// the form of this kind ('uuid ' or 'pci ') a known board holds, '' if none
function FormOf(const aForms: TRawUtf8DynArray; const aKind: RawUtf8): RawUtf8;
var
  i: integer;
begin
  result := '';
  for i := 0 to high(aForms) do
    if copy(aForms[i], 1, length(aKind)) = aKind then
    begin
      result := aForms[i];
      exit;
    end;
end;

/// a board of a sample can be told apart: it has a UUID or a PCI address
// (the index is no identity: it moves when a board before it goes)
function HasIdentity(const aGpu: TTelemetryGpu): boolean;
begin
  result := (aGpu.Uuid <> '') or (aGpu.PciBusId <> '');
end;

/// whether a board of a sample is this known board: by the UUID when both
// have one (another UUID in the same slot is another board); only when not
// both have a UUID, by the PCI address when both have one (as an address:
// '0000:01:00.0' is '00000000:01:00.0')
function SameBoard(const aGpu: TTelemetryGpu;
  const aForms: TRawUtf8DynArray): boolean;
var
  pci: RawUtf8;
begin
  pci := FormOf(aForms, 'pci ');
  if (aGpu.Uuid <> '') and (FormOf(aForms, 'uuid ') <> '') then
    result := HasForm(aForms, 'uuid ' + aGpu.Uuid)
  else if (aGpu.PciBusId <> '') and (pci <> '') then
  begin
    pci := copy(pci, 5, MaxInt);
    result := (pci = aGpu.PciBusId) or SamePciBusId(pci, aGpu.PciBusId);
  end
  else
    result := false;
end;

/// a known board takes the identity a reader gives aGpu: its UUID when it had
// none, its PCI address in place of the one it had
procedure TakeForms(var aForms: TRawUtf8DynArray; const aGpu: TTelemetryGpu);
var
  i, n: integer;
begin
  if (aGpu.Uuid <> '') and (FormOf(aForms, 'uuid ') = '') then
  begin
    n := length(aForms);
    SetLength(aForms, n + 1);
    aForms[n] := 'uuid ' + aGpu.Uuid;
  end;
  if aGpu.PciBusId <> '' then
  begin
    n := 0;
    for i := 0 to high(aForms) do
      if copy(aForms[i], 1, 4) <> 'pci ' then
      begin
        aForms[n] := aForms[i];
        inc(n);
      end;
    SetLength(aForms, n + 1);
    aForms[n] := 'pci ' + aGpu.PciBusId;
  end;
end;

/// whether a reader's map already links one of its boards to this known board
function Mapped(const aMap: TIntegerDynArray; aId: integer): boolean;
var
  i: integer;
begin
  result := false;
  for i := 0 to high(aMap) do
    if aMap[i] = aId then
    begin
      result := true;
      exit;
    end;
end;

/// the board of aGpus not yet linked in aMap that is this known board, -1 if
// none: an exact UUID first over all of them, then SameBoard
function FreeBoard(const aGpus: TTelemetryGpuDynArray;
  const aMap: TIntegerDynArray; const aForms: TRawUtf8DynArray): integer;
var
  i: integer;
  uuid: RawUtf8;
begin
  uuid := FormOf(aForms, 'uuid ');
  if uuid <> '' then
    for i := 0 to high(aGpus) do
      if (aMap[i] = 0) and ('uuid ' + aGpus[i].Uuid = uuid) then
      begin
        result := i;
        exit;
      end;
  for i := 0 to high(aGpus) do
    if (aMap[i] = 0) and SameBoard(aGpus[i], aForms) then
    begin
      result := i;
      exit;
    end;
  result := -1;
end;

/// the map of a reader for its sample: one entry per board, 0 when unlinked
procedure FitMap(var aMap: TIntegerDynArray; aCount: integer);
var
  i, n: integer;
begin
  n := length(aMap);
  SetLength(aMap, aCount);
  for i := n to aCount - 1 do
    aMap[i] := 0;
end;

procedure TLoadGovernor.UpdateKnownGpus(const aKept, aOther,
  aListing: TTelemetrySample; aBoth, aListed, aFreshKept: boolean);
var
  fresh, old, keptMap, otherMap, gone: TIntegerDynArray;
  i, k, l, n: integer;
  found: boolean;
  forms: TRawUtf8DynArray;

  procedure Observe(const aSample: TTelemetrySample; var aMap: TIntegerDynArray;
    aIsListing: boolean; const aSecond: TTelemetrySample;
    var aSecondMap: TIntegerDynArray; aSecondIsListing: boolean);
  var
    j, m, l: integer;
  begin
    // every board of the sample that gave a temperature, can be told apart
    // and is not linked yet is a new known board (a reader links the known
    // boards when it is new, and a new one in both readers of the call, so a
    // board not linked is not known) - unless the listing of a complete
    // renewal no longer has it: removed meanwhile; a new one is linked in the
    // second reader of this call too (it may be the one kept) and takes the
    // identity the listing gives it
    for j := 0 to high(aSample.Gpus) do
      if (aMap[j] = 0) and (tvGpuTemp in aSample.Gpus[j].Has) and
         HasIdentity(aSample.Gpus[j]) then
      begin
        m := length(fGpuKnown);
        SetLength(fGpuKnown, m + 1);
        SetLength(fGpuKnownId, m + 1);
        fGpuKnown[m] := nil;
        TakeForms(fGpuKnown[m], aSample.Gpus[j]);
        l := -1;
        if aBoth then
          l := FreeBoard(aSecond.Gpus, aSecondMap, fGpuKnown[m]);
        if aListed and not aIsListing and (l < 0) then
        begin
          // not listed any more: removed
          SetLength(fGpuKnown, m);
          SetLength(fGpuKnownId, m);
          continue;
        end;
        inc(fGpuNextId);
        fGpuKnownId[m] := fGpuNextId;
        aMap[j] := fGpuNextId;
        if l >= 0 then
        begin
          aSecondMap[l] := fGpuNextId;
          if aSecondIsListing then
            TakeForms(fGpuKnown[m], aSecond.Gpus[l]);
        end;
      end;
  end;

begin
  // each reader links its boards to the known boards once, when it is new:
  // a reader keeps the identities of its start, so a board that moved later
  // stays linked under the identity that reader gives it
  if aBoth then
  begin
    old := fGpuMap;
    if aFreshKept then
      FitMap(old, length(aOther.Gpus))
    else
      FitMap(old, length(aKept.Gpus));
    // a listing tells boards gone only when every listed board can be told
    // apart (a board without UUID and PCI address may be any known one)
    if aListed then
      for i := 0 to high(aListing.Gpus) do
        if not HasIdentity(aListing.Gpus[i]) then
          aListed := false;
    // the new reader: each known board linked to one of its boards, by an
    // exact UUID first over all boards, then by SameBoard; a linked known
    // board takes the identity the new reader gives (the newest one)
    FitMap(fresh, length(aListing.Gpus));
    for k := 0 to high(fGpuKnown) do
      if FormOf(fGpuKnown[k], 'uuid ') <> '' then
        for i := 0 to high(fresh) do
          if (fresh[i] = 0) and
             HasForm(fGpuKnown[k], 'uuid ' + aListing.Gpus[i].Uuid) then
          begin
            fresh[i] := fGpuKnownId[k];
            break;
          end;
    for k := 0 to high(fGpuKnown) do
      if not Mapped(fresh, fGpuKnownId[k]) then
      begin
        i := FreeBoard(aListing.Gpus, fresh, fGpuKnown[k]);
        if i >= 0 then
          fresh[i] := fGpuKnownId[k];
      end;
    for i := 0 to high(fresh) do
      if fresh[i] <> 0 then
        for k := 0 to high(fGpuKnown) do
          if fGpuKnownId[k] = fresh[i] then
            TakeForms(fGpuKnown[k], aListing.Gpus[i]);
    if aListed then
    begin
      // every board present listed: a known board not linked is gone, and
      // the old reader's link to it with it; the board the old reader has in
      // that slot - another one in the place of the one gone, maybe the one
      // it read hot - is a known board of its own when the listing has it
      // (read or not: the latch may be its)
      n := 0;
      gone := nil;
      for k := 0 to high(fGpuKnown) do
        if Mapped(fresh, fGpuKnownId[k]) then
        begin
          fGpuKnown[n] := fGpuKnown[k];
          fGpuKnownId[n] := fGpuKnownId[k];
          inc(n);
        end
        else
          for i := 0 to high(old) do
            if old[i] = fGpuKnownId[k] then
            begin
              old[i] := 0;
              SetLength(gone, length(gone) + 1);
              gone[high(gone)] := i;
            end;
      SetLength(fGpuKnown, n);
      SetLength(fGpuKnownId, n);
      for k := 0 to high(gone) do
      begin
        i := gone[k];
        forms := nil;
        if aFreshKept then
          TakeForms(forms, aOther.Gpus[i])
        else
          TakeForms(forms, aKept.Gpus[i]);
        l := FreeBoard(aListing.Gpus, fresh, forms);
        if l < 0 then
          continue;
        TakeForms(forms, aListing.Gpus[l]);
        SetLength(fGpuKnown, n + 1);
        SetLength(fGpuKnownId, n + 1);
        fGpuKnown[n] := forms;
        inc(fGpuNextId);
        fGpuKnownId[n] := fGpuNextId;
        old[i] := fGpuNextId;
        fresh[l] := fGpuNextId;
        inc(n);
      end;
    end;
    if aFreshKept then
    begin
      keptMap := fresh;
      otherMap := old;
    end
    else
    begin
      keptMap := old;
      otherMap := fresh;
    end;
  end
  else
  begin
    keptMap := fGpuMap;
    FitMap(keptMap, length(aKept.Gpus));
  end;
  // incomplete: a known board the kept reader did not read (its linked board
  // without a temperature, or none linked)
  fGpuIncomplete := false;
  for k := 0 to high(fGpuKnown) do
  begin
    found := false;
    for i := 0 to high(keptMap) do
      if (keptMap[i] = fGpuKnownId[k]) and (tvGpuTemp in aKept.Gpus[i].Has) then
      begin
        found := true;
        break;
      end;
    if not found then
      fGpuIncomplete := true;
  end;
  // after the check: a board only the discarded reader read becomes known
  // but does not make this reading incomplete - its temperature already
  // counts in the reading
  Observe(aKept, keptMap, aBoth and aFreshKept, aOther, otherMap,
    aBoth and not aFreshKept);
  if aBoth then
    Observe(aOther, otherMap, not aFreshKept, aKept, keptMap, aFreshKept);
  fGpuMap := keptMap;
end;

function TLoadGovernor.ReadGpuTempC: integer;
var
  s, sf, other: TTelemetrySample;
  why, whyf: RawUtf8;
  renew, taken, both, enumerated: boolean;
  fresh: TTelemetry;
  t: integer;

  procedure Raised(aReader: TTelemetry; E: Exception;
    var aSample: TTelemetrySample);
  var
    j: integer;
  begin
    // a reader that raises reads nothing: its boards unread, a gap
    aSample.Has := [];
    aSample.Gpus := aReader.Gpus;
    for j := 0 to high(aSample.Gpus) do
      aSample.Gpus[j].Has := [];
    FormatUtf8('gpu reader: %', [E.Message], aSample.Missing);
  end;

  procedure NoteRaised(const aSample: TTelemetrySample; var aWhy: RawUtf8);
  begin
    // a reader that raised is named in the note whatever GpuTempOf says
    if (copy(aSample.Missing, 1, 12) = 'gpu reader: ') and
       (PosEx(aSample.Missing, aWhy) = 0) then
      if aWhy = '' then
        aWhy := aSample.Missing
      else
        aWhy := aWhy + '; ' + aSample.Missing;
  end;

begin
  // called under fLock only: one reader, created and used by one thread at a
  // time; it is checked after a while and renewed when its last sample did
  // not read the selected board (no library or driver yet, the address not
  // found, its handle stopped working) or - with no board selected, the
  // hottest one counts - when a board was not read or NVML reports another
  // number of boards (a board added later)
  renew := false;
  if (fGpuReader <> nil) and
     (NowUs - fGpuReaderAt >= GPU_READER_RETRY_US) then
    if fGpuReaderFailed then
      renew := true
    else if (fSettings.GpuPciBusId = '') and
            (NowUs - fGpuCountAt >= GPU_READER_RETRY_US) then
    begin
      fGpuCountAt := NowUs; // the count once per retry time
      renew := fGpuReader.BoardCountChanged;
    end;
  if fGpuReader = nil then
  begin
    fresh := NewGpuReader; // published once created (a raise leaves none)
    fGpuReader := fresh;
    fGpuReaderAt := NowUs;
    fGpuCountAt := fGpuReaderAt;
  end;
  // the reader in use is read first, also on a renewal: a new reader that
  // fails does not cost the reading; a reader that raises reads nothing (its
  // boards unread, a gap: renewed after the retry time like any other)
  try
    fGpuReader.Sample(s);
  except
    on e: Exception do
      Raised(fGpuReader, e, s);
  end;
  result := GpuTempOf(s, fSettings.GpuPciBusId, why);
  NoteRaised(s, why);
  both := false; // two samples of this call whose boards both count
  taken := false; // the new reader kept
  enumerated := false; // a new reader listed every board present
  if renew then
  begin
    // a new reader beside it; the one that reads more is kept - the selected
    // board, or with none selected the more boards, the new one on a tie (its
    // enumeration is the current one) or when neither reads; with a board
    // selected its reading counts; the next try is after the retry time
    fGpuReaderAt := NowUs;
    fGpuCountAt := fGpuReaderAt;
    fresh := nil;
    try
      try
        fresh := NewGpuReader;
      except
        // no new reader this time: the reading of the reader in use stands,
        // the next try is after the retry time
        fresh := nil;
      end;
      if fresh <> nil then
      begin
        // a new reader whose sample raises still listed the boards present
        // when it was made: the listing counts, its reading is a gap
        try
          fresh.Sample(sf);
        except
          on e: Exception do
            Raised(fresh, e, sf);
        end;
        // a new reader that listed every board present tells which known
        // boards are gone (read or not: a present board without a
        // temperature stays known under every form the listing has)
        enumerated := fresh.Enumerated;
        t := GpuTempOf(sf, fSettings.GpuPciBusId, whyf);
        NoteRaised(sf, whyf);
        // with none selected both samples are real readings of this call:
        // the hotter one counts whichever reader is kept, and the boards of
        // both are known
        if (fSettings.GpuPciBusId = '') and (t > result) then
          result := t;
        if t >= 0 then
          if fSettings.GpuPciBusId <> '' then
            taken := true
          else
            taken := ReadCount(sf) >= ReadCount(s)
        else
          taken := result < 0;
        both := true;
        if taken then
        begin
          fGpuReader.Free;
          fGpuReader := fresh;
          fresh := nil;
          other := s;
          s := sf;
          if fSettings.GpuPciBusId <> '' then
            result := t; // the selected board as the kept reader reads it
          why := whyf;
        end
        else
          other := sf;
      end;
    finally
      fresh.Free;
    end;
  end;
  // with none selected, a reading that misses a known board is incomplete:
  // ReadSensors lets it set the latch but not clear it (the hot board may be
  // the one not read)
  if fSettings.GpuPciBusId = '' then
    UpdateKnownGpus(s, other, sf, both, enumerated, both and taken)
  else
    fGpuIncomplete := false;
  // a selected board read is enough: another board's gap does not count;
  // with none selected a known board not read asks for a renewal too (a
  // board removed: only a complete new reader forgets it)
  fGpuReaderFailed := (result < 0) or
    ((fSettings.GpuPciBusId = '') and ((s.Missing <> '') or fGpuIncomplete));
  if result >= 0 then
    fGpuReaderNote := ''
  else if (fGpuReader.Capability <> '') and
          (PosEx(fGpuReader.Capability, why) = 0) then
    // the capability once: GpuTempOf may have appended the sample's notes
    fGpuReaderNote := why + ' - ' + fGpuReader.Capability
  else
    fGpuReaderNote := why;
end;

function TLoadGovernor.NewGpuReader: TTelemetry;
begin
  result := TTelemetry.Create([tvGpuTemp]);
end;

function TLoadGovernor.GpuNote: RawUtf8;
begin
  fLock.Lock;
  try
    result := fGpuReaderNote;
  finally
    fLock.UnLock;
  end;
end;

procedure TLoadGovernor.Abort;
begin
  fAborted := true;
end;

function TLoadGovernor.PausedMs: Int64;
begin
  fLock.Lock;
  result := fPausedUs div 1000;
  fLock.UnLock;
end;

procedure TLoadGovernor.Wait(aMs: Int64);
var
  step: integer;
begin
  // slices of at most 100 ms: Abort ends a long pause quickly
  while (aMs > 0) and not fAborted do
  begin
    if aMs > 100 then
      step := 100
    else
      step := aMs;
    Pause(step);
    dec(aMs, step);
    fLock.Lock;
    inc(fPausedUs, Int64(step) * 1000);
    fLock.UnLock;
  end;
end;

/// one source's reading into its latch: the hysteresis between both points
procedure ApplySource(aTemp, aMax, aResume: integer; var aValue, aSensor: integer;
  var aHot: boolean; var aLost: integer);
begin
  aValue := aTemp;
  if aTemp < 0 then
  begin
    if aSensor = 1 then
      inc(aLost); // went unreadable: noted, and nothing left to wait for
    aSensor := 0;
    aHot := false;
  end
  else
  begin
    aSensor := 1;
    if aTemp >= aMax then
      aHot := true
    else if aTemp <= aResume then
      aHot := false; // between both: the verdict stays as it was
  end;
end;

procedure TLoadGovernor.ReadSensors;
var
  t: integer;
  hot: boolean;
begin
  fTempAt := NowUs;
  if fSettings.MaxTempC > 0 then
    ApplySource(ReadTempC, fSettings.MaxTempC, fSettings.ResumeTempC,
      fTemp, fSensor, fCpuHot, fSensorsLost);
  if fSettings.MaxGpuTempC > 0 then
  begin
    fGpuIncomplete := false; // set by the default ReadGpuTempC only
    t := ReadGpuTempC;
    hot := fGpuHot;
    ApplySource(t, fSettings.MaxGpuTempC, fSettings.ResumeGpuTempC,
      fGpuTemp, fGpuSensor, fGpuHot, fSensorsLost);
    if hot and fGpuIncomplete and (t >= 0) then
      fGpuHot := true; // a known board not read: it may be the hot one
  end;
end;

procedure TLoadGovernor.RefreshSensors;
begin
  if (fTempAt < 0) or
     (NowUs - fTempAt >= Int64(fSettings.TempCheckMs) * 1000) then
    ReadSensors;
end;

function TLoadGovernor.ThresholdActive: boolean;
begin
  result := ((fSettings.MaxTempC > 0) and (fSensor <> 0)) or
            ((fSettings.MaxGpuTempC > 0) and (fGpuSensor <> 0));
end;

function TLoadGovernor.AnyHot: boolean;
begin
  result := fCpuHot or fGpuHot;
end;

procedure TLoadGovernor.CoolDown;
var
  waited, step: integer;
  hot: boolean;
begin
  // too hot: wait in steps of TempCheckMs until both latches are clear, the
  // one budget is spent or the job is aborted; the sensors are read and their
  // values applied together under the lock, at most every TempCheckMs for all
  // workers - no stale read can overwrite a newer one
  waited := 0;
  while (waited < fSettings.MaxCoolWaitMs) and not fAborted do
  begin
    step := fSettings.MaxCoolWaitMs - waited;
    if step > fSettings.TempCheckMs then
      step := fSettings.TempCheckMs;
    Wait(step);
    inc(waited, step);
    fLock.Lock;
    try
      RefreshSensors;
      hot := AnyHot;
    finally
      fLock.UnLock;
    end;
    if not hot then
      break;
  end;
end;

procedure TLoadGovernor.ResetHeuristic;
begin
  // a temperature threshold rules now: the configured duty again (nothing
  // else would raise a duty the heuristic lowered while no sensor read), and
  // a new window and reference when the heuristic takes over again
  if fDuty <> fSettings.DutyPercent then
  begin
    fDuty := fSettings.DutyPercent;
    inc(fDutyChanges);
  end;
  fWinBusyUs := 0;
  fWinUnits := 0;
  fRefRate := 0;
  fSlowWindows := 0;
end;

procedure TLoadGovernor.Heuristic(aBusyUs, aUnits: Int64);
var
  rate: double;
  floor: integer;
begin
  inc(fWinBusyUs, aBusyUs);
  inc(fWinUnits, aUnits);
  if fWinBusyUs < Int64(fSettings.WindowSeconds) * 1000000 then
    exit;
  rate := fWinUnits / fWinBusyUs; // units per busy microsecond
  fWinBusyUs := 0;
  fWinUnits := 0;
  // the reference ages by 2 % per window: an outlier window or a lasting change
  // of the work mix becomes the new normal instead of a permanent "drop"
  fRefRate := fRefRate * 0.98;
  if rate > fRefRate then
    fRefRate := rate;
  floor := 25;
  if floor > fSettings.DutyPercent then
    floor := fSettings.DutyPercent;
  if rate < 0.75 * fRefRate then
  begin
    // two slow windows in a row: less duty, the CPU may get its clock back
    inc(fSlowWindows);
    if (fSlowWindows >= 2) and (fDuty > floor) then
    begin
      fSlowWindows := 0;
      dec(fDuty, 10);
      if fDuty < floor then
        fDuty := floor;
      inc(fDutyChanges);
    end;
  end
  else
  begin
    fSlowWindows := 0;
    if (rate >= 0.9 * fRefRate) and (fDuty < fSettings.DutyPercent) then
    begin
      inc(fDuty, 5);
      if fDuty > fSettings.DutyPercent then
        fDuty := fSettings.DutyPercent;
      inc(fDutyChanges);
    end;
  end;
end;

const
  /// one unit counts at most a day of busy time: keeps the pause arithmetic
  // far from any overflow
  MAX_BUSY_US = Int64(86400) * 1000000;

procedure TLoadGovernor.Account(aBusyUs, aUnits: Int64);
var
  pauseMs: Int64;
  hot: boolean;
begin
  if fAborted then
    exit;
  if aBusyUs < 0 then
    aBusyUs := 0
  else if aBusyUs > MAX_BUSY_US then
    aBusyUs := MAX_BUSY_US;
  if aUnits < 0 then
    aUnits := 0;
  hot := false;
  fLock.Lock;
  try
    // the temperatures, at most every TempCheckMs
    if (fSettings.MaxTempC > 0) or (fSettings.MaxGpuTempC > 0) then
    begin
      RefreshSensors;
      // the shared state, not only this worker's read: between two reads a
      // known overheat holds every worker
      hot := AnyHot and (fSettings.MaxCoolWaitMs > 0);
      if hot then
        inc(fCoolWaits);
    end;
    if fSettings.ThroughputHeuristic then
      if not ThresholdActive then
        Heuristic(aBusyUs, aUnits)
      else
        ResetHeuristic;
    // duty cycle: busy * (100 - duty) / duty of pause, the fractions of a
    // millisecond carried over to the next unit
    pauseMs := 0;
    if fDuty < 100 then
    begin
      inc(fDebtUs, aBusyUs * (100 - fDuty) div fDuty);
      pauseMs := fDebtUs div 1000;
      dec(fDebtUs, pauseMs * 1000);
    end;
  finally
    fLock.UnLock;
  end;
  // the waits happen outside the lock: each worker pauses for its own work
  if hot then
    CoolDown;
  Wait(pauseMs);
end;


{ TGovernedEmbedder }

constructor TGovernedEmbedder.Create(const aInner: IEmbedder;
  aGovernor: TLoadGovernor; aOwnsGovernor: boolean);
begin
  inherited Create;
  if (aInner = nil) or (aGovernor = nil) then
  begin
    if aOwnsGovernor then
      aGovernor.Free; // ownership was handed over: no leak on the error path
    raise ESynException.CreateUtf8('%.Create: embedder and governor required', [self]);
  end;
  fInner := aInner;
  fGovernor := aGovernor;
  fOwnsGovernor := aOwnsGovernor;
  fBatchSlice := 16;
end;

destructor TGovernedEmbedder.Destroy;
begin
  if fOwnsGovernor then
    fGovernor.Free;
  inherited Destroy;
end;

function TGovernedEmbedder.Embed(const aText: RawUtf8): TLlmEmbedding;
var
  t0, t1: Int64;
begin
  QueryPerformanceMicroSeconds(t0);
  try
    result := fInner.Embed(aText);
  finally
    // the work was done, also when it failed: it counts
    QueryPerformanceMicroSeconds(t1);
    fGovernor.Account(t1 - t0, length(aText));
  end;
end;

function TGovernedEmbedder.EmbedBatch(
  const aTexts: TRawUtf8DynArray): TLlmEmbeddingDynArray;
var
  t0, t1, units: Int64;
  first, n, i, slice: PtrInt;
  part: TRawUtf8DynArray;
  got: TLlmEmbeddingDynArray;
begin
  SetLength(result, length(aTexts));
  slice := fBatchSlice;
  if slice < 1 then
    slice := 1;
  first := 0;
  while first < length(aTexts) do
  begin
    n := length(aTexts) - first;
    if n > slice then
      n := slice;
    SetLength(part, n);
    units := 0;
    for i := 0 to n - 1 do
    begin
      part[i] := aTexts[first + i];
      inc(units, length(part[i]));
    end;
    QueryPerformanceMicroSeconds(t0);
    try
      got := fInner.EmbedBatch(part);
    finally
      QueryPerformanceMicroSeconds(t1);
      fGovernor.Account(t1 - t0, units);
    end;
    if length(got) <> n then
      raise ESynException.CreateUtf8('%.EmbedBatch: % vectors for % texts',
        [self, length(got), n]);
    for i := 0 to n - 1 do
      result[first + i] := got[i];
    inc(first, n);
  end;
end;

function TGovernedEmbedder.Model: RawUtf8;
begin
  result := fInner.Model;
end;

end.
