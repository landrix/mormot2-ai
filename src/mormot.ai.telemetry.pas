/// LandrixAI - telemetry: CPU load, clock and temperature, NVIDIA boards
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - TTelemetry reads what the platform offers and says what it does not: a
//   value counts only when its flag is in Has, every requested value that is
//   absent is named with its reason in Missing - never a silent 0
//   - CPU busy: Linux /proc/stat (all its columns), elsewhere the counters of
//     RetrieveSystemTimes; one formula for all of them
//   - CPU clock: Linux cpufreq; not implemented elsewhere
//   - CPU temperature: Linux hwmon / thermal zones; not implemented elsewhere
//   - NVIDIA boards: NVML, loaded at run time from the driver's library
//     (nvml.dll, libnvidia-ml.so.1) - nothing is shipped; not opened in a
//     32-bit process
// - TTelemetryStats folds the samples of one phase into means, sampled peaks
//   and the energy of each board; TTelemetryRecorder samples in a thread of
//   its own between BeginPhase and EndPhase
unit mormot.ai.telemetry;

{
  *****************************************************************************

    - TTelemetry: one sample of the CPU and of the NVIDIA boards
    - TTelemetryStats / TTelemetryRecorder: a phase in means, peaks, energy
    - ReadCpuTemperature: the CPU temperature where the OS exposes it
    - helpers: CpuBusyOf, ParseProcStatCpu, ParsePciBusId, ReadCpuClockIn

  *****************************************************************************
}

interface

{$I mormot.defines.inc}

uses
  {$ifdef OSWINDOWS}
  Windows,
  {$endif OSWINDOWS}
  sysutils,
  classes,
  mormot.core.base,
  mormot.core.os,
  mormot.core.text,
  mormot.core.threads;

type
  /// the values a TTelemetry can read
  TTelemetryValue = (
    tvCpuBusy,
    tvCpuMhz,
    tvCpuTemp,
    tvGpuPower,
    tvGpuTemp,
    tvGpuBusy,
    tvGpuMhz,
    tvGpuEnergy,
    tvGpuPowerLimit);
  /// a set of TTelemetryValue
  TTelemetryValues = set of TTelemetryValue;

const
  /// the values of the CPU
  TELEMETRY_CPU = [tvCpuBusy, tvCpuMhz, tvCpuTemp];
  /// the values of a board
  TELEMETRY_GPU = [tvGpuPower, tvGpuTemp, tvGpuBusy, tvGpuMhz, tvGpuEnergy,
    tvGpuPowerLimit];
  /// every value
  TELEMETRY_ALL = [low(TTelemetryValue)..high(TTelemetryValue)];

type
  /// raw CPU counters, in any unit: Kernel includes Idle, as Windows reports
  // them (and RetrieveSystemTimes on every platform)
  TCpuTimes = record
    Idle, Kernel, User: Int64;
  end;

  /// a PCI address: domain, bus, device, function
  TPciAddress = record
    Domain: cardinal;
    Bus, Device, Func: cardinal;
  end;

  /// one board in a TTelemetrySample
  TTelemetryGpu = record
    /// position in the reader's enumeration
    Index: integer;
    Name, Uuid: RawUtf8;
    /// the PCI address as the library reports it ('' if unknown)
    PciBusId: RawUtf8;
    /// the values of this sample that are real
    Has: TTelemetryValues;
    PowerW, PowerLimitW: double;
    TempC, BusyPercent, Mhz: integer;
    /// the board's energy counter, when Has tvGpuEnergy
    EnergyMilliJoules: Int64;
    /// QueryPerformanceMicroSeconds right after the energy counter was read
    EnergyAtUs: Int64;
    /// how long that read took (the timer before and after it): the counter
    // value is from somewhere in EnergyAtUs - EnergyReadUs .. EnergyAtUs
    EnergyReadUs: Int64;
  end;
  /// the boards of a sample
  TTelemetryGpuDynArray = array of TTelemetryGpu;

  /// one sample: see Has before reading a value
  TTelemetrySample = record
    /// QueryPerformanceMicroSeconds after the last read of the sample
    AtUs: Int64;
    /// the CPU values of this sample that are real
    Has: TTelemetryValues;
    /// the share of busy time since the previous sample of the same reader
    CpuBusyPercent: double;
    /// the length of the interval CpuBusyPercent covers, in microseconds: it
    // ends at CpuAtUs
    CpuIntervalUs: Int64;
    /// QueryPerformanceMicroSeconds when the CPU counters were read (0 = not
    // read); also set without a busy value (a baseline, no tick)
    CpuAtUs: Int64;
    /// means over the CPUs whose current and maximum clock are both readable
    CpuMhz, CpuMaxMhz: integer;
    /// the CPUs counted in the clock means, and all CPUs seen
    CpuClockCpus, CpuCount: integer;
    CpuTempC: integer;
    Gpus: TTelemetryGpuDynArray;
    /// every requested value absent from this sample, with its reason
    Missing: RawUtf8;
  end;

  /// nvmlPciInfo_t of nvml.h (68 bytes: the layout a C probe printed)
  TNvmlPciInfo = packed record
    busIdLegacy: array[0..15] of AnsiChar;
    domain, bus, device, pciDeviceId, pciSubSystemId: cardinal;
    busId: array[0..31] of AnsiChar;
  end;
  /// nvmlUtilization_t of nvml.h
  TNvmlUtilization = packed record
    gpu, memory: cardinal;
  end;

  /// the NVML entry points used - a table, so tests can put their own
  // - nil for an optional export the library lacks
  TNvmlApi = record
    Init: function: integer; cdecl;
    Shutdown: function: integer; cdecl;
    GetCount: function(var aCount: cardinal): integer; cdecl;
    GetHandle: function(aIndex: cardinal; var aDevice: pointer): integer; cdecl;
    // optional
    GetName: function(aDevice: pointer; aName: PAnsiChar;
      aLength: cardinal): integer; cdecl;
    GetUuid: function(aDevice: pointer; aUuid: PAnsiChar;
      aLength: cardinal): integer; cdecl;
    GetPciInfo: function(aDevice: pointer; var aInfo: TNvmlPciInfo): integer; cdecl;
    GetPower: function(aDevice: pointer; var aMilliWatts: cardinal): integer; cdecl;
    GetPowerLimit: function(aDevice: pointer;
      var aMilliWatts: cardinal): integer; cdecl;
    GetTemperature: function(aDevice: pointer; aSensor: integer;
      var aCelsius: cardinal): integer; cdecl;
    GetUtilization: function(aDevice: pointer;
      var aRates: TNvmlUtilization): integer; cdecl;
    GetClock: function(aDevice: pointer; aClock: integer;
      var aMhz: cardinal): integer; cdecl;
    GetEnergy: function(aDevice: pointer;
      var aMilliJoules: QWord): integer; cdecl;
  end;

  /// reads the requested values: CPU always, NVIDIA boards through NVML
  // - one instance per user; not thread-safe (TTelemetryRecorder serializes)
  TTelemetry = class
  protected
    fWanted: TTelemetryValues;
    fCapability: RawUtf8;
    fSysRoot: TFileName;
    fPrev: TCpuTimes;
    fPrevAt: Int64;
    fPrevOk: boolean;
    fNewBaseline: boolean;
    fCpuBusyOff: boolean; // not measured on this machine (see Capability)
    fLoadsNvml: boolean; // Create: NVML is loaded after CreateWith
    fLib: TLibHandle;
    fNvml: TNvmlApi;
    fNvmlUp: boolean;
    fNvmlCountOk: boolean; // the count of StartNvml was read
    fNvmlCount: cardinal; // the boards NVML reported at the start
    fDevices: array of pointer;
    fGpus: TTelemetryGpuDynArray; // the identity of each board, read once
    procedure Note(const aText: RawUtf8);
    procedure OpenNvml;
    procedure StartNvml;
    procedure ReadGpu(aIndex: integer; var aGpu: TTelemetryGpu;
      var aMissing: RawUtf8);
    /// the CPU counters - virtual for tests
    function ReadCpuTimes(out aTimes: TCpuTimes): boolean; virtual;
    /// the processor groups of the machine (Windows; 1 elsewhere and where
    // the call does not exist) - virtual for tests, called by the constructor
    function ProcessorGroupCount: integer; virtual;
  public
    /// every value
    constructor Create; overload;
    /// only aWanted: the other sources are neither opened nor read
    constructor Create(aWanted: TTelemetryValues); overload;
    /// aWanted through aNvml (a test table) and the sysfs below aSysRoot
    // ('' = '/sys'); aNvml.Init = nil: no boards
    constructor CreateWith(aWanted: TTelemetryValues; const aNvml: TNvmlApi;
      const aSysRoot: TFileName);
    destructor Destroy; override;
    /// read every wanted value; the CPU busy share covers the time since the
    // previous Sample (the constructor takes the first baseline)
    procedure Sample(out aSample: TTelemetrySample); virtual;
    /// the next Sample takes a new CPU baseline and gives no busy share (its
    // time before belongs to nobody, e.g. at the start of a phase)
    procedure NewCpuBaseline;
    /// a new CPU baseline now, after the other readings of an opening sample:
    // the next busy share counts from here, not from before sensor reads
    // that took a while; a failed read leaves no baseline (the next sample
    // takes one and gives no share)
    procedure CpuBaselineNow;
    /// the values asked for
    property Wanted: TTelemetryValues
      read fWanted;
    /// the permanent notes on absent sources, '' when all are there
    property Capability: RawUtf8
      read fCapability;
    /// the boards found (their identity; the values come with Sample)
    /// a copy: the order of the boards is the order of their handles
    function Gpus: TTelemetryGpuDynArray;
    /// whether a board's energy counter can be read at all (NVML up with the
    // energy export): false means a calibration has nothing to wait for
    function CanReadEnergy: boolean;
    /// true when NVML now reports another number of boards than at the start:
    // a new reader would see other boards; false without NVML, without a
    // count at the start and when the count cannot be read now (a failed
    // query is no change: the handles in use may still read)
    function BoardCountChanged: boolean;
    /// true when NVML started, its count was read and every board it counted
    // gave a handle: Gpus lists every board present at the start
    function Enumerated: boolean;
  end;

  /// a running mean (weighted by time) and a sampled peak
  TTelemetryStat = record
    /// the readings seen (the peak covers all of them, the last one too)
    Count: integer;
    /// the time the mean covers: a reading holds until the next sample
    WeightUs: Int64;
    Sum, Peak: double;
  end;

  /// the energy of one board over a phase
  TTelemetryEnergy = record
    /// the counter was present and did not decrease in every sample
    Continuous: boolean;
    FirstMilliJoules, LastMilliJoules: Int64;
    /// when the first and the last reading of the phase were taken (the
    // timer right after each read)
    FirstAtUs, LastAtUs: Int64;
    /// how long those two reads took: each value is from somewhere in the
    // AtUs - ReadUs .. AtUs interval
    FirstReadUs, LastReadUs: Int64;
    /// how often the counter changed between two samples
    Changes: integer;
    /// a reading below the one before it was seen (a counter reset)
    WentBack: boolean;
    /// a reading of the counter came in this phase (First* are its values)
    Seen: boolean;
    /// the largest gap between two changes of this board's counter, measured
    // by TTelemetryRecorder.CalibrateEnergy (0 = not measured)
    StepUs: Int64;
  end;

  /// one board over a phase
  TTelemetryGpuStats = record
    /// the board's position in the library's enumeration (TTelemetryGpu.Index)
    Index: integer;
    Name, Uuid, PciBusId: RawUtf8;
    Power, Temp, Busy, Mhz: TTelemetryStat;
    Energy: TTelemetryEnergy;
    /// the board changed its identity or vanished during the phase: nothing
    // is added to it after that
    Lost: boolean;
  end;
  TTelemetryGpuStatsDynArray = array of TTelemetryGpuStats;

  /// a phase folded together
  TTelemetryPhase = record
    /// first and last sample of the phase
    FirstUs, LastUs: Int64;
    Samples: integer;
    CpuBusy, CpuMhz, CpuTemp: TTelemetryStat;
    Gpus: TTelemetryGpuStatsDynArray;
    /// the Missing texts seen, each once
    Missing: RawUtf8;
    /// the caller's own start and end of the phase (0 if not given)
    BenchStartUs, BenchEndUs: Int64;
  end;

  /// folds samples into a TTelemetryPhase - pure, tests feed it directly
  TTelemetryStats = class
  protected
    fPhase: TTelemetryPhase;
    fPrev: TTelemetrySample;
    fHasPrev: boolean;
    fOpenCpuUs: Int64; // when the phase's first CPU reading was taken
    fFailedFirst: boolean; // a sample failed before the first one came in
  public
    /// a reason more for the phase (each once)
    procedure AddMissing(const aText: RawUtf8);
    /// a sample that could not be taken: the reason, and no board's energy
    // counter counts as continuous over the gap (a reset in it is unseen)
    procedure SampleFailed(const aText: RawUtf8);
    /// start a new phase
    procedure Reset;
    /// one more sample, in time order
    procedure Add(const aSample: TTelemetrySample);
    /// the phase so far
    /// the phase so far - a copy with its own boards
    function Phase: TTelemetryPhase;
  end;

  TTelemetryRecorder = class;

  /// the sampling thread of a TTelemetryRecorder
  TTelemetryThread = class(TThreadAbstract)
  protected
    fOwner: TTelemetryRecorder;
    procedure Execute; override;
  end;

  /// samples a TTelemetry every IntervalMs between BeginPhase and EndPhase
  // - BeginPhase and EndPhase sample synchronously: a phase shorter than the
  // interval still has both ends; a sample in flight when EndPhase comes is
  // finished and counted before the end sample (one lock serializes both)
  TTelemetryRecorder = class
  protected
    fReader: TTelemetry;
    fOwnsReader: boolean;
    fIntervalMs: integer;
    fLock: TOSLightLock;
    fWake: TSynEvent;
    fThread: TTelemetryThread;
    fStats: TTelemetryStats;
    fOpen: boolean;
    fClosed: TTelemetryPhase; // the result of the last EndPhase
    fEnergySteps: TInt64DynArray;
    fEnergyBoards: TRawUtf8DynArray; // the board each step was measured on
    procedure Tick;
    function GetEnergyStepUs: Int64;
  public
    /// sample aReader every aIntervalMs (at least 10)
    constructor Create(aReader: TTelemetry; aOwnsReader: boolean;
      aIntervalMs: integer = 1000);
    destructor Destroy; override;
    /// measure how often the energy counter of each board changes: read it
    // every millisecond for up to aMaxMs until every counter changed five
    // times; the largest gap of a board becomes its Energy.StepUs in each
    // phase (0 for a board whose counter changed less) - false if no board
    // was measured
    function CalibrateEnergy(aMaxMs: integer = 1000): boolean;
    /// start a phase with a sample (its CPU busy share is not counted: it
    // covers the time before the phase)
    procedure BeginPhase;
    /// end the phase with a sample and return it; aBenchStartUs / aBenchEndUs:
    // the caller's own timer readings of the phase (0 = none)
    function EndPhase(aBenchStartUs: Int64 = 0;
      aBenchEndUs: Int64 = 0): TTelemetryPhase;
    property Reader: TTelemetry
      read fReader;
    /// the largest step of the boards measured (0 if none)
    property EnergyStepUs: Int64
      read GetEnergyStepUs;
  end;

/// the busy share between two counter readings, false when they make no
// sense together (a counter went back, idle above kernel, no time passed)
function CpuBusyOf(const aPrev, aCur: TCpuTimes; out aBusy: double): boolean;

/// the cpu line of /proc/stat as TCpuTimes: idle + iowait as Idle, user + nice
// as User, system + irq + softirq + steal + Idle as Kernel (guest time is
// already inside user and nice)
function ParseProcStatCpu(const aLine: RawUtf8; out aTimes: TCpuTimes): boolean;

/// 'domain:bus:device.function' in hex (domain of any width up to 32 bit);
// false for anything else, also without the domain
function ParsePciBusId(const aText: RawUtf8; out aAddress: TPciAddress): boolean;

/// both addresses parse and are the same
function SamePciBusId(const aA, aB: RawUtf8): boolean;

/// the board of aGpus at aPciBusId: its position, -1 if none or more than one
// matches (aWhy says which)
function FindGpuByPci(const aGpus: TTelemetryGpuDynArray; const aPciBusId: RawUtf8;
  out aWhy: RawUtf8): integer;

/// the mean CPU clock below aSysRoot (normally '/sys'), in MHz: over the CPUs
// with both scaling_cur_freq and cpuinfo_max_freq; false if none has both
function ReadCpuClockIn(const aSysRoot: TFileName; out aMhz, aMaxMhz,
  aCovered, aCount: integer): boolean;

/// the note for a CPU clock read from aCovered of aCount CPUs, '' when from all;
// it names a tree without CPUs and CPUs none of which gave both frequencies
function CpuClockNote(aCovered, aCount: integer): RawUtf8;

/// the CPU temperature in degrees Celsius, -1 where it is not read
// - Linux: per CPU sensor chip under /sys/class/hwmon (coretemp, k10temp,
// zenpower, cpu_thermal) its labelled package value (Package id, Tdie, then
// Tctl) or else its hottest input; the CPU thermal zones as well; the
// hottest of these counts (values of 0 to 200 C only). Readable without
// root, also inside a container
// - Windows, macOS: -1 (not implemented)
function ReadCpuTemperature: integer;

/// ReadCpuTemperature below another root than '/sys' - for tests
function ReadCpuTemperatureIn(const aSysRoot: TFileName): integer;

/// the trimmed text of a small system file such as /sys/.../name
// - sysfs and procfs report a size of 4096 or 0, whatever they hold: read
// without trusting it (StringFromFile would return '' for them)
function SysFileText(const aFileName: TFileName): RawUtf8;

/// the mean of a stat (0 if it holds nothing)
function StatMean(const aStat: TTelemetryStat): double;

/// the energy of board aGpu over aPhase in joules: only from a continuous
// energy counter that changed, with the caller's timer readings of the phase,
// which lasts at least 20 counter steps of this board (Energy.StepUs
// measured), and the first and last counter readings within 1 % of the
// phase from its ends - else false and why
function PhaseEnergy(const aPhase: TTelemetryPhase; aGpu: integer;
  out aJoules: double; out aWhy: RawUtf8): boolean;

/// the tokens per joule of board aGpu over aPhase for aTokens tokens, from
// PhaseEnergy (with its rules) - else false and why
function TokensPerJoule(const aPhase: TTelemetryPhase; aGpu: integer;
  aTokens: Int64; out aValue: double; out aWhy: RawUtf8): boolean;

/// a few lines on aPhase: CPU, then each board; aModelGpu >= 0 and aTokens > 0
// add the tokens per joule of that board
function TelemetryPhaseText(const aPhase: TTelemetryPhase; aModelGpu: integer;
  aTokens: Int64): RawUtf8;


implementation

{ helpers }

function CpuBusyOf(const aPrev, aCur: TCpuTimes; out aBusy: double): boolean;
var
  di, dk, du: Int64;
  fi, ft: double;
begin
  aBusy := 0;
  di := aCur.Idle - aPrev.Idle;
  dk := aCur.Kernel - aPrev.Kernel;
  du := aCur.User - aPrev.User;
  result := (di >= 0) and (dk >= 0) and (du >= 0) and (di <= dk) and
            ((dk > 0) or (du > 0));
  if not result then
    exit;
  // in double: the counters may be in any unit, their sum or a product
  // with 100 must not overflow 64 bits; the share before the scaling
  fi := dk - di; // kernel time not idle, exact in Int64 (di <= dk)
  fi := fi + du;   // the busy time
  ft := dk;
  ft := ft + du;
  aBusy := fi / ft;
  aBusy := aBusy * 100;
end;

/// aA + aB into aSum, false when it does not fit (both not negative)
function AddCounters(aA, aB: Int64; out aSum: Int64): boolean;
begin
  result := aA <= High(Int64) - aB;
  if result then
    aSum := aA + aB;
end;

function ParseProcStatCpu(const aLine: RawUtf8; out aTimes: TCpuTimes): boolean;
var
  p: PUtf8Char;
  v: array[0..7] of Int64; // user nice system idle iowait irq softirq steal
  n, d: integer;
  k, extra: Int64;
begin
  result := false;
  FillCharFast(aTimes, SizeOf(aTimes), 0);
  if (length(aLine) < 5) or (copy(aLine, 1, 4) <> 'cpu ') or
     (StrLen(pointer(aLine)) <> length(aLine)) then
    exit; // not a cpu line, or one with an embedded #0
  p := pointer(aLine);
  inc(p, 3);
  FillCharFast(v, SizeOf(v), 0);
  n := 0;
  while n <= high(v) do
  begin
    while p^ = ' ' do
      inc(p);
    if p^ = #0 then
      break; // the line ends: fewer columns (older kernels)
    if not (p^ in ['0'..'9']) then
      exit; // a column that is no counter: the line is not trusted
    // digits up to a blank or the end, within Int64
    while p^ in ['0'..'9'] do
    begin
      d := ord(p^) - ord('0');
      if v[n] > (High(Int64) - d) div 10 then
        exit;
      v[n] := v[n] * 10 + d;
      inc(p);
    end;
    if not (p^ in [' ', #0]) then
      exit; // '5x': no counter
    inc(n);
  end;
  // the columns after steal (guest, guest_nice) are not summed - guest time
  // is in user already - but must be counters too
  repeat
    while p^ = ' ' do
      inc(p);
    if p^ = #0 then
      break;
    if not (p^ in ['0'..'9']) then
      exit;
    extra := 0;
    while p^ in ['0'..'9'] do
    begin
      d := ord(p^) - ord('0');
      if extra > (High(Int64) - d) div 10 then
        exit;
      extra := extra * 10 + d;
      inc(p);
    end;
    if not (p^ in [' ', #0]) then
      exit;
  until false;
  if n < 4 then
    exit; // at least user nice system idle
  // the sums within Int64 as well
  if not AddCounters(v[3], v[4], aTimes.Idle) or
     not AddCounters(v[0], v[1], aTimes.User) or
     not AddCounters(v[2], v[5], k) or not AddCounters(k, v[6], k) or
     not AddCounters(k, v[7], k) or not AddCounters(k, aTimes.Idle, aTimes.Kernel) then
  begin
    FillCharFast(aTimes, SizeOf(aTimes), 0);
    exit;
  end;
  result := true;
end;

/// the value of one hex digit, -1 for any other character
function HexDigit(c: AnsiChar): integer;
begin
  case c of
    '0'..'9':
      result := ord(c) - ord('0');
    'a'..'f':
      result := ord(c) - ord('a') + 10;
    'A'..'F':
      result := ord(c) - ord('A') + 10;
  else
    result := -1;
  end;
end;

function HexValue(var p: PUtf8Char; aMaxDigits: integer; out aValue: cardinal): boolean;
var
  n, d: integer;
begin
  aValue := 0;
  n := 0;
  while true do
  begin
    d := HexDigit(p^);
    if d < 0 then
      break;
    if n = aMaxDigits then
    begin
      result := false;
      exit;
    end;
    aValue := (aValue shl 4) or cardinal(d);
    inc(n);
    inc(p);
  end;
  result := n > 0;
end;

function ParsePciBusId(const aText: RawUtf8; out aAddress: TPciAddress): boolean;
var
  p: PUtf8Char;
begin
  result := false;
  FillCharFast(aAddress, SizeOf(aAddress), 0);
  p := pointer(aText);
  if p = nil then
    exit;
  if not HexValue(p, 8, aAddress.Domain) or (p^ <> ':') then
    exit;
  inc(p);
  if not HexValue(p, 2, aAddress.Bus) or (p^ <> ':') then
    exit;
  inc(p);
  if not HexValue(p, 2, aAddress.Device) or (p^ <> '.') or
     (aAddress.Device > $1f) then
    exit;
  inc(p);
  if not HexValue(p, 1, aAddress.Func) or (aAddress.Func > 7) then
    exit;
  // the whole text: an embedded #0 ends the parse, not the string
  result := (p^ = #0) and (p - pointer(aText) = length(aText));
end;

function SamePciBusId(const aA, aB: RawUtf8): boolean;
var
  a, b: TPciAddress;
begin
  result := ParsePciBusId(aA, a) and ParsePciBusId(aB, b) and
    (a.Domain = b.Domain) and (a.Bus = b.Bus) and (a.Device = b.Device) and
    (a.Func = b.Func);
end;

function FindGpuByPci(const aGpus: TTelemetryGpuDynArray; const aPciBusId: RawUtf8;
  out aWhy: RawUtf8): integer;
var
  i, n: integer;
  a: TPciAddress;
begin
  result := -1;
  aWhy := '';
  if not ParsePciBusId(aPciBusId, a) then
  begin
    FormatUtf8('no PCI address of the device (%)', [aPciBusId], aWhy);
    exit;
  end;
  n := 0;
  for i := 0 to high(aGpus) do
    if SamePciBusId(aGpus[i].PciBusId, aPciBusId) then
    begin
      if n = 0 then
        result := i;
      inc(n);
    end;
  if n = 0 then
    FormatUtf8('no board at %', [aPciBusId], aWhy)
  else if n > 1 then
  begin
    FormatUtf8('% boards at %', [n, aPciBusId], aWhy);
    result := -1;
  end;
end;

function SysFileText(const aFileName: TFileName): RawUtf8;
begin
  {$ifdef OSLINUXANDROID}
  result := TrimU(StringFromFileNoSize(aFileName));
  {$else}
  result := TrimU(StringFromFile(aFileName));
  {$endif OSLINUXANDROID}
end;

/// the integer content of a system file, -1 if unreadable or not only
// decimal digits (at most 18: within Int64) - blanks and line ends after
// them allowed, nothing else (no other control byte either)
function SysInt(const aFileName: TFileName): Int64;
var
  s: RawUtf8;
  i, n: integer;
begin
  result := -1;
  {$ifdef OSLINUXANDROID}
  s := StringFromFileNoSize(aFileName);
  {$else}
  s := StringFromFile(aFileName);
  {$endif OSLINUXANDROID}
  n := length(s);
  while (n > 0) and (s[n] in [#10, #13, ' ']) do
    dec(n);
  SetLength(s, n);
  if (s = '') or (length(s) > 18) then
    exit;
  for i := 1 to length(s) do
    if not (s[i] in ['0'..'9']) then
      exit;
  result := GetInt64(pointer(s));
end;

function IsCpuSensor(const aName: RawUtf8): boolean;
begin
  result := (aName = 'coretemp') or (aName = 'k10temp') or
            (aName = 'zenpower') or (aName = 'cpu_thermal') or
            (aName = 'cpu-thermal');
end;

/// rank of a temperature label: 3 Package id (Intel), 2 Tdie (AMD, without the
// Tctl offset of some Zen parts), 1 Tctl, 0 anything else
function LabelRank(const aLabel: RawUtf8): integer;
begin
  if copy(aLabel, 1, 10) = 'Package id' then
    result := 3
  else if aLabel = 'Tdie' then
    result := 2
  else if aLabel = 'Tctl' then
    result := 1
  else
    result := 0;
end;

/// the subfolders of aDir whose name starts with aPrefix
function SubFolders(const aDir, aPrefix: TFileName): TFileNameDynArray;
var
  sr: TSearchRec;
  n: integer;
  mask: TFileName;
begin
  result := nil;
  n := 0;
  // through a TFileName variable: FPC 3.2 gives the bare concatenation the code
  // page CP_NONE, which its Windows FindFirst does not convert (path not found)
  mask := aDir + aPrefix + '*';
  if FindFirst(mask, faAnyFile, sr) = 0 then
  try
    repeat
      if (sr.Name <> '.') and (sr.Name <> '..') then
      begin
        SetLength(result, n + 1);
        result[n] := aDir + sr.Name + PathDelim;
        inc(n);
      end;
    until FindNext(sr) <> 0;
  finally
    FindClose(sr);
  end;
end;

/// the numbers n of the temp<n>_input files in aDir, in no particular order
const
  /// the largest plausible sensor value, in millidegrees (200 C): a larger
  // one is no reading (it would not fit the result in degrees either)
  MAX_MILLI_C = 200000;
  /// the largest plausible clock value, in kHz (100 GHz): a larger one is no
  // reading (and the sums over all CPUs stay far within Int64)
  MAX_CLOCK_KHZ = 100000000;

function TempInputs(const aDir: TFileName): TIntegerDynArray;
var
  sr: TSearchRec;
  n, j, num: integer;
  name, mask: TFileName;
  ok: boolean;
begin
  result := nil;
  n := 0;
  mask := aDir + 'temp*_input'; // a variable: see SubFolders
  if FindFirst(mask, faAnyFile, sr) = 0 then
  try
    repeat
      name := sr.Name;
      // temp, at least one digit, _input - nothing else
      ok := (length(name) > 10) and (copy(name, 1, 4) = 'temp') and
            (copy(name, length(name) - 5, 6) = '_input') and
            (length(name) - 10 <= 6);
      num := 0;
      if ok then
        for j := 5 to length(name) - 6 do
          if (name[j] < '0') or (name[j] > '9') then
            ok := false
          else
            num := num * 10 + ord(name[j]) - ord('0');
      if ok then
      begin
        SetLength(result, n + 1);
        result[n] := num;
        inc(n);
      end;
    until FindNext(sr) <> 0;
  finally
    FindClose(sr);
  end;
end;

function ReadCpuTemperatureIn(const aSysRoot: TFileName): integer;
var
  dirs: TFileNameDynArray;
  nums: TIntegerDynArray;
  i, j, rank, bestRank: integer;
  v, best, chip, labelled: Int64;
  root: TFileName;
begin
  root := IncludeTrailingPathDelimiter(aSysRoot);
  best := -1;
  // hwmon: one folder per sensor chip (one per socket), temp<n>_input in
  // millidegrees; per chip its package value, else its hottest input; the
  // hottest chip counts (a cool socket does not hide a hot one)
  dirs := SubFolders(root + 'class' + PathDelim + 'hwmon' + PathDelim, 'hwmon');
  for i := 0 to high(dirs) do
  begin
    if not IsCpuSensor(SysFileText(dirs[i] + 'name')) then
      continue;
    // every temp<n>_input the chip has (coretemp numbers cores past 64)
    chip := -1;
    labelled := -1;
    bestRank := 0;
    nums := TempInputs(dirs[i]);
    for j := 0 to high(nums) do
    begin
      v := SysInt(dirs[i] + 'temp' + IntToStr(nums[j]) + '_input');
      if (v < 0) or (v > MAX_MILLI_C) then
        continue;
      if v > chip then
        chip := v;
      rank := LabelRank(SysFileText(dirs[i] + 'temp' + IntToStr(nums[j]) + '_label'));
      if (rank > bestRank) or ((rank = bestRank) and (rank > 0) and (v > labelled)) then
      begin
        bestRank := rank;
        labelled := v;
      end;
    end;
    if labelled >= 0 then
      chip := labelled; // the package value, not the hottest core or offset Tctl
    if chip > best then
      best := chip;
  end;
  // the CPU thermal zones too, the hottest counts: a socket hwmon does not
  // read (no chip, or one without a valid input) may be the hot one, and a
  // zone of a socket hwmon reads gives its package value again
  dirs := SubFolders(root + 'class' + PathDelim + 'thermal' + PathDelim,
    'thermal_zone');
  for i := 0 to high(dirs) do
    if (SysFileText(dirs[i] + 'type') = 'x86_pkg_temp') or
       IsCpuSensor(SysFileText(dirs[i] + 'type')) then
    begin
      v := SysInt(dirs[i] + 'temp');
      if (v <= MAX_MILLI_C) and (v > best) then
        best := v;
    end;
  if best < 0 then
    result := -1
  else
    result := (best + 500) div 1000;
end;

function ReadCpuTemperature: integer;
begin
  {$ifdef OSLINUX}
  result := ReadCpuTemperatureIn('/sys');
  {$else}
  result := -1;
  {$endif OSLINUX}
end;

function CpuClockNote(aCovered, aCount: integer): RawUtf8;
begin
  if aCount <= 0 then
    result := 'cpu clock: no cpufreq files'
  else if aCovered <= 0 then
    FormatUtf8('cpu clock: none of % cpus gave a current and maximum frequency',
      [aCount], result)
  else if aCovered < aCount then
    FormatUtf8('cpu clock: % of % cpus', [aCovered, aCount], result)
  else
    result := '';
end;

function ReadCpuClockIn(const aSysRoot: TFileName; out aMhz, aMaxMhz,
  aCovered, aCount: integer): boolean;
var
  dirs: TFileNameDynArray;
  i, j: integer;
  name: TFileName;
  digits: boolean;
  cur, mx, sumCur, sumMax: Int64;
begin
  aMhz := 0;
  aMaxMhz := 0;
  aCovered := 0;
  aCount := 0;
  sumCur := 0;
  sumMax := 0;
  dirs := SubFolders(IncludeTrailingPathDelimiter(aSysRoot) + 'devices' + PathDelim +
    'system' + PathDelim + 'cpu' + PathDelim, 'cpu');
  for i := 0 to high(dirs) do
  begin
    // cpu<n> only, not cpufreq or cpuidle
    name := ExtractFileName(ExcludeTrailingPathDelimiter(dirs[i]));
    digits := length(name) > 3;
    for j := 4 to length(name) do
      if (name[j] < '0') or (name[j] > '9') then
        digits := false;
    if not digits then
      continue;
    inc(aCount);
    cur := SysInt(dirs[i] + 'cpufreq' + PathDelim + 'scaling_cur_freq');
    mx := SysInt(dirs[i] + 'cpufreq' + PathDelim + 'cpuinfo_max_freq');
    if (cur <= 0) or (mx <= 0) or (cur > MAX_CLOCK_KHZ) or
       (mx > MAX_CLOCK_KHZ) then
      continue;
    inc(sumCur, cur);
    inc(sumMax, mx);
    inc(aCovered);
  end;
  result := aCovered > 0;
  if result then
  begin
    // kHz in the files
    aMhz := (sumCur div aCovered + 500) div 1000;
    aMaxMhz := (sumMax div aCovered + 500) div 1000;
  end;
end;

function StatMean(const aStat: TTelemetryStat): double;
begin
  if aStat.WeightUs > 0 then
    result := aStat.Sum / aStat.WeightUs
  else
    result := 0;
end;

/// a reading arrived: counted, and its peak at once
procedure StatSeen(var aStat: TTelemetryStat; aValue: double);
begin
  if (aStat.Count = 0) or (aValue > aStat.Peak) then
    aStat.Peak := aValue;
  inc(aStat.Count);
end;

/// a reading held for aWeightUs: into the mean
procedure StatWeigh(var aStat: TTelemetryStat; aValue: double; aWeightUs: Int64);
begin
  if aWeightUs > 0 then
  begin
    aStat.Sum := aStat.Sum + aValue * aWeightUs;
    inc(aStat.WeightUs, aWeightUs);
  end;
end;

/// the identity of a board as one text
function BoardKey(const aGpu: TTelemetryGpu): RawUtf8;
begin
  result := FormatUtf8('%|%|%|%', [aGpu.Index, aGpu.PciBusId, aGpu.Name, aGpu.Uuid]);
end;

function StatsBoardKey(const aStats: TTelemetryGpuStats): RawUtf8;
begin
  result := FormatUtf8('%|%|%|%', [aStats.Index, aStats.PciBusId, aStats.Name,
    aStats.Uuid]);
end;

/// both readings name the same board (the index tells two boards of one model
// apart when the PCI address and the UUID are not known)
function SameBoard(const aGpu: TTelemetryGpu; const aStats: TTelemetryGpuStats): boolean;
begin
  result := (aGpu.Index = aStats.Index) and (aGpu.PciBusId = aStats.PciBusId) and
            (aGpu.Name = aStats.Name) and (aGpu.Uuid = aStats.Uuid);
end;

function NvmlText(const aBuffer: array of AnsiChar): RawUtf8;
var
  n: integer;
begin
  n := 0;
  while (n <= high(aBuffer)) and (aBuffer[n] <> #0) do
    inc(n);
  FastSetString(result, @aBuffer[0], n);
end;


{ TTelemetry }

const
  NVML_TEMPERATURE_GPU = 0;
  NVML_CLOCK_GRAPHICS = 0;
  NVML_BUFFER = 96; // NVML_DEVICE_NAME_V2_BUFFER_SIZE, ..._UUID_V2_...

constructor TTelemetry.Create;
begin
  Create(TELEMETRY_ALL);
end;

constructor TTelemetry.Create(aWanted: TTelemetryValues);
var
  none: TNvmlApi;
begin
  FillCharFast(none, SizeOf(none), 0);
  fLoadsNvml := true; // OpenNvml names its own failures
  CreateWith(aWanted, none, '');
  if fWanted * TELEMETRY_GPU <> [] then
    OpenNvml;
end;

/// no entry of the table is set
function NvmlTableEmpty(const aApi: TNvmlApi): boolean;
var
  p: PByte;
  i: integer;
begin
  result := false;
  p := @aApi;
  for i := 1 to SizeOf(aApi) do
  begin
    if p^ <> 0 then
      exit;
    inc(p);
  end;
  result := true;
end;

{$ifdef OSWINDOWS}
type
  TGetActiveProcessorGroupCount = function: word; stdcall;

/// the processor groups of this machine (1 where the call does not exist)
function ProcessorGroups: integer;
var
  f: TGetActiveProcessorGroupCount;
begin
  result := 1;
  f := TGetActiveProcessorGroupCount(
    GetProcAddress(GetModuleHandle('kernel32.dll'), 'GetActiveProcessorGroupCount'));
  if Assigned(f) then
    result := f;
end;
{$endif OSWINDOWS}

function TTelemetry.ProcessorGroupCount: integer;
begin
  {$ifdef OSWINDOWS}
  result := ProcessorGroups;
  {$else}
  result := 1;
  {$endif OSWINDOWS}
end;

constructor TTelemetry.CreateWith(aWanted: TTelemetryValues;
  const aNvml: TNvmlApi; const aSysRoot: TFileName);
var
  t: TCpuTimes;
  groups: integer;
begin
  inherited Create;
  fWanted := aWanted;
  fSysRoot := aSysRoot;
  if fSysRoot = '' then
    fSysRoot := '/sys';
  fNvml := aNvml;
  if fWanted * TELEMETRY_GPU <> [] then
    if Assigned(fNvml.Init) and Assigned(fNvml.Shutdown) and
       Assigned(fNvml.GetCount) and Assigned(fNvml.GetHandle) then
      StartNvml
    else if not NvmlTableEmpty(fNvml) then
    begin
      // a table given in part: not started, never a call through nil
      Note('nvml: an entry point to start it is missing');
      FillCharFast(fNvml, SizeOf(fNvml), 0);
    end
    else if not fLoadsNvml then
      Note('nvml: no library given');
  // only machines with one processor group are measured; more of them are
  // not decided (no such machine was at hand)
  groups := ProcessorGroupCount;
  if (tvCpuBusy in fWanted) and (groups > 1) then
  begin
    fCpuBusyOff := true;
    Note(FormatUtf8('cpu busy: not decided for % processor groups', [groups]));
  end;
  if (tvCpuBusy in fWanted) and not fCpuBusyOff then
  begin
    fPrevOk := ReadCpuTimes(t);
    if fPrevOk then
    begin
      fPrev := t;
      QueryPerformanceMicroSeconds(fPrevAt);
    end;
  end;
  {$ifndef OSLINUX}
  if tvCpuMhz in fWanted then
    Note('cpu clock: not implemented on this platform');
  if tvCpuTemp in fWanted then
    Note('cpu temperature: not implemented on this platform');
  {$endif OSLINUX}
end;

destructor TTelemetry.Destroy;
begin
  // a shutdown that raises does not stop the rest of the cleanup, nor leave
  // the destructor: the caller may be using a reading of this call
  if fNvmlUp and Assigned(fNvml.Shutdown) then
    try
      fNvml.Shutdown;
    except
      // nothing more to do with this library
    end;
  fNvmlUp := false;
  if fLib <> TLibHandle(0) then
    LibraryClose(fLib);
  inherited Destroy;
end;

procedure TTelemetry.Note(const aText: RawUtf8);
begin
  if fCapability <> '' then
    fCapability := fCapability + '; ';
  fCapability := fCapability + aText;
end;

{$ifdef OSWINDOWS}
/// 'C:\...' or '\\server\...': a path that no search can redirect
function IsFullWindowsPath(const aPath: TFileName): boolean;
begin
  result := (length(aPath) >= 3) and
            (((aPath[2] = ':') and ((aPath[3] = '\') or (aPath[3] = '/'))) or
             ((aPath[1] = '\') and (aPath[2] = '\')));
end;
{$endif OSWINDOWS}

procedure TTelemetry.OpenNvml;
{$ifdef CPU64}
var
  tries: array[0..1] of TFileName;
  i: integer;
  {$ifdef OSWINDOWS}
  sys: array[0..MAX_PATH] of WideChar;
  n: cardinal;
  {$endif OSWINDOWS}

  procedure Need(var aProc; const aName: RawUtf8);
  begin
    PPointer(@aProc)^ := LibraryResolve(fLib, pointer(aName));
  end;

{$endif CPU64}
begin
  {$ifdef CPU64}
  {$ifdef OSWINDOWS}
  // by full path: the driver puts it into System32, older ones into NVSMI
  // (never a bare name or a relative folder: no search path is involved)
  tries[0] := '';
  sys[0] := #0;
  n := GetSystemDirectoryW(@sys[0], MAX_PATH);
  if (n > 0) and (n < MAX_PATH) then
    tries[0] := IncludeTrailingPathDelimiter(string(WideString(PWideChar(@sys[0])))) +
      'nvml.dll';
  tries[1] := GetEnvironmentVariable('ProgramW6432');
  if IsFullWindowsPath(tries[1]) then
    tries[1] := IncludeTrailingPathDelimiter(tries[1]) +
      'NVIDIA Corporation\NVSMI\nvml.dll'
  else
    tries[1] := '';
  if not IsFullWindowsPath(tries[0]) then
    tries[0] := '';
  {$else}
  tries[0] := 'libnvidia-ml.so.1';
  tries[1] := '';
  {$endif OSWINDOWS}
  for i := 0 to high(tries) do
    if (fLib = TLibHandle(0)) and (tries[i] <> '') then
      fLib := LibraryOpen(tries[i]);
  if fLib = TLibHandle(0) then
  begin
    Note('nvml: library not found');
    exit;
  end;
  Need(fNvml.Init, 'nvmlInit_v2');
  Need(fNvml.Shutdown, 'nvmlShutdown');
  Need(fNvml.GetCount, 'nvmlDeviceGetCount_v2');
  Need(fNvml.GetHandle, 'nvmlDeviceGetHandleByIndex_v2');
  if not Assigned(fNvml.Init) or not Assigned(fNvml.Shutdown) or
     not Assigned(fNvml.GetCount) or not Assigned(fNvml.GetHandle) then
  begin
    Note('nvml: an entry point to start it is missing');
    FillCharFast(fNvml, SizeOf(fNvml), 0);
    LibraryClose(fLib);
    fLib := TLibHandle(0);
    exit;
  end;
  Need(fNvml.GetName, 'nvmlDeviceGetName');
  Need(fNvml.GetUuid, 'nvmlDeviceGetUUID');
  Need(fNvml.GetPciInfo, 'nvmlDeviceGetPciInfo_v3');
  Need(fNvml.GetPower, 'nvmlDeviceGetPowerUsage');
  Need(fNvml.GetPowerLimit, 'nvmlDeviceGetEnforcedPowerLimit');
  Need(fNvml.GetTemperature, 'nvmlDeviceGetTemperature');
  Need(fNvml.GetUtilization, 'nvmlDeviceGetUtilizationRates');
  Need(fNvml.GetClock, 'nvmlDeviceGetClockInfo');
  Need(fNvml.GetEnergy, 'nvmlDeviceGetTotalEnergyConsumption');
  StartNvml;
  if not fNvmlUp then
  begin
    FillCharFast(fNvml, SizeOf(fNvml), 0);
    LibraryClose(fLib);
    fLib := TLibHandle(0);
  end;
  {$else}
  Note('nvml: not opened in a 32-bit process');
  {$endif CPU64}
end;

procedure TTelemetry.StartNvml;
var
  rc, i: integer;
  n: cardinal;
  dev: pointer;
  buf: array[0..NVML_BUFFER - 1] of AnsiChar;
  pci: TNvmlPciInfo;
  g: ^TTelemetryGpu;
begin
  rc := fNvml.Init;
  if rc <> 0 then
  begin
    Note(FormatUtf8('nvml: init error %', [rc]));
    exit;
  end;
  fNvmlUp := true;
  n := 0;
  rc := fNvml.GetCount(n);
  if rc <> 0 then
  begin
    Note(FormatUtf8('nvml: count error %', [rc]));
    n := 0;
  end
  else
  begin
    fNvmlCountOk := true;
    fNvmlCount := n;
    if n = 0 then
      Note('nvml: no board');
  end;
  for i := 0 to integer(n) - 1 do
  begin
    dev := nil;
    rc := fNvml.GetHandle(i, dev);
    if (rc <> 0) or (dev = nil) then
    begin
      Note(FormatUtf8('nvml: board % handle error %', [i, rc]));
      continue;
    end;
    SetLength(fDevices, length(fDevices) + 1);
    fDevices[high(fDevices)] := dev;
    SetLength(fGpus, length(fGpus) + 1);
    g := @fGpus[high(fGpus)];
    g^.Index := i;
    FillCharFast(buf, SizeOf(buf), 0);
    // the whole buffer: NVML writes at most its size, the zero included
    // (NvmlText stops at the end anyway)
    if Assigned(fNvml.GetName) and
       (fNvml.GetName(dev, @buf[0], SizeOf(buf)) = 0) then
      g^.Name := NvmlText(buf);
    FillCharFast(buf, SizeOf(buf), 0);
    if Assigned(fNvml.GetUuid) and
       (fNvml.GetUuid(dev, @buf[0], SizeOf(buf)) = 0) then
      g^.Uuid := NvmlText(buf);
    FillCharFast(pci, SizeOf(pci), 0);
    if Assigned(fNvml.GetPciInfo) and (fNvml.GetPciInfo(dev, pci) = 0) then
      g^.PciBusId := NvmlText(pci.busId);
  end;
end;

function TTelemetry.ReadCpuTimes(out aTimes: TCpuTimes): boolean;
{$ifdef OSLINUX}
var
  s: RawUtf8;
  i: integer;
{$endif OSLINUX}
begin
  {$ifdef OSLINUX}
  s := StringFromFileNoSize('/proc/stat');
  i := PosEx(#10, s);
  if i > 0 then
    SetLength(s, i - 1);
  result := ParseProcStatCpu(s, aTimes);
  {$else}
  result := RetrieveSystemTimes(aTimes.Idle, aTimes.Kernel, aTimes.User);
  {$endif OSLINUX}
end;

procedure TTelemetry.ReadGpu(aIndex: integer; var aGpu: TTelemetryGpu;
  var aMissing: RawUtf8);
var
  dev: pointer;
  v: cardinal;
  u: TNvmlUtilization;
  e: QWord;
  rc: integer;
  before: Int64;

  procedure Failed(const aWhat: RawUtf8; aRc: integer);
  begin
    if aMissing <> '' then
      aMissing := aMissing + '; ';
    if aRc < 0 then
      aMissing := aMissing + FormatUtf8('gpu %: no % in this nvml',
        [fGpus[aIndex].Index, aWhat])
    else
      aMissing := aMissing + FormatUtf8('gpu %: % error %',
        [fGpus[aIndex].Index, aWhat, aRc]);
  end;

begin
  aGpu := fGpus[aIndex];
  aGpu.Has := [];
  dev := fDevices[aIndex];
  if tvGpuPower in fWanted then
    if not Assigned(fNvml.GetPower) then
      Failed('power', -1)
    else
    begin
      v := 0;
      rc := fNvml.GetPower(dev, v);
      if rc = 0 then
      begin
        aGpu.PowerW := v / 1000;
        include(aGpu.Has, tvGpuPower);
      end
      else
        Failed('power', rc);
    end;
  if tvGpuPowerLimit in fWanted then
    if not Assigned(fNvml.GetPowerLimit) then
      Failed('power limit', -1)
    else
    begin
      v := 0;
      rc := fNvml.GetPowerLimit(dev, v);
      if rc = 0 then
      begin
        aGpu.PowerLimitW := v / 1000;
        include(aGpu.Has, tvGpuPowerLimit);
      end
      else
        Failed('power limit', rc);
    end;
  if tvGpuTemp in fWanted then
    if not Assigned(fNvml.GetTemperature) then
      Failed('temperature', -1)
    else
    begin
      v := 0;
      rc := fNvml.GetTemperature(dev, NVML_TEMPERATURE_GPU, v);
      if rc = 0 then
      begin
        aGpu.TempC := v;
        include(aGpu.Has, tvGpuTemp);
      end
      else
        Failed('temperature', rc);
    end;
  if tvGpuBusy in fWanted then
    if not Assigned(fNvml.GetUtilization) then
      Failed('utilization', -1)
    else
    begin
      u.gpu := 0;
      u.memory := 0;
      rc := fNvml.GetUtilization(dev, u);
      if rc = 0 then
      begin
        aGpu.BusyPercent := u.gpu;
        include(aGpu.Has, tvGpuBusy);
      end
      else
        Failed('utilization', rc);
    end;
  if tvGpuMhz in fWanted then
    if not Assigned(fNvml.GetClock) then
      Failed('clock', -1)
    else
    begin
      v := 0;
      rc := fNvml.GetClock(dev, NVML_CLOCK_GRAPHICS, v);
      if rc = 0 then
      begin
        aGpu.Mhz := v;
        include(aGpu.Has, tvGpuMhz);
      end
      else
        Failed('clock', rc);
    end;
  if tvGpuEnergy in fWanted then
    if not Assigned(fNvml.GetEnergy) then
      Failed('energy', -1)
    else
    begin
      e := 0;
      QueryPerformanceMicroSeconds(before);
      rc := fNvml.GetEnergy(dev, e);
      QueryPerformanceMicroSeconds(aGpu.EnergyAtUs);
      aGpu.EnergyReadUs := aGpu.EnergyAtUs - before;
      if rc = 0 then
      begin
        aGpu.EnergyMilliJoules := e;
        include(aGpu.Has, tvGpuEnergy);
      end
      else
        Failed('energy', rc);
    end;
end;

procedure TTelemetry.Sample(out aSample: TTelemetrySample);
var
  t: TCpuTimes;
  now: Int64;
  i: integer;
  missing: RawUtf8;

  procedure Miss(const aText: RawUtf8);
  begin
    if missing <> '' then
      missing := missing + '; ';
    missing := missing + aText;
  end;

begin
  Finalize(aSample);
  FillCharFast(aSample, SizeOf(aSample), 0);
  missing := '';
  if (tvCpuBusy in fWanted) and not fCpuBusyOff then
    if not ReadCpuTimes(t) then
    begin
      fPrevOk := false; // the next good reading is a new baseline
      Miss('cpu busy: counters not readable');
    end
    else
    begin
      QueryPerformanceMicroSeconds(now);
      aSample.CpuAtUs := now;
      if fNewBaseline then
      begin
        fNewBaseline := false; // a baseline, silently: asked for
        fPrev := t;
        fPrevAt := now;
        fPrevOk := true;
      end
      else if fPrevOk and (t.Idle = fPrev.Idle) and (t.Kernel = fPrev.Kernel) and
         (t.User = fPrev.User) then
        // no counter tick since the baseline (a sample right after another
        // one): the baseline stays, the next sample covers this time too
        Miss('cpu busy: no counter tick since the previous sample')
      else
      begin
        if not fPrevOk then
          Miss('cpu busy: no baseline yet')
        else if CpuBusyOf(fPrev, t, aSample.CpuBusyPercent) then
        begin
          include(aSample.Has, tvCpuBusy);
          aSample.CpuIntervalUs := now - fPrevAt;
        end
        else
          Miss('cpu busy: counters inconsistent, new baseline');
        fPrev := t;
        fPrevAt := now;
        fPrevOk := true;
      end;
    end;
  {$ifdef OSLINUX}
  if tvCpuMhz in fWanted then
  begin
    if ReadCpuClockIn(fSysRoot, aSample.CpuMhz, aSample.CpuMaxMhz,
         aSample.CpuClockCpus, aSample.CpuCount) then
      include(aSample.Has, tvCpuMhz);
    // a mean over some CPUs only is said, not passed off as all of them; no
    // clock says why
    if CpuClockNote(aSample.CpuClockCpus, aSample.CpuCount) <> '' then
      Miss(CpuClockNote(aSample.CpuClockCpus, aSample.CpuCount));
  end;
  if tvCpuTemp in fWanted then
  begin
    aSample.CpuTempC := ReadCpuTemperatureIn(fSysRoot);
    if aSample.CpuTempC >= 0 then
      include(aSample.Has, tvCpuTemp)
    else
      Miss('cpu temperature: no sensor');
  end;
  {$endif OSLINUX}
  if (fWanted * TELEMETRY_GPU <> []) and fNvmlUp then
  begin
    SetLength(aSample.Gpus, length(fDevices));
    for i := 0 to high(fDevices) do
      ReadGpu(i, aSample.Gpus[i], missing);
  end;
  if fCapability <> '' then
    Miss(fCapability);
  aSample.Missing := missing;
  QueryPerformanceMicroSeconds(aSample.AtUs);
end;

procedure TTelemetry.NewCpuBaseline;
begin
  fNewBaseline := true;
end;

procedure TTelemetry.CpuBaselineNow;
var
  t: TCpuTimes;
begin
  if not (tvCpuBusy in fWanted) or fCpuBusyOff then
    exit;
  if ReadCpuTimes(t) then
  begin
    fPrev := t;
    QueryPerformanceMicroSeconds(fPrevAt);
    fPrevOk := true;
    fNewBaseline := false; // this is the baseline asked for
  end
  else
    // the earlier baseline would bring the time of the reads in
    fPrevOk := false;
end;

function TTelemetry.Gpus: TTelemetryGpuDynArray;
begin
  result := copy(fGpus);
end;

function TTelemetry.CanReadEnergy: boolean;
begin
  result := fNvmlUp and Assigned(fNvml.GetEnergy);
end;

function TTelemetry.Enumerated: boolean;
begin
  result := fNvmlUp and fNvmlCountOk and
            (cardinal(length(fDevices)) = fNvmlCount);
end;

function TTelemetry.BoardCountChanged: boolean;
var
  n: cardinal;
begin
  result := false;
  if not fNvmlUp or not fNvmlCountOk then
    exit;
  n := 0;
  try
    result := (fNvml.GetCount(n) = 0) and (n <> fNvmlCount);
  except
    result := false; // a query that raises is a failed query: no change
  end;
end;


{ TTelemetryStats }

function TTelemetryStats.Phase: TTelemetryPhase;
begin
  result := fPhase;
  result.Gpus := copy(fPhase.Gpus); // the accumulator keeps its own
end;

procedure TTelemetryStats.Reset;
begin
  Finalize(fPhase);
  FillCharFast(fPhase, SizeOf(fPhase), 0);
  Finalize(fPrev);
  FillCharFast(fPrev, SizeOf(fPrev), 0);
  fHasPrev := false;
  fOpenCpuUs := 0;
  fFailedFirst := false;
end;

/// aList ('a; b; c') holds aReason as one whole item
function HasReason(const aList, aReason: RawUtf8): boolean;
var
  p: PUtf8Char;
begin
  result := true;
  p := pointer(aList);
  while p <> nil do
    if TrimU(GetNextItem(p, ';')) = aReason then
      exit;
  result := false;
end;

procedure TTelemetryStats.AddMissing(const aText: RawUtf8);
var
  p: PUtf8Char;
  part: RawUtf8;
begin
  // each reason once
  p := pointer(aText);
  while p <> nil do
  begin
    part := TrimU(GetNextItem(p, ';'));
    if (part <> '') and not HasReason(fPhase.Missing, part) then
    begin
      if fPhase.Missing <> '' then
        fPhase.Missing := fPhase.Missing + '; ';
      fPhase.Missing := fPhase.Missing + part;
    end;
  end;
end;

procedure TTelemetryStats.SampleFailed(const aText: RawUtf8);
var
  i: PtrInt;
begin
  AddMissing(aText);
  if fPhase.Samples = 0 then
    fFailedFirst := true; // the boards come later: none starts continuous
  for i := 0 to high(fPhase.Gpus) do
    fPhase.Gpus[i].Energy.Continuous := false;
end;

procedure TTelemetryStats.Add(const aSample: TTelemetrySample);
var
  w: Int64;
  i: integer;
  g, pg: ^TTelemetryGpu;
  st: ^TTelemetryGpuStats;
begin
  // a reading counts (and peaks) when it arrives; it holds from its sample to
  // the next one, so its weight in the mean comes with the next sample; the
  // CPU busy share covers the interval ending at its own sample
  if fPhase.Samples = 0 then
  begin
    fPhase.FirstUs := aSample.AtUs;
    SetLength(fPhase.Gpus, length(aSample.Gpus));
    for i := 0 to high(aSample.Gpus) do
    begin
      g := @aSample.Gpus[i];
      st := @fPhase.Gpus[i];
      st^.Index := g^.Index;
      st^.Name := g^.Name;
      st^.Uuid := g^.Uuid;
      st^.PciBusId := g^.PciBusId;
      // continuous only with a reading at the very start; the first
      // successful reading seeds First/Last below
      st^.Energy.Continuous := (tvGpuEnergy in g^.Has) and not fFailedFirst;
    end;
  end;
  inc(fPhase.Samples);
  fPhase.LastUs := aSample.AtUs;
  AddMissing(aSample.Missing);
  // a busy share only for an interval within the phase: from its first CPU
  // reading on (the opening sample's own share, or one measured from a
  // baseline taken before the phase, covers earlier time)
  if fPhase.Samples = 1 then
    if aSample.CpuAtUs > 0 then
      fOpenCpuUs := aSample.CpuAtUs
    else
      fOpenCpuUs := aSample.AtUs;
  if (tvCpuBusy in aSample.Has) and ((fPhase.Samples = 1) or
     (aSample.CpuAtUs - aSample.CpuIntervalUs < fOpenCpuUs)) then
  begin
    if fPhase.Samples > 1 then
      AddMissing('cpu busy: an interval began before the phase');
  end
  else if tvCpuBusy in aSample.Has then
  begin
    StatSeen(fPhase.CpuBusy, aSample.CpuBusyPercent);
    StatWeigh(fPhase.CpuBusy, aSample.CpuBusyPercent, aSample.CpuIntervalUs);
  end;
  if fHasPrev then
  begin
    w := aSample.AtUs - fPrev.AtUs;
    if w < 0 then
      w := 0;
    // the previous sample's readings over the time up to this one
    if tvCpuMhz in fPrev.Has then
      StatWeigh(fPhase.CpuMhz, fPrev.CpuMhz, w);
    if tvCpuTemp in fPrev.Has then
      StatWeigh(fPhase.CpuTemp, fPrev.CpuTempC, w);
    for i := 0 to high(fPhase.Gpus) do
    begin
      st := @fPhase.Gpus[i];
      // only a reading of this very board, while it was not lost
      if st^.Lost or (i > high(fPrev.Gpus)) or
         not SameBoard(fPrev.Gpus[i], st^) then
        continue;
      pg := @fPrev.Gpus[i];
      if tvGpuPower in pg^.Has then
        StatWeigh(st^.Power, pg^.PowerW, w);
      if tvGpuTemp in pg^.Has then
        StatWeigh(st^.Temp, pg^.TempC, w);
      if tvGpuBusy in pg^.Has then
        StatWeigh(st^.Busy, pg^.BusyPercent, w);
      if tvGpuMhz in pg^.Has then
        StatWeigh(st^.Mhz, pg^.Mhz, w);
    end;
  end;
  if tvCpuMhz in aSample.Has then
    StatSeen(fPhase.CpuMhz, aSample.CpuMhz);
  if tvCpuTemp in aSample.Has then
    StatSeen(fPhase.CpuTemp, aSample.CpuTempC);
  // the boards of this sample: identity, energy continuity, readings
  for i := 0 to high(fPhase.Gpus) do
  begin
    st := @fPhase.Gpus[i];
    if st^.Lost then
      continue; // nothing more for a board once lost
    if (i > high(aSample.Gpus)) or not SameBoard(aSample.Gpus[i], st^) then
    begin
      st^.Lost := true;
      st^.Energy.Continuous := false;
      continue;
    end;
    g := @aSample.Gpus[i];
    if not (tvGpuEnergy in g^.Has) then
      st^.Energy.Continuous := false
    else if not st^.Energy.Seen then
    begin
      st^.Energy.Seen := true; // changes count from here on
      st^.Energy.FirstMilliJoules := g^.EnergyMilliJoules;
      st^.Energy.LastMilliJoules := g^.EnergyMilliJoules;
      st^.Energy.FirstAtUs := g^.EnergyAtUs;
      st^.Energy.LastAtUs := g^.EnergyAtUs;
      st^.Energy.FirstReadUs := g^.EnergyReadUs;
      st^.Energy.LastReadUs := g^.EnergyReadUs;
    end
    else
    begin
      // every reading is the last one; a step back ends the continuity
      if g^.EnergyMilliJoules < st^.Energy.LastMilliJoules then
      begin
        st^.Energy.Continuous := false;
        st^.Energy.WentBack := true;
      end
      else if g^.EnergyMilliJoules <> st^.Energy.LastMilliJoules then
        inc(st^.Energy.Changes);
      st^.Energy.LastMilliJoules := g^.EnergyMilliJoules;
      st^.Energy.LastAtUs := g^.EnergyAtUs;
      st^.Energy.LastReadUs := g^.EnergyReadUs;
    end;
    if tvGpuPower in g^.Has then
      StatSeen(st^.Power, g^.PowerW);
    if tvGpuTemp in g^.Has then
      StatSeen(st^.Temp, g^.TempC);
    if tvGpuBusy in g^.Has then
      StatSeen(st^.Busy, g^.BusyPercent);
    if tvGpuMhz in g^.Has then
      StatSeen(st^.Mhz, g^.Mhz);
  end;
  // a copy of the boards: a caller may reuse and change its sample
  fPrev := aSample;
  fPrev.Gpus := copy(aSample.Gpus);
  fHasPrev := true;
end;


{ TTelemetryThread }

procedure TTelemetryThread.Execute;
begin
  while not Terminated do
  begin
    fOwner.fWake.WaitFor(fOwner.fIntervalMs);
    if Terminated then
      break;
    fOwner.Tick;
  end;
end;


{ TTelemetryRecorder }

constructor TTelemetryRecorder.Create(aReader: TTelemetry; aOwnsReader: boolean;
  aIntervalMs: integer);
begin
  inherited Create;
  fReader := aReader;
  fOwnsReader := aOwnsReader;
  if aIntervalMs < 10 then
    aIntervalMs := 10;
  fIntervalMs := aIntervalMs;
  fLock.Init;
  fWake := TSynEvent.Create;
  fStats := TTelemetryStats.Create;
  fStats.Reset;
  fThread := TTelemetryThread.Create(true);
  fThread.fOwner := self;
  fThread.Start;
end;

destructor TTelemetryRecorder.Destroy;
begin
  if fThread <> nil then
  begin
    fThread.Terminate;
    fWake.SetEvent;
    fThread.WaitFor;
    FreeAndNil(fThread);
  end;
  fStats.Free;
  fWake.Free;
  fLock.Done;
  if fOwnsReader then
    fReader.Free;
  inherited Destroy;
end;

procedure TTelemetryRecorder.Tick;
var
  s: TTelemetrySample;
begin
  fLock.Lock;
  try
    if not fOpen then
      exit;
    try
      fReader.Sample(s);
      fStats.Add(s);
    except
      on E: Exception do
        // the thread goes on; the gap is named in the phase and ends the
        // continuity of the energy counters (a reset in the gap is unseen);
        // the means hold the reading before it longer
        fStats.SampleFailed(FormatUtf8('a periodic sample failed: % %',
          [E.ClassType, E.Message]));
    end;
  finally
    fLock.UnLock;
  end;
end;

function TTelemetryRecorder.GetEnergyStepUs: Int64;
var
  i: PtrInt;
begin
  fLock.Lock;
  try
    result := 0;
    for i := 0 to high(fEnergySteps) do
      if fEnergySteps[i] > result then
        result := fEnergySteps[i];
  finally
    fLock.UnLock;
  end;
end;

function TTelemetryRecorder.CalibrateEnergy(aMaxMs: integer): boolean;
var
  s: TTelemetrySample;
  last, lastAt, best: TInt64DynArray;
  changes: TIntegerDynArray;
  seeded: TBooleanDynArray;
  keys: TRawUtf8DynArray;
  t0, now, gap: Int64;
  i, enough: integer;
begin
  result := false;
  fLock.Lock;
  try
    if fOpen then
      exit; // not inside a phase
    fEnergySteps := nil; // a new measure replaces the old one
    fEnergyBoards := nil;
    if (fReader.Gpus = nil) or not (tvGpuEnergy in fReader.Wanted) or
       not fReader.CanReadEnergy then
      exit; // no counter to wait for
    QueryPerformanceMicroSeconds(t0);
    last := nil;
    repeat
      fReader.Sample(s);
      if last = nil then
      begin
        SetLength(last, length(s.Gpus));
        SetLength(lastAt, length(s.Gpus));
        SetLength(best, length(s.Gpus));
        SetLength(changes, length(s.Gpus));
        SetLength(seeded, length(s.Gpus));
        SetLength(keys, length(s.Gpus));
      end;
      for i := 0 to high(s.Gpus) do
      begin
        if (i > high(last)) or not (tvGpuEnergy in s.Gpus[i].Has) then
          continue;
        if not seeded[i] or (s.Gpus[i].EnergyMilliJoules < last[i]) or
           (BoardKey(s.Gpus[i]) <> keys[i]) then
        begin
          // the first reading read, or the counter went back: the measure
          // starts (again) here
          seeded[i] := true;
          changes[i] := 0;
          best[i] := 0;
          keys[i] := BoardKey(s.Gpus[i]);
        end
        else if s.Gpus[i].EnergyMilliJoules <> last[i] then
        begin
          // the first change only starts the measure: the time before it
          // says nothing about the step
          if changes[i] > 0 then
          begin
            gap := s.Gpus[i].EnergyAtUs - lastAt[i];
            if gap > best[i] then
              best[i] := gap;
          end;
          inc(changes[i]);
        end
        else
          continue; // unchanged: the last change keeps its time
        last[i] := s.Gpus[i].EnergyMilliJoules;
        lastAt[i] := s.Gpus[i].EnergyAtUs;
      end;
      enough := 0;
      for i := 0 to high(changes) do
        if changes[i] >= 5 then
          inc(enough);
      if (enough > 0) and (enough = length(changes)) then
        break;
      SleepHiRes(1);
      QueryPerformanceMicroSeconds(now);
    until now - t0 > Int64(aMaxMs) * 1000;
    // a board whose counter changed less than five times is not measured
    SetLength(fEnergySteps, length(changes));
    fEnergyBoards := keys;
    for i := 0 to high(changes) do
      if changes[i] >= 5 then
      begin
        fEnergySteps[i] := best[i];
        if best[i] > 0 then
          result := true;
      end;
  finally
    fLock.UnLock;
  end;
end;

procedure TTelemetryRecorder.BeginPhase;
var
  s: TTelemetrySample;
begin
  fLock.Lock;
  try
    // a phase still open is given up; a failed opening sample leaves none
    // open (no periodic sample may start a phase without its beginning)
    fOpen := false;
    // the CPU share starts here: a new baseline, no busy value (the time
    // before belongs to the previous phase)
    fReader.NewCpuBaseline;
    fReader.Sample(s);
    exclude(s.Has, tvCpuBusy);
    // the baseline once more at the end: the opening sample's other reads
    // (GPUs, sysfs) may take a while the phase has not begun yet
    fReader.CpuBaselineNow;
    fStats.Reset;
    fStats.Add(s);
    fOpen := true;
  finally
    fLock.UnLock;
  end;
end;

function TTelemetryRecorder.EndPhase(aBenchStartUs, aBenchEndUs: Int64): TTelemetryPhase;
var
  s: TTelemetrySample;
  p: TTelemetryPhase;
  i: PtrInt;
begin
  // the lock waits for a sample in flight; the end sample follows it
  fLock.Lock;
  try
    if fOpen then
    begin
      // closed only once the end sample is in: a reader that raises leaves
      // the phase open, a retry ends this phase, never returns the last one;
      // the gap is named and ends the continuity of the energy counters
      try
        fReader.Sample(s);
      except
        on E: Exception do
        begin
          fStats.SampleFailed(FormatUtf8('the end sample failed: % %',
            [E.ClassType, E.Message]));
          raise;
        end;
      end;
      fStats.Add(s);
      // the phase is fixed here, with the calibration of this moment: an own
      // copy of the boards (Phase copies), never changed afterwards
      p := fStats.Phase;
      p.BenchStartUs := aBenchStartUs;
      p.BenchEndUs := aBenchEndUs;
      // a step only for the very board it was measured on
      for i := 0 to high(p.Gpus) do
        if (i <= high(fEnergySteps)) and (i <= high(fEnergyBoards)) and
           (fEnergyBoards[i] = StatsBoardKey(p.Gpus[i])) then
          p.Gpus[i].Energy.StepUs := fEnergySteps[i];
      fClosed := p;
      fOpen := false; // only once the phase is complete
    end;
    // a second call returns the same phase (its first timer readings)
    result := fClosed;
    result.Gpus := copy(fClosed.Gpus);
  finally
    fLock.UnLock;
  end;
end;


{ reporting }

/// how far a counter value read in aAtUs - aReadUs .. aAtUs may be from
// aEndUs: the farther end of the read interval
function FarEnd(aEndUs, aAtUs, aReadUs: Int64): Int64;
var
  early: Int64;
begin
  if aReadUs < 0 then
    aReadUs := 0;
  result := abs(aEndUs - aAtUs);
  early := abs(aEndUs - (aAtUs - aReadUs));
  if early > result then
    result := early;
end;

function PhaseEnergy(const aPhase: TTelemetryPhase; aGpu: integer;
  out aJoules: double; out aWhy: RawUtf8): boolean;
var
  span, skew: Int64;
  e: ^TTelemetryEnergy;
begin
  result := false;
  aJoules := 0;
  aWhy := '';
  if (aGpu < 0) or (aGpu > high(aPhase.Gpus)) then
  begin
    aWhy := 'no such board';
    exit;
  end;
  e := @aPhase.Gpus[aGpu].Energy;
  if e^.WentBack then
  begin
    aWhy := 'energy counter went back during the phase';
    exit;
  end;
  if aPhase.Gpus[aGpu].Lost or not e^.Continuous then
  begin
    aWhy := 'no continuous energy counter';
    exit;
  end;
  if (e^.Changes = 0) or (e^.LastMilliJoules <= e^.FirstMilliJoules) then
  begin
    aWhy := 'energy counter did not change';
    exit;
  end;
  if (aPhase.BenchStartUs <= 0) or (aPhase.BenchEndUs <= aPhase.BenchStartUs) then
  begin
    aWhy := 'no timer readings of the phase';
    exit;
  end;
  if e^.StepUs <= 0 then
  begin
    aWhy := 'energy counter step of the board not measured';
    exit;
  end;
  span := aPhase.BenchEndUs - aPhase.BenchStartUs;
  if span < 20 * e^.StepUs then
  begin
    // in microseconds: whole milliseconds could contradict the rule
    FormatUtf8('phase of % us shorter than 20 counter steps of % us',
      [span, e^.StepUs], aWhy);
    exit;
  end;
  // the counter readings themselves, not the sample time stamps: a slow
  // reading of another board must not hide a gap; each value is from
  // somewhere in its read interval - the farther end counts (a thread
  // descheduled inside a read must not hide a skew)
  skew := FarEnd(aPhase.BenchStartUs, e^.FirstAtUs, e^.FirstReadUs) +
          FarEnd(aPhase.BenchEndUs, e^.LastAtUs, e^.LastReadUs);
  if skew * 100 > span then
  begin
    FormatUtf8('counter read % us off the phase ends', [skew], aWhy);
    exit;
  end;
  aJoules := (e^.LastMilliJoules - e^.FirstMilliJoules) / 1000;
  result := true;
end;

function TokensPerJoule(const aPhase: TTelemetryPhase; aGpu: integer;
  aTokens: Int64; out aValue: double; out aWhy: RawUtf8): boolean;
var
  joules: double;
begin
  result := false;
  aValue := 0;
  if aTokens <= 0 then
  begin
    aWhy := 'no tokens';
    exit;
  end;
  if not PhaseEnergy(aPhase, aGpu, joules, aWhy) then
    exit;
  aValue := aTokens / joules;
  result := true;
end;

/// aValue with aDecimals digits after the point
function Fixed(aValue: double; aDecimals: integer): RawUtf8;
var
  scale, n: Int64;
  i: integer;
  frac: RawUtf8;
begin
  scale := 1;
  for i := 1 to aDecimals do
    scale := scale * 10;
  n := Round(abs(aValue) * scale);
  result := Int64ToUtf8(n div scale);
  if aDecimals > 0 then
  begin
    frac := Int64ToUtf8(n mod scale);
    while length(frac) < aDecimals do
      frac := '0' + frac;
    result := result + '.' + frac;
  end;
  if (aValue < 0) and (n <> 0) then
    result := '-' + result;
end;

function StatText(const aName, aUnit: RawUtf8; const aStat: TTelemetryStat;
  aMean, aPeak: boolean): RawUtf8;
begin
  result := '';
  if aStat.Count = 0 then
    exit;
  if aMean and (aStat.WeightUs > 0) then
    result := ' mean ' + Fixed(StatMean(aStat), 1) + aUnit;
  if aPeak then
    result := result + ' sampled peak ' + Fixed(aStat.Peak, 1) + aUnit;
  if result <> '' then // a mean-only value read at the end only: nothing
    result := ' ' + aName + result + ',';
end;

function TelemetryPhaseText(const aPhase: TTelemetryPhase; aModelGpu: integer;
  aTokens: Int64): RawUtf8;
var
  i: integer;
  line, why: RawUtf8;
  joules: double;
  g: ^TTelemetryGpuStats;
begin
  FormatUtf8('  telemetry: % samples over % ms', [aPhase.Samples,
    (aPhase.LastUs - aPhase.FirstUs) div 1000], result);
  line := StatText('cpu busy', ' pct', aPhase.CpuBusy, true, true) +
          StatText('cpu clock', ' MHz', aPhase.CpuMhz, true, false) +
          StatText('cpu temperature', ' C', aPhase.CpuTemp, false, true);
  if line <> '' then
    result := result + #10'   ' + line;
  for i := 0 to high(aPhase.Gpus) do
  begin
    g := @aPhase.Gpus[i];
    FormatUtf8('   gpu % (% at %):', [g^.Index, g^.Name, g^.PciBusId], line);
    line := line + StatText('power', ' W', g^.Power, true, true) +
            StatText('temperature', ' C', g^.Temp, false, true) +
            StatText('busy', ' pct', g^.Busy, true, false) +
            StatText('clock', ' MHz', g^.Mhz, true, false);
    // the energy under the rules of tokens per joule: a short phase shows a
    // counter step or none, not its energy
    if g^.Lost then
      line := line + ' board lost during the phase,'
    else if PhaseEnergy(aPhase, i, joules, why) then
    begin
      line := line + ' board energy during the phase ' + Fixed(joules, 1) + ' J,';
      if (i = aModelGpu) and (aTokens > 0) then
        line := line + ' ' + Fixed(aTokens / joules, 2) + ' tokens per joule,';
    end
    else if (i = aModelGpu) and (aTokens > 0) then
      line := line + ' board energy and tokens per joule: ' + why + ','
    else if g^.Energy.Continuous or g^.Energy.WentBack then
      line := line + ' board energy: ' + why + ',';
    result := result + #10 + line;
  end;
  if aPhase.Missing <> '' then
    result := result + #10'   missing: ' + aPhase.Missing;
end;

end.
