// LandrixAI - live dictation from a WAV file (docs/native-asr-live.md)
// - feeds the file in packets of 20 ms to an IAsrStream of Parakeet TDT
//   (TNativeAsrParakeet.OpenStream), as fast as it goes or at the pace of
//   the audio (--realtime), and prints what the stream gives: the committed
//   text as it grows, the tentative text after it, the stretch ends
//
//   usage: dictate [--realtime | --flood] [--hop s] [--left s] [--right s]
//          [--pause s] [--min-speech s] [--pre-roll s] [--max-stretch s]
//          [--backlog s] [--max-tokens n] [--loop n] [--gap s]
//          [--streams n] [--stagger s] [--threads n] [--quiet]
//          <model folder> <file.wav> [language]
//   - --realtime: a packet every 20 ms of wall time, Process after each - the
//     time the stream needs shows as lag; without it, the next packet as soon
//     as Process is done (Process after each packet as well)
//   - --flood: packets fed until Feed refuses one, then Process until nothing
//     is due - the stream always behind, its backlog at the limit
//   - --hop, --left, --right, --pause, --min-speech, --pre-roll,
//     --max-stretch, --backlog: the stream's options in seconds (defaults
//     0.5, 4, 3, 0.8, 0.2, 0.3, 30 and 10; see AsrStreamOptionsInit)
//   - --max-tokens: the most tokens giving text per stretch (default 512);
//     a stretch that reaches it ends there, maybe within a word
//   - --loop n: the file n times in a row (default 1), with --gap s seconds
//     of digital silence after each (default 0) - a long session without the
//     audio in memory
//   - --streams n: n sessions at once (default 1), each in a thread of its
//     own with a stream of its own on the one transcriber (the streams share
//     the model and take turns on its lock); --stagger s: session k starts k
//     times s seconds after the first (default 0; with --realtime on the wall
//     clock, else it waits that long before its first packet); with more
//     than one session there is no line per event, and the report gives each
//     session and whether its text is the first one's
//   - --threads n: the threads the CPU backend computes on, the calling one
//     included (default: two thirds of the cores)
//   - --quiet: no line per event, only the result
//   - the result: the committed text, then the revised text (the revision of
//     every stretch, docs/native-asr-live.md) when it differs
//   - on Windows the process opts out of power throttling (EcoQoS), unless
//     the environment variable LAI_THROTTLE is set
//   - model folder: nvidia/parakeet-tdt-0.6b-v3 (config.json,
//     generation_config.json, model.safetensors, tokenizer.json)
//   - language: reported as given (Parakeet is not told the language)
//   e.g.   dictate vendor/models/parakeet-tdt-0.6b-v3 tests/data/asr/de_dictation.wav
//          dictate --realtime vendor/models/parakeet-tdt-0.6b-v3 tests/data/asr/de_long.wav
//          dictate --quiet --loop 22 --gap 4 vendor/models/parakeet-tdt-0.6b-v3 tests/data/asr/de_dictation.wav
//          dictate --realtime --streams 2 --stagger 7 vendor/models/parakeet-tdt-0.6b-v3 tests/data/asr/de_dictation.wav
//
// - what it reports per update: how far the end of the committed audio lies
//   behind the audio (the commit lag) - with --realtime behind the wall time
//   since the session's start (a stream that falls behind shows it there),
//   else behind the audio fed plus the time Process took; and the time
//   Process took (what the tentative text waits for after its last hop); per
//   stretch end the time Process took for it (the final search over the
//   whole stretch)
program dictate;

{$I mormot.defines.inc}

{$ifdef OSWINDOWS}
  {$apptype console}
{$endif OSWINDOWS}

uses
  {$I mormot.uses.inc}
  {$ifdef OSWINDOWS}
  windows,
  {$endif OSWINDOWS}
  sysutils,
  classes,
  mormot.core.base,
  mormot.core.os,
  mormot.core.unicode,
  mormot.core.text,
  mormot.core.perf,
  mormot.ai.infer.audio,
  mormot.ai.asr,
  mormot.ai.asr.native;

const
  // a packet of the capture: 20 ms
  PACKET_MS = 20;

var
  Args: array of string;
  Realtime, Flood, Quiet: boolean;
  Loops, Streams, Threads: integer;
  GapSeconds, StaggerSeconds: double;
  Options: TAsrStreamOptions;
  BadOption: RawUtf8;

{$ifdef OSWINDOWS}
/// opt out of Windows power throttling (EcoQoS): a process without a visible
// window - e.g. started over SSH or as a service - is otherwise slowed down
// after a while, which spoils any long measurement (as demos/infer/embed-bench)
procedure NoPowerThrottling;
type
  TPowerThrottling = record
    Version, ControlMask, StateMask: cardinal;
  end;
var
  setInfo: function(aProcess: THandle; aClass: integer; aInfo: pointer;
    aSize: cardinal): LongBool; stdcall;
  state: TPowerThrottling;
begin
  setInfo := GetProcAddress(GetModuleHandle('kernel32.dll'), 'SetProcessInformation');
  if not Assigned(setInfo) then
    exit;
  state.Version := 1;            // PROCESS_POWER_THROTTLING_CURRENT_VERSION
  state.ControlMask := 1;        // PROCESS_POWER_THROTTLING_EXECUTION_SPEED
  state.StateMask := 0;          // ... switched off
  if setInfo(GetCurrentProcess, 4 {ProcessPowerThrottling}, @state,
       SizeOf(state)) then
    ConsoleWrite('power throttling: off');
end;
{$endif OSWINDOWS}

// a number with two decimals
function Sec(aValue: double): RawUtf8;
begin
  result := StringToUtf8(FormatFloat('0.00', aValue));
end;

// the leading options taken out of the arguments
procedure ReadArgs;
var
  i, first, err: integer;
  opt: RawUtf8;
  value: double;
begin
  AsrStreamOptionsInit(Options);
  Loops := 1;
  Streams := 1;
  Threads := 0;
  GapSeconds := 0;
  StaggerSeconds := 0;
  first := 1;
  while (first <= ParamCount) and (copy(ParamStr(first), 1, 2) = '--') do
  begin
    opt := LowerCaseU(StringToUtf8(copy(ParamStr(first), 3, MaxInt)));
    if opt = 'realtime' then
      Realtime := true
    else if opt = 'flood' then
      Flood := true
    else if opt = 'quiet' then
      Quiet := true
    else if ((opt = 'hop') or (opt = 'left') or (opt = 'right') or
             (opt = 'pause') or (opt = 'min-speech') or (opt = 'pre-roll') or
             (opt = 'max-stretch') or (opt = 'backlog') or (opt = 'gap') or
             (opt = 'stagger') or (opt = 'max-tokens') or (opt = 'loop') or
             (opt = 'streams') or (opt = 'threads')) and (first < ParamCount) then
    begin
      inc(first);
      value := GetExtended(pointer(StringToUtf8(ParamStr(first))), err);
      if err <> 0 then
        BadOption := StringToUtf8(ParamStr(first - 1) + ' ' + ParamStr(first))
      else if opt = 'hop' then
        Options.HopSeconds := value
      else if opt = 'left' then
        Options.LeftSeconds := value
      else if opt = 'right' then
        Options.RightSeconds := value
      else if opt = 'pause' then
        Options.PauseSeconds := value
      else if opt = 'min-speech' then
        Options.MinSpeechSeconds := value
      else if opt = 'pre-roll' then
        Options.PreRollSeconds := value
      else if opt = 'max-stretch' then
        Options.MaxStretchSeconds := value
      else if opt = 'backlog' then
        Options.MaxBacklogSeconds := value
      else if (opt = 'gap') or (opt = 'stagger') then
      begin
        if (value < 0) or (value > 3600) then
          BadOption := StringToUtf8(ParamStr(first - 1) + ' ' + ParamStr(first))
        else if opt = 'gap' then
          GapSeconds := value
        else
          StaggerSeconds := value;
      end
      else if (value < 1) or (value > MaxInt) or (value <> Int(value)) or
              (((opt = 'streams') or (opt = 'threads')) and (value > 64)) then
        BadOption := StringToUtf8(ParamStr(first - 1) + ' ' + ParamStr(first))
      else if opt = 'loop' then
        Loops := Trunc(value)
      else if opt = 'streams' then
        Streams := Trunc(value)
      else if opt = 'threads' then
        Threads := Trunc(value)
      else
        Options.Options.MaxNewTokens := Trunc(value);
    end
    else if BadOption = '' then
      BadOption := StringToUtf8(ParamStr(first));
    inc(first);
  end;
  if Realtime and Flood and (BadOption = '') then
    BadOption := '--realtime with --flood';
  SetLength(Args, ParamCount - first + 1);
  for i := first to ParamCount do
    Args[i - first] := ParamStr(i);
end;

type
  // what a session measured, per update
  TLags = record
    Commit, Busy: TDoubleDynArray;
    Count: PtrInt;
    Ends: TDoubleDynArray; // the time of Process per stretch end
    EndCount: PtrInt;
    LastStretch: RawUtf8;  // the committed text of the last stretch end
  end;

  // one session: the file fed to a stream of its own, in a thread of its own
  TSession = class(TThread)
  protected
    fStream: IAsrStream;
    fSamples: TSingleDynArray; // shared, read only
    fRate: integer;
    fDelayMs: Int64;
    fVerbose: boolean;
    procedure Execute; override;
    procedure Feed;
  public
    // what it gave and measured
    Text, Error: RawUtf8;
    Revisions: TAsrPieceDynArray;
    RevisionCount: PtrInt;
    Lags: TLags;
    Busy, MaxBacklog, AudioSeconds, WallSeconds: double;
    Refused, Stretches: PtrInt;
    constructor Create(const aStream: IAsrStream;
      const aSamples: TSingleDynArray; aRate: integer; aDelaySeconds: double;
      aVerbose: boolean); reintroduce;
  end;

// mean, 90 % (nearest rank) and maximum of the first aCount values
function Spread(const aValues: TDoubleDynArray; aCount: PtrInt): RawUtf8;
var
  v: TDoubleDynArray;
  i, j: PtrInt;
  mean, t: double;
begin
  if aCount = 0 then
  begin
    result := '-';
    exit;
  end;
  v := copy(aValues, 0, aCount);
  for i := 1 to aCount - 1 do // insertion sort: some thousand values
  begin
    t := v[i];
    j := i - 1;
    while (j >= 0) and (v[j] > t) do
    begin
      v[j + 1] := v[j];
      dec(j);
    end;
    v[j + 1] := t;
  end;
  mean := 0;
  for i := 0 to aCount - 1 do
    mean := mean + v[i];
  mean := mean / aCount;
  result := FormatUtf8('mean % s, p90 % s, max % s', [Sec(mean),
    Sec(v[(aCount * 9 + 9) div 10 - 1]), Sec(v[aCount - 1])]);
end;


{ TSession }

constructor TSession.Create(const aStream: IAsrStream;
  const aSamples: TSingleDynArray; aRate: integer; aDelaySeconds: double;
  aVerbose: boolean);
begin
  fStream := aStream;
  fSamples := aSamples;
  fRate := aRate;
  fDelayMs := Round(aDelaySeconds * 1000);
  fVerbose := aVerbose;
  inherited Create(false); // runs once constructed (Delphi 7 has no Start)
end;

procedure TSession.Execute;
begin
  try
    Feed;
  except
    on E: Exception do
      Error := FormatUtf8('%: %', [E.ClassName, E.Message]);
  end;
  fStream := nil; // the thread's reference
end;

procedure TSession.Feed;
var
  u: TAsrStreamUpdate;
  ev: TAsrStreamEvent;
  buf: TSingleDynArray;
  packet, cnt, i, at: PtrInt;
  pos, total, period, gap: Int64;
  timer, wall: TPrecisionTimer;
  start: Int64;
  fedSeconds, took: double;
  note: RawUtf8;
  finished, behind: boolean;
begin
  // a later session waits for its turn
  start := Int64(GetTickCount64) + fDelayMs;
  while Int64(GetTickCount64) < start do
    SleepHiRes(1);
  packet := fRate * PACKET_MS div 1000;
  if packet < 1 then
    packet := 1;
  SetLength(buf, packet);
  // the session: the file and the gap after it, Loops times
  gap := Round(GapSeconds * fRate);
  period := length(fSamples) + gap;
  total := period * Loops;
  AudioSeconds := total / fRate;
  if total = 0 then
    fStream.Finish; // no audio: only the end
  pos := 0;
  finished := false;
  wall.Start;
  repeat
    behind := false;
    if pos < total then
    begin
      cnt := packet;
      if cnt > total - pos then
        cnt := PtrInt(total - pos);
      // the packet out of the session: samples of the file or of the gap
      for i := 0 to cnt - 1 do
      begin
        at := PtrInt((pos + i) mod period);
        if at < length(fSamples) then
          buf[i] := fSamples[at]
        else
          buf[i] := 0;
      end;
      if Realtime then
        // the packet is captured when its last sample is: wait for that
        while Int64(GetTickCount64) - start < (pos + cnt) * 1000 div fRate do
          SleepHiRes(1);
      if fStream.Feed(pointer(buf), cnt) then
        inc(pos, cnt)
      else
      begin
        inc(Refused);
        behind := true;
        if fVerbose then
          ConsoleWrite('  (the stream is behind: the packet waits)', ccYellow);
      end;
      if pos >= total then
        fStream.Finish;
    end;
    // with --flood, Process only once Feed refuses (or all is fed)
    if Flood and not behind and (pos < total) then
      continue;
    fedSeconds := pos / fRate;
    repeat
      timer.Start;
      ev := fStream.Process(u);
      took := timer.StopInMicroSec / 1e6;
      Busy := Busy + took;
      if u.BacklogSeconds > MaxBacklog then
        MaxBacklog := u.BacklogSeconds;
      case ev of
        aseUpdate:
          begin
            Text := Text + u.Committed;
            if Lags.Count >= length(Lags.Commit) then
            begin
              SetLength(Lags.Commit, NextGrow(Lags.Count));
              SetLength(Lags.Busy, length(Lags.Commit));
            end;
            if Realtime then
              // the wall time is the audio time of the capture
              Lags.Commit[Lags.Count] :=
                (Int64(GetTickCount64) - start) / 1000 - u.CommittedSeconds
            else
              // on the audio clock, plus the time Process took for this event
              Lags.Commit[Lags.Count] := fedSeconds - u.CommittedSeconds + took;
            Lags.Busy[Lags.Count] := took;
            inc(Lags.Count);
            if fVerbose then
              ConsoleWrite('[% s, committed to % s] %%', [Sec(u.AudioSeconds),
                Sec(u.CommittedSeconds), Text, ' ~' + u.Tentative]);
          end;
        aseStretchEnd:
          begin
            Text := Text + u.Committed;
            inc(Stretches);
            if Lags.EndCount >= length(Lags.Ends) then
              SetLength(Lags.Ends, NextGrow(Lags.EndCount));
            Lags.Ends[Lags.EndCount] := took;
            inc(Lags.EndCount);
            Lags.LastStretch := u.Stretch.Text;
            note := '';
            if not u.Stretch.Complete then
              note := ', not complete';
            if fVerbose then
              ConsoleWrite('[stretch % ends: % - % s, % tokens%] %', [u.StretchId,
                Sec(u.Stretch.StartSeconds), Sec(u.Stretch.EndSeconds),
                u.Stretch.Tokens, note, u.Stretch.Text], ccCyan);
          end;
        aseRevision:
          begin
            if RevisionCount >= length(Revisions) then
              SetLength(Revisions, NextGrow(RevisionCount));
            Revisions[RevisionCount] := u.Stretch;
            inc(RevisionCount);
            if fVerbose and (u.Stretch.Text <> Lags.LastStretch) then
              ConsoleWrite('[stretch % revised] %', [u.StretchId,
                u.Stretch.Text], ccLightGreen);
          end;
        aseFinished:
          finished := true;
      end;
    until ev in [aseNone, aseFinished];
  until finished;
  SetLength(Revisions, RevisionCount);
  WallSeconds := wall.StopInMicroSec / 1e6;
end;

// the measurements of a session
procedure Report(s: TSession);
begin
  ConsoleWrite('% s of audio in % s (Process % s: % s per second of audio), ' +
    '% updates, % stretches', [Sec(s.AudioSeconds), Sec(s.WallSeconds),
    Sec(s.Busy), Sec(s.Busy / (s.AudioSeconds + 1e-9)), s.Lags.Count,
    s.Stretches]);
  ConsoleWrite('lag of the committed text: %', [Spread(s.Lags.Commit,
    s.Lags.Count)]);
  ConsoleWrite('time of Process per update: %', [Spread(s.Lags.Busy,
    s.Lags.Count)]);
  ConsoleWrite('time of Process per stretch end: %', [Spread(s.Lags.Ends,
    s.Lags.EndCount)]);
  ConsoleWrite('backlog at most % s, % packets refused', [Sec(s.MaxBacklog),
    s.Refused]);
end;

procedure Run;
var
  asr: TNativeAsrParakeet;
  intf: IAsrStreamer;
  samples: TSingleDynArray;
  rate, channels: integer;
  sessions: array of TSession;
  timer: TPrecisionTimer;
  k: PtrInt;
  failed: boolean;
  revised: RawUtf8;
begin
  ReadArgs;
  if (length(Args) < 2) or (BadOption <> '') then
  begin
    if BadOption <> '' then
      ConsoleWrite('unexpected option %', [BadOption]);
    ConsoleWrite('usage: dictate [--realtime | --flood] [--hop s] [--left s] ' +
      '[--right s] [--pause s] [--min-speech s] [--pre-roll s] ' +
      '[--max-stretch s] [--backlog s] [--max-tokens n] [--loop n] [--gap s] ' +
      '[--streams n] [--stagger s] [--threads n] [--quiet] <model folder> ' +
      '<file.wav> [language]');
    ExitCode := 2;
    exit;
  end;
  {$ifdef OSWINDOWS}
  if GetEnvironmentVariable('LAI_THROTTLE') = '' then
    NoPowerThrottling;
  {$endif OSWINDOWS}
  if length(Args) >= 3 then
    Options.Options.Language := StringToUtf8(Args[2]);
  InferWavLoad(Args[1], samples, rate, channels);
  timer.Start;
  asr := TNativeAsrParakeet.Create(Args[0], '', Threads);
  intf := asr; // reference counted from here
  ConsoleWrite('model % loaded in % (CPU)', [asr.Model, timer.Stop]);
  SetLength(sessions, Streams);
  failed := false;
  try
    for k := 0 to Streams - 1 do
      sessions[k] := TSession.Create(intf.OpenStream(rate, Options), samples,
        rate, k * StaggerSeconds, not Quiet and (Streams = 1));
    for k := 0 to Streams - 1 do
      sessions[k].WaitFor;
    for k := 0 to Streams - 1 do
    begin
      ConsoleWrite('');
      if Streams > 1 then
        ConsoleWrite('session % (starts % s after the first):', [k,
          Sec(k * StaggerSeconds)], ccCyan);
      if sessions[k].Error <> '' then
      begin
        ConsoleWrite(sessions[k].Error, ccLightRed);
        failed := true;
        continue;
      end;
      if (k = 0) or (Streams = 1) then
      begin
        ConsoleWrite(sessions[k].Text, ccWhite);
        ConsoleWrite('');
        revised := AsrJoin(sessions[k].Revisions, Options.Options.Language);
        if revised <> sessions[k].Text then
        begin
          ConsoleWrite('revised:', ccLightGreen);
          ConsoleWrite(revised, ccWhite);
          ConsoleWrite('');
        end;
      end
      else if sessions[k].Text = sessions[0].Text then
        ConsoleWrite('the text of session 0')
      else
      begin
        ConsoleWrite('a text other than session 0''s:', ccYellow);
        ConsoleWrite(sessions[k].Text, ccWhite);
      end;
      Report(sessions[k]);
    end;
  finally
    for k := 0 to high(sessions) do
      sessions[k].Free;
  end;
  if failed then
    ExitCode := 1;
  intf := nil;
end;

begin
  try
    Run;
  except
    on E: Exception do
    begin
      ConsoleWrite('%: %', [E.ClassName, E.Message], ccLightRed);
      ExitCode := 1;
    end;
  end;
end.
