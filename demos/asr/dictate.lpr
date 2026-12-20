// LandrixAI - live dictation from a WAV file (docs/native-asr-live.md)
// - feeds the file in packets of 20 ms to an IAsrStream of Parakeet TDT
//   (TNativeAsrParakeet.OpenStream), as fast as it goes or at the pace of
//   the audio (--realtime), and prints what the stream gives: the committed
//   text as it grows, the tentative text after it, the stretch ends
//
//   usage: dictate [--realtime | --flood] [--hop s] [--left s] [--right s]
//          [--pause s] [--min-speech s] [--pre-roll s] [--max-stretch s]
//          [--backlog s] [--max-tokens n] [--loop n] [--gap s] [--quiet]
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
//   - --quiet: no line per event, only the result
//   - model folder: nvidia/parakeet-tdt-0.6b-v3 (config.json,
//     generation_config.json, model.safetensors, tokenizer.json)
//   - language: reported as given (Parakeet is not told the language)
//   e.g.   dictate vendor/models/parakeet-tdt-0.6b-v3 tests/data/asr/de_dictation.wav
//          dictate --realtime vendor/models/parakeet-tdt-0.6b-v3 tests/data/asr/de_long.wav
//          dictate --quiet --loop 22 --gap 4 vendor/models/parakeet-tdt-0.6b-v3 tests/data/asr/de_dictation.wav
//
// - what it reports per update: how far the end of the committed audio lies
//   behind the audio (the commit lag) - with --realtime behind the wall time
//   since the start (a stream that falls behind shows it there), else behind
//   the audio fed plus the time Process took; and the time Process took
//   (what the tentative text waits for after its last hop); per stretch end the
//   time Process took for it (the final search over the whole stretch)
program dictate;

{$I mormot.defines.inc}

{$ifdef OSWINDOWS}
  {$apptype console}
{$endif OSWINDOWS}

uses
  {$I mormot.uses.inc}
  sysutils,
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
  Loops: integer;
  GapSeconds: double;
  Options: TAsrStreamOptions;
  BadOption: RawUtf8;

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
  GapSeconds := 0;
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
             (opt = 'max-tokens') or (opt = 'loop')) and (first < ParamCount) then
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
      else if opt = 'gap' then
      begin
        if (value < 0) or (value > 3600) then
          BadOption := StringToUtf8(ParamStr(first - 1) + ' ' + ParamStr(first))
        else
          GapSeconds := value;
      end
      else if (value < 1) or (value > MaxInt) or (value <> Int(value)) then
        BadOption := StringToUtf8(ParamStr(first - 1) + ' ' + ParamStr(first))
      else if opt = 'loop' then
        Loops := Trunc(value)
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
  // what the run measured, per update
  TLags = record
    Commit, Busy: TDoubleDynArray;
    Count: PtrInt;
    Ends: TDoubleDynArray; // the time of Process per stretch end
    EndCount: PtrInt;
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

procedure Run;
var
  asr: TNativeAsrParakeet;
  intf: IAsrStreamer;
  stream: IAsrStream;
  u: TAsrStreamUpdate;
  ev: TAsrStreamEvent;
  samples, buf: TSingleDynArray;
  rate, channels: integer;
  packet, cnt, i, at: PtrInt;
  pos, total, period, gap: Int64;
  lags: TLags;
  text: RawUtf8;
  timer, wall: TPrecisionTimer;
  start: Int64;
  busy, fedSeconds, took, maxBacklog: double;
  note: RawUtf8;
  finished, behind: boolean;
  refused, stretches: PtrInt;
begin
  ReadArgs;
  if (length(Args) < 2) or (BadOption <> '') then
  begin
    if BadOption <> '' then
      ConsoleWrite('unexpected option %', [BadOption]);
    ConsoleWrite('usage: dictate [--realtime | --flood] [--hop s] [--left s] ' +
      '[--right s] [--pause s] [--min-speech s] [--pre-roll s] ' +
      '[--max-stretch s] [--backlog s] [--max-tokens n] [--loop n] [--gap s] ' +
      '[--quiet] <model folder> <file.wav> [language]');
    ExitCode := 2;
    exit;
  end;
  if length(Args) >= 3 then
    Options.Options.Language := StringToUtf8(Args[2]);
  InferWavLoad(Args[1], samples, rate, channels);
  timer.Start;
  asr := TNativeAsrParakeet.Create(Args[0]);
  intf := asr; // reference counted from here
  ConsoleWrite('model % loaded in % (CPU)', [asr.Model, timer.Stop]);
  stream := intf.OpenStream(rate, Options);
  packet := rate * PACKET_MS div 1000;
  if packet < 1 then
    packet := 1;
  SetLength(buf, packet);
  // the session: the file and the gap after it, Loops times
  gap := Round(GapSeconds * rate);
  period := length(samples) + gap;
  total := period * Loops;
  if total = 0 then
    stream.Finish; // no audio: only the end
  lags.Count := 0;
  lags.EndCount := 0;
  text := '';
  busy := 0;
  maxBacklog := 0;
  refused := 0;
  stretches := 0;
  pos := 0;
  finished := false;
  wall.Start;
  start := GetTickCount64;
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
        if at < length(samples) then
          buf[i] := samples[at]
        else
          buf[i] := 0;
      end;
      if Realtime then
        // the packet is captured when its last sample is: wait for that
        while GetTickCount64 - start < (pos + cnt) * 1000 div rate do
          SleepHiRes(1);
      if stream.Feed(pointer(buf), cnt) then
        inc(pos, cnt)
      else
      begin
        inc(refused);
        behind := true;
        if not Quiet then
          ConsoleWrite('  (the stream is behind: the packet waits)', ccYellow);
      end;
      if pos >= total then
        stream.Finish;
    end;
    // with --flood, Process only once Feed refuses (or all is fed)
    if Flood and not behind and (pos < total) then
      continue;
    fedSeconds := pos / rate;
    repeat
      timer.Start;
      ev := stream.Process(u);
      took := timer.StopInMicroSec / 1e6;
      busy := busy + took;
      if u.BacklogSeconds > maxBacklog then
        maxBacklog := u.BacklogSeconds;
      case ev of
        aseUpdate:
          begin
            text := text + u.Committed;
            if lags.Count >= length(lags.Commit) then
            begin
              SetLength(lags.Commit, NextGrow(lags.Count));
              SetLength(lags.Busy, length(lags.Commit));
            end;
            if Realtime then
              // the wall time is the audio time of the capture
              lags.Commit[lags.Count] := (GetTickCount64 - start) / 1000 -
                u.CommittedSeconds
            else
              // on the audio clock, plus the time Process took for this event
              lags.Commit[lags.Count] := fedSeconds - u.CommittedSeconds + took;
            lags.Busy[lags.Count] := took;
            inc(lags.Count);
            if not Quiet then
              ConsoleWrite('[% s, committed to % s] %%', [Sec(u.AudioSeconds),
                Sec(u.CommittedSeconds), text, ' ~' + u.Tentative]);
          end;
        aseStretchEnd:
          begin
            text := text + u.Committed;
            inc(stretches);
            if lags.EndCount >= length(lags.Ends) then
              SetLength(lags.Ends, NextGrow(lags.EndCount));
            lags.Ends[lags.EndCount] := took;
            inc(lags.EndCount);
            note := '';
            if not u.Stretch.Complete then
              note := ', not complete';
            if not Quiet then
              ConsoleWrite('[stretch % ends: % - % s, % tokens%] %', [u.StretchId,
                Sec(u.Stretch.StartSeconds), Sec(u.Stretch.EndSeconds),
                u.Stretch.Tokens, note, u.Stretch.Text], ccCyan);
          end;
        aseFinished:
          finished := true;
      end;
    until ev in [aseNone, aseFinished];
  until finished;
  ConsoleWrite('');
  ConsoleWrite(text, ccWhite);
  ConsoleWrite('');
  ConsoleWrite('% s of audio in % (Process % s: % s per second of audio), ' +
    '% updates, % stretches', [Sec(total / rate), wall.Stop, Sec(busy),
    Sec(busy / (total / rate + 1e-9)), lags.Count, stretches]);
  ConsoleWrite('lag of the committed text: %', [Spread(lags.Commit, lags.Count)]);
  ConsoleWrite('time of Process per update: %', [Spread(lags.Busy,
    lags.Count)]);
  ConsoleWrite('time of Process per stretch end: %', [Spread(lags.Ends,
    lags.EndCount)]);
  ConsoleWrite('backlog at most % s, % packets refused', [Sec(maxBacklog),
    refused]);
  stream := nil; // the stream before the transcriber it holds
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
