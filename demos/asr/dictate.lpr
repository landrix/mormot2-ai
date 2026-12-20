// LandrixAI - live dictation from a WAV file (docs/native-asr-live.md)
// - feeds the file in packets of 20 ms to an IAsrStream of Parakeet TDT
//   (TNativeAsrParakeet.OpenStream), as fast as it goes or at the pace of
//   the audio (--realtime), and prints what the stream gives: the committed
//   text as it grows, the tentative text after it, the stretch ends
//
//   usage: dictate [--realtime] [--hop s] [--left s] [--right s]
//          [--max-tokens n] [--quiet] <model folder> <file.wav> [language]
//   - --realtime: a packet every 20 ms of wall time, Process after each - the
//     time the stream needs shows as lag; without it, the next packet as soon
//     as Process is done (Process after each packet as well)
//   - --hop, --left, --right: the stream's options in seconds (defaults 0.5,
//     4 and 1.5, rounded to rows of 80 ms)
//   - --max-tokens: the most tokens giving text per stretch (default 512);
//     a stretch that reaches it ends there, maybe within a word
//   - --quiet: no line per event, only the result
//   - model folder: nvidia/parakeet-tdt-0.6b-v3 (config.json,
//     generation_config.json, model.safetensors, tokenizer.json)
//   - language: reported as given (Parakeet is not told the language)
//   e.g.   dictate vendor/models/parakeet-tdt-0.6b-v3 tests/data/asr/de_dictation.wav
//          dictate --realtime vendor/models/parakeet-tdt-0.6b-v3 tests/data/asr/de_long.wav
//
// - what it reports per update: how far the end of the committed audio lies
//   behind the audio (the commit lag) - with --realtime behind the wall time
//   since the start (a stream that falls behind shows it there), else behind
//   the audio fed plus the time Process took; and the time Process took
//   (what the tentative text waits for after its last hop)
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
  Realtime, Quiet: boolean;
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
  first := 1;
  while (first <= ParamCount) and (copy(ParamStr(first), 1, 2) = '--') do
  begin
    opt := LowerCaseU(StringToUtf8(copy(ParamStr(first), 3, MaxInt)));
    if opt = 'realtime' then
      Realtime := true
    else if opt = 'quiet' then
      Quiet := true
    else if ((opt = 'hop') or (opt = 'left') or (opt = 'right') or
             (opt = 'max-tokens')) and (first < ParamCount) then
    begin
      inc(first);
      value := GetExtended(pointer(StringToUtf8(ParamStr(first))), err);
      if err <> 0 then
        BadOption := StringToUtf8(ParamStr(first - 1) + ' ' + ParamStr(first))
      else if opt = 'hop' then
        Options.HopSeconds := value
      else if opt = 'left' then
        Options.LeftSeconds := value
      else if opt = 'max-tokens' then
      begin
        if (value < 1) or (value > MaxInt) or (value <> Int(value)) then
          BadOption := StringToUtf8(ParamStr(first - 1) + ' ' + ParamStr(first))
        else
          Options.Options.MaxNewTokens := Trunc(value);
      end
      else
        Options.RightSeconds := value;
    end
    else if BadOption = '' then
      BadOption := StringToUtf8(ParamStr(first));
    inc(first);
  end;
  SetLength(Args, ParamCount - first + 1);
  for i := first to ParamCount do
    Args[i - first] := ParamStr(i);
end;

type
  // what the run measured, per update
  TLags = record
    Commit, Busy: TDoubleDynArray;
    Count: PtrInt;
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
  for i := 1 to aCount - 1 do // insertion sort: a few hundred values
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
  samples: TSingleDynArray;
  rate, channels: integer;
  packet, pos, cnt: PtrInt;
  lags: TLags;
  text: RawUtf8;
  timer, total: TPrecisionTimer;
  start: Int64;
  busy, fedSeconds, took: double;
  note: RawUtf8;
  finished: boolean;
begin
  ReadArgs;
  if (length(Args) < 2) or (BadOption <> '') then
  begin
    if BadOption <> '' then
      ConsoleWrite('unexpected option %', [BadOption]);
    ConsoleWrite('usage: dictate [--realtime] [--hop s] [--left s] [--right s] ' +
      '[--max-tokens n] [--quiet] <model folder> <file.wav> [language]');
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
  if samples = nil then
    stream.Finish; // no audio: only the end
  lags.Count := 0;
  text := '';
  busy := 0;
  pos := 0;
  finished := false;
  total.Start;
  start := GetTickCount64;
  repeat
    if pos < length(samples) then
    begin
      cnt := packet;
      if cnt > length(samples) - pos then
        cnt := length(samples) - pos;
      if Realtime then
        // the packet is captured when its last sample is: wait for that
        while GetTickCount64 - start < Int64(pos + cnt) * 1000 div rate do
          SleepHiRes(1);
      if stream.Feed(@samples[pos], cnt) then
        inc(pos, cnt)
      else if not Quiet then
        ConsoleWrite('  (the stream is behind: the packet waits)', ccYellow);
      if pos >= length(samples) then
        stream.Finish;
    end;
    fedSeconds := pos / rate;
    repeat
      timer.Start;
      ev := stream.Process(u);
      took := timer.StopInMicroSec / 1e6;
      busy := busy + took;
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
    '% updates', [Sec(length(samples) / rate), total.Stop, Sec(busy),
    Sec(busy / (length(samples) / rate + 1e-9)), lags.Count]);
  ConsoleWrite('lag of the committed text: %', [Spread(lags.Commit, lags.Count)]);
  ConsoleWrite('time of Process per update: %', [Spread(lags.Busy,
    lags.Count)]);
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
