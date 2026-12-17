// LandrixAI - measurements for live dictation, slices L0a and L0b
// (docs/native-asr-live.md)
// - runs Parakeet TDT on windows of a clip, as a stream would see them, and
//   compares them with the offline pass over the whole clip; no stream code:
//   the clip is one stretch, its unnormalised log-mel frames are computed once
//   in double (for the rows of a window they are the frames a stream would
//   have) and cut into windows, normalised by option a, b or c
// - every Hop rows a window [CommitEnd - Left, e) is encoded; when rows are
//   due, the rows [e - Right - Hop, e - Right) are committed (windows with
//   nothing due are encoded and timed only, as a stream's tentative updates)
// - the committed rows of all windows, put together, are searched once: that
//   is the search of a stream that carries its state from window to window
//   (the search reads every row from the window that committed it), without
//   the resumable search of L1; a stretch that ends on the end token is
//   followed by a new search from CutFloor, as in the concept; one in the
//   final part ends the final search (column "ends" counts both; the
//   windows, the hop grid and the normalisation stay those of the clip);
//   for comparison every window is also searched
//   alone from the start token ("fresh": its tokens on the committed rows)
// - per setting: features and encoder rows of the committed rows against the
//   offline ones, the tokens of the joined search against the offline tokens
//   (edit distance, row shift of the matched ones, rows of 80 ms), its words and those of
//   the fresh searches against the offline text, and the encoder time per
//   second of audio
// - when transcripts.json beside the WAV file gives what was spoken, the words
//   of the joined search and of the offline pass are also counted against it
//   (as WordErrors of the tests: ASCII case and . , ! ? : ; ignored)
// - differences to a stream, by design of L0a: the audio peak is limited over
//   the whole clip as offline; the joined search has the offline step bound,
//   not the per-row budget of the concept, and no token limit (they decide
//   alike while no bound is reached); stretches end only on the end token
// - L0b: the same windows decoded as the stream will with the resumable
//   search of L1 - per update the committed search goes on from its state to
//   e - Right and pauses, a tentative search on a copy of the state goes on to
//   e; a committed search that ends (end token, per-row budget) ends the
//   stretch at CutFloor and a new search goes on from there; at the end of the
//   clip the final search; the step bound is the stream's per-row budget
//   (StreamRules); the text columns are those of this stream, "L0a" counts its
//   token edits against the joined search above (0 while no bound is reached
//   and no end token met)
// - lags (seconds, per text token of the committed text, from the end of its
//   encoder row): "commit" to the update that committed it, "tentative" to the
//   first update from which every later update shows it (committed and
//   tentative tokens alike up to it unchanged); an update happens at e (the
//   audio clock, the 40 samples and resampler delay left out) plus the time
//   it took (encoder and searches, measured); "revisions": updates whose shown
//   text took back a token an earlier update showed
// - --time: front end and encoder time per window length
//
//   usage: window-bench [options] <model folder> <file.wav>
//     --left 1,2,4        left context in seconds (rounded to rows of 80 ms)
//     --right 0.5,1,1.5   right context in seconds
//     --hop 0.5           hop in seconds
//     --norm abc          normalisation: a window, b running, c recent
//     --recent 10         seconds of option c
//     --time 2,4,6,8      window lengths to time (no window simulation)
//     --threads n         CPU threads (default: two thirds of the cores)
//     --show              print the committed text of every setting
//   e.g.   window-bench vendor/models/parakeet-tdt-0.6b-v3 tests/data/asr/de_long.wav
program window.bench;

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
  mormot.core.base,
  mormot.core.os,
  mormot.core.unicode,
  mormot.core.text,
  mormot.core.perf,
  mormot.core.variants,
  mormot.ai.infer.backend,
  mormot.ai.infer.backend.cpu,
  mormot.ai.infer.audio,
  mormot.ai.infer.model.parakeet;

const
  RATE = 16000;
  FRAME_SAMPLES = 160;   // the hop of the front end
  ROW_FRAMES = 8;        // frames per encoder row (three halvings)
  ROW_SECONDS = 0.08;
  HALF_WINDOW = 200;     // samples a frame reads past its centre (400 / 2)

type
  // the protected double-precision log-mel of the front end
  TMelAccess = class(TInferMelFrontEnd);

  TNorm = (nWindow, nRunning, nRecent);

  TSetting = record
    Left, Right, Hop: PtrInt; // rows
    Norm: TNorm;
  end;

  // what one setting gives
  TOutcome = record
    FeatMax, FeatRms: double;    // committed frames against offline
    RowMax, RowRel: double;      // committed rows: max |d|, |d| / |offline|
    TokenEdits, Tokens: PtrInt;  // edit distance of the text tokens
    WordEdits, Words: PtrInt;    // edit distance of the words
    FreshEdits: PtrInt;          // words of the windows searched alone
    SpokenEdits: PtrInt;         // words of the joined search against the
                                 // spoken text (-1: none known)
    ShiftMean: double;           // encoder rows of the matched tokens: mean |d|
    ShiftMax: PtrInt;
    EncodeSeconds: double;
    Windows: PtrInt;             // updates encoded, tentative-only ones counted
    Ends: PtrInt;                // end tokens the joined search met (the
                                 // stretch ends, or the final search)
    Text: RawUtf8;
    StreamVsL0a: PtrInt;         // token edits of the stream (L0b) against
                                 // the joined search of L0a
    CommitLag, TentativeLag: array[0..2] of double; // mean, 90 %, max
    Revisions: PtrInt;           // updates that took back a shown token
  end;

  // the stream of slice L0b: the resumable search of L1 carried on from
  // window to window
  TStreamRun = record
    Rules: TParakeetRules;
    State: TParakeetState;
    Steps: TParakeetSteps;       // the steps of the open stretch
    Taken: PtrInt;               // steps whose text tokens are in Ids
    Start: PtrInt;               // the first row of the open stretch
    Ids, Rows: TIntegerDynArray; // committed text tokens, clip rows
    Count: PtrInt;
    CommitClock: TDoubleDynArray; // per committed token: its update's time
    Ends: PtrInt;                // end tokens met by committed searches
    Cuts: TIntegerDynArray;      // Count when each stretch but the last ended
    CutCount: PtrInt;
    Shown: array of TIntegerDynArray; // per update: committed + tentative
    Clock: TDoubleDynArray;      // per update: its time
    Updates: PtrInt;
  end;

var
  Args: array of string;
  LeftList, RightList, TimeList: TDoubleDynArray;
  HopSeconds: double = 0.5;
  RecentSeconds: double = 10;
  NormSet: set of TNorm = [nWindow, nRunning, nRecent];
  Threads: integer = 0;
  Show: boolean = false;
  BadOption: RawUtf8;

  // the model and the clip
  Backend: TInferBackend;
  Encoder: TParakeetEncoder;
  Decoder: TParakeetDecoder;
  Search: TParakeetSearch;         // the stream's search (L0b)
  Text: TParakeetText;
  FrontEnd: TInferMelFrontEnd;
  Mels: PtrInt;
  Audio: TSingleDynArray;
  Raw: TDoubleDynArray;            // [ClipTotal, Mels] unnormalised log-mel
  ClipTotal, ClipValid: PtrInt;    // frames of the clip (ClipValid + padding)
  OffFeat, OffRows: TSingleDynArray;
  OffRowCount, Width: PtrInt;
  OffIds, OffRowsOfIds: TIntegerDynArray;
  OffText: RawUtf8;
  Spoken: RawUtf8;                 // from transcripts.json, '' if unknown

// a number with a dot as decimal separator, whatever the locale
function Num(aValue: double; const aFormat: string = '0.00'): RawUtf8;
begin
  result := StringReplaceAll(StringToUtf8(FormatFloat(aFormat, aValue)), ',', '.');
end;

{$ifdef OSWINDOWS}
/// opt out of Windows power throttling (EcoQoS), as llm-bench: a process
// without a visible window - e.g. started over SSH - is otherwise slowed down
// after a while, which spoils any long measurement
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

function SecondsToRows(aSeconds: double): PtrInt;
begin
  // the nearest row, halves up (docs/native-asr-live.md, Units and clocks)
  result := Trunc(aSeconds / ROW_SECONDS + 0.5);
end;

function ParseList(const aText: RawUtf8; out aList: TDoubleDynArray): boolean;
var
  parts: TRawUtf8DynArray;
  i, err: integer;
begin
  CsvToRawUtf8DynArray(pointer(aText), parts, ',');
  SetLength(aList, length(parts));
  result := parts <> nil;
  for i := 0 to high(parts) do
  begin
    aList[i] := GetExtended(pointer(parts[i]), err);
    if (err <> 0) or (parts[i] = '') or (aList[i] < 0) then
      result := false;
  end;
end;

procedure ReadArgs;
var
  i, first, err: integer;
  opt, val: RawUtf8;
  ok: boolean;
begin
  SetLength(LeftList, 3);
  LeftList[0] := 1;
  LeftList[1] := 2;
  LeftList[2] := 4;
  SetLength(RightList, 3);
  RightList[0] := 0.5;
  RightList[1] := 1;
  RightList[2] := 1.5;
  first := 1;
  while (first <= ParamCount) and (copy(ParamStr(first), 1, 2) = '--') do
  begin
    opt := LowerCaseU(StringToUtf8(copy(ParamStr(first), 3, MaxInt)));
    if opt = 'show' then
    begin
      Show := true;
      inc(first);
      continue;
    end;
    if first = ParamCount then
    begin
      BadOption := StringToUtf8(ParamStr(first));
      break;
    end;
    val := StringToUtf8(ParamStr(first + 1));
    ok := true;
    if opt = 'left' then
      ok := ParseList(val, LeftList)
    else if opt = 'right' then
      ok := ParseList(val, RightList)
    else if opt = 'time' then
      ok := ParseList(val, TimeList)
    else if opt = 'hop' then
    begin
      HopSeconds := GetExtended(pointer(val), err);
      ok := (err = 0) and (val <> '');
    end
    else if opt = 'recent' then
    begin
      RecentSeconds := GetExtended(pointer(val), err);
      ok := (err = 0) and (val <> '') and (RecentSeconds > 0);
    end
    else if opt = 'threads' then
    begin
      Threads := GetInteger(pointer(val), err);
      ok := (err = 0) and (val <> '');
    end
    else if opt = 'norm' then
    begin
      NormSet := [];
      for i := 1 to length(val) do
        case val[i] of
          'a':
            include(NormSet, nWindow);
          'b':
            include(NormSet, nRunning);
          'c':
            include(NormSet, nRecent);
        else
          ok := false;
        end;
      ok := ok and (NormSet <> []);
    end
    else
      ok := false;
    if not ok then
    begin
      BadOption := StringToUtf8(ParamStr(first)) + ' ' + val;
      break;
    end;
    inc(first, 2);
  end;
  SetLength(Args, ParamCount - first + 1);
  for i := first to ParamCount do
    Args[i - first] := ParamStr(i);
end;

// edit distance of two integer sequences; aMatchA/aMatchB list the indices
// the alignment keeps as equal
function Edits(const a, b: TIntegerDynArray; out aMatchA, aMatchB: TIntegerDynArray): PtrInt;
var
  d: TIntegerDynArray;
  n, m, i, j, w, c, k: PtrInt;
begin
  n := length(a);
  m := length(b);
  w := m + 1;
  SetLength(d, (n + 1) * w);
  for i := 0 to n do
    d[i * w] := i;
  for j := 0 to m do
    d[j] := j;
  for i := 1 to n do
    for j := 1 to m do
    begin
      c := d[(i - 1) * w + j - 1];
      if a[i - 1] <> b[j - 1] then
        inc(c);
      if d[(i - 1) * w + j] + 1 < c then
        c := d[(i - 1) * w + j] + 1;
      if d[i * w + j - 1] + 1 < c then
        c := d[i * w + j - 1] + 1;
      d[i * w + j] := c;
    end;
  result := d[n * w + m];
  // the matched pairs, walking back
  SetLength(aMatchA, n);
  SetLength(aMatchB, n);
  k := 0;
  i := n;
  j := m;
  while (i > 0) and (j > 0) do
    if (a[i - 1] = b[j - 1]) and (d[i * w + j] = d[(i - 1) * w + j - 1]) then
    begin
      aMatchA[k] := i - 1;
      aMatchB[k] := j - 1;
      inc(k);
      dec(i);
      dec(j);
    end
    else if d[i * w + j] = d[(i - 1) * w + j - 1] + 1 then
    begin
      dec(i);
      dec(j);
    end
    else if d[i * w + j] = d[(i - 1) * w + j] + 1 then
      dec(i)
    else
      dec(j);
  SetLength(aMatchA, k);
  SetLength(aMatchB, k);
end;

// the words of a text as numbers (one dictionary for both texts); aLoose
// compares them as WordErrors of tests/test.infer.asr.pas does: ASCII letters
// in lower case, . , ! ? : ; dropped
procedure WordIds(const aText: RawUtf8; var aDict: TRawUtf8DynArray;
  out aIds: TIntegerDynArray; aLoose: boolean = false);
var
  words: TRawUtf8DynArray;
  norm: RawUtf8;
  i, n, k, len: PtrInt;
  ch: AnsiChar;
begin
  if aLoose then
  begin
    FastSetString(norm, nil, length(aText));
    len := 0;
    for i := 1 to length(aText) do
    begin
      ch := aText[i];
      if ch in ['.', ',', '!', '?', ':', ';'] then
        continue;
      if ch in ['A'..'Z'] then
        inc(ch, 32);
      inc(len);
      norm[len] := ch;
    end;
    SetLength(norm, len);
    CsvToRawUtf8DynArray(pointer(norm), words, ' ');
  end
  else
    CsvToRawUtf8DynArray(pointer(aText), words, ' ');
  SetLength(aIds, length(words));
  n := 0;
  for i := 0 to high(words) do
  begin
    if words[i] = '' then
      continue;
    k := FindRawUtf8(aDict, words[i]);
    if k < 0 then
    begin
      k := length(aDict);
      AddRawUtf8(aDict, words[i]);
    end;
    aIds[n] := k;
    inc(n);
  end;
  SetLength(aIds, n);
end;

// the text tokens of the steps with the absolute row of each
procedure TextTokens(const aSteps: TParakeetSteps; aFirstRow, aFrom, aTo: PtrInt;
  var aIds, aRows: TIntegerDynArray; var aCount: PtrInt);
var
  i, row: PtrInt;
begin
  for i := 0 to aSteps.Count - 1 do
  begin
    if (aSteps.Tokens[i] = Decoder.Config.Eos) or
       not Text.HasText(aSteps.Tokens[i]) then
      continue;
    row := aFirstRow + aSteps.Frames[i];
    if (row < aFrom) or (row >= aTo) then
      continue;
    if aCount = length(aIds) then
    begin
      SetLength(aIds, NextGrow(aCount));
      SetLength(aRows, length(aIds));
    end;
    aIds[aCount] := aSteps.Tokens[i];
    aRows[aCount] := row;
    inc(aCount);
  end;
end;

// the spoken text of a clip from transcripts.json beside it ('' if none)
function SpokenText(const aFile: TFileName): RawUtf8;
var
  doc: TDocVariantData;
  clips: PDocVariantData;
  i: PtrInt;
begin
  result := '';
  if not doc.InitJsonFromFile(ExtractFilePath(aFile) + 'transcripts.json',
     JSON_FAST_FLOAT) then
    exit;
  if not doc.GetAsArray('clips', clips) then
    exit;
  for i := 0 to clips^.Count - 1 do
    if _Safe(clips^.Values[i])^.U['file'] = StringToUtf8(ExtractFileName(aFile)) then
      result := _Safe(clips^.Values[i])^.U['text'];
end;

// the words of the spoken text
function SpokenWordCount: PtrInt;
var
  dict: TRawUtf8DynArray;
  a: TIntegerDynArray;
begin
  WordIds(Spoken, dict, a, true);
  result := length(a);
end;

// the word edits of aText against the spoken text (-1 when none is known)
function SpokenEdits(const aText: RawUtf8): PtrInt;
var
  dict: TRawUtf8DynArray;
  a, b, ma, mb: TIntegerDynArray;
begin
  result := -1;
  if Spoken = '' then
    exit;
  WordIds(Spoken, dict, a, true);
  WordIds(aText, dict, b, true);
  result := Edits(a, b, ma, mb);
end;

procedure LoadClip(const aFile: TFileName);
var
  samples: TSingleDynArray;
  fileRate, channels: integer;
  steps: TParakeetSteps;
  rows: TIntegerDynArray;
  n: PtrInt;
begin
  InferWavLoad(aFile, samples, fileRate, channels);
  if fileRate <> RATE then
    InferResample(pointer(samples), length(samples), fileRate, RATE, Audio)
  else
    Audio := samples;
  InferAudioLimitPeak(pointer(Audio), length(Audio));
  TMelAccess(FrontEnd).LogMel(pointer(Audio), length(Audio), Raw, ClipTotal,
    ClipValid);
  // the offline pass, as TNativeAsrParakeet.Piece runs it
  FrontEnd.Compute(pointer(Audio), length(Audio), OffFeat, ClipTotal, ClipValid);
  if ClipValid < ROW_FRAMES then
    raise Exception.Create('the clip is shorter than one encoder row (80 ms)');
  Encoder.Encode(pointer(OffFeat), ClipTotal, ClipValid, OffRows);
  OffRowCount := Encoder.RowCount(ClipValid);
  Width := length(OffRows) div OffRowCount;
  Decoder.Decode(pointer(OffRows), OffRowCount, ClipTotal, steps);
  n := 0;
  TextTokens(steps, 0, 0, OffRowCount, OffIds, rows, n);
  SetLength(OffIds, n);
  OffRowsOfIds := copy(rows, 0, n);
  OffText := Text.Decode(OffIds);
end;

// the features of the frames [aFirst, aFirst + aCount) of the clip, the last
// aPadding of them zero (the padding frame), normalised by aNorm as heard up to
// frame aHeard
procedure WindowFeatures(aFirst, aCount, aPadding, aHeard: PtrInt; aNorm: TNorm;
  out aFeat: TSingleDynArray);
var
  m, t, s0, s1: PtrInt;
  mean, std, d: double;
begin
  SetLength(aFeat, aCount * Mels); // zeroed: the padding frame
  case aNorm of
    nWindow:
      begin
        s0 := aFirst;
        s1 := aFirst + aCount - aPadding;
      end;
    nRunning:
      begin
        s0 := 0;
        s1 := aHeard;
      end;
  else
    begin
      s1 := aHeard;
      s0 := s1 - Trunc(RecentSeconds * RATE / FRAME_SAMPLES);
      if s0 < 0 then
        s0 := 0;
    end;
  end;
  for m := 0 to Mels - 1 do
  begin
    mean := 0;
    for t := s0 to s1 - 1 do
      mean := mean + Raw[t * Mels + m];
    if s1 > s0 then
      mean := mean / (s1 - s0);
    std := 0;
    if s1 - s0 > 1 then
    begin
      for t := s0 to s1 - 1 do
      begin
        d := Raw[t * Mels + m] - mean;
        std := std + d * d;
      end;
      std := Sqrt(std / (s1 - s0 - 1));
    end;
    for t := 0 to aCount - aPadding - 1 do
      aFeat[t * Mels + m] := (Raw[(aFirst + t) * Mels + m] - mean) / (std + 1e-5);
  end;
end;

// the joined search over the rows [0, aRows) of aFrames frames as the stream
// runs it: when a committed search ends on the end token before row aCommitted,
// the stretch ends and the next one starts at CutFloor with a new search from
// the start token; an end token from row aCommitted on is met by the final
// search and ends it (docs/native-asr-live.md, The search state); aSteps get
// clip rows in Frames, aNextRow is NextRow of the last stretch
procedure JoinedSearch(const aJoined: TSingleDynArray; aRows, aFrames,
  aCommitted: PtrInt; out aSteps: TParakeetSteps; out aNextRow, aEnds: PtrInt);
var
  s: TParakeetSteps;
  start, n, i, l, cut: PtrInt;
begin
  aSteps.Count := 0;
  aSteps.Tokens := nil;
  aSteps.Durations := nil;
  aSteps.Frames := nil;
  aEnds := 0;
  start := 0;
  aNextRow := 0;
  while start < aRows do
  begin
    n := aRows - start;
    // the step bound of the stretch: its frames, as offline (RowCount of
    // aFrames - 8 * start is RowCount(aFrames) - start)
    Decoder.Decode(@aJoined[start * Width], n, aFrames - start * ROW_FRAMES, s);
    SetLength(aSteps.Tokens, aSteps.Count + s.Count);
    SetLength(aSteps.Durations, aSteps.Count + s.Count);
    SetLength(aSteps.Frames, aSteps.Count + s.Count);
    for i := 0 to s.Count - 1 do
    begin
      aSteps.Tokens[aSteps.Count + i] := s.Tokens[i];
      aSteps.Durations[aSteps.Count + i] := s.Durations[i];
      aSteps.Frames[aSteps.Count + i] := start + s.Frames[i];
    end;
    inc(aSteps.Count, s.Count);
    aNextRow := start;
    if s.Count = 0 then
      break;
    l := s.Count - 1;
    aNextRow := start + s.Frames[l] + s.Durations[l];
    if s.Tokens[l] <> Decoder.Config.Eos then
      break; // the rows ran out (or the length bound, not met by speech)
    inc(aEnds); // every end token, also the one that ends the final search
    if start + s.Frames[l] >= aCommitted then
      break; // the final search ends on it
    // CutFloor = max(1, NextRow, 1 + row of the last step), in the stretch
    cut := s.Frames[l] + s.Durations[l];
    if cut < s.Frames[l] + 1 then
      cut := s.Frames[l] + 1;
    inc(start, cut);
    aNextRow := start;
  end;
end;

procedure ClearSteps(var aSteps: TParakeetSteps);
begin
  aSteps.Count := 0;
  aSteps.Tokens := nil;
  aSteps.Durations := nil;
  aSteps.Frames := nil;
end;

// the text tokens of the steps from aFrom on, appended with clip rows
procedure AppendText(const aSteps: TParakeetSteps; aFrom, aFirstRow: PtrInt;
  var aIds, aRows: TIntegerDynArray; var aCount: PtrInt);
var
  i: PtrInt;
begin
  for i := aFrom to aSteps.Count - 1 do
    if (aSteps.Tokens[i] <> Decoder.Config.Eos) and
       Text.HasText(aSteps.Tokens[i]) then
    begin
      if aCount >= length(aIds) then
        SetLength(aIds, NextGrow(aCount));
      if aCount >= length(aRows) then
        SetLength(aRows, length(aIds));
      aIds[aCount] := aSteps.Tokens[i];
      aRows[aCount] := aFirstRow + aSteps.Frames[i];
      inc(aCount);
    end;
end;

procedure StreamOpen(out aStream: TStreamRun);
begin
  Decoder.StreamRules(aStream.Rules);
  TParakeetGreedy.Start(aStream.Rules, aStream.State);
  ClearSteps(aStream.Steps);
  aStream.Taken := 0;
  aStream.Start := 0;
  aStream.Ids := nil;
  aStream.Rows := nil;
  aStream.Count := 0;
  aStream.CommitClock := nil;
  aStream.Ends := 0;
  aStream.Shown := nil;
  aStream.Clock := nil;
  aStream.Updates := 0;
  aStream.Cuts := nil;
  aStream.CutCount := 0;
end;

// the committed search on aCount rows of a window from clip row aFirst: on to
// clip row aStop, pausing there - or, aFinal, the final search, ending there;
// a committed search that ends (end token, budget) ends the stretch at
// CutFloor, and a new search goes on from there in the same window
procedure StreamCommit(var aStream: TStreamRun; aRows: PSingleArray;
  aFirst, aCount, aStop: PtrInt; aFinal: boolean);
var
  cut: PtrInt;
begin
  cut := 0; // set before the loop condition reads it
  repeat
    Search.SetRows(aRows, aFirst - aStream.Start, aCount);
    Search.Resume(aStream.State, aStop - aStream.Start, aFinal, aStream.Rules,
      aStream.Steps);
    AppendText(aStream.Steps, aStream.Taken, aStream.Start, aStream.Ids,
      aStream.Rows, aStream.Count);
    aStream.Taken := aStream.Steps.Count;
    if aStream.State.Stop = pstEnd then
      inc(aStream.Ends);
    if aFinal or not (aStream.State.Stop in [pstEnd, pstBudget, pstTokens]) then
      break;
    if aStream.CutCount >= length(aStream.Cuts) then
      SetLength(aStream.Cuts, NextGrow(aStream.CutCount));
    aStream.Cuts[aStream.CutCount] := aStream.Count;
    inc(aStream.CutCount);
    cut := aStream.Start + ParakeetCutFloor(aStream.State);
    aStream.Start := cut;
    TParakeetGreedy.Start(aStream.Rules, aStream.State);
    ClearSteps(aStream.Steps);
    aStream.Taken := 0;
  until cut >= aStop;
end;

// what the stream shows after an update: the committed tokens, and with
// aTentative those of a search on a copy of the state on to the window's end
procedure StreamShow(var aStream: TStreamRun; aRows: PSingleArray;
  aFirst, aCount: PtrInt; aTentative: boolean);
var
  tentative: TParakeetState;
  steps: TParakeetSteps;
  ids, rows: TIntegerDynArray;
  n: PtrInt;
begin
  ids := copy(aStream.Ids, 0, aStream.Count);
  rows := copy(aStream.Rows, 0, aStream.Count);
  n := aStream.Count;
  if aTentative and (aStream.State.Stop in [pstNone, pstPaused]) then
  begin
    tentative := aStream.State;
    ClearSteps(steps); // its own arrays: a copy of aStream.Steps shares them
    Search.SetRows(aRows, aFirst - aStream.Start, aCount);
    Search.Resume(tentative, aFirst + aCount - aStream.Start, false,
      aStream.Rules, steps);
    AppendText(steps, 0, aStream.Start, ids, rows, n);
  end;
  SetLength(ids, n);
  if aStream.Updates >= length(aStream.Shown) then
  begin
    SetLength(aStream.Shown, NextGrow(aStream.Updates));
    SetLength(aStream.Clock, length(aStream.Shown));
  end;
  aStream.Shown[aStream.Updates] := ids;
  inc(aStream.Updates);
end;

// the committed text: each stretch decoded alone (Decode drops the space its
// first piece starts with), joined by a space as AsrJoin joins the pieces of
// a language written with spaces
function StreamText(const aStream: TStreamRun): RawUtf8;
var
  i, from, upto: PtrInt;
  part: RawUtf8;
begin
  result := '';
  from := 0;
  for i := 0 to aStream.CutCount do
  begin
    if i < aStream.CutCount then
      upto := aStream.Cuts[i]
    else
      upto := aStream.Count;
    if upto > from then
    begin
      part := Text.Decode(copy(aStream.Ids, from, upto - from));
      if part <> '' then
        if result = '' then
          result := part
        else
          result := result + ' ' + part;
    end;
    from := upto;
  end;
end;

// the tokens two lists share from their start
function CommonPrefix(const a, b: TIntegerDynArray; aCountB: PtrInt): PtrInt;
begin
  result := 0;
  while (result < length(a)) and (result < aCountB) and (a[result] = b[result]) do
    inc(result);
end;

// mean, 90th percentile and maximum of aValues
procedure Spread(var aValues: TDoubleDynArray; aCount: PtrInt;
  out aSpread: array of double);
var
  i: PtrInt;
  sum: double;
begin
  aSpread[0] := 0;
  aSpread[1] := 0;
  aSpread[2] := 0;
  if aCount <= 0 then
    exit;
  SetLength(aValues, aCount);
  QuickSortDouble(pointer(aValues), 0, aCount - 1);
  sum := 0;
  for i := 0 to aCount - 1 do
    sum := sum + aValues[i];
  aSpread[0] := sum / aCount;
  aSpread[1] := aValues[(aCount * 9 + 9) div 10 - 1]; // the nearest rank
  aSpread[2] := aValues[aCount - 1];
end;

// the lags and revisions of the stream (see the header)
procedure StreamLags(const aStream: TStreamRun; var aOut: TOutcome);
var
  prefix, least: TIntegerDynArray;
  commit, tentative: TDoubleDynArray;
  v, k, u: PtrInt;
begin
  SetLength(prefix, aStream.Updates);
  SetLength(least, aStream.Updates + 1);
  for v := 0 to aStream.Updates - 1 do
    prefix[v] := CommonPrefix(aStream.Shown[v], aStream.Ids, aStream.Count);
  // least[u]: the fewest final tokens any update from u on shows unchanged
  least[aStream.Updates] := aStream.Count;
  for v := aStream.Updates - 1 downto 0 do
  begin
    least[v] := least[v + 1];
    if prefix[v] < least[v] then
      least[v] := prefix[v];
  end;
  SetLength(commit, aStream.Count);
  SetLength(tentative, aStream.Count);
  u := 0;
  for k := 0 to aStream.Count - 1 do
  begin
    commit[k] := aStream.CommitClock[k] - (aStream.Rows[k] + 1) * ROW_SECONDS;
    while (u < aStream.Updates) and (least[u] <= k) do
      inc(u);
    if u < aStream.Updates then
      tentative[k] := aStream.Clock[u] - (aStream.Rows[k] + 1) * ROW_SECONDS
    else
      tentative[k] := commit[k];
  end;
  Spread(commit, aStream.Count, aOut.CommitLag);
  Spread(tentative, aStream.Count, aOut.TentativeLag);
  aOut.Revisions := 0;
  for v := 1 to aStream.Updates - 1 do
    if CommonPrefix(aStream.Shown[v - 1], aStream.Shown[v],
         length(aStream.Shown[v])) < length(aStream.Shown[v - 1]) then
      inc(aOut.Revisions);
end;

procedure Simulate(const aSet: TSetting; out aOut: TOutcome);
var
  ids, idRows, ma, mb, wa, wb, offWords, winWords: TIntegerDynArray;
  dict: TRawUtf8DynArray;
  feat, rows, joined: TSingleDynArray;
  steps: TParakeetSteps;
  stream: TStreamRun;
  covered: TBooleanDynArray;
  jids, jrows: TIntegerDynArray;
  count, e, eMax, cs, ce, ws, first, frames, padding, valid, nrows, heard,
    commitEnd, ends, r, c, i, t, before: PtrInt;
  last, commit: boolean;
  d, sumF, sumD, sumO, encode, clock: double;
  nF: Int64;
  timer: TPrecisionTimer;
begin
  FillCharFast(aOut, SizeOf(aOut), 0);
  count := 0;
  sumF := 0;
  nF := 0;
  sumD := 0;
  sumO := 0;
  SetLength(joined, OffRowCount * Width);
  SetLength(covered, OffRowCount); // the rows of joined some window gave
  StreamOpen(stream);
  // the rows a stream has complete before the end: every frame's window inside
  // the clip
  eMax := ((length(Audio) - HALF_WINDOW) div FRAME_SAMPLES + 1) div ROW_FRAMES;
  ce := 0;
  e := 0;
  commitEnd := 0; // min(NextRow, e) of the last update, as the stream keeps it
  repeat
    inc(e, aSet.Hop);
    last := e > eMax;
    commit := true;
    cs := ce;
    if last then
    begin
      // the end of the clip: the rest, with the offline end frames
      if ce >= OffRowCount then
        break; // the regular updates committed every row
      ce := OffRowCount;
    end
    else if e - aSet.Right <= ce then
      // nothing to commit yet: the stream still encodes the window for its
      // tentative text, so it is encoded and timed, not searched
      commit := false
    else
      ce := e - aSet.Right;
    // the window starts Left rows before CommitEnd (Windows in the concept):
    // rows between the last commit and NextRow were jumped and are not read
    ws := commitEnd - aSet.Left;
    if ws < 0 then
      ws := 0;
    first := ws * ROW_FRAMES;
    if last then
    begin
      frames := ClipTotal - first;
      padding := ClipTotal - ClipValid;
      heard := ClipValid;
    end
    else
    begin
      frames := e * ROW_FRAMES - first;
      padding := 0;
      heard := e * ROW_FRAMES;
    end;
    valid := frames - padding;
    if valid <= 0 then
      // only the last window (a regular one ends past CommitEnd): Left 0 and
      // the search jumped past every row left, nothing to read
      break;
    WindowFeatures(first, frames, padding, heard, aSet.Norm, feat);
    // the committed frames against the offline features
    for t := cs * ROW_FRAMES to ce * ROW_FRAMES - 1 do
      if (t >= first) and (t < ClipValid) then
        for i := 0 to Mels - 1 do
        begin
          d := Abs(feat[(t - first) * Mels + i] - OffFeat[t * Mels + i]);
          if d > aOut.FeatMax then
            aOut.FeatMax := d;
          sumF := sumF + d * d;
          inc(nF);
        end;
    timer.Start;
    Encoder.Encode(pointer(feat), frames, valid, rows);
    encode := timer.StopInMicroSec / 1e6;
    aOut.EncodeSeconds := aOut.EncodeSeconds + encode;
    inc(aOut.Windows);
    nrows := Encoder.RowCount(valid);
    // the committed rows against the offline rows
    for r := cs to ce - 1 do
      if (r >= ws) and (r - ws < nrows) and (r < OffRowCount) then
      begin
        covered[r] := true;
        for c := 0 to Width - 1 do
        begin
          d := Abs(rows[(r - ws) * Width + c] - OffRows[r * Width + c]);
          if d > aOut.RowMax then
            aOut.RowMax := d;
          sumD := sumD + d * d;
          sumO := sumO + Sqr(OffRows[r * Width + c]);
          joined[r * Width + c] := rows[(r - ws) * Width + c];
        end;
      end;
    if commit then
    begin
      // the window searched alone from the start token ("fresh")
      Decoder.Decode(pointer(rows), nrows, frames, steps);
      TextTokens(steps, ws, cs, ce, ids, idRows, count);
    end;
    // the stream (L0b): commit, then the tentative text, timed with the
    // encoder as the time of the update
    before := stream.Count;
    timer.Start;
    if commit then
      StreamCommit(stream, pointer(rows), ws, nrows, ce, last);
    StreamShow(stream, pointer(rows), ws, nrows, not last);
    if last then
      clock := length(Audio) / RATE
    else
      clock := e * ROW_SECONDS;
    clock := clock + encode + timer.StopInMicroSec / 1e6;
    stream.Clock[stream.Updates - 1] := clock;
    if length(stream.CommitClock) < stream.Count then
      SetLength(stream.CommitClock, length(stream.Ids));
    for i := before to stream.Count - 1 do
      stream.CommitClock[i] := clock;
    // CommitEnd = min(NextRow, e), NextRow of the open stretch
    if not last then
    begin
      commitEnd := stream.Start + stream.State.NextRow;
      if commitEnd > e then
        commitEnd := e;
    end;
  until last;
  // the fresh searches: their words only
  SetLength(ids, count);
  WordIds(OffText, dict, offWords);
  WordIds(Text.Decode(ids), dict, winWords);
  aOut.FreshEdits := Edits(offWords, winWords, wa, wb);
  // the joined search of L0a over the same committed rows, for comparison
  JoinedSearch(joined, OffRowCount, ClipTotal, cs, steps, t, ends);
  count := 0;
  TextTokens(steps, 0, 0, OffRowCount, jids, jrows, count);
  SetLength(jids, count);
  // the stream's committed tokens give the text columns
  ids := copy(stream.Ids, 0, stream.Count);
  idRows := copy(stream.Rows, 0, stream.Count);
  aOut.Ends := stream.Ends;
  aOut.StreamVsL0a := Edits(jids, ids, ma, mb);
  // the joined search may read a row no window gave (the stream jumped it, or
  // went on another way): then it searched zeros, and the comparison is void
  for i := 0 to steps.Count - 1 do
    if (steps.Frames[i] < OffRowCount) and not covered[steps.Frames[i]] then
    begin
      aOut.StreamVsL0a := -1;
      break;
    end;
  StreamLags(stream, aOut);
  if nF > 0 then
    aOut.FeatRms := Sqrt(sumF / nF);
  if sumO > 0 then
    aOut.RowRel := Sqrt(sumD / sumO);
  aOut.Tokens := length(OffIds);
  aOut.TokenEdits := Edits(OffIds, ids, ma, mb);
  for i := 0 to high(ma) do
  begin
    t := Abs(OffRowsOfIds[ma[i]] - idRows[mb[i]]);
    aOut.ShiftMean := aOut.ShiftMean + t;
    if t > aOut.ShiftMax then
      aOut.ShiftMax := t;
  end;
  if ma <> nil then
    aOut.ShiftMean := aOut.ShiftMean / length(ma);
  aOut.Text := StreamText(stream);
  aOut.SpokenEdits := SpokenEdits(aOut.Text);
  WordIds(aOut.Text, dict, winWords);
  aOut.Words := length(offWords);
  aOut.WordEdits := Edits(offWords, winWords, wa, wb);
end;

procedure TimeWindows;
var
  i, k, n, frames, valid: PtrInt;
  feat, rows: TSingleDynArray;
  timer: TPrecisionTimer;
  fe, enc, best: double;
begin
  ConsoleWrite('window s | front end s | encoder s (best of 3) | per audio s');
  for i := 0 to high(TimeList) do
  begin
    n := Trunc(TimeList[i] * RATE);
    if (n < FRAME_SAMPLES) or (n > length(Audio)) then
    begin
      ConsoleWrite('%: skipped (clip has % s)', [Num(TimeList[i]),
        Num(length(Audio) / RATE)]);
      continue;
    end;
    timer.Start;
    FrontEnd.Compute(pointer(Audio), n, feat, frames, valid);
    fe := timer.StopInMicroSec / 1e6;
    Encoder.Encode(pointer(feat), frames, valid, rows); // warm-up
    best := 1e9;
    for k := 1 to 3 do
    begin
      timer.Start;
      Encoder.Encode(pointer(feat), frames, valid, rows);
      enc := timer.StopInMicroSec / 1e6;
      if enc < best then
        best := enc;
    end;
    ConsoleWrite('% | % | % | %', [Num(TimeList[i]), Num(fe, '0.000'),
      Num(best, '0.000'), Num((fe + best) / TimeList[i], '0.000')]);
  end;
end;

const
  NORM_NAME: array[TNorm] of RawUtf8 = ('a', 'b', 'c');

procedure Run;
var
  cfg: TInferMelConfig;
  dir: TFileName;
  timer: TPrecisionTimer;
  s: TSetting;
  o: TOutcome;
  li, ri: PtrInt;
  n: TNorm;
begin
  ReadArgs;
  if (length(Args) <> 2) or (BadOption <> '') then
  begin
    if BadOption <> '' then
      ConsoleWrite('unexpected option %', [BadOption]);
    ConsoleWrite('usage: window-bench [--left 1,2,4] [--right 0.5,1,1.5] ' +
      '[--hop 0.5] [--norm abc] [--recent 10] [--time 2,4,6] [--threads n] ' +
      '[--show] <model folder> <file.wav>');
    ExitCode := 2;
    exit;
  end;
  dir := IncludeTrailingPathDelimiter(Args[0]);
  {$ifdef OSWINDOWS}
  NoPowerThrottling;
  {$endif OSWINDOWS}
  timer.Start;
  Backend := TInferCpuFastBackend.Create(Threads);
  try
    Encoder := TParakeetEncoder.Create(dir, Backend);
    Decoder := TParakeetDecoder.Create(dir, Backend);
    Search := TParakeetSearch.Create(Decoder);
    Text := TParakeetText.Create(dir + 'tokenizer.json');
    InferMelConfigParakeet(cfg);
    FrontEnd := TInferMelFrontEnd.Create(cfg);
    Mels := cfg.MelBins;
    if (Encoder.Config.SubStages <> 3) or (Mels <> Encoder.Config.MelBins) then
      raise Exception.Create('an encoder of 8 frames per row and the mel bins ' +
        'of the front end expected');
    ConsoleWrite('model loaded in % s', [Num(timer.StopInMicroSec / 1e6)]);
    LoadClip(Args[1]);
    Spoken := SpokenText(Args[1]);
    ConsoleWrite('% s of audio, % rows; offline: % text tokens', [
      Num(length(Audio) / RATE), OffRowCount, length(OffIds)]);
    ConsoleWrite(OffText, ccWhite);
    if Spoken <> '' then
      ConsoleWrite('spoken (transcripts.json): % words; the offline text: % ' +
        'word edits against it', [SpokenWordCount, SpokenEdits(OffText)]);
    if TimeList <> nil then
    begin
      TimeWindows;
      exit;
    end;
    s.Hop := SecondsToRows(HopSeconds);
    if s.Hop < 1 then
      s.Hop := 1;
    ConsoleWrite('hop % rows (% s); feature max|rms, row max|rel, token edits, ' +
      'word edits (stream; fresh), row shift mean|max, windows, encoder s per ' +
      'audio s, end tokens met by the stream; L0b: token edits against the ' +
      'joined search of L0a (-1: void), lags commit and tentative (mean|p90|max s), ' +
      'revisions', [s.Hop,
      Num(s.Hop * ROW_SECONDS)]);
    ConsoleWrite('left s | right s | norm | feat max | feat rms | row max | ' +
      'row rel | tokens | words | fresh | spoken | shift | windows | enc/s | ' +
      'ends | L0a | commit lag | tentative lag | revisions');
    for li := 0 to high(LeftList) do
      for ri := 0 to high(RightList) do
        for n := low(TNorm) to high(TNorm) do
          if n in NormSet then
          begin
            s.Left := SecondsToRows(LeftList[li]);
            s.Right := SecondsToRows(RightList[ri]);
            s.Norm := n;
            Simulate(s, o);
            ConsoleWrite('% | % | % | % | % | % | % | %/% | %/% | % | % | %|% | % | % | % | ' +
              '% | %|%|% | %|%|% | %', [
              Num(s.Left * ROW_SECONDS), Num(s.Right * ROW_SECONDS),
              NORM_NAME[n], Num(o.FeatMax, '0.000'), Num(o.FeatRms, '0.000'),
              Num(o.RowMax, '0.000'), Num(o.RowRel, '0.000'), o.TokenEdits,
              o.Tokens, o.WordEdits, o.Words, o.FreshEdits, o.SpokenEdits,
              Num(o.ShiftMean),
              o.ShiftMax, o.Windows,
              Num(o.EncodeSeconds / (length(Audio) / RATE), '0.000'), o.Ends,
              o.StreamVsL0a, Num(o.CommitLag[0]), Num(o.CommitLag[1]),
              Num(o.CommitLag[2]), Num(o.TentativeLag[0]),
              Num(o.TentativeLag[1]), Num(o.TentativeLag[2]), o.Revisions]);
            if Show then
              ConsoleWrite('  %', [o.Text]);
          end;
  finally
    FrontEnd.Free;
    Text.Free;
    Search.Free;
    Decoder.Free; // before the backend
    Encoder.Free;
    Backend.Free;
  end;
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
