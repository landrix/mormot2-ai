/// LandrixAI - speech recognition (ASR): the interface every engine implements
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - IAsrTranscriber turns mono audio into text; mormot.ai.asr.native runs it
//   on the native engine (docs/native-asr.md)
// - IAsrStreamer opens an IAsrStream: live dictation, text while the audio
//   arrives (docs/native-asr-live.md)
// - long audio is cut into pieces by our rule (AsrSplit): at the quietest
//   moment of the last part of each piece, so that a cut falls between words
//   where the audio allows it; the texts of the pieces are joined with a space,
//   or without one for languages written without spaces (AsrJoin)
unit mormot.ai.asr;

{
  *****************************************************************************

    - TAsrOptions, TAsrPiece, TAsrResult: what a transcription takes and gives
    - IAsrTranscriber: the interface of a speech recognition engine
    - IAsrStream, IAsrStreamer: live dictation (streaming)
    - TAsrQuiet: quiet frames of a stream (its pause and idle rules)
    - AsrSplit, AsrJoin: long audio in pieces, their texts as one

  *****************************************************************************
}

interface

{$I mormot.defines.inc}

uses
  sysutils,
  mormot.core.base,
  mormot.core.os,
  mormot.core.unicode,
  mormot.core.text;

const
  /// the default longest piece of a transcription, in seconds (our choice)
  ASR_PIECE_SECONDS = 30;
  /// the default most tokens a piece may generate
  ASR_MAX_NEW_TOKENS = 512;
  /// the default hop of a stream, in seconds (docs/native-asr-live.md)
  ASR_STREAM_HOP = 0.5;
  /// the default left context of a stream's windows, in seconds
  ASR_STREAM_LEFT = 4;
  /// the default right context of a stream's commits, in seconds (our
  // choice: docs/native-asr-live.md, Word loss)
  ASR_STREAM_RIGHT = 3;
  /// the default most audio a stream holds fed but not committed, in seconds
  ASR_STREAM_BACKLOG = 10;
  /// the default quiet time that ends a stretch of a stream, in seconds
  ASR_STREAM_PAUSE = 0.8;
  /// the default time of sound that opens a stretch, in seconds
  ASR_STREAM_MIN_SPEECH = 0.2;
  /// the default audio a stretch starts with before its sound, in seconds
  // - our rule; other values move the row grid of the stretch and with it
  // where the windowed search loses words (docs/native-asr-live.md, L3)
  ASR_STREAM_PRE_ROLL = 0.3;
  /// the default longest stretch of a stream without a pause, in seconds
  ASR_STREAM_MAX_STRETCH = 30;

  /// the samples of a quiet-rule frame at 16 kHz (10 ms)
  ASR_QUIET_FRAME = 160;
  /// a frame is quiet below this energy whatever the noise: the sum of squares
  // of a frame at a mean power of -60 dBFS (160 * 1e-6) - our rule, chosen on
  // the clips of tests/data/asr (their room noise lies near -70 dBFS)
  ASR_QUIET_FLOOR = 1.6e-4;
  /// a frame is quiet below this factor times the noise: 10 dB (our rule)
  ASR_QUIET_FACTOR = 10;
  /// the frames the noise is estimated over: the last 10 s
  ASR_QUIET_HISTORY = 1000;
  /// fewer earlier frames than this (1 s) give no noise estimate: the noise
  // then counts as 0, so that only the floor decides (sound in the first
  // frames opens a stretch at once)
  ASR_QUIET_MIN_HISTORY = 100;

type
  /// raised by the speech recognition
  EAsrError = class(ESynException);

  /// what a transcription takes
  TAsrOptions = record
    /// the language spoken, as a code or name the engine knows ('de',
    // 'German'); '' lets the model detect it - Parakeet is not told the
    // language and reports this one as given
    Language: RawUtf8;
    /// a context for the model: words and names to expect (hot words) - the
    // engine passes it as the model takes it, or ignores it (Parakeet)
    Context: RawUtf8;
    /// the longest piece in seconds; 0 = ASR_PIECE_SECONDS - an engine
    // refuses lengths it cannot hold (TNativeAsrQwen3: 1 to 300 s)
    PieceSeconds: double;
    /// the most tokens a piece may generate; 0 = ASR_MAX_NEW_TOKENS, a
    // negative value is refused; Qwen3-ASR caps a large one by the model's
    // positions, Parakeet counts the tokens that give text
    MaxNewTokens: integer;
  end;

  /// one piece of a transcription
  TAsrPiece = record
    /// the start and the end in the audio, in seconds
    StartSeconds, EndSeconds: double;
    /// the text of the piece
    Text: RawUtf8;
    /// the language the model wrote it in; when it gave none, the forced
    // language of the options ('' when none was forced either)
    Language: RawUtf8;
    /// the tokens generated (Parakeet: the tokens that give text)
    Tokens: integer;
    /// false when the piece hit MaxNewTokens before it ended, or (Parakeet)
    // when the search stopped at its length bound before the end of the audio
    Complete: boolean;
  end;
  TAsrPieceDynArray = array of TAsrPiece;

  /// what a transcription gives
  TAsrResult = record
    /// the text of all pieces, joined
    Text: RawUtf8;
    /// the language: the forced one, else the one of the first piece that has
    // one ('' when none has)
    Language: RawUtf8;
    /// the pieces, in order
    Pieces: TAsrPieceDynArray;
    /// the length of the audio, in seconds
    AudioSeconds: double;
    /// the time of the features and the encoder, and of the decoding
    EncodeSeconds, DecodeSeconds: double;
    /// the tokens generated, all pieces together
    Tokens: integer;
  end;

  /// a speech recognition engine
  IAsrTranscriber = interface
    ['{6A1B0D2E-3C4F-4E7A-9B58-2D41C7E9A613}']
    /// the text of aCount mono samples at aSampleRate (resampled as needed)
    // - raises EAsrError (or the engine's exception) on invalid input: samples
    // that are not finite, an unknown language (an engine that checks it),
    // options out of range
    procedure Transcribe(aSamples: PSingleArray; aCount: PtrInt;
      aSampleRate: integer; const aOptions: TAsrOptions; out aResult: TAsrResult);
    /// Transcribe of a RIFF/WAVE file in memory (its channels averaged)
    procedure TranscribeWav(const aWav: RawByteString;
      const aOptions: TAsrOptions; out aResult: TAsrResult);
    /// the name of the model
    function Model: RawUtf8;
  end;

  /// what a stream takes (IAsrStreamer.OpenStream)
  // - lengths in seconds; a stream rounds Hop, Left and Right to its own
  // steps (Parakeet: rows of 80 ms, halves up) - docs/native-asr-live.md
  TAsrStreamOptions = record
    /// Language, Context and MaxNewTokens as for Transcribe, MaxNewTokens per
    // stretch; PieceSeconds is not used by a stream
    Options: TAsrOptions;
    /// the new audio of each update
    HopSeconds: double;
    /// the audio before the committed end that a window encodes with it
    LeftSeconds: double;
    /// the audio heard after a commit's end: text is committed up to
    // RightSeconds before the end of the heard audio
    RightSeconds: double;
    /// the most audio fed but not committed: once it is reached, Feed refuses
    // packets until Process has committed more (IAsrStream.Feed)
    MaxBacklogSeconds: double;
    /// the quiet time that ends a stretch (the stream idle after it)
    PauseSeconds: double;
    /// the time of sound (frames that are not quiet, in a row) that opens a
    // stretch
    MinSpeechSeconds: double;
    /// the audio a stretch starts with before its sound
    PreRollSeconds: double;
    /// the longest stretch without a pause: cut at its quietest moment, the
    // next stretch opening there at once
    MaxStretchSeconds: double;
  end;

  /// what IAsrStream.Process gives
  // - aseNone: nothing due; aseUpdate: new committed and tentative text;
  // aseStretchEnd: a stretch ended (its rest committed); aseRevision: the
  // stretch of the last aseStretchEnd searched anew as a whole (an engine
  // that gives it gives it by the next Process, for every stretch end);
  // aseFinished: the stream ended
  TAsrStreamEvent = (aseNone, aseUpdate, aseStretchEnd, aseRevision, aseFinished);

  /// an event of a stream
  TAsrStreamUpdate = record
    /// what happened (the result of Process)
    Event: TAsrStreamEvent;
    /// the stretch of the event (0, 1, 2 ... in order); aseFinished: the
    // number of stretches
    StretchId: integer;
    /// the text committed by this event: append it to the text so far (it
    // starts with the space between stretches where one belongs)
    Committed: RawUtf8;
    /// aseUpdate: the whole tentative text after the committed one: replace
    // the last one with it; empty in the other events
    Tentative: RawUtf8;
    /// aseStretchEnd: the stretch with its whole committed text; aseRevision:
    // the same stretch with the text of the new search - offer it in place of
    // the stretch's committed text
    Stretch: TAsrPiece;
    /// the audio processed, the end of the committed audio, and the audio fed
    // but not committed, in seconds
    AudioSeconds, CommittedSeconds, BacklogSeconds: double;
  end;

  /// a live transcription: audio in, text out while it arrives
  IAsrStream = interface
    ['{3E9C5B21-7F0A-4D6E-8B13-5A2C9D47E0F8}']
    /// append mono samples at the rate the stream was opened with
    // - may run on another thread than Process (a short lock on the input)
    // - all or nothing: false, nothing taken, while the audio fed but not
    // committed is MaxBacklogSeconds or more (a packet taken may pass it);
    // Process, called until it gives aseNone, then commits enough that the
    // backlog drops below the limit (by updates, or while idle by judging
    // frames, which gives no event; one call alone may stop at a stretch
    // end) - the consumer does so and feeds the packet again; EAsrError for a
    // packet longer than MaxBacklogSeconds itself, samples that are not
    // finite, or a call after Finish
    function Feed(aSamples: PSingleArray; aCount: PtrInt): boolean;
    /// one event per call; call until aseNone - from one thread only
    // - aseUpdate covers every update due up to a stretch end: they commit in
    // audio order, the tentative search runs once, on the last
    // - aseNone when nothing is due; after aseFinished always aseNone; an
    // exception leaves the stream broken (every later call raises EAsrError)
    function Process(out aUpdate: TAsrStreamUpdate): TAsrStreamEvent;
    /// the end of the audio (same thread rules as Feed): the next Process
    // calls give the rest, the last stretch end (and its revision) and then
    // aseFinished; a second Finish does nothing
    procedure Finish;
  end;

  /// a speech recognition engine that also transcribes live
  IAsrStreamer = interface(IAsrTranscriber)
    ['{B07D4E62-1A95-4C3F-9E28-6F0B3D8A5C17}']
    /// a new stream for mono audio at aSampleRate
    // - raises EAsrError on options out of range
    function OpenStream(aSampleRate: integer;
      const aOptions: TAsrStreamOptions): IAsrStream;
  end;

type
  /// which frames of a stream are quiet - our rule (docs/native-asr-live.md,
  // Stretches): a frame is quiet when its energy (AsrFrameEnergy of
  // ASR_QUIET_FRAME samples at 16 kHz) is below
  // max(ASR_QUIET_FLOOR, ASR_QUIET_FACTOR * noise); the noise is the 10th
  // percentile of the energies of the frames before it, at most the last
  // ASR_QUIET_HISTORY of them (the value of rank count div 10 of them sorted,
  // counted from 0), 0 while fewer than ASR_QUIET_MIN_HISTORY came before
  // - the frames in order, one call each: the answer depends only on the
  // frames before, so any packets of audio give the same answers
  // - not thread-safe
  TAsrQuiet = class
  protected
    fRing, fSorted: TDoubleDynArray;
    fCount, fNext: PtrInt;
    fFrames: Int64;
    function Find(aValue: double): PtrInt;
  public
    constructor Create;
    /// the noise the next frame is judged against
    function Noise: double;
    /// true when a frame of this energy is quiet; the frame then counts for
    // the noise of the next ones
    function Quiet(aEnergy: double): boolean;
    /// the frames judged so far
    property Frames: Int64
      read fFrames;
  end;

/// the energy of a frame: the sum of the squares of its samples, in double
function AsrFrameEnergy(aSamples: PSingleArray; aCount: PtrInt): double;

/// the default options: language detected, no context, default lengths
procedure AsrOptionsInit(out aOptions: TAsrOptions);

/// the default stream options: AsrOptionsInit, then the ASR_STREAM_* lengths
procedure AsrStreamOptionsInit(out aOptions: TAsrStreamOptions);

/// where long audio is cut: the start of every piece (the first is 0)
// - no piece is longer than aMaxSamples; audio of aMaxSamples or less is one
// piece
// - our rule: the cut lies in the last aSearch part of each piece (0.3: from
// 70 % of aMaxSamples on), at the middle of the quietest window of aWindow
// samples (sum of squares; five frames of aWindow div 5 samples) - of equal
// ones the latest
// - aWindow must be a multiple of 5 that fits in the search range, aSearch in
// (0, 1], else EAsrError
function AsrSplit(aSamples: PSingleArray; aCount, aMaxSamples, aWindow: PtrInt;
  aSearch: double = 0.3): TInt64DynArray;

/// false for NaN and the infinities - by the bits, so that no compiler's
// comparison of an unordered value decides it
function AsrFinite(const aValue: double): boolean;

/// true for a language written without spaces between words (Chinese,
// Cantonese, Japanese, Thai - names or codes, ASCII case-insensitive)
function AsrNoSpaces(const aLanguage: RawUtf8): boolean;

/// the texts of the pieces joined: with one space, or without for a language
// of AsrNoSpaces (the piece's language, else aLanguage); empty texts skipped
function AsrJoin(const aPieces: TAsrPieceDynArray; const aLanguage: RawUtf8): RawUtf8;


implementation

procedure AsrOptionsInit(out aOptions: TAsrOptions);
begin
  aOptions.Language := '';
  aOptions.Context := '';
  aOptions.PieceSeconds := ASR_PIECE_SECONDS;
  aOptions.MaxNewTokens := ASR_MAX_NEW_TOKENS;
end;

procedure AsrStreamOptionsInit(out aOptions: TAsrStreamOptions);
begin
  AsrOptionsInit(aOptions.Options);
  aOptions.HopSeconds := ASR_STREAM_HOP;
  aOptions.LeftSeconds := ASR_STREAM_LEFT;
  aOptions.RightSeconds := ASR_STREAM_RIGHT;
  aOptions.MaxBacklogSeconds := ASR_STREAM_BACKLOG;
  aOptions.PauseSeconds := ASR_STREAM_PAUSE;
  aOptions.MinSpeechSeconds := ASR_STREAM_MIN_SPEECH;
  aOptions.PreRollSeconds := ASR_STREAM_PRE_ROLL;
  aOptions.MaxStretchSeconds := ASR_STREAM_MAX_STRETCH;
end;

function AsrSplit(aSamples: PSingleArray; aCount, aMaxSamples, aWindow: PtrInt;
  aSearch: double): TInt64DynArray;
var
  n, start, first, last, frame, frames, f, i, best, cut, offset: PtrInt;
  energy: TDoubleDynArray;
  sum, bestSum, x: double;
begin
  result := nil;
  offset := 0;
  if AsrFinite(aSearch) and (aSearch > 0) and (aSearch <= 1) and
     (aMaxSamples > 0) then
    offset := Trunc((1 - aSearch) * aMaxSamples); // where the search starts
  if not AsrFinite(aSearch) then // not formatted: no float load of a NaN
    EAsrError.RaiseU('AsrSplit: the search is not finite');
  if (aCount < 0) or (aMaxSamples < 1) or (aWindow < 5) or
     (aWindow mod 5 <> 0) or (aSearch <= 0) or (aSearch > 1) or
     (aWindow > aMaxSamples - offset) then
    EAsrError.RaiseUtf8('AsrSplit: % samples, pieces of %, window %, search %',
      [aCount, aMaxSamples, aWindow, aSearch]);
  n := 1;
  SetLength(result, 1);
  result[0] := 0;
  if aCount <= aMaxSamples then
    exit;
  if aSamples = nil then
    EAsrError.RaiseU('AsrSplit: no samples');
  frame := aWindow div 5;
  start := 0;
  while aCount - start > aMaxSamples do
  begin
    // the frames of the search range: from start + (1 - aSearch) * max on, so
    // that the window ends by start + max (first <= last: checked above)
    first := start + offset;
    last := start + aMaxSamples - aWindow;
    frames := (last - first) div frame + 5;
    SetLength(energy, frames);
    for f := 0 to frames - 1 do
    begin
      sum := 0;
      for i := first + f * frame to first + (f + 1) * frame - 1 do
      begin
        x := aSamples^[i];
        sum := sum + x * x;
      end;
      energy[f] := sum;
    end;
    // the window of five frames with the least energy, the latest of equals
    best := 0;
    bestSum := 0;
    for f := 0 to frames - 5 do
    begin
      sum := energy[f] + energy[f + 1] + energy[f + 2] + energy[f + 3] +
        energy[f + 4];
      if (f = 0) or (sum <= bestSum) then
      begin
        best := f;
        bestSum := sum;
      end;
    end;
    cut := first + best * frame + aWindow div 2;
    if (cut <= start) or (cut > start + aMaxSamples) then
      cut := start + aMaxSamples; // cannot happen: kept as a guard
    if n >= length(result) then
      SetLength(result, n * 2);
    result[n] := cut;
    inc(n);
    start := cut;
  end;
  SetLength(result, n);
end;

function AsrFrameEnergy(aSamples: PSingleArray; aCount: PtrInt): double;
var
  i: PtrInt;
  x: double;
begin
  result := 0;
  for i := 0 to aCount - 1 do
  begin
    x := aSamples^[i];
    result := result + x * x;
  end;
end;


{ TAsrQuiet }

constructor TAsrQuiet.Create;
begin
  inherited Create;
  SetLength(fRing, ASR_QUIET_HISTORY);
  SetLength(fSorted, ASR_QUIET_HISTORY);
end;

// the first index of fSorted[0 .. fCount - 1] whose value is aValue or more
function TAsrQuiet.Find(aValue: double): PtrInt;
var
  lo, hi, mid: PtrInt;
begin
  lo := 0;
  hi := fCount;
  while lo < hi do
  begin
    mid := (lo + hi) shr 1;
    if fSorted[mid] < aValue then
      lo := mid + 1
    else
      hi := mid;
  end;
  result := lo;
end;

function TAsrQuiet.Noise: double;
begin
  if fCount < ASR_QUIET_MIN_HISTORY then
    result := 0
  else
    result := fSorted[fCount div 10];
end;

function TAsrQuiet.Quiet(aEnergy: double): boolean;
var
  limit: double;
  i: PtrInt;
begin
  if not AsrFinite(aEnergy) or (aEnergy < 0) then
    EAsrError.RaiseUtf8('%.Quiet: an energy that is not finite or negative',
      [self]);
  limit := ASR_QUIET_FACTOR * Noise;
  if limit < ASR_QUIET_FLOOR then
    limit := ASR_QUIET_FLOOR;
  result := aEnergy < limit;
  // the frame joins the history; the oldest one leaves once it is full
  if fCount = ASR_QUIET_HISTORY then
  begin
    i := Find(fRing[fNext]); // an equal value: any of them goes
    if i < fCount - 1 then
      MoveFast(fSorted[i + 1], fSorted[i], (fCount - 1 - i) * SizeOf(double));
    dec(fCount);
  end;
  fRing[fNext] := aEnergy;
  inc(fNext);
  if fNext = ASR_QUIET_HISTORY then
    fNext := 0;
  i := Find(aEnergy);
  if i < fCount then
    MoveFast(fSorted[i], fSorted[i + 1], (fCount - i) * SizeOf(double));
  fSorted[i] := aEnergy;
  inc(fCount);
  inc(fFrames);
end;


function AsrFinite(const aValue: double): boolean;
begin
  // the exponent of the high word all ones: NaN or an infinity
  result := PCardinalArray(@aValue)^[1] and $7ff00000 <> $7ff00000;
end;

function AsrNoSpaces(const aLanguage: RawUtf8): boolean;
const
  NAMES: array[0..7] of RawUtf8 = (
    'Chinese', 'zh', 'Cantonese', 'yue', 'Japanese', 'ja', 'Thai', 'th');
var
  i: PtrInt;
begin
  for i := 0 to high(NAMES) do
    if (length(aLanguage) = length(NAMES[i])) and
       (StrIComp(pointer(aLanguage), pointer(NAMES[i])) = 0) then
    begin
      result := true;
      exit;
    end;
  result := false;
end;

function AsrJoin(const aPieces: TAsrPieceDynArray; const aLanguage: RawUtf8): RawUtf8;
var
  i: PtrInt;
  lang: RawUtf8;
begin
  result := '';
  for i := 0 to high(aPieces) do
  begin
    if aPieces[i].Text = '' then
      continue;
    lang := aPieces[i].Language;
    if lang = '' then
      lang := aLanguage;
    if (result <> '') and not AsrNoSpaces(lang) then
      result := result + ' ';
    result := result + aPieces[i].Text;
  end;
end;


end.
