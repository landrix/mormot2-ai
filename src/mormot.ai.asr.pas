/// LandrixAI - speech recognition (ASR): the interface every engine implements
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - IAsrTranscriber turns mono audio into text; mormot.ai.asr.native runs it
//   on the native engine (docs/native-asr.md)
// - long audio is cut into pieces by our rule (AsrSplit): at the quietest
//   moment of the last part of each piece, so that a cut falls between words
//   where the audio allows it; the texts of the pieces are joined with a space,
//   or without one for languages written without spaces (AsrJoin)
unit mormot.ai.asr;

{
  *****************************************************************************

    - TAsrOptions, TAsrPiece, TAsrResult: what a transcription takes and gives
    - IAsrTranscriber: the interface of a speech recognition engine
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

/// the default options: language detected, no context, default lengths
procedure AsrOptionsInit(out aOptions: TAsrOptions);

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
