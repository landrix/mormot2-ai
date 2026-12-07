/// native inference engine - the text side of Qwen3-ASR (docs/native-asr.md)
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - written anew after the Qwen3-ASR processor of transformers 5.19.0
//   (processing_qwen3_asr.py, Apache-2.0; looked up, no code taken) and checked
//   against tests/data/infer-ref/asr-qwen3-text and asr-qwen3:
//   * the prompt: the chat template of the checkpoint (chat_template.jinja of
//     Qwen/Qwen3-ASR-0.6B-hf revision 7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c)
//     with the context as system text and one <|audio_pad|> per audio row; a
//     forced language as "language <Name><asr_text>" after the assistant
//     header; the language names are the ones the processor gives the prompt
//   * the decoding of the generated ids: special added tokens skipped, the
//     other added tokens (<asr_text>, <non_speech>) kept, every maximal invalid
//     UTF-8 part replaced by U+FFFD
//   * the parsing of the output: language and transcription, after the fix of
//     repeated characters and patterns - on code points
// - the context is always text: a control token written in it is not matched
//   (our decision)
unit mormot.ai.infer.asr.qwen3;

{
  *****************************************************************************

    - Qwen3AsrLanguage: the language name the prompt takes
    - TQwen3AsrText: prompt ids and decoding over a tokenizer
    - Qwen3AsrFixRepetitions, Qwen3AsrParse: the output as text
    - InferUtf8Replace: valid UTF-8 from any bytes

  *****************************************************************************
}

interface

{$I mormot.defines.inc}

{$ifndef FPC}{$ifdef CPUX64}
  {$EXCESSPRECISION OFF} // single expressions in single, as FPC computes them
{$endif}{$endif}

uses
  sysutils,
  mormot.core.base,
  mormot.core.os,
  mormot.core.unicode,
  mormot.core.text,
  mormot.core.variants,
  mormot.ai.infer.tensor,
  mormot.ai.infer.tokenizer;

const
  /// the languages of Qwen3-ASR: codes and the names the prompt takes
  QWEN3ASR_LANGUAGE_CODES: array[0..29] of RawUtf8 = (
    'ar', 'yue', 'zh', 'cs', 'da', 'nl', 'en', 'fil', 'fi', 'fr', 'de', 'el',
    'hi', 'hu', 'id', 'it', 'ja', 'ko', 'mk', 'ms', 'fa', 'pl', 'pt', 'ro', 'ru',
    'es', 'sv', 'th', 'tr', 'vi');
  QWEN3ASR_LANGUAGE_NAMES: array[0..29] of RawUtf8 = (
    'Arabic', 'Cantonese', 'Chinese', 'Czech', 'Danish', 'Dutch', 'English',
    'Filipino', 'Finnish', 'French', 'German', 'Greek', 'Hindi', 'Hungarian',
    'Indonesian', 'Italian', 'Japanese', 'Korean', 'Macedonian', 'Malay',
    'Persian', 'Polish', 'Portuguese', 'Romanian', 'Russian', 'Spanish',
    'Swedish', 'Thai', 'Turkish', 'Vietnamese');

type
  /// the ids of the control and added tokens the prompt and the decoding use
  TQwen3AsrTokens = record
    ImStart, ImEnd, EndOfText, AudioStart, AudioPad, AudioEnd, AsrText: integer;
  end;

  /// the text side of Qwen3-ASR over the tokenizer of the checkpoint
  // - immutable after Create: thread-safe
  TQwen3AsrText = class
  protected
    fTokenizer: TInferTokenizer;
    fTokens: TQwen3AsrTokens;
    fSpecial: TIntegerDynArray; // the special added tokens, sorted
    function Id(const aContent: RawUtf8): integer;
  public
    /// aTokenizer (not owned) loaded from aTokenizerJson, which also gives the
    // special flags of the added tokens - raises EInferError when a token of
    // the prompt is missing
    constructor Create(aTokenizer: TInferTokenizer; const aTokenizerJson: TFileName);
    /// the prompt ids for aAudioTokens audio rows: aContext as the system text,
    // aLanguage a code or name of Qwen3AsrLanguage ('' lets the model detect
    // it) - returns the index of the first <|audio_pad|>
    function Prompt(const aContext, aLanguage: RawUtf8; aAudioTokens: PtrInt;
      out aIds: TIntegerDynArray): PtrInt;
    /// the text of generated ids: special tokens skipped, the bytes of the
    // others as valid UTF-8 (InferUtf8Replace)
    function Decode(aIds: PIntegerArray; aCount: PtrInt): RawUtf8;
    /// true for <|im_end|> and <|endoftext|>, the ends of a transcription
    function IsStop(aId: integer): boolean;
    /// true for a special added token
    function IsSpecial(aId: integer): boolean;
    /// the ids the prompt uses
    property Tokens: TQwen3AsrTokens
      read fTokens;
    /// the tokenizer (not owned)
    property Tokenizer: TInferTokenizer
      read fTokenizer;
  end;

/// the name the prompt takes for a code or name of QWEN3ASR_LANGUAGE_CODES /
// _NAMES, ASCII letters case-insensitive ('de', 'German', 'GERMAN') - false for
// anything else ('' included)
function Qwen3AsrLanguage(const aLanguage: RawUtf8; out aName: RawUtf8): boolean;

/// valid UTF-8 from aLen bytes: every maximal part of an invalid sequence
// (a byte that cannot start one, or the start of one cut by a wrong or missing
// byte) becomes U+FFFD
function InferUtf8Replace(p: PByteArray; aLen: PtrInt): RawUtf8;

/// the fix of repeated output: first every run of one character longer than
// aThreshold becomes that character, then from the first pattern of 1 to
// aMaxLen characters repeated at least aThreshold times on, the pattern stays
// once for all its consecutive repetitions, and the rest is fixed the same way
// - aThreshold 1 to 1 shl 20, aMaxLen 1 to 1024 (our bounds), else EInferError
function Qwen3AsrFixRepetitions(const aText: RawUtf8; aThreshold: PtrInt = 20;
  aMaxLen: PtrInt = 20): RawUtf8;

/// the language and the transcription of a decoded output
// "language <Name><asr_text><text>": white space stripped, only what follows a
// first "assistant"#10, repetitions fixed; without <asr_text> the whole text is
// the transcription; "language None" or no name gives aLanguage = '' - returns
// true when aLanguage was found
function Qwen3AsrParse(const aRaw: RawUtf8; out aLanguage, aText: RawUtf8): boolean;


implementation

{ code points }

type
  TCodePoints = TIntegerDynArray;

function ToCodePoints(const aText: RawUtf8): TCodePoints;
var
  s: RawUtf8;
  p, e: PUtf8Char;
  n: PtrInt;
begin
  s := InferUtf8Replace(pointer(aText), length(aText));
  SetLength(result, length(s));
  n := 0;
  p := pointer(s);
  e := p + length(s);
  // valid UTF-8 now; an embedded #0 is a code point like any other
  while p < e do
  begin
    if p^ = #0 then
    begin
      result[n] := 0;
      inc(p);
    end
    else
      result[n] := NextUtf8Ucs4(p);
    inc(n);
  end;
  SetLength(result, n);
end;

function FromCodePoints(p: PIntegerArray; aCount: PtrInt): RawUtf8;
var
  d: PUtf8Char;
  i: PtrInt;
begin
  result := '';
  if aCount <= 0 then
    exit;
  FastSetString(result, nil, aCount * 4);
  d := pointer(result);
  for i := 0 to aCount - 1 do
    inc(d, Ucs4ToUtf8(p^[i], d));
  SetLength(result, d - PUtf8Char(pointer(result)));
end;

// white space as the strip of the processor takes it
function IsSpace(c: integer): boolean;
begin
  case c of
    $09..$0d, $1c..$20, $85, $a0, $1680, $2000..$200a, $2028, $2029, $202f,
    $205f, $3000:
      result := true;
  else
    result := false;
  end;
end;

// the ends of a line as the line split of the processor takes them
function IsLineEnd(c: integer): boolean;
begin
  case c of
    $0a..$0d, $1c..$1e, $85, $2028, $2029:
      result := true;
  else
    result := false;
  end;
end;

procedure Strip(p: PIntegerArray; var aFrom, aTo: PtrInt);
begin
  while (aFrom < aTo) and IsSpace(p^[aFrom]) do
    inc(aFrom);
  while (aTo > aFrom) and IsSpace(p^[aTo - 1]) do
    dec(aTo);
end;

// the first aWhat (ASCII) in p[aFrom..aTo-1], -1 if none
function FindAscii(p: PIntegerArray; aFrom, aTo: PtrInt; const aWhat: RawUtf8): PtrInt;
var
  i, j, n: PtrInt;
begin
  n := length(aWhat);
  for i := aFrom to aTo - n do
  begin
    j := 0;
    while (j < n) and (p^[i + j] = ord(aWhat[j + 1])) do
      inc(j);
    if j = n then
    begin
      result := i;
      exit;
    end;
  end;
  result := -1;
end;

// p[aFrom..aFrom+length(aWhat)-1] is aWhat (lower case ASCII), ASCII letters
// of p compared case-insensitively
function SameAsciiLower(p: PIntegerArray; aFrom, aTo: PtrInt;
  const aWhat: RawUtf8): boolean;
var
  i, c: PtrInt;
begin
  result := false;
  if aTo - aFrom < length(aWhat) then
    exit;
  for i := 0 to length(aWhat) - 1 do
  begin
    c := p^[aFrom + i];
    if (c >= ord('A')) and (c <= ord('Z')) then
      inc(c, 32);
    if c <> ord(aWhat[i + 1]) then
      exit;
  end;
  result := true;
end;

// p[aFrom..] and p[aOther..] hold the same aLen code points
function SameRun(p: PIntegerArray; aFrom, aOther, aLen: PtrInt): boolean;
begin
  result := CompareMem(@p^[aFrom], @p^[aOther], aLen * SizeOf(integer));
end;

procedure Push(var aOut: TCodePoints; var aCount: PtrInt; p: PIntegerArray;
  aLen: PtrInt);
begin
  if aLen <= 0 then
    exit;
  if aCount + aLen > length(aOut) then
    SetLength(aOut, (aCount + aLen) * 2 + 16);
  MoveFast(p^[0], aOut[aCount], aLen * SizeOf(integer));
  inc(aCount, aLen);
end;

function FixRepetitions(const aIn: TCodePoints; aThreshold, aMaxLen: PtrInt): TCodePoints;
var
  s: TCodePoints;
  n, m, i, j, k, rep, start, stop: PtrInt;
  p: PIntegerArray;
  found: boolean;
begin
  // a run of one character longer than aThreshold: that character once
  n := length(aIn);
  SetLength(s, n);
  m := 0;
  i := 0;
  while i < n do
  begin
    j := 1;
    while (i + j < n) and (aIn[i + j] = aIn[i]) do
      inc(j);
    if j > aThreshold then
    begin
      s[m] := aIn[i];
      inc(m);
    end
    else
    begin
      MoveFast(aIn[i], s[m], j * SizeOf(integer));
      inc(m, j);
    end;
    inc(i, j);
  end;
  // a pattern repeated at least aThreshold times: once, and the rest the same
  // way (the remainder after each kept pattern starts over)
  n := m;
  p := pointer(s);
  result := nil;
  m := 0;
  start := 0;
  repeat
    if n - start < aThreshold * 2 then
    begin
      Push(result, m, @p^[start], n - start);
      break;
    end;
    found := false;
    i := start;
    while i <= n - aThreshold * 2 do
    begin
      for k := 1 to aMaxLen do
      begin
        if i + k * aThreshold > n then
          break;
        rep := 1;
        while (rep < aThreshold) and SameRun(p, i, i + rep * k, k) do
          inc(rep);
        if rep = aThreshold then
        begin
          stop := i + aThreshold * k;
          while (stop + k <= n) and SameRun(p, i, stop, k) do
            inc(stop, k);
          Push(result, m, @p^[i], k);
          start := stop;
          found := true;
          break;
        end;
      end;
      if found then
        break;
      Push(result, m, @p^[i], 1);
      inc(i);
    end;
    if not found then
    begin
      Push(result, m, @p^[i], n - i);
      break;
    end;
  until false;
  SetLength(result, m);
end;


{ public functions }

function Qwen3AsrLanguage(const aLanguage: RawUtf8; out aName: RawUtf8): boolean;

  function Same(const a, b: RawUtf8): boolean;
  var
    i: PtrInt;
    x, y: AnsiChar;
  begin
    result := false;
    if length(a) <> length(b) then
      exit;
    for i := 1 to length(a) do
    begin
      x := a[i];
      y := b[i];
      if x in ['A'..'Z'] then
        inc(x, 32);
      if y in ['A'..'Z'] then
        inc(y, 32);
      if x <> y then
        exit;
    end;
    result := true;
  end;

var
  i: PtrInt;
begin
  aName := '';
  result := false;
  if aLanguage = '' then
    exit;
  for i := 0 to high(QWEN3ASR_LANGUAGE_CODES) do
    if Same(aLanguage, QWEN3ASR_LANGUAGE_CODES[i]) or
       Same(aLanguage, QWEN3ASR_LANGUAGE_NAMES[i]) then
    begin
      aName := QWEN3ASR_LANGUAGE_NAMES[i];
      result := true;
      exit;
    end;
end;

function InferUtf8Replace(p: PByteArray; aLen: PtrInt): RawUtf8;
var
  d: PByteArray;
  i, j, n, need: PtrInt;
  c, b, lo, hi: byte;
  ok: boolean;
begin
  result := '';
  if (p = nil) or (aLen <= 0) then
    exit;
  // the length of a string is 32-bit on Delphi, and its allocation adds a
  // header and a terminator: a margin of 64 bytes
  if aLen > (High(integer) - 64) div 3 then
    EInferError.RaiseUtf8('InferUtf8Replace: % bytes', [aLen]);
  FastSetString(result, nil, aLen * 3); // U+FFFD is 3 bytes, the most per byte
  d := pointer(result);
  n := 0;
  i := 0;
  while i < aLen do
  begin
    c := p^[i];
    lo := $80;
    hi := $bf;
    case c of
      $00..$7f:
        need := 0;
      $c2..$df:
        need := 1;
      $e0:
        begin
          need := 2;
          lo := $a0;
        end;
      $e1..$ec, $ee, $ef:
        need := 2;
      $ed:
        begin
          need := 2;
          hi := $9f;
        end;
      $f0:
        begin
          need := 3;
          lo := $90;
        end;
      $f1..$f3:
        need := 3;
      $f4:
        begin
          need := 3;
          hi := $8f;
        end;
    else
      need := -1; // cannot start a sequence
    end;
    j := 1;
    if need > 0 then
      while (j <= need) and (i + j < aLen) do
      begin
        b := p^[i + j];
        if j = 1 then
          ok := (b >= lo) and (b <= hi)
        else
          ok := (b >= $80) and (b <= $bf);
        if not ok then
          break;
        inc(j);
      end;
    if (need >= 0) and (j > need) then
    begin
      MoveFast(p^[i], d^[n], need + 1);
      inc(n, need + 1);
      inc(i, need + 1);
    end
    else
    begin
      d^[n] := $ef;
      d^[n + 1] := $bf;
      d^[n + 2] := $bd;
      inc(n, 3);
      inc(i, j); // the lead byte and the valid bytes after it
    end;
  end;
  SetLength(result, n);
end;

function Qwen3AsrFixRepetitions(const aText: RawUtf8; aThreshold: PtrInt;
  aMaxLen: PtrInt): RawUtf8;
var
  cp: TCodePoints;
begin
  if (aThreshold < 1) or (aThreshold > 1 shl 20) or (aMaxLen < 1) or
     (aMaxLen > 1024) then
    EInferError.RaiseUtf8('Qwen3AsrFixRepetitions: threshold %, length %',
      [aThreshold, aMaxLen]);
  cp := FixRepetitions(ToCodePoints(aText), aThreshold, aMaxLen);
  result := FromCodePoints(pointer(cp), length(cp));
end;

function Qwen3AsrParse(const aRaw: RawUtf8; out aLanguage, aText: RawUtf8): boolean;
var
  cp, t: TCodePoints;
  p: PIntegerArray;
  a, b, m, lineFrom, lineTo, x, y: PtrInt;
begin
  aLanguage := '';
  aText := '';
  result := false;
  cp := ToCodePoints(aRaw);
  a := 0;
  b := length(cp);
  Strip(pointer(cp), a, b);
  if a >= b then
    exit;
  // only what follows a first "assistant"#10
  m := FindAscii(pointer(cp), a, b, 'assistant'#10);
  if m >= 0 then
    a := m + 10;
  t := FixRepetitions(copy(cp, a, b - a), 20, 20);
  p := pointer(t);
  m := FindAscii(p, 0, length(t), '<asr_text>');
  if m < 0 then
  begin
    a := 0;
    b := length(t);
    Strip(p, a, b);
    aText := FromCodePoints(@p^[a], b - a);
    exit;
  end;
  a := m + 10;
  b := length(t);
  Strip(p, a, b);
  aText := FromCodePoints(@p^[a], b - a);
  // the prefix: "language None", or the language of its first non-empty line
  a := 0;
  b := m;
  Strip(p, a, b);
  if (b - a = 13) and SameAsciiLower(p, a, b, 'language none') then
    exit;
  lineFrom := a;
  while lineFrom < b do
  begin
    lineTo := lineFrom;
    while (lineTo < b) and not IsLineEnd(p^[lineTo]) do
      inc(lineTo);
    x := lineFrom;
    y := lineTo;
    Strip(p, x, y);
    if x < y then
    begin
      if SameAsciiLower(p, x, y, 'language ') then
      begin
        inc(x, 9);
        Strip(p, x, y);
        if x < y then
          aLanguage := FromCodePoints(@p^[x], y - x);
      end
      else
        aLanguage := FromCodePoints(@p^[x], y - x);
      break;
    end;
    // the next line: CR LF ends one line
    if (lineTo + 1 < b) and (p^[lineTo] = 13) and (p^[lineTo + 1] = 10) then
      inc(lineTo);
    lineFrom := lineTo + 1;
  end;
  result := aLanguage <> '';
end;


{ TQwen3AsrText }

function TQwen3AsrText.Id(const aContent: RawUtf8): integer;
begin
  result := fTokenizer.TokenId(aContent);
  if result < 0 then
    EInferError.RaiseUtf8('%: the tokenizer has no %', [self, aContent]);
end;

constructor TQwen3AsrText.Create(aTokenizer: TInferTokenizer;
  const aTokenizerJson: TFileName);
var
  doc: TDocVariantData;
  added, t: PDocVariantData;
  i, n: PtrInt;
begin
  inherited Create;
  if aTokenizer = nil then
    EInferError.RaiseUtf8('%.Create: no tokenizer', [self]);
  fTokenizer := aTokenizer;
  fTokens.ImStart := Id('<|im_start|>');
  fTokens.ImEnd := Id('<|im_end|>');
  fTokens.EndOfText := Id('<|endoftext|>');
  fTokens.AudioStart := Id('<|audio_start|>');
  fTokens.AudioPad := Id('<|audio_pad|>');
  fTokens.AudioEnd := Id('<|audio_end|>');
  fTokens.AsrText := Id('<asr_text>');
  // the special flags of the added tokens
  if not doc.InitJsonFromFile(aTokenizerJson, JSON_FAST) or
     not doc.GetAsDocVariant('added_tokens', added) or not added^.IsArray then
    EInferError.RaiseUtf8('%: no added_tokens in %', [self, aTokenizerJson]);
  SetLength(fSpecial, added^.Count);
  n := 0;
  for i := 0 to added^.Count - 1 do
  begin
    t := _Safe(added^.Values[i]);
    if t^.B['special'] then
    begin
      fSpecial[n] := t^.I['id'];
      inc(n);
    end;
  end;
  SetLength(fSpecial, n);
  QuickSortInteger(fSpecial);
  // the ends of a transcription must be skipped by Decode
  if not IsSpecial(fTokens.ImEnd) or not IsSpecial(fTokens.EndOfText) or
     IsSpecial(fTokens.AsrText) then
    EInferError.RaiseUtf8('%: unexpected special flags in %', [self, aTokenizerJson]);
end;

function TQwen3AsrText.IsSpecial(aId: integer): boolean;
begin
  result := FastFindIntegerSorted(fSpecial, aId) >= 0;
end;

function TQwen3AsrText.IsStop(aId: integer): boolean;
begin
  result := (aId = fTokens.ImEnd) or (aId = fTokens.EndOfText);
end;

function TQwen3AsrText.Prompt(const aContext, aLanguage: RawUtf8;
  aAudioTokens: PtrInt; out aIds: TIntegerDynArray): PtrInt;
var
  name: RawUtf8;
  n, i: PtrInt;

  procedure Add(aId: integer);
  begin
    if n >= length(aIds) then
      SetLength(aIds, n * 2 + 16);
    aIds[n] := aId;
    inc(n);
  end;

begin
  if (aLanguage <> '') and not Qwen3AsrLanguage(aLanguage, name) then
    EInferError.RaiseUtf8('%.Prompt: unknown language %', [self, aLanguage]);
  if (aAudioTokens <= 0) or (aAudioTokens > 1 shl 24) then
    EInferError.RaiseUtf8('%.Prompt: % audio tokens', [self, aAudioTokens]);
  aIds := nil;
  n := 0;
  // the chat template: the text between two control tokens is one piece
  Add(fTokens.ImStart);
  fTokenizer.EncodeAppend('system'#10 + aContext, aIds, n);
  Add(fTokens.ImEnd);
  fTokenizer.EncodeAppend(#10, aIds, n);
  Add(fTokens.ImStart);
  fTokenizer.EncodeAppend('user'#10, aIds, n);
  Add(fTokens.AudioStart);
  result := n;
  SetLength(aIds, n + aAudioTokens + 16);
  for i := 1 to aAudioTokens do
    Add(fTokens.AudioPad);
  Add(fTokens.AudioEnd);
  Add(fTokens.ImEnd);
  fTokenizer.EncodeAppend(#10, aIds, n);
  Add(fTokens.ImStart);
  // the assistant turn, prefilled with the forced language
  if name <> '' then
  begin
    fTokenizer.EncodeAppend('assistant'#10'language ' + name, aIds, n);
    Add(fTokens.AsrText);
  end
  else
    fTokenizer.EncodeAppend('assistant'#10, aIds, n);
  SetLength(aIds, n);
end;

function TQwen3AsrText.Decode(aIds: PIntegerArray; aCount: PtrInt): RawUtf8;
var
  piece: TRawByteStringDynArray;
  raw: RawByteString;
  i, n: PtrInt;
  d: PAnsiChar;
begin
  // the bytes of the kept tokens, joined once
  SetLength(piece, aCount);
  n := 0;
  for i := 0 to aCount - 1 do
    if not IsSpecial(aIds^[i]) then
    begin
      piece[i] := fTokenizer.TokenBytes(aIds^[i]);
      inc(n, length(piece[i]));
    end;
  FastSetRawByteString(raw, nil, n);
  d := pointer(raw);
  for i := 0 to aCount - 1 do
    if piece[i] <> '' then
    begin
      MoveFast(pointer(piece[i])^, d^, length(piece[i]));
      inc(d, length(piece[i]));
    end;
  result := InferUtf8Replace(pointer(raw), n);
end;


end.
