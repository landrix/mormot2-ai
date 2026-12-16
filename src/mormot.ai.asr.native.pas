/// LandrixAI - local speech recognition on the native inference engine
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - implements IAsrTranscriber with Qwen3-ASR and with Parakeet TDT
//   (TNativeAsrParakeet, see there) (docs/native-asr.md): a folder of
//   the Hugging Face checkpoint (Qwen/Qwen3-ASR-0.6B-hf: config.json,
//   model.safetensors, tokenizer.json, tokenizer_config.json), no foreign
//   library
// - the chain per piece: Whisper-style log-mel (mormot.ai.infer.audio), the
//   audio encoder (mormot.ai.infer.model.qwen3asr), the prompt with one row
//   per audio token, the Qwen3 decoder greedy up to <|im_end|>, the output
//   parsed (mormot.ai.infer.asr.qwen3) - each step checked against
//   transformers 5.19.0 (tests/test.infer.asr.pas)
// - before that, our input rules: the channels averaged, resampled to 16 kHz,
//   the peak limited to 1 (InferAudioLimitPeak), long audio cut by AsrSplit
// - computes on TInferCpuFastBackend in floats (the weights widened from BF16);
//   the decoder can run on a GPU instead (Device: TQwen3Vulkan or TQwen3Cuda),
//   the front end and the encoder stay on the CPU
// - one transcription at a time per instance (a lock): the model is shared,
//   the buffers of a call are its own
unit mormot.ai.asr.native;

{
  *****************************************************************************

    - TNativeAsrQwen3: IAsrTranscriber over a Qwen3-ASR checkpoint
    - TNativeAsrParakeet: IAsrTranscriber over a Parakeet TDT checkpoint

  *****************************************************************************
}

interface

{$I mormot.defines.inc}

uses
  sysutils,
  mormot.core.base,
  mormot.core.os,
  mormot.core.unicode,
  mormot.core.text,
  mormot.core.perf,
  mormot.ai.asr,
  mormot.ai.infer.tensor,
  mormot.ai.infer.backend,
  mormot.ai.infer.backend.cpu,
  mormot.ai.infer.tokenizer,
  mormot.ai.infer.tokenizer.bpe,
  mormot.ai.infer.decoder,
  mormot.ai.infer.model.qwen3,
  mormot.ai.infer.model.qwen3asr,
  mormot.ai.infer.asr.qwen3,
  mormot.ai.infer.sampler,
  mormot.ai.infer.audio,
  mormot.ai.infer.model.parakeet;

type
  /// a local IAsrTranscriber running Qwen3-ASR on the native engine
  TNativeAsrQwen3 = class(TInterfacedObject, IAsrTranscriber)
  protected
    fBackend: TInferCpuFastBackend;
    fEncoder: TQwen3AsrEncoder;
    fDecoder: TQwen3Model;
    fDevice: TDecoderDevice;
    fTokenizer: TBpeTokenizer;
    fText: TQwen3AsrText;
    fFrontEnd: TInferMelFrontEnd;
    fModel: RawUtf8;
    fLock: TOSLightLock;
    /// one piece of 16 kHz samples
    procedure Piece(aSamples: PSingleArray; aCount: PtrInt;
      const aOptions: TAsrOptions; var aPiece: TAsrPiece;
      var aEncode, aDecode: double);
    procedure SetDevice(aDevice: TDecoderDevice);
  public
    /// load the checkpoint in aFolder under the name aModelName ('' = the name
    // of the folder); aThreads as TInferCpuFastBackend.Create (0 = default)
    // - aDecoderWeights: the type the decoder's matrices are held in - idtF32
    // (the default: the reference's tokens) or idtQ8_0 (a quarter of the
    // memory, faster where memory bandwidth bounds the decoding; the tokens
    // may differ from the reference's); the encoder stays in floats
    // - raises EInferError on another layout
    constructor Create(const aFolder: TFileName; const aModelName: RawUtf8 = '';
      aThreads: integer = 0; aDecoderWeights: TInferDType = idtF32); reintroduce;
    destructor Destroy; override;
    procedure Transcribe(aSamples: PSingleArray; aCount: PtrInt;
      aSampleRate: integer; const aOptions: TAsrOptions; out aResult: TAsrResult);
    procedure TranscribeWav(const aWav: RawByteString;
      const aOptions: TAsrOptions; out aResult: TAsrResult);
    function Model: RawUtf8;
    /// the encoder, decoder and text side, for tests and measurements
    property Encoder: TQwen3AsrEncoder
      read fEncoder;
    property Decoder: TQwen3Model
      read fDecoder;
    property Text: TQwen3AsrText
      read fText;
    /// where the decoder computes: nil (the default) on the CPU, else a
    // TDecoderDevice of Decoder - e.g. TQwen3Vulkan.Create(Decoder, gpu) or
    // TQwen3Cuda.Create(Decoder, cu); the front end and the encoder stay on
    // the CPU
    // - owned: freed with this instance or when replaced; its GPU backend is
    // not owned and must outlive this instance
    // - waits for a running transcription to end; raises EAsrError for a
    // device of another model (aDevice is then not taken over)
    // - a context made outside of Transcribe with Decoder.NewContext uses the
    // device of its creation: free it before Device changes
    property Device: TDecoderDevice
      read fDevice write SetDevice;
  end;

  /// a local IAsrTranscriber running Parakeet TDT on the native engine (CPU)
  // - a folder of the Hugging Face checkpoint (nvidia/parakeet-tdt-0.6b-v3:
  // config.json, generation_config.json, model.safetensors, tokenizer.json)
  // - the chain per piece: the log-mel of Parakeet (mormot.ai.infer.audio), the
  // FastConformer encoder, the greedy TDT search and the text
  // (mormot.ai.infer.model.parakeet), each checked against transformers 5.19.0
  // (tests/test.infer.parakeet.pas); the input rules of TNativeAsrQwen3
  // - our rules for the options: the model is not told the language and gives
  // none - a language of the options is reported as the pieces' language, as
  // given; the context is ignored; MaxNewTokens bounds the tokens of a piece
  // that give text (blanks, the end token and the other control tokens not
  // counted): a piece with more is cut there - maybe within a word - and not
  // complete; a piece is not complete either when the search stopped at its
  // length bound before the last row; a piece of less than one frame (160
  // samples) gives no text
  // - needs a 64-bit process (the weights widened to F32 take 2.5 GB): Create
  // raises EAsrError in a 32-bit one
  // - one transcription at a time per instance (a lock)
  TNativeAsrParakeet = class(TInterfacedObject, IAsrTranscriber)
  protected
    fBackend: TInferCpuFastBackend;
    fEncoder: TParakeetEncoder;
    fDecoder: TParakeetDecoder;
    fText: TParakeetText;
    fFrontEnd: TInferMelFrontEnd;
    fModel: RawUtf8;
    fLock: TOSLightLock;
    /// one piece of 16 kHz samples
    procedure Piece(aSamples: PSingleArray; aCount: PtrInt;
      const aOptions: TAsrOptions; var aPiece: TAsrPiece;
      var aEncode, aDecode: double);
  public
    /// load the checkpoint in aFolder under the name aModelName ('' = the name
    // of the folder); aThreads as TInferCpuFastBackend.Create (0 = default)
    // - raises EInferError on another layout
    constructor Create(const aFolder: TFileName; const aModelName: RawUtf8 = '';
      aThreads: integer = 0); reintroduce;
    destructor Destroy; override;
    procedure Transcribe(aSamples: PSingleArray; aCount: PtrInt;
      aSampleRate: integer; const aOptions: TAsrOptions; out aResult: TAsrResult);
    procedure TranscribeWav(const aWav: RawByteString;
      const aOptions: TAsrOptions; out aResult: TAsrResult);
    function Model: RawUtf8;
    /// the encoder, decoder and text side, for tests and measurements
    property Encoder: TParakeetEncoder
      read fEncoder;
    property Decoder: TParakeetDecoder
      read fDecoder;
    property Text: TParakeetText
      read fText;
  end;


implementation

const
  ASR_RATE = 16000;
  // the quiet window AsrSplit looks for: 0.2 s
  ASR_SPLIT_WINDOW = ASR_RATE div 5;


// the checks and the input rules shared by both transcribers: aAudio the
// samples as mono 16 kHz with the peak limited, aCuts where the pieces start
// (none without samples)
procedure PrepareAudio(aOwner: TObject; aSamples: PSingleArray; aCount: PtrInt;
  aSampleRate: integer; const aOptions: TAsrOptions;
  out aAudio: TSingleDynArray; out aCuts: TInt64DynArray);
var
  i, maxSamples: PtrInt;
  seconds: double;
begin
  aAudio := nil;
  aCuts := nil;
  seconds := aOptions.PieceSeconds;
  if not AsrFinite(seconds) then // not formatted: no float load of a NaN
    EAsrError.RaiseUtf8('%.Transcribe: piece length not finite', [aOwner]);
  if seconds = 0 then
    seconds := ASR_PIECE_SECONDS;
  if (seconds < 1) or (seconds > 300) then
    EAsrError.RaiseUtf8('%.Transcribe: pieces of % s', [aOwner, seconds]);
  if aOptions.MaxNewTokens < 0 then
    EAsrError.RaiseUtf8('%.Transcribe: % new tokens', [aOwner,
      aOptions.MaxNewTokens]);
  // only finite samples: NaN or infinity would run through every stage
  for i := 0 to aCount - 1 do
    if PCardinal(@aSamples^[i])^ and $7f800000 = $7f800000 then
      EAsrError.RaiseUtf8('%.Transcribe: sample % is not finite', [aOwner, i]);
  // mono 16 kHz, the peak limited: our copy, the caller's samples stay
  if aCount > 0 then
    InferResample(aSamples, aCount, aSampleRate, ASR_RATE, aAudio);
  InferAudioLimitPeak(pointer(aAudio), length(aAudio));
  if aAudio = nil then
    exit; // no samples: no piece
  maxSamples := Trunc(seconds * ASR_RATE);
  aCuts := AsrSplit(pointer(aAudio), length(aAudio), maxSamples, ASR_SPLIT_WINDOW);
end;

// the length of piece aIndex of aCuts in aTotal samples
function PieceLength(const aCuts: TInt64DynArray; aIndex, aTotal: PtrInt): PtrInt;
begin
  if aIndex < high(aCuts) then
    result := aCuts[aIndex + 1] - aCuts[aIndex]
  else
    result := aTotal - aCuts[aIndex];
end;


{ TNativeAsrQwen3 }

constructor TNativeAsrQwen3.Create(const aFolder: TFileName;
  const aModelName: RawUtf8; aThreads: integer; aDecoderWeights: TInferDType);
var
  dir: TFileName;
  cfg: TInferMelConfig;
begin
  inherited Create;
  fLock.Init;
  dir := IncludeTrailingPathDelimiter(aFolder);
  fModel := aModelName;
  if fModel = '' then
    fModel := StringToUtf8(ExtractFileName(ExcludeTrailingPathDelimiter(aFolder)));
  fBackend := TInferCpuFastBackend.Create(aThreads);
  fEncoder := TQwen3AsrEncoder.Create(dir, fBackend);
  // plain Qwen3 under model.language_model., the head tied to the embedding
  fDecoder := TQwen3Model.CreateStack(dir, fBackend, 'text_config',
    'model.language_model.', 'model.language_model.embed_tokens.weight',
    'model.language_model.embed_tokens.weight', aDecoderWeights);
  fTokenizer := TBpeTokenizer.Create(dir + 'tokenizer.json');
  fText := TQwen3AsrText.Create(fTokenizer, dir + 'tokenizer.json');
  if fEncoder.Config.OutputDim <> fDecoder.Config.Hidden then
    EInferError.RaiseUtf8('%: projector width % for a decoder of %', [self,
      fEncoder.Config.OutputDim, fDecoder.Config.Hidden]);
  InferMelConfigQwen3Asr(cfg);
  if cfg.MelBins <> fEncoder.Config.MelBins then
    EInferError.RaiseUtf8('%: % mel bins for an encoder of %', [self,
      cfg.MelBins, fEncoder.Config.MelBins]);
  fFrontEnd := TInferMelFrontEnd.Create(cfg);
end;

destructor TNativeAsrQwen3.Destroy;
begin
  fFrontEnd.Free;
  fText.Free;
  fTokenizer.Free;
  if fDecoder <> nil then
    fDecoder.Device := nil;
  fDevice.Free; // after the decoder forgot it, before the decoder
  fDecoder.Free; // before the backend: it forgets its weights there
  fEncoder.Free;
  fBackend.Free;
  fLock.Done;
  inherited Destroy;
end;

function TNativeAsrQwen3.Model: RawUtf8;
begin
  result := fModel;
end;

procedure TNativeAsrQwen3.SetDevice(aDevice: TDecoderDevice);
var
  old: TDecoderDevice;
begin
  if (aDevice <> nil) and (aDevice.Model <> fDecoder) then
    EAsrError.RaiseUtf8('%.Device: % computes another model', [self, aDevice]);
  old := nil;
  fLock.Lock; // a transcription holds it until its last piece is done
  try
    // the same instance again: nothing to free
    if aDevice <> fDevice then
    begin
      // a context is made and freed within a piece: none is left over
      fDecoder.Device := aDevice;
      old := fDevice;
      fDevice := aDevice;
    end;
  finally
    fLock.UnLock;
  end;
  old.Free;
end;

procedure TNativeAsrQwen3.Piece(aSamples: PSingleArray; aCount: PtrInt;
  const aOptions: TAsrOptions; var aPiece: TAsrPiece; var aEncode, aDecode: double);
var
  feat, rows, embeds, logits: TSingleDynArray;
  ids, gen: TIntegerDynArray;
  frames, valid, n, h, vocab, first, i, maxNew: PtrInt;
  tok: integer;
  ctx: TDecoderContext;
  timer: TPrecisionTimer;
  raw, lang, said: RawUtf8;
begin
  // the audio rows
  timer.Start;
  fFrontEnd.Compute(aSamples, aCount, feat, frames, valid);
  fEncoder.Encode(pointer(feat), frames, valid, rows);
  feat := nil;
  aEncode := aEncode + timer.StopInMicroSec / 1e6;
  timer.Start;
  n := length(rows) div fEncoder.Config.OutputDim;
  first := fText.Prompt(aOptions.Context, aOptions.Language, n, ids);
  // the prompt and one generated token must fit the positions of the decoder:
  // checked before the rows are allocated (a long context is refused here)
  if length(ids) >= fDecoder.Config.MaxPositions then
    EAsrError.RaiseUtf8('%: a prompt of % tokens for % positions', [self,
      length(ids), fDecoder.Config.MaxPositions]);
  // the prompt as rows: the embedding of every id, the audio rows in place
  // of the <|audio_pad|> ids
  h := fDecoder.Config.Hidden;
  SetLength(embeds, length(ids) * h);
  if first > 0 then
    fDecoder.Embed(pointer(ids), first, pointer(embeds));
  MoveFast(rows[0], embeds[first * h], n * h * SizeOf(single));
  rows := nil;
  i := first + n;
  fDecoder.Embed(@ids[i], length(ids) - i, @embeds[i * h]);
  SetLength(logits, fDecoder.Config.VocabSize);
  // our rule: only ids the tokenizer has a text for are chosen - the head of
  // Qwen3-ASR-0.6B has rows past them (151705..151935) that decode to nothing
  vocab := fDecoder.Config.VocabSize;
  if fTokenizer.VocabSize < vocab then
    vocab := fTokenizer.VocabSize;
  maxNew := aOptions.MaxNewTokens;
  if maxNew = 0 then
    maxNew := ASR_MAX_NEW_TOKENS;
  if maxNew > fDecoder.Config.MaxPositions - length(ids) then
    maxNew := fDecoder.Config.MaxPositions - length(ids); // the positions left
  SetLength(gen, 64); // grows with the tokens: a large limit costs nothing
  aPiece.Tokens := 0;
  aPiece.Complete := false;
  ctx := fDecoder.NewContext;
  try
    fDecoder.ForwardEmbeds(ctx, pointer(embeds), length(ids), pointer(logits));
    embeds := nil;
    // greedy up to a stop token
    while aPiece.Tokens < maxNew do
    begin
      tok := InferArgMax(pointer(logits), vocab);
      if fText.IsStop(tok) then
      begin
        aPiece.Complete := true;
        break;
      end;
      if aPiece.Tokens >= length(gen) then
        SetLength(gen, length(gen) * 2);
      gen[aPiece.Tokens] := tok;
      inc(aPiece.Tokens);
      if aPiece.Tokens < maxNew then
        fDecoder.Forward(ctx, @tok, 1, pointer(logits));
    end;
  finally
    ctx.Free;
  end;
  raw := fText.Decode(pointer(gen), aPiece.Tokens);
  Qwen3AsrParse(raw, lang, said);
  aPiece.Text := said;
  aPiece.Language := lang;
  if (lang = '') and (aOptions.Language <> '') then
    Qwen3AsrLanguage(aOptions.Language, aPiece.Language); // the forced one
  aDecode := aDecode + timer.StopInMicroSec / 1e6;
end;

procedure TNativeAsrQwen3.Transcribe(aSamples: PSingleArray; aCount: PtrInt;
  aSampleRate: integer; const aOptions: TAsrOptions; out aResult: TAsrResult);
var
  audio: TSingleDynArray;
  cuts: TInt64DynArray;
  name: RawUtf8;
  i, first, len: PtrInt;
begin
  Finalize(aResult);
  FillCharFast(aResult, SizeOf(aResult), 0);
  if (aCount < 0) or ((aCount > 0) and (aSamples = nil)) or (aSampleRate <= 0) then
    EAsrError.RaiseUtf8('%.Transcribe: % samples at % Hz', [self, aCount,
      aSampleRate]);
  if (aOptions.Language <> '') and not Qwen3AsrLanguage(aOptions.Language, name) then
    EAsrError.RaiseUtf8('%.Transcribe: unknown language %', [self,
      aOptions.Language]);
  PrepareAudio(self, aSamples, aCount, aSampleRate, aOptions, audio, cuts);
  aResult.AudioSeconds := length(audio) / ASR_RATE;
  aResult.Language := name;
  if audio = nil then
    exit; // no samples: no piece, no text
  SetLength(aResult.Pieces, length(cuts));
  fLock.Lock;
  try
    for i := 0 to high(cuts) do
    begin
      first := cuts[i];
      len := PieceLength(cuts, i, length(audio));
      aResult.Pieces[i].StartSeconds := first / ASR_RATE;
      aResult.Pieces[i].EndSeconds := (first + len) / ASR_RATE;
      Piece(@audio[first], len, aOptions, aResult.Pieces[i],
        aResult.EncodeSeconds, aResult.DecodeSeconds);
      inc(aResult.Tokens, aResult.Pieces[i].Tokens);
      if aResult.Language = '' then
        aResult.Language := aResult.Pieces[i].Language;
    end;
  finally
    fLock.UnLock;
  end;
  aResult.Text := AsrJoin(aResult.Pieces, aResult.Language);
end;

procedure TNativeAsrQwen3.TranscribeWav(const aWav: RawByteString;
  const aOptions: TAsrOptions; out aResult: TAsrResult);
var
  samples: TSingleDynArray;
  rate, channels: integer;
begin
  InferWavDecode(pointer(aWav), length(aWav), samples, rate, channels);
  Transcribe(pointer(samples), length(samples), rate, aOptions, aResult);
end;


{ TNativeAsrParakeet }

constructor TNativeAsrParakeet.Create(const aFolder: TFileName;
  const aModelName: RawUtf8; aThreads: integer);
var
  dir: TFileName;
  cfg: TInferMelConfig;
begin
  inherited Create;
  fLock.Init;
  {$ifdef CPU32}
  // the weights widened to F32 take 2.5 GB: refused before any is loaded
  EAsrError.RaiseUtf8('%: Parakeet needs a 64-bit process', [self]);
  {$endif CPU32}
  dir := IncludeTrailingPathDelimiter(aFolder);
  fModel := aModelName;
  if fModel = '' then
    fModel := StringToUtf8(ExtractFileName(ExcludeTrailingPathDelimiter(aFolder)));
  fBackend := TInferCpuFastBackend.Create(aThreads);
  fEncoder := TParakeetEncoder.Create(dir, fBackend);
  fDecoder := TParakeetDecoder.Create(dir, fBackend);
  fText := TParakeetText.Create(dir + 'tokenizer.json');
  if fText.Count <> fDecoder.Config.Blank then
    EInferError.RaiseUtf8('%: % pieces for the blank %', [self, fText.Count,
      fDecoder.Config.Blank]);
  InferMelConfigParakeet(cfg);
  if cfg.MelBins <> fEncoder.Config.MelBins then
    EInferError.RaiseUtf8('%: % mel bins for an encoder of %', [self,
      cfg.MelBins, fEncoder.Config.MelBins]);
  fFrontEnd := TInferMelFrontEnd.Create(cfg);
end;

destructor TNativeAsrParakeet.Destroy;
begin
  fFrontEnd.Free;
  fText.Free;
  fDecoder.Free; // before the backend: they forget their weights there
  fEncoder.Free;
  fBackend.Free;
  fLock.Done;
  inherited Destroy;
end;

function TNativeAsrParakeet.Model: RawUtf8;
begin
  result := fModel;
end;

procedure TNativeAsrParakeet.Piece(aSamples: PSingleArray; aCount: PtrInt;
  const aOptions: TAsrOptions; var aPiece: TAsrPiece; var aEncode, aDecode: double);
var
  feat, rows: TSingleDynArray;
  ids: TIntegerDynArray;
  steps: TParakeetSteps;
  frames, valid, maxNew, nrows: PtrInt;
  timer: TPrecisionTimer;
begin
  aPiece.Tokens := 0;
  aPiece.Complete := true;
  aPiece.Text := '';
  aPiece.Language := aOptions.Language; // the model gives none: as given
  timer.Start;
  fFrontEnd.Compute(aSamples, aCount, feat, frames, valid);
  if valid < 1 then
  begin
    aEncode := aEncode + timer.StopInMicroSec / 1e6;
    exit; // less than one frame: nothing to encode, no text (our rule)
  end;
  fEncoder.Encode(pointer(feat), frames, valid, rows);
  feat := nil;
  aEncode := aEncode + timer.StopInMicroSec / 1e6;
  timer.Start;
  nrows := length(rows) div fDecoder.Config.DecoderHidden;
  fDecoder.Decode(pointer(rows), nrows, frames, steps);
  rows := nil;
  maxNew := aOptions.MaxNewTokens;
  if maxNew = 0 then
    maxNew := ASR_MAX_NEW_TOKENS;
  // the tokens that give text, up to maxNew (TextIds: our rules)
  aPiece.Complete := fText.TextIds(steps, nrows, fDecoder.Config.Eos, maxNew, ids);
  aPiece.Tokens := length(ids);
  aPiece.Text := fText.Decode(ids);
  aDecode := aDecode + timer.StopInMicroSec / 1e6;
end;

procedure TNativeAsrParakeet.Transcribe(aSamples: PSingleArray; aCount: PtrInt;
  aSampleRate: integer; const aOptions: TAsrOptions; out aResult: TAsrResult);
var
  audio: TSingleDynArray;
  cuts: TInt64DynArray;
  i, first, len: PtrInt;
begin
  Finalize(aResult);
  FillCharFast(aResult, SizeOf(aResult), 0);
  if (aCount < 0) or ((aCount > 0) and (aSamples = nil)) or (aSampleRate <= 0) then
    EAsrError.RaiseUtf8('%.Transcribe: % samples at % Hz', [self, aCount,
      aSampleRate]);
  PrepareAudio(self, aSamples, aCount, aSampleRate, aOptions, audio, cuts);
  aResult.AudioSeconds := length(audio) / ASR_RATE;
  aResult.Language := aOptions.Language;
  if audio = nil then
    exit; // no samples: no piece, no text
  SetLength(aResult.Pieces, length(cuts));
  fLock.Lock;
  try
    for i := 0 to high(cuts) do
    begin
      first := cuts[i];
      len := PieceLength(cuts, i, length(audio));
      aResult.Pieces[i].StartSeconds := first / ASR_RATE;
      aResult.Pieces[i].EndSeconds := (first + len) / ASR_RATE;
      Piece(@audio[first], len, aOptions, aResult.Pieces[i],
        aResult.EncodeSeconds, aResult.DecodeSeconds);
      inc(aResult.Tokens, aResult.Pieces[i].Tokens);
    end;
  finally
    fLock.UnLock;
  end;
  aResult.Text := AsrJoin(aResult.Pieces, aResult.Language);
end;

procedure TNativeAsrParakeet.TranscribeWav(const aWav: RawByteString;
  const aOptions: TAsrOptions; out aResult: TAsrResult);
var
  samples: TSingleDynArray;
  rate, channels: integer;
begin
  InferWavDecode(pointer(aWav), length(aWav), samples, rate, channels);
  Transcribe(pointer(samples), length(samples), rate, aOptions, aResult);
end;


end.
