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
    - TNativeAsrParakeetStream: its live transcription (IAsrStream)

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

  TNativeAsrParakeetStream = class;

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
  // - one transcription at a time per instance (a lock); OpenStream opens a
  // live transcription (TNativeAsrParakeetStream) that shares the model and
  // takes the same lock for its encoder and search work
  TNativeAsrParakeet = class(TInterfacedObject, IAsrTranscriber, IAsrStreamer)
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
    /// a live transcription of mono audio at aSampleRate (IAsrStreamer)
    // - our rules for the options: Hop, Left and Right rounded to rows of 80
    // ms (the nearest sample first, then halves up), each at least one row;
    // PauseSeconds and MinSpeechSeconds to frames of 10 ms, at least one;
    // PreRollSeconds to samples; MaxStretchSeconds to rows, longer than
    // Right;
    // MaxBacklogSeconds (rounded to the nearest input sample) at least Hop +
    // Right plus one row and the resampler's delay
    // (TInferResampler.DelaySeconds); all finite and at most an hour;
    // MaxNewTokens not negative - EAsrError otherwise
    // - the stream holds a reference to the transcriber: call it through an
    // interface reference (IAsrStreamer), not on an instance that no interface
    // holds, else releasing the stream frees the transcriber
    function OpenStream(aSampleRate: integer;
      const aOptions: TAsrStreamOptions): IAsrStream;
    /// the encoder, decoder and text side, for tests and measurements
    property Encoder: TParakeetEncoder
      read fEncoder;
    property Decoder: TParakeetDecoder
      read fDecoder;
    property Text: TParakeetText
      read fText;
  end;

  /// the state of the stretch the stream searches
  TParakeetStretchStop = (
    pssOpen, pssWaiting, pssEnded);

  /// a live transcription by TNativeAsrParakeet (IAsrStream) - our rules of
  // docs/native-asr-live.md, slices L2 and L3
  // - audio in: TInferResampler to 16 kHz, then the running peak rule
  // (InferAudioLimitPeakRunning); every 10-ms frame judged by TAsrQuiet;
  // features: TInferMelStream per stretch
  // - idle: no stretch open; one opens at the frame that completes
  // MinSpeechSeconds of frames that are not quiet, at the row boundary at or
  // before PreRollSeconds ahead of the first of them (not before the stream
  // start or the end of the last stretch)
  // - every Hop rows of a stretch an update: the window of rows
  // [CommitEnd - Left, e) normalised by its own statistics and encoded; the
  // search committed up to e - Right (TParakeetGreedy.Resume), a copy of it
  // searched on to e for the tentative text
  // - a stretch ends: when its committed search ends (the end token, the
  // per-row budget, the token limit) at its CutFloor, the next one opening
  // there; after PauseSeconds of quiet frames at the row boundary nearest the
  // middle of the pause (at least CutFloor), the stream turning idle; at the
  // first update at MaxStretchSeconds or more at the quietest row boundary
  // of [CutFloor, e - 1] (at least CutFloor), the next one opening there; a
  // cut past e waits for the update that reaches it; the cuts of the pause
  // and longest-stretch rules commit the rest by a final search over the
  // frames of the stretch's own audio, as offline; Finish ends the open
  // stretch at the end of the audio
  // - every stretch end is followed by aseRevision: the stretch searched anew
  // from its first row on the frames of its own audio up to its end - the
  // text of Transcribe on that audio, as one piece (docs/native-asr-live.md,
  // Revision)
  // - memory: the audio of the open stretch (bounded by MaxStretchSeconds,
  // a search end or a pause), in idle the audio a stretch could still start in
  TNativeAsrParakeetStream = class(TInterfacedObject, IAsrStream)
  protected
    fOwner: TNativeAsrParakeet;
    fOwnerRef: IAsrTranscriber;  // the model lives as long as the stream
    fRate: integer;
    fHop, fLeft, fRight: PtrInt; // rows
    fMaxStretch: PtrInt;         // rows
    fPauseFrames, fSpeechFrames: PtrInt; // 10-ms frames
    fPreRoll: Int64;             // samples at 16 kHz
    fMaxBacklog: Int64;          // in input samples
    fLanguage: RawUtf8;
    fNoSpaces: boolean;
    // the input, shared with Feed under fLock
    fLock: TOSLightLock;
    fPending: TSingleDynArray;
    fPendingCount: PtrInt;
    fFed: Int64;                 // input samples fed
    fFinishing, fBroken: boolean;
    fCommittedSample: Int64;     // for the backlog of Feed (set by Positions)
    // the audio at 16 kHz: fAudio[0] is sample fAudioFirst of the session
    fResampler: TInferResampler;
    fResampled: boolean;         // the resampler finished
    fPeak: single;
    fAudio: TSingleDynArray;
    fAudioFirst, fHeard: Int64;
    fCommitted: Int64;           // the end of the committed audio, in samples
    // the 10-ms frames of the audio heard: fEnergy[0] and fQuietFrame[0] are
    // frame fAudioFirst div ASR_QUIET_FRAME of the session
    fQuiet: TAsrQuiet;
    fEnergy: TDoubleDynArray;
    fQuietFrame: TBooleanDynArray;
    fFrames: Int64;              // the frames judged
    // idle: no stretch open; the frame the idle rule looks at next, the
    // frames that are not quiet before it in a row, the end of the last
    // stretch (a session row)
    fIdle: boolean;
    fScan: Int64;
    fRun: PtrInt;
    fLastEnd: Int64;
    // the open stretch: its first row in the session, its frames, its search
    fStart: Int64;
    fMel: TInferMelStream;
    fSearch: TParakeetSearch;
    fRules: TParakeetRules;
    fState: TParakeetState;
    fSteps: TParakeetSteps;
    fTaken: PtrInt;              // steps whose text tokens are in fIds
    fIds: TIntegerDynArray;
    fIdCount: PtrInt;
    fText: RawUtf8;              // the stretch's committed text handed out
    fNextHop: PtrInt;            // e of the next update (stretch rows)
    fCommitEnd: PtrInt;          // stretch rows
    fPauseScan: Int64;           // the next frame the pause rule looks at
    fQuietRun: PtrInt;           // quiet frames before it in a row
    fCut: PtrInt;                // pssWaiting: where the stretch ends
    fCutFinal, fCutIdle: boolean; // pssWaiting: a final search at the cut,
                                 // the stream idle after it (a pause)
    fStop: TParakeetStretchStop;
    fComplete: boolean;
    fStretchId: integer;
    fGaveText: boolean;          // an earlier stretch gave text
    fFinalDone, fFinishedOut: boolean;
    // the encoded window of the last update
    fRows: TSingleDynArray;
    fRowsEnd, fRowsFirst, fRowsCount: PtrInt;
    fRowsWhole: boolean;         // fRows: the whole stretch (Encode aFinal)
    // the revision of the last stretch end, given by the next Process
    fRevision: TAsrPiece;
    fRevisionId: integer;
    fRevisionDue: boolean;
    procedure TakeInput;
    function FrameQuiet(aFrame: Int64): boolean;
    function ScanIdle: boolean;
    function ScanPause(aEnd: PtrInt): PtrInt;
    function Quietest(aFirst, aLast: PtrInt): PtrInt;
    procedure OpenStretch(aStart: Int64);
    procedure GoIdle(aEnd: Int64);
    function Encode(aMel: TInferMelStream; aEnd: PtrInt; aFinal: boolean): boolean;
    procedure AppendIds;
    procedure Commit(var aDelta: RawUtf8);
    function Update(aEnd: PtrInt; var aUpdate: TAsrStreamUpdate): boolean;
    procedure Cut(aCut: PtrInt; aFinal, aIdle: boolean;
      var aUpdate: TAsrStreamUpdate);
    procedure Tentative(var aUpdate: TAsrStreamUpdate);
    procedure EndStretch(aEndSample: Int64; var aUpdate: TAsrStreamUpdate);
    procedure FinalSearch(aMel: TInferMelStream; var aUpdate: TAsrStreamUpdate);
    procedure Final(var aUpdate: TAsrStreamUpdate);
    procedure Revise(aMel: TInferMelStream; out aPiece: TAsrPiece);
    procedure Revised(const aPiece: TAsrPiece; const aUpdate: TAsrStreamUpdate);
    procedure Trim;
    procedure Positions(var aUpdate: TAsrStreamUpdate);
  public
    /// called by TNativeAsrParakeet.OpenStream, the options checked there
    // (Hop, Left and Right in rows as rounded there; the other lengths are
    // rounded here, as OpenStream checks them)
    constructor Create(aOwner: TNativeAsrParakeet; aSampleRate: integer;
      aHop, aLeft, aRight: PtrInt; const aOptions: TAsrStreamOptions); reintroduce;
    destructor Destroy; override;
    function Feed(aSamples: PSingleArray; aCount: PtrInt): boolean;
    function Process(out aUpdate: TAsrStreamUpdate): TAsrStreamEvent;
    procedure Finish;
  end;


implementation

const
  ASR_RATE = 16000;
  // the quiet window AsrSplit looks for: 0.2 s
  ASR_SPLIT_WINDOW = ASR_RATE div 5;
  // the rows of the Parakeet checkpoints a stream takes (OpenStream checks
  // them): 8 frames of 160 samples, 80 ms
  STREAM_ROW_FRAMES = 8;
  STREAM_ROW_SAMPLES = 1280;

// seconds to units of aUnit samples at 16 kHz: the nearest sample, then
// halves up (in integers, so that 8.04 s gives 101 rows whatever the double
// rounding)
function StreamUnits(aSeconds: double; aUnit: PtrInt): Int64;
begin
  result := (Round(aSeconds * ASR_RATE) + aUnit div 2) div aUnit;
end;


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

function TNativeAsrParakeet.OpenStream(aSampleRate: integer;
  const aOptions: TAsrStreamOptions): IAsrStream;
var
  hop, left, right: PtrInt;
  delay: double;
  backlog, floor: Int64;
  rs: TInferResampler;

  // seconds to units of aUnit samples (StreamUnits), at least aLeast of them
  function Units(aSeconds: double; aUnit, aLeast: PtrInt;
    const aName: RawUtf8): PtrInt;
  begin
    if not AsrFinite(aSeconds) then // not formatted: no float load of a NaN
      EAsrError.RaiseUtf8('%.OpenStream: % not finite', [self, aName]);
    if (aSeconds < 0) or (aSeconds > 3600) then
      EAsrError.RaiseUtf8('%.OpenStream: % of % s', [self, aName, aSeconds]);
    result := StreamUnits(aSeconds, aUnit);
    if result < aLeast then
      EAsrError.RaiseUtf8('%.OpenStream: % of % s is too short',
        [self, aName, aSeconds]);
  end;

begin
  if (aSampleRate <= 0) or (aOptions.Options.MaxNewTokens < 0) then
    EAsrError.RaiseUtf8('%.OpenStream: % Hz, % new tokens', [self, aSampleRate,
      aOptions.Options.MaxNewTokens]);
  // rows of 8 frames of 160 samples: the checkpoints the stream was built for
  if (fEncoder.RowCount(STREAM_ROW_FRAMES) <> 1) or
     (fEncoder.RowCount(STREAM_ROW_FRAMES + 1) <> 2) or
     (fFrontEnd.Config.Hop * STREAM_ROW_FRAMES <> STREAM_ROW_SAMPLES) then
    EAsrError.RaiseUtf8('%.OpenStream: rows of another length', [self]);
  hop := Units(aOptions.HopSeconds, STREAM_ROW_SAMPLES, 1, 'hop');
  left := Units(aOptions.LeftSeconds, STREAM_ROW_SAMPLES, 1, 'left context');
  right := Units(aOptions.RightSeconds, STREAM_ROW_SAMPLES, 1, 'right context');
  // the stretch rules: a pause and the sound that opens a stretch of a frame
  // or more, the pre-roll of any length, the longest stretch past Right
  Units(aOptions.PauseSeconds, ASR_QUIET_FRAME, 1, 'pause');
  Units(aOptions.MinSpeechSeconds, ASR_QUIET_FRAME, 1, 'speech');
  Units(aOptions.PreRollSeconds, 1, 0, 'pre-roll');
  Units(aOptions.MaxStretchSeconds, STREAM_ROW_SAMPLES, right + 1,
    'longest stretch'); // longer than Right
  if not AsrFinite(aOptions.MaxBacklogSeconds) then
    EAsrError.RaiseUtf8('%.OpenStream: backlog not finite', [self]);
  delay := 0; // Delphi does not see that the except branch always raises
  try
    rs := TInferResampler.Create(aSampleRate, ASR_RATE);
    try
      delay := rs.DelaySeconds;
    finally
      rs.Free;
    end;
  except
    on E: EInferAudio do
      EAsrError.RaiseUtf8('%.OpenStream: %', [self, E.Message]);
  end;
  // the floor: once every update due is made, what is not committed is less
  // than Hop + Right rows, the last 40 samples of a row and the resampler's
  // delay - a row more is kept as margin, so that a refused Feed always
  // leaves Process an update to make (a stretch waiting for its cut has
  // committed up to e, since its NextRow is past e)
  // - compared in samples (times both rates), so that no double rounding
  // moves the limit
  if (aOptions.MaxBacklogSeconds < 0) or (aOptions.MaxBacklogSeconds > 3600) then
    EAsrError.RaiseUtf8('%.OpenStream: a backlog of % s', [self,
      aOptions.MaxBacklogSeconds]);
  backlog := Round(aOptions.MaxBacklogSeconds * aSampleRate);
  floor := Int64(hop + right + 1) * STREAM_ROW_SAMPLES * aSampleRate +
    Round(delay * aSampleRate) * ASR_RATE;
  if backlog * ASR_RATE < floor then
    EAsrError.RaiseUtf8('%.OpenStream: a backlog of % s is less than % s',
      [self, aOptions.MaxBacklogSeconds, floor / ASR_RATE / aSampleRate]);
  result := TNativeAsrParakeetStream.Create(self, aSampleRate, hop, left,
    right, aOptions);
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


{ TNativeAsrParakeetStream }

constructor TNativeAsrParakeetStream.Create(aOwner: TNativeAsrParakeet;
  aSampleRate: integer; aHop, aLeft, aRight: PtrInt;
  const aOptions: TAsrStreamOptions);
var
  i, maxNew: PtrInt;
  text: TBooleanDynArray;
begin
  inherited Create;
  fLock.Init;
  fOwner := aOwner;
  fOwnerRef := aOwner;
  fRate := aSampleRate;
  fHop := aHop;
  fLeft := aLeft;
  fRight := aRight;
  fMaxStretch := StreamUnits(aOptions.MaxStretchSeconds, STREAM_ROW_SAMPLES);
  fPauseFrames := StreamUnits(aOptions.PauseSeconds, ASR_QUIET_FRAME);
  fSpeechFrames := StreamUnits(aOptions.MinSpeechSeconds, ASR_QUIET_FRAME);
  fPreRoll := Round(aOptions.PreRollSeconds * ASR_RATE);
  fMaxBacklog := Round(aOptions.MaxBacklogSeconds * aSampleRate);
  fLanguage := aOptions.Options.Language;
  fNoSpaces := AsrNoSpaces(fLanguage);
  fResampler := TInferResampler.Create(aSampleRate, ASR_RATE);
  fQuiet := TAsrQuiet.Create;
  fSearch := TParakeetSearch.Create(aOwner.fDecoder);
  // the stream's rules: the per-row budget, and the tokens that give text
  // counted per stretch as TextIds counts them offline
  aOwner.fDecoder.StreamRules(fRules);
  SetLength(text, aOwner.fDecoder.Config.Vocab);
  for i := 0 to high(text) do
    text[i] := (i < aOwner.fText.Count) and (i <> fRules.Eos) and
      aOwner.fText.HasText(i);
  fRules.Text := text;
  maxNew := aOptions.Options.MaxNewTokens;
  if maxNew = 0 then
    maxNew := ASR_MAX_NEW_TOKENS;
  fRules.MaxNewTokens := maxNew;
  // the stream starts idle
  fIdle := true;
  fStop := pssEnded;
end;

destructor TNativeAsrParakeetStream.Destroy;
begin
  fMel.Free;
  fSearch.Free;
  fQuiet.Free;
  fResampler.Free;
  fLock.Done;
  inherited Destroy;
end;

function TNativeAsrParakeetStream.Feed(aSamples: PSingleArray;
  aCount: PtrInt): boolean;
var
  i: PtrInt;
  bad: RawUtf8;
begin
  if (aCount < 0) or ((aCount > 0) and (aSamples = nil)) then
    EAsrError.RaiseUtf8('%.Feed: % samples', [self, aCount]);
  for i := 0 to aCount - 1 do
    if PCardinal(@aSamples^[i])^ and $7f800000 = $7f800000 then
      EAsrError.RaiseUtf8('%.Feed: sample % is not finite', [self, i]);
  if aCount > fMaxBacklog then
    EAsrError.RaiseUtf8('%.Feed: % samples are longer than the backlog of %',
      [self, aCount, fMaxBacklog]);
  result := false;
  bad := '';
  fLock.Lock;
  try
    if fBroken then
      bad := 'the stream is broken'
    else if fFinishing then
      bad := 'after Finish'
    // fed - committed < backlog, in samples times both rates
    else if fFed * ASR_RATE - fCommittedSample * fRate <
            fMaxBacklog * ASR_RATE then
    begin
      if fPendingCount + aCount > length(fPending) then
        SetLength(fPending, NextGrow(fPendingCount + aCount));
      if aCount > 0 then
        MoveFast(aSamples^[0], fPending[fPendingCount], aCount * SizeOf(single));
      inc(fPendingCount, aCount);
      inc(fFed, aCount);
      result := true;
    end;
  finally
    fLock.UnLock;
  end;
  if bad <> '' then
    EAsrError.RaiseUtf8('%.Feed: %', [self, bad]);
end;

procedure TNativeAsrParakeetStream.Finish;
var
  broken: boolean;
begin
  fLock.Lock;
  try
    broken := fBroken;
    fFinishing := true;
  finally
    fLock.UnLock;
  end;
  if broken then
    EAsrError.RaiseUtf8('%.Finish: the stream is broken', [self]);
end;

procedure TNativeAsrParakeetStream.TakeInput;
var
  input, output: TSingleDynArray;
  n, count, first, f: PtrInt;
  finishing: boolean;
  e: double;
begin
  fLock.Lock;
  try
    input := fPending;
    n := fPendingCount;
    fPending := nil;
    fPendingCount := 0;
    finishing := fFinishing;
  finally
    fLock.UnLock;
  end;
  count := 0;
  if n > 0 then
    fResampler.Feed(pointer(input), n, output, count);
  input := nil;
  if finishing and not fResampled then
  begin
    fResampler.Finish(output, count);
    fResampled := true;
  end;
  if count = 0 then
    exit;
  // our level rule, causal: the peak so far
  InferAudioLimitPeakRunning(pointer(output), count, fPeak);
  first := fHeard - fAudioFirst;
  if first + count > length(fAudio) then
    SetLength(fAudio, NextGrow(first + count));
  MoveFast(output[0], fAudio[first], count * SizeOf(single));
  inc(fHeard, count);
  // every whole frame judged once, in order (the partial last one of the
  // audio is not)
  while (fFrames + 1) * ASR_QUIET_FRAME <= fHeard do
  begin
    f := fFrames - fAudioFirst div ASR_QUIET_FRAME;
    if f >= length(fEnergy) then
    begin
      SetLength(fEnergy, NextGrow(f + 1));
      SetLength(fQuietFrame, length(fEnergy));
    end;
    e := AsrFrameEnergy(@fAudio[fFrames * ASR_QUIET_FRAME - fAudioFirst],
      ASR_QUIET_FRAME);
    fEnergy[f] := e;
    fQuietFrame[f] := fQuiet.Quiet(e);
    inc(fFrames);
  end;
  // the open stretch hears every new sample (it starts at or before them)
  if not fIdle then
    fMel.Feed(pointer(output), count);
end;

function TNativeAsrParakeetStream.FrameQuiet(aFrame: Int64): boolean;
begin
  result := fQuietFrame[aFrame - fAudioFirst div ASR_QUIET_FRAME];
end;

// the idle rule over the frames judged: true when a stretch opened
function TNativeAsrParakeetStream.ScanIdle: boolean;
var
  f, first, row: Int64;
begin
  result := false;
  while fScan < fFrames do
  begin
    f := fScan;
    inc(fScan);
    if FrameQuiet(f) then
      fRun := 0
    else
    begin
      inc(fRun);
      if fRun >= fSpeechFrames then
      begin
        // the row boundary at or before PreRoll ahead of the first of them
        first := (f - fRun + 1) * ASR_QUIET_FRAME - fPreRoll;
        if first < 0 then
          row := 0
        else
          row := first div STREAM_ROW_SAMPLES;
        if row < fLastEnd then
          row := fLastEnd;
        first := f - fRun + 1; // the first frame of the sound
        fRun := 0;
        fIdle := false;
        OpenStretch(row);
        // a pause is looked for after the sound starts, not in the pre-roll
        fPauseScan := first;
        result := true;
        exit;
      end;
    end;
  end;
end;

// the pause rule over the frames of the stretch before row aEnd: the row
// (of the stretch) nearest the middle of the first pause, -1 for none
function TNativeAsrParakeetStream.ScanPause(aEnd: PtrInt): PtrInt;
var
  limit, f, twice: Int64;
begin
  result := -1;
  limit := (fStart + aEnd) * STREAM_ROW_FRAMES;
  if limit > fFrames then
    limit := fFrames; // cannot happen: an update has heard its rows
  while fPauseScan < limit do
  begin
    f := fPauseScan;
    inc(fPauseScan);
    if not FrameQuiet(f) then
      fQuietRun := 0
    else
    begin
      inc(fQuietRun);
      if fQuietRun >= fPauseFrames then
      begin
        // twice the middle sample of the pause, then the nearest row
        // boundary (halves up)
        twice := 2 * (f - fQuietRun + 1) * ASR_QUIET_FRAME +
          Int64(fPauseFrames) * ASR_QUIET_FRAME;
        result := (twice + STREAM_ROW_SAMPLES) div (2 * STREAM_ROW_SAMPLES) -
          fStart;
        exit;
      end;
    end;
  end;
end;

// the quietest row boundary of [aFirst, aLast] of the stretch (aFirst >= 1):
// the least energy of the four frames around it, of equal ones the latest
function TNativeAsrParakeetStream.Quietest(aFirst, aLast: PtrInt): PtrInt;
var
  b, f: PtrInt;
  sum, best: double;
begin
  result := aFirst;
  best := 0;
  for b := aFirst to aLast do
  begin
    f := (fStart + b) * STREAM_ROW_FRAMES - 2 - fAudioFirst div ASR_QUIET_FRAME;
    sum := fEnergy[f] + fEnergy[f + 1] + fEnergy[f + 2] + fEnergy[f + 3];
    if (b = aFirst) or (sum <= best) then
    begin
      result := b;
      best := sum;
    end;
  end;
end;

procedure TNativeAsrParakeetStream.OpenStretch(aStart: Int64);
var
  from: Int64;
begin
  fStart := aStart;
  FreeAndNil(fMel);
  fMel := TInferMelStream.Create(fOwner.fFrontEnd);
  TParakeetGreedy.Start(fRules, fState);
  fSteps.Count := 0;
  fSteps.Tokens := nil;
  fSteps.Durations := nil;
  fSteps.Frames := nil;
  fTaken := 0;
  fIds := nil;
  fIdCount := 0;
  fText := '';
  fNextHop := fHop;
  fCommitEnd := 0;
  fPauseScan := aStart * STREAM_ROW_FRAMES;
  fQuietRun := 0;
  fCut := 0;
  fCutFinal := false;
  fCutIdle := false;
  fStop := pssOpen;
  fComplete := true;
  fRows := nil;
  fRowsEnd := -1;
  fRowsWhole := false;
  // the audio heard after the stretch start: its own frames, zeros before
  // its start as offline
  from := aStart * STREAM_ROW_SAMPLES;
  if fHeard > from then
    fMel.Feed(@fAudio[from - fAudioFirst], fHeard - from);
  if from > fCommitted then
    fCommitted := from;
  Trim; // the audio before the new stretch is not read again
end;

// the stretch ended at session row aEnd by a pause: idle from there
procedure TNativeAsrParakeetStream.GoIdle(aEnd: Int64);
begin
  FreeAndNil(fMel);
  fIdle := true;
  fStop := pssEnded;
  fLastEnd := aEnd;
  fScan := aEnd * STREAM_ROW_FRAMES;
  fRun := 0;
  fRows := nil;
  fRowsEnd := -1;
  fRowsWhole := false;
  Trim;
end;

// the window [CommitEnd - Left, aEnd) of aMel encoded into fRows; aFinal: the
// whole finished stretch from its first row, with its padding frame, as
// offline - false when the window holds no valid frame
function TNativeAsrParakeetStream.Encode(aMel: TInferMelStream; aEnd: PtrInt;
  aFinal: boolean): boolean;
var
  ws, first, frames, valid: PtrInt;
  feat: TSingleDynArray;
begin
  result := false;
  ws := fCommitEnd - fLeft;
  if (ws < 0) or aFinal then
    ws := 0;
  first := ws * STREAM_ROW_FRAMES;
  if aFinal then
  begin
    frames := aMel.Frames - first;
    valid := aMel.Valid - first;
  end
  else
  begin
    frames := aEnd * STREAM_ROW_FRAMES - first;
    valid := frames;
  end;
  if valid <= 0 then
    exit;
  InferNemoNormalize(aMel.Row(first), valid, frames,
    fOwner.fFrontEnd.Config.MelBins, feat);
  fOwner.fEncoder.Encode(pointer(feat), frames, valid, fRows);
  fRowsFirst := ws;
  fRowsCount := fOwner.fEncoder.RowCount(valid);
  fRowsEnd := aEnd;
  if aFinal then
    fRowsEnd := -1; // not the window of an update
  fRowsWhole := aFinal;
  result := true;
end;

// the text tokens of the committed steps not taken yet
procedure TNativeAsrParakeetStream.AppendIds;
var
  i: PtrInt;
  t: integer;
begin
  for i := fTaken to fSteps.Count - 1 do
  begin
    t := fSteps.Tokens[i];
    if (t >= 0) and (t < length(fRules.Text)) and fRules.Text[t] then
    begin
      if fIdCount >= length(fIds) then
        SetLength(fIds, NextGrow(fIdCount));
      fIds[fIdCount] := t;
      inc(fIdCount);
    end;
  end;
  fTaken := fSteps.Count;
end;

// the committed text of the stretch decoded anew; the part not handed out yet
// appended to aDelta (decoding more of the same tokens only appends), with
// the space between stretches before the stretch's first text
procedure TNativeAsrParakeetStream.Commit(var aDelta: RawUtf8);
var
  text, part: RawUtf8;
begin
  AppendIds;
  text := fOwner.fText.Decode(copy(fIds, 0, fIdCount));
  if length(text) <= length(fText) then
    exit;
  part := copy(text, length(fText) + 1, maxInt);
  if (fText = '') and fGaveText and not fNoSpaces then
    part := ' ' + part;
  aDelta := aDelta + part;
  fText := text;
end;

// the update at e = aEnd rows of the stretch: true when the stretch ended
function TNativeAsrParakeetStream.Update(aEnd: PtrInt;
  var aUpdate: TAsrStreamUpdate): boolean;
var
  c, floor: PtrInt;
  pause: boolean;
begin
  result := false;
  if fStop = pssWaiting then
  begin
    // the cut lay past the heard rows: it falls now
    if aEnd >= fCut then
    begin
      Cut(fCut, fCutFinal, fCutIdle, aUpdate);
      result := true;
    end
    else
    begin
      // still waiting: CommitEnd = min(NextRow, e) moves on with e
      fCommitEnd := fState.NextRow;
      if fCommitEnd > aEnd then
        fCommitEnd := aEnd;
    end;
    exit;
  end;
  if fState.NextRow < aEnd - fRight then
  begin
    // the committed search on to e - Right, pausing there
    Encode(fMel, aEnd, false);
    fSearch.SetRows(pointer(fRows), fRowsFirst, fRowsCount);
    fSearch.Resume(fState, aEnd - fRight, false, fRules, fSteps);
    Commit(aUpdate.Committed);
    if fState.Stop in [pstEnd, pstBudget, pstTokens] then
    begin
      // the stretch ends at CutFloor, once e reaches it; the next opens there
      fComplete := fState.Stop = pstEnd;
      c := ParakeetCutFloor(fState);
      fCommitEnd := fState.NextRow;
      if fCommitEnd > aEnd then
        fCommitEnd := aEnd;
      if c <= aEnd then
      begin
        Cut(c, false, false, aUpdate);
        result := true;
      end
      else
      begin
        fCut := c;
        fCutFinal := false;
        fCutIdle := false;
        fStop := pssWaiting;
      end;
      exit;
    end;
  end;
  // CommitEnd = min(NextRow, e)
  fCommitEnd := fState.NextRow;
  if fCommitEnd > aEnd then
    fCommitEnd := aEnd;
  // the pause rule, else the longest-stretch rule: a cut at CutFloor or later
  c := ScanPause(aEnd);
  pause := c >= 0;
  if pause or (aEnd >= fMaxStretch) then
  begin
    floor := ParakeetCutFloor(fState);
    if not pause then
      if floor <= aEnd - 1 then
        c := Quietest(floor, aEnd - 1)
      else
        c := floor;
    if c < floor then
      c := floor;
    if c <= aEnd then
    begin
      Cut(c, true, pause, aUpdate);
      result := true;
      exit;
    end;
    fCut := c;
    fCutFinal := true;
    fCutIdle := pause;
    fStop := pssWaiting;
  end;
  Trim;
end;

// the open stretch ends at its row aCut: aFinal - the final search over the
// frames of its own audio first, as offline; then idle (aIdle) or the next
// stretch at once
procedure TNativeAsrParakeetStream.Cut(aCut: PtrInt; aFinal, aIdle: boolean;
  var aUpdate: TAsrStreamUpdate);
var
  mel: TInferMelStream;
  endRow, n: Int64;
  revision: TAsrPiece;
begin
  endRow := fStart + aCut;
  // the frames of the stretch's own audio up to the cut: the final search
  // (aFinal) and the revision
  mel := TInferMelStream.Create(fOwner.fFrontEnd);
  try
    n := endRow * STREAM_ROW_SAMPLES;
    if n > fHeard then
      n := fHeard; // cannot happen: the cut is at most e
    n := n - fStart * STREAM_ROW_SAMPLES;
    if n > 0 then
    begin
      mel.Feed(@fAudio[fStart * STREAM_ROW_SAMPLES - fAudioFirst], n);
      mel.Finish;
      if aFinal then
        FinalSearch(mel, aUpdate);
    end;
    Revise(mel, revision);
  finally
    mel.Free;
  end;
  EndStretch(endRow * STREAM_ROW_SAMPLES, aUpdate);
  Revised(revision, aUpdate);
  if aIdle then
    GoIdle(endRow)
  else
    OpenStretch(endRow);
end;

// the tentative text after the update at fNextHop - fHop: a copy of the
// search on to e, on the window of that update
procedure TNativeAsrParakeetStream.Tentative(var aUpdate: TAsrStreamUpdate);
var
  e: PtrInt;
  state: TParakeetState;
  steps: TParakeetSteps;
  ids: TIntegerDynArray;
  i, n: PtrInt;
  t: integer;
  text: RawUtf8;
begin
  aUpdate.Tentative := '';
  e := fNextHop - fHop;
  if (fStop <> pssOpen) or (fState.NextRow >= e) then
    exit;
  if (fRowsEnd <> e) and not Encode(fMel, e, false) then
    exit;
  state := fState;
  steps.Count := 0;
  steps.Tokens := nil; // arrays of its own: a copy of fSteps shares them
  steps.Durations := nil;
  steps.Frames := nil;
  fSearch.SetRows(pointer(fRows), fRowsFirst, fRowsCount);
  fSearch.Resume(state, e, false, fRules, steps);
  ids := copy(fIds, 0, fIdCount);
  n := fIdCount;
  for i := 0 to steps.Count - 1 do
  begin
    t := steps.Tokens[i];
    if (t >= 0) and (t < length(fRules.Text)) and fRules.Text[t] then
    begin
      if n >= length(ids) then
        SetLength(ids, NextGrow(n));
      ids[n] := t;
      inc(n);
    end;
  end;
  if n = fIdCount then
    exit;
  text := fOwner.fText.Decode(copy(ids, 0, n));
  if length(text) <= length(fText) then
    exit;
  aUpdate.Tentative := copy(text, length(fText) + 1, maxInt);
  if (fText = '') and fGaveText and not fNoSpaces then
    aUpdate.Tentative := ' ' + aUpdate.Tentative;
end;

// the open stretch ends before aEndSample (at most the audio heard)
procedure TNativeAsrParakeetStream.EndStretch(aEndSample: Int64;
  var aUpdate: TAsrStreamUpdate);
begin
  if aEndSample > fHeard then
    aEndSample := fHeard;
  aUpdate.StretchId := fStretchId;
  aUpdate.Stretch.StartSeconds := fStart * STREAM_ROW_SAMPLES / ASR_RATE;
  aUpdate.Stretch.EndSeconds := aEndSample / ASR_RATE;
  aUpdate.Stretch.Text := fText;
  aUpdate.Stretch.Language := fLanguage;
  aUpdate.Stretch.Tokens := fIdCount;
  aUpdate.Stretch.Complete := fComplete;
  if fText <> '' then
    fGaveText := true;
  inc(fStretchId);
  fStop := pssEnded;
  if aEndSample > fCommitted then
    fCommitted := aEndSample;
end;

// the final search over the rest of the open stretch on aMel (finished: the
// frames of the stretch's audio as offline), with the bound of an offline
// pass over its frames - nothing when the stretch's search already ended
procedure TNativeAsrParakeetStream.FinalSearch(aMel: TInferMelStream;
  var aUpdate: TAsrStreamUpdate);
var
  rules: TParakeetRules;
  stop: PtrInt;
begin
  if (aMel.Valid <= 0) or not (fState.Stop in [pstNone, pstPaused]) or
     not Encode(aMel, 0, true) then
    exit;
  rules := fRules;
  rules.RowBudget := 0;
  rules.MaxLength := fOwner.fDecoder.Config.MaxSymbols *
    fOwner.fEncoder.RowCount(aMel.Frames);
  stop := fOwner.fEncoder.RowCount(aMel.Valid);
  fSearch.SetRows(pointer(fRows), fRowsFirst, fRowsCount);
  fSearch.Resume(fState, stop, true, rules, fSteps);
  Commit(aUpdate.Committed);
  // as offline: the length bound or the token limit before the end
  if fState.Stop in [pstBudget, pstTokens] then
    fComplete := false;
end;

// the end of the audio: the open stretch (a waiting cut included) ends at
// the end of the audio, after the final search over the rest of it
procedure TNativeAsrParakeetStream.Final(var aUpdate: TAsrStreamUpdate);
var
  mel: TInferMelStream;
  from: Int64;
  revision: TAsrPiece;
begin
  if fIdle or (fMel.Received = 0) then
    exit; // no stretch, or no audio in it: no stretch end
  // the frames of the stretch's audio anew: fMel dropped the frames before
  // its window
  from := fStart * STREAM_ROW_SAMPLES;
  mel := TInferMelStream.Create(fOwner.fFrontEnd);
  try
    mel.Feed(@fAudio[from - fAudioFirst], fHeard - from);
    mel.Finish;
    FinalSearch(mel, aUpdate);
    Revise(mel, revision);
  finally
    mel.Free;
  end;
  EndStretch(fHeard, aUpdate);
  Revised(revision, aUpdate);
end;

// the revision of the ending stretch: the text of TNativeAsrParakeet.Piece
// on the frames of aMel (finished: the stretch's own audio up to its end) -
// the rows of the whole stretch (those of the final search when it encoded
// them), decoded from the first row as offline; Language and the times are
// set by Revised
procedure TNativeAsrParakeetStream.Revise(aMel: TInferMelStream;
  out aPiece: TAsrPiece);
var
  steps: TParakeetSteps;
  ids: TIntegerDynArray;
  nrows: PtrInt;
begin
  aPiece.Text := '';
  aPiece.Tokens := 0;
  aPiece.Complete := true;
  if aMel.Valid < 1 then
    exit; // less than one frame: no text, as offline
  if not fRowsWhole and not Encode(aMel, 0, true) then
    exit;
  nrows := length(fRows) div fOwner.fDecoder.Config.DecoderHidden;
  fOwner.fDecoder.Decode(pointer(fRows), nrows, aMel.Frames, steps);
  aPiece.Complete := fOwner.fText.TextIds(steps, nrows,
    fOwner.fDecoder.Config.Eos, fRules.MaxNewTokens, ids);
  aPiece.Tokens := length(ids);
  aPiece.Text := fOwner.fText.Decode(ids);
end;

// aPiece kept as the revision of the stretch aUpdate ended (EndStretch done)
procedure TNativeAsrParakeetStream.Revised(const aPiece: TAsrPiece;
  const aUpdate: TAsrStreamUpdate);
begin
  fRevision := aPiece;
  fRevision.StartSeconds := aUpdate.Stretch.StartSeconds;
  fRevision.EndSeconds := aUpdate.Stretch.EndSeconds;
  fRevision.Language := aUpdate.Stretch.Language;
  fRevisionId := aUpdate.StretchId;
  fRevisionDue := true;
end;

// the audio, the frames and the features no later step reads released
procedure TNativeAsrParakeetStream.Trim;
var
  ws: PtrInt;
  keep: Int64;
  drop, frames: PtrInt;
begin
  if fIdle then
  begin
    // the audio a stretch could still start in: PreRoll and a row before
    // the frames that are not quiet in a row so far
    keep := (fScan - fRun) * ASR_QUIET_FRAME - fPreRoll - STREAM_ROW_SAMPLES;
    if keep < fLastEnd * STREAM_ROW_SAMPLES then
      keep := fLastEnd * STREAM_ROW_SAMPLES;
  end
  else
  begin
    ws := fCommitEnd - fLeft;
    if ws < 0 then
      ws := 0;
    fMel.Drop(ws * STREAM_ROW_FRAMES);
    // the whole stretch: a cut runs its final search over its own audio
    keep := fStart * STREAM_ROW_SAMPLES;
  end;
  keep := (keep div ASR_QUIET_FRAME) * ASR_QUIET_FRAME; // whole frames
  drop := keep - fAudioFirst;
  if drop < ASR_RATE then
    exit; // move once a second's worth can go
  if fHeard > keep then
    MoveFast(fAudio[drop], fAudio[0], (fHeard - keep) * SizeOf(single));
  frames := fFrames - keep div ASR_QUIET_FRAME;
  if frames > 0 then
  begin
    MoveFast(fEnergy[drop div ASR_QUIET_FRAME], fEnergy[0],
      frames * SizeOf(double));
    MoveFast(fQuietFrame[drop div ASR_QUIET_FRAME], fQuietFrame[0],
      frames * SizeOf(boolean));
  end;
  fAudioFirst := keep;
end;

procedure TNativeAsrParakeetStream.Positions(var aUpdate: TAsrStreamUpdate);
var
  fed, v: Int64;
begin
  // idle: the frames judged by the idle rule; an open stretch (or its cut
  // waiting): CommitEnd - never back
  v := fCommitted;
  if fIdle then
    v := fScan * ASR_QUIET_FRAME
  else if fStop <> pssEnded then
    v := (fStart + fCommitEnd) * STREAM_ROW_SAMPLES;
  if v > fHeard then
    v := fHeard;
  if v > fCommitted then
    fCommitted := v;
  fLock.Lock;
  try
    fCommittedSample := fCommitted; // what Feed counts its backlog from
    fed := fFed;
  finally
    fLock.UnLock;
  end;
  aUpdate.AudioSeconds := fHeard / ASR_RATE;
  aUpdate.CommittedSeconds := fCommitted / ASR_RATE;
  aUpdate.BacklogSeconds := fed / fRate - fCommitted / ASR_RATE;
  if aUpdate.BacklogSeconds < 0 then
    aUpdate.BacklogSeconds := 0;
end;

function TNativeAsrParakeetStream.Process(out aUpdate: TAsrStreamUpdate): TAsrStreamEvent;
var
  updates: PtrInt;
  finishing: boolean;
begin
  Finalize(aUpdate);
  FillCharFast(aUpdate, SizeOf(aUpdate), 0);
  result := aseNone;
  if fBroken then
    EAsrError.RaiseUtf8('%.Process: the stream is broken', [self]);
  if fFinishedOut then
    exit;
  try
    TakeInput;
    if fRevisionDue then
    begin
      // the revision of the last stretch end, before anything else
      fRevisionDue := false;
      aUpdate.StretchId := fRevisionId;
      aUpdate.Stretch := fRevision;
      Positions(aUpdate);
      aUpdate.Event := aseRevision;
      result := aseRevision;
      exit;
    end;
    updates := 0;
    fOwner.fLock.Lock;
    try
      // in audio order: the idle rule over the frames judged, then every
      // update due of the stretch it opens, up to a stretch end
      repeat
        if fIdle then
        begin
          if not ScanIdle then
          begin
            Trim; // a long silence keeps only the audio a stretch can start in
            break;
          end;
        end
        else if (fStop <> pssEnded) and not fMel.Finished and
                (fMel.Frames >= fNextHop * STREAM_ROW_FRAMES) then
        begin
          inc(fNextHop, fHop);
          inc(updates);
          if Update(fNextHop - fHop, aUpdate) then
          begin
            result := aseStretchEnd;
            break;
          end;
        end
        else
          break;
      until false;
      if result = aseNone then
        if updates > 0 then
        begin
          aUpdate.StretchId := fStretchId;
          Tentative(aUpdate);
          result := aseUpdate;
        end
        else
        begin
          fLock.Lock;
          try
            finishing := fFinishing and (fPendingCount = 0);
          finally
            fLock.UnLock;
          end;
          if finishing and fResampled then
            if not fFinalDone then
            begin
              fFinalDone := true;
              Final(aUpdate);
              if fStop = pssEnded then
                if not fIdle then
                  result := aseStretchEnd;
            end;
          if (result = aseNone) and fFinalDone then
          begin
            fFinishedOut := true;
            aUpdate.StretchId := fStretchId;
            result := aseFinished;
          end;
        end;
    finally
      fOwner.fLock.UnLock;
    end;
    Positions(aUpdate);
  except
    fLock.Lock;
    fBroken := true;
    fLock.UnLock;
    raise;
  end;
  aUpdate.Event := result;
end;


end.
