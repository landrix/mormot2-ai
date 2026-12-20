/// tests for the native speech recognition (docs/native-asr.md)
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - against tests/data/infer-ref/asr-qwen3 (transformers 5.19.0, CPU float32):
// the front end on the German clips of tests/data/asr, and slices A2 to A5 with
// Qwen3-ASR-0.6B: decoder, encoder, WAV to text, the transcriber on the CPU, the
// GPU and in Q8_0; TTestInferAsr17 runs the same checks for Qwen3-ASR-1.7B
// against tests/data/infer-ref/asr-qwen3-1.7b (slice A6)
// - the model tests need vendor/models/Qwen3-ASR-0.6B-hf (or -1.7B-hf; the files
// of the revision in the manifest) and a 64-bit process; they say SKIP otherwise,
// LAI_REQUIRE_MODEL=1 makes a missing model a failure (a 32-bit process skips
// always: the weights do not fit, as with the Qwen3-TTS stacks)
unit test.infer.asr;

interface

{$I mormot.defines.inc}

uses
  sysutils,
  mormot.core.base,
  mormot.core.os,
  mormot.core.unicode,
  mormot.core.text,
  mormot.core.variants,
  mormot.core.perf,
  mormot.core.test,
  mormot.crypt.secure,
  mormot.ai.infer.tensor,
  mormot.ai.infer.backend,
  mormot.ai.infer.backend.cpu,
  mormot.ai.infer.backend.vulkan,
  mormot.ai.infer.backend.cuda,
  mormot.ai.infer.vulkan,
  mormot.ai.infer.cuda,
  mormot.ai.infer.decoder,
  mormot.ai.infer.model.qwen3,
  mormot.ai.infer.model.qwen3.vulkan,
  mormot.ai.infer.model.qwen3.cuda,
  mormot.ai.infer.model.qwen3asr,
  mormot.ai.infer.sampler,
  mormot.ai.infer.audio,
  mormot.ai.infer.tokenizer,
  mormot.ai.infer.tokenizer.bpe,
  mormot.ai.infer.asr.qwen3,
  mormot.ai.asr,
  mormot.ai.asr.native,
  test.infer.ref,
  test.infer.bpe,
  test.infer.qwen3;

type
  /// the speech recognition against its references
  TTestInferAsr = class(TTestInferDecoder)
  protected
    fRef: TInferRefSet;
    fFilesChecked, fFilesMatch: boolean;
    fShapes: TIntegerDynArray; // rows, cols of every kept state
    // the shape every state of Encode must have: rows, hidden, projector
    fExpectRows, fExpectHidden, fExpectOut: PtrInt;
    /// the reference set of this suite: asr-qwen3
    function RefName: RawUtf8; virtual;
    /// the folder of the checkpoint under vendor/models: Qwen3-ASR-0.6B-hf
    function ModelName: RawUtf8; virtual;
    /// a word the model writes wrongly on the long clip, forced German, and
    // the same word after the context of Qwen3AsrTranscribe: 'Kupferrohre mit'
    // and 'Kupferrohr mit' for 0.6B
    procedure ContextFix(out aWithout, aWith: RawUtf8); virtual;
    /// a value of the model configuration the manifest keeps, e.g.
    // ConfigValue('encoder', 'hidden'); -1 when it is missing
    function ConfigValue(const aPart, aName: RawUtf8): PtrInt;
    /// load the reference set once; false (and a failure) when it is missing
    function Ready: boolean;
    /// the folder of the German clips, with a trailing delimiter
    function ClipFolder: TFileName;
    /// the folder of the checkpoint with the files of the reference, '' (a
    // SKIP line, or a failure under LAI_REQUIRE_MODEL=1) when absent
    function ModelFolder(const aWhat: RawUtf8): TFileName;
    /// the decoder of the checkpoint in aFolder
    function NewDecoder(const aFolder: TFileName): TQwen3Model;
    /// true when the reference tensor aName is [aRows, aCols]
    function ShapeIs(const aName: RawUtf8; aRows, aCols: PtrInt): boolean;
    /// TOnQwen3AsrState: KeepState plus the shape of the state; a state of
    // an unexpected shape is recorded without its values
    procedure KeepShaped(const aName: RawUtf8; aValues: PSingleArray;
      aRows, aCols: PtrInt);
    /// the shape of the kept state aName; false when not kept
    function StateShape(const aName: RawUtf8; out aRows, aCols: PtrInt): boolean;
    /// case aCase of the reference with aRows audio rows ([aCount, hidden])
    // in place of its <|audio_pad|> ids: the greedy tokens must be the
    // reference's; with aLogits also the first logits within aAtol
    // - returns true when the first logits were compared
    function CheckCase(aModel: TQwen3Model; aCase: PDocVariantData;
      aRows: PSingleArray; aCount: PtrInt; const aLabel: RawUtf8;
      aLogits: boolean; aAtol: double): boolean;
    /// every case of the reference through aAsr: the processor's parsed text
    // and the greedy tokens without the stop token
    procedure CheckCases(aAsr: TNativeAsrQwen3; const aWhere: RawUtf8);
  public
    destructor Destroy; override;
  published
    /// our Whisper-style front end on the speech clips against the
    // processor's features
    procedure Qwen3AsrFeatures;
    /// slice A2: the decoder of Qwen3-ASR-0.6B fed with the reference's
    // prompt and projector rows - the logits of the first token and the
    // greedy tokens of every case
    procedure Qwen3AsrDecoder;
    /// slice A3: the audio encoder on the reference's features, stage by
    // stage, and its attention windows (a change confined to the second
    // window leaves the first alone)
    procedure Qwen3AsrEncoder;
    /// slice A3: WAV -> front end -> encoder -> decoder, the greedy tokens of
    // the reference on both clips
    procedure Qwen3AsrEndToEnd;
    /// slice A4: IAsrTranscriber (TNativeAsrQwen3) on the WAV files: the text
    // the processor parsed, and the long clip in pieces
    procedure Qwen3AsrTranscribe;
    /// slice A5: the decoder on a GPU (Vulkan and CUDA where present) gives
    // the same texts; devices replaced and refused
    procedure Qwen3AsrTranscribeDevice;
    /// slice A5: the decoder's matrices in Q8_0 on the CPU - the texts within
    // one word of the processor's
    procedure Qwen3AsrTranscribeQ8;
  end;

  /// slice A6: every check of TTestInferAsr for Qwen3-ASR-1.7B, against
  // tests/data/infer-ref/asr-qwen3-1.7b and vendor/models/Qwen3-ASR-1.7B-hf
  TTestInferAsr17 = class(TTestInferAsr)
  protected
    function RefName: RawUtf8; override;
    function ModelName: RawUtf8; override;
    procedure ContextFix(out aWithout, aWith: RawUtf8); override;
  end;

  /// the engine-independent rules of mormot.ai.asr (our own: no reference)
  TTestAsrApi = class(TSynTestCase)
  published
    /// AsrSplit: pieces no longer than the maximum, cut in quiet parts
    procedure Split;
    /// AsrJoin and AsrNoSpaces
    procedure Join;
    /// TAsrQuiet against the rule computed anew for every frame
    procedure Quiet;
  end;

  /// the text side of Qwen3-ASR against asr-qwen3-text (and the prompts and
  // outputs of asr-qwen3): needs only the tokenizer files of the checkpoint
  TTestInferAsrText = class(TSynTestCase)
  protected
    fRef, fAsr: TInferRefSet;
    fText: TQwen3AsrText;
    fTokenizer: TInferTokenizer;
    fTried: boolean;
    /// load asr-qwen3-text and asr-qwen3; false (and a failure) when missing
    function Ready: boolean;
    /// the text side over the tokenizer of the checkpoint, nil (a SKIP line,
    // or a failure under LAI_REQUIRE_MODEL=1) without its files
    function AsrText(const aWhat: RawUtf8): TQwen3AsrText;
    /// the UTF-8 bytes of a u8 tensor of aRef
    function Utf8Of(aRef: TInferRefSet; const aName: RawUtf8): RawUtf8;
  public
    destructor Destroy; override;
  published
    /// the language argument: our table is the processor's, and every input
    // resolves (or is refused) as there
    procedure Qwen3AsrLanguages;
    /// the repetition fix on its own
    procedure Qwen3AsrRepetitions;
    /// parse_output on raw outputs: language and transcription
    procedure Qwen3AsrParseOutput;
    /// the prompt ids from our tokenizer (contexts, languages, audio lengths,
    // and the prompts of asr-qwen3), the decoding of ids, and the real
    // outputs of asr-qwen3 decoded and parsed as the processor did
    procedure Qwen3AsrPromptAndDecode;
  end;

/// the word errors of aGot against aWant (substitutions, insertions,
// deletions), the words compared with ASCII letters in lower case and without
// . , ! ? : ;
function WordErrors(const aGot, aWant: RawUtf8): PtrInt;

/// a quiet NaN of double
function NanDouble: double;


implementation

const
  ASR_MODEL = 'Qwen3-ASR-0.6B-hf';
  ASR_EMBED = 'model.language_model.embed_tokens.weight';


{ TTestInferAsr }

destructor TTestInferAsr.Destroy;
begin
  fRef.Free;
  inherited Destroy;
end;

function TTestInferAsr.RefName: RawUtf8;
begin
  result := 'asr-qwen3';
end;

function TTestInferAsr.ModelName: RawUtf8;
begin
  result := ASR_MODEL;
end;

procedure TTestInferAsr.ContextFix(out aWithout, aWith: RawUtf8);
begin
  aWithout := 'Kupferrohre mit';
  aWith := 'Kupferrohr mit';
end;

function TTestInferAsr.ConfigValue(const aPart, aName: RawUtf8): PtrInt;
var
  part: PDocVariantData;
  v: integer;
begin
  result := -1;
  if (fRef <> nil) and
     fRef.Manifest^.O['config']^.GetAsDocVariant(aPart, part) and
     part^.GetAsInteger(aName, v) then
    result := v;
end;

function TTestInferAsr.Ready: boolean;
var
  dir: TFileName;
begin
  if fRef = nil then
  begin
    dir := FindInferRefDir(RefName);
    if dir <> '' then
      fRef := TInferRefSet.CreateFromFolder(dir);
  end;
  result := fRef <> nil;
  CheckUtf8(result, 'tests/data/infer-ref/% found', [RefName]);
end;

function TTestInferAsr.ClipFolder: TFileName;
begin
  // tests/data/infer-ref/asr-qwen3/ -> tests/data/asr/
  result := ExtractFilePath(ExcludeTrailingPathDelimiter(ExtractFilePath(
    ExcludeTrailingPathDelimiter(FindInferRefDir(RefName))))) +
    'asr' + PathDelim;
end;

procedure TTestInferAsr.Qwen3AsrFeatures;
var
  cfg: TInferMelConfig;
  fe: TInferMelFrontEnd;
  clips, cases: PDocVariantData;
  f, k: PtrInt;
  found: boolean;
  name, file_, want: RawUtf8;
  samples, feat: TSingleDynArray;
  rate, channels: integer;
  frames, valid, n: PtrInt;
  cmp: TInferCompare;
begin
  if not Ready then
    exit;
  InferMelConfigQwen3Asr(cfg);
  fe := TInferMelFrontEnd.Create(cfg);
  try
    clips := fRef.Manifest^.O['clips'];
    Check(clips^.Count = 2, 'clips');
    for f := 0 to clips^.Count - 1 do
    begin
      file_ := clips^.Names[f];
      want := VariantToUtf8(clips^.Values[f]);
      // the very file of the reference
      if not CheckUtf8(IdemPropNameU(HashFileSha256(ClipFolder + Utf8ToString(file_)),
         want), '% is the clip of the reference', [file_]) then
        continue;
      InferWavLoad(ClipFolder + Utf8ToString(file_), samples, rate, channels);
      CheckUtf8((rate = 16000) and (channels = 1), '% at % Hz, % channel(s)',
        [file_, rate, channels]);
      fe.Compute(pointer(samples), length(samples), feat, frames, valid);
      name := copy(file_, 1, length(file_) - 4); // without .wav
      // the valid and the padded frame counts of the processor
      cases := fRef.Manifest^.A['cases'];
      found := false;
      for k := 0 to cases^.Count - 1 do
        if _Safe(cases^.Values[k])^.U['name'] = name + '/de' then
        begin
          found := true;
          CheckUtf8((valid = _Safe(cases^.Values[k])^.I['valid_frames']) and
            (frames = _Safe(cases^.Values[k])^.I['frames']),
            '% frames: % valid of %', [name, valid, frames]);
        end;
      CheckUtf8(found, '% in the cases', [name]);
      fRef.F32(name + '/features', n);
      CheckUtf8(n = length(feat), '% features: % <> %', [name, length(feat), n]);
      if n <> length(feat) then
        continue;
      cmp := InferCompare(pointer(feat), fRef.F32(name + '/features', n), n, 1e-4, 1e-4);
      CheckUtf8(InferCompareOk(cmp), '% features: %', [name, InferCompareText(cmp)]);
      AddConsole(FormatString('Qwen3-ASR features of %: %', [name,
        InferCompareText(cmp)]));
    end;
  finally
    fe.Free;
  end;
end;

function TTestInferAsr.ModelFolder(const aWhat: RawUtf8): TFileName;
var
  why: RawUtf8;
begin
  result := '';
  {$ifdef CPU32}
  AddConsole(FormatString('SKIP %: the widened weights need a 64-bit process',
    [aWhat]));
  exit;
  {$endif CPU32}
  if not Ready then
    exit;
  result := FindVendorModel(Utf8ToString(ModelName) + PathDelim +
    'model.safetensors');
  if result = '' then
  begin
    CheckUtf8(GetEnvironmentVariable('LAI_REQUIRE_MODEL') <> '1',
      'LAI_REQUIRE_MODEL=1 but no vendor/models/%', [ModelName]);
    AddConsole(FormatString('SKIP %: no vendor/models/% (Hugging Face Qwen/%, ' +
      'revision in tests/data/infer-ref/%)', [aWhat, ModelName, ModelName,
      RefName]));
    exit;
  end;
  result := ExtractFilePath(result);
  // the files of the reference, by hash - once per run
  if not fFilesChecked then
  begin
    fFilesChecked := true;
    fFilesMatch := TtsFilesMatch(result, fRef, why);
    CheckUtf8(fFilesMatch, 'the model of the reference: %', [why]);
  end;
  if not fFilesMatch then
    result := '';
end;

function TTestInferAsr.NewDecoder(const aFolder: TFileName): TQwen3Model;
begin
  // plain Qwen3 under model.language_model., the head tied to the embedding
  result := TQwen3Model.CreateStack(aFolder, fFast, 'text_config',
    'model.language_model.', ASR_EMBED, ASR_EMBED);
end;

function TTestInferAsr.CheckCase(aModel: TQwen3Model; aCase: PDocVariantData;
  aRows: PSingleArray; aCount: PtrInt; const aLabel: RawUtf8; aLogits: boolean;
  aAtol: double): boolean;
var
  ctx: TDecoderContext;
  key: RawUtf8;
  ids, greedy: PIntegerArray;
  want: PSingleArray;
  nIds, nGreedy, nWant, h, vocab, r, step, first: PtrInt;
  embeds, logits: TSingleDynArray;
  got: TIntegerDynArray;
  tok, audioId, stop1, stop2: integer;
  cmp: TInferCompare;
begin
  result := false;
  key := aCase^.U['name'];
  h := aModel.Config.Hidden;
  vocab := aModel.Config.VocabSize;
  audioId := fRef.Manifest^.O['special_ids']^.I['<|audio_pad|>'];
  stop1 := fRef.Manifest^.O['special_ids']^.I['<|im_end|>'];
  stop2 := fRef.Manifest^.O['special_ids']^.I['<|endoftext|>'];
  ids := fRef.I32(key + '/prompt_ids', nIds);
  // the prompt as rows: the embedding of every id, the audio rows in place of
  // the <|audio_pad|> ids, in order
  SetLength(embeds, nIds * h);
  r := 0;
  for step := 0 to nIds - 1 do
    if ids^[step] = audioId then
    begin
      if r < aCount then
        MoveFast(aRows^[r * h], embeds[step * h], h * SizeOf(single));
      inc(r);
    end
    else
      aModel.Embed(@ids^[step], 1, @embeds[step * h]);
  if not CheckUtf8(r = aCount, '% %: % audio pads for % rows', [aLabel, key, r,
     aCount]) then
    exit;
  SetLength(logits, vocab);
  ctx := aModel.NewContext;
  try
    aModel.ForwardEmbeds(ctx, pointer(embeds), nIds, pointer(logits));
    if aLogits and (fRef.IndexOf(key + '/logits_first') >= 0) then
    begin
      want := fRef.F32(key + '/logits_first', nWant);
      if CheckUtf8(nWant = vocab, '% % first logits: % of %', [aLabel, key,
         nWant, vocab]) then
      begin
        cmp := InferCompare(pointer(logits), want, vocab, aAtol, 0);
        CheckUtf8(InferCompareOk(cmp), '% % first logits: %',
          [aLabel, key, InferCompareText(cmp)]);
        AddConsole(FormatString('% % first logits: %', [aLabel, key,
          InferCompareText(cmp)]));
        result := true;
      end;
    end;
    CheckUtf8(InferArgMax(pointer(logits), vocab) = aCase^.I['first_argmax'],
      '% % first token', [aLabel, key]);
    // greedy up to and including the stop token, as generate gives it
    greedy := fRef.I32(key + '/greedy', nGreedy);
    got := nil;
    first := -1;
    for step := 0 to nGreedy + 4 do
    begin
      tok := InferArgMax(pointer(logits), vocab);
      SetLength(got, length(got) + 1);
      got[high(got)] := tok;
      if (first < 0) and ((step >= nGreedy) or (greedy^[step] <> tok)) then
        first := step;
      if (tok = stop1) or (tok = stop2) then
        break;
      aModel.Forward(ctx, @tok, 1, pointer(logits));
    end;
    if CheckUtf8((first < 0) and (length(got) = nGreedy),
       '% % greedy: % tokens of %, first difference at %', [aLabel, key,
       length(got), nGreedy, first]) then
      AddConsole(FormatString('% % greedy: % tokens as the reference',
        [aLabel, key, length(got)]));
  finally
    ctx.Free;
  end;
end;

procedure TTestInferAsr.Qwen3AsrDecoder;
var
  dir: TFileName;
  model: TQwen3Model;
  cases, c: PDocVariantData;
  key, clip, seen: RawUtf8;
  rows: PSingleArray;
  i, nRows, h, compared: PtrInt;
begin
  dir := ModelFolder('Qwen3-ASR decoder');
  if dir = '' then
    exit;
  model := NewDecoder(dir);
  try
    h := model.Config.Hidden;
    CheckUtf8((h = ConfigValue('decoder', 'hidden')) and
      (model.Config.VocabSize = ConfigValue('decoder', 'vocab')) and
      (model.Config.Layers = ConfigValue('decoder', 'layers')),
      'config: hidden %, vocab %, layers %',
      [h, model.Config.VocabSize, model.Config.Layers]);
    cases := fRef.Manifest^.A['cases'];
    Check(cases^.Count = 4, 'cases');
    // the short clip keeps the logits of both modes, by name
    Check((fRef.IndexOf('de_short/de/logits_first') >= 0) and
      (fRef.IndexOf('de_short/auto/logits_first') >= 0), 'short clip logits');
    compared := 0;
    seen := ',';
    for i := 0 to cases^.Count - 1 do
    begin
      c := _Safe(cases^.Values[i]);
      key := c^.U['name'];
      clip := copy(key, 1, PosEx('/', key) - 1);
      rows := fRef.F32(clip + '/projector', nRows);
      if CheckUtf8((nRows = c^.I['audio_tokens'] * h) and (nRows > 0),
         '% projector rows', [key]) then
        // measured 2026-12-07 on the short clip: 7.0e-5 (forced German),
        // 1.7e-4 (auto); 1.7B (2026-12-16): 6.2e-5 and 1.4e-4
        if CheckCase(model, c, rows, nRows div h, 'Qwen3-ASR', true, 1e-3) then
        begin
          inc(compared);
          seen := seen + key + ',';
        end;
    end;
    // the short clip keeps the logits of both modes: each compared once
    CheckUtf8((compared = 2) and (PosEx(',de_short/de,', seen) > 0) and
      (PosEx(',de_short/auto,', seen) > 0), 'first logits compared in: %', [seen]);
  finally
    model.Free;
  end;
end;

procedure TTestInferAsr.KeepShaped(const aName: RawUtf8; aValues: PSingleArray;
  aRows, aCols: PtrInt);
var
  n: PtrInt;
begin
  if (aRows = fExpectRows) and (((aName <> 'projector') and
     (aCols = fExpectHidden)) or ((aName = 'projector') and (aCols = fExpectOut))) then
    KeepState(aName, aValues, aRows, aCols)
  else
  begin
    n := length(fNames);
    SetLength(fNames, n + 1);
    SetLength(fStates, n + 1);
    fNames[n] := aName;
  end;
  n := length(fShapes);
  SetLength(fShapes, n + 2);
  fShapes[n] := aRows;
  fShapes[n + 1] := aCols;
end;

function TTestInferAsr.ShapeIs(const aName: RawUtf8; aRows, aCols: PtrInt): boolean;
var
  t: PInferRefTensor;
begin
  t := fRef.Tensor(aName);
  result := (t <> nil) and (length(t^.Shape) = 2) and (t^.Shape[0] = aRows) and
    (t^.Shape[1] = aCols);
end;

function TTestInferAsr.StateShape(const aName: RawUtf8;
  out aRows, aCols: PtrInt): boolean;
var
  i: PtrInt;
begin
  result := false;
  aRows := -1;
  aCols := -1;
  for i := 0 to high(fNames) do
    if (fNames[i] = aName) and (2 * i + 1 < length(fShapes)) then
    begin
      aRows := fShapes[2 * i];
      aCols := fShapes[2 * i + 1];
      result := true;
      exit;
    end;
end;

procedure TTestInferAsr.Qwen3AsrEncoder;
var
  dir: TFileName;
  enc: TQwen3AsrEncoder;
  cases, c: PDocVariantData;
  name, stage: RawUtf8;
  feats: PSingleArray;
  i, s, n, fr, frames, valid, half, compared, windowRuns, sr, sc, tokens,
    cols: PtrInt;
  required: boolean;
  rows, again, changed, samples, feat: TSingleDynArray;
  cmp: TInferCompare;
  edges, e: PDocVariantData;
  fe: TInferMelFrontEnd;
  cfg: TInferMelConfig;
  rate, channels: integer;
  dumped: PDocVariantData;
  stages: array[0..5] of RawUtf8;
begin
  dir := ModelFolder('Qwen3-ASR encoder');
  if dir = '' then
    exit;
  enc := TQwen3AsrEncoder.Create(dir, fFast);
  try
    CheckUtf8((enc.Config.Hidden = ConfigValue('encoder', 'hidden')) and
      (enc.Config.Layers = ConfigValue('encoder', 'layers')) and
      (enc.Config.Heads = ConfigValue('encoder', 'heads')) and
      (enc.Config.ChunkSteps = 13) and (enc.Config.WindowChunks = 8) and
      (enc.Config.ConvFreq = 16) and
      (enc.Config.OutputDim = ConfigValue('encoder', 'output_dim')),
      'encoder config: hidden %, layers %', [enc.Config.Hidden, enc.Config.Layers]);
    // the stages the reference keeps: the rows entering layer 0, three layers
    // (named as Encode names them), ln_post and the projector
    dumped := fRef.Manifest^.A['dump_layers'];
    if not CheckUtf8(dumped^.Count = 3, 'dump_layers: %', [dumped^.Count]) then
      exit;
    stages[0] := 'embed';
    for i := 0 to 2 do
    begin
      n := VariantToIntegerDef(dumped^.Values[i], -1);
      // first, middle and last layer, as the generator picks them
      case i of
        0:
          fr := 0;
        1:
          fr := enc.Config.Layers div 2 - 1;
      else
        fr := enc.Config.Layers - 1;
      end;
      CheckUtf8(n = fr, 'dump_layers[%] = %, % expected', [i, n, fr]);
      if n < 10 then
        stages[i + 1] := FormatUtf8('layer0%', [n])
      else
        stages[i + 1] := FormatUtf8('layer%', [n]);
    end;
    stages[4] := 'ln_post';
    stages[5] := 'projector';
    windowRuns := 0;
    cases := fRef.Manifest^.A['cases'];
    for i := 0 to cases^.Count - 1 do
    begin
      c := _Safe(cases^.Values[i]);
      name := c^.U['name'];
      if PosEx('/de', name) = 0 then
        continue; // the audio rows do not depend on the mode
      name := copy(name, 1, PosEx('/', name) - 1);
      feats := fRef.F32(name + '/features', n);
      frames := c^.I['frames'];
      valid := c^.I['valid_frames'];
      tokens := c^.I['audio_tokens'];
      // the shapes first: everything below indexes by them
      if not CheckUtf8(ShapeIs(name + '/features', enc.Config.MelBins, frames) and
         (n = enc.Config.MelBins * frames) and (valid > 0) and
         (valid <= frames) and (enc.TokenCount(valid) = tokens), '% features: ' +
         '% values, % valid of % frames, % tokens', [name, n, valid, frames,
         tokens]) then
        continue;
      fNames := nil;
      fStates := nil;
      fShapes := nil;
      fExpectRows := tokens;
      fExpectHidden := enc.Config.Hidden;
      fExpectOut := enc.Config.OutputDim;
      enc.Encode(feats, frames, valid, rows, KeepShaped);
      if not CheckUtf8(length(rows) = tokens * enc.Config.OutputDim,
         '% rows: %', [name, length(rows)]) then
        continue;
      compared := 0;
      for s := 0 to high(stages) do
      begin
        if s = 0 then
          stage := name + '/encoder/embed'
        else if s = high(stages) then
          stage := name + '/projector'
        else
          stage := name + '/encoder/' + stages[s];
        // the short clip keeps every stage, the long one embed, ln_post and
        // the projector
        required := (name = 'de_short') or (s = 0) or (s >= high(stages) - 1);
        if fRef.IndexOf(stage) < 0 then
        begin
          CheckUtf8(not required, '% missing', [stage]);
          continue;
        end;
        fRef.F32(stage, n);
        cols := enc.Config.Hidden;
        if s = high(stages) then
          cols := enc.Config.OutputDim;
        if not CheckUtf8(StateShape(stages[s], sr, sc) and (sr = tokens) and
           (sc = cols) and ShapeIs(stage, tokens, cols), '% %: % x % of % values',
           [name, stages[s], sr, sc, n]) then
          continue;
        inc(compared);
        cmp := InferCompare(State(stages[s]), fRef.F32(stage, n), n, 1e-3, 1e-3);
        CheckUtf8(InferCompareOk(cmp), '% %: %', [name, stages[s],
          InferCompareText(cmp)]);
        AddConsole(FormatString('Qwen3-ASR encoder % %: %', [name, stages[s],
          InferCompareText(cmp)]));
      end;
      CheckUtf8(compared >= 3, '% stages compared', [compared]);
      // the frames past aValid count as zero: garbage there changes nothing
      if frames > valid then
      begin
        feats := fRef.F32(name + '/features', n);
        SetLength(changed, n);
        MoveFast(feats^[0], changed[0], n * SizeOf(single));
        for s := 0 to enc.Config.MelBins - 1 do
          for fr := valid to frames - 1 do
            changed[s * frames + fr] := 7;
        enc.Encode(pointer(changed), frames, valid, again);
        Check((length(again) = length(rows)) and CompareMem(pointer(rows),
          pointer(again), length(rows) * SizeOf(single)), 'the padded frames');
      end;
      // the windows: a change from frame 800 on (chunk 8, row 104) must leave
      // the 104 rows of the first window as they are, and change the rest
      if valid > 900 then
      begin
        inc(windowRuns);
        half := 8 * enc.Config.ChunkFrames;
        feats := fRef.F32(name + '/features', n);
        SetLength(changed, n);
        MoveFast(feats^[0], changed[0], n * SizeOf(single));
        for s := 0 to enc.Config.MelBins - 1 do
          for fr := half to valid - 1 do
            changed[s * frames + fr] := changed[s * frames + fr] + 0.5;
        enc.Encode(pointer(changed), frames, valid, again);
        n := 104 * enc.Config.OutputDim;
        if not CheckUtf8((length(again) = length(rows)) and (length(rows) > n),
           'window rows: % and %', [length(rows), length(again)]) then
          continue;
        Check(CompareMem(pointer(rows), pointer(again), n * SizeOf(single)),
          'the first window does not see the second');
        Check(not CompareMem(@rows[n], @again[n], (length(rows) - n) * SizeOf(single)),
          'the second window sees its change');
      end;
    end;
    CheckUtf8(windowRuns = 1, 'the window check ran % times', [windowRuns]);
    // the edges of the first window: the long clip cut to 799, 800 and 801
    // valid frames (one window of 104 rows; 105 rows, the last alone in a
    // second window) - from our own features
    edges := fRef.Manifest^.A['edges'];
    Check(edges^.Count = 3, 'edges');
    InferMelConfigQwen3Asr(cfg);
    fe := TInferMelFrontEnd.Create(cfg);
    try
      InferWavLoad(ClipFolder + 'de_long.wav', samples, rate, channels);
      for i := 0 to edges^.Count - 1 do
      begin
        e := _Safe(edges^.Values[i]);
        n := e^.I['samples'];
        if not CheckUtf8((n > 0) and (n <= length(samples)), 'edge % samples',
           [e^.I['frames']]) then
          continue;
        fe.Compute(pointer(samples), n, feat, frames, valid);
        CheckUtf8((valid = e^.I['frames']) and (frames = e^.I['padded_frames']) and
          (enc.TokenCount(valid) = e^.I['audio_tokens']), 'edge %: % valid of %',
          [e^.I['frames'], valid, frames]);
        enc.Encode(pointer(feat), frames, valid, rows);
        name := FormatUtf8('edge/%/projector', [e^.I['frames']]);
        fRef.F32(name, n);
        if not CheckUtf8(n = length(rows), '% rows', [name]) then
          continue;
        cmp := InferCompare(pointer(rows), fRef.F32(name, n), n, 1e-3, 1e-3);
        CheckUtf8(InferCompareOk(cmp), '%: %', [name, InferCompareText(cmp)]);
        AddConsole(FormatString('Qwen3-ASR encoder %: %', [name,
          InferCompareText(cmp)]));
      end;
    finally
      fe.Free;
    end;
  finally
    enc.Free;
  end;
end;

procedure TTestInferAsr.Qwen3AsrEndToEnd;
const
  // measured 2026-12-07 (Mac): rows from our own features within 1.2e-6;
  // 1.7B within 1.5e-6 (2026-12-16)
  E2E_ATOL = 1e-3;
  E2E_RTOL = 0;
var
  dir: TFileName;
  enc: TQwen3AsrEncoder;
  model: TQwen3Model;
  fe: TInferMelFrontEnd;
  cfg: TInferMelConfig;
  cases, c: PDocVariantData;
  key, clip: RawUtf8;
  samples, feat, rows: TSingleDynArray;
  rate, channels: integer;
  i, frames, valid, n, nRef: PtrInt;
  cmp: TInferCompare;
  timer: TPrecisionTimer;
  seconds: double;
begin
  dir := ModelFolder('Qwen3-ASR end to end');
  if dir = '' then
    exit;
  InferMelConfigQwen3Asr(cfg);
  fe := TInferMelFrontEnd.Create(cfg);
  enc := nil;
  model := nil;
  try
    enc := TQwen3AsrEncoder.Create(dir, fFast);
    model := NewDecoder(dir);
    cases := fRef.Manifest^.A['cases'];
    for i := 0 to cases^.Count - 1 do
    begin
      c := _Safe(cases^.Values[i]);
      key := c^.U['name'];
      clip := copy(key, 1, PosEx('/', key) - 1);
      InferWavLoad(ClipFolder + Utf8ToString(clip) + '.wav', samples, rate, channels);
      timer.Start;
      fe.Compute(pointer(samples), length(samples), feat, frames, valid);
      enc.Encode(pointer(feat), frames, valid, rows);
      seconds := timer.StopInMicroSec / 1e6;
      n := length(rows) div enc.Config.OutputDim;
      fRef.F32(clip + '/projector', nRef);
      CheckUtf8(nRef = length(rows), '% audio rows', [key]);
      cmp := InferCompare(pointer(rows), fRef.F32(clip + '/projector', nRef),
        MinPtrInt(nRef, length(rows)), E2E_ATOL, E2E_RTOL);
      CheckUtf8(InferCompareOk(cmp), '% audio rows from the WAV: %', [key,
        InferCompareText(cmp)]);
      AddConsole(FormatString('Qwen3-ASR % from the WAV: % audio rows in % s ' +
        '(% s of audio), against the reference rows %', [key, n,
        seconds, length(samples) / 16000, InferCompareText(cmp)]));
      CheckCase(model, c, pointer(rows), n, 'Qwen3-ASR end to end', false, 0);
    end;
  finally
    model.Free;
    enc.Free;
    fe.Free;
  end;
end;


{ TTestInferAsrText }

destructor TTestInferAsrText.Destroy;
begin
  fText.Free;
  fTokenizer.Free;
  fAsr.Free;
  fRef.Free;
  inherited Destroy;
end;

function TTestInferAsrText.Ready: boolean;
var
  dir: TFileName;
begin
  if fRef = nil then
  begin
    dir := FindInferRefDir('asr-qwen3-text');
    if dir <> '' then
      fRef := TInferRefSet.CreateFromFolder(dir);
  end;
  if fAsr = nil then
  begin
    dir := FindInferRefDir('asr-qwen3');
    if dir <> '' then
      fAsr := TInferRefSet.CreateFromFolder(dir);
  end;
  result := (fRef <> nil) and (fAsr <> nil);
  CheckUtf8(result, 'tests/data/infer-ref/asr-qwen3-text and asr-qwen3 found', []);
end;

function TTestInferAsrText.AsrText(const aWhat: RawUtf8): TQwen3AsrText;
var
  fn: TFileName;
  why: RawUtf8;
begin
  result := nil;
  if not Ready then
    exit;
  if not fTried then
  begin
    fTried := true;
    fn := FindVendorModel(ASR_MODEL + PathDelim + 'tokenizer.json');
    if fn = '' then
    begin
      CheckUtf8(GetEnvironmentVariable('LAI_REQUIRE_MODEL') <> '1',
        'LAI_REQUIRE_MODEL=1 but no vendor/models/%', [ASR_MODEL]);
      AddConsole(FormatString('SKIP %: no vendor/models/%/tokenizer.json (the ' +
        'tokenizer files of Hugging Face Qwen/%, revision in tests/data/' +
        'infer-ref/asr-qwen3-text)', [aWhat, ASR_MODEL, ASR_MODEL]));
      exit;
    end;
    // the tokenizer files of the reference, by hash
    if not CheckUtf8(TtsFilesMatch(ExtractFilePath(fn), fRef, why),
       'the tokenizer of the reference: %', [why]) then
      exit;
    fTokenizer := TBpeTokenizer.Create(fn);
    fText := TQwen3AsrText.Create(fTokenizer, fn);
  end;
  result := fText;
  if result = nil then
    AddConsole(FormatString('SKIP %: no tokenizer', [aWhat]));
end;

function TTestInferAsrText.Utf8Of(aRef: TInferRefSet; const aName: RawUtf8): RawUtf8;
var
  p: PByteArray;
  n: PtrInt;
begin
  result := '';
  p := aRef.U8(aName, n);
  FastSetString(result, p, n);
end;

procedure TTestInferAsrText.Qwen3AsrLanguages;
var
  names, langs, l: PDocVariantData;
  i: PtrInt;
  input, name, got: RawUtf8;
  ok: boolean;
begin
  if not Ready then
    exit;
  // our table is the processor's: the same codes, each with the same name
  names := fRef.Manifest^.O['language_names'];
  CheckUtf8(names^.Count = length(QWEN3ASR_LANGUAGE_CODES), '% languages',
    [names^.Count]);
  for i := 0 to high(QWEN3ASR_LANGUAGE_CODES) do
    CheckUtf8(names^.U[QWEN3ASR_LANGUAGE_CODES[i]] = QWEN3ASR_LANGUAGE_NAMES[i],
      '% is %', [QWEN3ASR_LANGUAGE_CODES[i], QWEN3ASR_LANGUAGE_NAMES[i]]);
  // the arguments: a name, or refused ('' too: our API takes it as automatic)
  langs := fRef.Manifest^.A['languages'];
  Check(langs^.Count >= 10, 'language cases');
  for i := 0 to langs^.Count - 1 do
  begin
    l := _Safe(langs^.Values[i]);
    if VarIsEmptyOrNull(l^.Value['input']) then
      continue; // None: automatic, no argument
    input := l^.U['input'];
    ok := Qwen3AsrLanguage(input, got);
    if l^.GetValueIndex('error') >= 0 then
      CheckUtf8(not ok, '"%" refused', [input])
    else
    begin
      name := l^.U['name'];
      CheckUtf8(ok and (got = name), '"%" is % (got %)', [input, name, got]);
    end;
  end;
end;

// true when Qwen3AsrFixRepetitions refuses the bounds (on empty text)
function RepeatRefused(aThreshold, aMaxLen: PtrInt): boolean;
begin
  result := false;
  try
    Qwen3AsrFixRepetitions('', aThreshold, aMaxLen);
  except
    on EInferError do
      result := true;
  end;
end;

procedure TTestInferAsrText.Qwen3AsrRepetitions;
var
  i, n: PtrInt;
  input, want, got: RawUtf8;
  raised: boolean;
begin
  if not Ready then
    exit;
  n := fRef.Manifest^.I['repeats'];
  Check(n >= 10, 'repeat cases');
  for i := 0 to n - 1 do
  begin
    input := Utf8Of(fRef, FormatUtf8('repeat/%/input', [i]));
    want := Utf8Of(fRef, FormatUtf8('repeat/%/output', [i]));
    got := Qwen3AsrFixRepetitions(input);
    CheckUtf8(got = want, 'repeat %: % code units for %', [i, length(got),
      length(want)]);
  end;
  // our bounds: a threshold or a length past them is refused, also on empty
  // text (no product of them can overflow)
  Check(RepeatRefused(0, 20) and RepeatRefused(1 shl 20 + 1, 20) and
    RepeatRefused(High(PtrInt), 1) and RepeatRefused(20, 0) and
    RepeatRefused(20, 1025), 'bounds refused');
  Check((Qwen3AsrFixRepetitions('', 1 shl 20, 1024) = '') and
    (Qwen3AsrFixRepetitions('aaa', 1 shl 20, 1024) = 'aaa'), 'bounds taken');
  // more input bytes than three times fit in a string length: refused before
  // reading
  raised := false;
  try
    InferUtf8Replace(pointer(input), (High(integer) - 64) div 3 + 1);
  except
    on EInferError do
      raised := true;
  end;
  Check(raised, 'InferUtf8Replace length');
end;

procedure TTestInferAsrText.Qwen3AsrParseOutput;
var
  cases, c: PDocVariantData;
  i: PtrInt;
  key, raw, lang, text, wantLang, wantText: RawUtf8;
  found: boolean;
begin
  if not Ready then
    exit;
  cases := fRef.Manifest^.A['parse'];
  Check(cases^.Count >= 20, 'parse cases');
  for i := 0 to cases^.Count - 1 do
  begin
    c := _Safe(cases^.Values[i]);
    key := FormatUtf8('parse/%/', [c^.I['index']]);
    raw := Utf8Of(fRef, key + 'raw');
    wantText := Utf8Of(fRef, key + 'transcription');
    wantLang := '';
    if not c^.B['language_none'] then
      wantLang := Utf8Of(fRef, key + 'language');
    found := Qwen3AsrParse(raw, lang, text);
    CheckUtf8((found = not c^.B['language_none']) and (lang = wantLang) and
      (text = wantText), 'parse %: language "%" (want "%"), % of % bytes',
      [i, lang, wantLang, length(text), length(wantText)]);
  end;
end;

procedure TTestInferAsrText.Qwen3AsrPromptAndDecode;
var
  t: TQwen3AsrText;
  prompts, p, cases, c, parsed: PDocVariantData;
  i, j, n, first, nWant, pads: PtrInt;
  want: PIntegerArray;
  ids: TIntegerDynArray;
  ctx, lang, key, text, wantText, got, gotLang: RawUtf8;
  same, raised: boolean;
  bad: integer;
begin
  t := AsrText('Qwen3-ASR prompt and decoding');
  if t = nil then
    exit;
  // the prompts of asr-qwen3-text: contexts, languages, audio lengths
  prompts := fRef.Manifest^.A['prompts'];
  Check(prompts^.Count >= 20, 'prompt cases');
  for i := 0 to prompts^.Count - 1 do
  begin
    p := _Safe(prompts^.Values[i]);
    key := FormatUtf8('prompt/%/', [p^.I['index']]);
    ctx := '';
    if not p^.B['context_none'] then
      ctx := Utf8Of(fRef, key + 'context');
    lang := '';
    if not VarIsEmptyOrNull(p^.Value['language']) then
      lang := p^.U['language'];
    pads := p^.I['audio_tokens'];
    first := t.Prompt(ctx, lang, pads, ids);
    want := fRef.I32(key + 'ids', nWant);
    same := (length(ids) = nWant) and
      CompareMem(pointer(ids), want, nWant * SizeOf(integer));
    CheckUtf8(same and (ids[first] = t.Tokens.AudioPad) and
      (ids[first - 1] = t.Tokens.AudioStart) and
      (ids[first + pads] = t.Tokens.AudioEnd), 'prompt %: % ids of %, ' +
      'context "%", language "%"', [i, length(ids), nWant, ctx, lang]);
  end;
  // the prompts of the real cases of asr-qwen3
  cases := fAsr.Manifest^.A['cases'];
  for i := 0 to cases^.Count - 1 do
  begin
    c := _Safe(cases^.Values[i]);
    key := c^.U['name'];
    lang := '';
    if not VarIsEmptyOrNull(c^.Value['language']) then
      lang := c^.U['language'];
    t.Prompt('', lang, c^.I['audio_tokens'], ids);
    want := fAsr.I32(key + '/prompt_ids', nWant);
    CheckUtf8((length(ids) = nWant) and
      CompareMem(pointer(ids), want, nWant * SizeOf(integer)),
      '% prompt: % ids of %', [key, length(ids), nWant]);
    // the greedy output decoded and parsed as the processor did
    want := fAsr.I32(key + '/greedy', nWant);
    text := t.Decode(want, nWant);
    parsed := c^.O['parsed'];
    wantText := parsed^.U['transcription'];
    Qwen3AsrParse(text, gotLang, got);
    lang := '';
    if not VarIsEmptyOrNull(parsed^.Value['language']) then
      lang := parsed^.U['language'];
    CheckUtf8((got = wantText) and (gotLang = lang), '% parsed: "%" in "%"',
      [key, got, gotLang]);
    AddConsole(FormatString('Qwen3-ASR % text: %', [key, got]));
  end;
  // the decoding of id lists: special tokens skipped, invalid UTF-8 replaced
  n := fRef.Manifest^.I['decodes'];
  Check(n >= 10, 'decode cases');
  for i := 0 to n - 1 do
  begin
    key := FormatUtf8('decode/%/', [i]);
    want := fRef.I32(key + 'ids', nWant);
    wantText := Utf8Of(fRef, key + 'text');
    text := t.Decode(want, nWant);
    CheckUtf8(text = wantText, 'decode %: % bytes of %', [i, length(text),
      length(wantText)]);
  end;
  // the stops and specials as the tokenizer marks them
  Check(t.IsStop(fRef.Manifest^.O['special_ids']^.I['<|im_end|>']) and
    t.IsStop(fRef.Manifest^.O['special_ids']^.I['<|endoftext|>']), 'stops');
  j := fRef.Manifest^.O['special_ids']^.I['<non_speech>'];
  Check(not t.IsSpecial(j) and not t.IsSpecial(t.Tokens.AsrText) and
    t.IsSpecial(t.Tokens.AudioPad), 'special flags');
  // an id the tokenizer has no text for is refused: our rule, the transcriber
  // only chooses among the ids of the tokenizer
  bad := t.Tokenizer.VocabSize;
  raised := false;
  try
    t.Decode(@bad, 1);
  except
    on EInferError do
      raised := true;
  end;
  Check(raised, 'id past the tokenizer');
end;


{ TTestInferAsr17 }

function TTestInferAsr17.RefName: RawUtf8;
begin
  result := 'asr-qwen3-1.7b';
end;

function TTestInferAsr17.ModelName: RawUtf8;
begin
  result := 'Qwen3-ASR-1.7B-hf';
end;

procedure TTestInferAsr17.ContextFix(out aWithout, aWith: RawUtf8);
begin
  aWithout := 'Absperventile';
  aWith := 'Absperrventile';
end;


{ TTestAsrApi }

// aCount samples of noise (amplitude 0.5, a fixed sequence) with silence in
// [aFrom[i], aTo[i])
function NoiseWithGaps(aCount: PtrInt; const aFrom, aTo: array of PtrInt): TSingleDynArray;
var
  i, g: PtrInt;
  seed: cardinal;
begin
  result := nil;
  SetLength(result, aCount);
  seed := 12345;
  for i := 0 to aCount - 1 do
  begin
    seed := seed * 1103515245 + 12345;
    result[i] := (integer(seed shr 16 and $7fff) - 16384) / 32768;
  end;
  for g := 0 to high(aFrom) do
    for i := aFrom[g] to aTo[g] - 1 do
      result[i] := 0;
end;

// the double of these bits
function DoubleBits(aBits: Int64): double;
begin
  result := PDouble(@aBits)^;
end;

// a quiet NaN as a double
function NanDouble: double;
begin
  result := DoubleBits($7ff8000000000000);
end;

procedure TTestAsrApi.Split;
var
  s: TSingleDynArray;
  cuts: TInt64DynArray;
  i: PtrInt;
  raised: boolean;
begin
  // up to one piece long: no cut
  cuts := AsrSplit(nil, 0, 1000, 100);
  Check((length(cuts) = 1) and (cuts[0] = 0), 'empty');
  s := NoiseWithGaps(1000, [], []);
  cuts := AsrSplit(pointer(s), 1000, 1000, 100);
  Check((length(cuts) = 1) and (cuts[0] = 0), 'one piece');
  // pieces of 1000 at most, a gap of 300 in the search range of the first
  // two: the cut at the middle of the quietest window, inside the gap
  s := NoiseWithGaps(4000, [800, 1650], [1100, 1950]);
  cuts := AsrSplit(pointer(s), 4000, 1000, 100);
  CheckUtf8(length(cuts) >= 4, '% pieces', [length(cuts)]);
  CheckUtf8((cuts[1] >= 850) and (cuts[1] <= 1050), 'first cut % in the gap',
    [cuts[1]]);
  CheckUtf8((cuts[2] >= 1700) and (cuts[2] <= 1900), 'second cut % in the gap',
    [cuts[2]]);
  // every cut in the search range: from 70 % of a piece on, plus half a window
  for i := 1 to high(cuts) do
    CheckUtf8((cuts[i] - cuts[i - 1] >= 750) and (cuts[i] - cuts[i - 1] <= 1000),
      'piece % of %', [i, cuts[i] - cuts[i - 1]]);
  Check(4000 - cuts[high(cuts)] <= 1000, 'last piece');
  // no gap: the cut stays in the search range (from 70 % on)
  s := NoiseWithGaps(2500, [], []);
  cuts := AsrSplit(pointer(s), 2500, 1000, 100);
  CheckUtf8((length(cuts) = 3) and (cuts[1] >= 700) and (cuts[1] <= 1000),
    'cuts % without a gap', [length(cuts)]);
  // silence everywhere: the latest window of the search range
  s := NoiseWithGaps(1500, [0], [1500]);
  cuts := AsrSplit(pointer(s), 1500, 1000, 100);
  CheckUtf8((length(cuts) = 2) and (cuts[1] = 900 + 50), 'silence: cut %',
    [cuts[1]]);
  // refused: no window, a window longer than a piece, a search out of (0, 1]
  raised := false;
  try
    AsrSplit(pointer(s), 1500, 1000, 4);
  except
    on EAsrError do
      raised := true;
  end;
  Check(raised, 'window of 4');
  raised := false;
  try
    AsrSplit(pointer(s), 1500, 100, 200);
  except
    on EAsrError do
      raised := true;
  end;
  Check(raised, 'window beyond a piece');
  raised := false;
  try
    AsrSplit(pointer(s), 1500, 1000, 100, 0);
  except
    on EAsrError do
      raised := true;
  end;
  Check(raised, 'search 0');
  // a window that is no multiple of 5, a search range smaller than the window
  raised := false;
  try
    AsrSplit(pointer(s), 1500, 1000, 99);
  except
    on EAsrError do
      raised := true;
  end;
  Check(raised, 'window of 99');
  raised := false;
  try
    AsrSplit(pointer(s), 1500, 1000, 100, 0.01);
  except
    on EAsrError do
      raised := true;
  end;
  Check(raised, 'search range of 10 for a window of 100');
  // a search of NaN (bits $7ff8...): refused whatever the compiler's compares
  raised := false;
  try
    AsrSplit(pointer(s), 1500, 1000, 100, NanDouble);
  except
    on EAsrError do
      raised := true;
  end;
  Check(raised, 'search NaN');
  Check(AsrFinite(0) and AsrFinite(-1e308) and not AsrFinite(NanDouble) and
    not AsrFinite(DoubleBits($7ff0000000000000)) and
    not AsrFinite(DoubleBits(Int64($fff0000000000000))), 'AsrFinite');
end;

procedure TTestAsrApi.Quiet;
var
  q: TAsrQuiet;
  e, sorted: TDoubleDynArray;
  s: TSingleDynArray;
  i, j, k, n, first, bad, quiet: PtrInt;
  seed: cardinal;
  noise, limit, x: double;
  raised: boolean;
begin
  // a sequence of levels with long stretches of equal values (ties), steps
  // below and above the floor, and a silence of zeros
  SetLength(e, 3500);
  seed := 7;
  for i := 0 to high(e) do
  begin
    seed := cardinal((Int64(seed) * 1664525 + 1013904223) and $ffffffff);
    case (i div 250) mod 5 of
      0: x := 0;                             // digital silence
      1: x := 1e-5 * (seed and 7);           // below the floor, ties
      2: x := 0.01 + (seed and $ffff) / 65536; // sound
      3: x := 0.002;                         // constant: all equal
    else
      x := (seed and $ff) * 1e-4;            // around the floor
    end;
    e[i] := x;
  end;
  q := TAsrQuiet.Create;
  try
    bad := 0;
    quiet := 0;
    for i := 0 to high(e) do
    begin
      // the rule anew: the frames before, at most the last 1000, sorted
      first := i - ASR_QUIET_HISTORY;
      if first < 0 then
        first := 0;
      n := i - first;
      SetLength(sorted, n);
      for j := 0 to n - 1 do
        sorted[j] := e[first + j];
      for j := 1 to n - 1 do // insertion sort: small and plain
      begin
        x := sorted[j];
        k := j - 1;
        while (k >= 0) and (sorted[k] > x) do
        begin
          sorted[k + 1] := sorted[k];
          dec(k);
        end;
        sorted[k + 1] := x;
      end;
      if n < ASR_QUIET_MIN_HISTORY then
        noise := 0
      else
        noise := sorted[n div 10];
      limit := ASR_QUIET_FACTOR * noise;
      if limit < ASR_QUIET_FLOOR then
        limit := ASR_QUIET_FLOOR;
      if q.Noise <> noise then
        inc(bad);
      if q.Quiet(e[i]) <> (e[i] < limit) then
        inc(bad);
      if e[i] < limit then
        inc(quiet);
    end;
    CheckUtf8((bad = 0) and (q.Frames = length(e)) and (quiet > 500) and
      (quiet < length(e) - 500), '% frames differ from the rule, % quiet',
      [bad, quiet]);
    raised := false;
    try
      q.Quiet(-1);
    except
      on EAsrError do
        raised := true;
    end;
    Check(raised, 'a negative energy');
  finally
    q.Free;
  end;
  // the first frames: no noise yet, the floor alone
  q := TAsrQuiet.Create;
  try
    Check(not q.Quiet(ASR_QUIET_FLOOR) and q.Quiet(ASR_QUIET_FLOOR * 0.99),
      'the floor');
    for i := 1 to ASR_QUIET_MIN_HISTORY - 3 do
      q.Quiet(1);
    Check((q.Noise = 0) and not q.Quiet(1) and (q.Noise = 1) and q.Quiet(9),
      'the noise from the 100th frame on');
  finally
    q.Free;
  end;
  SetLength(s, 4);
  s[0] := 0.5;
  s[1] := -0.5;
  s[2] := 0.25;
  s[3] := 0;
  Check((AsrFrameEnergy(pointer(s), 4) = 0.5625) and
    (AsrFrameEnergy(pointer(s), 0) = 0), 'the energy of a frame');
end;

procedure TTestAsrApi.Join;
var
  p: TAsrPieceDynArray;
begin
  SetLength(p, 3);
  p[0].Text := 'Im Bad';
  p[1].Text := '';
  p[2].Text := 'ein Becken.';
  CheckEqual(AsrJoin(p, 'German'), 'Im Bad ein Becken.', 'spaces');
  p[0].Language := 'Chinese';
  p[2].Language := 'Chinese';
  CheckEqual(AsrJoin(p, 'German'), 'Im Badein Becken.', 'no spaces');
  p[0].Language := '';
  p[2].Language := '';
  CheckEqual(AsrJoin(p, 'ja'), 'Im Badein Becken.', 'the language of the call');
  Check(AsrNoSpaces('THAI') and AsrNoSpaces('yue') and not AsrNoSpaces('de') and
    not AsrNoSpaces('') and not AsrNoSpaces('Chinese '), 'AsrNoSpaces');
end;

// the words of aText: split at spaces, '.' ',' '!' '?' ':' ';' dropped, ASCII
// letters lower case
function Words(const aText: RawUtf8): TRawUtf8DynArray;
var
  norm: RawUtf8;
  i, n, len, start: PtrInt;
  c: AnsiChar;
begin
  // the text without the punctuation, ASCII letters lower case
  FastSetString(norm, nil, length(aText));
  len := 0;
  for i := 1 to length(aText) do
  begin
    c := aText[i];
    if c in ['.', ',', '!', '?', ':', ';'] then
      continue;
    if c in ['A'..'Z'] then
      inc(c, 32);
    inc(len);
    norm[len] := c;
  end;
  SetLength(norm, len);
  // the words between the spaces
  result := nil;
  n := 0;
  start := 1;
  for i := 1 to len + 1 do
    if (i > len) or (norm[i] = ' ') then
    begin
      if i > start then
      begin
        SetLength(result, n + 1);
        result[n] := copy(norm, start, i - start);
        inc(n);
      end;
      start := i + 1;
    end;
end;

function WordErrors(const aGot, aWant: RawUtf8): PtrInt;
var
  a, b: TRawUtf8DynArray;
  prev, cur: TIntegerDynArray;
  i, j, x: PtrInt;
begin
  a := Words(aGot);
  b := Words(aWant);
  SetLength(prev, length(b) + 1);
  SetLength(cur, length(b) + 1);
  for j := 0 to length(b) do
    prev[j] := j;
  for i := 1 to length(a) do
  begin
    cur[0] := i;
    for j := 1 to length(b) do
    begin
      x := prev[j - 1];
      if a[i - 1] <> b[j - 1] then
        inc(x);
      if prev[j] + 1 < x then
        x := prev[j] + 1;
      if cur[j - 1] + 1 < x then
        x := cur[j - 1] + 1;
      cur[j] := x;
    end;
    prev := copy(cur);
  end;
  result := prev[length(b)];
end;

procedure TTestInferAsr.CheckCases(aAsr: TNativeAsrQwen3; const aWhere: RawUtf8);
var
  cases, c: PDocVariantData;
  opt: TAsrOptions;
  res: TAsrResult;
  i: PtrInt;
begin
  cases := fRef.Manifest^.A['cases'];
  for i := 0 to cases^.Count - 1 do
  begin
    c := _Safe(cases^.Values[i]);
    AsrOptionsInit(opt);
    if not VarIsEmptyOrNull(c^.Value['language']) then
      opt.Language := 'de';
    aAsr.TranscribeWav(StringFromFile(ClipFolder + Utf8ToString(c^.U['clip'])),
      opt, res);
    CheckUtf8((length(res.Pieces) = 1) and res.Pieces[0].Complete and
      (res.Text = c^.O['parsed']^.U['transcription']) and
      (res.Language = 'German') and (res.Tokens = c^.I['greedy_tokens'] - 1),
      '% %: "%" in % (% tokens)', [aWhere, c^.U['name'], res.Text, res.Language,
      res.Tokens]);
    AddConsole('% %: % tokens, decode % s', [aWhere, c^.U['name'], res.Tokens,
      FormatFloat('0.000', res.DecodeSeconds)]);
  end;
end;

procedure TTestInferAsr.Qwen3AsrTranscribeDevice;
var
  dir, tiny: TFileName;
  native: TNativeAsrQwen3;
  asr: IAsrTranscriber;
  vk: TInferVulkanBackend;
  cu: TInferCudaBackend;
  cpu: TInferCpuBackend;
  other: TQwen3Model;
  dev: TDecoderDevice;
  refused: boolean;
  ran: integer;
  vkops: Int64;
  cuops: PtrUInt;
begin
  dir := ModelFolder('Qwen3-ASR on a GPU');
  if dir = '' then
    exit;
  vk := nil;
  cu := nil;
  ran := 0;
  try
    native := TNativeAsrQwen3.Create(dir);
    asr := native; // reference counted from here
    if TInferVulkan.Available then
    begin
      vk := TInferVulkanBackend.Create;
      // a device of another model is refused and not taken over
      tiny := FindInferRefDir('tiny-qwen3');
      if CheckUtf8(tiny <> '', 'tiny-qwen3 found', []) then
      begin
        cpu := TInferCpuBackend.Create;
        other := nil;
        dev := nil;
        try
          other := TQwen3Model.Create(tiny, cpu);
          dev := TQwen3Vulkan.Create(other, vk);
          refused := false;
          try
            native.Device := dev;
          except
            on EAsrError do
              refused := true;
          end;
          Check(refused and (native.Device = nil), 'device of another model');
        finally
          if (dev <> nil) and (native.Device = dev) then
            native.Device := nil // taken over by mistake: freed there
          else
            dev.Free;
          other.Free;
          cpu.Free;
        end;
      end;
      native.Device := TQwen3Vulkan.Create(native.Decoder, vk);
      // the decoder really computes on the device, not on the CPU
      Check((native.Device is TQwen3Vulkan) and
        (native.Decoder.Device = native.Device), 'decoder on Vulkan');
      vkops := vk.Vulkan.BatchOps;
      CheckCases(native, 'Vulkan');
      Check(vk.Vulkan.BatchOps > vkops, 'Vulkan computed');
      inc(ran);
    end
    else
    begin
      CheckUtf8(GetEnvironmentVariable('LAI_REQUIRE_VULKAN') <> '1',
        'LAI_REQUIRE_VULKAN=1 but no Vulkan device', []);
      AddConsole('SKIP Qwen3-ASR on Vulkan: no device');
    end;
    if TInferCuda.Available then
    begin
      cu := TInferCudaBackend.Create;
      // replaces (and frees) a Vulkan device
      native.Device := TQwen3Cuda.Create(native.Decoder, cu);
      Check((native.Device is TQwen3Cuda) and
        (native.Decoder.Device = native.Device), 'decoder on CUDA');
      cuops := cu.Cuda.Ops;
      CheckCases(native, 'CUDA');
      Check(cu.Cuda.Ops <> cuops, 'CUDA computed');
      inc(ran);
    end
    else
    begin
      CheckUtf8(GetEnvironmentVariable('LAI_REQUIRE_CUDA') <> '1',
        'LAI_REQUIRE_CUDA=1 but no CUDA device', []);
      AddConsole('SKIP Qwen3-ASR on CUDA: no device');
    end;
    if ran > 0 then
    begin
      // back on the CPU: the same texts again
      native.Device := nil;
      Check(native.Decoder.Device = nil, 'decoder back on the CPU');
      CheckCases(native, 'CPU');
    end;
  finally
    asr := nil; // the transcriber and its device before their backends
    cu.Free;
    vk.Free;
  end;
end;

procedure TTestInferAsr.Qwen3AsrTranscribeQ8;
var
  dir: TFileName;
  asr: TNativeAsrQwen3;
  cases, c: PDocVariantData;
  opt: TAsrOptions;
  res: TAsrResult;
  i, errors: PtrInt;
  want: RawUtf8;
begin
  dir := ModelFolder('Qwen3-ASR in Q8_0');
  if dir = '' then
    exit;
  asr := TNativeAsrQwen3.Create(dir, '', 0, idtQ8_0);
  try
    Check(asr.Decoder.Weights = idtQ8_0, 'decoder in Q8_0');
    cases := fRef.Manifest^.A['cases'];
    for i := 0 to cases^.Count - 1 do
    begin
      c := _Safe(cases^.Values[i]);
      AsrOptionsInit(opt);
      if not VarIsEmptyOrNull(c^.Value['language']) then
        opt.Language := 'de';
      asr.TranscribeWav(StringFromFile(ClipFolder + Utf8ToString(c^.U['clip'])),
        opt, res);
      want := c^.O['parsed']^.U['transcription'];
      errors := WordErrors(res.Text, want);
      CheckUtf8((length(res.Pieces) = 1) and res.Pieces[0].Complete and
        (res.Language = 'German') and (errors <= 1),
        'Q8_0 %: "%" (% word errors against the processor)', [c^.U['name'],
        res.Text, errors]);
      AddConsole('Q8_0 %: % tokens, decode % s, % word errors', [c^.U['name'],
        res.Tokens, FormatFloat('0.000', res.DecodeSeconds), errors]);
    end;
  finally
    asr.Free;
  end;
end;

procedure TTestInferAsr.Qwen3AsrTranscribe;
var
  dir: TFileName;
  asr: IAsrTranscriber;
  opt: TAsrOptions;
  res: TAsrResult;
  wav: RawByteString;
  cases, c: PDocVariantData;
  i, whole, pieces: PtrInt;
  clip, want, spoken, plain, without, with_: RawUtf8;
  one: TSingleDynArray;
  nan: cardinal;

  // true when Transcribe refuses the call with EAsrError
  function Refused(aSamples: PSingleArray; aCount: PtrInt; aRate: integer;
    const aOptions: TAsrOptions): boolean;
  var
    r: TAsrResult;
  begin
    result := false;
    try
      asr.Transcribe(aSamples, aCount, aRate, aOptions, r);
    except
      on EAsrError do
        result := true;
    end;
  end;

begin
  dir := ModelFolder('Qwen3-ASR transcription');
  whole := -1;
  spoken := '';
  plain := '';
  if dir = '' then
    exit;
  asr := TNativeAsrQwen3.Create(dir);
  // input refused before any work: no samples, a rate, a language, the options
  SetLength(one, 16000);
  AsrOptionsInit(opt);
  Check(Refused(nil, 10, 16000, opt) and Refused(pointer(one), 10, 0, opt) and
    Refused(pointer(one), -1, 16000, opt), 'samples and rate refused');
  opt.Language := 'Klingon';
  Check(Refused(pointer(one), 10, 16000, opt), 'language refused');
  AsrOptionsInit(opt);
  opt.PieceSeconds := -1;
  Check(Refused(pointer(one), 10, 16000, opt), 'pieces of -1 s refused');
  opt.PieceSeconds := 0.5;
  Check(Refused(pointer(one), 10, 16000, opt), 'pieces of 0.5 s refused');
  opt.PieceSeconds := 301;
  Check(Refused(pointer(one), 10, 16000, opt), 'pieces of 301 s refused');
  opt.PieceSeconds := NanDouble;
  Check(Refused(pointer(one), 10, 16000, opt), 'pieces of NaN s refused');
  AsrOptionsInit(opt);
  opt.MaxNewTokens := -1;
  Check(Refused(pointer(one), 10, 16000, opt), '-1 tokens refused');
  AsrOptionsInit(opt);
  nan := $7fc00000;
  one[5] := PSingle(@nan)^;
  Check(Refused(pointer(one), 10, 16000, opt), 'NaN refused');
  one[5] := 0;
  // full scale of single at 8 kHz: the resampler holds its overshoot at the
  // edge, the peak limit brings it back - a transcription, no exception
  nan := $7f7fffff; // the largest single
  one[0] := PSingle(@nan)^;
  one[1] := one[0];
  asr.Transcribe(pointer(one), 2, 8000, opt, res);
  Check((length(res.Pieces) = 1) and (Abs(res.AudioSeconds - 0.00025) < 1e-12),
    'full scale transcribed');
  one[0] := 0;
  one[1] := 0;
  // no samples: no piece, no text
  asr.Transcribe(pointer(one), 0, 16000, opt, res);
  Check((res.Pieces = nil) and (res.Text = '') and (res.AudioSeconds = 0) and
    (res.Tokens = 0), 'no samples');
  // every case as the processor parsed it: forced German and detected
  cases := fRef.Manifest^.A['cases'];
  for i := 0 to cases^.Count - 1 do
  begin
    c := _Safe(cases^.Values[i]);
    clip := c^.U['clip'];
    wav := StringFromFile(ClipFolder + Utf8ToString(clip));
    AsrOptionsInit(opt);
    if not VarIsEmptyOrNull(c^.Value['language']) then
      opt.Language := 'de';
    asr.TranscribeWav(wav, opt, res);
    want := c^.O['parsed']^.U['transcription'];
    CheckUtf8((length(res.Pieces) = 1) and res.Pieces[0].Complete and
      (res.Text = want) and (res.Language = 'German') and
      (res.Tokens = c^.I['greedy_tokens'] - 1), '%: "%" in % (% tokens)',
      [c^.U['name'], res.Text, res.Language, res.Tokens]);
    if c^.U['name'] = 'de_long/de' then
    begin
      spoken := c^.U['spoken'];
      whole := WordErrors(res.Text, spoken);
      plain := res.Text;
    end;
    AddConsole(FormatString('Qwen3-ASR % via TNativeAsrQwen3: % s of audio, ' +
      'encode % s, decode % s (% tokens, % tokens/s)', [c^.U['name'],
      res.AudioSeconds, res.EncodeSeconds, res.DecodeSeconds, res.Tokens,
      res.Tokens / res.DecodeSeconds]));
  end;
  // the token limit: one token, the piece not complete
  wav := StringFromFile(ClipFolder + 'de_short.wav');
  AsrOptionsInit(opt);
  opt.Language := 'de';
  opt.MaxNewTokens := 1;
  asr.TranscribeWav(wav, opt, res);
  Check((length(res.Pieces) = 1) and (res.Tokens = 1) and
    not res.Pieces[0].Complete, 'one token');
  // the context reaches the model: a word it writes wrongly without the
  // context (as in the reference) is the spoken one with it (ContextFix)
  ContextFix(without, with_);
  wav := StringFromFile(ClipFolder + 'de_long.wav');
  opt.MaxNewTokens := 0;
  opt.Context := 'Kupferrohr, Absperrventil, Pressfitting, Eckventil';
  asr.TranscribeWav(wav, opt, res);
  CheckUtf8((PosEx(without, plain) > 0) and (PosEx(without, res.Text) = 0) and
    (PosEx(with_, res.Text) > 0), 'context: %', [res.Text]);
  // the long clip in pieces of 8 s: cut at quiet moments, the text joined
  AsrOptionsInit(opt);
  opt.Language := 'German';
  opt.PieceSeconds := 8;
  asr.TranscribeWav(wav, opt, res);
  Check(length(res.Pieces) >= 3, 'pieces');
  // the pieces follow each other: from 0 to the end, each at most 8 s, each
  // but the last cut in its search range (from 5.6 s on, plus half a window)
  Check((res.Pieces[0].StartSeconds = 0) and
    (res.Pieces[high(res.Pieces)].EndSeconds = res.AudioSeconds), 'ends');
  for i := 0 to high(res.Pieces) do
  begin
    if i > 0 then
      Check(res.Pieces[i].StartSeconds = res.Pieces[i - 1].EndSeconds, 'joined');
    CheckUtf8((res.Pieces[i].EndSeconds - res.Pieces[i].StartSeconds <= 8) and
      ((i = high(res.Pieces)) or
       (res.Pieces[i].EndSeconds - res.Pieces[i].StartSeconds >= 5.69)),
      'piece % of % s', [i, res.Pieces[i].EndSeconds - res.Pieces[i].StartSeconds]);
  end;
  // cut at quiet moments, the pieces lose no word: no more word errors
  // against what was spoken than the clip in one piece - measured 2026-12-16:
  // 0.6B 2 in one piece, 1 in pieces; 1.7B 4 in one piece (it writes 15 and
  // 7:30 there), 1 in pieces (with the numbers in words)
  pieces := WordErrors(res.Text, spoken);
  CheckUtf8((whole >= 0) and (pieces <= whole) and (pieces <= 1),
    '% word errors in pieces, % in one', [pieces, whole]);
  AddConsole(FormatString('Qwen3-ASR de_long word errors against the spoken ' +
    'text: % in one piece, % in pieces of 8 s', [whole, pieces]));
  for i := 0 to high(res.Pieces) do
    AddConsole(FormatString('Qwen3-ASR de_long piece % (% - % s): %', [i,
      res.Pieces[i].StartSeconds, res.Pieces[i].EndSeconds, res.Pieces[i].Text]));
  AddConsole(FormatString('Qwen3-ASR de_long in pieces of 8 s: %', [res.Text]));
end;


end.
