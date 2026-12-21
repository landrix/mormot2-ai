/// tests for the native Parakeet TDT speech recognition (docs/native-asr.md)
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - against tests/data/infer-ref/asr-parakeet (transformers 5.19.0, CPU
// float32): our NeMo-style front end on the German clips of tests/data/asr
// (slice B1), the encoder of Parakeet TDT 0.6B v3, stage by stage (B2), and
// its decoder, greedy search and text (B3); the corners of the search on
// scripted networks of our own
// - the model tests need vendor/models/parakeet-tdt-0.6b-v3 (the files of the
// revision in the manifest) and a 64-bit process; they say SKIP otherwise,
// LAI_REQUIRE_MODEL=1 makes a missing model a failure
unit test.infer.parakeet;

interface

{$I mormot.defines.inc}

uses
  sysutils,
  classes,
  mormot.core.base,
  mormot.core.os,
  mormot.core.unicode,
  mormot.core.text,
  mormot.core.datetime,
  mormot.core.variants,
  mormot.core.perf,
  mormot.core.test,
  mormot.crypt.secure,
  mormot.ai.infer.tensor,
  mormot.ai.infer.backend,
  mormot.ai.infer.backend.cpu,
  mormot.ai.infer.audio,
  mormot.ai.infer.model.parakeet,
  mormot.ai.asr,
  mormot.ai.asr.native,
  test.infer.ref,
  test.infer.asr,
  test.infer.bpe,
  test.infer.qwen3;

type
  /// Parakeet TDT against its reference
  TTestInferParakeet = class(TTestInferDecoder)
  protected
    fRef: TInferRefSet;
    fFilesChecked, fFilesMatch: boolean;
    fExpectRows: PtrInt;
    fBadShapes: RawUtf8;
    /// the reference set under tests/data/infer-ref ('asr-parakeet')
    function RefName: RawUtf8; virtual;
    /// the folder of the checkpoint under vendor/models
    // ('parakeet-tdt-0.6b-v3')
    function ModelName: RawUtf8; virtual;
    /// the Hugging Face repository of the checkpoint
    function HubName: RawUtf8; virtual;
    /// load the reference set once; false (and a failure) when it is missing
    function Ready: boolean;
    /// the folder of the German clips, with a trailing delimiter
    function ClipFolder: TFileName;
    /// a value of the model configuration the manifest keeps, e.g.
    // ConfigValue('encoder', 'hidden'); -1 for a JSON null (no end token),
    // -2 when it is missing
    function ConfigValue(const aPart, aName: RawUtf8): PtrInt;
    /// the folder of the checkpoint with the files of the reference, '' (a
    // SKIP line, or a failure under LAI_REQUIRE_MODEL=1) when absent
    function ModelFolder(const aWhat: RawUtf8): TFileName;
    /// true when the reference tensor aName is [aRows, aCols]
    function ShapeIs(const aName: RawUtf8; aRows, aCols: PtrInt): boolean;
    /// the cases of the manifest: each of de_short, de_long and de_cut exactly
    // once, else a failure and false
    function KnownCases(out aCases: PDocVariantData): boolean;
    /// TOnParakeetState: KeepState for a state of fExpectRows rows and the
    // width of its stage, else its name in fBadShapes
    procedure KeepShaped(const aName: RawUtf8; aValues: PSingleArray;
      aRows, aCols: PtrInt);
    /// our features of a case of the reference ([frames, mel bins]): its clip,
    // cut to cut_samples when the case has them
    function OurFeatures(aCase: PDocVariantData; out aFeatures: TSingleDynArray;
      out aFrames, aValid: PtrInt): boolean;
  public
    destructor Destroy; override;
  published
    /// slice B1: our front end on the speech clips against the processor's
    // features
    procedure ParakeetFeatures;
    /// slice B2: the encoder on the reference's features, stage by stage, and
    // on our own features
    procedure ParakeetEncoder;
    /// slice B2: the relative attention on its own (no model): query i and
    // key j meet position i - j, on three frames and across the blocks of 64
    // query rows
    procedure ParakeetRelativeAttention;
    /// slice B3: the rules of the greedy search on scripted networks (no
    // model): start, blanks, chains of duration 0, the bounds, the end token
    // and its absence
    procedure ParakeetGreedyCorners;
    /// slice L1: the resumable search on networks that depend on what the
    // decoder saw (no model): split once at every row, paused at every row,
    // empty continuations, a tentative copy, every end (rows, end token,
    // budgets, token limit), CutFloor
    procedure ParakeetResumable;
    /// slice L1: the resumable search on the reference's rows with the
    // stream's rules: one call, split once at every row with a tentative copy,
    // paused at every row with only the rows up to the pause: the steps of
    // Decode, the same state; a row outside those given is refused
    procedure ParakeetResumableRows;
    /// slice B3: the decoder on the reference's projected rows and on our
    // own: the joint logits of the start, every step and duration, the text
    procedure ParakeetDecoder;
    /// slice B4: IAsrTranscriber (TNativeAsrParakeet) on the WAV files: the
    // text and tokens of the reference, the input refused, the token limit,
    // the long clip in pieces
    procedure ParakeetTranscribe;
    /// slice L2: IAsrStream (TNativeAsrParakeetStream) on the clips: the
    // options and input refused, the backlog, no audio and silence, the text of
    // Transcribe when no commit runs before the end (16 and 48 kHz, one stretch
    // from row 0), the same text and stretches for any packets and rhythm of
    // Process, the token limit ending stretches
    procedure ParakeetStream;
    /// slice L3: the stretches of IAsrStream - the options refused, bursts of
    // noise and speech against the idle and pause rules written apart (the
    // pre-roll, a gap shorter than the pause, a burst shorter than the speech
    // rule, sound in the first 100 ms), the text of a stretch as Transcribe on
    // its audio, the longest stretch at its quietest boundary, the audio kept
    // bounded in silence and in long speech
    procedure ParakeetStretches;
    /// slice B4: the tokens of a piece (TParakeetText.TextIds) on scripted
    // steps and a small tokenizer (no model): the end token and the control
    // tokens give no text, an added digit does, the token limit, the length bound of the search
    procedure ParakeetTextIds;
    /// slice B4: the start and end token from generation_config.json on small
    // configurations (no model): without the file our rule (the blank, no end
    // token), a file without them, with null or outside the vocabulary refused
    procedure ParakeetGenerationConfig;
  end;

  /// the same checks for Parakeet Ultra (moondream/parakeet-ultra: F16 and F32
  // weights, no generation_config.json) against asr-parakeet-ultra
  // - the checks without a model run again here, as inherited
  TTestInferParakeetUltra = class(TTestInferParakeet)
  protected
    function RefName: RawUtf8; override;
    function ModelName: RawUtf8; override;
    function HubName: RawUtf8; override;
  end;


implementation


type
  /// networks that answer from a script: Joint gives the next pair of
  // Script (token, duration index), then the blank of duration index 1
  TScriptedGreedy = class(TParakeetGreedy)
  protected
    procedure Predict(aToken: integer); override;
    procedure Joint(aFrame: PtrInt; out aToken, aDuration: integer); override;
    procedure SaveNet(out aNet: TSingleDynArray); override;
    procedure LoadNet(const aNet: TSingleDynArray); override;
  public
    Script: TIntegerDynArray;
    Next: PtrInt;
    /// the tokens Predict saw, in order
    Predicted: TIntegerDynArray;
    /// the frames Joint saw, in order
    Frames: TIntegerDynArray;
    /// aEos: the end token of the search (3 = S_EOS, -1 for none)
    procedure Run(const aScript: array of integer; aValid, aMaxLength: PtrInt;
      out aSteps: TParakeetSteps; aEos: integer = 3);
  end;

const
  // the tokens of the scripts: the blank is also the start, as in Parakeet
  S_BLANK = 9;
  S_EOS = 3;
  S_WORD = 7;

procedure TScriptedGreedy.Predict(aToken: integer);
begin
  SetLength(Predicted, length(Predicted) + 1);
  Predicted[high(Predicted)] := aToken;
end;

procedure TScriptedGreedy.Joint(aFrame: PtrInt; out aToken, aDuration: integer);
begin
  SetLength(Frames, length(Frames) + 1);
  Frames[high(Frames)] := aFrame;
  if Next + 1 < length(Script) then
  begin
    aToken := Script[Next];
    aDuration := Script[Next + 1];
    inc(Next, 2);
  end
  else
  begin
    aToken := S_BLANK;
    aDuration := 1;
  end;
end;

procedure TScriptedGreedy.SaveNet(out aNet: TSingleDynArray);
begin
  aNet := nil; // the script is the whole network
end;

procedure TScriptedGreedy.LoadNet(const aNet: TSingleDynArray);
begin
end;

procedure TScriptedGreedy.Run(const aScript: array of integer;
  aValid, aMaxLength: PtrInt; out aSteps: TParakeetSteps; aEos: integer);
var
  i: PtrInt;
  durations: TIntegerDynArray;
begin
  SetLength(Script, length(aScript));
  for i := 0 to high(aScript) do
    Script[i] := aScript[i];
  Next := 0;
  Predicted := nil;
  Frames := nil;
  SetLength(durations, 5);
  for i := 0 to 4 do
    durations[i] := i;
  Search(aValid, aMaxLength, durations, S_BLANK, S_BLANK, aEos, aSteps);
end;

type
  /// networks whose answers depend on what the decoder saw: the state of the
  // networks is the last predicted token and the number of Predict calls, and
  // Joint answers from a hash of them and the frame - a Predict missing,
  // added or late changes the steps after it
  TDependentGreedy = class(TParakeetGreedy)
  protected
    fLast, fCount: integer;
    procedure Predict(aToken: integer); override;
    procedure Joint(aFrame: PtrInt; out aToken, aDuration: integer); override;
    procedure SaveNet(out aNet: TSingleDynArray); override;
    procedure LoadNet(const aNet: TSingleDynArray); override;
  public
    /// varies the answers
    Seed: integer;
    /// Joint raises EInferError on this frame (-1: never)
    FailFrame: PtrInt;
    /// the tokens Predict saw and the frames Joint saw, in order
    Predicted, Frames: TIntegerDynArray;
    /// forget Predicted and Frames
    procedure ClearLog;
  end;

const
  // a second word of the dependent networks
  S_WORD2 = 8;

procedure TDependentGreedy.Predict(aToken: integer);
begin
  fLast := aToken;
  inc(fCount);
  SetLength(Predicted, length(Predicted) + 1);
  Predicted[high(Predicted)] := aToken;
end;

procedure TDependentGreedy.Joint(aFrame: PtrInt; out aToken, aDuration: integer);
var
  h: Int64;
begin
  if aFrame = FailFrame then
    EInferError.RaiseUtf8('TDependentGreedy: frame %', [aFrame]);
  SetLength(Frames, length(Frames) + 1);
  Frames[high(Frames)] := aFrame;
  h := (Int64(aFrame) * 7919 + Int64(fLast) * 104729 + Int64(fCount) * 1299709 +
    Int64(Seed) * 15485863) mod 1000;
  if h < 6 then
  begin
    aToken := S_EOS;
    aDuration := 1;
  end
  else if h < 400 then
  begin
    aToken := S_WORD + h and 1;      // 7 or 8
    aDuration := (h shr 1) mod 3;    // 0 (stays), 1 or 2
  end
  else
  begin
    aToken := S_BLANK;
    aDuration := h mod 5;            // 0 (advances 1) to 4
  end;
end;

procedure TDependentGreedy.SaveNet(out aNet: TSingleDynArray);
begin
  SetLength(aNet, 2);
  aNet[0] := fLast;
  aNet[1] := fCount;
end;

procedure TDependentGreedy.LoadNet(const aNet: TSingleDynArray);
begin
  if aNet = nil then
  begin
    fLast := 0;
    fCount := 0;
  end
  else
  begin
    fLast := Trunc(aNet[0]);
    fCount := Trunc(aNet[1]);
  end;
end;

procedure TDependentGreedy.ClearLog;
begin
  Predicted := nil;
  Frames := nil;
end;

type
  /// only the configuration of a folder: LoadConfig without the tensors
  TParakeetConfigProbe = class(TParakeetWeights)
  protected
    procedure LoadWeights; override;
  public
    constructor CreateConfig(const aFolder: TFileName);
  end;

procedure TParakeetConfigProbe.LoadWeights;
begin
end;

constructor TParakeetConfigProbe.CreateConfig(const aFolder: TFileName);
begin
  // no inherited Create: it would map model.safetensors
  LoadConfig(IncludeTrailingPathDelimiter(aFolder));
end;

// aText without its <|...|> markers: what our rule gives where the processor
// prints a control token that is not special
function StripMarkers(const aText: RawUtf8): RawUtf8;
var
  i, j: PtrInt;
begin
  result := aText;
  repeat
    i := PosEx('<|', result);
    if i = 0 then
      break;
    j := PosEx('|>', result, i + 2);
    if j = 0 then
      break;
    delete(result, i, j + 2 - i);
  until false;
end;

function IntsText(const aValues: array of integer; aCount: PtrInt = -1): RawUtf8;
var
  i: PtrInt;
begin
  if (aCount < 0) or (aCount > length(aValues)) then
    aCount := length(aValues);
  result := '';
  for i := 0 to aCount - 1 do
    result := FormatUtf8('%%%', [result, ',', aValues[i]]);
  if result <> '' then
    delete(result, 1, 1);
end;


{ TTestInferParakeet }

destructor TTestInferParakeet.Destroy;
begin
  fRef.Free;
  inherited Destroy;
end;

function TTestInferParakeet.RefName: RawUtf8;
begin
  result := 'asr-parakeet';
end;

function TTestInferParakeet.ModelName: RawUtf8;
begin
  result := 'parakeet-tdt-0.6b-v3';
end;

function TTestInferParakeet.HubName: RawUtf8;
begin
  result := 'nvidia/parakeet-tdt-0.6b-v3';
end;

function TTestInferParakeetUltra.RefName: RawUtf8;
begin
  result := 'asr-parakeet-ultra';
end;

function TTestInferParakeetUltra.ModelName: RawUtf8;
begin
  result := 'parakeet-ultra';
end;

function TTestInferParakeetUltra.HubName: RawUtf8;
begin
  result := 'moondream/parakeet-ultra';
end;

function TTestInferParakeet.Ready: boolean;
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

function TTestInferParakeet.ClipFolder: TFileName;
begin
  // tests/data/infer-ref/asr-parakeet/ -> tests/data/asr/
  result := ExtractFilePath(ExcludeTrailingPathDelimiter(ExtractFilePath(
    ExcludeTrailingPathDelimiter(FindInferRefDir(RefName))))) +
    'asr' + PathDelim;
end;

function TTestInferParakeet.ConfigValue(const aPart, aName: RawUtf8): PtrInt;
var
  part: PDocVariantData;
  v: integer;
  i: PtrInt;
begin
  result := -2;
  if (fRef = nil) or
     not fRef.Manifest^.O['config']^.GetAsDocVariant(aPart, part) then
    exit;
  i := part^.GetValueIndex(aName);
  if i < 0 then
    exit;
  // null (no end token) is -1: GetAsInteger would give 0 for it
  if VarIsEmptyOrNull(part^.Values[i]) then
    result := -1
  else if part^.GetAsInteger(aName, v) then
    result := v;
end;

function TTestInferParakeet.ModelFolder(const aWhat: RawUtf8): TFileName;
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
    AddConsole(FormatString('SKIP %: no vendor/models/% (Hugging Face %, ' +
      'revision in tests/data/infer-ref/%)', [aWhat, ModelName, HubName,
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

function TTestInferParakeet.ShapeIs(const aName: RawUtf8;
  aRows, aCols: PtrInt): boolean;
var
  t: PInferRefTensor;
begin
  t := fRef.Tensor(aName);
  result := (t <> nil) and (length(t^.Shape) = 2) and (t^.Shape[0] = aRows) and
    (t^.Shape[1] = aCols);
end;

procedure TTestInferParakeet.KeepShaped(const aName: RawUtf8;
  aValues: PSingleArray; aRows, aCols: PtrInt);
var
  cols: PtrInt;
begin
  cols := ConfigValue('encoder', 'hidden');
  if aName = 'projected' then
    cols := ConfigValue('decoder', 'hidden');
  if (aRows = fExpectRows) and (aCols = cols) then
    KeepState(aName, aValues, aRows, aCols)
  else
    fBadShapes := FormatUtf8('% %=%x%', [fBadShapes, aName, aRows, aCols]);
end;

function TTestInferParakeet.KnownCases(out aCases: PDocVariantData): boolean;
const
  NAMES: array[0..2] of RawUtf8 = ('de_short', 'de_long', 'de_cut');
var
  i, j, seen: PtrInt;
begin
  aCases := fRef.Manifest^.A['cases'];
  result := CheckUtf8(aCases^.Count = length(NAMES), 'cases: %', [aCases^.Count]);
  if not result then
    exit;
  for i := 0 to high(NAMES) do
  begin
    seen := 0;
    for j := 0 to aCases^.Count - 1 do
      if _Safe(aCases^.Values[j])^.U['name'] = NAMES[i] then
        inc(seen);
    if not CheckUtf8(seen = 1, 'case %: % times', [NAMES[i], seen]) then
      result := false;
  end;
end;

function TTestInferParakeet.OurFeatures(aCase: PDocVariantData;
  out aFeatures: TSingleDynArray; out aFrames, aValid: PtrInt): boolean;
var
  cfg: TInferMelConfig;
  fe: TInferMelFrontEnd;
  samples: TSingleDynArray;
  rate, channels: integer;
  aClip, want: RawUtf8;
  cut: PtrInt;
begin
  result := false;
  aFrames := 0;
  aValid := 0;
  aClip := aCase^.U['clip'];
  cut := aCase^.I['cut_samples']; // null: the whole clip
  want := fRef.Manifest^.O['clips']^.U[aClip];
  // the very file of the reference
  if not CheckUtf8(IdemPropNameU(HashFileSha256(ClipFolder +
     Utf8ToString(aClip)), want), '% is the clip of the reference', [aClip]) then
    exit;
  InferWavLoad(ClipFolder + Utf8ToString(aClip), samples, rate, channels);
  if not CheckUtf8((rate = 16000) and (channels = 1) and (cut >= 0) and
     (cut <= length(samples)), '% at % Hz, % channel(s), cut to %',
     [aClip, rate, channels, cut]) then
    exit;
  if cut > 0 then
    SetLength(samples, cut);
  InferMelConfigParakeet(cfg);
  fe := TInferMelFrontEnd.Create(cfg);
  try
    fe.Compute(pointer(samples), length(samples), aFeatures, aFrames, aValid);
  finally
    fe.Free;
  end;
  result := true;
end;

procedure TTestInferParakeet.ParakeetFeatures;
var
  cases, c: PDocVariantData;
  i, frames, valid, n: PtrInt;
  name: RawUtf8;
  feat: TSingleDynArray;
  ref: PSingleArray;
  cmp: TInferCompare;
begin
  if not Ready or not KnownCases(cases) then
    exit;
  for i := 0 to cases^.Count - 1 do
  begin
    c := _Safe(cases^.Values[i]);
    name := c^.U['name'];
    if not OurFeatures(c, feat, frames, valid) then
      continue;
    // the frame counts of the processor: every frame of the centred STFT,
    // the last one padding
    CheckUtf8((valid = c^.I['valid_frames']) and (frames = c^.I['frames']) and
      (c^.I['samples'] div 160 = valid), '% frames: % valid of %',
      [name, valid, frames]);
    if not CheckUtf8(ShapeIs(name + '/features', frames, 128) and
       (length(feat) = frames * 128), '% features: % values', [name,
       length(feat)]) then
      continue;
    ref := fRef.F32(name + '/features', n);
    cmp := InferCompare(pointer(feat), ref, n, 1e-4, 1e-4);
    CheckUtf8(InferCompareOk(cmp), '% features: %', [name, InferCompareText(cmp)]);
    AddConsole(FormatString('Parakeet features of %: %', [name,
      InferCompareText(cmp)]));
  end;
end;

procedure TTestInferParakeet.ParakeetEncoder;
var
  dir: TFileName;
  enc: TParakeetEncoder;
  cases, c, dumped: PDocVariantData;
  name, stage: RawUtf8;
  feats: PSingleArray;
  i, s, n, l, frames, valid, rows, total, compared, cols: PtrInt;
  atol: double;
  required, projOk: boolean;
  ref: PSingleArray;
  projected, ours, feat: TSingleDynArray;
  cmp: TInferCompare;
  stages: array[0..4] of RawUtf8;
  timer: TPrecisionTimer;
begin
  dir := ModelFolder('Parakeet encoder');
  if dir = '' then
    exit;
  enc := TParakeetEncoder.Create(dir, fFast);
  try
    CheckUtf8((enc.Config.Hidden = ConfigValue('encoder', 'hidden')) and
      (enc.Config.Layers = ConfigValue('encoder', 'layers')) and
      (enc.Config.Heads = ConfigValue('encoder', 'heads')) and
      (enc.Config.Ffn = ConfigValue('encoder', 'intermediate')) and
      (enc.Config.ConvKernel = ConfigValue('encoder', 'conv_kernel')) and
      (enc.Config.SubChannels = ConfigValue('encoder', 'subsampling_channels')) and
      (1 shl enc.Config.SubStages = ConfigValue('encoder', 'subsampling_factor')) and
      (enc.Config.SubFreq = 16) and
      (enc.Config.DecoderHidden = ConfigValue('decoder', 'hidden')) and
      (enc.Config.Vocab = ConfigValue('decoder', 'vocab')) and
      (enc.Config.Blank = ConfigValue('decoder', 'blank')),
      'encoder config: hidden %, layers %', [enc.Config.Hidden, enc.Config.Layers]);
    // the stages the reference keeps: the subsampled rows, three layers (named
    // as Encode names them) and the projected rows
    dumped := fRef.Manifest^.A['dump_layers'];
    if not CheckUtf8(dumped^.Count = 3, 'dump_layers: %', [dumped^.Count]) then
      exit;
    stages[0] := 'subsampling';
    for i := 0 to 2 do
    begin
      n := VariantToIntegerDef(dumped^.Values[i], -1);
      // first, middle and last layer, as the generator picks them
      case i of
        0:
          l := 0;
        1:
          l := enc.Config.Layers div 2 - 1;
      else
        l := enc.Config.Layers - 1;
      end;
      CheckUtf8(n = l, 'dump_layers[%] = %, % expected', [i, n, l]);
      if n < 10 then
        stages[i + 1] := FormatUtf8('layer0%', [n])
      else
        stages[i + 1] := FormatUtf8('layer%', [n]);
    end;
    stages[4] := 'projected';
    if not KnownCases(cases) then
      exit;
    for i := 0 to cases^.Count - 1 do
    begin
      c := _Safe(cases^.Values[i]);
      name := c^.U['name'];
      feats := fRef.F32(name + '/features', n);
      frames := c^.I['frames'];
      valid := c^.I['valid_frames'];
      rows := c^.I['encoder_valid'];
      // the reference keeps every encoder row, the padded ones past rows
      // included; Encode gives the valid ones, so only they are compared
      total := c^.I['encoder_frames'];
      // the shapes first: everything below indexes by them
      if not CheckUtf8(ShapeIs(name + '/features', frames, enc.Config.MelBins) and
         (n = enc.Config.MelBins * frames) and (valid > 0) and
         (valid <= frames) and (enc.RowCount(valid) = rows) and
         (enc.RowCount(frames) = total) and (rows <= total),
         '% features: % values, % valid of % frames, % of % rows',
         [name, n, valid, frames, rows, total]) then
        continue;
      // the cut case is the one with a padded row
      CheckUtf8((name = 'de_cut') = (rows < total), '% padded rows: % of %',
        [name, rows, total]);
      fNames := nil;
      fStates := nil;
      fExpectRows := rows;
      fBadShapes := '';
      timer.Start;
      enc.Encode(feats, frames, valid, projected, KeepShaped);
      CheckUtf8(fBadShapes = '', '% states of another shape:%', [name, fBadShapes]);
      AddConsole(FormatString('Parakeet encoder of %: % rows in %', [name, rows,
        timer.Stop]));
      if not CheckUtf8(length(projected) = rows * enc.Config.DecoderHidden,
         '% rows: %', [name, length(projected)]) then
        continue;
      compared := 0;
      projOk := false;
      for s := 0 to high(stages) do
      begin
        if s = high(stages) then
        begin
          stage := name + '/projected';
          cols := enc.Config.DecoderHidden;
        end
        else
        begin
          stage := name + '/encoder/' + stages[s];
          cols := enc.Config.Hidden;
        end;
        // the short clip keeps every stage, the others the subsampled rows,
        // the last layer and the projected rows
        required := (name = 'de_short') or (s = 0) or (s >= high(stages) - 1);
        if fRef.IndexOf(stage) < 0 then
        begin
          CheckUtf8(not required, '% missing', [stage]);
          continue;
        end;
        ref := fRef.F32(stage, n);
        if not CheckUtf8(ShapeIs(stage, total, cols) and (State(stages[s]) <> nil),
           '% %: % values', [name, stages[s], n]) then
          continue;
        if s = high(stages) then
          projOk := true;
        inc(compared);
        // the subsampled rows reach about 7300 (rms 370): a value near 0 there is
        // the difference of large terms in a float sum of 4096 products, 0.01 off
        // (measured: 0.0103 on de_long) - the layers norm them back to about 1
        atol := 1e-3;
        if s = 0 then
          atol := 5e-2;
        cmp := InferCompare(State(stages[s]), ref, rows * cols, atol, 1e-3);
        CheckUtf8(InferCompareOk(cmp), '% %: %', [name, stages[s],
          InferCompareText(cmp)]);
        AddConsole(FormatString('Parakeet encoder % %: %', [name, stages[s],
          InferCompareText(cmp)]));
      end;
      CheckUtf8(compared >= 2, '% stages compared', [compared]);
      // the projected rows of the reference are the shape checked above
      if not projOk then
        continue;
      // the whole way from the WAV file: our features, the same rows
      if not OurFeatures(c, feat, frames, valid) or
         not CheckUtf8((frames = c^.I['frames']) and (valid = c^.I['valid_frames']),
           '% our frames', [name]) then
        continue;
      enc.Encode(pointer(feat), frames, valid, ours);
      if not CheckUtf8(length(ours) = length(projected), '% our rows', [name]) then
        continue;
      ref := fRef.F32(name + '/projected', n);
      cmp := InferCompare(pointer(ours), ref, rows * enc.Config.DecoderHidden,
        1e-3, 1e-3);
      CheckUtf8(InferCompareOk(cmp), '% from the WAV: %', [name,
        InferCompareText(cmp)]);
      AddConsole(FormatString('Parakeet encoder % from the WAV: %', [name,
        InferCompareText(cmp)]));
    end;
  finally
    enc.Free;
  end;
end;


// the relative attention in double, straight from its definition
procedure NaiveAttention(q, k, v, p: PSingleArray; n, heads, d: PtrInt;
  u, bv: PSingleArray; out aOut: TDoubleDynArray);
var
  hd, i, j, e, w: PtrInt;
  sc: TDoubleDynArray;
  m, sum, a: double;
begin
  w := heads * d;
  aOut := nil;
  SetLength(aOut, n * w);
  SetLength(sc, n);
  for hd := 0 to heads - 1 do
    for i := 0 to n - 1 do
    begin
      m := -1e300;
      for j := 0 to n - 1 do
      begin
        a := 0;
        for e := 0 to d - 1 do
          // row n - 1 - (i - j) of the table holds position i - j
          a := a + (q^[i * w + hd * d + e] + u^[hd * d + e]) * k^[j * w + hd * d + e] +
            (q^[i * w + hd * d + e] + bv^[hd * d + e]) *
            p^[(n - 1 - (i - j)) * w + hd * d + e];
        sc[j] := a / Sqrt(d);
        if sc[j] > m then
          m := sc[j];
      end;
      sum := 0;
      for j := 0 to n - 1 do
      begin
        sc[j] := Exp(sc[j] - m);
        sum := sum + sc[j];
      end;
      for e := 0 to d - 1 do
      begin
        a := 0;
        for j := 0 to n - 1 do
          a := a + sc[j] / sum * v^[j * w + hd * d + e];
        aOut[i * w + hd * d + e] := a;
      end;
    end;
end;

procedure TTestInferParakeet.ParakeetRelativeAttention;
var
  q, k, v, p, u, bv, y: TSingleDynArray;
  want: TDoubleDynArray;
  n, w, i, j, e: PtrInt;
  seed: cardinal;
  worst, d: double;

  function Next: single;
  begin
    seed := seed * 1664525 + 1013904223;
    result := (integer(seed shr 8) and $ffff) / 32768 - 1;
  end;

begin
  // three frames, one head of 4: no content (q = k = 0), the position term
  // alone - the table row of position x holds 10 x in its first value, the
  // position bias picks it, value j is the unit vector j: query i weighs key
  // j by softmax over j of 10 (i - j) / 2
  n := 3;
  w := 4;
  SetLength(q, n * w);
  SetLength(k, n * w);
  SetLength(v, n * w);
  SetLength(p, (2 * n - 1) * w);
  SetLength(u, w);
  SetLength(bv, w);
  SetLength(y, n * w);
  for j := 0 to n - 1 do
    v[j * w + j] := 1;
  for i := 0 to 2 * n - 2 do
    p[i * w] := 10 * (n - 1 - i); // row i: position n - 1 - i
  bv[0] := 1;
  ParakeetAttention(fFast, pointer(q), pointer(k), pointer(v), pointer(p), n, 1, w,
    pointer(u), pointer(bv), pointer(y));
  NaiveAttention(pointer(q), pointer(k), pointer(v), pointer(p), n, 1, w,
    pointer(u), pointer(bv), want);
  worst := 0;
  for i := 0 to n * w - 1 do
  begin
    // a NaN never compares greater: count it as the worst
    if IsNonFiniteSingle(y[i]) then
      d := 1e30
    else
      d := Abs(y[i] - want[i]);
    if d > worst then
      worst := d;
  end;
  CheckUtf8(worst < 1e-6, 'three frames: %', [worst]);
  // key 0 weighs most for the first and the last query: 5 (i - j) falls
  // with j; the reverse shift (j - i) would favour key 2
  Check((y[2 * w + 0] > 0.99) and (y[0 * w + 0] > 0.99), 'i - j, not j - i');
  // 70 frames (a block of 64 query rows and one of 6), two heads of 8, values
  // of a fixed sequence
  n := 70;
  w := 16;
  seed := 12345;
  SetLength(q, n * w);
  SetLength(k, n * w);
  SetLength(v, n * w);
  SetLength(p, (2 * n - 1) * w);
  SetLength(u, w);
  SetLength(bv, w);
  SetLength(y, n * w);
  for i := 0 to n * w - 1 do
  begin
    q[i] := Next;
    k[i] := Next;
    v[i] := Next;
  end;
  for i := 0 to (2 * n - 1) * w - 1 do
    p[i] := Next;
  for e := 0 to w - 1 do
  begin
    u[e] := Next;
    bv[e] := Next;
  end;
  ParakeetAttention(fFast, pointer(q), pointer(k), pointer(v), pointer(p), n, 2, 8,
    pointer(u), pointer(bv), pointer(y));
  NaiveAttention(pointer(q), pointer(k), pointer(v), pointer(p), n, 2, 8,
    pointer(u), pointer(bv), want);
  worst := 0;
  for i := 0 to n * w - 1 do
  begin
    // a NaN never compares greater: count it as the worst
    if IsNonFiniteSingle(y[i]) then
      d := 1e30
    else
      d := Abs(y[i] - want[i]);
    if d > worst then
      worst := d;
  end;
  CheckUtf8(worst < 1e-5, '70 frames: %', [worst]);
end;

procedure TTestInferParakeet.ParakeetGreedyCorners;
var
  g: TScriptedGreedy;
  st: TParakeetSteps;
  script: TIntegerDynArray;
  i: PtrInt;
begin
  g := TScriptedGreedy.Create;
  try
    // nothing to read: no step, the decoder never runs
    g.Run([S_WORD, 1], 0, 100, st);
    Check((st.Count = 0) and (g.Predicted = nil) and (g.Frames = nil), 'no rows');
    // the start from the zero state; blanks keep the decoder's output, a word
    // runs it again; a blank of duration 0 advances one row
    g.Run([S_BLANK, 0, S_BLANK, 2, S_WORD, 1, S_BLANK, 1], 5, 100, st);
    CheckUtf8(IntsText(g.Predicted) = '9,7', 'predicted %', [IntsText(g.Predicted)]);
    CheckUtf8((IntsText(st.Tokens) = '9,9,7,9') and
      (IntsText(st.Durations) = '1,2,1,1') and (IntsText(st.Frames) = '0,1,3,4'),
      'blanks: % / % / %', [IntsText(st.Tokens), IntsText(st.Durations),
      IntsText(st.Frames)]);
    // ten words of duration 0 stay on row 0: no limit of tokens per row
    SetLength(script, 22);
    for i := 0 to 9 do
    begin
      script[2 * i] := S_WORD;
      script[2 * i + 1] := 0;
    end;
    script[20] := S_BLANK;
    script[21] := 1;
    g.Run(script, 2, 100, st);
    CheckUtf8((st.Count = 12) and (IntsText(st.Frames) = '0,0,0,0,0,0,0,0,0,0,0,1') and
      (length(g.Predicted) = 11), 'chain of 0: % steps, frames %, % predicted',
      [st.Count, IntsText(st.Frames), length(g.Predicted)]);
    // the steps and the start token stop at the maximum length
    g.Run(script, 2, 8, st);
    CheckUtf8((st.Count = 7) and (IntsText(st.Frames) = '0,0,0,0,0,0,0'),
      'max length: % steps', [st.Count]);
    // a last duration past the valid rows ends the search, the decoder does
    // not run for its word
    g.Run([S_WORD, 4], 2, 100, st);
    CheckUtf8((st.Count = 1) and (IntsText(st.Durations) = '4') and
      (IntsText(g.Predicted) = '9'), 'past the end: % steps, predicted %',
      [st.Count, IntsText(g.Predicted)]);
    // the end token ends the search on its step
    g.Run([S_WORD, 1, S_EOS, 1], 10, 100, st);
    CheckUtf8((IntsText(st.Tokens) = '7,3') and (IntsText(g.Frames) = '0,1'),
      'end token: %', [IntsText(st.Tokens)]);
    // no end token (Parakeet Ultra): id 3 is a token like any other
    g.Run([S_WORD, 1, S_EOS, 1, S_WORD, 1], 10, 100, st, -1);
    CheckUtf8((st.Count = 10) and (IntsText(st.Tokens, 3) = '7,3,7'),
      'no end token: %', [IntsText(st.Tokens)]);
    // a word of duration 0 at the last row: the decoder runs, the search goes on
    g.Run([S_WORD, 0, S_BLANK, 1], 1, 100, st);
    CheckUtf8((IntsText(st.Tokens) = '7,9') and (IntsText(st.Frames) = '0,0') and
      (IntsText(g.Predicted) = '9,7'), 'last row: % / %', [IntsText(st.Tokens),
      IntsText(g.Predicted)]);
  finally
    g.Free;
  end;
end;

function StepsText(const aSteps: TParakeetSteps; aFrom: PtrInt = 0): RawUtf8;
var
  i: PtrInt;
begin
  result := '';
  for i := aFrom to aSteps.Count - 1 do
    result := FormatUtf8('%%:%@% ', [result, aSteps.Tokens[i],
      aSteps.Durations[i], aSteps.Frames[i]]);
end;

function StateText(const aState: TParakeetState): RawUtf8;
var
  i: PtrInt;
begin
  result := FormatUtf8('row % length % last % pending % text % stop %', [
    aState.NextRow, aState.Length, aState.LastRow, aState.Pending,
    aState.TextTokens, ord(aState.Stop)]);
  for i := 0 to high(aState.Net) do
    result := FormatUtf8('% %', [result, IntToHex(PCardinal(@aState.Net[i])^, 8)]);
end;

procedure ClearSteps(out aSteps: TParakeetSteps);
begin
  aSteps.Count := 0;
  aSteps.Tokens := nil;
  aSteps.Durations := nil;
  aSteps.Frames := nil;
end;

procedure TTestInferParakeet.ParakeetResumable;
const
  ROWS = 24;
var
  g: TDependentGreedy;
  sg: TScriptedGreedy;
  rules: TParakeetRules;
  st, one: TParakeetState;
  steps, oneSteps, tent: TParakeetSteps;
  copy_: TParakeetState;
  onePred, oneFrames, durations: TIntegerDynArray;
  text: TBooleanDynArray;
  seed, variant, s, r, predCount, frameCount, bad, jumps, chains,
    laterBudget: PtrInt;
  stops: array[TParakeetStop] of PtrInt;
  before: RawUtf8;
  net: pointer;
  k: TParakeetStop;
begin
  SetLength(durations, 5);
  for s := 0 to 4 do
    durations[s] := s;
  SetLength(text, 10);
  text[S_WORD] := true;
  text[S_WORD2] := true;
  FillCharFast(stops, SizeOf(stops), 0);
  bad := 0;
  jumps := 0;
  chains := 0;
  laterBudget := 0;
  g := TDependentGreedy.Create;
  try
    for variant := 0 to 4 do
      for seed := 0 to 99 do
      begin
        rules.Durations := durations;
        rules.Blank := S_BLANK;
        rules.Start := S_BLANK;
        rules.Eos := S_EOS;
        rules.MaxLength := 0;
        rules.RowBudget := 0;
        rules.Text := nil;
        rules.MaxNewTokens := 0;
        case variant of
          0:
            rules.MaxLength := 200;
          1:
            rules.RowBudget := 2;   // the per-row budget is reached
          2:
            begin
              rules.Eos := -1;      // id 3 an ordinary token
              rules.Text := text;
              rules.MaxNewTokens := 5;
              rules.MaxLength := 200;
            end;
          3:
            begin
              rules.RowBudget := 3;
              rules.Text := text;
              rules.MaxNewTokens := 8;
            end;
          4:
            rules.MaxLength := 12 + seed mod 7; // reached on a later row
        end;
        g.Seed := seed;
        g.FailFrame := -1;
        // the search in one call
        g.ClearLog;
        TParakeetGreedy.Start(rules, one);
        ClearSteps(oneSteps);
        g.Resume(one, ROWS, true, rules, oneSteps);
        inc(stops[one.Stop]);
        onePred := g.Predicted;
        oneFrames := g.Frames;
        // the offline length bound reached on a later row (variant 4)
        if (variant = 4) and (one.Stop = pstBudget) and (one.LastRow > 0) and
           (one.Length = rules.MaxLength) then
          inc(laterBudget);
        for r := 0 to oneSteps.Count - 1 do
        begin
          if oneSteps.Durations[r] = 4 then
            inc(jumps);
          if (oneSteps.Durations[r] = 0) and (oneSteps.Tokens[r] <> S_BLANK) then
            inc(chains);
        end;
        // split once at every row, with an empty continuation and a tentative
        // copy run to the end in between
        for s := 0 to ROWS do
        begin
          g.ClearLog;
          TParakeetGreedy.Start(rules, st);
          ClearSteps(steps);
          g.Resume(st, s, false, rules, steps);
          net := pointer(st.Net);
          before := StateText(st);
          predCount := length(g.Predicted);
          frameCount := length(g.Frames);
          g.Resume(st, s, false, rules, steps); // no new rows: nothing
          if (StateText(st) <> before) or (pointer(st.Net) <> net) or
             (length(g.Predicted) <> predCount) or
             (length(g.Frames) <> frameCount) then
            inc(bad);
          // the tentative copy: its own steps, the state untouched
          copy_ := st;
          ClearSteps(tent);
          g.Resume(copy_, ROWS, true, rules, tent);
          if (StateText(st) <> before) or
             (StepsText(tent) <> StepsText(oneSteps, steps.Count)) or
             (StateText(copy_) <> StateText(one)) then
            inc(bad);
          SetLength(g.Predicted, predCount); // the copy's calls not counted
          SetLength(g.Frames, frameCount);
          g.Resume(st, ROWS, true, rules, steps);
          if (StepsText(steps) <> StepsText(oneSteps)) or
             (StateText(st) <> StateText(one)) or
             (IntsText(g.Predicted) <> IntsText(onePred)) or
             (IntsText(g.Frames) <> IntsText(oneFrames)) then
            inc(bad);
        end;
        // paused at every row
        g.ClearLog;
        TParakeetGreedy.Start(rules, st);
        ClearSteps(steps);
        for s := 1 to ROWS - 1 do
          g.Resume(st, s, false, rules, steps);
        g.Resume(st, ROWS, true, rules, steps);
        if (StepsText(steps) <> StepsText(oneSteps)) or
           (StateText(st) <> StateText(one)) or
           (IntsText(g.Predicted) <> IntsText(onePred)) or
           (IntsText(g.Frames) <> IntsText(oneFrames)) then
          inc(bad);
        // an exception leaves the state as it was; the search then goes on
        // as one call
        if (oneSteps.Count > 2) and
           (oneSteps.Frames[oneSteps.Count - 1] > oneSteps.Frames[1]) then
        begin
          TParakeetGreedy.Start(rules, st);
          ClearSteps(steps);
          g.Resume(st, oneSteps.Frames[1] + 1, false, rules, steps);
          before := StateText(st);
          r := steps.Count;
          g.FailFrame := oneSteps.Frames[oneSteps.Count - 1];
          try
            g.Resume(st, ROWS, true, rules, steps);
            inc(bad);
          except
            on EInferError do
              if (StateText(st) <> before) or (steps.Count <> r) then
                inc(bad);
          end;
          g.FailFrame := -1;
          g.Resume(st, ROWS, true, rules, steps);
          if (StepsText(steps) <> StepsText(oneSteps)) or
             (StateText(st) <> StateText(one)) then
            inc(bad);
        end;
        // an ended search does nothing more, also one that reached its rows
        g.ClearLog;
        before := StateText(one);
        g.Resume(one, ROWS + 10, true, rules, oneSteps);
        if (StateText(one) <> before) or (g.Predicted <> nil) or
           (g.Frames <> nil) then
          inc(bad);
        // the token limit: exactly MaxNewTokens tokens give text
        if (one.Stop = pstTokens) and (one.TextTokens <> rules.MaxNewTokens) then
          inc(bad);
      end;
  finally
    g.Free;
  end;
  CheckUtf8(bad = 0, 'resumable search: % splits differ from one call', [bad]);
  // every end met, and splits inside jumps and chains of duration 0
  for k := pstRows to high(TParakeetStop) do
    CheckUtf8(stops[k] > 0, 'stop % never met', [ord(k)]);
  CheckUtf8((jumps > 0) and (chains > 0) and (laterBudget > 0),
    'jumps of 4 %, chains %, length bounds past row 0 %', [jumps, chains, laterBudget]);
  AddConsole(FormatString('resumable search: % rows end, % end token, % budget, ' +
    '% token limit; % length bounds past row 0; % jumps of 4, % words of duration 0', [
    stops[pstRows], stops[pstEnd], stops[pstBudget], stops[pstTokens], laterBudget,
    jumps, chains]));
  // the end token never gives text: with a limit of one text token, a word
  // and the end token end on the end token
  SetLength(text, 10);
  text[S_EOS] := true;
  rules.Text := text;
  rules.MaxNewTokens := 1;
  rules.MaxLength := 0;
  rules.RowBudget := 0;
  rules.Eos := S_EOS;
  sg := TScriptedGreedy.Create;
  try
    SetLength(sg.Script, 4);
    sg.Script[0] := S_WORD;
    sg.Script[1] := 1;
    sg.Script[2] := S_EOS;
    sg.Script[3] := 1;
    sg.Next := 0;
    TParakeetGreedy.Start(rules, st);
    ClearSteps(steps);
    sg.Resume(st, 10, true, rules, steps);
    CheckUtf8((st.Stop = pstEnd) and (st.TextTokens = 1) and (steps.Count = 2),
      'end token after the last text token: stop %, % text, % steps',
      [ord(st.Stop), st.TextTokens, steps.Count]);
  finally
    sg.Free;
  end;
  // the per-row budget: three blanks, then words of duration 0 on row 3 -
  // before a step on row 3 the steps and the start token must be fewer than
  // 2 * 4, so the fifth word is refused and the search ends on row 3
  rules.Text := nil;
  rules.MaxNewTokens := 0;
  rules.RowBudget := 2;
  sg := TScriptedGreedy.Create;
  try
    SetLength(sg.Script, 2 * 10);
    for s := 0 to 9 do
      if s < 3 then
      begin
        sg.Script[2 * s] := S_BLANK;
        sg.Script[2 * s + 1] := 1;
      end
      else
      begin
        sg.Script[2 * s] := S_WORD;
        sg.Script[2 * s + 1] := 0;
      end;
    sg.Next := 0;
    TParakeetGreedy.Start(rules, st);
    ClearSteps(steps);
    sg.Resume(st, 10, true, rules, steps);
    CheckUtf8((st.Stop = pstBudget) and (st.Length = 8) and (st.LastRow = 3) and
      (st.NextRow = 3) and (steps.Count = 7), 'per-row budget: stop %, length %, ' +
      'last row %, % steps', [ord(st.Stop), st.Length, st.LastRow, steps.Count]);
  finally
    sg.Free;
  end;
  rules.RowBudget := 0;
  // a start token below 0 is refused
  rules.Start := -1;
  try
    TParakeetGreedy.Start(rules, st);
    Check(false, 'start token -1');
  except
    on EInferError do
      Check(true);
  end;
  rules.Start := S_BLANK;
  // CutFloor: at least one row, past the last step, at least NextRow
  TParakeetGreedy.Start(rules, st);
  Check(ParakeetCutFloor(st) = 1, 'cut floor at the start');
  st.NextRow := 3;
  st.LastRow := 3; // a word of duration 0 on row 3
  Check(ParakeetCutFloor(st) = 4, 'cut floor after a chain');
  st.NextRow := 7;
  st.LastRow := 3; // a jump of 4
  Check(ParakeetCutFloor(st) = 7, 'cut floor after a jump');
end;

procedure TTestInferParakeet.ParakeetResumableRows;
var
  dir: TFileName;
  dec: TParakeetDecoder;
  search: TParakeetSearch;
  cases, c: PDocVariantData;
  name: RawUtf8;
  i, n, rows, frames, s, bad, tentBad: PtrInt;
  projected: PSingleArray;
  ref, steps, tent: TParakeetSteps;
  rules: TParakeetRules;
  one, st, copy_: TParakeetState;
  zero: TSingleDynArray;
  timer: TPrecisionTimer;
begin
  dir := ModelFolder('Parakeet resumable search');
  if dir = '' then
    exit;
  dec := TParakeetDecoder.Create(dir, fFast);
  search := TParakeetSearch.Create(dec);
  try
    if not KnownCases(cases) then
      exit;
    dec.StreamRules(rules);
    for i := 0 to cases^.Count - 1 do
    begin
      c := _Safe(cases^.Values[i]);
      name := c^.U['name'];
      rows := c^.I['encoder_valid'];
      frames := c^.I['frames'];
      projected := fRef.F32(name + '/projected', n);
      if not CheckUtf8(n >= rows * dec.Config.DecoderHidden, '% projected', [name]) then
        continue;
      timer.Start;
      dec.Decode(projected, rows, frames, ref);
      // one call with the stream's rules (the per-row budget not reached)
      search.SetRows(projected, 0, rows);
      TParakeetGreedy.Start(rules, one);
      ClearSteps(steps);
      search.Resume(one, rows, true, rules, steps);
      CheckUtf8((StepsText(steps) = StepsText(ref)) and (one.Stop in [pstRows, pstEnd]),
        '% one call: % steps of %, stop %', [name, steps.Count, ref.Count,
        ord(one.Stop)]);
      // split once at every row, a tentative copy run to the end at the split
      bad := 0;
      tentBad := 0;
      for s := 1 to rows - 1 do
      begin
        TParakeetGreedy.Start(rules, st);
        ClearSteps(steps);
        search.Resume(st, s, false, rules, steps);
        copy_ := st;
        ClearSteps(tent);
        search.Resume(copy_, rows, true, rules, tent);
        if (StepsText(tent) <> StepsText(ref, steps.Count)) or
           (StateText(copy_) <> StateText(one)) then
          inc(tentBad);
        search.Resume(st, rows, true, rules, steps);
        if (StepsText(steps) <> StepsText(ref)) or
           (StateText(st) <> StateText(one)) then
          inc(bad);
      end;
      CheckUtf8(bad = 0, '% split at every row: % differ', [name, bad]);
      CheckUtf8(tentBad = 0, '% tentative copies: % differ', [name, tentBad]);
      // paused at every row, with the rows of each pause only up to it: a
      // step never reads a row it was not given
      TParakeetGreedy.Start(rules, st);
      ClearSteps(steps);
      for s := 1 to rows - 1 do
      begin
        search.SetRows(projected, 0, s);
        search.Resume(st, s, false, rules, steps);
      end;
      search.SetRows(projected, 0, rows);
      search.Resume(st, rows, true, rules, steps);
      CheckUtf8((StepsText(steps) = StepsText(ref)) and
        (StateText(st) = StateText(one)), '% paused at every row', [name]);
      AddConsole(FormatString('Parakeet resumable search of %: % rows, % steps, %',
        [name, rows, ref.Count, timer.Stop]));
    end;
    // rows outside those given are refused
    SetLength(zero, 2 * dec.Config.DecoderHidden);
    search.SetRows(pointer(zero), 5, 2);
    TParakeetGreedy.Start(rules, st);
    ClearSteps(steps);
    try
      search.Resume(st, 10, true, rules, steps);
      Check(false, 'a row outside those given');
    except
      on EInferError do
        Check(true);
    end;
  finally
    search.Free;
    dec.Free;
  end;
end;

procedure TTestInferParakeet.ParakeetDecoder;
var
  dir: TFileName;
  enc: TParakeetEncoder;
  dec: TParakeetDecoder;
  text: TParakeetText;
  cases, c, toks, decs, arr: PDocVariantData;
  name, got: RawUtf8;
  i, j, n, rows, total, frames, valid, bad, f, sum: PtrInt;
  projected, ref: PSingleArray;
  refSteps, refDurs: PIntegerArray;
  logits, ours, feat: TSingleDynArray;
  st: TParakeetSteps;
  ids: TIntegerDynArray;
  cmp: TInferCompare;
  timer: TPrecisionTimer;
  ok: boolean;
begin
  dir := ModelFolder('Parakeet decoder');
  if dir = '' then
    exit;
  enc := nil;
  text := nil;
  dec := TParakeetDecoder.Create(dir, fFast);
  try
    enc := TParakeetEncoder.Create(dir, fFast);
    text := TParakeetText.Create(dir + 'tokenizer.json');
    CheckUtf8((dec.Config.Start = ConfigValue('decoder', 'start')) and
      (dec.Config.Eos = ConfigValue('decoder', 'eos')) and
      (dec.Config.DecoderLayers = ConfigValue('decoder', 'layers')) and
      (IntsText(dec.Config.Durations) = '0,1,2,3,4') and
      (text.Count = dec.Config.Blank), 'decoder config: start %, eos %, % pieces',
      [dec.Config.Start, dec.Config.Eos, text.Count]);
    // the processor's decodings: the same text, but for the control tokens it
    // prints (<|nospeech|> ..., not special) - our rule drops them
    if CheckUtf8(fRef.Manifest^.GetAsArray('decodes', decs) and
       (decs^.Count = 6), 'decodes in the manifest') then
      for i := 0 to decs^.Count - 1 do
      begin
        c := _Safe(decs^.Values[i]);
        if not c^.GetAsArray('ids', arr) then
          arr := @DocVariantDataFake;
        SetLength(ids, arr^.Count);
        for j := 0 to arr^.Count - 1 do
          ids[j] := VariantToIntegerDef(arr^.Values[j], -1);
        got := text.Decode(ids);
        CheckUtf8((arr^.Count > 0) and (got = StripMarkers(c^.U['text'])),
          'decode %: "%" for "%"', [IntsText(ids), got, c^.U['text']]);
      end;
    if not KnownCases(cases) then
      exit;
    for i := 0 to cases^.Count - 1 do
    begin
      c := _Safe(cases^.Values[i]);
      name := c^.U['name'];
      rows := c^.I['encoder_valid'];
      total := c^.I['encoder_frames'];
      frames := c^.I['frames'];
      // every row of the encoder, the padded ones last: Decode reads the
      // valid ones and bounds the steps by all of them
      projected := fRef.F32(name + '/projected', n);
      if not CheckUtf8(ShapeIs(name + '/projected', total, dec.Config.DecoderHidden)
         and (rows > 0) and (rows <= total) and (dec.RowCount(frames) = total),
         '% projected: % values, % of % rows', [name, n, rows, total]) then
        continue;
      // the joint logits of the start token on row 0
      if name = 'de_short' then
      begin
        logits := dec.StartLogits(projected);
        ref := fRef.F32(name + '/logits_first', n);
        if CheckUtf8(n = length(logits), 'logits_first: % values', [n]) then
        begin
          cmp := InferCompare(pointer(logits), ref, n, 1e-3, 1e-3);
          CheckUtf8(InferCompareOk(cmp), 'logits_first: %', [InferCompareText(cmp)]);
          AddConsole(FormatString('Parakeet start logits: %', [InferCompareText(cmp)]));
        end;
      end;
      // every step on the reference's rows: the start token first, duration 0
      timer.Start;
      dec.Decode(projected, rows, frames, st);
      AddConsole(FormatString('Parakeet decoder of %: % steps in %', [name,
        st.Count, timer.Stop]));
      refSteps := fRef.I32(name + '/steps', n);
      refDurs := fRef.I32(name + '/durations', j);
      if not CheckUtf8((n = j) and (n = c^.I['steps']) and (n = st.Count + 1) and
         (refSteps^[0] = dec.Config.Start) and (refDurs^[0] = 0), '% steps: ' +
         '% of the reference, % ours', [name, n, st.Count]) then
        continue;
      bad := 0;
      for j := 0 to st.Count - 1 do
        if (st.Tokens[j] <> refSteps^[j + 1]) or
           (st.Durations[j] <> refDurs^[j + 1]) then
          inc(bad);
      CheckUtf8(bad = 0, '% steps: % differ', [name, bad]);
      // the timestamps: the row of each step is the sum of the durations
      // before it, the last one inside the valid rows
      bad := 0;
      sum := 0;
      for f := 0 to st.Count - 1 do
      begin
        if st.Frames[f] <> sum then
          inc(bad);
        inc(sum, st.Durations[f]);
      end;
      CheckUtf8((bad = 0) and (st.Count > 0) and (st.Frames[st.Count - 1] < rows)
        and (sum >= rows),
        '% frames: % differ, end at %', [name, bad, sum]);
      // the tokens and the text of the processor
      toks := c^.A['tokens'];
      ids := nil;
      for j := 0 to st.Count - 1 do
        if st.Tokens[j] <> dec.Config.Blank then
        begin
          SetLength(ids, length(ids) + 1);
          ids[high(ids)] := st.Tokens[j];
        end;
      ok := length(ids) = toks^.Count;
      if ok then
        for j := 0 to high(ids) do
          if ids[j] <> VariantToIntegerDef(toks^.Values[j], -1) then
            ok := false;
      CheckUtf8(ok, '% tokens: % of %', [name, length(ids), toks^.Count]);
      got := text.Decode(ids);
      CheckUtf8(got = c^.U['text'], '% text: "%" <> "%"', [name, got, c^.U['text']]);
      AddConsole(FormatString('Parakeet text of %: %', [name, got]));
      // the whole way from the WAV file: the same steps
      if not OurFeatures(c, feat, frames, valid) or
         not CheckUtf8((frames = c^.I['frames']) and (valid = c^.I['valid_frames']),
           '% our frames', [name]) then
        continue;
      enc.Encode(pointer(feat), frames, valid, ours);
      if not CheckUtf8(length(ours) = rows * dec.Config.DecoderHidden,
         '% our rows', [name]) then
        continue;
      dec.Decode(pointer(ours), rows, frames, st);
      bad := 0;
      if st.Count + 1 = n then
        for j := 0 to st.Count - 1 do
          if (st.Tokens[j] <> refSteps^[j + 1]) or
             (st.Durations[j] <> refDurs^[j + 1]) then
            inc(bad);
      CheckUtf8((st.Count + 1 = n) and (bad = 0), '% from the WAV: % steps, % ' +
        'differ', [name, st.Count, bad]);
    end;
  finally
    text.Free;
    enc.Free;
    dec.Free;
  end;
end;


procedure TTestInferParakeet.ParakeetTranscribe;
var
  dir: TFileName;
  asr: TNativeAsrParakeet;
  intf: IAsrTranscriber;
  cases, c: PDocVariantData;
  opt: TAsrOptions;
  res: TAsrResult;
  one: TSingleDynArray;
  nan: cardinal;
  wav: RawByteString;
  i, whole, pieces: PtrInt;
  spoken, first, plain: RawUtf8;
  ids: TIntegerDynArray;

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
  dir := ModelFolder('Parakeet transcription');
  if (dir = '') or not KnownCases(cases) then
    exit;
  asr := TNativeAsrParakeet.Create(dir);
  intf := asr; // reference counted from here
  // input refused before any work: no samples, a rate, the options
  SetLength(one, 16000);
  AsrOptionsInit(opt);
  Check(Refused(nil, 10, 16000, opt) and Refused(pointer(one), 10, 0, opt) and
    Refused(pointer(one), -1, 16000, opt), 'samples and rate refused');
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
  // no samples: no piece, no text
  asr.Transcribe(pointer(one), 0, 16000, opt, res);
  Check((res.Pieces = nil) and (res.Text = '') and (res.AudioSeconds = 0) and
    (res.Tokens = 0), 'no samples');
  // a second of silence: one piece, no text (as measured: the model gives
  // only blanks there)
  asr.Transcribe(pointer(one), length(one), 16000, opt, res);
  CheckUtf8((length(res.Pieces) = 1) and res.Pieces[0].Complete and
    (res.Text = '') and (res.Tokens = 0), 'silence: "%"', [res.Text]);
  // less than one frame: one piece without text, no exception (our rule)
  asr.Transcribe(pointer(one), 1, 16000, opt, res);
  Check((length(res.Pieces) = 1) and res.Pieces[0].Complete and
    (res.Text = '') and (res.Tokens = 0), '1 sample');
  asr.Transcribe(pointer(one), 159, 16000, opt, res);
  Check((length(res.Pieces) = 1) and res.Pieces[0].Complete and
    (res.Text = '') and (res.Tokens = 0), '159 samples');
  // the whole clips as the reference transcribed them: the text and the
  // tokens that give it; a language of the options only reported
  whole := -1;
  for i := 0 to cases^.Count - 1 do
  begin
    c := _Safe(cases^.Values[i]);
    if c^.I['cut_samples'] <> 0 then
      continue; // de_cut: not a file of its own
    wav := StringFromFile(ClipFolder + Utf8ToString(c^.U['clip']));
    AsrOptionsInit(opt);
    if c^.U['name'] = 'de_long' then
      opt.Language := 'de';
    intf.TranscribeWav(wav, opt, res);
    CheckUtf8((length(res.Pieces) = 1) and res.Pieces[0].Complete and
      (res.Text = c^.U['text']) and (res.Tokens = c^.A['tokens']^.Count) and
      (res.Language = opt.Language) and (res.Pieces[0].Language = opt.Language),
      '%: "%" (% tokens, language "%")', [c^.U['name'], res.Text, res.Tokens,
      res.Language]);
    AddConsole(FormatString('Parakeet % via TNativeAsrParakeet: % s of audio, ' +
      'encode % s, decode % s (% tokens)', [c^.U['name'], res.AudioSeconds,
      res.EncodeSeconds, res.DecodeSeconds, res.Tokens]));
    if c^.U['name'] = 'de_long' then
    begin
      spoken := c^.U['spoken'];
      whole := WordErrors(res.Text, spoken);
      plain := res.Text;
    end
    else
    begin
      // the text of the first token alone, for the token limit below
      SetLength(ids, 1);
      ids[0] := VariantToIntegerDef(c^.A['tokens']^.Values[0], -1);
      first := asr.Text.Decode(ids);
    end;
  end;
  // the token limit: one token, the piece not complete, its text the start
  // of the whole one
  wav := StringFromFile(ClipFolder + 'de_short.wav');
  AsrOptionsInit(opt);
  opt.MaxNewTokens := 1;
  asr.TranscribeWav(wav, opt, res);
  CheckUtf8((length(res.Pieces) = 1) and (res.Tokens = 1) and
    not res.Pieces[0].Complete and (first <> '') and (res.Text = first),
    'one token: "%" for "%"', [res.Text, first]);
  // any language is taken as given and reported, the context is ignored
  wav := StringFromFile(ClipFolder + 'de_long.wav');
  AsrOptionsInit(opt);
  opt.Language := 'xx';
  opt.Context := 'Kupferrohr, Absperrventil';
  asr.TranscribeWav(wav, opt, res);
  CheckUtf8((res.Text = plain) and (res.Language = 'xx') and
    (res.Pieces[0].Language = 'xx'), 'language and context: %', [res.Language]);
  // the long clip in pieces of 8 s: cut at quiet moments, the text joined
  AsrOptionsInit(opt);
  opt.PieceSeconds := 8;
  asr.TranscribeWav(wav, opt, res);
  Check(length(res.Pieces) >= 3, 'pieces');
  Check((res.Pieces[0].StartSeconds = 0) and
    (res.Pieces[high(res.Pieces)].EndSeconds = res.AudioSeconds), 'ends');
  for i := 1 to high(res.Pieces) do
    Check(res.Pieces[i].StartSeconds = res.Pieces[i - 1].EndSeconds, 'joined');
  pieces := WordErrors(res.Text, spoken);
  CheckUtf8((whole >= 0) and (pieces <= whole + 1), '% word errors in pieces, ' +
    '% in one', [pieces, whole]);
  AddConsole(FormatString('Parakeet de_long word errors against the spoken ' +
    'text: % in one piece, % in pieces of 8 s', [whole, pieces]));
  AddConsole(FormatString('Parakeet de_long in pieces of 8 s: %', [res.Text]));
end;


type
  /// what a stream gave (TTestInferParakeet.ParakeetStream)
  TStreamOutcome = record
    Committed: RawUtf8;   // every Committed, joined
    Stretches: RawUtf8;   // per stretch end: id, start, end, complete, text
    Events: RawUtf8;      // per update: committed and tentative
    Pieces: TAsrPieceDynArray;
    Count, Updates: PtrInt;
    Finished: integer;    // StretchId of aseFinished, -1 without
    MaxBacklog: double;
    Refused: PtrInt;      // Feed answers false
    Tentatives: PtrInt;   // updates with a tentative text
    LastTentative: RawUtf8;
    LastTentativeAt: PtrInt; // length of Committed at the last tentative
    Revisions: TAsrPieceDynArray; // aseRevision, in order
    RevisionCount: PtrInt;
    LastEvent: TAsrStreamEvent;
    Misplaced: PtrInt;    // aseRevision not right after the end of its stretch
  end;

// a reproducible pseudo-random sequence (the numbers of Numerical Recipes)
function NextStreamSeed(var aSeed: cardinal): cardinal;
begin
  // in Int64, so that no overflow check fires
  aSeed := cardinal((Int64(aSeed) * 1664525 + 1013904223) and $ffffffff);
  result := aSeed;
end;

// one event recorded
procedure StreamRecord(const aUpdate: TAsrStreamUpdate; var aOut: TStreamOutcome);
begin
  aOut.Committed := aOut.Committed + aUpdate.Committed;
  if aUpdate.BacklogSeconds > aOut.MaxBacklog then
    aOut.MaxBacklog := aUpdate.BacklogSeconds;
  case aUpdate.Event of
    aseUpdate:
      begin
        aOut.Events := aOut.Events + aUpdate.Committed + '|' +
          aUpdate.Tentative + #10;
        inc(aOut.Updates);
        if aUpdate.Tentative <> '' then
        begin
          aOut.LastTentative := aUpdate.Tentative;
          aOut.LastTentativeAt := length(aOut.Committed);
          inc(aOut.Tentatives);
        end;
      end;
    aseStretchEnd:
      begin
        aOut.Stretches := FormatUtf8('%%:% % % % "%"'#10, [aOut.Stretches,
          aUpdate.StretchId, aUpdate.Stretch.StartSeconds,
          aUpdate.Stretch.EndSeconds, aUpdate.Stretch.Complete,
          aUpdate.Stretch.Tokens, aUpdate.Stretch.Text]);
        aOut.Events := aOut.Events + aUpdate.Committed + '|end' + #10;
        if aOut.Count >= length(aOut.Pieces) then
          SetLength(aOut.Pieces, aOut.Count + 8);
        aOut.Pieces[aOut.Count] := aUpdate.Stretch;
        inc(aOut.Count);
      end;
    aseRevision:
      begin
        if (aOut.LastEvent <> aseStretchEnd) or (aOut.Count = 0) or
           (aUpdate.StretchId <> aOut.Count - 1) or (aUpdate.Committed <> '') or
           (aUpdate.Stretch.StartSeconds <> aOut.Pieces[aOut.Count - 1].StartSeconds) or
           (aUpdate.Stretch.EndSeconds <> aOut.Pieces[aOut.Count - 1].EndSeconds) then
          inc(aOut.Misplaced);
        if aOut.RevisionCount >= length(aOut.Revisions) then
          SetLength(aOut.Revisions, aOut.RevisionCount + 8);
        aOut.Revisions[aOut.RevisionCount] := aUpdate.Stretch;
        inc(aOut.RevisionCount);
      end;
    aseFinished:
      begin
        aOut.Finished := aUpdate.StretchId;
        if aOut.RevisionCount <> aOut.Count then
          inc(aOut.Misplaced); // a stretch end without its revision
      end;
  end;
  if aUpdate.Event = aseStretchEnd then
    if (aOut.LastEvent = aseStretchEnd) or
       (aOut.RevisionCount <> aOut.Count - 1) then
      inc(aOut.Misplaced); // the revision of the stretch before is missing
  aOut.LastEvent := aUpdate.Event;
end;

// every revision of aOut against Transcribe on the audio of its stretch (one
// piece, aMaxNew tokens at most): its text, tokens and completeness; '' when
// all agree, else the first difference
function RevisionsOffline(const aAsr: IAsrTranscriber;
  const aAudio: TSingleDynArray; const aOut: TStreamOutcome;
  aMaxNew: integer): RawUtf8;
var
  aopt: TAsrOptions;
  res: TAsrResult;
  k, start, stop: PtrInt;
  r: ^TAsrPiece;
begin
  result := FormatUtf8('% revisions of % stretches, % misplaced',
    [aOut.RevisionCount, aOut.Count, aOut.Misplaced]);
  if (aOut.RevisionCount <> aOut.Count) or (aOut.Misplaced <> 0) then
    exit;
  AsrOptionsInit(aopt);
  aopt.PieceSeconds := 300; // the longest piece: one for every stretch here
  aopt.MaxNewTokens := aMaxNew;
  for k := 0 to aOut.Count - 1 do
  begin
    r := @aOut.Revisions[k];
    start := Round(r^.StartSeconds * 16000);
    stop := Round(r^.EndSeconds * 16000);
    if stop > start then
      aAsr.Transcribe(@aAudio[start], stop - start, 16000, aopt, res)
    else
    begin
      Finalize(res);
      FillCharFast(res, SizeOf(res), 0);
    end;
    if (r^.Text <> res.Text) or (r^.Tokens <> res.Tokens) or
       (length(res.Pieces) > 1) or
       ((length(res.Pieces) = 1) and (r^.Complete <> res.Pieces[0].Complete)) then
    begin
      result := FormatUtf8('stretch % (% - % s): "%" % tokens <> "%" % tokens',
        [k, r^.StartSeconds, r^.EndSeconds, r^.Text, r^.Tokens, res.Text,
         res.Tokens]);
      exit;
    end;
  end;
  result := '';
end;

// Process until nothing is due
procedure StreamDrain(const aStream: IAsrStream; var aOut: TStreamOutcome);
var
  u: TAsrStreamUpdate;
  ev: TAsrStreamEvent;
begin
  repeat
    ev := aStream.Process(u);
    if ev <> aseNone then
      StreamRecord(u, aOut)
    else if aOut.LastEvent = aseStretchEnd then
      inc(aOut.Misplaced); // the revision is due at the next call
  until ev in [aseNone, aseFinished];
end;

// aSamples at aRate through a stream: packets of aPacket samples (0: random
// sizes up to 5000), Process after every aEvery samples fed (0: only after
// Finish); the stream ends with aseFinished
procedure StreamRunOn(const s: IAsrStream; const aSamples: TSingleDynArray;
  aPacket, aEvery: PtrInt; var aSeed: cardinal; out aOut: TStreamOutcome);
var
  pos, cnt, since, guard, behind: PtrInt;
begin
  behind := 0;
  Finalize(aOut);
  FillCharFast(aOut, SizeOf(aOut), 0);
  aOut.Finished := -1;
  pos := 0;
  since := 0;
  while pos < length(aSamples) do
  begin
    cnt := aPacket;
    if cnt = 0 then
      cnt := NextStreamSeed(aSeed) mod 5000 + 1;
    if cnt > length(aSamples) - pos then
      cnt := length(aSamples) - pos;
    if not s.Feed(@aSamples[pos], cnt) then
    begin
      inc(aOut.Refused);
      inc(behind);
      if behind > 100 then
        raise EAsrError.Create('StreamRun: the backlog does not shrink');
      StreamDrain(s, aOut); // behind: process, then feed again
      continue;
    end;
    behind := 0;
    inc(pos, cnt);
    inc(since, cnt);
    if (aEvery > 0) and (since >= aEvery) then
    begin
      since := 0;
      StreamDrain(s, aOut);
    end;
  end;
  s.Finish;
  guard := 0;
  repeat
    StreamDrain(s, aOut);
    inc(guard);
  until (aOut.Finished >= 0) or (guard > 1000);
  SetLength(aOut.Pieces, aOut.Count);
end;

procedure StreamRun(const aStreamer: IAsrStreamer; const aSamples: TSingleDynArray;
  aRate: integer; const aOptions: TAsrStreamOptions; aPacket, aEvery: PtrInt;
  var aSeed: cardinal; out aOut: TStreamOutcome);
begin
  StreamRunOn(aStreamer.OpenStream(aRate, aOptions), aSamples, aPacket, aEvery,
    aSeed, aOut);
end;

type
  // reaches the encoded window of a stream
  TStreamAccess = class(TNativeAsrParakeetStream);

  // one stream run in a thread of its own (StreamRunOn): several of them on
  // one transcriber at once
  TStreamThread = class(TThread)
  protected
    fStream: IAsrStream;
    fSamples: TSingleDynArray;
    fPacket, fEvery: PtrInt;
    fSeed: cardinal;
    procedure Execute; override;
  public
    Outcome: TStreamOutcome;
    Error: RawUtf8;
    constructor Create(const aStream: IAsrStream;
      const aSamples: TSingleDynArray; aPacket, aEvery: PtrInt;
      aSeed: cardinal); reintroduce;
  end;

constructor TStreamThread.Create(const aStream: IAsrStream;
  const aSamples: TSingleDynArray; aPacket, aEvery: PtrInt; aSeed: cardinal);
begin
  fStream := aStream;
  fSamples := aSamples;
  fPacket := aPacket;
  fEvery := aEvery;
  fSeed := aSeed;
  inherited Create(false); // runs once constructed (Delphi 7 has no Start)
end;

procedure TStreamThread.Execute;
begin
  try
    StreamRunOn(fStream, fSamples, fPacket, fEvery, fSeed, Outcome);
  except
    on E: Exception do
      Error := FormatUtf8('%: %', [E.ClassName, E.Message]);
  end;
  fStream := nil; // released in this thread
end;

procedure TTestInferParakeet.ParakeetStream;
var
  dir: TFileName;
  asr: TNativeAsrParakeet;
  intf: IAsrStreamer;
  s: IAsrStream;
  opt: TAsrStreamOptions;
  aopt: TAsrOptions;
  res: TAsrResult;
  samples, audio, up, down: TSingleDynArray;
  cases: PDocVariantData;
  spoken: RawUtf8;
  rate, channels: integer;
  one, two, three, four: TStreamOutcome;
  u: TAsrStreamUpdate;
  seed: cardinal;
  nan: cardinal;
  i, k: PtrInt;
  clip: RawUtf8;
  peak: single;
  ok: boolean;
  ev: TAsrStreamEvent;
  timer: TPrecisionTimer;
  stream: TNativeAsrParakeetStream;
  fe: TInferMelFrontEnd;
  mel: TInferMelConfig;
  feat, rows: TSingleDynArray;
  frames, valid: PtrInt;
  threads: array[0..1] of TStreamThread;

  // true when OpenStream refuses opt with EAsrError
  function OpenRefused(aRate: integer): boolean;
  begin
    result := false;
    try
      intf.OpenStream(aRate, opt);
    except
      on EAsrError do
        result := true;
    end;
  end;

  // true when Feed raises EAsrError
  function FeedRefused(const aStream: IAsrStream; aSamples: PSingleArray;
    aCount: PtrInt): boolean;
  begin
    result := false;
    try
      aStream.Feed(aSamples, aCount);
    except
      on EAsrError do
        result := true;
    end;
  end;

  // the stretches follow each other from 0 to the end of the audio
  function Chained(const aOut: TStreamOutcome; aSeconds: double): boolean;
  var
    k: PtrInt;
  begin
    result := (aOut.Count > 0) and (aOut.Pieces[0].StartSeconds = 0) and
      (aOut.Pieces[aOut.Count - 1].EndSeconds = aSeconds) and
      (aOut.Finished = aOut.Count);
    for k := 1 to aOut.Count - 1 do
      if aOut.Pieces[k].StartSeconds <> aOut.Pieces[k - 1].EndSeconds then
        result := false;
  end;

  // the stretches follow each other, with or without a gap, all ended
  function Ordered(const aOut: TStreamOutcome; aSeconds: double): boolean;
  var
    k: PtrInt;
  begin
    result := (aOut.Count > 0) and (aOut.Finished = aOut.Count) and
      (aOut.Pieces[aOut.Count - 1].EndSeconds <= aSeconds);
    for k := 0 to aOut.Count - 1 do
      if (aOut.Pieces[k].EndSeconds <= aOut.Pieces[k].StartSeconds) or
         ((k > 0) and
          (aOut.Pieces[k].StartSeconds < aOut.Pieces[k - 1].EndSeconds)) then
        result := false;
  end;

begin
  dir := ModelFolder('Parakeet stream');
  if dir = '' then
    exit;
  asr := TNativeAsrParakeet.Create(dir);
  intf := asr; // reference counted from here
  seed := 4242;
  // the options refused
  AsrStreamOptionsInit(opt);
  Check(OpenRefused(0) and OpenRefused(-8000), 'rates refused');
  opt.HopSeconds := 0.039; // 624 samples: less than half a row
  Check(OpenRefused(16000), 'hop of no row');
  opt.HopSeconds := 0.04; // 640 samples: half a row, rounded up
  Check(not OpenRefused(16000), 'hop of half a row');
  AsrStreamOptionsInit(opt);
  opt.LeftSeconds := NanDouble;
  Check(OpenRefused(16000), 'left NaN');
  AsrStreamOptionsInit(opt);
  opt.RightSeconds := -1;
  Check(OpenRefused(16000), 'right -1');
  AsrStreamOptionsInit(opt);
  opt.Options.MaxNewTokens := -1;
  Check(OpenRefused(16000), '-1 tokens');
  AsrStreamOptionsInit(opt);
  opt.MaxBacklogSeconds := 3.59; // hop 6 + right 38 + 1 rows = 3.6 s
  Check(OpenRefused(16000), 'backlog too short');
  opt.MaxBacklogSeconds := 3.61;
  Check(not OpenRefused(16000), 'shortest backlog');
  opt.MaxBacklogSeconds := 3.602; // at 8 kHz the resampler's delay is 4.5 ms
  Check(not OpenRefused(16000) and OpenRefused(8000),
    'the delay of the resampler in the floor');
  opt.MaxBacklogSeconds := 3601;
  Check(OpenRefused(16000), 'backlog of more than an hour');
  AsrStreamOptionsInit(opt);
  Check(OpenRefused(16000 * 65), 'a ratio the resampler refuses');
  // Feed: the input refused, the backlog
  AsrStreamOptionsInit(opt);
  opt.MaxBacklogSeconds := 4;
  s := intf.OpenStream(16000, opt);
  SetLength(samples, 16000 * 5);
  Check(FeedRefused(s, nil, 5) and FeedRefused(s, pointer(samples), -1),
    'samples refused');
  Check(FeedRefused(s, pointer(samples), 16000 * 4 + 1), 'a packet longer than ' +
    'the backlog');
  nan := $7fc00000;
  samples[7] := PSingle(@nan)^;
  Check(FeedRefused(s, pointer(samples), 10), 'NaN refused');
  samples[7] := 0;
  // taken while the backlog is below 4 s (the second packet passes it), then
  // refused until Process commits
  Check(s.Feed(pointer(samples), 48000) and s.Feed(pointer(samples), 16001) and
    not s.Feed(pointer(samples), 1), 'the backlog reached');
  s.Finish;
  s.Finish; // a second Finish does nothing
  Check(FeedRefused(s, pointer(samples), 10), 'Feed after Finish');
  s := nil;
  // no audio: aseFinished alone; silence the same: the stream stays idle
  s := intf.OpenStream(16000, opt);
  s.Finish;
  Check((s.Process(u) = aseFinished) and (u.StretchId = 0) and
    (s.Process(u) = aseNone), 'no audio');
  s := nil;
  StreamRun(intf, samples, 16000, opt, 1600, 1600, seed, one);
  CheckUtf8((one.Count = 0) and (one.Committed = '') and (one.Finished = 0),
    'silence: %', [one.Stretches]);
  for i := 0 to 1 do
  begin
    if i = 0 then
      clip := 'de_short'
    else
      clip := 'de_long';
    InferWavLoad(ClipFolder + Utf8ToString(clip) + '.wav', samples, rate,
      channels);
    InferResample(pointer(samples), length(samples), rate, 16000, audio);
    // stream against offline: the window covers the clip, no commit before
    // the end - the text of Transcribe in one piece
    AsrOptionsInit(aopt);
    aopt.PieceSeconds := 300;
    asr.Transcribe(pointer(audio), length(audio), 16000, aopt, res);
    AsrStreamOptionsInit(opt);
    opt.LeftSeconds := 300;
    opt.RightSeconds := 300;
    opt.MaxBacklogSeconds := 700;
    // one stretch from row 0: a pre-roll back to the start, no pause, no
    // longest stretch
    opt.PreRollSeconds := 3600;
    opt.PauseSeconds := 300;
    opt.MaxStretchSeconds := 600;
    // the stream's last window is the whole clip: the rows of the offline
    // features, bit for bit (the text alone would hide a small difference)
    stream := TNativeAsrParakeetStream.Create(asr, 16000, 6, 3750, 3750, opt);
    s := stream;
    StreamRunOn(s, audio, 1600, 0, seed, one);
    InferMelConfigParakeet(mel);
    fe := TInferMelFrontEnd.Create(mel);
    try
      fe.Compute(pointer(audio), length(audio), feat, frames, valid);
    finally
      fe.Free;
    end;
    asr.Encoder.Encode(pointer(feat), frames, valid, rows);
    CheckUtf8((TStreamAccess(stream).fRowsFirst = 0) and
      (length(TStreamAccess(stream).fRows) = length(rows)) and
      CompareMem(pointer(TStreamAccess(stream).fRows), pointer(rows),
        length(rows) * SizeOf(single)), '% rows of the last window', [clip]);
    s := nil;
    CheckUtf8((one.Count = 1) and (one.Committed = res.Text) and
      (one.Pieces[0].Text = res.Text) and (one.Pieces[0].Tokens = res.Tokens) and
      one.Pieces[0].Complete and Chained(one, length(audio) / 16000),
      '% stream against offline: "%" <> "%"', [clip, one.Committed, res.Text]);
    // the same at 48 kHz: the resampler of the stream gives the samples of
    // InferResample, the level rules leave them (their peak at most 1)
    InferResample(pointer(audio), length(audio), 16000, 48000, up);
    InferResample(pointer(up), length(up), 48000, 16000, down);
    peak := 0;
    for k := 0 to high(down) do
      if Abs(down[k]) > peak then
        peak := Abs(down[k]);
    if CheckUtf8(peak <= 1, '% at 48 kHz: peak %', [clip, peak]) then
    begin
      asr.Transcribe(pointer(up), length(up), 48000, aopt, res);
      StreamRun(intf, up, 48000, opt, 4801, 0, seed, two);
      CheckUtf8((two.Count = 1) and (two.Committed = res.Text),
        '% at 48 kHz: "%" <> "%"', [clip, two.Committed, res.Text]);
    end;
  end;
  // de_long with the defaults: the same committed text, stretches and events
  // whatever the packets and the rhythm of Process
  AsrStreamOptionsInit(opt);
  timer.Start;
  StreamRun(intf, audio, 16000, opt, 1600, 1, seed, one); // after each packet
  AddConsole(FormatString('Parakeet stream de_long, defaults, Process after ' +
    'each packet: % for % s of audio, % updates, % stretches', [timer.Stop,
    length(audio) / 16000, one.Updates, one.Count]));
  StreamRun(intf, audio, 16000, opt, 640, 1, seed, two);
  // the same events as long as every Process meets at most one update: up to
  // the first stretch end (the next stretch may start with a backlog)
  CheckUtf8(((one.Count > 1) or (one.Events = two.Events)) and
    (one.Committed = two.Committed) and (one.Stretches = two.Stretches),
    'packets of 1600 and 640, Process after each: %', [two.Stretches]);
  if one.Count > 1 then
    AddConsole('Parakeet stream de_long: stretches ended early, the events ' +
      'were not compared');
  StreamRun(intf, audio, 16000, opt, 0, 16000, seed, three); // random, 1 s
  opt.MaxBacklogSeconds := 3600;
  StreamRun(intf, audio, 16000, opt, 0, 0, seed, four); // only at the end
  CheckUtf8((one.Committed = three.Committed) and
    (one.Stretches = three.Stretches) and (one.Committed = four.Committed) and
    (one.Stretches = four.Stretches) and Ordered(one, length(audio) / 16000),
    'random packets: % / %', [three.Stretches, four.Stretches]);
  ok := (one.Committed = AsrJoin(one.Pieces, '')) and (one.Committed <> '') and
    (one.MaxBacklog <= 10) and (one.Refused = 0);
  CheckUtf8(ok, 'the stretches joined: "%" (backlog % s, % refused)',
    [one.Committed, one.MaxBacklog, one.Refused]);
  // every stretch end followed by its revision: the text of Transcribe on the
  // stretch's audio as one piece (a stretch ended by the end of the audio)
  clip := RevisionsOffline(intf, audio, one, 0);
  CheckUtf8(clip = '', 'revisions of de_long, defaults: %', [clip]);
  // two streams on the transcriber at once, each in a thread of its own
  // (docs/native-asr-live.md, L5): the encoder and the searches take turns
  // on the transcriber's lock, Feed meets the other stream's Process - each
  // gives the committed text and the stretches of a stream alone, one with
  // random packets
  AsrStreamOptionsInit(opt);
  for k := 0 to 1 do
    threads[k] := TStreamThread.Create(intf.OpenStream(16000, opt), audio,
      1600 * (1 - k), 16000, seed + cardinal(k));
  try
    for k := 0 to 1 do
      threads[k].WaitFor;
    for k := 0 to 1 do
      CheckUtf8((threads[k].Error = '') and
        (threads[k].Outcome.Committed = one.Committed) and
        (threads[k].Outcome.Stretches = one.Stretches) and
        (threads[k].Outcome.Finished >= 0),
        'two streams at once, stream %: % "%"', [k, threads[k].Error,
        threads[k].Outcome.Committed]);
  finally
    for k := 0 to 1 do
      threads[k].Free;
  end;
  // the final search over the whole stretch, as offline: de_long gives one
  // stretch, ended by the end of the audio - the rows of its final search
  // those of the stretch's own audio encoded offline, bit for bit
  AsrStreamOptionsInit(opt);
  stream := TNativeAsrParakeetStream.Create(asr, 16000, 6, 50, 38, opt);
  s := stream;
  StreamRunOn(s, audio, 1600, 1, seed, two);
  ok := false;
  if two.Count = 1 then
  begin
    k := Round(two.Pieces[0].StartSeconds * 16000);
    InferMelConfigParakeet(mel);
    fe := TInferMelFrontEnd.Create(mel);
    try
      fe.Compute(@audio[k], length(audio) - k, feat, frames, valid);
    finally
      fe.Free;
    end;
    asr.Encoder.Encode(pointer(feat), frames, valid, rows);
    ok := (TStreamAccess(stream).fRowsFirst = 0) and
      (length(TStreamAccess(stream).fRows) = length(rows)) and
      CompareMem(pointer(TStreamAccess(stream).fRows), pointer(rows),
        length(rows) * SizeOf(single));
  end;
  s := nil;
  CheckUtf8(ok and (two.Committed = one.Committed), 'the final search over ' +
    'the whole stretch: %', [two.Stretches]);
  // tentative text shown; the first word of the last one committed after it
  i := PosEx(' ', TrimU(one.LastTentative) + ' ');
  CheckUtf8((one.Tentatives > 0) and (one.LastTentative <> '') and
    (PosEx(' ' + copy(TrimU(one.LastTentative), 1, i - 1),
      ' ' + copy(one.Committed, one.LastTentativeAt + 1, MaxInt)) > 0),
    '% tentative texts, the last "%"', [one.Tentatives, one.LastTentative]);
  // progress at the backlog's floor and with packets almost as long as the
  // backlog: Process only when Feed refuses - the same text
  AsrStreamOptionsInit(opt);
  opt.MaxBacklogSeconds := 3.61;
  StreamRun(intf, audio, 16000, opt, 1600, 0, seed, two);
  opt.MaxBacklogSeconds := 10;
  StreamRun(intf, audio, 16000, opt, 6 * 16000, 0, seed, three);
  CheckUtf8((two.Committed = one.Committed) and (two.Refused > 0) and
    (three.Committed = one.Committed) and (three.Refused > 0),
    'at the backlog: % and % refusals', [two.Refused, three.Refused]);
  // the floor in samples, no double rounding: hop 1 + right 1 + 1 rows
  AsrStreamOptionsInit(opt);
  opt.HopSeconds := 0.08;
  opt.RightSeconds := 0.08;
  opt.MaxBacklogSeconds := 0.2399;
  Check(OpenRefused(16000), 'below the floor of 0.24 s');
  opt.MaxBacklogSeconds := 0.24;
  Check(not OpenRefused(16000), 'the floor of 0.24 s');
  // a stretch waiting for its cut (from row 0, no pause): no checkpoint run
  // made one (Right of 0 to
  // 3 rows, 1 to 4 tokens a stretch, de_long), so the search's end is set by
  // hand before the update at row 18: ended (a stopped search does nothing),
  // its last row 25 - the cut at 26, past e; then NextRow at the cut, as a
  // duration jump leaves it. While waiting CommitEnd = min(NextRow, e) moves
  // on with e (24 at the update at 24), at 30 the stretch ends at 26 and the
  // next one goes on to the end of the audio
  AsrStreamOptionsInit(opt);
  opt.PreRollSeconds := 3600;
  opt.PauseSeconds := 300;
  stream := TNativeAsrParakeetStream.Create(asr, 16000, 6, 50, 1, opt);
  s := stream;
  Finalize(four);
  FillCharFast(four, SizeOf(four), 0);
  four.Finished := -1;
  i := 0;
  k := 0; // 0 before the end set, 1 waiting, 2 the update at 24 seen, 3 cut
  ok := true;
  while four.Finished < 0 do
  begin
    if i < length(audio) then
    begin
      if not s.Feed(@audio[i], MinPtrInt(1600, length(audio) - i)) then
        ok := false; // Process after each packet: never behind
      inc(i, 1600);
      if i >= length(audio) then
        s.Finish;
    end;
    if (k = 0) and (TStreamAccess(stream).fNextHop = 18) and
       (TStreamAccess(stream).fState.NextRow < 17) then
    begin
      TStreamAccess(stream).fState.Stop := pstEnd;
      TStreamAccess(stream).fState.LastRow := 25;
    end;
    repeat
      ev := s.Process(u);
      if ev <> aseNone then
        StreamRecord(u, four)
      else if four.LastEvent = aseStretchEnd then
        inc(four.Misplaced); // the revision is due at the next call
      if (k = 0) and (TStreamAccess(stream).fStop = pssWaiting) then
      begin
        if (TStreamAccess(stream).fCut <> 26) or (ev <> aseUpdate) or
           (u.CommittedSeconds > 18 * 0.08 + 1e-9) then
          ok := false;
        TStreamAccess(stream).fState.NextRow := 26;
        k := 1;
      end
      else if (k = 1) and (ev = aseUpdate) then
      begin
        if (TStreamAccess(stream).fStop <> pssWaiting) or
           (Abs(u.CommittedSeconds - 24 * 0.08) > 1e-9) or
           (u.BacklogSeconds > i / 16000 - 24 * 0.08 + 1e-9) then
          ok := false;
        k := 2;
      end
      else if (k = 2) and (ev = aseStretchEnd) then
      begin
        if (four.Count <> 1) or
           (Abs(four.Pieces[0].EndSeconds - 26 * 0.08) > 1e-9) or
           (Abs(u.CommittedSeconds - 26 * 0.08) > 1e-9) then
          ok := false;
        k := 3;
      end;
    until ev in [aseNone, aseFinished];
  end;
  s := nil;
  CheckUtf8(ok and (k = 3) and Chained(four, length(audio) / 16000) and
    (four.Committed = AsrJoin(four.Pieces, '')) and (four.Count >= 2),
    'a stretch waiting for its cut: step %, %', [k, four.Stretches]);
  spoken := '';
  if KnownCases(cases) then
    for i := 0 to cases^.Count - 1 do
      if _Safe(cases^.Values[i])^.U['name'] = 'de_long' then
        spoken := _Safe(cases^.Values[i])^.U['spoken'];
  AddConsole(FormatString('Parakeet stream de_long: % (word errors against ' +
    'the spoken text: %)', [one.Committed, WordErrors(one.Committed, spoken)]));
  // the token limit ends stretches: each of at most 3 tokens, the next one
  // goes on from its CutFloor, the text still joined (from row 0, no pause)
  AsrStreamOptionsInit(opt);
  opt.PreRollSeconds := 3600;
  opt.PauseSeconds := 300;
  opt.Options.MaxNewTokens := 3;
  StreamRun(intf, audio, 16000, opt, 1600, 1600, seed, one);
  // the same stretches whatever the packets and the rhythm of Process: the
  // next stretch takes the audio heard after its cut
  StreamRun(intf, audio, 16000, opt, 0, 16000, seed, two);
  opt.MaxBacklogSeconds := 3600;
  StreamRun(intf, audio, 16000, opt, 0, 0, seed, three);
  CheckUtf8((two.Stretches = one.Stretches) and (two.Committed = one.Committed) and
    (three.Stretches = one.Stretches) and (three.Committed = one.Committed),
    'stretch ends in other rhythms: % / %', [two.Stretches, three.Stretches]);
  ok := (one.Count > 3) and Chained(one, length(audio) / 16000) and
    (one.Committed = AsrJoin(one.Pieces, ''));
  k := 0;
  for i := 0 to one.Count - 1 do
  begin
    if one.Pieces[i].Tokens > 3 then
      ok := false;
    if not one.Pieces[i].Complete then
      inc(k);
  end;
  CheckUtf8(ok and (k > 0), 'three tokens per stretch: %', [one.Stretches]);
  // the revisions of stretches ended by the token limit (no final search:
  // the revision encodes the stretch itself), three tokens at most as offline
  clip := RevisionsOffline(intf, audio, one, 3);
  CheckUtf8(clip = '', 'revisions of three tokens per stretch: %', [clip]);
end;


type
  /// a stretch of the idle and pause rules in rows of 1280 samples (Stop -1:
  // to the end of the audio)
  TRuleStretch = record
    Start, Stop: Int64;
  end;
  TRuleStretchDynArray = array of TRuleStretch;

// the energy and the quiet judgement of every whole 10-ms frame of aAudio
// (16 kHz), by TAsrQuiet in order
procedure QuietFrames(const aAudio: TSingleDynArray; out aEnergy: TDoubleDynArray;
  out aQuiet: TBooleanDynArray);
var
  q: TAsrQuiet;
  f: PtrInt;
begin
  SetLength(aEnergy, length(aAudio) div ASR_QUIET_FRAME);
  SetLength(aQuiet, length(aEnergy));
  q := TAsrQuiet.Create;
  try
    for f := 0 to high(aEnergy) do
    begin
      aEnergy[f] := AsrFrameEnergy(@aAudio[f * ASR_QUIET_FRAME], ASR_QUIET_FRAME);
      aQuiet[f] := q.Quiet(aEnergy[f]);
    end;
  finally
    q.Free;
  end;
end;

// the stretches of the idle and the pause rules over aQuiet, written apart
// from the stream: a stretch opens once aSpeech frames in a row are not quiet,
// at the row boundary at or before aPreRoll samples ahead of the first of them
// (not before the last end); it ends at the row boundary nearest the middle of
// the first aPause quiet frames in a row after its sound starts (halves up),
// then the frames after that boundary are scanned again
// - the stream may also cut at CutFloor or later and at the longest stretch:
// the checks below choose options where neither happens
function RuleStretches(const aQuiet: TBooleanDynArray;
  aPause, aSpeech, aPreRoll: PtrInt): TRuleStretchDynArray;
var
  n, scan, run, f, first, last: PtrInt;
  start, lastEnd, cut: Int64;
begin
  result := nil;
  n := 0;
  scan := 0;
  lastEnd := 0;
  repeat
    run := 0;
    first := -1;
    for f := scan to high(aQuiet) do
    begin
      if aQuiet[f] then
        run := 0
      else
        inc(run);
      if run = aSpeech then
      begin
        first := f - run + 1;
        break;
      end;
    end;
    if first < 0 then
      break; // idle to the end
    start := Int64(first) * ASR_QUIET_FRAME - aPreRoll;
    if start < 0 then
      start := 0
    else
      start := start div 1280;
    if start < lastEnd then
      start := lastEnd;
    cut := -1;
    run := 0;
    for f := first to high(aQuiet) do
    begin
      if aQuiet[f] then
        inc(run)
      else
        run := 0;
      if run = aPause then
      begin
        last := f - run + 1; // the first quiet frame of the pause
        cut := (2 * Int64(last) * ASR_QUIET_FRAME + Int64(aPause) *
          ASR_QUIET_FRAME + 1280) div 2560;
        break;
      end;
    end;
    SetLength(result, n + 1);
    result[n].Start := start;
    result[n].Stop := cut;
    inc(n);
    if cut < 0 then
      break;
    lastEnd := cut;
    scan := cut * 8;
  until false;
end;

// the stretches of a rule as text: start and end in seconds
function RuleText(const aRule: TRuleStretchDynArray; aSeconds: double): RawUtf8;
var
  k: PtrInt;
  stop: double;
begin
  result := '';
  for k := 0 to high(aRule) do
  begin
    stop := aSeconds;
    if aRule[k].Stop >= 0 then
      stop := aRule[k].Stop * 0.08;
    result := FormatUtf8('%% %'#10, [result, aRule[k].Start * 0.08, stop]);
  end;
end;

// true when the stream gave the stretches of the rule, each ended, in order
function RuleMet(const aOut: TStreamOutcome; const aRule: TRuleStretchDynArray;
  aSeconds: double): boolean;
var
  k: PtrInt;
  stop: double;
begin
  result := (aOut.Count = length(aRule)) and (aOut.Finished = aOut.Count);
  if result then
    for k := 0 to aOut.Count - 1 do
    begin
      stop := aSeconds;
      if aRule[k].Stop >= 0 then
        stop := aRule[k].Stop * 0.08;
      if (Abs(aOut.Pieces[k].StartSeconds - aRule[k].Start * 0.08) > 1e-9) or
         (Abs(aOut.Pieces[k].EndSeconds - stop) > 1e-9) then
        result := false;
    end;
end;

// the stretches of a stream as text: start and end in seconds
function OutcomeText(const aOut: TStreamOutcome): RawUtf8;
var
  k: PtrInt;
begin
  result := '';
  for k := 0 to aOut.Count - 1 do
    result := FormatUtf8('%% %'#10, [result, aOut.Pieces[k].StartSeconds,
      aOut.Pieces[k].EndSeconds]);
end;

// aSeconds of white noise (amplitude 0.1) from aAt seconds into aAudio
procedure StreamBurst(var aAudio: TSingleDynArray; aAt, aSeconds: double;
  var aSeed: cardinal);
var
  i: PtrInt;
begin
  for i := Round(aAt * 16000) to Round((aAt + aSeconds) * 16000) - 1 do
    aAudio[i] := (integer(NextStreamSeed(aSeed) shr 16) - 32768) / 327680;
end;

procedure TTestInferParakeet.ParakeetStretches;
var
  dir: TFileName;
  asr: TNativeAsrParakeet;
  intf: IAsrStreamer;
  opt: TAsrStreamOptions;
  aopt: TAsrOptions;
  res: TAsrResult;
  samples, audio, burst, both: TSingleDynArray;
  energy: TDoubleDynArray;
  quiet: TBooleanDynArray;
  rule: TRuleStretchDynArray;
  rate, channels: integer;
  one, two, three: TStreamOutcome;
  seed: cardinal;
  i, k, b, e, f, len: PtrInt;
  start, stop: Int64;
  kept: Int64;
  peak, sum, best, seconds: double;
  ok: boolean;
  bad: RawUtf8;

  // true when OpenStream refuses opt with EAsrError
  function OpenRefused: boolean;
  begin
    result := false;
    try
      intf.OpenStream(16000, opt);
    except
      on EAsrError do
        result := true;
    end;
  end;

  // aAudio through a stream of hop 6, left 50 and right 19 rows (the
  // defaults but Right) in packets of 1600 samples, Process after each: the most audio
  // the stream kept at once
  function KeptRun(const aAudio: TSingleDynArray; out aOut: TStreamOutcome): Int64;
  var
    st: TNativeAsrParakeetStream;
    s: IAsrStream;
    pos, n, guard: PtrInt;
    held: Int64;
  begin
    result := 0;
    st := TNativeAsrParakeetStream.Create(asr, 16000, 6, 50, 19, opt);
    s := st;
    Finalize(aOut);
    FillCharFast(aOut, SizeOf(aOut), 0);
    aOut.Finished := -1;
    pos := 0;
    guard := 0;
    while pos < length(aAudio) do
    begin
      n := MinPtrInt(1600, length(aAudio) - pos);
      if s.Feed(@aAudio[pos], n) then
      begin
        inc(pos, n);
        guard := 0;
      end
      else
      begin
        inc(aOut.Refused);
        inc(guard);
        if guard > 100 then
          raise EAsrError.Create('KeptRun: the backlog does not shrink');
      end;
      StreamDrain(s, aOut);
      held := TStreamAccess(st).fHeard - TStreamAccess(st).fAudioFirst;
      if held > result then
        result := held;
    end;
    s.Finish;
    guard := 0;
    repeat
      StreamDrain(s, aOut);
      inc(guard);
    until (aOut.Finished >= 0) or (guard > 1000);
    SetLength(aOut.Pieces, aOut.Count);
  end;

  // the energy of the four frames around row boundary aRow of the session
  function Around(aRow: PtrInt): double;
  var
    g: PtrInt;
  begin
    g := aRow * 8 - 2;
    result := energy[g] + energy[g + 1] + energy[g + 2] + energy[g + 3];
  end;

begin
  dir := ModelFolder('Parakeet stretches');
  if dir = '' then
    exit;
  asr := TNativeAsrParakeet.Create(dir);
  intf := asr; // reference counted from here
  seed := 777;
  // the options refused: a pause and the sound of less than half a frame,
  // a negative or not finite pre-roll, a longest stretch not past Right
  AsrStreamOptionsInit(opt);
  opt.PauseSeconds := 0.004; // 64 samples: less than half a frame
  Check(OpenRefused, 'pause of no frame');
  opt.PauseSeconds := 0.005; // 80 samples: half a frame, rounded up
  Check(not OpenRefused, 'pause of half a frame');
  AsrStreamOptionsInit(opt);
  opt.MinSpeechSeconds := 0.004;
  Check(OpenRefused, 'speech of no frame');
  opt.MinSpeechSeconds := NanDouble;
  Check(OpenRefused, 'speech NaN');
  AsrStreamOptionsInit(opt);
  opt.PreRollSeconds := -0.001;
  Check(OpenRefused, 'pre-roll -0.001');
  opt.PreRollSeconds := 0;
  Check(not OpenRefused, 'no pre-roll');
  opt.PreRollSeconds := 3601;
  Check(OpenRefused, 'pre-roll of more than an hour');
  opt.PreRollSeconds := NanDouble;
  Check(OpenRefused, 'pre-roll NaN');
  AsrStreamOptionsInit(opt);
  opt.MaxStretchSeconds := 3.04; // 38 rows: not past Right of 38
  Check(OpenRefused, 'longest stretch of Right');
  opt.MaxStretchSeconds := 3.12; // 39 rows
  Check(not OpenRefused, 'longest stretch a row past Right');
  opt.MaxStretchSeconds := 3601;
  Check(OpenRefused, 'longest stretch of more than an hour');
  // bursts of noise between silences: the stretches of the rules - a
  // stretch from the pre-roll before a burst to the middle of the pause after
  // it, a gap shorter than the pause inside a stretch, a burst shorter than
  // the speech rule giving none; then a burst in the first 100 ms (no noise
  // estimate yet: the floor alone) - with the pre-roll of 0.3 s the
  // boundaries below were worked out for
  AsrStreamOptionsInit(opt);
  opt.PreRollSeconds := 0.3;
  SetLength(burst, 16000 * 81 div 10);
  StreamBurst(burst, 1.0, 1.5, seed);
  StreamBurst(burst, 3.7, 0.5, seed);
  StreamBurst(burst, 4.5, 0.5, seed);
  StreamBurst(burst, 7.0, 0.1, seed);
  QuietFrames(burst, energy, quiet);
  rule := RuleStretches(quiet, 80, 20, 4800);
  // the rule itself, against the boundaries worked out by hand: 8.75 rows
  // down to 8, the middle 36.25 rows to 36; 42.5 down to 42, the middle
  // 67.5 rows up to 68
  CheckUtf8((length(rule) = 2) and (rule[0].Start = 8) and (rule[0].Stop = 36) and
    (rule[1].Start = 42) and (rule[1].Stop = 68), 'the rule on the bursts: %',
    [RuleText(rule, 8.1)]);
  StreamRun(intf, burst, 16000, opt, 1600, 1600, seed, one);
  CheckUtf8(RuleMet(one, rule, 8.1), 'bursts: % against the rule %',
    [OutcomeText(one), RuleText(rule, 8.1)]);
  // the same stretches whatever the packets and the rhythm of Process
  StreamRun(intf, burst, 16000, opt, 0, 16000, seed, two);
  opt.MaxBacklogSeconds := 3600;
  StreamRun(intf, burst, 16000, opt, 0, 0, seed, three);
  CheckUtf8((two.Stretches = one.Stretches) and (three.Stretches = one.Stretches),
    'bursts in other rhythms: % / %', [two.Stretches, three.Stretches]);
  // a pre-roll longer than the pause: no pause is looked for before the sound
  // starts; the second stretch starts at the first's end (33.75 rows down to
  // 33, before it)
  AsrStreamOptionsInit(opt);
  opt.PreRollSeconds := 1;
  rule := RuleStretches(quiet, 80, 20, 16000);
  StreamRun(intf, burst, 16000, opt, 1600, 1600, seed, one);
  CheckUtf8((length(rule) = 2) and (rule[0].Start = 0) and (rule[0].Stop = 36) and
    (rule[1].Start = 36) and (rule[1].Stop = 68) and RuleMet(one, rule, 8.1),
    'bursts, pre-roll 1 s: % against the rule %', [OutcomeText(one),
    RuleText(rule, 8.1)]);
  AsrStreamOptionsInit(opt);
  opt.PreRollSeconds := 0.3;
  SetLength(both, 16000 * 3);
  StreamBurst(both, 0, 1.0, seed);
  QuietFrames(both, energy, quiet);
  rule := RuleStretches(quiet, 80, 20, 4800);
  StreamRun(intf, both, 16000, opt, 1600, 1600, seed, one);
  CheckUtf8((length(rule) = 1) and (rule[0].Start = 0) and (rule[0].Stop = 18) and
    RuleMet(one, rule, 3), 'a burst from the start: % against the rule %',
    [OutcomeText(one), RuleText(rule, 3)]);
  // a minute of silence: no stretch, never behind, the audio kept bounded by
  // the pre-roll, the speech rule, a row and the second Trim waits for
  SetLength(samples, 16000 * 60);
  AsrStreamOptionsInit(opt);
  opt.MaxBacklogSeconds := 3;
  kept := KeptRun(samples, one);
  CheckUtf8((one.Count = 0) and (one.Finished = 0) and (one.Refused = 0) and
    (kept <= Round(opt.PreRollSeconds * 16000) + 3200 + 1280 + 16000 + 1600 +
      160),
    'a minute of silence: % stretches, % refused, % samples kept',
    [one.Count, one.Refused, kept]);
  // de_long with two seconds of silence after it
  InferWavLoad(ClipFolder + 'de_long.wav', samples, rate, channels);
  InferResample(pointer(samples), length(samples), rate, 16000, audio);
  len := length(audio);
  SetLength(audio, len + 32000);
  FillCharFast(audio[len], 32000 * SizeOf(single), 0);
  seconds := length(audio) / 16000;
  peak := 0;
  for k := 0 to high(audio) do
    if Abs(audio[k]) > peak then
      peak := Abs(audio[k]);
  if not CheckUtf8(peak <= 1, 'de_long: peak %', [peak]) then
    exit; // the level rule would change the frames the rule below reads
  QuietFrames(audio, energy, quiet);
  // the pause rule on speech: Right and Left cover the clip, so no committed
  // search runs before a cut - every stretch ends at its pause, and its text is
  // the text of Transcribe on its own audio (the final search reads the frames
  // of the stretch's audio)
  AsrOptionsInit(aopt);
  aopt.PieceSeconds := 300;
  for i := 0 to 1 do
  begin
    AsrStreamOptionsInit(opt);
    opt.HopSeconds := 1.2;
    opt.LeftSeconds := 300;
    opt.RightSeconds := 300;
    opt.MaxStretchSeconds := 600;
    opt.MaxBacklogSeconds := 700;
    if i = 1 then
      opt.PauseSeconds := 0.4; // two stretches, the second from the first's end
    rule := RuleStretches(quiet, Round(opt.PauseSeconds * 100),
      20, Round(opt.PreRollSeconds * 16000));
    StreamRun(intf, audio, 16000, opt, 1600, 1600, seed, one);
    ok := RuleMet(one, rule, seconds) and (length(rule) = i + 1);
    CheckUtf8(ok, 'de_long, pause % s: % against the rule %',
      [opt.PauseSeconds, OutcomeText(one), RuleText(rule, seconds)]);
    if ok then
      for k := 0 to one.Count - 1 do
      begin
        start := Round(one.Pieces[k].StartSeconds * 16000);
        stop := Round(one.Pieces[k].EndSeconds * 16000);
        asr.Transcribe(@audio[start], stop - start, 16000, aopt, res);
        CheckUtf8((one.Pieces[k].Text = res.Text) and
          (one.Pieces[k].Tokens = res.Tokens) and one.Pieces[k].Complete,
          'de_long, pause % s, stretch %: "%" <> "%"', [opt.PauseSeconds, k,
          one.Pieces[k].Text, res.Text]);
      end;
    if i = 1 then
    begin
      // the cut does not depend on the update that finds the pause
      opt.HopSeconds := 0.48;
      StreamRun(intf, audio, 16000, opt, 0, 16000, seed, two);
      CheckUtf8(two.Stretches = one.Stretches, 'de_long, pause 0.4 s, hop ' +
        '0.48 s: %', [two.Stretches]);
    end;
  end;
  AddConsole(FormatString('Parakeet stretches de_long, pause 0.4 s: %',
    [one.Stretches]));
  // the longest stretch: no pause, the stretch from row 0 - each cut at the
  // update at e = 54 rows (the first hop past 50), at the quietest row
  // boundary: below every later one up to e - 1 (the earlier ones may lie
  // below CutFloor); the next stretch opens at once, the audio kept bounded
  // by the stretch, a hop, a row of margin, the second Trim waits for and a
  // packet
  AsrStreamOptionsInit(opt);
  opt.PauseSeconds := 300;
  opt.PreRollSeconds := 3600;
  opt.MaxStretchSeconds := 4;
  kept := KeptRun(audio, one);
  ok := (one.Count >= 4) and (one.Finished = one.Count) and
    (one.Pieces[0].StartSeconds = 0) and
    (one.Pieces[one.Count - 1].EndSeconds = seconds) and
    (kept <= (54 + 6 + 1) * 1280 + 16000 + 1600);
  bad := '';
  for k := 0 to one.Count - 2 do
  begin
    b := Round(one.Pieces[k].EndSeconds / 0.08);
    e := Round(one.Pieces[k].StartSeconds / 0.08) + 54;
    // the cut at or after CutFloor, which is at least e - Right (the committed
    // search paused there)
    if (one.Pieces[k + 1].StartSeconds <> one.Pieces[k].EndSeconds) or
       (b >= e) or (b < e - 19) then
      ok := false
    else
    begin
      best := Around(b);
      for f := b + 1 to e - 1 do
      begin
        sum := Around(f);
        if sum <= best then
          bad := FormatUtf8('% %:%', [bad, k, f]);
      end;
      // and not louder than the earlier boundaries from e - 16 on: CutFloor
      // lies at or before them (the committed search steps only from rows
      // before e - Right of 19 rows, a step jumps at most four rows, and the
      // last token lies on a row it stepped from) - from e - 19 to e - 17 it
      // may lie either side, so those are not compared
      for f := e - 16 to b - 1 do
        if Around(f) < best then
          bad := FormatUtf8('% %<%', [bad, k, f]);
    end;
  end;
  CheckUtf8(ok and (bad = ''), 'longest stretch of 4 s: % samples kept, ' +
    'quieter later boundaries%, %', [kept, bad, one.Stretches]);
  // the revisions of longest-stretch cuts and of the end of the audio
  bad := RevisionsOffline(intf, audio, one, 0);
  CheckUtf8(bad = '', 'revisions of the longest stretch of 4 s: %', [bad]);
  AddConsole(FormatString('Parakeet stretches de_long, longest 4 s: % ' +
    'stretches, % samples kept at most: %', [one.Count, kept, one.Committed]));
end;


procedure TTestInferParakeet.ParakeetTextIds;
const
  MS_BYTES: array[0..2] of AnsiChar = (#$E2, #$96, #$81); // U+2581
  // the ids of the small tokenizer below
  T_UNK = 0;
  T_EOS = 1;
  T_IM = 2;
  T_BAD = 3;
  T_EZ = 4;
  T_ONE = 5;       // an added token, not special: gives text
  T_SPECIAL = 6;   // an added token marked special
  T_NOSPEECH = 7;  // an added token reading <...>, not special
  T_BLANK = 8;
var
  ms, json: RawUtf8;
  fn: TFileName;
  text: TParakeetText;
  st: TParakeetSteps;
  ids: TIntegerDynArray;
  ok: boolean;

  // steps of the given tokens, each of duration 1 from row 0
  procedure Steps(const aTokens: array of integer);
  var
    i: PtrInt;
  begin
    st.Count := length(aTokens);
    SetLength(st.Tokens, st.Count);
    SetLength(st.Durations, st.Count);
    SetLength(st.Frames, st.Count);
    for i := 0 to st.Count - 1 do
    begin
      st.Tokens[i] := aTokens[i];
      st.Durations[i] := 1;
      st.Frames[i] := i;
    end;
  end;

begin
  FastSetString(ms, @MS_BYTES, 3);
  json := FormatUtf8('{"model":{"type":"BPE","vocab":{"<unk>":0,' +
    '"<|endoftext|>":1,"%Im":2,"%Bad":3,"ezimmer":4,"1":5,"x":6,' +
    '"<|nospeech|>":7}},"decoder":' +
    '{"type":"Metaspace","replacement":"%","prepend_scheme":"always"},' +
    '"added_tokens":[{"id":0,"content":"<unk>","special":true},{"id":1,' +
    '"content":"<|endoftext|>","special":false},{"id":5,"content":"1",' +
    '"special":false},{"id":6,"content":"x","special":true},{"id":7,' +
    '"content":"<|nospeech|>","special":false}]}', [ms, ms, ms]);
  fn := TemporaryFileName;
  FileFromString(json, fn);
  text := TParakeetText.Create(fn);
  try
    Check((text.Count = T_BLANK) and not text.HasText(T_UNK) and
      not text.HasText(T_EOS) and text.HasText(T_EZ) and
      text.HasText(T_ONE) and not text.HasText(T_SPECIAL) and
      not text.HasText(T_NOSPEECH) and not text.HasText(T_BLANK), 'pieces');
    // the added token that is no control token: text, counted
    Steps([T_IM, T_ONE, T_NOSPEECH, T_SPECIAL, T_BLANK]);
    ok := text.TextIds(st, 5, T_EOS, 100, ids);
    CheckUtf8(ok and (IntsText(ids) = '2,5') and (text.Decode(ids) = 'Im1'),
      'digit: % "%"', [IntsText(ids), text.Decode(ids)]);
    // every row read, the end token last: complete, the end token no text
    Steps([T_IM, T_BLANK, T_BAD, T_EZ, T_EOS]);
    ok := text.TextIds(st, 5, T_EOS, 100, ids);
    CheckUtf8(ok and (IntsText(ids) = '2,3,4') and
      (text.Decode(ids) = 'Im Badezimmer'), 'end token: % "%"', [IntsText(ids),
      text.Decode(ids)]);
    // the limit equal to the tokens that give text: the end token is not one
    Check(text.TextIds(st, 5, T_EOS, 3, ids) and (length(ids) = 3), 'limit 3');
    // one token fewer: cut before the third, within the word
    ok := text.TextIds(st, 5, T_EOS, 2, ids);
    Check(not ok and (IntsText(ids) = '2,3') and (text.Decode(ids) = 'Im Bad'),
      'limit 2');
    // a control token in the middle gives no text and is not counted
    Steps([T_IM, T_UNK, T_BAD, T_BLANK]);
    ok := text.TextIds(st, 4, T_EOS, 2, ids);
    Check(ok and (IntsText(ids) = '2,3'), 'control token');
    // an end token that has a piece of text: never counted
    Steps([T_IM, T_EZ]);
    ok := text.TextIds(st, 2, T_EZ, 100, ids);
    Check(ok and (IntsText(ids) = '2'), 'end token with text');
    // the search stopped before the last row without the end token
    Steps([T_IM, T_BLANK]);
    Check(not text.TextIds(st, 3, T_EOS, 100, ids) and (length(ids) = 1),
      'length bound');
    Check(text.TextIds(st, 2, T_EOS, 100, ids), 'last row read');
    // no steps: complete only without rows
    st.Count := 0;
    Check(text.TextIds(st, 0, T_EOS, 100, ids) and (ids = nil), 'no rows');
    Check(not text.TextIds(st, 1, T_EOS, 100, ids), 'no steps for a row');
  finally
    text.Free;
    DeleteFile(fn);
  end;
  // an added token whose content is not its piece: refused
  FileFromString(StringReplaceAll(json, '"content":"1"', '"content":"2"'), fn);
  text := nil;
  ok := false;
  try
    try
      text := TParakeetText.Create(fn);
    except
      on EInferError do
        ok := true;
    end;
  finally
    text.Free;
    DeleteFile(fn);
  end;
  Check(ok, 'added token not its piece');
  // an added token listed twice: refused
  FileFromString(StringReplaceAll(json, '"added_tokens":[', '"added_tokens":[' +
    '{"id":0,"content":"<unk>","special":true},'), fn);
  text := nil;
  ok := false;
  try
    try
      text := TParakeetText.Create(fn);
    except
      on EInferError do
        ok := true;
    end;
  finally
    text.Free;
    DeleteFile(fn);
  end;
  Check(ok, 'added token twice');
end;

procedure TTestInferParakeet.ParakeetGenerationConfig;
const
  // a small configuration LoadConfig accepts: vocabulary 10, blank 9
  CONFIG = '{"model_type":"parakeet_tdt","decoder_hidden_size":8,' +
    '"num_decoder_layers":1,"vocab_size":10,"blank_token_id":9,' +
    '"durations":[0,1,2,3,4],"hidden_act":"relu","max_symbols_per_step":10,' +
    '"encoder_config":{"hidden_size":8,"num_hidden_layers":1,' +
    '"num_attention_heads":2,"num_key_value_heads":2,"intermediate_size":16,' +
    '"conv_kernel_size":3,"num_mel_bins":128,"subsampling_conv_channels":4,' +
    '"subsampling_conv_kernel_size":3,"subsampling_conv_stride":2,' +
    '"subsampling_factor":8,"hidden_act":"silu","attention_bias":false,' +
    '"convolution_bias":false,"scale_input":false}}';
var
  dir, gen: TFileName;
  probe: TParakeetConfigProbe;
  start, eos: integer;

  // LoadConfig with aGen as generation_config.json ('' for none): true and
  // the tokens when it is accepted, false when it raises EInferError
  function Load(const aGen: RawUtf8): boolean;
  begin
    start := -100;
    eos := -100;
    DeleteFile(gen);
    if aGen <> '' then
      FileFromString(aGen, gen);
    probe := nil;
    try
      try
        probe := TParakeetConfigProbe.CreateConfig(dir);
        start := probe.Config.Start;
        eos := probe.Config.Eos;
        result := true;
      except
        on EInferError do
          result := false;
      end;
    finally
      probe.Free;
    end;
  end;

begin
  dir := TemporaryFileName;
  Check(ForceDirectories(dir), 'folder');
  dir := IncludeTrailingPathDelimiter(dir);
  gen := dir + 'generation_config.json';
  FileFromString(CONFIG, dir + 'config.json');
  try
    // without the file: the blank, no end token (our rule)
    CheckUtf8(Load('') and (start = 9) and (eos = -1), 'no file: % %',
      [start, eos]);
    CheckUtf8(Load('{"decoder_start_token_id":9,"eos_token_id":3}') and
      (start = 9) and (eos = 3), 'file: % %', [start, eos]);
    CheckUtf8(Load('{"decoder_start_token_id":4,"eos_token_id":3}') and
      (start = 4) and (eos = 3), 'start not the blank: % %', [start, eos]);
    // a file must hold both as JSON integers of the vocabulary
    Check(not Load('{"decoder_start_token_id":9}'), 'no eos_token_id');
    Check(not Load('{"eos_token_id":3}'), 'no decoder_start_token_id');
    Check(not Load('{"decoder_start_token_id":9,"eos_token_id":null}'), 'null');
    Check(not Load('{"decoder_start_token_id":9,"eos_token_id":true}'), 'true');
    Check(not Load('{"decoder_start_token_id":9,"eos_token_id":10}'),
      'outside the vocabulary');
    Check(not Load('{"decoder_start_token_id":-1,"eos_token_id":3}'),
      'negative start');
    Check(not Load('not json'), 'no JSON');
  finally
    DeleteFile(gen);
    DeleteFile(dir + 'config.json');
    RemoveDir(dir);
  end;
end;

end.
