/// native inference engine - the audio encoder of Qwen3-ASR (docs/native-asr.md)
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - written anew from the published architecture (looked up in transformers
//   5.19.0, modeling_qwen3_asr.py, Apache-2.0; no code taken) and checked
//   against tests/data/infer-ref/asr-qwen3:
//   * the features ([mel bins, frames], frames a multiple of 100) are cut into
//     chunks of 100 frames; each chunk runs through three 3x3 convolutions of
//     stride 2 and padding 1 (each followed by the exact GELU), so 128 x 100
//     becomes 480 channels x 16 x 13; every one of the 13 time steps is the
//     vector channel * 16 + frequency, mapped by a linear layer without bias to
//     the hidden width, plus the sinusoidal position 0..12 of the step within
//     its chunk
//   * a chunk keeps the steps its valid frames reach (three times
//     (n - 1) div 2 + 1); the kept steps of all chunks form one sequence
//   * pre-norm encoder layers (LayerNorm, attention, residual; LayerNorm, fc1,
//     GELU, fc2, residual) attend within windows of the sequence: the longest
//     kept chunk times n_window_infer / 100 steps (104 for audio of a full
//     chunk or more), the last window shorter
//   * ln_post, then the projector (linear, GELU, linear) to the width of the
//     decoder: one row per <|audio_pad|> of the prompt
// - the weights (BF16 or F32 in the file) are widened to F32 at load
// - the model is immutable after loading; Encode allocates its own buffers
unit mormot.ai.infer.model.qwen3asr;

{
  *****************************************************************************

    - TQwen3AsrEncoderConfig: the settings of audio_config
    - TQwen3AsrEncoder: weights checked and widened at load, Encode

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
  mormot.ai.infer.loader.safetensors,
  mormot.ai.infer.backend;

type
  /// the settings of the audio encoder (audio_config of config.json)
  TQwen3AsrEncoderConfig = record
    /// mel bins of the features (num_mel_bins, 128)
    MelBins: PtrInt;
    /// channels of the convolutions (downsample_hidden_size, 480)
    Channels: PtrInt;
    /// the frequency rows after the three convolutions (16 for 128 bins)
    ConvFreq: PtrInt;
    /// the hidden width of the encoder layers (d_model)
    Hidden: PtrInt;
    /// encoder layers, attention heads and their width
    Layers, Heads, HeadDim: PtrInt;
    /// the width of fc1 (encoder_ffn_dim)
    Ffn: PtrInt;
    /// the width of the projector's output (output_dim = the decoder's hidden)
    OutputDim: PtrInt;
    /// frames per chunk (2 * n_window, 100)
    ChunkFrames: PtrInt;
    /// steps per chunk after the convolutions (13 for 100 frames)
    ChunkSteps: PtrInt;
    /// chunks per attention window (n_window_infer div ChunkFrames, 8)
    WindowChunks: PtrInt;
    /// rows of the sinusoidal position table (max_position_embeddings, 13)
    MaxPositions: PtrInt;
    /// epsilon of every LayerNorm (nn.LayerNorm's default)
    LayerNormEps: double;
  end;

  /// the weights of one encoder layer, widened to F32
  TQwen3AsrLayer = record
    AttnNorm, AttnNormBias, FfnNorm, FfnNormBias: PSingleArray;
    Q, K, V, O, Fc1, Fc2: TInferWeight;
    QBias, KBias, VBias, OBias, Fc1Bias, Fc2Bias: PSingleArray;
  end;
  TQwen3AsrLayerDynArray = array of TQwen3AsrLayer;

  /// called with the stages of Encode, for diagnosis and tests: 'embed' (the
  // rows entering layer 0), 'layer00' .. (the output of each layer),
  // 'ln_post' and 'projector' - aValues is [aRows, aCols], valid during the
  // call only
  TOnQwen3AsrState = procedure(const aName: RawUtf8; aValues: PSingleArray;
    aRows, aCols: PtrInt) of object;

  /// the audio encoder and projector of a Qwen3-ASR checkpoint
  TQwen3AsrEncoder = class
  protected
    fConfig: TQwen3AsrEncoderConfig;
    fFile: TSafeTensorsFile;
    fBackend: TInferBackend;
    fOwned: array of TSingleDynArray;
    fConv1, fConv2, fConv3, fConvOut, fProj1, fProj2: TInferWeight;
    fConv1Bias, fConv2Bias, fConv3Bias, fProj1Bias, fProj2Bias: PSingleArray;
    fPostNorm, fPostNormBias: PSingleArray;
    fPositions: TSingleDynArray; // [ChunkSteps, Hidden]: the positions in use
    fLayer: TQwen3AsrLayerDynArray;
    procedure LoadConfig(const aConfigFile: TFileName);
    procedure LoadWeights;
    function Widened(const aName: RawUtf8; const aDims: array of Int64): PSingleArray;
    function Matrix(const aName: RawUtf8; aOut, aIn: Int64): TInferWeight;
    /// one convolution of a chunk: aIn is [aH, aW, aC] (channels last),
    // aOut [aH', aW', Channels] after bias and GELU; aCols the scratch of
    // im2col
    procedure Conv(aIn: PSingleArray; aH, aW, aC: PtrInt; const aWeight: TInferWeight;
      aBias: PSingleArray; aCols, aOut: PSingleArray; out aOutH, aOutW: PtrInt);
  public
    /// load <aFolder>config.json (audio_config) and the tensors under
    // model.audio_tower. and model.multi_modal_projector. of
    // <aFolder>model.safetensors - raises EInferError on another layout
    // - aBackend is not owned and must outlive the encoder
    constructor Create(const aFolder: TFileName; aBackend: TInferBackend);
    /// forget the weights on the backend, unmap the file
    destructor Destroy; override;
    /// the rows Encode gives for aValid valid frames (the <|audio_pad|> count)
    function TokenCount(aValid: PtrInt): PtrInt;
    /// encode the features aFeatures ([MelBins, aFrames], mel-major as
    // TInferMelFrontEnd gives them; aFrames a multiple of ChunkFrames, the
    // first aValid frames valid) to aRows = [TokenCount(aValid), OutputDim];
    // the frames from aValid on count as zero, whatever aFeatures holds there
    procedure Encode(aFeatures: PSingleArray; aFrames, aValid: PtrInt;
      out aRows: TSingleDynArray; const aOnState: TOnQwen3AsrState = nil);
    /// the settings
    property Config: TQwen3AsrEncoderConfig
      read fConfig;
    /// the backend (not owned)
    property Backend: TInferBackend
      read fBackend;
  end;


implementation

const
  TOWER = 'model.audio_tower.';
  PROJ = 'model.multi_modal_projector.';


{ TQwen3AsrEncoder }

// steps after one 3x3 convolution of stride 2 and padding 1; 0 stays 0
function Halved(n: PtrInt): PtrInt;
begin
  if n > 0 then
    result := (n - 1) div 2 + 1
  else
    result := 0;
end;

function Steps(aFrames: PtrInt): PtrInt;
begin
  result := Halved(Halved(Halved(aFrames)));
end;

// the element count a * b * c of a single buffer, refused when its bytes would
// not fit a PtrInt (so no product or offset of the buffer can wrap)
function Elements(a, b, c: Int64; const aWhat: RawUtf8): PtrInt;
const
  MAX_ELEMENTS = High(PtrInt) div SizeOf(single);
begin
  if (a < 0) or (b < 0) or (c < 0) or
     ((b <> 0) and (a > MAX_ELEMENTS div b)) or
     ((c <> 0) and (a * b > MAX_ELEMENTS div c)) then
    EInferError.RaiseUtf8('TQwen3AsrEncoder.Encode: % of % x % x % values is ' +
      'too large', [aWhat, a, b, c]);
  result := a * b * c;
end;

constructor TQwen3AsrEncoder.Create(const aFolder: TFileName;
  aBackend: TInferBackend);
var
  folder: TFileName;
begin
  inherited Create;
  if aBackend = nil then
    EInferError.RaiseUtf8('%.Create: no backend', [self]);
  fBackend := aBackend;
  folder := IncludeTrailingPathDelimiter(aFolder);
  LoadConfig(folder + 'config.json');
  fFile := TSafeTensorsFile.OpenFolder(folder);
  LoadWeights;
end;

destructor TQwen3AsrEncoder.Destroy;
var
  i: PtrInt;
begin
  if fBackend <> nil then
    for i := 0 to high(fOwned) do
      InferForgetBytes(fBackend, pointer(fOwned[i]),
        length(fOwned[i]) * SizeOf(single));
  fFile.Free;
  inherited Destroy;
end;

procedure TQwen3AsrEncoder.LoadConfig(const aConfigFile: TFileName);
var
  doc: TDocVariantData;
  a: PDocVariantData;
  i: PtrInt;
const
  KEYS: array[0..9] of RawUtf8 = ('num_mel_bins', 'downsample_hidden_size',
    'd_model', 'encoder_layers', 'encoder_attention_heads', 'encoder_ffn_dim',
    'output_dim', 'n_window', 'n_window_infer', 'max_position_embeddings');
begin
  if not doc.InitJsonFromFile(aConfigFile, JSON_FAST_FLOAT) then
    EInferError.RaiseUtf8('%: cannot read %', [self, aConfigFile]);
  if doc.U['model_type'] <> 'qwen3_asr' then
    EInferError.RaiseUtf8('%: model_type "%" is not qwen3_asr',
      [self, doc.U['model_type']]);
  if not doc.GetAsObject('audio_config', a) then
    EInferError.RaiseUtf8('%: % has no audio_config', [self, aConfigFile]);
  for i := 0 to high(KEYS) do
    if a^.GetValueIndex(KEYS[i]) < 0 then
      EInferError.RaiseUtf8('%: audio_config has no "%"', [self, KEYS[i]]);
  if a^.U['activation_function'] <> 'gelu' then
    EInferError.RaiseUtf8('%: activation_function "%" not supported (exact gelu ' +
      'only)', [self, a^.U['activation_function']]);
  if a^.B['scale_embedding'] then
    EInferError.RaiseUtf8('%: scale_embedding not supported', [self]);
  fConfig.MelBins := a^.I['num_mel_bins'];
  fConfig.Channels := a^.I['downsample_hidden_size'];
  fConfig.Hidden := a^.I['d_model'];
  fConfig.Layers := a^.I['encoder_layers'];
  fConfig.Heads := a^.I['encoder_attention_heads'];
  fConfig.Ffn := a^.I['encoder_ffn_dim'];
  fConfig.OutputDim := a^.I['output_dim'];
  fConfig.ChunkFrames := 2 * a^.I['n_window'];
  fConfig.MaxPositions := a^.I['max_position_embeddings'];
  fConfig.LayerNormEps := 1e-5;
  if (fConfig.MelBins < 8) or (fConfig.MelBins > 4096) or
     (fConfig.Channels < 1) or (fConfig.Channels > 65536) or
     (fConfig.Hidden < 2) or (fConfig.Hidden > 65536) or
     (fConfig.Layers < 1) or (fConfig.Layers > 1024) or
     (fConfig.Heads < 1) or (fConfig.Hidden mod fConfig.Heads <> 0) or
     (fConfig.Ffn < 1) or (fConfig.Ffn > 1 shl 20) or
     (fConfig.OutputDim < 1) or (fConfig.OutputDim > 65536) or
     (fConfig.ChunkFrames < 8) or (fConfig.ChunkFrames > 4096) or
     (a^.I['n_window_infer'] mod fConfig.ChunkFrames <> 0) or
     (a^.I['n_window_infer'] < fConfig.ChunkFrames) or
     (a^.I['n_window_infer'] > 1 shl 20) or
     (a^.I['num_key_value_heads'] <> fConfig.Heads) then
    EInferError.RaiseUtf8('%: unsupported audio_config in %', [self, aConfigFile]);
  fConfig.HeadDim := fConfig.Hidden div fConfig.Heads;
  fConfig.WindowChunks := a^.I['n_window_infer'] div fConfig.ChunkFrames;
  fConfig.ConvFreq := Steps(fConfig.MelBins);
  fConfig.ChunkSteps := Steps(fConfig.ChunkFrames);
  // the positions of the steps of a chunk must be in the table
  if fConfig.MaxPositions < fConfig.ChunkSteps then
    EInferError.RaiseUtf8('%: % positions for % steps per chunk',
      [self, fConfig.MaxPositions, fConfig.ChunkSteps]);
end;

function TQwen3AsrEncoder.Widened(const aName: RawUtf8;
  const aDims: array of Int64): PSingleArray;
var
  t: PInferTensor;
  dims: TInt64DynArray;
  i, n: PtrInt;
begin
  t := fFile.Tensor(aName);
  if not InferShapeIs(t^, aDims) then
  begin
    SetLength(dims, length(aDims));
    for i := 0 to high(aDims) do
      dims[i] := aDims[i];
    EInferError.RaiseUtf8('%: % has shape %, expected %',
      [self, aName, InferShapeText(t^.Shape), InferShapeText(dims)]);
  end;
  if not (t^.DType in [idtF32, idtBF16, idtF16]) then
    EInferError.RaiseUtf8('%: % is %, not supported here',
      [self, aName, INFER_DTYPE_NAME[t^.DType]]);
  if t^.Count > High(PtrInt) div SizeOf(single) then
    EInferError.RaiseUtf8('%: % too large', [self, aName]);
  // BF16 is the upper half of an F32, F16 a subset of it: widening is exact
  n := length(fOwned);
  SetLength(fOwned, n + 1);
  SetLength(fOwned[n], t^.Count);
  InferRowToF32(t^.Data, t^.DType, 0, t^.Count, pointer(fOwned[n]));
  result := pointer(fOwned[n]);
end;

function TQwen3AsrEncoder.Matrix(const aName: RawUtf8; aOut, aIn: Int64): TInferWeight;
begin
  result := InferWeight(Widened(aName, [aOut, aIn]), idtF32);
end;

procedure TQwen3AsrEncoder.LoadWeights;
var
  i, j, half: PtrInt;
  h, c, f: Int64;
  p: RawUtf8;
  l: ^TQwen3AsrLayer;
  used: PtrInt;
  inc_: double;
begin
  h := fConfig.Hidden;
  c := fConfig.Channels;
  f := fConfig.Ffn;
  // a convolution weight [out, in, 3, 3] is the matrix [out, in * 9] whose
  // columns run (in, ky, kx) - the order Conv lays the columns out in
  fConv1 := InferWeight(Widened(TOWER + 'conv2d1.weight', [c, 1, 3, 3]), idtF32);
  fConv1Bias := Widened(TOWER + 'conv2d1.bias', [c]);
  fConv2 := InferWeight(Widened(TOWER + 'conv2d2.weight', [c, c, 3, 3]), idtF32);
  fConv2Bias := Widened(TOWER + 'conv2d2.bias', [c]);
  fConv3 := InferWeight(Widened(TOWER + 'conv2d3.weight', [c, c, 3, 3]), idtF32);
  fConv3Bias := Widened(TOWER + 'conv2d3.bias', [c]);
  fConvOut := Matrix(TOWER + 'conv_out.weight', h, c * fConfig.ConvFreq);
  fPostNorm := Widened(TOWER + 'ln_post.weight', [h]);
  fPostNormBias := Widened(TOWER + 'ln_post.bias', [h]);
  fProj1 := Matrix(PROJ + 'linear_1.weight', h, h);
  fProj1Bias := Widened(PROJ + 'linear_1.bias', [h]);
  fProj2 := Matrix(PROJ + 'linear_2.weight', fConfig.OutputDim, h);
  fProj2Bias := Widened(PROJ + 'linear_2.bias', [fConfig.OutputDim]);
  used := 13;
  SetLength(fLayer, fConfig.Layers);
  for i := 0 to fConfig.Layers - 1 do
  begin
    p := FormatUtf8('%layers.%.', [TOWER, i]);
    l := @fLayer[i];
    l^.AttnNorm := Widened(p + 'self_attn_layer_norm.weight', [h]);
    l^.AttnNormBias := Widened(p + 'self_attn_layer_norm.bias', [h]);
    l^.Q := Matrix(p + 'self_attn.q_proj.weight', h, h);
    l^.QBias := Widened(p + 'self_attn.q_proj.bias', [h]);
    l^.K := Matrix(p + 'self_attn.k_proj.weight', h, h);
    l^.KBias := Widened(p + 'self_attn.k_proj.bias', [h]);
    l^.V := Matrix(p + 'self_attn.v_proj.weight', h, h);
    l^.VBias := Widened(p + 'self_attn.v_proj.bias', [h]);
    l^.O := Matrix(p + 'self_attn.out_proj.weight', h, h);
    l^.OBias := Widened(p + 'self_attn.out_proj.bias', [h]);
    l^.FfnNorm := Widened(p + 'final_layer_norm.weight', [h]);
    l^.FfnNormBias := Widened(p + 'final_layer_norm.bias', [h]);
    l^.Fc1 := Matrix(p + 'fc1.weight', f, h);
    l^.Fc1Bias := Widened(p + 'fc1.bias', [f]);
    l^.Fc2 := Matrix(p + 'fc2.weight', h, f);
    l^.Fc2Bias := Widened(p + 'fc2.bias', [h]);
    inc(used, 16);
  end;
  // every tensor of the tower and the projector must be understood; the
  // decoder's (model.language_model.) belong to another model
  j := 0;
  for i := 0 to high(fFile.Tensors) do
    if IdemPChar(pointer(fFile.Tensors[i].Name), 'MODEL.AUDIO_TOWER.') or
       IdemPChar(pointer(fFile.Tensors[i].Name), 'MODEL.MULTI_MODAL_PROJECTOR.') then
      inc(j);
  if j <> used then
    EInferError.RaiseUtf8('%: % tensors of the encoder in the file, % understood',
      [self, j, used]);
  // the sinusoidal positions: sin over the first half of the channels, cos
  // over the second, timescales 10000^(-i / (half - 1))
  half := h div 2;
  if (h and 1 <> 0) or (half < 2) then
    EInferError.RaiseUtf8('%: d_model % is not even', [self, h]);
  // only the ChunkSteps positions of a chunk are used (MaxPositions checked)
  SetLength(fPositions, fConfig.ChunkSteps * h);
  inc_ := Ln(10000.0) / (half - 1);
  for i := 0 to fConfig.ChunkSteps - 1 do
    for j := 0 to half - 1 do
    begin
      fPositions[i * h + j] := Sin(i * Exp(-inc_ * j));
      fPositions[i * h + half + j] := Cos(i * Exp(-inc_ * j));
    end;
end;

function TQwen3AsrEncoder.TokenCount(aValid: PtrInt): PtrInt;
begin
  if aValid <= 0 then
    result := 0
  else
    result := (aValid div fConfig.ChunkFrames) * fConfig.ChunkSteps +
      Steps(aValid mod fConfig.ChunkFrames);
end;

procedure TQwen3AsrEncoder.Conv(aIn: PSingleArray; aH, aW, aC: PtrInt;
  const aWeight: TInferWeight; aBias: PSingleArray; aCols, aOut: PSingleArray;
  out aOutH, aOutW: PtrInt);
var
  oy, ox, ch, ky, kx, y, x: PtrInt;
  col: PSingleArray;
begin
  aOutH := Halved(aH);
  aOutW := Halved(aW);
  // im2col: one row of aC * 9 values per output position, in the order
  // (channel, ky, kx) of the weight; outside the input: the zero padding
  for oy := 0 to aOutH - 1 do
    for ox := 0 to aOutW - 1 do
    begin
      col := @aCols[(oy * aOutW + ox) * aC * 9];
      for ky := 0 to 2 do
      begin
        y := 2 * oy + ky - 1;
        for kx := 0 to 2 do
        begin
          x := 2 * ox + kx - 1;
          if (y < 0) or (y >= aH) or (x < 0) or (x >= aW) then
            for ch := 0 to aC - 1 do
              col^[ch * 9 + ky * 3 + kx] := 0
          else
            for ch := 0 to aC - 1 do
              col^[ch * 9 + ky * 3 + kx] := aIn^[(y * aW + x) * aC + ch];
        end;
      end;
    end;
  fBackend.Linear(aCols, aOutH * aOutW, aC * 9, aWeight, fConfig.Channels, aBias, aOut);
  fBackend.Gelu(aOut, aOutH * aOutW * fConfig.Channels);
end;

procedure TQwen3AsrEncoder.Encode(aFeatures: PSingleArray; aFrames, aValid: PtrInt;
  out aRows: TSingleDynArray; const aOnState: TOnQwen3AsrState);
var
  chunks, k, n, kept, maxKept, window, w0, wl, i, j, t, ch, fr: PtrInt;
  h, c, mels, cf, cs, oh, ow, oh2, ow2, oh3, ow3: PtrInt;
  input, buf1, buf2, cols, flat, stepRows, hidden, normed, q, kk, v, ctx, ffn,
    scores: TSingleDynArray;
  l: ^TQwen3AsrLayer;
  src: PSingleArray;
  name: RawUtf8;
begin
  aRows := nil;
  cf := fConfig.ChunkFrames;
  if (aFeatures = nil) or (aFrames <= 0) or (aFrames mod cf <> 0) or
     (aValid <= 0) or (aValid > aFrames) then
    EInferError.RaiseUtf8('%.Encode: % valid of % frames (a multiple of %)',
      [self, aValid, aFrames, cf]);
  // the features themselves: [MelBins, aFrames] addressable
  Elements(fConfig.MelBins, aFrames, 1, 'the features');
  h := fConfig.Hidden;
  c := fConfig.Channels;
  mels := fConfig.MelBins;
  cs := fConfig.ChunkSteps;
  chunks := aFrames div cf;
  n := TokenCount(aValid);
  // the buffers of one chunk (channels last) and of the sequence
  SetLength(input, Elements(mels, cf, 1, 'the chunk'));
  SetLength(buf1, Elements(Halved(mels) * Halved(cf), c, 1, 'conv1'));
  SetLength(buf2, Elements(Halved(Halved(mels)) * Halved(Halved(cf)), c, 1,
    'conv2'));
  // im2col of the largest convolution: conv1 (one input channel) or conv2
  j := Elements(Halved(mels) * Halved(cf), 9, 1, 'im2col');
  i := Elements(Halved(Halved(mels)) * Halved(Halved(cf)), c, 9, 'im2col');
  if j > i then
    i := j;
  SetLength(cols, i);
  SetLength(flat, Elements(cs, c, fConfig.ConvFreq, 'conv_out'));
  SetLength(stepRows, Elements(cs, h, 1, 'the steps'));
  // the sequence: the widest of its buffers checked first
  Elements(n, fConfig.Ffn, 1, 'the feed-forward');
  Elements(n, fConfig.OutputDim, 1, 'the projector');
  SetLength(hidden, Elements(n, h, 1, 'the sequence'));
  // the convolutions, chunk by chunk
  kept := 0;
  maxKept := 0;
  for k := 0 to chunks - 1 do
  begin
    fr := aValid - k * cf; // valid frames of this chunk
    if fr > cf then
      fr := cf;
    t := Steps(fr);
    if t > maxKept then
      maxKept := t;
    if t = 0 then
      continue;
    // [mel, frame] of the chunk, channels last with one channel
    // the frames past aValid as zeros, the steps at the cut see them
    for i := 0 to mels - 1 do
    begin
      MoveFast(aFeatures^[i * aFrames + k * cf], input[i * cf], fr * SizeOf(single));
      if fr < cf then
        FillCharFast(input[i * cf + fr], (cf - fr) * SizeOf(single), 0);
    end;
    Conv(pointer(input), mels, cf, 1, fConv1, fConv1Bias, pointer(cols),
      pointer(buf1), oh, ow);
    Conv(pointer(buf1), oh, ow, c, fConv2, fConv2Bias, pointer(cols),
      pointer(buf2), oh2, ow2);
    Conv(pointer(buf2), oh2, ow2, c, fConv3, fConv3Bias, pointer(cols),
      pointer(buf1), oh3, ow3);
    if (oh3 <> fConfig.ConvFreq) or (ow3 <> cs) then
      EInferError.RaiseUtf8('%.Encode: convolutions gave % x %', [self, oh3, ow3]);
    // step x: the vector channel * ConvFreq + frequency
    for i := 0 to cs - 1 do
      for ch := 0 to c - 1 do
        for j := 0 to oh3 - 1 do
          flat[(i * c + ch) * oh3 + j] := buf1[(j * cs + i) * c + ch];
    fBackend.Linear(pointer(flat), cs, c * oh3, fConvOut, h, nil, pointer(stepRows));
    for i := 0 to t - 1 do
    begin
      src := @stepRows[i * h];
      for j := 0 to h - 1 do
        hidden[(kept + i) * h + j] := src^[j] + fPositions[i * h + j];
    end;
    inc(kept, t);
  end;
  if kept <> n then
    EInferError.RaiseUtf8('%.Encode: % rows, expected %', [self, kept, n]);
  // free the chunk buffers before the layers
  input := nil;
  buf1 := nil;
  buf2 := nil;
  cols := nil;
  flat := nil;
  stepRows := nil;
  if Assigned(aOnState) then
    aOnState('embed', pointer(hidden), n, h);
  // the layers: attention within windows of the longest kept chunk times
  // WindowChunks rows
  window := maxKept * fConfig.WindowChunks;
  SetLength(normed, n * h);
  SetLength(q, n * h);
  SetLength(kk, n * h);
  SetLength(v, n * h);
  SetLength(ctx, n * h);
  SetLength(ffn, n * fConfig.Ffn);
  if n < window then
    SetLength(scores, Elements(n, n, 1, 'the scores'))
  else
    SetLength(scores, Elements(window, window, 1, 'the scores'));
  for i := 0 to fConfig.Layers - 1 do
  begin
    l := @fLayer[i];
    fBackend.LayerNorm(pointer(hidden), n, h, l^.AttnNorm, l^.AttnNormBias,
      fConfig.LayerNormEps, pointer(normed));
    fBackend.Linear(pointer(normed), n, h, l^.Q, h, l^.QBias, pointer(q));
    fBackend.Linear(pointer(normed), n, h, l^.K, h, l^.KBias, pointer(kk));
    fBackend.Linear(pointer(normed), n, h, l^.V, h, l^.VBias, pointer(v));
    w0 := 0;
    while w0 < n do
    begin
      wl := n - w0;
      if wl > window then
        wl := window;
      fBackend.Attention(@q[w0 * h], @kk[w0 * h], @v[w0 * h], wl, fConfig.Heads,
        fConfig.HeadDim, nil, pointer(scores), @ctx[w0 * h]);
      inc(w0, wl);
    end;
    fBackend.Linear(pointer(ctx), n, h, l^.O, h, l^.OBias, pointer(normed));
    fBackend.Add(pointer(hidden), pointer(normed), n * h);
    fBackend.LayerNorm(pointer(hidden), n, h, l^.FfnNorm, l^.FfnNormBias,
      fConfig.LayerNormEps, pointer(normed));
    fBackend.Linear(pointer(normed), n, h, l^.Fc1, fConfig.Ffn, l^.Fc1Bias,
      pointer(ffn));
    fBackend.Gelu(pointer(ffn), n * fConfig.Ffn);
    fBackend.Linear(pointer(ffn), n, fConfig.Ffn, l^.Fc2, h, l^.Fc2Bias,
      pointer(normed));
    fBackend.Add(pointer(hidden), pointer(normed), n * h);
    if Assigned(aOnState) then
    begin
      name := FormatUtf8('layer%', [i]);
      if i < 10 then
        name := FormatUtf8('layer0%', [i]);
      aOnState(name, pointer(hidden), n, h);
    end;
  end;
  fBackend.LayerNorm(pointer(hidden), n, h, fPostNorm, fPostNormBias,
    fConfig.LayerNormEps, pointer(hidden));
  if Assigned(aOnState) then
    aOnState('ln_post', pointer(hidden), n, h);
  // the projector
  fBackend.Linear(pointer(hidden), n, h, fProj1, h, fProj1Bias, pointer(normed));
  fBackend.Gelu(pointer(normed), n * h);
  SetLength(aRows, n * fConfig.OutputDim);
  fBackend.Linear(pointer(normed), n, h, fProj2, fConfig.OutputDim, fProj2Bias,
    pointer(aRows));
  if Assigned(aOnState) then
    aOnState('projector', pointer(aRows), n, fConfig.OutputDim);
end;


end.
