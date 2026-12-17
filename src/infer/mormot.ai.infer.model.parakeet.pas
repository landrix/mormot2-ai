/// native inference engine - Parakeet TDT: encoder, decoder, text (docs/native-asr.md)
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - written anew from the published architecture (looked up in transformers
//   5.19.0, modeling_parakeet.py, Apache-2.0; no code taken) and checked
//   against tests/data/infer-ref/asr-parakeet:
//   * the features ([frames, mel bins], frame-major) are one image of one
//     channel; a 3x3 convolution of stride 2 and padding 1 (with ReLU), then
//     twice a depthwise 3x3 convolution of stride 2 and padding 1, a pointwise
//     convolution and ReLU, give 256 channels x 16 frequencies per step of 8
//     frames; after each stage the steps past the valid length are zero; every
//     step is the vector channel * 16 + frequency, mapped by a linear layer
//     with bias to the hidden width
//   * only the valid steps enter the layers (our design; the reference data
//     check the valid rows only, also of a clip with a padded row)
//   * FastConformer layers: x += FF1(LN x) / 2; x += relative attention(LN
//     x); x += conv module(LN x); x += FF2(LN x) / 2; x := LN x - FF is
//     linear, SiLU, linear without biases
//   * the attention (Transformer-XL style, no biases): the score of query i
//     and key j is ((q_i + u) . k_j + (q_i + v) . r_(i-j)) / sqrt(head dim),
//     r_p the relative position p (sin and cos interleaved, 10000^(-2k/d))
//     through a projection of its own
//   * the conv module: pointwise to twice the width, GLU over the channels,
//     depthwise convolution over time (kernel 9, same padding), BatchNorm with
//     its running statistics (folded into the depthwise weights at load),
//     SiLU, pointwise
//   * the projector of the joint network (linear with bias) maps every row to
//     the decoder's width
//   * the decoder (prediction network): an embedding of the last token, LSTM
//     layers and a linear with bias; the joint network adds an encoder row
//     and the decoder's output, ReLU, and one linear gives the token logits
//     (the blank last) followed by one logit per duration
//   * the greedy search (generation_parakeet.py): see TParakeetGreedy
//   * the text: the pieces of tokenizer.json, U+2581 as space (Metaspace)
// - the weights are widened to F32 at load
// - the model is immutable after loading; Encode allocates its own buffers
unit mormot.ai.infer.model.parakeet;

{
  *****************************************************************************

    - TParakeetConfig: the settings of config.json and generation_config.json
    - TParakeetEncoder: weights checked and widened at load, Encode
    - TParakeetGreedy: the greedy search of a TDT transducer
    - TParakeetDecoder: the prediction and joint networks, Decode
    - TParakeetText: token ids to text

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
  mormot.ai.infer.backend,
  mormot.ai.infer.backend.cpu;

type
  /// the settings of a Parakeet TDT checkpoint (config.json)
  TParakeetConfig = record
    /// mel bins of the features (num_mel_bins, 128)
    MelBins: PtrInt;
    /// channels of the subsampling convolutions (256)
    SubChannels: PtrInt;
    /// stages of stride 2 in the subsampling (log2 subsampling_factor, 3)
    SubStages: PtrInt;
    /// the frequency rows after the subsampling (16 for 128 bins)
    SubFreq: PtrInt;
    /// the hidden width of the encoder layers (hidden_size)
    Hidden: PtrInt;
    /// encoder layers, attention heads and their width
    Layers, Heads, HeadDim: PtrInt;
    /// the width of the feed-forward blocks (intermediate_size)
    Ffn: PtrInt;
    /// the kernel of the depthwise convolution of the conv module (odd)
    ConvKernel: PtrInt;
    /// the width of the decoder and the joint network (decoder_hidden_size)
    DecoderHidden: PtrInt;
    /// LSTM layers of the decoder (num_decoder_layers)
    DecoderLayers: PtrInt;
    /// tokens of the vocabulary, the blank included (vocab_size)
    Vocab: PtrInt;
    /// the blank token (blank_token_id)
    Blank: PtrInt;
    /// the frames each duration output of the joint network advances: our
    // rule takes only 0, 1, 2 ... (Durations[i] = i), the one mapping the
    // reference data checks, and refuses any other list
    Durations: TIntegerDynArray;
    /// the bound of the search: MaxSymbols * RowCount(frames) steps in all,
    // the start token counted (max_symbols_per_step); it does not limit the
    // steps of one row
    MaxSymbols: PtrInt;
    /// the token the search starts from (decoder_start_token_id, the blank)
    Start: integer;
    /// the token that ends the search (eos_token_id of generation_config.json);
    // -1 for none
    Eos: integer;
    /// epsilon of every LayerNorm and of the BatchNorm (1e-5, our constant:
    // config.json names none)
    LayerNormEps, BatchNormEps: double;
  end;

  /// the weights of one encoder layer, widened to F32
  TParakeetLayer = record
    Ff1Norm, Ff1NormBias, AttnNorm, AttnNormBias, ConvNorm, ConvNormBias,
      Ff2Norm, Ff2NormBias, OutNorm, OutNormBias: PSingleArray;
    Ff1Up, Ff1Down, Ff2Up, Ff2Down, Q, K, V, O, RelK, Pw1, Pw2: TInferWeight;
    /// [Heads, HeadDim]: the content and position biases of the queries
    BiasU, BiasV: PSingleArray;
    /// [ConvKernel, Hidden] (tap-major): the depthwise weights times the
    // BatchNorm scale
    Depthwise: PSingleArray;
    /// [Hidden]: the BatchNorm shift after the depthwise convolution
    DepthwiseBias: PSingleArray;
  end;
  TParakeetLayerDynArray = array of TParakeetLayer;

  /// called with the stages of Encode, for diagnosis and tests: 'subsampling'
  // (the rows entering layer 0), 'layer00' .. (the output of each layer) and
  // 'projected' - aValues is [aRows, aCols], valid during the call only
  TOnParakeetState = procedure(const aName: RawUtf8; aValues: PSingleArray;
    aRows, aCols: PtrInt) of object;

  /// the part of a Parakeet TDT checkpoint shared by its pieces: the settings,
  // the mapped file and the weights widened to F32
  TParakeetWeights = class
  protected
    fConfig: TParakeetConfig;
    fFile: TSafeTensorsFile;
    fBackend: TInferBackend;
    fOwned: array of TSingleDynArray;
    procedure LoadConfig(const aFolder: TFileName);
    /// the tensors of this piece, checked and widened
    procedure LoadWeights; virtual; abstract;
    function Owned(aCount: PtrInt): PSingleArray;
    function Widened(const aName: RawUtf8; const aDims: array of Int64): PSingleArray;
    function Matrix(const aName: RawUtf8; aOut, aIn: Int64): TInferWeight;
    /// the number of tensors of the file whose name starts with one of aPrefixes
    // (upper case, as IdemPChar wants them)
    function TensorsUnder(const aPrefixes: array of RawUtf8): PtrInt;
  public
    /// load <aFolder>config.json, <aFolder>generation_config.json and the
    // tensors of this piece of <aFolder>model.safetensors - raises
    // EInferError on another layout
    // - our rule for a checkpoint without generation_config.json (Parakeet
    // Ultra): the search starts from the blank and has no end token
    // - aBackend is not owned and must outlive the object
    constructor Create(const aFolder: TFileName; aBackend: TInferBackend); virtual;
    /// forget the weights on the backend, unmap the file
    destructor Destroy; override;
    /// the encoder rows of aFrames frames: SubStages times (n - 1) div 2 + 1
    function RowCount(aFrames: PtrInt): PtrInt;
    /// the settings
    property Config: TParakeetConfig
      read fConfig;
    /// the backend (not owned)
    property Backend: TInferBackend
      read fBackend;
  end;

  /// the encoder and the encoder projector of a Parakeet TDT checkpoint
  TParakeetEncoder = class(TParakeetWeights)
  protected
    fSubConv: TInferWeight; // [SubChannels, 9]
    fSubConvBias: PSingleArray;
    fSubDepthwise: array of PSingleArray; // [9, SubChannels] tap-major
    fSubDepthwiseBias: array of PSingleArray;
    fSubPointwise: array of TInferWeight; // [SubChannels, SubChannels]
    fSubPointwiseBias: array of PSingleArray;
    fSubLinear: TInferWeight; // [Hidden, SubFreq * SubChannels], columns (f, c)
    fSubLinearBias: PSingleArray;
    fProj: TInferWeight;
    fProjBias: PSingleArray;
    fInvFreq: TSingleDynArray; // [Hidden div 2]
    fLayer: TParakeetLayerDynArray;
    procedure LoadWeights; override;
    /// a [C, 1, 3, 3] depthwise weight as [9, C], tap-major
    function TapMajor(const aName: RawUtf8; aChannels, aTaps: PtrInt): PSingleArray;
  public
    /// the tensors under encoder. and encoder_projector.
    // - aBackend must be TInferCpuBackend or TInferCpuFastBackend itself: the
    // attention hands matrices of each call to Linear as weights, which a GPU
    // backend would keep by address
    constructor Create(const aFolder: TFileName; aBackend: TInferBackend); override;
    /// encode aFeatures ([aFrames, MelBins], frame-major as TInferMelFrontEnd
    // gives them for imsNemo, the first aValid frames valid) to aRows =
    // [RowCount(aValid), DecoderHidden], the encoder rows projected for the
    // joint network
    // - every frame of aFeatures enters the first convolution; the steps past
    // the valid length are dropped
    procedure Encode(aFeatures: PSingleArray; aFrames, aValid: PtrInt;
      out aRows: TSingleDynArray; const aOnState: TOnParakeetState = nil);
  end;

/// the relative attention of an encoder layer, as Encode computes it
// - q, k, v and aOut are [aRows, aHeads * aHeadDim]; aPositions is
// [2 aRows - 1, aHeads * aHeadDim], row r the projected relative position
// aRows - 1 - r; aBiasU and aBiasV are [aHeads, aHeadDim]
// - the score of query i and key j: ((q_i + u) . k_j + (q_i + v) .
// p_(i - j)) / sqrt(aHeadDim), softmax over j, times v_j
// - aBackend must be TInferCpuBackend or TInferCpuFastBackend (see
// TParakeetEncoder.Create)
procedure ParakeetAttention(aBackend: TInferBackend; q, k, v, aPositions: PSingleArray;
  aRows, aHeads, aHeadDim: PtrInt; aBiasU, aBiasV, aOut: PSingleArray);

type
  /// the steps of a greedy TDT search, blanks included, the start token not
  TParakeetSteps = record
    /// the token of each step (the blank for a blank)
    Tokens: TIntegerDynArray;
    /// the encoder rows each step advanced
    Durations: TIntegerDynArray;
    /// the encoder row each step read: its time is Frames[i] * 80 ms
    Frames: TIntegerDynArray;
    /// the steps taken
    Count: PtrInt;
  end;

  /// why a resumable search stopped (TParakeetGreedy.Resume)
  // - pstNone: not started, or running
  // - pstPaused: it reached the stop row of a search that is not final; it
  // goes on when Resume gets more rows
  // - pstRows: it reached the stop row of a final search (the offline end)
  // - pstEnd: the end token, on the last step
  // - pstBudget: the length bound or the per-row budget (TParakeetRules)
  // - pstTokens: a further token would give text past MaxNewTokens; the step
  // was not taken
  TParakeetStop = (pstNone, pstPaused, pstRows, pstEnd, pstBudget, pstTokens);

  /// the rules of a resumable search
  TParakeetRules = record
    /// maps the index of a duration logit to its frames
    Durations: TIntegerDynArray;
    /// the blank, the start token and the end token (-1 for none)
    Blank, Start, Eos: integer;
    /// the offline bound: the steps and the start token make at most
    // MaxLength (0 for none)
    MaxLength: PtrInt;
    /// the per-row budget (our rule, causal): before a step on row r the steps
    // and the start token must be fewer than RowBudget * (r + 1) (0 for none)
    RowBudget: PtrInt;
    /// the tokens that give text, indexed by id (nil: no token limit); the
    // end token never counts
    Text: TBooleanDynArray;
    /// at most this many tokens giving text (0 for none): the search ends
    // before a further one
    MaxNewTokens: PtrInt;
  end;

  /// the explicit state of a resumable search: plain data, a copy of it is an
  // independent search (a tentative one) - TParakeetGreedy.Resume allocates
  // Net anew, never writes into it
  TParakeetState = record
    /// the frame (encoder row) of the next step, from the start of the search
    NextRow: PtrInt;
    /// the steps taken plus the start token
    Length: PtrInt;
    /// the row of the last step, -1 before the first
    LastRow: PtrInt;
    /// the token whose Predict is still due (the start token at first), -1
    // when the networks already saw the last token
    Pending: integer;
    /// the steps whose token gives text (TParakeetRules.Text)
    TextTokens: PtrInt;
    /// why it stopped
    Stop: TParakeetStop;
    /// the state of the networks (SaveNet), nil for their zero state
    Net: TSingleDynArray;
  end;

  /// the greedy search of a TDT transducer over abstract networks, by our
  // rules (the reference data check the steps of ordinary speech; most corners
  // below are tested on scripted networks only, the rule for ties not at all):
  // - the decoder starts from its zero state with the start token; it runs
  // again after every token that is not the blank, a blank keeps its output
  // - each step reads the encoder row of the current frame: the token is the
  // argmax of the token logits (blank included), the duration the argmax of
  // the duration logits; a blank of duration 0 advances 1, any other token of
  // duration 0 stays on its frame - there is no limit of tokens per frame
  // - the decoder runs on a token only right before the next step needs it:
  // never after the last step
  // - the search ends when the frame reaches the valid rows, after the end
  // token, or when the steps and the start token make aMaxLength
  // - our rule for ties: the argmax takes the first of equal values
  TParakeetGreedy = class
  protected
    /// run the decoder on aToken from its current state
    procedure Predict(aToken: integer); virtual; abstract;
    /// the joint network on encoder row aFrame and the decoder's output:
    // the argmax of the token logits and of the duration logits
    procedure Joint(aFrame: PtrInt; out aToken, aDuration: integer); virtual; abstract;
    /// the state of the networks into aNet, a new array
    procedure SaveNet(out aNet: TSingleDynArray); virtual; abstract;
    /// set the networks to aNet (nil: their zero state)
    procedure LoadNet(const aNet: TSingleDynArray); virtual; abstract;
  public
    /// the search over aValid encoder rows in one call; aDurations maps the
    // index of a duration logit to its frames
    procedure Search(aValid, aMaxLength: PtrInt; const aDurations: TIntegerDynArray;
      aBlank, aStart, aEos: integer; out aSteps: TParakeetSteps);
    /// a new search: row 0, the start token due, the networks at zero
    // - raises EInferError for a start token below 0
    class procedure Start(const aRules: TParakeetRules; out aState: TParakeetState);
    /// go on with aState over the rows before aStopRow, appending to aSteps
    // (Count is the number of steps, the arrays may be longer)
    // - a search that stopped for any reason but pstPaused does nothing
    // - reaching aStopRow pauses it, or ends it as pstRows when aFinal
    // - rows and bounds are checked before a step, the end token after it;
    // the networks are loaded from aState before the first call to them and
    // saved after the last, so a Resume that calls no network changes only
    // Stop (to pstPaused, pstRows or pstBudget); a stop by the token limit
    // did call them for the step it refused, so Net and Pending change
    // - split at any row, the calls give the steps, the network calls and the
    // state of one call with the same last aStopRow
    // - an exception leaves aState and aSteps.Count as they were
    // - a tentative search runs on a copy of aState with steps of its own: a
    // copy of TParakeetSteps shares its arrays, and appending to both
    // overwrites the other's steps
    procedure Resume(var aState: TParakeetState; aStopRow: PtrInt; aFinal: boolean;
      const aRules: TParakeetRules; var aSteps: TParakeetSteps);
  end;

/// the first row a search may be cut at without cutting into what it did:
// max(1, NextRow, 1 + LastRow) (CutFloor of docs/native-asr-live.md)
function ParakeetCutFloor(const aState: TParakeetState): PtrInt;

type
  /// the LSTM layers of the decoder, widened to F32
  TParakeetLstm = record
    /// [4 * hidden, input] and [4 * hidden, hidden], gates i, f, g, o
    Input, Recurrent: TInferWeight;
    /// [4 * hidden]: bias_ih + bias_hh
    Bias: PSingleArray;
  end;

  /// the prediction and joint networks of a Parakeet TDT checkpoint
  // - immutable after loading: Decode keeps its state in an object of its own
  TParakeetDecoder = class(TParakeetWeights)
  protected
    fEmbed: PSingleArray; // [Vocab, DecoderHidden]
    fLstm: array of TParakeetLstm;
    fProj, fHead: TInferWeight;
    fProjBias, fHeadBias: PSingleArray;
    procedure LoadWeights; override;
  public
    /// the greedy search over aRows ([aValid, DecoderHidden], the projected
    // rows of TParakeetEncoder.Encode) of audio of aFrames frames (the bound
    // of the steps is MaxSymbols * RowCount(aFrames), our rule)
    procedure Decode(aRows: PSingleArray; aValid, aFrames: PtrInt;
      out aSteps: TParakeetSteps);
    /// the joint logits ([Vocab + durations]) of the start token on aRow, one
    // projected encoder row
    function StartLogits(aRow: PSingleArray): TSingleDynArray;
    /// the rules of a stream's search: the tokens of the configuration and the
    // per-row budget MaxSymbols, no length bound and no token limit
    procedure StreamRules(out aRules: TParakeetRules);
  end;

  /// the greedy search on the networks of a TParakeetDecoder: the buffers of
  // one search at a time (not thread-safe), its state in TParakeetState
  TParakeetSearch = class(TParakeetGreedy)
  protected
    fModel: TParakeetDecoder;
    fRows: PSingleArray;
    fFirstRow, fRowCount: PtrInt;
    fState: TSingleDynArray;  // per layer: h [hidden], then c [hidden]
    fGates, fRecur, fOut, fJoint, fLogits: TSingleDynArray;
    procedure Predict(aToken: integer); override;
    procedure Joint(aFrame: PtrInt; out aToken, aDuration: integer); override;
    /// fState, then the decoder's output fOut
    procedure SaveNet(out aNet: TSingleDynArray); override;
    procedure LoadNet(const aNet: TSingleDynArray); override;
  public
    constructor Create(aModel: TParakeetDecoder);
    /// the rows the next steps read: aRows holds aCount projected encoder
    // rows ([aCount, DecoderHidden]), the first of them row aFirstRow of the
    // search; a step on another row raises EInferError
    procedure SetRows(aRows: PSingleArray; aFirstRow, aCount: PtrInt);
  end;

  /// token ids of Parakeet to text, from its tokenizer.json (a BPE model with
  // the Metaspace decoder)
  // - our rule: the blank, ids outside the vocabulary and the control tokens
  // give no text - an added token that is special or reads <...> (<unk>,
  // <pad>, <|endoftext|>, <|nospeech|> ...); the other added tokens of the
  // vocabulary (the digits 0 to 9 of Parakeet) give their piece
  // - Create refuses an added token whose content is not its piece, and one
  // listed twice
  // - a piece may hold U+2581 only as its first character (Create refuses any
  // other vocabulary), so the text has a space exactly where a piece begins
  // with it - the first one dropped
  TParakeetText = class
  protected
    fPieces: TRawUtf8DynArray; // '' for a control token
  public
    /// read aTokenizerFile - raises EInferError on another pipeline
    constructor Create(const aTokenizerFile: TFileName);
    /// the text of aIds: the pieces joined, U+2581 as space, the space the
    // first piece starts with dropped
    function Decode(const aIds: array of integer): RawUtf8;
    /// the ids of the vocabulary
    function Count: integer;
    /// true when aId gives text in Decode: an id of the vocabulary that is
    // not a control token
    function HasText(aId: integer): boolean;
    /// the ids of aSteps that give text (HasText, aEos never), at most
    // aMaxTokens of them - our rules for a piece of a transcription
    // - returns false when a further id gave text past aMaxTokens (cut before
    // it, maybe within a word), or when the search stopped before aRows
    // without the end token (its length bound): no steps for aRows > 0, or
    // the last step ending before row aRows
    function TextIds(const aSteps: TParakeetSteps; aRows, aEos,
      aMaxTokens: PtrInt; out aIds: TIntegerDynArray): boolean;
  end;


implementation

const
  ENC = 'encoder.';
  /// query rows whose scores one head computes at a time: the scratch of a
  // head stays near ATTN_BLOCK * 2n singles however long the audio is
  ATTN_BLOCK = 64;
  /// values per item of the elementwise work on the threads of the backend
  ELEMENTS_ITEM = 32768;
  /// output steps per piece of the subsampling: its first stage then holds
  // about 4 * SUB_CHUNK rows of 64 x 256 values (8 MB) however long the audio
  SUB_CHUNK = 32;

type
  /// the state of one Encode: the items run on the threads of the backend
  TParakeetPass = class
  public
    Backend: TInferBackend;
    Rows, Hidden, Heads, HeadDim: PtrInt;
    Scale: single;
    Q, K, V, R, Ctx: PSingleArray; // [Rows, Hidden], R [2 Rows - 1, Hidden]
    BiasU, BiasV: PSingleArray;
    Scratch: array of TSingleDynArray; // one per head
    Values: PSingleArray;
    Count: PtrInt;
    procedure AttentionHead(aItem: integer);
    /// the singles of Scratch[h]
    function ScratchSize: PtrInt;
    procedure SiluItem(aItem: integer);
    procedure Silu(aValues: PSingleArray; aCount: PtrInt);
  end;


{ TParakeetPass }

// x * sigmoid(x), in double without overflow
function SiluOf(x: single): single;
var
  e: double;
begin
  if x >= 0 then
    result := x / (1 + Exp(-x))
  else
  begin
    e := Exp(x);
    result := x * e / (1 + e);
  end;
end;

function SigmoidOf(x: single): single;
var
  e: double;
begin
  if x >= 0 then
    result := 1 / (1 + Exp(-x))
  else
  begin
    e := Exp(x);
    result := e / (1 + e);
  end;
end;

procedure TParakeetPass.SiluItem(aItem: integer);
var
  i, last: PtrInt;
begin
  last := (PtrInt(aItem) + 1) * ELEMENTS_ITEM;
  if last > Count then
    last := Count;
  for i := PtrInt(aItem) * ELEMENTS_ITEM to last - 1 do
    Values^[i] := SiluOf(Values^[i]);
end;

procedure TParakeetPass.Silu(aValues: PSingleArray; aCount: PtrInt);
begin
  Values := aValues;
  Count := aCount;
  Backend.RunItems(SiluItem, (aCount + ELEMENTS_ITEM - 1) div ELEMENTS_ITEM);
end;

function TParakeetPass.ScratchSize: PtrInt;
begin
  // qu, qv, kh [n, d], rh [2n - 1, d], vt [d, n]; per block ac [block, n],
  // bd [block, n + block - 1], part [block, d]
  result := 6 * Rows * HeadDim + ATTN_BLOCK * (2 * Rows + ATTN_BLOCK + HeadDim);
end;

procedure TParakeetPass.AttentionHead(aItem: integer);
var
  n, d, h, b, i0, i, j, first, wide: PtrInt;
  qu, qv, kh, rh, vt, ac, bd, part: PSingleArray;
  src, ub, vb, row, shifted: PSingleArray;
begin
  n := Rows;
  d := HeadDim;
  h := Hidden;
  // the scratch of this head: qu, qv, kh [n, d], rh [2n - 1, d], vt [d, n],
  // ac [block, n], bd [block, n + block - 1], part [block, d]
  qu := pointer(Scratch[aItem]);
  qv := @qu^[n * d];
  kh := @qv^[n * d];
  rh := @kh^[n * d];
  vt := @rh^[(2 * n - 1) * d];
  ac := @vt^[d * n];
  bd := @ac^[ATTN_BLOCK * n];
  part := @bd^[ATTN_BLOCK * (n + ATTN_BLOCK - 1)];
  ub := @BiasU^[PtrInt(aItem) * d];
  vb := @BiasV^[PtrInt(aItem) * d];
  for i := 0 to n - 1 do
  begin
    src := @Q^[i * h + PtrInt(aItem) * d];
    for j := 0 to d - 1 do
    begin
      qu^[i * d + j] := src^[j] + ub^[j];
      qv^[i * d + j] := src^[j] + vb^[j];
    end;
    MoveFast(K^[i * h + PtrInt(aItem) * d], kh^[i * d], d * SizeOf(single));
    src := @V^[i * h + PtrInt(aItem) * d];
    for j := 0 to d - 1 do
      vt^[j * n + i] := src^[j];
  end;
  for i := 0 to 2 * n - 2 do
    MoveFast(R^[i * h + PtrInt(aItem) * d], rh^[i * d], d * SizeOf(single));
  i0 := 0;
  while i0 < n do
  begin
    b := n - i0;
    if b > ATTN_BLOCK then
      b := ATTN_BLOCK;
    // content: ac[i, j] = qu_i . k_j
    Backend.Linear(@qu^[i0 * d], b, d, InferWeight(kh, idtF32), n, nil, ac);
    // position: row i needs r_(i-j) for every key j, the table rows
    // n - 1 - i + j, so the block needs the rows n - b - i0 .. 2n - 2 - i0
    first := n - b - i0;
    wide := n + b - 1;
    Backend.Linear(@qv^[i0 * d], b, d, InferWeight(@rh^[first * d], idtF32),
      wide, nil, bd);
    for i := 0 to b - 1 do
    begin
      row := @ac^[i * n];
      // table row n - 1 - (i0 + i) + j sits at column b - 1 - i + j
      shifted := @bd^[i * wide + b - 1 - i];
      for j := 0 to n - 1 do
        row^[j] := (row^[j] + shifted^[j]) * Scale;
    end;
    Backend.SoftmaxMasked(ac, b, n, nil);
    Backend.Linear(ac, b, n, InferWeight(vt, idtF32), d, nil, part);
    for i := 0 to b - 1 do
      MoveFast(part^[i * d], Ctx^[(i0 + i) * h + PtrInt(aItem) * d],
        d * SizeOf(single));
    inc(i0, b);
  end;
end;


procedure ParakeetAttention(aBackend: TInferBackend; q, k, v, aPositions: PSingleArray;
  aRows, aHeads, aHeadDim: PtrInt; aBiasU, aBiasV, aOut: PSingleArray);
var
  pass: TParakeetPass;
  i: PtrInt;
begin
  if (aRows <= 0) or (aHeads <= 0) or (aHeadDim <= 0) then
    exit;
  pass := TParakeetPass.Create;
  try
    pass.Backend := aBackend;
    pass.Rows := aRows;
    pass.Hidden := aHeads * aHeadDim;
    pass.Heads := aHeads;
    pass.HeadDim := aHeadDim;
    pass.Scale := 1 / Sqrt(aHeadDim);
    pass.Q := q;
    pass.K := k;
    pass.V := v;
    pass.R := aPositions;
    pass.Ctx := aOut;
    pass.BiasU := aBiasU;
    pass.BiasV := aBiasV;
    SetLength(pass.Scratch, aHeads);
    for i := 0 to aHeads - 1 do
      SetLength(pass.Scratch[i], pass.ScratchSize);
    aBackend.RunItems(pass.AttentionHead, aHeads);
  finally
    pass.Free;
  end;
end;


{ helpers }

// steps after one 3x3 convolution of stride 2 and padding 1; 0 stays 0
function Halved(n: PtrInt): PtrInt;
begin
  if n > 0 then
    result := (n - 1) div 2 + 1
  else
    result := 0;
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
    EInferError.RaiseUtf8('TParakeetEncoder.Encode: % of % x % x % values is ' +
      'too large', [aWhat, a, b, c]);
  result := PtrInt(a * b * c); // within MAX_ELEMENTS, checked above
end;

{ TParakeetWeights }

constructor TParakeetWeights.Create(const aFolder: TFileName;
  aBackend: TInferBackend);
var
  folder: TFileName;
begin
  inherited Create;
  if aBackend = nil then
    EInferError.RaiseUtf8('%.Create: no backend', [self]);
  fBackend := aBackend;
  folder := IncludeTrailingPathDelimiter(aFolder);
  LoadConfig(folder);
  fFile := TSafeTensorsFile.OpenFolder(folder);
  LoadWeights;
end;

destructor TParakeetWeights.Destroy;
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

// true when aName of aDoc is a JSON integer, then in aValue
function GenToken(var aDoc: TDocVariantData; const aName: RawUtf8;
  var aValue: integer): boolean;
var
  i: PtrInt;
begin
  i := aDoc.GetValueIndex(aName);
  result := (i >= 0) and
    (TVarData(aDoc.Values[i]).VType in [varInteger, varInt64]) and
    VariantToInteger(aDoc.Values[i], aValue);
end;

procedure TParakeetWeights.LoadConfig(const aFolder: TFileName);
var
  doc, gen: TDocVariantData;
  e, durs: PDocVariantData;
  i, factor: PtrInt;
  f: PtrInt;
  aConfigFile: TFileName;
const
  KEYS: array[0..14] of RawUtf8 = ('hidden_size', 'num_hidden_layers',
    'num_attention_heads', 'num_key_value_heads', 'intermediate_size',
    'conv_kernel_size', 'num_mel_bins', 'subsampling_conv_channels',
    'subsampling_conv_kernel_size', 'subsampling_conv_stride',
    'subsampling_factor', 'hidden_act', 'attention_bias', 'convolution_bias',
    'scale_input');
  TOP: array[0..6] of RawUtf8 = ('decoder_hidden_size', 'num_decoder_layers',
    'vocab_size', 'blank_token_id', 'durations', 'hidden_act',
    'max_symbols_per_step');
begin
  aConfigFile := aFolder + 'config.json';
  if not doc.InitJsonFromFile(aConfigFile, JSON_FAST_FLOAT) then
    EInferError.RaiseUtf8('%: cannot read %', [self, aConfigFile]);
  if doc.U['model_type'] <> 'parakeet_tdt' then
    EInferError.RaiseUtf8('%: model_type "%" is not parakeet_tdt',
      [self, doc.U['model_type']]);
  for i := 0 to high(TOP) do
    if doc.GetValueIndex(TOP[i]) < 0 then
      EInferError.RaiseUtf8('%: % has no "%"', [self, aConfigFile, TOP[i]]);
  if not doc.GetAsObject('encoder_config', e) then
    EInferError.RaiseUtf8('%: % has no encoder_config', [self, aConfigFile]);
  for i := 0 to high(KEYS) do
    if e^.GetValueIndex(KEYS[i]) < 0 then
      EInferError.RaiseUtf8('%: encoder_config has no "%"', [self, KEYS[i]]);
  // the variants written here: SiLU, no biases, no input scale
  if e^.U['hidden_act'] <> 'silu' then
    EInferError.RaiseUtf8('%: hidden_act "%" not supported (silu only)',
      [self, e^.U['hidden_act']]);
  if e^.B['attention_bias'] or e^.B['convolution_bias'] or e^.B['scale_input'] then
    EInferError.RaiseUtf8('%: attention_bias, convolution_bias or scale_input ' +
      'not supported', [self]);
  if doc.U['hidden_act'] <> 'relu' then
    EInferError.RaiseUtf8('%: joint hidden_act "%" not supported (relu only)',
      [self, doc.U['hidden_act']]);
  fConfig.MelBins := e^.I['num_mel_bins'];
  fConfig.SubChannels := e^.I['subsampling_conv_channels'];
  fConfig.Hidden := e^.I['hidden_size'];
  fConfig.Layers := e^.I['num_hidden_layers'];
  fConfig.Heads := e^.I['num_attention_heads'];
  fConfig.Ffn := e^.I['intermediate_size'];
  fConfig.ConvKernel := e^.I['conv_kernel_size'];
  fConfig.DecoderHidden := doc.I['decoder_hidden_size'];
  fConfig.DecoderLayers := doc.I['num_decoder_layers'];
  fConfig.Vocab := doc.I['vocab_size'];
  fConfig.Blank := doc.I['blank_token_id'];
  fConfig.MaxSymbols := doc.I['max_symbols_per_step'];
  fConfig.LayerNormEps := 1e-5;
  fConfig.BatchNormEps := 1e-5;
  factor := e^.I['subsampling_factor'];
  fConfig.SubStages := 0;
  while (factor > 1) and (factor and 1 = 0) do
  begin
    factor := factor shr 1;
    inc(fConfig.SubStages);
  end;
  if (fConfig.MelBins < 8) or (fConfig.MelBins > 4096) or
     (fConfig.SubChannels < 1) or (fConfig.SubChannels > 65536) or
     (factor <> 1) or (fConfig.SubStages < 1) or (fConfig.SubStages > 8) or
     (e^.I['subsampling_conv_kernel_size'] <> 3) or
     (e^.I['subsampling_conv_stride'] <> 2) or
     (fConfig.Hidden < 2) or (fConfig.Hidden > 65536) or
     (fConfig.Hidden and 1 <> 0) or
     (fConfig.Layers < 1) or (fConfig.Layers > 1024) or
     (fConfig.Heads < 1) or (fConfig.Hidden mod fConfig.Heads <> 0) or
     (e^.I['num_key_value_heads'] <> fConfig.Heads) or
     (fConfig.Ffn < 1) or (fConfig.Ffn > 1 shl 20) or
     (fConfig.ConvKernel < 1) or (fConfig.ConvKernel > 1023) or
     (fConfig.ConvKernel and 1 = 0) or
     (fConfig.DecoderHidden < 1) or (fConfig.DecoderHidden > 65536) or
     (fConfig.DecoderLayers < 1) or (fConfig.DecoderLayers > 64) or
     (fConfig.Vocab < 2) or (fConfig.Vocab > 1 shl 24) or
     (fConfig.Blank < 0) or (fConfig.Blank >= fConfig.Vocab) or
     (fConfig.MaxSymbols < 1) or (fConfig.MaxSymbols > 1000) then
    EInferError.RaiseUtf8('%: unsupported config in %', [self, aConfigFile]);
  fConfig.HeadDim := fConfig.Hidden div fConfig.Heads;
  if (e^.GetValueIndex('head_dim') >= 0) and
     (e^.I['head_dim'] <> fConfig.HeadDim) then
    EInferError.RaiseUtf8('%: head_dim % is not hidden_size / heads', [self,
      e^.I['head_dim']]);
  // the linear after the subsampling takes channels * (bins >> stages): the
  // convolutions must give exactly that many frequency rows
  f := fConfig.MelBins;
  for i := 1 to fConfig.SubStages do
    f := Halved(f);
  fConfig.SubFreq := f;
  if f <> fConfig.MelBins shr fConfig.SubStages then
    EInferError.RaiseUtf8('%: % mel bins do not halve % times evenly',
      [self, fConfig.MelBins, fConfig.SubStages]);
  if not doc.GetAsArray('durations', durs) or (durs^.Count < 1) or
     (durs^.Count > 64) then
    EInferError.RaiseUtf8('%: durations is not a short list', [self]);
  SetLength(fConfig.Durations, durs^.Count);
  for i := 0 to durs^.Count - 1 do
  begin
    // a JSON integer only: null or true would convert to 0 or 1
    if not (TVarData(durs^.Values[i]).VType in [varInteger, varInt64]) or
       not VariantToInteger(durs^.Values[i], fConfig.Durations[i]) or
       (fConfig.Durations[i] < 0) then
      EInferError.RaiseUtf8('%: durations[%] is not a small count', [self, i]);
    if fConfig.Durations[i] <> i then
      EInferError.RaiseUtf8('%: durations[%] = %, our search takes only ' +
        '0, 1, 2 ...', [self, i, fConfig.Durations[i]]);
  end;
  // the start and the end token of the search: without the file our rule
  // (the blank, no end token)
  if not FileExists(aFolder + 'generation_config.json') then
  begin
    fConfig.Start := fConfig.Blank;
    fConfig.Eos := -1;
    exit;
  end;
  // JSON integers only: null or true would convert to 0 or 1
  if not gen.InitJsonFromFile(aFolder + 'generation_config.json', JSON_FAST_FLOAT) or
     not GenToken(gen, 'decoder_start_token_id', fConfig.Start) or
     not GenToken(gen, 'eos_token_id', fConfig.Eos) then
    EInferError.RaiseUtf8('%: no decoder_start_token_id and eos_token_id in ' +
      '%generation_config.json', [self, aFolder]);
  if (fConfig.Start < 0) or (fConfig.Start >= fConfig.Vocab) or
     (fConfig.Eos < 0) or (fConfig.Eos >= fConfig.Vocab) then
    EInferError.RaiseUtf8('%: start token % or end token % outside the vocabulary',
      [self, fConfig.Start, fConfig.Eos]);
end;

function TParakeetWeights.Owned(aCount: PtrInt): PSingleArray;
var
  n: PtrInt;
begin
  n := length(fOwned);
  SetLength(fOwned, n + 1);
  SetLength(fOwned[n], aCount);
  result := pointer(fOwned[n]);
end;

function TParakeetWeights.Widened(const aName: RawUtf8;
  const aDims: array of Int64): PSingleArray;
var
  t: PInferTensor;
  dims: TInt64DynArray;
  i: PtrInt;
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
  result := Owned(t^.Count);
  InferRowToF32(t^.Data, t^.DType, 0, t^.Count, result);
end;

function TParakeetWeights.Matrix(const aName: RawUtf8; aOut, aIn: Int64): TInferWeight;
begin
  result := InferWeight(Widened(aName, [aOut, aIn]), idtF32);
end;

function TParakeetWeights.TensorsUnder(const aPrefixes: array of RawUtf8): PtrInt;
var
  i, j: PtrInt;
begin
  result := 0;
  for i := 0 to high(fFile.Tensors) do
    for j := 0 to high(aPrefixes) do
      if IdemPChar(pointer(fFile.Tensors[i].Name), pointer(aPrefixes[j])) then
      begin
        inc(result);
        break;
      end;
end;

function TParakeetWeights.RowCount(aFrames: PtrInt): PtrInt;
var
  s: PtrInt;
begin
  result := aFrames;
  for s := 1 to fConfig.SubStages do
    result := Halved(result);
end;


{ TParakeetEncoder }

constructor TParakeetEncoder.Create(const aFolder: TFileName;
  aBackend: TInferBackend);
begin
  if (aBackend <> nil) and (aBackend.ClassType <> TInferCpuBackend) and
     (aBackend.ClassType <> TInferCpuFastBackend) then
    EInferError.RaiseUtf8('%.Create: % is not a CPU backend', [self, aBackend]);
  inherited Create(aFolder, aBackend);
end;

function TParakeetEncoder.TapMajor(const aName: RawUtf8;
  aChannels, aTaps: PtrInt): PSingleArray;
var
  w: PSingleArray;
  c, t: PtrInt;
begin
  w := Widened(aName, [aChannels, 1, 3, 3]);
  result := Owned(aChannels * aTaps);
  for c := 0 to aChannels - 1 do
    for t := 0 to aTaps - 1 do
      result^[t * aChannels + c] := w^[c * aTaps + t];
end;

procedure TParakeetEncoder.LoadWeights;
var
  i, j, s, idx, used: PtrInt;
  h, c, f, fr, k: PtrInt;
  p: RawUtf8;
  l: ^TParakeetLayer;
  w, lin, dw, gamma, beta, mean, variance: PSingleArray;
  t: PInferTensor;
  scale: double;
begin
  h := fConfig.Hidden;
  c := fConfig.SubChannels;
  f := fConfig.Ffn;
  fr := fConfig.SubFreq;
  k := fConfig.ConvKernel;
  // the subsampling: layers.0 the first convolution (one input channel), then
  // per further stage a depthwise (3 + 3s - 1) and a pointwise (3 + 3s)
  // convolution - the other indices are the ReLUs, without weights
  // - a weight [out, 1, 3, 3] is the matrix [out, 9] of im2col's (ky, kx)
  fSubConv := InferWeight(Widened(ENC + 'subsampling.layers.0.weight', [c, 1, 3, 3]),
    idtF32);
  fSubConvBias := Widened(ENC + 'subsampling.layers.0.bias', [c]);
  used := 2;
  SetLength(fSubDepthwise, fConfig.SubStages - 1);
  SetLength(fSubDepthwiseBias, fConfig.SubStages - 1);
  SetLength(fSubPointwise, fConfig.SubStages - 1);
  SetLength(fSubPointwiseBias, fConfig.SubStages - 1);
  for s := 0 to fConfig.SubStages - 2 do
  begin
    idx := 2 + 3 * s;
    p := FormatUtf8('%subsampling.layers.%.', [ENC, idx]);
    fSubDepthwise[s] := TapMajor(p + 'weight', c, 9);
    fSubDepthwiseBias[s] := Widened(p + 'bias', [c]);
    p := FormatUtf8('%subsampling.layers.%.', [ENC, idx + 1]);
    fSubPointwise[s] := InferWeight(Widened(p + 'weight', [c, c, 1, 1]), idtF32);
    fSubPointwiseBias[s] := Widened(p + 'bias', [c]);
    inc(used, 4);
  end;
  // the linear reads (channel, frequency); the steps are laid out (frequency,
  // channel): its columns are reordered once
  lin := Widened(ENC + 'subsampling.linear.weight', [h, c * fr]);
  w := Owned(h * c * fr);
  for i := 0 to h - 1 do
    for s := 0 to fr - 1 do
      for j := 0 to c - 1 do
        w^[(i * fr + s) * c + j] := lin^[(i * c + j) * fr + s];
  fSubLinear := InferWeight(w, idtF32);
  fSubLinearBias := Widened(ENC + 'subsampling.linear.bias', [h]);
  inc(used, 2);
  SetLength(fLayer, fConfig.Layers);
  for i := 0 to fConfig.Layers - 1 do
  begin
    p := FormatUtf8('%layers.%.', [ENC, i]);
    l := @fLayer[i];
    l^.Ff1Norm := Widened(p + 'norm_feed_forward1.weight', [h]);
    l^.Ff1NormBias := Widened(p + 'norm_feed_forward1.bias', [h]);
    l^.AttnNorm := Widened(p + 'norm_self_att.weight', [h]);
    l^.AttnNormBias := Widened(p + 'norm_self_att.bias', [h]);
    l^.ConvNorm := Widened(p + 'norm_conv.weight', [h]);
    l^.ConvNormBias := Widened(p + 'norm_conv.bias', [h]);
    l^.Ff2Norm := Widened(p + 'norm_feed_forward2.weight', [h]);
    l^.Ff2NormBias := Widened(p + 'norm_feed_forward2.bias', [h]);
    l^.OutNorm := Widened(p + 'norm_out.weight', [h]);
    l^.OutNormBias := Widened(p + 'norm_out.bias', [h]);
    l^.Ff1Up := Matrix(p + 'feed_forward1.linear1.weight', f, h);
    l^.Ff1Down := Matrix(p + 'feed_forward1.linear2.weight', h, f);
    l^.Ff2Up := Matrix(p + 'feed_forward2.linear1.weight', f, h);
    l^.Ff2Down := Matrix(p + 'feed_forward2.linear2.weight', h, f);
    l^.Q := Matrix(p + 'self_attn.q_proj.weight', h, h);
    l^.K := Matrix(p + 'self_attn.k_proj.weight', h, h);
    l^.V := Matrix(p + 'self_attn.v_proj.weight', h, h);
    l^.O := Matrix(p + 'self_attn.o_proj.weight', h, h);
    l^.RelK := Matrix(p + 'self_attn.relative_k_proj.weight', h, h);
    l^.BiasU := Widened(p + 'self_attn.bias_u', [fConfig.Heads, fConfig.HeadDim]);
    l^.BiasV := Widened(p + 'self_attn.bias_v', [fConfig.Heads, fConfig.HeadDim]);
    l^.Pw1 := InferWeight(Widened(p + 'conv.pointwise_conv1.weight', [2 * h, h, 1]),
      idtF32);
    l^.Pw2 := InferWeight(Widened(p + 'conv.pointwise_conv2.weight', [h, h, 1]),
      idtF32);
    // the BatchNorm of the running statistics after the depthwise convolution
    // without bias: y = (conv - mean) * s + beta, s = gamma / sqrt(var + eps)
    // - folded: weights times s (tap-major), bias beta - mean * s
    dw := Widened(p + 'conv.depthwise_conv.weight', [h, 1, k]);
    gamma := Widened(p + 'conv.norm.weight', [h]);
    beta := Widened(p + 'conv.norm.bias', [h]);
    mean := Widened(p + 'conv.norm.running_mean', [h]);
    variance := Widened(p + 'conv.norm.running_var', [h]);
    // num_batches_tracked is not used here
    t := fFile.Tensor(p + 'conv.norm.num_batches_tracked');
    if t^.Count <> 1 then
      EInferError.RaiseUtf8('%: %conv.norm.num_batches_tracked is not a scalar',
        [self, p]);
    l^.Depthwise := Owned(h * k);
    l^.DepthwiseBias := Owned(h);
    for j := 0 to h - 1 do
    begin
      if variance^[j] < 0 then
        EInferError.RaiseUtf8('%: %conv.norm.running_var is negative', [self, p]);
      scale := gamma^[j] / Sqrt(variance^[j] + fConfig.BatchNormEps);
      for s := 0 to k - 1 do
        l^.Depthwise^[s * h + j] := dw^[j * k + s] * scale;
      l^.DepthwiseBias^[j] := beta^[j] - mean^[j] * scale;
    end;
    inc(used, 29);
  end;
  fProj := Matrix('encoder_projector.weight', fConfig.DecoderHidden, h);
  fProjBias := Widened('encoder_projector.bias', [fConfig.DecoderHidden]);
  inc(used, 2);
  // every tensor of the encoder and its projector must be understood; the
  // decoder's and the joint network's belong to TParakeetDecoder
  j := TensorsUnder(['ENCODER.', 'ENCODER_PROJECTOR.']);
  if j <> used then
    EInferError.RaiseUtf8('%: % tensors of the encoder in the file, % understood',
      [self, j, used]);
  // the frequencies of the relative positions: 10000^(-2i / Hidden)
  SetLength(fInvFreq, h div 2);
  for i := 0 to h div 2 - 1 do
    fInvFreq[i] := 1 / Exp(Ln(10000.0) * (2 * i) / h);
end;

// rows aFrom .. aRows - 1 of [aRows, aCols] := 0 (aFrom below 0 counts as 0)
procedure ZeroRows(x: PSingleArray; aFrom, aRows, aCols: PtrInt);
begin
  if aFrom < 0 then
    aFrom := 0;
  if aFrom < aRows then
    FillCharFast(x^[aFrom * aCols], (aRows - aFrom) * aCols * SizeOf(single), 0);
end;

procedure Relu(x: PSingleArray; aCount: PtrInt);
var
  i: PtrInt;
begin
  for i := 0 to aCount - 1 do
    if x^[i] < 0 then
      x^[i] := 0;
end;

procedure TParakeetEncoder.Encode(aFeatures: PSingleArray; aFrames, aValid: PtrInt;
  out aRows: TSingleDynArray; const aOnState: TOnParakeetState);
var
  pass: TParakeetPass;
  total, valid: array of PtrInt; // steps of each subsampling stage
  freq: array of PtrInt;
  s, i, j, t, fq, kt, kf, y, x, n, h, c, d, mels, ffn, wide, pos, kk, pad,
    first, rows, need: PtrInt;
  lo, hi: array of PtrInt; // the rows of each stage a piece computes
  cols, a, b, hidden, normed, q, kmat, v, ctx, r, pe, ffnBuf: TSingleDynArray;
  w, bias, src, dst, row: PSingleArray;
  l: ^TParakeetLayer;
  arg: single;
  name: RawUtf8;
begin
  aRows := nil;
  if (aFeatures = nil) or (aFrames <= 0) or (aValid <= 0) or (aValid > aFrames) then
    EInferError.RaiseUtf8('%.Encode: % valid of % frames', [self, aValid, aFrames]);
  mels := fConfig.MelBins;
  c := fConfig.SubChannels;
  h := fConfig.Hidden;
  d := fConfig.HeadDim;
  ffn := fConfig.Ffn;
  // the features themselves: [aFrames, MelBins] addressable
  Elements(aFrames, mels, 1, 'the features');
  SetLength(total, fConfig.SubStages + 1);
  SetLength(valid, fConfig.SubStages + 1);
  SetLength(freq, fConfig.SubStages + 1);
  total[0] := aFrames;
  valid[0] := aValid;
  freq[0] := mels;
  for s := 1 to fConfig.SubStages do
  begin
    total[s] := Halved(total[s - 1]);
    valid[s] := Halved(valid[s - 1]);
    freq[s] := Halved(freq[s - 1]);
  end;
  n := valid[fConfig.SubStages];
  // the valid steps, (frequency, channel) each, through the linear - the
  // sequence buffers checked first
  Elements(n, ffn, 1, 'the feed-forward');
  Elements(n, 2 * h, 1, 'the conv module');
  Elements(2 * n - 1, h, 1, 'the relative positions');
  SetLength(hidden, n * h);
  // the subsampling in pieces of SUB_CHUNK output steps: a piece computes the
  // rows of every stage it reaches (lo[s] .. hi[s], the overlap of its
  // neighbours computed again), so the stages need memory for a piece only;
  // a row past valid[s] is zero (our rule), a row outside 0 ..
  // total[s] - 1 is the padding of the next convolution
  SetLength(lo, fConfig.SubStages + 1);
  SetLength(hi, fConfig.SubStages + 1);
  first := 0;
  while first < n do
  begin
    lo[fConfig.SubStages] := first;
    hi[fConfig.SubStages] := first + SUB_CHUNK - 1;
    if hi[fConfig.SubStages] > n - 1 then
      hi[fConfig.SubStages] := n - 1;
    for s := fConfig.SubStages downto 1 do
    begin
      lo[s - 1] := 2 * lo[s] - 1;
      if lo[s - 1] < 0 then
        lo[s - 1] := 0;
      hi[s - 1] := 2 * hi[s] + 1;
      if hi[s - 1] > total[s - 1] - 1 then
        hi[s - 1] := total[s - 1] - 1;
    end;
    // the first convolution: im2col of the one channel, (ky, kx) per position
    rows := hi[1] - lo[1] + 1;
    need := Elements(rows * freq[1], c, 1, 'the first convolution');
    if length(a) < need then
      SetLength(a, need);
    if length(cols) < rows * freq[1] * 9 then
      SetLength(cols, rows * freq[1] * 9);
    for t := 0 to rows - 1 do
      for fq := 0 to freq[1] - 1 do
      begin
        row := @cols[(t * freq[1] + fq) * 9];
        for kt := 0 to 2 do
        begin
          y := 2 * (lo[1] + t) + kt - 1;
          for kf := 0 to 2 do
          begin
            x := 2 * fq + kf - 1;
            if (y < 0) or (y >= aFrames) or (x < 0) or (x >= mels) then
              row^[kt * 3 + kf] := 0
            else
              row^[kt * 3 + kf] := aFeatures^[y * mels + x];
          end;
        end;
      end;
    fBackend.Linear(pointer(cols), rows * freq[1], 9, fSubConv, c,
      fSubConvBias, pointer(a));
    Relu(pointer(a), rows * freq[1] * c);
    if valid[1] - lo[1] < rows then
      ZeroRows(pointer(a), valid[1] - lo[1], rows, freq[1] * c);
    // the further stages: depthwise 3x3 of stride 2 into b, pointwise into a
    for s := 1 to fConfig.SubStages - 1 do
    begin
      rows := hi[s + 1] - lo[s + 1] + 1;
      need := Elements(rows * freq[s + 1], c, 1, 'a subsampling stage');
      if length(b) < need then
        SetLength(b, need);
      w := fSubDepthwise[s - 1];
      bias := fSubDepthwiseBias[s - 1];
      for t := 0 to rows - 1 do
        for fq := 0 to freq[s + 1] - 1 do
        begin
          dst := @b[(t * freq[s + 1] + fq) * c];
          MoveFast(bias^[0], dst^[0], c * SizeOf(single));
          for kt := 0 to 2 do
          begin
            // a row of stage s: within lo[s] .. hi[s] when it exists
            y := 2 * (lo[s + 1] + t) + kt - 1;
            if (y < 0) or (y >= total[s]) then
              continue;
            for kf := 0 to 2 do
            begin
              x := 2 * fq + kf - 1;
              if (x < 0) or (x >= freq[s]) then
                continue;
              src := @a[((y - lo[s]) * freq[s] + x) * c];
              row := @w^[(kt * 3 + kf) * c];
              for j := 0 to c - 1 do
                dst^[j] := dst^[j] + row^[j] * src^[j];
            end;
          end;
        end;
      fBackend.Linear(pointer(b), rows * freq[s + 1], c,
        fSubPointwise[s - 1], c, fSubPointwiseBias[s - 1], pointer(a));
      Relu(pointer(a), rows * freq[s + 1] * c);
      if valid[s + 1] - lo[s + 1] < rows then
        ZeroRows(pointer(a), valid[s + 1] - lo[s + 1], rows, freq[s + 1] * c);
    end;
    // the steps of this piece (all valid: hi <= n - 1)
    rows := hi[fConfig.SubStages] - first + 1;
    fBackend.Linear(pointer(a), rows, fConfig.SubFreq * c, fSubLinear, h,
      fSubLinearBias, @hidden[first * h]);
    inc(first, rows);
  end;
  a := nil;
  b := nil;
  cols := nil;
  if Assigned(aOnState) then
    aOnState('subsampling', pointer(hidden), n, h);
  // the relative positions n - 1 .. -(n - 1): sin and cos interleaved, the
  // product rounded to single
  wide := 2 * n - 1;
  SetLength(pe, wide * h);
  for i := 0 to wide - 1 do
  begin
    pos := n - 1 - i;
    for j := 0 to h div 2 - 1 do
    begin
      arg := pos * fInvFreq[j];
      pe[i * h + 2 * j] := Sin(arg);
      pe[i * h + 2 * j + 1] := Cos(arg);
    end;
  end;
  SetLength(normed, n * h);
  SetLength(q, n * h);
  SetLength(kmat, n * h);
  SetLength(v, n * h);
  SetLength(ctx, n * h);
  SetLength(r, wide * h);
  if ffn > 2 * h then
    SetLength(ffnBuf, n * ffn)
  else
    SetLength(ffnBuf, n * 2 * h);
  kk := fConfig.ConvKernel;
  pad := (kk - 1) div 2;
  pass := TParakeetPass.Create;
  try
    pass.Backend := fBackend;
    pass.Rows := n;
    pass.Hidden := h;
    pass.Heads := fConfig.Heads;
    pass.HeadDim := d;
    pass.Scale := 1 / Sqrt(d);
    pass.Q := pointer(q);
    pass.K := pointer(kmat);
    pass.V := pointer(v);
    pass.R := pointer(r);
    pass.Ctx := pointer(ctx);
    SetLength(pass.Scratch, fConfig.Heads);
    Elements(n, d, 6, 'the attention scratch');
    Elements(ATTN_BLOCK, 2 * n + ATTN_BLOCK + d, 1, 'the scores');
    for i := 0 to fConfig.Heads - 1 do
      SetLength(pass.Scratch[i], pass.ScratchSize);
    for i := 0 to fConfig.Layers - 1 do
    begin
      l := @fLayer[i];
      // x += FF1(LN x) / 2
      fBackend.LayerNorm(pointer(hidden), n, h, l^.Ff1Norm, l^.Ff1NormBias,
        fConfig.LayerNormEps, pointer(normed));
      fBackend.Linear(pointer(normed), n, h, l^.Ff1Up, ffn, nil, pointer(ffnBuf));
      pass.Silu(pointer(ffnBuf), n * ffn);
      fBackend.Linear(pointer(ffnBuf), n, ffn, l^.Ff1Down, h, nil, pointer(normed));
      for j := 0 to n * h - 1 do
        hidden[j] := hidden[j] + 0.5 * normed[j];
      // x += attention(LN x)
      fBackend.LayerNorm(pointer(hidden), n, h, l^.AttnNorm, l^.AttnNormBias,
        fConfig.LayerNormEps, pointer(normed));
      fBackend.Linear(pointer(normed), n, h, l^.Q, h, nil, pointer(q));
      fBackend.Linear(pointer(normed), n, h, l^.K, h, nil, pointer(kmat));
      fBackend.Linear(pointer(normed), n, h, l^.V, h, nil, pointer(v));
      fBackend.Linear(pointer(pe), wide, h, l^.RelK, h, nil, pointer(r));
      pass.BiasU := l^.BiasU;
      pass.BiasV := l^.BiasV;
      fBackend.RunItems(pass.AttentionHead, fConfig.Heads);
      fBackend.Linear(pointer(ctx), n, h, l^.O, h, nil, pointer(normed));
      fBackend.Add(pointer(hidden), pointer(normed), n * h);
      // x += conv module(LN x): pointwise, GLU, depthwise + BatchNorm, SiLU,
      // pointwise
      fBackend.LayerNorm(pointer(hidden), n, h, l^.ConvNorm, l^.ConvNormBias,
        fConfig.LayerNormEps, pointer(normed));
      fBackend.Linear(pointer(normed), n, h, l^.Pw1, 2 * h, nil, pointer(ffnBuf));
      for t := 0 to n - 1 do
      begin
        src := @ffnBuf[t * 2 * h];
        dst := @ctx[t * h];
        for j := 0 to h - 1 do
          dst^[j] := src^[j] * SigmoidOf(src^[h + j]);
      end;
      for t := 0 to n - 1 do
      begin
        dst := @normed[t * h];
        MoveFast(l^.DepthwiseBias^[0], dst^[0], h * SizeOf(single));
        for kt := 0 to kk - 1 do
        begin
          y := t + kt - pad;
          if (y < 0) or (y >= n) then
            continue;
          src := @ctx[y * h];
          row := @l^.Depthwise^[kt * h];
          for j := 0 to h - 1 do
            dst^[j] := dst^[j] + row^[j] * src^[j];
        end;
      end;
      pass.Silu(pointer(normed), n * h);
      fBackend.Linear(pointer(normed), n, h, l^.Pw2, h, nil, pointer(q));
      fBackend.Add(pointer(hidden), pointer(q), n * h);
      // x += FF2(LN x) / 2
      fBackend.LayerNorm(pointer(hidden), n, h, l^.Ff2Norm, l^.Ff2NormBias,
        fConfig.LayerNormEps, pointer(normed));
      fBackend.Linear(pointer(normed), n, h, l^.Ff2Up, ffn, nil, pointer(ffnBuf));
      pass.Silu(pointer(ffnBuf), n * ffn);
      fBackend.Linear(pointer(ffnBuf), n, ffn, l^.Ff2Down, h, nil, pointer(normed));
      for j := 0 to n * h - 1 do
        hidden[j] := hidden[j] + 0.5 * normed[j];
      fBackend.LayerNorm(pointer(hidden), n, h, l^.OutNorm, l^.OutNormBias,
        fConfig.LayerNormEps, pointer(hidden));
      if Assigned(aOnState) then
      begin
        name := FormatUtf8('layer%', [i]);
        if i < 10 then
          name := FormatUtf8('layer0%', [i]);
        aOnState(name, pointer(hidden), n, h);
      end;
    end;
  finally
    pass.Free;
  end;
  SetLength(aRows, Elements(n, fConfig.DecoderHidden, 1, 'the projected rows'));
  fBackend.Linear(pointer(hidden), n, h, fProj, fConfig.DecoderHidden, fProjBias,
    pointer(aRows));
  if Assigned(aOnState) then
    aOnState('projected', pointer(aRows), n, fConfig.DecoderHidden);
end;



{ TParakeetGreedy }

procedure TParakeetGreedy.Search(aValid, aMaxLength: PtrInt;
  const aDurations: TIntegerDynArray; aBlank, aStart, aEos: integer;
  out aSteps: TParakeetSteps);
var
  rules: TParakeetRules;
  state: TParakeetState;
begin
  rules.Durations := aDurations;
  rules.Blank := aBlank;
  rules.Start := aStart;
  rules.Eos := aEos;
  rules.MaxLength := aMaxLength;
  if aMaxLength <= 0 then
    rules.MaxLength := 1; // no step, as before: the start token fills it
  rules.RowBudget := 0;
  rules.Text := nil;
  rules.MaxNewTokens := 0;
  Start(rules, state);
  aSteps.Count := 0;
  aSteps.Tokens := nil;
  aSteps.Durations := nil;
  aSteps.Frames := nil;
  Resume(state, aValid, true, rules, aSteps);
  SetLength(aSteps.Tokens, aSteps.Count);
  SetLength(aSteps.Durations, aSteps.Count);
  SetLength(aSteps.Frames, aSteps.Count);
end;

class procedure TParakeetGreedy.Start(const aRules: TParakeetRules;
  out aState: TParakeetState);
begin
  if aRules.Start < 0 then
    EInferError.RaiseUtf8('TParakeetGreedy.Start: start token %', [aRules.Start]);
  aState.NextRow := 0;
  aState.Length := 1; // the start token
  aState.LastRow := -1;
  aState.Pending := aRules.Start;
  aState.TextTokens := 0;
  aState.Stop := pstNone;
  aState.Net := nil;
end;

procedure TParakeetGreedy.Resume(var aState: TParakeetState; aStopRow: PtrInt;
  aFinal: boolean; const aRules: TParakeetRules; var aSteps: TParakeetSteps);
var
  frame, dur, len, last, texts, count0: PtrInt;
  token, di, pending: integer;
  stop: TParakeetStop;
  loaded, text: boolean;
  net: TSingleDynArray;
begin
  if aState.Stop in [pstRows, pstEnd, pstBudget, pstTokens] then
    exit;
  // the work on local copies, written back at the end: an exception leaves
  // aState and aSteps.Count as they were
  frame := aState.NextRow;
  len := aState.Length;
  last := aState.LastRow;
  texts := aState.TextTokens;
  pending := aState.Pending;
  count0 := aSteps.Count;
  stop := pstNone; // set by every exit of the loop below
  loaded := false;
  try
    repeat
      // rows and bounds before the step
      if frame >= aStopRow then
      begin
        if aFinal then
          stop := pstRows
        else
          stop := pstPaused;
        break;
      end;
      if ((aRules.MaxLength > 0) and (len >= aRules.MaxLength)) or
         ((aRules.RowBudget > 0) and (len >= aRules.RowBudget * (frame + 1))) then
      begin
        stop := pstBudget;
        break;
      end;
      if not loaded then
      begin
        LoadNet(aState.Net);
        loaded := true;
      end;
      if pending >= 0 then
      begin
        Predict(pending);
        pending := -1;
      end;
      Joint(frame, token, di);
      if (di < 0) or (di > high(aRules.Durations)) then
        EInferError.RaiseUtf8('%.Resume: duration index %', [self, di]);
      // the end token never gives text (as TParakeetText.TextIds)
      text := (token <> aRules.Eos) and (token >= 0) and
        (token <= high(aRules.Text)) and aRules.Text[token];
      if text and (aRules.MaxNewTokens > 0) and (texts >= aRules.MaxNewTokens) then
      begin
        stop := pstTokens; // the step is not taken
        break;
      end;
      dur := aRules.Durations[di];
      if (token = aRules.Blank) and (dur = 0) then
        dur := 1; // a blank always advances
      // each array on its own: a failed growth leaves no array short
      if aSteps.Count >= length(aSteps.Tokens) then
        SetLength(aSteps.Tokens, NextGrow(aSteps.Count));
      if aSteps.Count >= length(aSteps.Durations) then
        SetLength(aSteps.Durations, NextGrow(aSteps.Count));
      if aSteps.Count >= length(aSteps.Frames) then
        SetLength(aSteps.Frames, NextGrow(aSteps.Count));
      aSteps.Tokens[aSteps.Count] := token;
      aSteps.Durations[aSteps.Count] := dur;
      aSteps.Frames[aSteps.Count] := frame;
      inc(aSteps.Count);
      inc(len);
      last := frame;
      if text then
        inc(texts);
      inc(frame, dur);
      if token = aRules.Eos then
      begin
        stop := pstEnd;
        break;
      end;
      // the decoder sees the token right before the next step: not after the
      // last
      if token <> aRules.Blank then
        pending := token;
    until false;
    if loaded then
      SaveNet(net);
  except
    aSteps.Count := count0;
    raise;
  end;
  aState.NextRow := frame;
  aState.Length := len;
  aState.LastRow := last;
  aState.TextTokens := texts;
  aState.Pending := pending;
  aState.Stop := stop;
  if loaded then
    aState.Net := net;
end;

function ParakeetCutFloor(const aState: TParakeetState): PtrInt;
begin
  result := aState.NextRow;
  if result < aState.LastRow + 1 then
    result := aState.LastRow + 1;
  if result < 1 then
    result := 1;
end;


{ TParakeetDecoder }

procedure TParakeetDecoder.LoadWeights;
var
  i, j, used: PtrInt;
  h, g: PtrInt;
  bih, bhh: PSingleArray;
begin
  h := fConfig.DecoderHidden;
  g := 4 * h;
  fEmbed := Widened('decoder.embedding.weight', [fConfig.Vocab, h]);
  SetLength(fLstm, fConfig.DecoderLayers);
  for i := 0 to fConfig.DecoderLayers - 1 do
  begin
    fLstm[i].Input := Matrix(FormatUtf8('decoder.lstm.weight_ih_l%', [i]), g, h);
    fLstm[i].Recurrent := Matrix(FormatUtf8('decoder.lstm.weight_hh_l%', [i]), g, h);
    bih := Widened(FormatUtf8('decoder.lstm.bias_ih_l%', [i]), [g]);
    bhh := Widened(FormatUtf8('decoder.lstm.bias_hh_l%', [i]), [g]);
    fLstm[i].Bias := Owned(g);
    for j := 0 to g - 1 do
      fLstm[i].Bias^[j] := bih^[j] + bhh^[j];
  end;
  fProj := Matrix('decoder.decoder_projector.weight', h, h);
  fProjBias := Widened('decoder.decoder_projector.bias', [h]);
  fHead := Matrix('joint.head.weight', fConfig.Vocab + length(fConfig.Durations), h);
  fHeadBias := Widened('joint.head.bias', [fConfig.Vocab + length(fConfig.Durations)]);
  used := 1 + 4 * fConfig.DecoderLayers + 4;
  j := TensorsUnder(['DECODER.', 'JOINT.']);
  if j <> used then
    EInferError.RaiseUtf8('%: % tensors of the decoder in the file, % understood',
      [self, j, used]);
end;

// tanh in double without overflow
function TanhOf(x: single): single;
var
  e: double;
begin
  e := Exp(-2 * Abs(x));
  result := (1 - e) / (1 + e);
  if x < 0 then
    result := -result;
end;

constructor TParakeetSearch.Create(aModel: TParakeetDecoder);
var
  h: PtrInt;
begin
  inherited Create;
  fModel := aModel;
  h := aModel.fConfig.DecoderHidden;
  SetLength(fState, 2 * h * aModel.fConfig.DecoderLayers); // zero
  SetLength(fGates, 4 * h);
  SetLength(fRecur, 4 * h);
  SetLength(fOut, h);
  SetLength(fJoint, h);
  SetLength(fLogits, aModel.fConfig.Vocab + length(aModel.fConfig.Durations));
end;

procedure TParakeetSearch.SetRows(aRows: PSingleArray; aFirstRow, aCount: PtrInt);
begin
  if (aCount > 0) and (aRows = nil) then
    EInferError.RaiseUtf8('%.SetRows: no rows', [self]);
  fRows := aRows;
  fFirstRow := aFirstRow;
  fRowCount := aCount;
end;

procedure TParakeetSearch.SaveNet(out aNet: TSingleDynArray);
var
  n: PtrInt;
begin
  n := length(fState);
  SetLength(aNet, n + length(fOut));
  MoveFast(pointer(fState)^, pointer(aNet)^, n * SizeOf(single));
  MoveFast(pointer(fOut)^, aNet[n], length(fOut) * SizeOf(single));
end;

procedure TParakeetSearch.LoadNet(const aNet: TSingleDynArray);
var
  n: PtrInt;
begin
  n := length(fState);
  if aNet = nil then
  begin
    FillCharFast(pointer(fState)^, n * SizeOf(single), 0);
    FillCharFast(pointer(fOut)^, length(fOut) * SizeOf(single), 0);
  end
  else if length(aNet) <> n + length(fOut) then
    EInferError.RaiseUtf8('%.LoadNet: % values', [self, length(aNet)])
  else
  begin
    MoveFast(pointer(aNet)^, pointer(fState)^, n * SizeOf(single));
    MoveFast(aNet[n], pointer(fOut)^, length(fOut) * SizeOf(single));
  end;
end;

procedure TParakeetSearch.Predict(aToken: integer);
var
  l, j, h: PtrInt;
  x, hs, cs: PSingleArray;
  i, f, g, o, c: single;
begin
  if (aToken < 0) or (aToken >= fModel.fConfig.Vocab) then
    EInferError.RaiseUtf8('%.Predict: token %', [self, aToken]);
  h := fModel.fConfig.DecoderHidden;
  x := @fModel.fEmbed^[PtrInt(aToken) * h];
  for l := 0 to high(fModel.fLstm) do
  begin
    hs := @fState[2 * l * h];
    cs := @fState[(2 * l + 1) * h];
    // the gates i, f, g, o of W_ih x + W_hh h + both biases
    fModel.fBackend.Linear(x, 1, h, fModel.fLstm[l].Input, 4 * h,
      fModel.fLstm[l].Bias, pointer(fGates));
    fModel.fBackend.Linear(hs, 1, h, fModel.fLstm[l].Recurrent, 4 * h, nil,
      pointer(fRecur));
    for j := 0 to h - 1 do
    begin
      i := SigmoidOf(fGates[j] + fRecur[j]);
      f := SigmoidOf(fGates[h + j] + fRecur[h + j]);
      g := TanhOf(fGates[2 * h + j] + fRecur[2 * h + j]);
      o := SigmoidOf(fGates[3 * h + j] + fRecur[3 * h + j]);
      c := f * cs^[j] + i * g;
      cs^[j] := c;
      hs^[j] := o * TanhOf(c);
    end;
    x := hs;
  end;
  fModel.fBackend.Linear(x, 1, h, fModel.fProj, h, fModel.fProjBias,
    pointer(fOut));
end;

procedure TParakeetSearch.Joint(aFrame: PtrInt; out aToken, aDuration: integer);
var
  j, h, v, n: PtrInt;
  row: PSingleArray;
  best: single;
begin
  h := fModel.fConfig.DecoderHidden;
  v := fModel.fConfig.Vocab;
  n := length(fModel.fConfig.Durations);
  if (aFrame < fFirstRow) or (aFrame >= fFirstRow + fRowCount) then
    EInferError.RaiseUtf8('%.Joint: row % outside % rows from %',
      [self, aFrame, fRowCount, fFirstRow]);
  row := @fRows^[(aFrame - fFirstRow) * h];
  for j := 0 to h - 1 do
  begin
    fJoint[j] := row^[j] + fOut[j];
    if fJoint[j] < 0 then
      fJoint[j] := 0;
  end;
  fModel.fBackend.Linear(pointer(fJoint), 1, h, fModel.fHead, v + n,
    fModel.fHeadBias, pointer(fLogits));
  // the first of equal values (our rule)
  aToken := 0;
  best := fLogits[0];
  for j := 1 to v - 1 do
    if fLogits[j] > best then
    begin
      best := fLogits[j];
      aToken := j;
    end;
  aDuration := 0;
  best := fLogits[v];
  for j := 1 to n - 1 do
    if fLogits[v + j] > best then
    begin
      best := fLogits[v + j];
      aDuration := j;
    end;
end;

procedure TParakeetDecoder.Decode(aRows: PSingleArray; aValid, aFrames: PtrInt;
  out aSteps: TParakeetSteps);
var
  search: TParakeetSearch;
begin
  if (aRows = nil) or (aValid <= 0) or (aFrames <= 0) or
     (aValid > RowCount(aFrames)) then
    EInferError.RaiseUtf8('%.Decode: % rows of % frames', [self, aValid, aFrames]);
  search := TParakeetSearch.Create(self);
  try
    search.SetRows(aRows, 0, aValid);
    search.Search(aValid, fConfig.MaxSymbols * RowCount(aFrames),
      fConfig.Durations, fConfig.Blank, fConfig.Start, fConfig.Eos, aSteps);
  finally
    search.Free;
  end;
end;

function TParakeetDecoder.StartLogits(aRow: PSingleArray): TSingleDynArray;
var
  search: TParakeetSearch;
  token, dur: integer;
begin
  search := TParakeetSearch.Create(self);
  try
    search.SetRows(aRow, 0, 1);
    search.Predict(fConfig.Start);
    search.Joint(0, token, dur);
    result := search.fLogits;
  finally
    search.Free;
  end;
end;

procedure TParakeetDecoder.StreamRules(out aRules: TParakeetRules);
begin
  aRules.Durations := fConfig.Durations;
  aRules.Blank := fConfig.Blank;
  aRules.Start := fConfig.Start;
  aRules.Eos := fConfig.Eos;
  aRules.MaxLength := 0;
  aRules.RowBudget := fConfig.MaxSymbols;
  aRules.Text := nil;
  aRules.MaxNewTokens := 0;
end;


{ TParakeetText }

const
  /// U+2581 LOWER ONE EIGHTH BLOCK, the space of SentencePiece, in UTF-8
  // - kept as bytes, not as a string literal: the RawUtf8 made from them
  // holds exactly these three bytes whatever the string type of the compiler
  METASPACE_BYTES: array[0..2] of AnsiChar = (#$E2, #$96, #$81);

function Metaspace: RawUtf8;
begin
  FastSetString(result, @METASPACE_BYTES, SizeOf(METASPACE_BYTES));
end;

constructor TParakeetText.Create(const aTokenizerFile: TFileName);
var
  doc: TDocVariantData;
  model, vocab, dec, added, tok: PDocVariantData;
  i, id, n: PtrInt;
  ms, content: RawUtf8;
  seen: TBooleanDynArray;
begin
  inherited Create;
  ms := Metaspace;
  if not doc.InitJsonFromFile(aTokenizerFile, JSON_FAST_FLOAT) then
    EInferError.RaiseUtf8('%: cannot read %', [self, aTokenizerFile]);
  // the one pipeline this class decodes: BPE pieces, the Metaspace decoder
  // with U+2581 and a space prepended to the first word
  if not doc.GetAsObject('model', model) or (model^.U['type'] <> 'BPE') or
     not model^.GetAsObject('vocab', vocab) or
     not doc.GetAsObject('decoder', dec) or (dec^.U['type'] <> 'Metaspace') or
     (dec^.U['replacement'] <> ms) or
     (dec^.U['prepend_scheme'] <> 'always') then
    EInferError.RaiseUtf8('%: % is not a BPE model with the Metaspace decoder',
      [self, aTokenizerFile]);
  n := vocab^.Count;
  if (n < 1) or (n > 1 shl 20) then
    EInferError.RaiseUtf8('%: % pieces', [self, n]);
  SetLength(fPieces, n);
  for i := 0 to n - 1 do
  begin
    id := VariantToIntegerDef(vocab^.Values[i], -1);
    if (id < 0) or (id >= n) or (fPieces[id] <> '') or (vocab^.Names[i] = '') then
      EInferError.RaiseUtf8('%: piece % has id %', [self, vocab^.Names[i], id]);
    if PosEx(ms, vocab^.Names[i], 2) > 0 then
      EInferError.RaiseUtf8('%: piece % holds U+2581 past its start', [self, id]);
    fPieces[id] := vocab^.Names[i];
  end;
  // the control tokens give no text (our rule, see the class)
  if doc.GetAsArray('added_tokens', added) then
    for i := 0 to added^.Count - 1 do
    begin
      tok := _Safe(added^.Values[i]);
      id := tok^.I['id'];
      content := tok^.U['content'];
      if (id < 0) or (id >= n) then
        continue; // outside the vocabulary: no text anyway
      if seen = nil then
        SetLength(seen, n);
      if seen[id] then
        EInferError.RaiseUtf8('%: added token % listed twice', [self, id]);
      seen[id] := true;
      // its content must be its piece: the rule reads the content
      if content <> fPieces[id] then
        EInferError.RaiseUtf8('%: added token % reads "%", its piece "%"',
          [self, id, content, fPieces[id]]);
      if tok^.B['special'] or
         ((content[1] = '<') and (content[length(content)] = '>')) then
        fPieces[id] := '';
    end;
end;

function TParakeetText.Count: integer;
begin
  result := length(fPieces);
end;

function TParakeetText.HasText(aId: integer): boolean;
begin
  result := (aId >= 0) and (aId < length(fPieces)) and (fPieces[aId] <> '');
end;

function TParakeetText.TextIds(const aSteps: TParakeetSteps; aRows, aEos,
  aMaxTokens: PtrInt; out aIds: TIntegerDynArray): boolean;
var
  i, n, last: PtrInt;
begin
  result := true;
  // the search stopped at its length bound: rows left unread
  if aSteps.Count > 0 then
  begin
    last := aSteps.Count - 1;
    if (aSteps.Tokens[last] <> aEos) and
       (aSteps.Frames[last] + aSteps.Durations[last] < aRows) then
      result := false;
  end
  else if aRows > 0 then
    result := false;
  aIds := nil;
  SetLength(aIds, aSteps.Count);
  n := 0;
  for i := 0 to aSteps.Count - 1 do
  begin
    if (aSteps.Tokens[i] = aEos) or not HasText(aSteps.Tokens[i]) then
      continue; // the blank, the end token, the other control tokens
    if n >= aMaxTokens then
    begin
      result := false; // a token past the limit: cut before it
      break;
    end;
    aIds[n] := aSteps.Tokens[i];
    inc(n);
  end;
  SetLength(aIds, n);
end;

function TParakeetText.Decode(const aIds: array of integer): RawUtf8;
var
  i: PtrInt;
  w: TTextWriter;
  tmp: TTextWriterStackBuffer;
begin
  w := TTextWriter.CreateOwnedStream(tmp);
  try
    for i := 0 to high(aIds) do
      if (aIds[i] >= 0) and (aIds[i] < length(fPieces)) then
        w.AddString(fPieces[aIds[i]]);
    w.SetText(result);
  finally
    w.Free;
  end;
  result := StringReplaceAll(result, Metaspace, ' ');
  if (result <> '') and (result[1] = ' ') then
    delete(result, 1, 1);
end;

end.
