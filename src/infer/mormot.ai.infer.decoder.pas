/// native inference engine - the decoder (causal language model) of every family
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - what the families share: the settings with the kind of every layer, the
//   KV cache of a sequence (TDecoderContext), the weights read from a
//   safetensors or a GGUF file, the forward pass over the layers, the hand-over
//   to a device (GPU) - a family (mormot.ai.infer.model.qwen3) reads its own
//   settings and tensor names and registers its class
// - the layers today: pre-norm self-attention (RMSNorm, Q/K/V projections -
//   with a bias where the family has one -, RMSNorm of every Q and K head where
//   it has one, rotary positions, grouped-query causal attention, output
//   projection) and a pre-norm SwiGLU feed-forward block,
//   both with a residual; a final RMSNorm and the language-model head (tied to
//   the embedding or its own matrix) - TDecoderLayerSpec names the kind of
//   every layer, so another mixer (linear attention) docks in there; an
//   attention layer may see a sliding window of keys only (Window) and may go
//   without rotary positions (NoRope, NoPE); the feed-forward block is dense or
//   a mixture of experts (dfMoe: a softmax router picks the top k of the
//   experts per token, their SwiGLU outputs are summed with the router
//   weights, renormed or not)
// - what gpt-oss adds (TDecoderModel.Extras): attention sinks (a learned
//   logit per head in every softmax), a bias on the output projection, the
//   router and the experts, the clamped SwiGLU (SwiGluLimit); and YaRN rotary
//   positions (RopeFactor: frequencies between interpolation and extrapolation,
//   cos and sin scaled by an attention factor), computed in Rotary for every
//   executor
// - what Qwen3.5 adds: the Gated DeltaNet mixer (dmDeltaNet - a linear
//   attention whose state per value head is a matrix carried from token to
//   token, behind a depthwise causal convolution: TDecoderContext keeps both
//   per layer), an output gate on the attention (Spec.OutputGate) and a partial
//   rotary factor (Config.RopeDims); a context with such a layer can go back to
//   its start, stay where it is, or go back to a restore point: a copy of the
//   states before a chosen token (TDecoderContext.CheckpointId, a turn start)
// - a sliding-window layer keeps the keys a next token may see, not the whole
//   sequence: its cache rows start at a base position that moves on when the
//   buffer is full (FullCache keeps every key and only masks, the reference);
//   a cached prefix is then a valid restore point only while its window is
//   still there (TDecoderContext.Restorable) - Reuse computes again otherwise
// - weights: F32 is used in place (memory-mapped), BF16 widened to F32 once at
//   load (exact: BF16 is the upper half of an F32); or every matrix quantized
//   to Q8_0 (or Q4_0) at load, byte for byte as a GGUF writer does it; the
//   embedding rows are then read per token; or a llama.cpp GGUF file: its
//   blocks used in place
// - a decoder may also be one stack of a larger checkpoint (CreateStack: its
//   settings from an object inside config.json, its tensors under a prefix,
//   its own embedding and head or none of either, or several heads picked
//   per call - backlog B18), and take embedding rows
//   instead of token ids (ForwardEmbeds, which also hands back the normed last
//   row, on a device too) - the language model of a speech, vision or
//   audio model; a model forgets its weights on a GPU backend when it is
//   freed (TInferBackend.ForgetWeights)
// - arithmetic: matrix products through the backend; norms, rotary positions
//   and attention in double, stored as single. Rotary angles follow the float32
//   steps of the reference (inverse frequency and angle rounded to single)
// - the model is immutable after loading and may serve several threads; every
//   sequence brings its own TDecoderContext with its KV cache and scratch buffers
unit mormot.ai.infer.decoder;

{
  *****************************************************************************

    - TDecoderConfig: the hyper-parameters and the kind of every layer
    - TDecoderContext: KV cache and scratch buffers of one sequence
    - TDecoderModel: weights validated at load, Forward over new tokens, Greedy
    - TDecoderDevice: computes a TDecoderModel elsewhere (a GPU)
    - TDecoderRouteTape: the expert choices of one run handed to another
    - RegisterDecoderModel / NewDecoderModel: a family by its model type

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
  mormot.ai.infer.loader.gguf,
  mormot.ai.infer.backend,
  mormot.ai.infer.backend.cpu,
  mormot.ai.infer.kernels, // InferF32ToHalfRow
  mormot.ai.infer.sampler; // InferArgMax

type
  /// how a layer mixes the tokens of the sequence
  // - dmAttention: causal grouped-query attention over every cached token
  // - dmDeltaNet: the Gated DeltaNet of Qwen3.5 - Q, K and V through a
  // depthwise causal convolution with silu, Q and K L2-normed per head (Q also
  // times 1 / sqrt(key dim)), per value head a state S [key dim, value dim]
  // decayed by exp(g) and updated by the delta rule at the rate beta, read by
  // Q; an RMSNorm per value head times silu(z), an output projection - the
  // shapes in Config.Lin*
  TDecoderMixer = (
    dmAttention,
    dmDeltaNet);

  /// the feed-forward block of a layer
  // - dfDense: one SwiGLU block (gate, up, down)
  // - dfMoe: a mixture of experts - a router (softmax over Experts logits)
  // picks ExpertsUsed SwiGLU blocks of ExpertIntermediate per token, their
  // outputs are summed with the router probabilities (renormed to a sum of 1
  // when NormTopK)
  // - dfDenseMoe: both side by side on the same input (Gemma 4): the dense
  // block on the pre-FFN norm, the experts on their own norm (MoeInNorm), each
  // output normed (DenseOutNorm, MoeOutNorm), their sum normed again
  // (FfnNorm); the router of Gemma (RouterScale, ExpertScale)
  TDecoderFfn = (
    dfDense,
    dfMoe,
    dfDenseMoe);

  /// the activation of the gate in every feed-forward block
  // - daSilu: SwiGLU, silu(gate) * up; daGeluTanh: GeGLU with the tanh
  // approximation of GELU (gelu_pytorch_tanh), gelu(gate) * up
  TDecoderActivation = (
    daSilu,
    daGeluTanh);

  /// the kind of one layer
  // - all zero (the default of a new array) is attention over every cached
  // token with rotary positions and a dense block
  TDecoderLayerSpec = record
    Mixer: TDecoderMixer;
    Ffn: TDecoderFfn;
    /// a sliding window of dmAttention: a token sees the last Window tokens,
    // itself included (key j for query i when i - Window < j <= i, as
    // transformers masks it); 0: every token before it
    Window: PtrInt;
    /// no rotary positions on Q and K in this layer (NoPE)
    NoRope: boolean;
    /// the attention heads of this layer: 0 for HeadDim and KvHeads of the
    // config (CheckConfig fills them in) - Gemma 4 has wider heads and fewer
    // KV heads in its full-attention layers
    HeadDim, KvHeads: PtrInt;
    /// the second rotary set of the config (Rope2Theta, Rope2Partial)
    Rope2: boolean;
    /// V is the K projection (no V matrix): the raw keys before their norm
    // and rotary positions (Gemma 4 attention_k_eq_v)
    KIsV: boolean;
    /// the Q projection gives per head the query, then as many gate values:
    // the attention output is multiplied by sigmoid(gate) before the output
    // projection (Qwen3.5)
    OutputGate: boolean;
    /// 0: the layer keeps its own keys and values; s > 0: it reads the cache
    // of layer s - 1, an earlier dmAttention layer with a cache of its own
    // and the same window and heads, and has no K and V projection (the
    // shared KV layers of Gemma 4 E2B / E4B: num_kv_shared_layers)
    KvShare: PtrInt;
    /// 0: the dense block is Intermediate wide; else its width in this
    // layer (Gemma 4 E2B: the double-wide MLP of the shared layers)
    FfnWidth: PtrInt;
  end;
  TDecoderLayerSpecDynArray = array of TDecoderLayerSpec;

  /// decoder hyper-parameters
  TDecoderConfig = record
    VocabSize: PtrInt;
    Hidden: PtrInt;
    Layers: PtrInt;
    Heads: PtrInt;
    KvHeads: PtrInt;
    HeadDim: PtrInt;
    Intermediate: PtrInt;
    MaxPositions: PtrInt;
    RmsEps: double;
    RopeTheta: double;
    TiedEmbeddings: boolean;
    /// the experts of a dfMoe layer (0 without one)
    Experts: PtrInt;
    /// the experts a token goes through (top k)
    ExpertsUsed: PtrInt;
    /// the hidden width of one expert
    ExpertIntermediate: PtrInt;
    /// the weights of the chosen experts renormed to a sum of 1
    NormTopK: boolean;
    /// > 0: the clamped SwiGLU of gpt-oss in every feed-forward block, with
    // SwiGluAlpha (TInferBackend.SwiGlu); 0: the plain one
    SwiGluLimit: single;
    SwiGluAlpha: single;
    /// > 0: YaRN rotary positions (rope_type yarn) with this scaling factor;
    // 0: plain RoPE (the other Rope* fields unused)
    RopeFactor: double;
    /// YaRN: original_max_position_embeddings, beta_fast, beta_slow, truncate
    RopeOriginal: PtrInt;
    RopeBetaFast, RopeBetaSlow: double;
    RopeTruncate: boolean;
    /// YaRN: the factor of cos and sin (attention_factor); 0 derives it from
    // RopeFactor as transformers does (0.1 ln factor + 1)
    RopeAttention: double;
    /// the kind of every layer ([Layers]) - a family that leaves it empty
    // gets attention and a dense block in every layer
    Spec: TDecoderLayerSpecDynArray;
    /// the gate activation of every feed-forward block
    Activation: TDecoderActivation;
    /// > 0: the factor of the attention scores in place of 1 / sqrt(head
    // dim) (Gemma 4: 1)
    AttentionScale: double;
    /// > 0: the token embeddings times this (Gemma: sqrt(Hidden) in float32)
    EmbedScale: single;
    /// > 0: logits := tanh(logits / LogitSoftcap) * LogitSoftcap
    LogitSoftcap: double;
    /// the norms of Gemma around both blocks: the attention output normed
    // (AttnNorm) and the feed-forward output (FfnNorm) before the residual
    SandwichNorm: boolean;
    /// an RMSNorm without weight over every V head (Gemma 4)
    ValueNorm: boolean;
    /// the rotary set of the layers with Spec.Rope2: its theta, and the share
    // of each head that rotates (the "proportional" RoPE of Gemma 4: the
    // frequencies over the whole head dimension, those beyond the share 0)
    Rope2Theta, Rope2Partial: double;
    /// the values at the start of every head that rotate in the first rotary
    // set: 0 (CheckConfig fills in HeadDim) for all of them, fewer for a
    // partial rotary factor (Qwen3.5: a quarter) - rotate_half within them
    RopeDims: PtrInt;
    /// the dmDeltaNet layers: key and value heads (a key head is read by
    // LinValueHeads div LinKeyHeads neighbouring value heads), their widths,
    // the kernel of the causal convolution - 0 without such a layer
    LinKeyHeads, LinValueHeads, LinKeyDim, LinValueDim, LinConv: PtrInt;
    /// the value heads in llama.cpp's tiled order (a GGUF file with more value
    // than key heads): value head h reads key head h mod LinKeyHeads, not h div
    // (LinValueHeads div LinKeyHeads) - every per-value-head tensor in that order
    LinTiled: boolean;
    /// > 0: the per-layer inputs of Gemma 4 E2B / E4B (hidden_size_per_layer
    // _input, P): a token gives each layer P values of its own - a row of the
    // table [VocabSize, Layers * P] times sqrt(P), plus a projection of the
    // scaled embedding normed per layer, the sum times 1 / sqrt(2) - which the
    // layer gates in after its feed-forward block (PerLayerBlock); 0: none
    PerLayerInput: PtrInt;
  end;

  /// weights by expert
  TInferWeightDynArray = array of TInferWeight;

  /// the weights of one decoder layer - F32 views
  // - Gate, Up and Down for a dfDense layer; Router ([Experts, Hidden], F32)
  // and ExpertGate, ExpertUp, ExpertDown ([Experts] each) for a dfMoe one
  // - QNorm and KNorm ([HeadDim]): the RMSNorm of every Q and K head (Qwen3),
  // nil without one; QBias, KBias and VBias ([Heads or KvHeads * HeadDim]):
  // nil without a bias (Qwen2 has one); OBias ([Hidden]) likewise (gpt-oss)
  // - Sinks ([Heads]): the attention sinks (gpt-oss), nil without
  // - RouterBias ([Experts]), ExpertGateBias and ExpertUpBias ([Experts *
  // ExpertIntermediate], expert by expert) and ExpertDownBias ([Experts *
  // Hidden]): the biases of a dfMoe layer (gpt-oss), nil without
  // - Gemma (SandwichNorm): PostNorm is the pre-FFN norm, AttnNorm normes the
  // attention output, FfnNorm the feed-forward output; a dfDenseMoe layer
  // adds DenseOutNorm, MoeInNorm and MoeOutNorm, RouterScale ([Hidden], the
  // router input after an RMSNorm without weight: router.scale * hidden^-0.5)
  // and ExpertScale ([Experts], times the renormed top-k weights); Scalar
  // ([1]) multiplies the whole state after the layer, whatever its value
  // (nil: none)
  // - a dmDeltaNet layer: LinQkv ([2 key + value width, Hidden]: the Q, K
  // and V rows), LinZ ([value width, Hidden], the gates of the norm), LinB and
  // LinA ([value heads, Hidden]: beta and the decay), LinOut ([Hidden, value
  // width]); LinConvW ([channels, LinConv], the convolution), LinDtBias and
  // LinNegA ([value heads]: -exp(A_log)), LinNorm ([LinValueDim], the weight
  // of the gated RMSNorm); Q, K, V and O stay empty
  // - a layer with Spec.KvShare: K, V and KNorm stay empty
  // - PerLayerInput: PleGate ([P, Hidden]), PleProj ([Hidden, P]) and PleNorm
  // ([Hidden], the norm of the projection before the residual)
  TDecoderLayer = record
    Q, K, V, O, Gate, Up, Down: TInferWeight;
    QNorm, KNorm, InputNorm, PostNorm: PSingleArray;
    AttnNorm, FfnNorm, DenseOutNorm, MoeInNorm, MoeOutNorm: PSingleArray;
    RouterScale, ExpertScale: PSingleArray;
    Scalar: PSingleArray;
    QBias, KBias, VBias, OBias: PSingleArray;
    Sinks: PSingleArray;
    Router: TInferWeight;
    RouterBias: PSingleArray;
    ExpertGate, ExpertUp, ExpertDown: TInferWeightDynArray;
    ExpertGateBias, ExpertUpBias, ExpertDownBias: PSingleArray;
    LinQkv, LinZ, LinB, LinA, LinOut: TInferWeight;
    LinConvW, LinDtBias, LinNegA, LinNorm: PSingleArray;
    PleGate, PleProj: TInferWeight;
    PleNorm: PSingleArray;
  end;
  TDecoderLayerDynArray = array of TDecoderLayer;

  /// what a model computes beyond attention, RMSNorm and a plain SwiGLU
  // (TDecoderModel.Extras): a device refuses a model with one it lacks
  // - dxSinks: attention sinks; dxOutputBias: a bias on the attention output;
  // dxRouterBias, dxExpertBias: biases of a mixture of experts; dxSwiGluLimit:
  // the clamped SwiGLU of gpt-oss
  // - Gemma 4: dxLayerShapes (heads of another width or count in some
  // layers), dxAttentionScale, dxGeluTanh, dxSandwichNorm, dxValueNorm,
  // dxSharedKv (Spec.KIsV), dxEmbedScale, dxLogitSoftcap, dxLayerScalar,
  // dxSecondRope, dxDenseMoe
  // - Qwen3.5: dxOutputGate (Spec.OutputGate), dxPartialRope (RopeDims below
  // HeadDim); its dmDeltaNet layers a device refuses by their mixer
  // - Gemma 4 E2B / E4B: dxKvShare (Spec.KvShare: a layer on the cache of
  // another one - not dxSharedKv, which is K=V), dxPerLayerInput
  // (Config.PerLayerInput), dxFfnWidth (Spec.FfnWidth)
  TDecoderExtra = (
    dxSinks,
    dxOutputBias,
    dxRouterBias,
    dxExpertBias,
    dxSwiGluLimit,
    dxLayerShapes,
    dxAttentionScale,
    dxGeluTanh,
    dxSandwichNorm,
    dxValueNorm,
    dxSharedKv,
    dxEmbedScale,
    dxLogitSoftcap,
    dxLayerScalar,
    dxSecondRope,
    dxDenseMoe,
    dxOutputGate,
    dxPartialRope,
    dxKvShare,
    dxPerLayerInput,
    dxFfnWidth);
  TDecoderExtras = set of TDecoderExtra;

const
  /// how many restore points of its states a context keeps by default
  // (TDecoderContext.MaxCheckpoints)
  DECODER_CHECKPOINTS = 4;

  /// the fewest tokens a KV cache is laid out for when it is first allocated
  // (DecoderCacheRows): a short prompt and a short answer fit without growing
  // - growing a device cache allocates new buffers for every layer and copies
  // the rows, which costs several ms per growth on a GPU
  DECODER_MIN_CACHE = 256;

  /// the extras of gpt-oss, which the GPU devices compute
  DECODER_EXTRAS_GPTOSS = [dxSinks, dxOutputBias, dxRouterBias, dxExpertBias,
    dxSwiGluLimit];

  /// the extras of Gemma 4, which the GPU devices compute (slices D6e1 and
  // D6e2; those of E2B / E4B since slice 8b)
  DECODER_EXTRAS_GEMMA4 = [dxLayerShapes, dxAttentionScale, dxGeluTanh,
    dxSandwichNorm, dxValueNorm, dxSharedKv, dxEmbedScale, dxLogitSoftcap,
    dxLayerScalar, dxSecondRope, dxDenseMoe, dxKvShare, dxPerLayerInput,
    dxFfnWidth];

type

  /// called with intermediate states of a Forward, for diagnosis and tests
  // - aName: 'embed' (input of layer 0), 'layerNN' (output of layer NN),
  // 'layer00_attn' / 'layer00_mlp' (attention and MLP output of layer 0, before
  // the residual), 'norm' (final RMSNorm); aValues is [aRows, aCols] and only
  // valid during the call
  TOnDecoderState = procedure(const aName: RawUtf8; aValues: PSingleArray;
    aRows, aCols: PtrInt) of object;

  TDecoderDevice = class;
  TDecoderModel = class;

  /// what TDecoderModel.Route does with its TDecoderRouteTape
  // - drmOff: routes from the logits; drmRecord: routes from the logits and
  // appends the choice; drmReplay: routes from the logits, compares, and hands
  // out the next recorded choice instead
  TDecoderRouteMode = (
    drmOff,
    drmRecord,
    drmReplay);

  /// the expert choices (ids and weights) of a run, recorded token by token
  // and layer by layer, handed in the same order to another run of the same
  // tokens - for tests: a device given the CPU's choice computes the same
  // experts, so its logits differ by arithmetic only, not by a near tie of the
  // router; the choice it would have made is compared (Differs, DiffersGap)
  // - both runs must route the tokens in the same order: layer by layer, the
  // rows of a chunk in order - so the same chunks (the CPU takes all tokens
  // of a Forward at once, a device up to its chunk size: a short prompt)
  // - not thread-safe: one sequence at a time on its model
  TDecoderRouteTape = class
  protected
    fMode: TDecoderRouteMode;
    fChosen: TIntegerDynArray;
    fWeights: TSingleDynArray;
    fCount, fPos, fRoutes, fDiffers: PtrInt; // in routed tokens
    fDiffersGap: double;
    procedure Put(aChosen: PIntegerArray; aWeights: PSingleArray; aUsed: PtrInt);
    procedure Take(aLogits: PSingleArray; aChosen: PIntegerArray;
      aWeights: PSingleArray; aExperts, aUsed: PtrInt);
  public
    /// forget the recorded choices and the counters
    procedure Clear;
    /// record the choice of one routed token from elsewhere - aUsed experts
    // and their weights (renormed, times any per-expert scale), in the order
    // a run takes them (layer by layer, the rows of a chunk in order): the
    // router of a reference handed to this engine
    procedure Add(aChosen: PIntegerArray; aWeights: PSingleArray; aUsed: PtrInt);
    /// drmRecord before the reference run, drmReplay before the other one -
    // a recording starts over once everything recorded was replayed
    property Mode: TDecoderRouteMode
      read fMode write fMode;
    /// routed tokens recorded and not yet replayed
    function Pending: PtrInt;
    /// tokens replayed since Clear
    property Routes: PtrInt
      read fRoutes;
    /// replayed tokens whose own choice (from the logits of the replaying
    // run) was another set of experts than the recorded one
    property Differs: PtrInt
      read fDiffers;
    /// the largest gap, among Differs, between the k-th highest router logit
    // of the replaying run and the highest one it left out: a near tie gives
    // a small gap, a wrong routing a large one
    property DiffersGap: double
      read fDiffersGap;
  end;

  /// a restore point of the recurrent states of a context: its length and
  // the slot of the copy (TDecoderContext.SaveStates)
  TDecoderCheckpoint = record
    Length: PtrInt;
    Slot: PtrInt;
  end;

  /// the KV cache and scratch buffers of one sequence
  // - one per concurrent sequence; may be reused for another sequence after
  // Reset, and for another model of the same shape
  // - remembers the id at every cached position: a prompt that starts with
  // the same tokens keeps their keys and values (Common, then Truncate) - the
  // cache of position i depends on the tokens 0..i only; a position fed an
  // embedding row (ForwardEmbeds) has no id: -1, which Common never matches,
  // so no common prefix reaches past it
  // - a layer with a sliding window keeps the rows from Base[layer] on, enough
  // for the next token (FullCache: all of them); going back is only possible
  // to a length whose window is still there (Restorable)
  // - a dmDeltaNet layer keeps no rows but a state of the whole sequence (the
  // convolution inputs and the delta-rule matrices): such a context can stay
  // where it is, start again, or go back to a restore point - a copy of the
  // state before a token CheckpointId (a chat template's turn start,
  // TChatTemplate.TurnStart), the last MaxCheckpoints of them; a Forward that
  // failed leaves its state undone - then only 0 and the restore points
  TDecoderContext = class
  protected
    fDevice: TDecoderDevice; // nil: the keys and values are in the arrays below
    fLength, fCapacity, fReserve: PtrInt;
    fLayers: PtrInt;
    fKvW: array of PtrInt; // per layer: KV heads * head dim of the cache rows
    fOwner: integer; // serial of the model whose keys and values are cached
    fFullCache: boolean;
    fKeys, fValues: array of TSingleDynArray; // per layer [rows, kvWidth]
    // the same as IEEE halves when fKvF16 - one of the two sets is in use
    fKeysH, fValuesH: array of TWordDynArray;
    // the cache holds halves: TDecoderModel.KvF16 when the rows were laid
    // out, or the format of a device context (TQwen3Cuda.KvF16 ...)
    fKvF16: boolean;
    // per layer: the sliding window (0: none, or kept in full) and the
    // position of row 0 of fKeys / fValues (0 without a window)
    fWindow, fBase: array of PtrInt;
    fIds: TIntegerDynArray; // [capacity] the token at every cached position
    fX, fH, fQ, fK, fV, fAttn, fTmp, fGate, fUp: TSingleDynArray;
    fCos, fSin: TSingleDynArray; // [new tokens, HeadDim / 2] rotary factors
    fCos2, fSin2: TSingleDynArray; // the second rotary set (Rope2)
    fMoeOut: TSingleDynArray; // a dfDenseMoe layer: the experts' sum
    // a dfMoe layer: router logits [new tokens, Experts], the chosen experts
    // and their weights [new tokens, ExpertsUsed], the rows of one expert
    // (gathered input, output, row index, weight)
    fRoute, fChosenW, fGather, fExpertOut, fRowW: TSingleDynArray;
    fChosen, fRow: TIntegerDynArray;
    // per dmDeltaNet layer (nil for the others): the last LinConv - 1 inputs
    // of every convolution channel [channels, LinConv - 1], oldest first, and
    // the states [value heads, value dim, key dim] (a column of S per row)
    fConv, fState: array of TSingleDynArray;
    fRecurrent: boolean; // a layer carries a state
    fStateOk: boolean; // the states hold exactly the fLength tokens
    fTailRows: PtrInt; // the rows the shared tail computed in the last Forward
    // the restore points of the states, the oldest first: [0, fCheckpointCount)
    // in use, the others buffers to take again
    fCheckpoints: array of TDecoderCheckpoint;
    fCheckpointCount, fMaxCheckpoints: PtrInt;
    fCheckpointId: integer;
    // the copies of the states per slot, as fConv and fState (SaveStates)
    fSlotConv, fSlotState: array of array of TSingleDynArray;
    // every part so far started at 0 or at a CheckpointId token, and none
    // held one after its start: the rows are split as a fresh pass splits
    // them - the restore points are kept only then
    fAligned: boolean;
    // an output gate: the Q rows with their gates, the gates alone
    fQg, fGateQ: TSingleDynArray;
    // per-layer inputs (about 35 KB per new token for E2B, before pruning):
    // the scaled embedding [new tokens, Hidden], the table
    // rows times sqrt(P) layer by layer [Layers, new tokens, P], the inputs
    // of the running layer and its gate [new tokens, P], one table row as
    // read [Layers * P]
    fX0, fPleTok, fPle, fPleH, fPleRow: TSingleDynArray;
    // a dmDeltaNet layer: the convolved Q, K, V rows, z, beta and the decay
    // (their projections first, then silu(z), the factors), the output before
    // its projection
    fQkv, fZ, fBeta, fDecay, fCore: TSingleDynArray;
    // the running dmDeltaNet layer, read by its items on the backend's threads
    // (here, not in the model: a model serves several contexts at once)
    fDnModel: TDecoderModel;
    fDnLayer, fDnRows: PtrInt;
    procedure DeltaPrepItem(aItem: integer);
    function GetId(aPosition: PtrInt): integer;
    procedure SetFullCache(aValue: boolean);
    procedure SetMaxCheckpoints(aValue: PtrInt);
    procedure SetCheckpointId(aValue: integer);
    /// keep the states as the restore point at Length (the oldest one goes
    // beyond MaxCheckpoints) - not when a fresh pass would split the rows
    // before it otherwise: Usable would never take it
    procedure SaveCheckpoint;
    /// the index of the restore point at aLength, -1 if none
    function FindCheckpoint(aLength: PtrInt): PtrInt;
    /// forget the restore points after aLength
    procedure DropCheckpoints(aLength: PtrInt);
    /// copy the states into slot aSlot (from 0, a new one is the next after
    // the last) - a device context overrides both with its own buffers
    procedure SaveStates(aSlot: PtrInt); virtual;
    /// copy the states of slot aSlot back
    procedure LoadStates(aSlot: PtrInt); virtual;
    /// before aCount new rows of aIds (nil: embedding rows): refuse an undone
    // recurrent state, note a part a fresh pass would not make (fAligned) -
    // a device calls it where its Forward starts
    procedure CheckPart(aIds: PIntegerArray; aCount: PtrInt);
  public
    /// an empty context: no restore points until CheckpointId is set
    constructor Create;
    /// forget the cached tokens - the buffers stay allocated
    procedure Reset;
    /// keep the first aLength cached tokens, forget the others
    // - raises EInferError unless 0 <= aLength <= Length and Restorable(aLength)
    procedure Truncate(aLength: PtrInt);
    /// true when the cache can go back to its first aLength tokens: every
    // sliding window still holds the keys position aLength sees (always for 0
    // and Length, and without a sliding window); with a dmDeltaNet layer only
    // 0, a restore point, and Length after a Forward that went through
    function Restorable(aLength: PtrInt): boolean;
    /// how many of the first tokens of aIds[0..aCount-1] the cache holds:
    // the length of the common prefix
    function Common(aIds: PIntegerArray; aCount: PtrInt): PtrInt;
    /// the longest start of aIds[0..aCount-1] that the cache holds and can go
    // back to: Common, else the last restore point before its end (where aIds
    // holds the CheckpointId too, see CheckpointId), else 0
    function Usable(aIds: PIntegerArray; aCount: PtrInt): PtrInt;
    /// the cache rows layer aLayer holds allocated (0 before the first
    // Forward) - a sliding window keeps about twice its size
    function CachedRows(aLayer: PtrInt): PtrInt;
    /// the position of the first cache row of layer aLayer (0 unless its
    // sliding window has moved on)
    function CachedBase(aLayer: PtrInt): PtrInt;
    /// keep the keys of every token also in sliding-window layers, which then
    // only mask (the reference, and every length restorable) - set it on an
    // empty context; false by default
    property FullCache: boolean
      read fFullCache write SetFullCache;
    /// the rows the layers of TDecoderModel.SharedTail computed in the last
    // chunk of the last Forward on this context (each chunk sets it: a device
    // runs a long prompt in chunks, today of 256 rows at most, the CPU splits
    // only at restore points of a recurrent layer): all its rows, 1 (the last row
    // alone) or 0 (skipped: no output asked for) - a diagnostic, for the tests
    property TailRows: PtrInt
      read fTailRows;
    /// true when the KV cache holds IEEE halves: on the CPU TDecoderModel.KvF16
    // as the rows were laid out (where the backend supports it), on a device
    // the KvF16 of the device when its cache was allocated
    property KvF16: boolean
      read fKvF16;
    /// a dmDeltaNet context keeps its states before every token of this id
    // it is fed (TDecoderModel.Forward splits its rows there): the restore
    // points - -1 (the default) for none
    // - the rows are split by the ids alone: Usable only takes a restore point
    // where the cache holds the CheckpointId and before which every part
    // started at 0 or at such a token (not a prompt fed in two calls that
    // split elsewhere, nor a token by token continuation) - a context with the
    // same CheckpointId splits the rows before it alike from the start, so the
    // state is the same bit for bit, on every backend
    // - another id forgets the restore points: the rows cached are split by
    // the old one
    property CheckpointId: integer
      read fCheckpointId write SetCheckpointId;
    /// the tokens the KV cache is laid out for at least when it grows next
    // (0, the default: DecoderCacheRows alone) - set it to the prompt plus the
    // answer when both are known, so that decoding never stops to grow the
    // cache (on a device: new buffers for every layer, the rows copied)
    // - capped at MaxPositions (on Vulkan also at the buffer the device can
    // bind); otherwise the cache is allocated in that size, and an allocation
    // that fails raises as one for the tokens themselves would - a sliding
    // window layer sizes its own rows
    property Reserve: PtrInt
      read fReserve write fReserve;
    /// the tokens the KV cache has room for before it grows (0 before the
    // first Forward)
    property Capacity: PtrInt
      read fCapacity;
    /// how many restore points are kept, the last ones (DECODER_CHECKPOINTS
    // by default; 0: none) - each one is a copy of every state: about 19 MiB
    // for Qwen3.5-0.8B
    property MaxCheckpoints: PtrInt
      read fMaxCheckpoints write SetMaxCheckpoints;
    /// the restore points held
    property Checkpoints: PtrInt
      read fCheckpointCount;
    /// tokens in the KV cache = position of the next token
    property Length: PtrInt
      read fLength;
    /// the token cached at aPosition (0 .. Length - 1), -1 where an
    // embedding row was fed (ForwardEmbeds)
    property Id[aPosition: PtrInt]: integer
      read GetId;
    /// the device that keeps the keys and values of this context (a context
    // of TDecoderDevice.NewDeviceContext), nil for one of TDecoderModel
    property Device: TDecoderDevice
      read fDevice;
  end;

  /// a causal language model over a safetensors folder or a GGUF file
  // - abstract: a family (TQwen3Model) reads its settings and maps its tensor
  // names, then registers its class (RegisterDecoderModel)
  TDecoderModel = class
  protected
    fSerial: integer; // unique per instance: an address may be reused after Free
    fDevice: TDecoderDevice;
    fKvF16: boolean;
    fConfig: TDecoderConfig;
    fFile: TSafeTensorsFile; // Create: a Hugging Face folder
    fGguf: TGgufFile; // CreateFromGguf: one llama.cpp file
    fBackend: TInferBackend;
    fOwned: array of TSingleDynArray; // BF16 tensors widened at load
    fOwnedQ8: array of array of TInferBlockQ8_0; // matrices quantized at load
    fOwnedQ4: array of array of TInferBlockQ4_0;
    fOwnedMx: array of array of TInferBlockMxfp4; // repacked MXFP4 experts
    fWeights: TInferDType;
    fEmbedSrc: PInferTensor; // the embedding as stored: read per token (nil: none)
    // CreateStack: the object of config.json (dotted path), the prefix that
    // replaces "model." in every tensor name, the tensors of the embedding
    // ('' = none) and of the head
    fStackConfig, fStackPrefix, fStackEmbed, fStackHead: RawUtf8;
    // CreateStack with several heads: the tensors of heads 1.. (head 0 is
    // fStackHead), and every head as used (nil: the one head fHead)
    fStackHeads: TRawUtf8DynArray;
    fStackList: boolean; // CreateStack with a list: its heads checked strictly
    fHeads: TInferWeightDynArray;
    fRouteTape: TDecoderRouteTape;
    fEmbed, fHead: TInferWeight;
    fNorm: PSingleArray;
    fLayer: TDecoderLayerDynArray;
    fInvFreq: TSingleDynArray;
    fRopeScale: single; // YaRN: the factor of cos and sin (1 without)
    fInvFreq2: TSingleDynArray; // the second rotary set ([Rope2HeadDim / 2])
    fRope2HeadDim: PtrInt; // the head dimension of the Rope2 layers
    fOnes: TSingleDynArray; // the weight of an RMSNorm without one
    // the widest Q and KV rows of a layer, and the widest head
    fMaxQw, fMaxKvw, fMaxHeadDim: PtrInt;
    // the widest dense block of a layer (Spec.FfnWidth or Intermediate)
    fMaxFfn: PtrInt;
    // the first of the layers that all read the cache of an earlier one
    // (Gemma 4 E2B / E4B), Layers without such a tail
    fSharedTail: PtrInt;
    // per-layer inputs: the table as stored, read per token ([VocabSize,
    // Layers * P]), the projection of the embedding ([Layers * P, Hidden])
    // and the weight of its norm ([P])
    fPleSrc: PInferTensor;
    fPleProj: TInferWeight;
    fPleNorm: PSingleArray;
    // the conversion running on Backend.RunItems (ConvertRows, WidenTensor)
    fCvSrc: pointer;
    fCvSrcType, fCvType: TInferDType;
    fCvCols, fCvOwned, fCvCount: PtrInt;
    fCvDest: PSingleArray;
    fCvName: RawUtf8;
    procedure ConvertItem(aItem: integer);
    procedure WidenItem(aItem: integer);
    /// the aRows rows of aSrc (aCols values of aSrcType each) quantized into
    // the owned matrix aOwned of aType, the rows on the backend's threads
    procedure ConvertRows(aSrc: pointer; aSrcType: TInferDType; aRows, aCols: PtrInt;
      aType: TInferDType; aOwned: PtrInt; const aName: RawUtf8);
    procedure Init(aBackend: TInferBackend);
    /// read config.json into aDoc and return the object of the settings:
    // aDoc itself (its model_type checked against ModelType), or for a stack
    // the object at its path (the model_type of a stack is not checked)
    function ReadConfig(const aConfigFile: TFileName;
      var aDoc: TDocVariantData): PDocVariantData;
    /// the name in the file of a tensor of the Hugging Face layout - for a
    // stack under its prefix, '' when the stack has no such tensor
    function SourceName(const aName: RawUtf8): RawUtf8;
    /// the tensors of the file whose name starts with aPrefix
    function TensorCountOf(const aPrefix: RawUtf8): PtrInt;
    /// Forward of aIds or of aEmbeds (the other one nil): split before every
    // CheckpointId token of a context with a dmDeltaNet layer, its restore
    // points
    procedure ForwardRows(aCtx: TDecoderContext; aIds: PIntegerArray;
      aEmbeds: PSingleArray; aCount: PtrInt; aLogits: PSingleArray;
      aAllLogits: boolean; const aOnState: TOnDecoderState; aNormed: PSingleArray;
      aHead: PtrInt);
    /// ForwardRows of one part of the rows
    procedure ForwardPart(aCtx: TDecoderContext; aIds: PIntegerArray;
      aEmbeds: PSingleArray; aCount: PtrInt; aLogits: PSingleArray;
      aAllLogits: boolean; const aOnState: TOnDecoderState; aNormed: PSingleArray;
      aHead: PtrInt);
    /// the heads 1.. of CreateStack with several heads, after LoadWeights
    procedure LoadStackHeads;
    /// true when a layer is dmDeltaNet: a context carries states
    function Recurrent: boolean;
    /// fConfig from a Hugging Face config.json - raises EInferError for a
    // setting the family does not support; ends with CheckConfig
    procedure LoadConfig(const aConfigFile: TFileName); virtual; abstract;
    /// fConfig from the metadata of fGguf - as LoadConfig
    procedure LoadGgufConfig; virtual; abstract;
    /// bound every setting, fill an empty Spec, the inverse rotary frequencies
    procedure CheckConfig(const aSource: TFileName);
    /// fInvFreq and fRopeScale of YaRN, from the plain frequencies
    procedure YarnFrequencies;
    /// fEmbedSrc, fEmbed, fNorm, fHead and fLayer from the file
    procedure LoadWeights; virtual; abstract;
    /// the llama.cpp name of a Hugging Face tensor name, '' if there is none
    function GgufName(const aName: RawUtf8): RawUtf8; virtual; abstract;
    /// a tensor by its Hugging Face name - in a GGUF file by llama.cpp's name
    function Find(const aName: RawUtf8): PInferTensor;
    function TensorCount: PtrInt;
    function Checked(const aName: RawUtf8; const aDims: array of Int64;
      aBlocks: boolean = false): PInferTensor;
    function Weight(const aName: RawUtf8; const aDims: array of Int64): PSingleArray;
    function Matrix(const aName: RawUtf8; aRows, aCols: Int64;
      aType: TInferDType): TInferWeight;
    /// aRows rows of aCols values of aSrcType at aSrc (a slice of a tensor,
    // e.g. one expert of a 3-D one) quantized to Q8_0 or Q4_0 and kept with
    // the model, as Matrix quantizes
    function QuantizedRows(aSrc: pointer; aSrcType: TInferDType;
      aRows, aCols: Int64; aType: TInferDType; const aName: RawUtf8): TInferWeight;
    /// the experts of a GGUF tensor [aExperts, aRows, aCols] (by its llama.cpp
    // name): one view per expert into the blocks as stored - Q8_0, Q4_0, Q4_K
    // or Q6_K
    function GgufExperts(const aGgufName: RawUtf8;
      aExperts, aRows, aCols: Int64): TInferWeightDynArray;
    /// a BF16 or F16 tensor widened to F32, kept with the model
    function WidenTensor(t: PInferTensor; const aName: RawUtf8): PSingleArray;
    /// aValues kept with the model (moved: aValues is nil afterwards)
    function Own(var aValues: TSingleDynArray): PSingleArray;
    /// aBlocks zeroed MXFP4 blocks kept with the model - for a family that
    // repacks the blocks of a checkpoint
    function OwnMxfp4(aBlocks: PtrInt): PInferBlockMxfp4Array;
    /// a matrix of aType from the F32 rows of aSrc ([aRows, aCols]) - for a
    // family that reorders a tensor first: idtF32 keeps aSrc with the model
    // (moved, nil afterwards), Q8_0 or Q4_0 quantize it row by row as Matrix
    // does (aSrc left as it is, for the next matrix)
    function MatrixOf(var aSrc: TSingleDynArray; aRows, aCols: Int64;
      aType: TInferDType; const aName: RawUtf8): TInferWeight;
    /// row aRow of aSrc (rows of aCols values of aSrcType) quantized into the
    // blocks of that row of the owned matrix aOwned of aType, one block of 32
    // after the other - raises for a NaN, an infinity or a weight beyond the
    // range
    procedure QuantizeRow(aSrc: pointer; aSrcType: TInferDType; aCols: PtrInt;
      aType: TInferDType; aOwned, aRow: PtrInt; const aName: RawUtf8);
    /// raise unless every FP16 scale of the blocks of aTensor is finite
    procedure CheckBlockScales(aTensor: PInferTensor; const aName: RawUtf8);
    procedure Grow(aCtx: TDecoderContext; aTokens, aNew: PtrInt);
    /// room in the rows of sliding-window layer aLayer for aRows new tokens
    // at aPast: older keys than the window of aPast moved out first
    procedure Slide(aCtx: TDecoderContext; aLayer, aPast, aRows: PtrInt);
    procedure RopeFactors(aCtx: TDecoderContext; aRows, aFirstPos: PtrInt);
    /// the attention of aRows queries at aPast.. over the cache of aLayer
    // (or its source), the rows up to aPast + aRows stored
    procedure Attention(aCtx: TDecoderContext; aLayer, aRows, aPast: PtrInt);
    /// the dmAttention mixer of layer aLayer over aRows new tokens, its output
    // added to fX
    procedure AttentionBlock(aCtx: TDecoderContext; aLayer, aRows, aPast: PtrInt;
      const aOnState: TOnDecoderState);
    /// the keys and values of layer aLayer (one with a cache of its own) from
    // fH into its cache rows at aPast, normed and rotated with the queries in
    // fQ (the sliding window moved first)
    procedure QueryKeys(aCtx: TDecoderContext; aLayer, aRows, aPast: PtrInt);
    /// the dmDeltaNet mixer of layer aLayer over aRows new tokens after aPast
    // ones (0: its state starts again), its output added to fX
    procedure DeltaNetBlock(aCtx: TDecoderContext; aLayer, aRows, aPast: PtrInt;
      const aOnState: TOnDecoderState);
    /// item aItem of what a dmDeltaNet layer computes before its recurrence,
    // over aRows tokens: Q or K head aItem (convolved, then L2-normed), past
    // them value head aItem - 2 * LinKeyHeads (its V convolved, beta and the
    // decay in place of their projections, silu(z))
    procedure DeltaPrep(aCtx: TDecoderContext; aLayer, aRows, aItem: PtrInt);
    /// the dfDense block of layer aLayer, its output added to fX
    procedure DenseBlock(aCtx: TDecoderContext; aLayer, aRows: PtrInt;
      const aOnState: TOnDecoderState);
    /// the dfMoe block of layer aLayer, its output added to fX
    procedure MoeBlock(aCtx: TDecoderContext; aLayer, aRows: PtrInt;
      const aOnState: TOnDecoderState);
    /// the dfDenseMoe block of layer aLayer (Gemma 4), its output added to fX
    procedure DenseMoeBlock(aCtx: TDecoderContext; aLayer, aRows: PtrInt;
      const aOnState: TOnDecoderState);
    /// the dense feed-forward of layer aLayer on fH into fTmp
    procedure DenseFfn(aCtx: TDecoderContext; aLayer, aRows: PtrInt);
    /// the table rows of aIds times sqrt(P) into fPleTok, layer by layer
    // ([Layers, aRows, P]), and the scaled embedding fX into fX0
    procedure PerLayerRows(aCtx: TDecoderContext; aIds: PIntegerArray;
      aRows: PtrInt);
    /// the per-layer inputs of layer aLayer into aDest ([aRows, P]): the
    // projection of fX0 by the rows of the layer, times Hidden^-0.5, normed,
    // plus its rows of fPleTok, times 1 / sqrt(2) - in the order of
    // transformers' project_per_layer_inputs
    procedure PerLayerInputs(aCtx: TDecoderContext; aLayer, aRows: PtrInt;
      aDest: PSingleArray);
    /// the per-layer input of layer aLayer gated into fX: gelu(PleGate fX) *
    // its inputs, through PleProj, normed by PleNorm, added
    procedure PerLayerBlock(aCtx: TDecoderContext; aLayer, aRows: PtrInt);
    /// the per-layer inputs of every layer as the state 'ple' ([aRows,
    // Layers * P], as transformers' project_per_layer_inputs returns them)
    procedure PerLayerState(aCtx: TDecoderContext; aRows: PtrInt;
      const aOnState: TOnDecoderState);
    /// the experts of layer aLayer: fH routed by the logits in fRoute, their
    // weighted sum into aDest ([aRows, Hidden])
    procedure Experts(aCtx: TDecoderContext; aLayer, aRows: PtrInt;
      aDest: PSingleArray);
    /// gate := act(gate) * up as Config.Activation says
    procedure Activate(gate, up: PSingleArray; aCount: PtrInt);
    procedure SetDevice(aDevice: TDecoderDevice);
  public
    /// the model_type of a Hugging Face config.json this class loads
    class function ModelType: RawUtf8; virtual; abstract;
    /// the general.architecture of a GGUF file this class loads
    class function Architecture: RawUtf8; virtual; abstract;
    /// load <aFolder>config.json and <aFolder>model.safetensors (or the files
    // of <aFolder>model.safetensors.index.json)
    // - raises EInferError when a setting is unsupported or a weight is missing
    // or shaped otherwise; aBackend is not owned
    // - aWeights: idtF32 (the reference arithmetic), idtQ8_0 (every matrix
    // quantized at load) or idtQ4_0 (the layers in Q4_0, the head in Q8_0);
    // both need the hidden, attention and feed-forward widths to be
    // multiples of 32
    constructor Create(const aFolder: TFileName; aBackend: TInferBackend;
      aWeights: TInferDType = idtF32); virtual;
    /// load a llama.cpp GGUF file of the architecture: the settings from its
    // metadata, every matrix as stored (Q8_0, Q4_0, Q5_0, Q5_1, Q4_K, Q6_K and
    // MXFP4 used in place, F16 and BF16 widened to F32), a head tied to token_embd when the
    // file has no output.weight
    // - raises EInferError for another architecture, a tensor of another type
    // or shape, a scale that is not finite, or a tensor not understood
    constructor CreateFromGguf(const aFileName: TFileName;
      aBackend: TInferBackend); virtual;
    /// load one decoder stack of a larger checkpoint in a Hugging Face folder
    // (e.g. the talker of a speech model): its settings from the object at
    // aConfigPath of <aFolder>config.json (dotted, e.g. 'talker_config' or
    // 'talker_config.code_predictor_config'), its tensors from
    // <aFolder>model.safetensors with aPrefix in place of "model." (e.g.
    // 'talker.model.'), the token embedding aEmbedding ('' = none: such a
    // model takes embedding rows only, ForwardEmbeds) and the head aHead
    // ('' = none: such a model gives no logits, only the normed state of
    // ForwardEmbeds - for a stack whose caller applies a head per step) - full
    // tensor names, [VocabSize, Hidden] each
    // - the other tensors of the file are left alone; every tensor under
    // aPrefix + 'layers.' must be understood
    // - aWeights as Create
    constructor CreateStack(const aFolder: TFileName; aBackend: TInferBackend;
      const aConfigPath, aPrefix, aEmbedding, aHead: RawUtf8;
      aWeights: TInferDType = idtF32); overload;
    /// CreateStack with several heads aHeads (full tensor names, [VocabSize,
    // Hidden] each; none: no head) - a stack whose steps take turns over
    // heads (a talker's code predictor: one per code group); ForwardEmbeds
    // picks one per call (aHead), on a device too, so the product stays in
    // the pass. Head is aHeads[0], every one is loaded as Head is
    constructor CreateStack(const aFolder: TFileName; aBackend: TInferBackend;
      const aConfigPath, aPrefix, aEmbedding: RawUtf8;
      const aHeads: array of RawUtf8; aWeights: TInferDType = idtF32); overload;
    /// unmap the weights, and forget them on the backend first
    // (ForgetWeights) - the backend must still live
    destructor Destroy; override;
    /// aBackend.ForgetWeights for every byte of weights this model holds (the
    // mapped file, what was widened or quantized at load): a GPU backend
    // drops its copies - called by Destroy for Backend, and by a device for
    // its own backend when it is freed
    procedure ForgetWeights(aBackend: TInferBackend);
    /// a context sized for this model (KV cache grows on demand) - on Device
    // when one is set
    function NewContext: TDecoderContext;
    /// append aCount tokens to the sequence of aCtx and compute them
    // - their positions are aCtx.Length .. aCtx.Length + aCount - 1; their ids,
    // keys and values enter the KV cache - Length only grows once every layer
    // is computed, so an exception in the layers leaves the tokens it held
    // - a context with restore points (TDecoderContext.CheckpointId) computes
    // the tokens in parts, up to every CheckpointId token: an exception in the
    // layers then leaves Length at the start of the part that failed - from
    // the second part on a restore point, when one was kept there (aligned)
    // - aLogits: nil computes no logits; else it receives the logits of the
    // last token ([VocabSize]), or of every new token when aAllLogits
    // ([aCount, VocabSize])
    procedure Forward(aCtx: TDecoderContext; aIds: PIntegerArray; aCount: PtrInt;
      aLogits: PSingleArray; aAllLogits: boolean = false;
      const aOnState: TOnDecoderState = nil);
    /// Forward with aCount embedding rows aEmbeds ([aCount, Hidden] floats)
    // in place of the embeddings of token ids - for text interleaved with
    // image or audio rows, or a stack fed by another model; rows made by
    // Embed give the very logits of Forward with those ids
    // - their positions have no id in the cache (-1): Reuse never keeps them
    // - the rows are copied before the computation: the caller may reuse
    // aEmbeds at once
    // - a loop that feeds floats back (a speech model's talker) adds up
    // rounding: keep its KV cache in floats (KvF16 false - on the CPU the
    // default, on a GPU device not)
    // - aNormed <> nil receives the last row after the final RMSNorm
    // ([Hidden]): what the head multiplies, for a model that feeds it on
    // (a talker's code predictor) or applies a head of its own - on a device
    // too, and with aLogits nil also without a head
    // - aHead: the head of the logits, 0 .. HeadCount - 1 (CreateStack with
    // several heads; 0 is Head) - checked also when aLogits is nil
    procedure ForwardEmbeds(aCtx: TDecoderContext; aEmbeds: PSingleArray;
      aCount: PtrInt; aLogits: PSingleArray; aAllLogits: boolean = false;
      const aOnState: TOnDecoderState = nil; aNormed: PSingleArray = nil;
      aHead: PtrInt = 0);
    /// true when the model has a token embedding: Forward, Embed and Greedy
    // need one (a stack without one takes ForwardEmbeds only)
    function HasEmbedding: boolean;
    /// true when the model has a head: logits need one (a stack without one
    // gives the normed state of ForwardEmbeds only)
    function HasHead: boolean;
    /// how many heads ForwardEmbeds can pick from (aHead): 0 without a head,
    // 1 with one, more for CreateStack with several heads
    function HeadCount: PtrInt;
    /// head aIndex (0 .. HeadCount - 1) as used; 0 is Head
    function HeadOf(aIndex: PtrInt): TInferWeight;
    /// the width of the dense block of layer aLayer (Spec.FfnWidth, else
    // Intermediate)
    function FfnWidth(aLayer: PtrInt): PtrInt;
    /// the layer whose cache layer aLayer reads: itself, or the source of a
    // layer with Spec.KvShare
    function KvLayer(aLayer: PtrInt): PtrInt;
    /// the widest dense feed-forward block of any layer (FfnWidth)
    function MaxFfnWidth: PtrInt;
    /// the first layer of the tail of layers that all read the cache of an
    // earlier one (Spec.KvShare) - Layers when the last layer has a cache of
    // its own
    // - a prompt needs this tail only for the rows it outputs: Forward runs
    // it for the last row alone (or not at all without logits), unless every
    // row's logits, the states or a route tape are asked for
    function SharedTail: PtrInt;
    /// raise EInferError for a model without per-layer inputs, an id outside
    // the vocabulary or a row of the per-layer table with a block scale that
    // is not finite - before anything is computed (a device checks every id
    // of a Forward before its first chunk)
    procedure CheckPerLayerRows(aIds: PIntegerArray; aRows: PtrInt);
    /// the table rows of aIds times sqrt(P), layer by layer, into aDest
    // ([Layers, aRows, P]) - unchecked: CheckPerLayerRows first; aRow is
    // scratch of Layers * P floats
    procedure PerLayerTokens(aIds: PIntegerArray; aRows: PtrInt;
      aRow, aDest: PSingleArray);
    /// the projection of the scaled embedding to the per-layer inputs, as
    // used ([Layers * P, Hidden]; no data without per-layer inputs)
    property PerLayerProjection: TInferWeight
      read fPleProj;
    /// the norm over P of the per-layer inputs (nil without them)
    property PerLayerNorm: PSingleArray
      read fPleNorm;
    /// the channels of the convolution of a dmDeltaNet layer: Q, K and V
    // (the rows a device keeps per token of such a layer)
    function LinChannels: PtrInt;
    /// the aGroup of TInferBackend.DeltaRule for a dmDeltaNet layer: 1 in
    // llama.cpp's tiled order (LinTiled), else LinValueHeads div LinKeyHeads
    function LinGroup: PtrInt;
    /// keep the cached tokens of aCtx that start aIds[0..aCount-1], forget the
    // others, and return how many stayed: the rest of aIds is to be computed
    // - at most aCount - 1 stay, so a Forward of the rest has a token to give
    // logits for; none when aCtx holds a sequence of another model, or when a
    // sliding window no longer holds what the common prefix needs
    // (TDecoderContext.Usable)
    function Reuse(aCtx: TDecoderContext; aIds: PIntegerArray; aCount: PtrInt): PtrInt;
    /// greedy continuation: the prompt is fed after aCtx's cached tokens, then
    // the highest logit is taken until one of aStop or aMaxNew tokens
    // - returns the new ids, the stop token included when one was produced;
    // ties go to the lowest id (like torch.argmax)
    // - afterwards aCtx holds the prompt and every returned token - except the
    // last one when the context reached MaxPositions
    function Greedy(aCtx: TDecoderContext; const aPrompt: array of integer;
      aMaxNew: PtrInt; const aStop: array of integer): TIntegerDynArray;
    /// the F32 embeddings of aIds[0..aCount-1] into aDest ([aCount, Hidden]),
    // as Forward takes them (for another executor, e.g. the GPU)
    // - raises EInferError for an id outside the vocabulary
    procedure Embed(aIds: PIntegerArray; aCount: PtrInt; aDest: PSingleArray);
    /// the rotary factors of aRows positions from aFirstPos into aCos and aSin
    // ([aRows, Config.RopeDims / 2] each), as Forward computes them
    procedure Rotary(aFirstPos, aRows: PtrInt; aCos, aSin: PSingleArray);
    /// the factors of the second rotary set (Config.Rope2Theta): [aRows,
    // Rope2HeadDim / 2] each - nothing without one
    procedure Rotary2(aFirstPos, aRows: PtrInt; aCos, aSin: PSingleArray);
    /// the experts of one token from its [Experts] router logits: aChosen and
    // aWeights ([ExpertsUsed] each), highest probability first - as MoeBlock
    // routes, also for a device that routes on the host
    // - aExpertScale <> nil ([Experts], Gemma 4): every weight times the scale
    // of its expert after the renorm
    // - with a RouteTape: recorded (drmRecord), or the recorded choice handed
    // out instead (drmReplay)
    procedure Route(aLogits: PSingleArray; aChosen: PIntegerArray;
      aWeights: PSingleArray; aExpertScale: PSingleArray = nil);
    /// the head dimension of the layers of the second rotary set (0: none)
    property Rope2HeadDim: PtrInt
      read fRope2HeadDim;
    /// true when every layer is of the kind aMixer and aFfn - what a device
    // checks before it takes a model
    function HasOnly(aMixer: TDecoderMixer; aFfn: TDecoderFfn): boolean;
    /// what the layers compute beyond attention, RMSNorm and a plain SwiGLU
    // - a device checks it too: [] for the Qwen families
    function Extras: TDecoderExtras;
    /// the weights of the final RMSNorm, as used
    property FinalNorm: PSingleArray
      read fNorm;
    /// the hyper-parameters
    property Config: TDecoderConfig
      read fConfig;
    /// the backend the model computes with (not owned)
    property Backend: TInferBackend
      read fBackend;
    /// keep the KV cache of a CPU context in IEEE halves (false by default):
    // half the memory and half the reading of a long context, the keys and
    // values rounded to nearest even - the attention then computes on the
    // singles the halves stand for, with the same bits on every path
    // - only where the backend announces it (Supports(ioCausalAttention,
    // idtF16): not an Exact one), else singles; TDecoderContext.KvF16 tells
    // - an empty context takes the setting at its next Forward, one holding
    // tokens keeps its format (Reset to change it)
    // - a key or value without a finite half (NaN, infinity, 65520 or more)
    // fails the Forward with EInferError rather than computing with infinity -
    // as any exception in the layers (see Forward: Length as at the start of
    // the part that failed; a sliding window may have moved on, in that layer
    // too - Restorable tells)
    // - a device has a KvF16 of its own (TQwen3Cuda, TQwen3Vulkan: true by
    // default), this one is for the CPU only
    property KvF16: boolean
      read fKvF16 write fKvF16;
    /// the type of the layer matrices: idtF32, idtQ8_0 or idtQ4_0 (for a GGUF
    // file: the type of the first attention matrix)
    property Weights: TInferDType
      read fWeights;
    /// the weights of every layer, as used - for diagnosis and tests
    property Layers: TDecoderLayerDynArray
      read fLayer;
    /// the language-model head, as used
    property Head: TInferWeight
      read fHead;
    /// the embedding matrix as stored, read row by row per token (nil: none)
    // - for diagnosis and tests
    property EmbedSource: PInferTensor
      read fEmbedSrc;
    /// the per-layer table as stored ([VocabSize, Layers * PerLayerInput]),
    // read per token - nil without per-layer inputs
    property PerLayerSource: PInferTensor
      read fPleSrc;
    /// the GGUF file of CreateFromGguf (nil after Create): its metadata holds
    // the tokenizer too
    property Gguf: TGgufFile
      read fGguf;
    /// where NewContext puts new contexts: nil (the default) computes with
    // Backend, a TDecoderDevice of this model on that device (not owned)
    // - Forward, Reuse and Greedy follow the context: one of a device is
    // computed there whatever Device is now
    property Device: TDecoderDevice
      read fDevice write SetDevice;
    /// the expert choices of Route recorded or replayed (tests); nil (the
    // default): Route only routes - not owned, one sequence at a time
    property RouteTape: TDecoderRouteTape
      read fRouteTape write fRouteTape;
  end;

  /// a decoder family, as RegisterDecoderModel takes it
  TDecoderModelClass = class of TDecoderModel;

  /// computes a TDecoderModel elsewhere - on a GPU (TQwen3Vulkan): its contexts
  // keep their keys and values there, and TDecoderModel.Forward, Reuse and
  // Greedy hand them over (a TNativeLlmClient decodes on it through
  // TDecoderModel.Device)
  TDecoderDevice = class
  protected
    fModel: TDecoderModel;
  public
    /// a new, empty context on this device (owned by the caller)
    function NewDeviceContext: TDecoderContext; virtual; abstract;
    /// TDecoderModel.Forward for a context of this device (no states)
    procedure Forward(aCtx: TDecoderContext; aIds: PIntegerArray; aCount: PtrInt;
      aLogits: PSingleArray; aAllLogits: boolean = false); virtual; abstract;
    /// TDecoderModel.ForwardEmbeds for a context of this device (no states)
    // - raises EInferError here: a device that takes embedding rows overrides it
    // - aHead: checked by the model (0 .. HeadCount - 1)
    procedure ForwardEmbeds(aCtx: TDecoderContext; aEmbeds: PSingleArray;
      aCount: PtrInt; aLogits: PSingleArray; aAllLogits: boolean = false;
      aNormed: PSingleArray = nil; aHead: PtrInt = 0); virtual;
    /// TDecoderModel.Reuse for a context of this device
    function Reuse(aCtx: TDecoderContext; aIds: PIntegerArray;
      aCount: PtrInt): PtrInt; virtual; abstract;
    /// the model it computes (not owned)
    property Model: TDecoderModel
      read fModel;
  end;


/// make a decoder family known to NewDecoderModel and NewDecoderModelFromGguf
// - call it from the initialization section of the family's unit: the list is
// not locked, so it must not change while models are opened
// - the first class registered for a model type (or an architecture) is the
// one found
procedure RegisterDecoderModel(aClass: TDecoderModelClass);

/// the registered class of a Hugging Face model_type, nil if none
function DecoderModelClass(const aModelType: RawUtf8): TDecoderModelClass;

/// the registered class of a GGUF general.architecture, nil if none
function DecoderModelClassOfArchitecture(const aArchitecture: RawUtf8): TDecoderModelClass;

/// the registered class for <aFolder>config.json, by its model_type
// - raises EInferError when the file cannot be read or no family loads it
function DecoderModelClassOfFolder(const aFolder: TFileName): TDecoderModelClass;

/// the tokens a KV cache of aCapacity grows to for aTokens (> aCapacity):
// twice aCapacity, and a quarter beyond aTokens (a prefill is followed by
// decoding, which must not copy the whole cache at its first token), at least
// aReserve (TDecoderContext.Reserve) and DECODER_MIN_CACHE, at most
// aMaxPositions - the CPU and the devices size their caches with it
function DecoderCacheRows(aCapacity, aTokens, aReserve,
  aMaxPositions: PtrInt): PtrInt;

/// load a Hugging Face folder with the family its config.json names
// - see TDecoderModel.Create
function NewDecoderModel(const aFolder: TFileName; aBackend: TInferBackend;
  aWeights: TInferDType = idtF32): TDecoderModel;

/// load a GGUF file with the family its general.architecture names
// - see TDecoderModel.CreateFromGguf
function NewDecoderModelFromGguf(const aFileName: TFileName;
  aBackend: TInferBackend): TDecoderModel;

/// x := tanh(x / aCap) * aCap over aCount values, each step rounded to single
// like the float32 reference (Gemma's final_logit_softcapping) - Forward does
// it with Config.LogitSoftcap > 0, a device on the logits it read back
procedure InferSoftcap(x: PSingleArray; aCount: PtrInt; aCap: double);


implementation


/// aValue rounded to the nearest single - a cast of a double is no conversion
// on every compiler, an assignment is
function RoundToSingle(aValue: double): single;
begin
  result := aValue;
end;


{ TDecoderContext }

constructor TDecoderContext.Create;
begin
  inherited Create;
  fCheckpointId := -1;
  fMaxCheckpoints := DECODER_CHECKPOINTS;
  fAligned := true;
end;

procedure TDecoderContext.Reset;
var
  i: PtrInt;
begin
  fLength := 0;
  fCheckpointCount := 0;
  fAligned := true;
  for i := 0 to high(fBase) do
    fBase[i] := 0;
end;

procedure TDecoderContext.Truncate(aLength: PtrInt);
begin
  if (aLength < 0) or (aLength > fLength) then
    EInferError.RaiseUtf8('%.Truncate(%) of % tokens', [self, aLength, fLength]);
  if not Restorable(aLength) then
    EInferError.RaiseUtf8('%.Truncate(%): a sliding window no longer holds ' +
      'the keys of that position, or a recurrent state cannot go back there',
      [self, aLength]);
  if aLength = 0 then
  begin
    Reset;
    exit;
  end;
  if fRecurrent and ((aLength <> fLength) or not fStateOk) then
  begin
    // back to a restore point: its states are the states of aLength tokens
    LoadStates(fCheckpoints[FindCheckpoint(aLength)].Slot);
    fStateOk := true;
    fAligned := true; // only aligned ones are kept
  end;
  fLength := aLength;
  DropCheckpoints(aLength);
end;

procedure TDecoderContext.SetMaxCheckpoints(aValue: PtrInt);
var
  i, n: PtrInt;
  keep: TDecoderCheckpoint;
begin
  if aValue < 0 then
    EInferError.RaiseUtf8('%.MaxCheckpoints = %', [self, aValue]);
  fMaxCheckpoints := aValue;
  // the oldest go, their slots stay behind the ones in use
  while fCheckpointCount > aValue do
  begin
    n := system.length(fCheckpoints);
    keep := fCheckpoints[0];
    for i := 1 to n - 1 do
      fCheckpoints[i - 1] := fCheckpoints[i];
    fCheckpoints[n - 1] := keep;
    dec(fCheckpointCount);
  end;
end;

procedure TDecoderContext.SetCheckpointId(aValue: integer);
begin
  if aValue = fCheckpointId then
    exit;
  fCheckpointId := aValue;
  fCheckpointCount := 0;
  fAligned := fLength = 0; // the rows cached were split by the old id
end;

procedure TDecoderContext.SaveCheckpoint;
var
  i, n: PtrInt;
  c: ^TDecoderCheckpoint;
  keep: TDecoderCheckpoint;
begin
  // an unaligned one would only push out one Usable takes
  if (fMaxCheckpoints <= 0) or (fLength = 0) or not fStateOk or not fAligned or
     (FindCheckpoint(fLength) >= 0) then
    exit;
  if fCheckpointCount >= fMaxCheckpoints then
  begin
    // the oldest one goes: its slot is taken again
    n := fCheckpointCount;
    keep := fCheckpoints[0];
    for i := 1 to n - 1 do
      fCheckpoints[i - 1] := fCheckpoints[i];
    fCheckpoints[n - 1] := keep;
    dec(fCheckpointCount);
  end;
  if fCheckpointCount >= system.length(fCheckpoints) then
  begin
    // a new slot: every one so far is in a record
    n := system.length(fCheckpoints);
    SetLength(fCheckpoints, n + 1);
    fCheckpoints[n].Slot := n;
  end;
  c := @fCheckpoints[fCheckpointCount];
  c^.Length := -1; // not in use until copied: an allocation may fail
  SaveStates(c^.Slot);
  c^.Length := fLength;
  inc(fCheckpointCount);
end;

procedure TDecoderContext.CheckPart(aIds: PIntegerArray; aCount: PtrInt);
var
  i: PtrInt;
begin
  // a recurrent state left undone by a failed Forward cannot go on
  if fRecurrent and (fLength > 0) and not fStateOk then
    EInferError.RaiseUtf8('%.Forward: the recurrent state is undone by an ' +
      'earlier failure - Reset it, or Truncate it to a restore point', [self]);
  // a part a fresh pass would not make: one starting elsewhere than at 0 or
  // at a CheckpointId token, or one holding such a token after its start
  if (fLength > 0) and ((aIds = nil) or (aIds^[0] <> fCheckpointId)) then
    fAligned := false;
  if aIds <> nil then
    for i := 1 to aCount - 1 do
      if aIds^[i] = fCheckpointId then
      begin
        fAligned := false;
        break;
      end;
end;

procedure TDecoderContext.SaveStates(aSlot: PtrInt);
var
  l: PtrInt;
begin
  if aSlot >= system.length(fSlotState) then
  begin
    SetLength(fSlotConv, aSlot + 1);
    SetLength(fSlotState, aSlot + 1);
  end;
  if system.length(fSlotState[aSlot]) <> system.length(fState) then
  begin
    fSlotConv[aSlot] := nil;
    fSlotState[aSlot] := nil;
    SetLength(fSlotConv[aSlot], system.length(fConv));
    SetLength(fSlotState[aSlot], system.length(fState));
  end;
  for l := 0 to high(fState) do
    if fState[l] = nil then
    begin
      fSlotConv[aSlot][l] := nil;
      fSlotState[aSlot][l] := nil;
    end
    else
    begin
      if system.length(fSlotConv[aSlot][l]) <> system.length(fConv[l]) then
      begin
        fSlotConv[aSlot][l] := nil;
        SetLength(fSlotConv[aSlot][l], system.length(fConv[l]));
      end;
      if system.length(fSlotState[aSlot][l]) <> system.length(fState[l]) then
      begin
        fSlotState[aSlot][l] := nil;
        SetLength(fSlotState[aSlot][l], system.length(fState[l]));
      end;
      MoveFast(pointer(fConv[l])^, pointer(fSlotConv[aSlot][l])^,
        system.length(fConv[l]) * SizeOf(single));
      MoveFast(pointer(fState[l])^, pointer(fSlotState[aSlot][l])^,
        system.length(fState[l]) * SizeOf(single));
    end;
end;

procedure TDecoderContext.LoadStates(aSlot: PtrInt);
var
  l: PtrInt;
begin
  for l := 0 to high(fState) do
    if fState[l] <> nil then
    begin
      MoveFast(pointer(fSlotConv[aSlot][l])^, pointer(fConv[l])^,
        system.length(fConv[l]) * SizeOf(single));
      MoveFast(pointer(fSlotState[aSlot][l])^, pointer(fState[l])^,
        system.length(fState[l]) * SizeOf(single));
    end;
end;

function TDecoderContext.FindCheckpoint(aLength: PtrInt): PtrInt;
var
  i: PtrInt;
begin
  result := -1;
  for i := 0 to fCheckpointCount - 1 do
    if fCheckpoints[i].Length = aLength then
    begin
      result := i;
      exit;
    end;
end;

procedure TDecoderContext.DropCheckpoints(aLength: PtrInt);
begin
  // the oldest first: the ones after aLength are the last ones
  while (fCheckpointCount > 0) and
        (fCheckpoints[fCheckpointCount - 1].Length > aLength) do
    dec(fCheckpointCount);
end;

function TDecoderContext.Restorable(aLength: PtrInt): boolean;
var
  i, first: PtrInt;
begin
  result := false;
  if (aLength < 0) or (aLength > fLength) then
    exit;
  result := true;
  if aLength = 0 then
    exit; // a new sequence: every window starts again
  // a recurrent state holds the whole sequence: no way back but to 0 or to
  // a restore point
  if fRecurrent and ((aLength <> fLength) or not fStateOk) and
     (FindCheckpoint(aLength) < 0) then
  begin
    result := false;
    exit;
  end;
  for i := 0 to high(fWindow) do
    if fWindow[i] > 0 then
    begin
      // the next token at aLength sees aLength - Window + 1 .. aLength
      first := aLength - fWindow[i] + 1;
      if first < 0 then
        first := 0;
      if fBase[i] > first then
      begin
        result := false;
        exit;
      end;
    end;
end;

function TDecoderContext.Usable(aIds: PIntegerArray; aCount: PtrInt): PtrInt;
var
  prefix, i: PtrInt;
begin
  prefix := Common(aIds, aCount);
  result := prefix;
  if Restorable(result) and (not fRecurrent or (result = 0) or
     ((result = fLength) and fStateOk)) then
    exit;
  // the last restore point before the end of the common prefix: aIds holds
  // the CheckpointId there too, so a fresh pass splits the rows before it
  // as they were split - not one at the end, whose token aIds may replace
  result := 0;
  for i := 0 to fCheckpointCount - 1 do
    if (fCheckpoints[i].Length < prefix) and
       (fIds[fCheckpoints[i].Length] = fCheckpointId) and
       (fCheckpoints[i].Length > result) and
       Restorable(fCheckpoints[i].Length) then
      result := fCheckpoints[i].Length;
end;

function TDecoderContext.CachedRows(aLayer: PtrInt): PtrInt;
begin
  result := 0;
  // both buffers: a failed SetLength may have grown only the keys
  if (aLayer >= 0) and (aLayer <= high(fKvW)) and (fKvW[aLayer] > 0) then
    if fKvF16 then
    begin
      if (aLayer <= high(fKeysH)) and (aLayer <= high(fValuesH)) then
        result := MinPtrInt(system.length(fKeysH[aLayer]),
          system.length(fValuesH[aLayer])) div fKvW[aLayer];
    end
    else if (aLayer <= high(fKeys)) and (aLayer <= high(fValues)) then
      result := MinPtrInt(system.length(fKeys[aLayer]),
        system.length(fValues[aLayer])) div fKvW[aLayer];
end;

function TDecoderContext.CachedBase(aLayer: PtrInt): PtrInt;
begin
  result := 0;
  if (aLayer >= 0) and (aLayer <= high(fBase)) then
    result := fBase[aLayer];
end;

procedure TDecoderContext.SetFullCache(aValue: boolean);
begin
  if aValue = fFullCache then
    exit;
  if fLength <> 0 then
    EInferError.RaiseUtf8('%.FullCache on % cached tokens', [self, fLength]);
  fFullCache := aValue;
  fLayers := 0; // the next Forward lays the rows out again
end;

procedure TDecoderContext.DeltaPrepItem(aItem: integer);
begin
  fDnModel.DeltaPrep(self, fDnLayer, fDnRows, aItem);
end;

function TDecoderContext.Common(aIds: PIntegerArray; aCount: PtrInt): PtrInt;
begin
  result := 0;
  if aCount > fLength then
    aCount := fLength;
  // a position fed an embedding row holds -1: no id matches it, not even a
  // negative one a caller might pass
  while (result < aCount) and (fIds[result] >= 0) and (fIds[result] = aIds^[result]) do
    inc(result);
end;

function TDecoderContext.GetId(aPosition: PtrInt): integer;
begin
  if (aPosition < 0) or (aPosition >= fLength) then
    EInferError.RaiseUtf8('%.Id[%] of % tokens', [self, aPosition, fLength]);
  result := fIds[aPosition];
end;


{ TDecoderDevice }

procedure TDecoderDevice.ForwardEmbeds(aCtx: TDecoderContext; aEmbeds: PSingleArray;
  aCount: PtrInt; aLogits: PSingleArray; aAllLogits: boolean; aNormed: PSingleArray;
  aHead: PtrInt);
begin
  EInferError.RaiseUtf8('%.ForwardEmbeds: embedding rows not supported', [self]);
end;


procedure InferSoftcap(x: PSingleArray; aCount: PtrInt; aCap: double);
var
  i: PtrInt;
  a, t: single;
  d: double;
begin
  for i := 0 to aCount - 1 do
  begin
    a := x^[i] / aCap;
    d := a;
    // tanh = 1 - 2 / (exp(2a) + 1); +-1 in double beyond 20
    if d > 20 then
      t := 1
    else if d < -20 then
      t := -1
    else
      t := 1 - 2 / (Exp(2 * d) + 1);
    x^[i] := t * aCap;
  end;
end;

{ TDecoderModel }

const
  /// the values WidenTensor converts per item of RunItems: small enough
  // that the tiny test models take several (and a rest), large enough that
  // claiming an item costs nothing next to it
  WIDEN_ITEM = 1 shl 12;

var
  /// the last model serial handed out (0 = none, an empty context's owner)
  DecoderModelSerial: integer;

procedure TDecoderModel.Init(aBackend: TInferBackend);
begin
  fSerial := InterlockedIncrement(DecoderModelSerial);
  if aBackend = nil then
    EInferError.RaiseUtf8('%.Create: no backend', [self]);
  fBackend := aBackend;
  if not fBackend.Supports(ioCausalAttention, idtF32) or
     not fBackend.Supports(ioRmsNorm, idtF32) or
     not fBackend.Supports(ioSwiGlu, idtF32) or
     not fBackend.Supports(ioRope, idtF32) then
    EInferError.RaiseUtf8('%: the backend lacks a decoder operation', [self]);
end;

constructor TDecoderModel.Create(const aFolder: TFileName; aBackend: TInferBackend;
  aWeights: TInferDType);
var
  i, widths: PtrInt;
begin
  inherited Create;
  Init(aBackend);
  if not (aWeights in [idtF32, idtQ8_0, idtQ4_0]) then
    EInferError.RaiseUtf8('%.Create: weights as % not supported',
      [self, INFER_DTYPE_NAME[aWeights]]);
  fWeights := aWeights;
  if not fBackend.Supports(ioLinear, aWeights) then
    EInferError.RaiseUtf8('%: the backend has no % Linear',
      [self, INFER_DTYPE_NAME[aWeights]]);
  LoadConfig(IncludeTrailingPathDelimiter(aFolder) + 'config.json');
  // the inputs of every matrix: the dense widths of all layers too
  widths := fConfig.Intermediate;
  for i := 0 to fConfig.Layers - 1 do
    widths := widths or FfnWidth(i);
  if (aWeights <> idtF32) and
     ((fConfig.Hidden and 31 <> 0) or (widths and 31 <> 0) or
      (fConfig.ExpertIntermediate and 31 <> 0) or
      (fConfig.PerLayerInput and 31 <> 0) or
      ((fConfig.Heads * fConfig.HeadDim) and 31 <> 0)) then
    EInferError.RaiseUtf8('%: % needs widths that are multiples of 32',
      [self, INFER_DTYPE_NAME[aWeights]]);
  fFile := TSafeTensorsFile.OpenFolder(aFolder);
  LoadWeights;
  LoadStackHeads;
end;

constructor TDecoderModel.CreateFromGguf(const aFileName: TFileName;
  aBackend: TInferBackend);
begin
  inherited Create;
  Init(aBackend);
  fGguf := TGgufFile.Create(aFileName);
  LoadGgufConfig;
  LoadWeights;
  // the type of the first attention matrix, or of a DeltaNet layer's (Qwen3.5)
  if fLayer[0].Q.Data <> nil then
    fWeights := fLayer[0].Q.DType
  else
    fWeights := fLayer[0].LinQkv.DType;
end;

constructor TDecoderModel.CreateStack(const aFolder: TFileName;
  aBackend: TInferBackend; const aConfigPath, aPrefix, aEmbedding,
  aHead: RawUtf8; aWeights: TInferDType);
begin
  if (aConfigPath = '') or (aPrefix = '') then
    EInferError.RaiseUtf8('%.CreateStack: a config path and a prefix are needed',
      [self]);
  fStackConfig := aConfigPath;
  fStackPrefix := aPrefix;
  fStackEmbed := aEmbedding;
  fStackHead := aHead;
  Create(aFolder, aBackend, aWeights);
end;

constructor TDecoderModel.CreateStack(const aFolder: TFileName;
  aBackend: TInferBackend; const aConfigPath, aPrefix, aEmbedding: RawUtf8;
  const aHeads: array of RawUtf8; aWeights: TInferDType);
var
  i: PtrInt;
begin
  if (aConfigPath = '') or (aPrefix = '') then
    EInferError.RaiseUtf8('%.CreateStack: a config path and a prefix are needed',
      [self]);
  for i := 0 to high(aHeads) do
    if aHeads[i] = '' then
      EInferError.RaiseUtf8('%.CreateStack: head % has no name', [self, i]);
  fStackConfig := aConfigPath;
  fStackPrefix := aPrefix;
  fStackEmbed := aEmbedding;
  if length(aHeads) > 0 then
    fStackHead := aHeads[0];
  fStackList := true;
  if length(aHeads) > 1 then
    SetLength(fStackHeads, high(aHeads));
  for i := 1 to high(aHeads) do
    fStackHeads[i - 1] := aHeads[i];
  Create(aFolder, aBackend, aWeights);
end;

procedure TDecoderModel.LoadStackHeads;
var
  i: PtrInt;
begin
  if not fStackList then
    exit;
  // a list means what it names, for every family: none is no head, and head
  // 0 the first tensor - a tied head (Gemma 4 always, tie_word_embeddings) is
  // the embedding, whatever the list says
  if fStackHead = '' then
  begin
    if fHead.Data <> nil then
      EInferError.RaiseUtf8('%: an empty list of heads, but the family gives one',
        [self]);
    exit;
  end;
  if fConfig.TiedEmbeddings then
    EInferError.RaiseUtf8('%: a list of heads needs heads of their own, not the ' +
      'tied embedding', [self]);
  if (fHead.Data = nil) or (Find('lm_head.weight') = nil) then
    EInferError.RaiseUtf8('%: the first head % is not loaded', [self, fStackHead]);
  if fStackHeads = nil then
    exit; // one head: fHead
  // every head as the first one was loaded (its type: the family's choice);
  // their tensors under 'lm_head.<i>.weight' (SourceName)
  SetLength(fHeads, length(fStackHeads) + 1);
  fHeads[0] := fHead;
  for i := 1 to high(fHeads) do
  begin
    // the name the caller gave, not the layout's
    if Find(FormatUtf8('lm_head.%.weight', [i])) = nil then
      EInferError.RaiseUtf8('%: no head % in the file', [self, fStackHeads[i - 1]]);
    fHeads[i] := Matrix(FormatUtf8('lm_head.%.weight', [i]), fConfig.VocabSize,
      fConfig.Hidden, fHead.DType);
  end;
end;

destructor TDecoderModel.Destroy;
begin
  // a GPU backend keeps copies by address: gone with the memory they mirror
  ForgetWeights(fBackend);
  fFile.Free;
  fGguf.Free;
  inherited Destroy;
end;

procedure TDecoderModel.ForgetWeights(aBackend: TInferBackend);
var
  i: PtrInt;
begin
  if aBackend = nil then
    exit;
  if fFile <> nil then
    InferForgetTensors(aBackend, fFile.Tensors);
  if fGguf <> nil then
    InferForgetTensors(aBackend, fGguf.Tensors);
  for i := 0 to high(fOwned) do
    InferForgetBytes(aBackend, pointer(fOwned[i]), length(fOwned[i]) * SizeOf(single));
  for i := 0 to high(fOwnedQ8) do
    InferForgetBytes(aBackend, pointer(fOwnedQ8[i]),
      length(fOwnedQ8[i]) * SizeOf(TInferBlockQ8_0));
  for i := 0 to high(fOwnedQ4) do
    InferForgetBytes(aBackend, pointer(fOwnedQ4[i]),
      length(fOwnedQ4[i]) * SizeOf(TInferBlockQ4_0));
  for i := 0 to high(fOwnedMx) do
    InferForgetBytes(aBackend, pointer(fOwnedMx[i]),
      length(fOwnedMx[i]) * SizeOf(TInferBlockMxfp4));
end;

function TDecoderModel.ReadConfig(const aConfigFile: TFileName;
  var aDoc: TDocVariantData): PDocVariantData;
var
  p: PUtf8Char;
  part: RawUtf8;
  sub: PDocVariantData;
begin
  if not aDoc.InitJsonFromFile(aConfigFile, JSON_FAST_FLOAT) then
    EInferError.RaiseUtf8('%: cannot read %', [self, aConfigFile]);
  result := @aDoc;
  if fStackPrefix = '' then
  begin
    if aDoc.U['model_type'] <> ModelType then
      EInferError.RaiseUtf8('%: model_type "%" is not %',
        [self, aDoc.U['model_type'], ModelType]);
    exit;
  end;
  // a stack: the object at the dotted path
  p := pointer(fStackConfig);
  while p <> nil do
  begin
    GetNextItem(p, '.', part);
    if (part = '') or not result^.GetAsObject(part, sub) then
      EInferError.RaiseUtf8('%: % has no object %', [self, aConfigFile, fStackConfig]);
    result := sub;
  end;
end;

function TDecoderModel.SourceName(const aName: RawUtf8): RawUtf8;
var
  i: PtrInt;
begin
  result := aName;
  if fStackPrefix = '' then
    exit;
  if aName = 'lm_head.weight' then
    result := fStackHead
  else if IdemPChar(pointer(aName), 'LM_HEAD.') then
  begin
    // head i of CreateStack with several heads: 'lm_head.<i>.weight'
    i := GetInteger(PUtf8Char(pointer(aName)) + 8);
    if (i >= 1) and (i <= length(fStackHeads)) and
       (aName = FormatUtf8('lm_head.%.weight', [i])) then
      result := fStackHeads[i - 1]
    else
      result := '';
  end
  else if aName = 'model.embed_tokens.weight' then
    result := fStackEmbed
  else if IdemPChar(pointer(aName), 'MODEL.') then
    result := fStackPrefix + copy(aName, 7, MaxInt)
  else
    result := ''; // a stack holds no other tensor of the layout
end;

function TDecoderModel.TensorCountOf(const aPrefix: RawUtf8): PtrInt;
var
  i: PtrInt;
  t: PInferTensor;
begin
  result := 0;
  if fFile = nil then
    exit;
  t := pointer(fFile.Tensors);
  for i := 1 to length(fFile.Tensors) do
  begin
    if (aPrefix = '') or
       ((length(t^.Name) >= length(aPrefix)) and
        CompareMem(pointer(t^.Name), pointer(aPrefix), length(aPrefix))) then
      inc(result);
    inc(t);
  end;
end;

function TDecoderModel.HasEmbedding: boolean;
begin
  result := fEmbedSrc <> nil;
end;

function TDecoderModel.HasHead: boolean;
begin
  result := fHead.Data <> nil;
end;

function TDecoderModel.HeadCount: PtrInt;
begin
  if fHeads <> nil then
    result := length(fHeads)
  else
    result := ord(fHead.Data <> nil);
end;

function TDecoderModel.HeadOf(aIndex: PtrInt): TInferWeight;
begin
  if (aIndex < 0) or (aIndex >= HeadCount) then
    EInferError.RaiseUtf8('%: no head % (% heads)', [self, aIndex, HeadCount]);
  if fHeads <> nil then
    result := fHeads[aIndex]
  else
    result := fHead;
end;

procedure TDecoderModel.CheckConfig(const aSource: TFileName);
var
  i, rot, src: PtrInt;
  moe, lin: boolean;
  sp: ^TDecoderLayerSpec;
begin
  // every dimension bounded on its own before any product: a product of
  // unbounded values could wrap around and pass
  if (fConfig.VocabSize <= 0) or (fConfig.VocabSize > 1 shl 22) or
     (fConfig.Hidden <= 0) or (fConfig.Hidden > 1 shl 16) or
     (fConfig.Layers <= 0) or (fConfig.Layers > 1024) or
     (fConfig.Heads <= 0) or (fConfig.Heads > 1 shl 12) or
     (fConfig.KvHeads <= 0) or (fConfig.KvHeads > fConfig.Heads) or
     (fConfig.Heads mod fConfig.KvHeads <> 0) or
     (fConfig.HeadDim <= 0) or (fConfig.HeadDim > 1024) or odd(fConfig.HeadDim) or
     (fConfig.Heads * fConfig.HeadDim > 1 shl 16) or
     (fConfig.Intermediate <= 0) or (fConfig.Intermediate > 1 shl 18) or
     (fConfig.MaxPositions <= 0) or (fConfig.MaxPositions > 1 shl 24) or
     not (fConfig.RmsEps > 0) or (fConfig.RmsEps > 1) or
     not (fConfig.RopeTheta > 1) or (fConfig.RopeTheta > 1e12) then
    EInferError.RaiseUtf8('%: % has an invalid or unsupported shape', [self, aSource]);
  // the kind of every layer: zero-filled is attention and a dense block
  if fConfig.Spec = nil then
    SetLength(fConfig.Spec, fConfig.Layers)
  else if length(fConfig.Spec) <> fConfig.Layers then
    EInferError.RaiseUtf8('%: % layer kinds for % layers',
      [self, length(fConfig.Spec), fConfig.Layers]);
  // the heads of every layer: those of the config unless given, bounded as
  // they are; the Rope2 layers share one head dimension
  fMaxQw := 0;
  fMaxKvw := 0;
  fMaxHeadDim := 0;
  fRope2HeadDim := 0;
  for i := 0 to high(fConfig.Spec) do
  begin
    sp := @fConfig.Spec[i];
    if sp^.HeadDim = 0 then
      sp^.HeadDim := fConfig.HeadDim;
    if sp^.KvHeads = 0 then
      sp^.KvHeads := fConfig.KvHeads;
    if (sp^.HeadDim < 0) or (sp^.HeadDim > 1024) or odd(sp^.HeadDim) or
       (sp^.KvHeads < 0) or (sp^.KvHeads > fConfig.Heads) or
       (fConfig.Heads mod sp^.KvHeads <> 0) or
       (fConfig.Heads * sp^.HeadDim > 1 shl 16) then
      EInferError.RaiseUtf8('%: % has heads of % x % (% KV heads) in layer %',
        [self, aSource, fConfig.Heads, sp^.HeadDim, sp^.KvHeads, i]);
    // the first rotary set is sized for HeadDim of the config
    if not sp^.Rope2 and not sp^.NoRope and (sp^.HeadDim <> fConfig.HeadDim) then
      EInferError.RaiseUtf8('%: % has heads of % with the rotary set of %',
        [self, aSource, sp^.HeadDim, fConfig.HeadDim]);
    if sp^.Mixer = dmDeltaNet then
    begin
      // no heads of attention: only the settings of a DeltaNet
      if sp^.NoRope or sp^.Rope2 or sp^.KIsV or sp^.OutputGate then
        EInferError.RaiseUtf8('%: % has attention settings in the DeltaNet layer %',
          [self, aSource, i]);
      continue;
    end;
    if sp^.Rope2 then
      if fRope2HeadDim = 0 then
        fRope2HeadDim := sp^.HeadDim
      else if fRope2HeadDim <> sp^.HeadDim then
        EInferError.RaiseUtf8('%: % has layers of the second rotary set with ' +
          'heads of % and %', [self, aSource, fRope2HeadDim, sp^.HeadDim]);
    fMaxQw := MaxPtrInt(fMaxQw, fConfig.Heads * sp^.HeadDim);
    fMaxKvw := MaxPtrInt(fMaxKvw, sp^.KvHeads * sp^.HeadDim);
    fMaxHeadDim := MaxPtrInt(fMaxHeadDim, sp^.HeadDim);
  end;
  // a layer on the cache of another one: an earlier attention layer with a
  // cache of its own whose rows it reads as they are - the same window,
  // heads and rotary positions (its own Q, sinks and output)
  for i := 0 to high(fConfig.Spec) do
  begin
    sp := @fConfig.Spec[i];
    if sp^.KvShare = 0 then
      continue;
    src := sp^.KvShare - 1;
    if (src < 0) or (src >= i) or (sp^.Mixer <> dmAttention) or
       (fConfig.Spec[src].Mixer <> dmAttention) or
       (fConfig.Spec[src].KvShare <> 0) then
      EInferError.RaiseUtf8('%: % has layer % on the cache of layer %',
        [self, aSource, i, sp^.KvShare - 1]);
    if (fConfig.Spec[src].Window <> sp^.Window) or
       (fConfig.Spec[src].HeadDim <> sp^.HeadDim) or
       (fConfig.Spec[src].KvHeads <> sp^.KvHeads) or
       (fConfig.Spec[src].Rope2 <> sp^.Rope2) or
       (fConfig.Spec[src].NoRope <> sp^.NoRope) or sp^.KIsV then
      EInferError.RaiseUtf8('%: % has layer % on the cache of layer % of ' +
        'another window, heads or rotary set', [self, aSource, i, src]);
  end;
  // the width of every dense block
  fMaxFfn := fConfig.Intermediate;
  for i := 0 to high(fConfig.Spec) do
  begin
    if (fConfig.Spec[i].FfnWidth < 0) or (fConfig.Spec[i].FfnWidth > 1 shl 18) then
      EInferError.RaiseUtf8('%: % has a feed-forward of % in layer %',
        [self, aSource, fConfig.Spec[i].FfnWidth, i]);
    fMaxFfn := MaxPtrInt(fMaxFfn, FfnWidth(i));
  end;
  // the layers at the end that store no keys (CheckConfig proved each one
  // an attention layer on an earlier cache of its own window and rotary set)
  fSharedTail := fConfig.Layers;
  while (fSharedTail > 0) and (fConfig.Spec[fSharedTail - 1].KvShare <> 0) do
    dec(fSharedTail);
  // the per-layer inputs: P values per layer and token
  if (fConfig.PerLayerInput < 0) or (fConfig.PerLayerInput > 4096) or
     (fConfig.PerLayerInput * fConfig.Layers > 1 shl 18) then
    EInferError.RaiseUtf8('%: % has per-layer inputs of %',
      [self, aSource, fConfig.PerLayerInput]);
  // the shapes of the DeltaNet layers, bounded on their own
  lin := false;
  for i := 0 to high(fConfig.Spec) do
    if fConfig.Spec[i].Mixer = dmDeltaNet then
      lin := true;
  if lin then
  begin
    if (fConfig.LinKeyHeads <= 0) or (fConfig.LinKeyHeads > 1 shl 10) or
       (fConfig.LinValueHeads <= 0) or (fConfig.LinValueHeads > 1 shl 10) or
       (fConfig.LinValueHeads mod fConfig.LinKeyHeads <> 0) or
       (fConfig.LinKeyDim <= 0) or (fConfig.LinKeyDim > 1024) or
       (fConfig.LinValueDim <= 0) or (fConfig.LinValueDim > 1024) or
       (fConfig.LinConv <= 0) or (fConfig.LinConv > 64) then
      EInferError.RaiseUtf8('%: % has DeltaNet heads of % x % (keys) and % x % ' +
        '(values) with a convolution of %', [self, aSource, fConfig.LinKeyHeads,
        fConfig.LinKeyDim, fConfig.LinValueHeads, fConfig.LinValueDim,
        fConfig.LinConv]);
  end
  else if (fConfig.LinKeyHeads <> 0) or (fConfig.LinValueHeads <> 0) or
          (fConfig.LinKeyDim <> 0) or (fConfig.LinValueDim <> 0) or
          (fConfig.LinConv <> 0) then
    EInferError.RaiseUtf8('%: % has DeltaNet shapes but no layer uses them',
      [self, aSource]);
  // the rotating part of the first set: the whole head unless given
  if fConfig.RopeDims = 0 then
    fConfig.RopeDims := fConfig.HeadDim;
  if (fConfig.RopeDims < 0) or (fConfig.RopeDims > fConfig.HeadDim) or
     odd(fConfig.RopeDims) then
    EInferError.RaiseUtf8('%: % rotates % values of a head of %',
      [self, aSource, fConfig.RopeDims, fConfig.HeadDim]);
  if not (fConfig.AttentionScale >= 0) or (fConfig.AttentionScale > 1e3) or
     not (fConfig.EmbedScale >= 0) or (fConfig.EmbedScale > 1e6) or
     not (fConfig.LogitSoftcap >= 0) or (fConfig.LogitSoftcap > 1e6) then
    EInferError.RaiseUtf8('%: % has an attention scale of %, an embedding ' +
      'scale of % or a logit softcap of %', [self, aSource, fConfig.AttentionScale,
      fConfig.EmbedScale, fConfig.LogitSoftcap]);
  if (fRope2HeadDim > 0) and
     (not (fConfig.Rope2Theta > 1) or (fConfig.Rope2Theta > 1e12) or
      not (fConfig.Rope2Partial > 0) or (fConfig.Rope2Partial > 1)) then
    EInferError.RaiseUtf8('%: % has a second rotary set of theta % and share %',
      [self, aSource, fConfig.Rope2Theta, fConfig.Rope2Partial]);
  // experts only with a dfMoe or dfDenseMoe layer, and then bounded
  moe := false;
  for i := 0 to high(fConfig.Spec) do
    if fConfig.Spec[i].Ffn in [dfMoe, dfDenseMoe] then
      moe := true;
  if moe then
  begin
    if (fConfig.Experts <= 0) or (fConfig.Experts > 1 shl 12) or
       (fConfig.ExpertsUsed <= 0) or (fConfig.ExpertsUsed > fConfig.Experts) or
       (fConfig.ExpertIntermediate <= 0) or (fConfig.ExpertIntermediate > 1 shl 18) then
      EInferError.RaiseUtf8('%: % has invalid experts (% of %, width %)', [self,
        aSource, fConfig.ExpertsUsed, fConfig.Experts, fConfig.ExpertIntermediate]);
  end
  else if (fConfig.Experts <> 0) or (fConfig.ExpertsUsed <> 0) or
          (fConfig.ExpertIntermediate <> 0) then
    EInferError.RaiseUtf8('%: % has experts but no layer uses them', [self, aSource]);
  for i := 0 to high(fConfig.Spec) do
    if (fConfig.Spec[i].Window < 0) or (fConfig.Spec[i].Window > 1 shl 24) or
       ((fConfig.Spec[i].Window <> 0) and (fConfig.Spec[i].Mixer <> dmAttention)) then
      EInferError.RaiseUtf8('%: % has a window of % in layer %',
        [self, aSource, fConfig.Spec[i].Window, i]);
  if (fConfig.SwiGluLimit < 0) or (fConfig.SwiGluLimit > 1e6) or
     ((fConfig.SwiGluLimit > 0) and
      (not (fConfig.SwiGluAlpha > 0) or (fConfig.SwiGluAlpha > 1e6))) then
    EInferError.RaiseUtf8('%: % has a SwiGLU limit of % (alpha %)',
      [self, aSource, fConfig.SwiGluLimit, fConfig.SwiGluAlpha]);
  if (fConfig.RopeFactor <> 0) and
     (not (fConfig.RopeFactor >= 1) or (fConfig.RopeFactor > 1e4) or
      (fConfig.RopeOriginal <= 0) or (fConfig.RopeOriginal > 1 shl 24) or
      not (fConfig.RopeBetaFast > 0) or (fConfig.RopeBetaFast > 1e6) or
      not (fConfig.RopeBetaSlow > 0) or (fConfig.RopeBetaSlow > 1e6) or
      not (fConfig.RopeAttention >= 0) or (fConfig.RopeAttention > 1e3)) then
    EInferError.RaiseUtf8('%: % has invalid YaRN settings (factor %)',
      [self, aSource, fConfig.RopeFactor]);
  // inverse rotary frequencies as the reference forms them in float32:
  // 1 / theta ^ (2i / d), each step rounded to single - d the rotating part
  SetLength(fInvFreq, fConfig.RopeDims shr 1);
  for i := 0 to high(fInvFreq) do
    fInvFreq[i] := 1 / RoundToSingle(Exp(Ln(fConfig.RopeTheta) *
      RoundToSingle((2 * i) / fConfig.RopeDims)));
  fRopeScale := 1;
  if fConfig.RopeFactor <> 0 then
    YarnFrequencies;
  // the second set as _compute_proportional_rope_parameters: the exponents
  // over the whole head dimension, int(share * dim // 2) pairs rotate, the
  // others get the frequency 0 (cos 1, sin 0: unchanged)
  fInvFreq2 := nil;
  if fRope2HeadDim > 0 then
  begin
    SetLength(fInvFreq2, fRope2HeadDim shr 1);
    rot := Trunc(fConfig.Rope2Partial * fRope2HeadDim) shr 1;
    if rot > length(fInvFreq2) then
      rot := length(fInvFreq2);
    for i := 0 to rot - 1 do
      fInvFreq2[i] := 1 / RoundToSingle(Exp(Ln(fConfig.Rope2Theta) *
        RoundToSingle((2 * i) / fRope2HeadDim)));
  end;
  SetLength(fOnes, MaxPtrInt(fMaxHeadDim, fConfig.Hidden));
  for i := 0 to high(fOnes) do
    fOnes[i] := 1;
end;

procedure TDecoderModel.YarnFrequencies;
var
  i, d: PtrInt;
  lo, hi, span, pi2: double;
  loS, spanS, ramp, keep, pos, inter, extra, f: single;

  // the dimension that turns aRotations times over the original context
  function CorrectionDim(aRotations: double): double;
  begin
    result := (d * Ln(fConfig.RopeOriginal / (aRotations * pi2))) /
      (2 * Ln(fConfig.RopeTheta));
  end;

begin
  // as _compute_yarn_parameters of transformers: the frequencies below the
  // correction range keep their value (extrapolation), those above it are
  // divided by the factor (interpolation), a linear ramp between - every
  // tensor step in float32, the bounds in double as Python computes them
  d := fConfig.RopeDims;
  pi2 := 2 * PI;
  lo := CorrectionDim(fConfig.RopeBetaFast);
  hi := CorrectionDim(fConfig.RopeBetaSlow);
  if fConfig.RopeTruncate then
  begin
    // math.floor / math.ceil
    if Trunc(lo) > lo then
      lo := Trunc(lo) - 1
    else
      lo := Trunc(lo);
    if Trunc(hi) < hi then
      hi := Trunc(hi) + 1
    else
      hi := Trunc(hi);
  end;
  if lo < 0 then
    lo := 0;
  if hi > d - 1 then
    hi := d - 1;
  if lo = hi then
    hi := hi + 0.001; // no singularity
  span := hi - lo;
  loS := lo;
  spanS := span;
  f := fConfig.RopeFactor;
  for i := 0 to high(fInvFreq) do
  begin
    // the extrapolation 1 / pos is the plain frequency, the interpolation
    // 1 / (factor * pos)
    pos := Exp(Ln(fConfig.RopeTheta) * RoundToSingle((2 * i) / d));
    pos := f * pos;
    inter := 1 / pos;
    extra := fInvFreq[i];
    ramp := i - loS;
    ramp := ramp / spanS;
    if ramp < 0 then
      ramp := 0
    else if ramp > 1 then
      ramp := 1;
    keep := 1 - ramp; // the share of the extrapolation
    ramp := 1 - keep;
    inter := inter * ramp;
    extra := extra * keep;
    fInvFreq[i] := inter + extra;
  end;
  if fConfig.RopeAttention > 0 then
    fRopeScale := fConfig.RopeAttention
  else if f <= 1 then
    fRopeScale := 1
  else
    fRopeScale := 0.1 * Ln(f) + 1;
end;

function TDecoderModel.HasOnly(aMixer: TDecoderMixer; aFfn: TDecoderFfn): boolean;
var
  i: PtrInt;
begin
  result := false;
  for i := 0 to high(fConfig.Spec) do
    if (fConfig.Spec[i].Mixer <> aMixer) or (fConfig.Spec[i].Ffn <> aFfn) then
      exit;
  result := true;
end;

function TDecoderModel.Extras: TDecoderExtras;
var
  i: PtrInt;
begin
  result := [];
  if fConfig.SwiGluLimit > 0 then
    include(result, dxSwiGluLimit);
  for i := 0 to high(fLayer) do
  begin
    if fLayer[i].Sinks <> nil then
      include(result, dxSinks);
    if fLayer[i].OBias <> nil then
      include(result, dxOutputBias);
    if fLayer[i].RouterBias <> nil then
      include(result, dxRouterBias);
    if (fLayer[i].ExpertGateBias <> nil) or (fLayer[i].ExpertUpBias <> nil) or
       (fLayer[i].ExpertDownBias <> nil) then
      include(result, dxExpertBias);
    if fLayer[i].Scalar <> nil then
      include(result, dxLayerScalar);
  end;
  for i := 0 to high(fConfig.Spec) do
  begin
    if (fConfig.Spec[i].HeadDim <> fConfig.HeadDim) or
       (fConfig.Spec[i].KvHeads <> fConfig.KvHeads) then
      include(result, dxLayerShapes);
    if fConfig.Spec[i].KIsV then
      include(result, dxSharedKv);
    if fConfig.Spec[i].Rope2 then
      include(result, dxSecondRope);
    if fConfig.Spec[i].Ffn = dfDenseMoe then
      include(result, dxDenseMoe);
    if fConfig.Spec[i].OutputGate then
      include(result, dxOutputGate);
    if fConfig.Spec[i].KvShare <> 0 then
      include(result, dxKvShare);
    if fConfig.Spec[i].FfnWidth <> 0 then
      include(result, dxFfnWidth);
  end;
  if fConfig.PerLayerInput > 0 then
    include(result, dxPerLayerInput);
  if fConfig.RopeDims <> fConfig.HeadDim then
    include(result, dxPartialRope);
  if fConfig.AttentionScale > 0 then
    include(result, dxAttentionScale);
  if fConfig.Activation = daGeluTanh then
    include(result, dxGeluTanh);
  if fConfig.SandwichNorm then
    include(result, dxSandwichNorm);
  if fConfig.ValueNorm then
    include(result, dxValueNorm);
  if fConfig.EmbedScale > 0 then
    include(result, dxEmbedScale);
  if fConfig.LogitSoftcap > 0 then
    include(result, dxLogitSoftcap);
end;

function TDecoderModel.Find(const aName: RawUtf8): PInferTensor;
begin
  if fGguf <> nil then
  begin
    result := nil;
    if GgufName(aName) <> '' then
      result := fGguf.FindTensor(GgufName(aName));
  end
  else if fStackPrefix <> '' then
  begin
    result := nil;
    if SourceName(aName) <> '' then
      result := fFile.Find(SourceName(aName));
  end
  else
    result := fFile.Find(aName);
end;

function TDecoderModel.TensorCount: PtrInt;
begin
  if fGguf <> nil then
    result := length(fGguf.Tensors)
  else
    result := length(fFile.Tensors);
end;

function TDecoderModel.Checked(const aName: RawUtf8;
  const aDims: array of Int64; aBlocks: boolean): PInferTensor;
var
  i: PtrInt;
  ok: boolean;
  want: TInt64DynArray;
  t: PInferTensor;
begin
  t := Find(aName);
  if t = nil then
  begin
    if (fGguf = nil) and (SourceName(aName) <> '') then
      fFile.Tensor(SourceName(aName)); // raises with the file's message
    if fGguf = nil then
      EInferError.RaiseUtf8('%: no tensor % in the stack %', [self, aName, fStackPrefix]);
    EInferError.RaiseUtf8('%: no tensor % (%) in %',
      [self, GgufName(aName), aName, fGguf.FileName]);
  end;
  ok := length(t^.Shape) = length(aDims);
  if ok then
    for i := 0 to high(aDims) do
      if t^.Shape[i] <> aDims[i] then
        ok := false;
  if not ok then
  begin
    SetLength(want, length(aDims));
    for i := 0 to high(aDims) do
      want[i] := aDims[i];
    EInferError.RaiseUtf8('%: % is shaped %, expected %',
      [self, aName, InferShapeText(t^.Shape), InferShapeText(want)]);
  end;
  // F32 and BF16 from safetensors; a GGUF file adds F16, and the block types
  // for a matrix (aBlocks)
  if not ((t^.DType in [idtF32, idtBF16]) or
          ((fGguf <> nil) and ((t^.DType = idtF16) or
           (aBlocks and (t^.DType in INFER_BLOCK_DTYPES))))) then
    EInferError.RaiseUtf8('%: % is %, not supported here',
      [self, aName, INFER_DTYPE_NAME[t^.DType]]);
  result := t;
end;

function TDecoderModel.Weight(const aName: RawUtf8;
  const aDims: array of Int64): PSingleArray;
var
  t: PInferTensor;
begin
  t := Checked(aName, aDims);
  if t^.DType = idtF32 then
    result := t^.Data
  else
    result := WidenTensor(t, aName);
end;

function TDecoderModel.WidenTensor(t: PInferTensor;
  const aName: RawUtf8): PSingleArray;
var
  n: PtrInt;
begin
  // BF16 is the upper half of an F32, F16 a subset of it: widening is exact
  if t^.Count > High(PtrInt) div 4 then
    EInferError.RaiseUtf8('%: % too large', [self, aName]);
  n := length(fOwned);
  SetLength(fOwned, n + 1);
  SetLength(fOwned[n], t^.Count);
  result := pointer(fOwned[n]);
  // in pieces of WIDEN_ITEM values on the backend's threads
  fCvSrc := t^.Data;
  fCvSrcType := t^.DType;
  fCvCount := t^.Count;
  fCvDest := result;
  fBackend.RunItems(WidenItem, (t^.Count + WIDEN_ITEM - 1) div WIDEN_ITEM);
end;

procedure TDecoderModel.WidenItem(aItem: integer);
var
  first, n: PtrInt;
begin
  first := PtrInt(aItem) * WIDEN_ITEM;
  n := fCvCount - first;
  if n > WIDEN_ITEM then
    n := WIDEN_ITEM;
  // the types widened here (BF16, F16) hold one value per element
  InferRowToF32(@PByteArray(fCvSrc)^[first * INFER_DTYPE_SIZE[fCvSrcType]],
    fCvSrcType, 0, n, @fCvDest^[first]);
end;

function TDecoderModel.Own(var aValues: TSingleDynArray): PSingleArray;
var
  n: PtrInt;
begin
  n := length(fOwned);
  SetLength(fOwned, n + 1);
  fOwned[n] := aValues; // a reference: the values are not copied
  aValues := nil;
  result := pointer(fOwned[n]);
end;

function TDecoderModel.OwnMxfp4(aBlocks: PtrInt): PInferBlockMxfp4Array;
var
  n: PtrInt;
begin
  n := length(fOwnedMx);
  SetLength(fOwnedMx, n + 1);
  SetLength(fOwnedMx[n], aBlocks);
  result := pointer(fOwnedMx[n]);
end;

function TDecoderModel.MatrixOf(var aSrc: TSingleDynArray; aRows, aCols: Int64;
  aType: TInferDType; const aName: RawUtf8): TInferWeight;
var
  n: PtrInt;
begin
  if Int64(length(aSrc)) <> aRows * aCols then
    EInferError.RaiseUtf8('%: % has % values for [%,%]',
      [self, aName, length(aSrc), aRows, aCols]);
  case aType of
    idtF32:
      result := InferWeight(Own(aSrc), idtF32);
    idtQ8_0:
      begin
        n := length(fOwnedQ8);
        SetLength(fOwnedQ8, n + 1);
        SetLength(fOwnedQ8[n], aRows * (aCols shr 5));
        ConvertRows(pointer(aSrc), idtF32, aRows, aCols, aType, n, aName);
        result := InferWeight(pointer(fOwnedQ8[n]), idtQ8_0);
      end;
    idtQ4_0:
      begin
        n := length(fOwnedQ4);
        SetLength(fOwnedQ4, n + 1);
        SetLength(fOwnedQ4[n], aRows * (aCols shr 5));
        ConvertRows(pointer(aSrc), idtF32, aRows, aCols, aType, n, aName);
        result := InferWeight(pointer(fOwnedQ4[n]), idtQ4_0);
      end;
  else
    EInferError.RaiseUtf8('%: % as % not supported', [self, aName,
      INFER_DTYPE_NAME[aType]]);
  end;
end;

procedure TDecoderModel.QuantizeRow(aSrc: pointer; aSrcType: TInferDType;
  aCols: PtrInt; aType: TInferDType; aOwned, aRow: PtrInt; const aName: RawUtf8);
var
  nb, b, c, blk: PtrInt;
  d: word;
  x: array[0..31] of single; // one block: no heap on the threads
begin
  nb := aCols shr 5;
  for b := 0 to nb - 1 do
  begin
    // Q8_0 and Q4_0 quantize every block of 32 on its own
    blk := aRow * nb + b;
    InferRowToF32(aSrc, aSrcType, blk, 32, @x);
    // a NaN or an infinity has no quantized form: refused, by its bits (no FPU)
    for c := 0 to 31 do
      if PCardinal(@x[c])^ and $7f800000 = $7f800000 then
        EInferError.RaiseUtf8('%: % has a NaN or infinite weight at row % column %',
          [self, aName, aRow, b * 32 + c]);
    if aType = idtQ8_0 then
    begin
      InferQuantizeRowQ8_0Ref(@x, 32, @fOwnedQ8[aOwned][blk]);
      d := fOwnedQ8[aOwned][blk].d;
    end
    else
    begin
      InferQuantizeRowQ4_0(@x, 32, @fOwnedQ4[aOwned][blk]);
      d := fOwnedQ4[aOwned][blk].d;
    end;
    // a finite weight beyond the range still gets the FP16 scale +Inf (ggml
    // writes it too): every product with it would be Inf or NaN
    if d and $7fff >= $7c00 then
      EInferError.RaiseUtf8('%: % has a weight beyond the % range in row %',
        [self, aName, INFER_DTYPE_NAME[aType], aRow]);
  end;
end;

procedure TDecoderModel.ConvertRows(aSrc: pointer; aSrcType: TInferDType;
  aRows, aCols: PtrInt; aType: TInferDType; aOwned: PtrInt; const aName: RawUtf8);
begin
  fCvSrc := aSrc;
  fCvSrcType := aSrcType;
  fCvCols := aCols;
  fCvType := aType;
  fCvOwned := aOwned;
  fCvName := aName;
  try
    fBackend.RunItems(ConvertItem, aRows);
  finally
    fCvName := '';
  end;
end;

procedure TDecoderModel.ConvertItem(aItem: integer);
begin
  QuantizeRow(fCvSrc, fCvSrcType, fCvCols, fCvType, fCvOwned, aItem, fCvName);
end;

/// raise unless every MXFP4 block of t has an exponent the CPU computes
// exactly (INFER_MXFP4_EXACT_MIN..MAX) or only zeros as values
procedure CheckMxfp4Scales(t: PInferTensor; const aName: RawUtf8; aModel: TObject);
var
  b, j: PtrInt;
  m: PInferBlockMxfp4;
begin
  m := t^.Data;
  for b := 0 to t^.Count div 32 - 1 do
  begin
    if (m^.e < INFER_MXFP4_EXACT_MIN) or (m^.e > INFER_MXFP4_EXACT_MAX) then
      // +0 and -0 are the nibbles 0 and 8
      for j := 0 to 15 do
        if m^.qs[j] and $77 <> 0 then
          EInferError.RaiseUtf8('%: % has the MXFP4 exponent % in block %, ' +
            'beyond the range computed exactly', [aModel, aName, m^.e, b]);
    inc(m);
  end;
end;

/// raise unless every FP16 scale of aBlocks blocks of aType at aData is
// finite (not MXFP4) - aFirst: the index of the first one, for the message
procedure CheckScaleBlocks(aData: pointer; aType: TInferDType;
  aBlocks, aFirst: PtrInt; const aName: RawUtf8; aModel: TObject);
var
  b, size, first, second: PtrInt;
  p: PByteArray;
begin
  size := INFER_DTYPE_SIZE[aType];
  // where the half-float scales sit: d first (Q8_0, Q4_0, Q5_0), d and dmin first
  // (Q4_K), d and m first (Q5_1), d last (Q6_K)
  first := 0;
  second := -1;
  case aType of
    idtQ4_K, idtQ5_1:
      second := 2;
    idtQ6_K:
      first := SizeOf(TInferBlockQ6_K) - 2;
  end;
  p := aData;
  for b := 0 to aBlocks - 1 do
  begin
    if (PWord(@p^[first])^ and $7fff >= $7c00) or
       ((second >= 0) and (PWord(@p^[second])^ and $7fff >= $7c00)) then
      EInferError.RaiseUtf8('%: % has a scale that is no finite number in block %',
        [aModel, aName, aFirst + b]);
    p := @p^[size];
  end;
end;

/// raise unless every FP16 scale of the blocks of t is finite
procedure CheckScales(t: PInferTensor; const aName: RawUtf8; aModel: TObject);
begin
  if t^.DType = idtMXFP4 then
    CheckMxfp4Scales(t, aName, aModel)
  else
    CheckScaleBlocks(t^.Data, t^.DType, t^.Count div INFER_DTYPE_BLOCK[t^.DType],
      0, aName, aModel);
end;

procedure TDecoderModel.CheckBlockScales(aTensor: PInferTensor;
  const aName: RawUtf8);
begin
  CheckScales(aTensor, aName, self);
end;

function TDecoderModel.GgufExperts(const aGgufName: RawUtf8;
  aExperts, aRows, aCols: Int64): TInferWeightDynArray;
var
  t: PInferTensor;
  e: PtrInt;
  size: Int64;
  p: PByteArray;
begin
  t := fGguf.FindTensor(aGgufName);
  if t = nil then
    EInferError.RaiseUtf8('%: no tensor % in %', [self, aGgufName, fGguf.FileName]);
  if not InferShapeIs(t^, [aExperts, aRows, aCols]) then
    EInferError.RaiseUtf8('%: % is shaped %, expected [%,%,%]',
      [self, aGgufName, InferShapeText(t^.Shape), aExperts, aRows, aCols]);
  if not (t^.DType in INFER_BLOCK_DTYPES) then
    EInferError.RaiseUtf8('%: % is %, not supported for experts here',
      [self, aGgufName, INFER_DTYPE_NAME[t^.DType]]);
  if not fBackend.Supports(ioLinear, t^.DType) then
    EInferError.RaiseUtf8('%: the backend has no % Linear for %',
      [self, INFER_DTYPE_NAME[t^.DType], aGgufName]);
  CheckScales(t, aGgufName, self);
  // one expert: aRows rows of whole blocks, right after the one before
  p := t^.Data;
  size := (aRows * aCols div INFER_DTYPE_BLOCK[t^.DType]) * INFER_DTYPE_SIZE[t^.DType];
  SetLength(result, aExperts);
  for e := 0 to aExperts - 1 do
    result[e] := InferWeight(@p^[e * size], t^.DType);
end;

function TDecoderModel.Matrix(const aName: RawUtf8; aRows, aCols: Int64;
  aType: TInferDType): TInferWeight;
var
  t: PInferTensor;
begin
  if fGguf <> nil then
  begin
    // a GGUF file decides: blocks in place, F32 in place, F16 / BF16 widened
    t := Checked(aName, [aRows, aCols], true);
    case t^.DType of
      idtQ8_0, idtQ4_0, idtQ5_0, idtQ4_K, idtQ6_K, idtMXFP4, idtQ5_1:
        begin
          CheckScales(t, aName, self);
          result := InferWeight(t^.Data, t^.DType);
        end;
    else
      result := InferWeight(Weight(aName, [aRows, aCols]), idtF32);
    end;
    if not fBackend.Supports(ioLinear, result.DType) then
      EInferError.RaiseUtf8('%: the backend has no % Linear for %',
        [self, INFER_DTYPE_NAME[result.DType], aName]);
    exit;
  end;
  if aType = idtF32 then
  begin
    result := InferWeight(Weight(aName, [aRows, aCols]), idtF32);
    exit;
  end;
  // Q8_0 or Q4_0: block by block through single precision, as ggml quantizes
  t := Checked(aName, [aRows, aCols]);
  result := QuantizedRows(t^.Data, t^.DType, aRows, aCols, aType, aName);
end;

function TDecoderModel.QuantizedRows(aSrc: pointer; aSrcType: TInferDType;
  aRows, aCols: Int64; aType: TInferDType; const aName: RawUtf8): TInferWeight;
var
  nb, n: PtrInt;
begin
  if (aCols and 31 <> 0) or not (aType in [idtQ8_0, idtQ4_0]) then
    EInferError.RaiseUtf8('%: % as % of % columns', [self, aName,
      INFER_DTYPE_NAME[aType], aCols]);
  nb := aCols shr 5;
  if aType = idtQ8_0 then
  begin
    n := length(fOwnedQ8);
    SetLength(fOwnedQ8, n + 1);
    SetLength(fOwnedQ8[n], aRows * nb);
    result := InferWeight(pointer(fOwnedQ8[n]), idtQ8_0);
  end
  else
  begin
    n := length(fOwnedQ4);
    SetLength(fOwnedQ4, n + 1);
    SetLength(fOwnedQ4[n], aRows * nb);
    result := InferWeight(pointer(fOwnedQ4[n]), idtQ4_0);
  end;
  ConvertRows(aSrc, aSrcType, aRows, aCols, aType, n, aName);
end;

function TDecoderModel.NewContext: TDecoderContext;
begin
  if fDevice <> nil then
    result := fDevice.NewDeviceContext
  else
    result := TDecoderContext.Create;
end;

procedure TDecoderModel.SetDevice(aDevice: TDecoderDevice);
begin
  if (aDevice <> nil) and (aDevice.fModel <> self) then
    EInferError.RaiseUtf8('%.Device: % computes another model', [self, aDevice]);
  fDevice := aDevice;
end;

procedure Need(var aBuffer: TSingleDynArray; aCount: PtrInt); overload;
begin
  if length(aBuffer) < aCount then
    SetLength(aBuffer, aCount);
end;

/// the width of the cache rows of layer aLayer: 0 for a layer without keys
// of its own (dmDeltaNet, or on the cache of another layer)
function KvWidth(const aConfig: TDecoderConfig; aLayer: PtrInt): PtrInt;
begin
  if (aConfig.Spec[aLayer].Mixer = dmDeltaNet) or
     (aConfig.Spec[aLayer].KvShare <> 0) then
    result := 0
  else
    result := aConfig.Spec[aLayer].KvHeads * aConfig.Spec[aLayer].HeadDim;
end;

function SameWidths(aCtx: TDecoderContext; const aConfig: TDecoderConfig): boolean;
var
  i: PtrInt;
begin
  result := false;
  if length(aCtx.fKvW) <> aConfig.Layers then
    exit;
  for i := 0 to aConfig.Layers - 1 do
    if aCtx.fKvW[i] <> KvWidth(aConfig, i) then
      exit;
  result := true;
end;

procedure TDecoderModel.Grow(aCtx: TDecoderContext; aTokens, aNew: PtrInt);
var
  i, cap, elem: PtrInt;
  f16: boolean;
begin
  // the cache belongs to one model: a context holding another model's
  // sequence is refused (same shape or not), an empty one is taken over
  if aCtx.fOwner <> fSerial then
  begin
    if aCtx.fLength <> 0 then
      EInferError.RaiseUtf8('%.Forward: context holds a sequence of another model',
        [self]);
    aCtx.fOwner := fSerial;
  end;
  // the format of the cache: an empty context takes KvF16 where the backend
  // computes on halves, one holding tokens keeps its own
  f16 := fKvF16 and fBackend.Supports(ioCausalAttention, idtF16);
  if not SameWidths(aCtx, fConfig) or (aCtx.fLayers <> fConfig.Layers) or
     (length(aCtx.fWindow) <> fConfig.Layers) or
     ((aCtx.fLength = 0) and (aCtx.fKvF16 <> f16)) then
  begin
    // the shape is only taken once its arrays are there: a failed SetLength
    // leaves a context that tries again (fKvW is taken last)
    aCtx.fCapacity := 0;
    aCtx.fKvW := nil;
    aCtx.fKeys := nil; // a sliding window layer may become a full one
    aCtx.fValues := nil;
    aCtx.fKeysH := nil;
    aCtx.fValuesH := nil;
    aCtx.fKvF16 := f16;
    if f16 then
    begin
      SetLength(aCtx.fKeysH, fConfig.Layers);
      SetLength(aCtx.fValuesH, fConfig.Layers);
    end
    else
    begin
      SetLength(aCtx.fKeys, fConfig.Layers);
      SetLength(aCtx.fValues, fConfig.Layers);
    end;
    SetLength(aCtx.fWindow, fConfig.Layers);
    SetLength(aCtx.fBase, fConfig.Layers);
    for i := 0 to fConfig.Layers - 1 do
    begin
      aCtx.fBase[i] := 0;
      if aCtx.fFullCache then
        aCtx.fWindow[i] := 0 // every row kept: the window only masks
      else
        aCtx.fWindow[i] := fConfig.Spec[i].Window;
    end;
    SetLength(aCtx.fKvW, fConfig.Layers);
    for i := 0 to fConfig.Layers - 1 do
      aCtx.fKvW[i] := KvWidth(fConfig, i);
    aCtx.fLayers := fConfig.Layers;
  end
  else
    // the same shape but another model: its windows
    for i := 0 to fConfig.Layers - 1 do
      if aCtx.fFullCache then
        aCtx.fWindow[i] := 0
      else if aCtx.fWindow[i] <> fConfig.Spec[i].Window then
      begin
        if aCtx.fLength <> 0 then
          EInferError.RaiseUtf8('%.Forward: context holds other windows', [self]);
        aCtx.fWindow[i] := fConfig.Spec[i].Window;
        aCtx.fBase[i] := 0;
        if aCtx.fKvF16 then
        begin
          aCtx.fKeysH[i] := nil;
          aCtx.fValuesH[i] := nil;
        end
        else
        begin
          aCtx.fKeys[i] := nil;
          aCtx.fValues[i] := nil;
        end;
        aCtx.fCapacity := 0; // a full layer again: sized by the loop below
      end;
  if aTokens > aCtx.fCapacity then
  begin
    cap := DecoderCacheRows(aCtx.fCapacity, aTokens, aCtx.fReserve,
      fConfig.MaxPositions);
    // the byte size must fit PtrInt (a 32-bit process): SetLength would wrap
    elem := SizeOf(single);
    if aCtx.fKvF16 then
      elem := SizeOf(word);
    if cap > (High(PtrInt) div elem) div MaxPtrInt(fMaxKvw, 1) then
      EInferError.RaiseUtf8('%.Forward: a KV cache of % tokens is too large for ' +
        'this process', [self, cap]);
    // a sliding window layer sizes its own rows (Slide)
    for i := 0 to fConfig.Layers - 1 do
      if aCtx.fWindow[i] = 0 then
        if aCtx.fKvF16 then
        begin
          SetLength(aCtx.fKeysH[i], cap * aCtx.fKvW[i]);
          SetLength(aCtx.fValuesH[i], cap * aCtx.fKvW[i]);
        end
        else
        begin
          SetLength(aCtx.fKeys[i], cap * aCtx.fKvW[i]);
          SetLength(aCtx.fValues[i], cap * aCtx.fKvW[i]);
        end;
    SetLength(aCtx.fIds, cap);
    aCtx.fCapacity := cap;
  end;
  Need(aCtx.fX, aNew * fConfig.Hidden);
  Need(aCtx.fH, aNew * fConfig.Hidden);
  Need(aCtx.fTmp, aNew * fConfig.Hidden);
  Need(aCtx.fQ, aNew * fMaxQw);
  Need(aCtx.fAttn, aNew * fMaxQw);
  Need(aCtx.fK, aNew * fMaxKvw);
  Need(aCtx.fV, aNew * fMaxKvw);
  Need(aCtx.fGate, aNew * MaxPtrInt(fMaxFfn, fConfig.ExpertIntermediate));
  Need(aCtx.fUp, aNew * MaxPtrInt(fMaxFfn, fConfig.ExpertIntermediate));
  if fConfig.PerLayerInput > 0 then
  begin
    Need(aCtx.fX0, aNew * fConfig.Hidden);
    Need(aCtx.fPleTok, aNew * fConfig.Layers * fConfig.PerLayerInput);
    Need(aCtx.fPle, aNew * fConfig.PerLayerInput);
    Need(aCtx.fPleH, aNew * fConfig.PerLayerInput);
    Need(aCtx.fPleRow, fConfig.Layers * fConfig.PerLayerInput);
  end;
  Need(aCtx.fCos, aNew * (fConfig.RopeDims shr 1));
  Need(aCtx.fSin, aNew * (fConfig.RopeDims shr 1));
  if fRope2HeadDim > 0 then
  begin
    Need(aCtx.fCos2, aNew * (fRope2HeadDim shr 1));
    Need(aCtx.fSin2, aNew * (fRope2HeadDim shr 1));
  end;
  if fConfig.Experts > 0 then
  begin
    Need(aCtx.fMoeOut, aNew * fConfig.Hidden);
    Need(aCtx.fRoute, aNew * fConfig.Experts);
    Need(aCtx.fChosenW, aNew * fConfig.ExpertsUsed);
    Need(aCtx.fGather, aNew * fConfig.Hidden);
    Need(aCtx.fExpertOut, aNew * fConfig.Hidden);
    Need(aCtx.fRowW, aNew);
    if length(aCtx.fChosen) < aNew * fConfig.ExpertsUsed then
      SetLength(aCtx.fChosen, aNew * fConfig.ExpertsUsed);
    if length(aCtx.fRow) < aNew then
      SetLength(aCtx.fRow, aNew);
  end;
  // an output gate: the doubled Q rows
  for i := 0 to fConfig.Layers - 1 do
    if fConfig.Spec[i].OutputGate then
    begin
      Need(aCtx.fQg, aNew * 2 * fMaxQw);
      Need(aCtx.fGateQ, aNew * fMaxQw);
      break;
    end;
  // the states and scratch of the DeltaNet layers
  aCtx.fRecurrent := false;
  for i := 0 to fConfig.Layers - 1 do
    if fConfig.Spec[i].Mixer = dmDeltaNet then
      aCtx.fRecurrent := true;
  if aCtx.fRecurrent then
  begin
    if length(aCtx.fState) <> fConfig.Layers then
    begin
      aCtx.fConv := nil;
      aCtx.fState := nil;
      SetLength(aCtx.fConv, fConfig.Layers);
      SetLength(aCtx.fState, fConfig.Layers);
    end;
    for i := 0 to fConfig.Layers - 1 do
      if fConfig.Spec[i].Mixer = dmDeltaNet then
      begin
        Need(aCtx.fConv[i], LinChannels * (fConfig.LinConv - 1));
        Need(aCtx.fState[i], fConfig.LinValueHeads * fConfig.LinValueDim *
          fConfig.LinKeyDim);
      end;
    Need(aCtx.fQkv, aNew * LinChannels);
    Need(aCtx.fZ, aNew * fConfig.LinValueHeads * fConfig.LinValueDim);
    Need(aCtx.fCore, aNew * fConfig.LinValueHeads * fConfig.LinValueDim);
    Need(aCtx.fBeta, aNew * fConfig.LinValueHeads);
    Need(aCtx.fDecay, aNew * fConfig.LinValueHeads);
  end;
end;

function TDecoderModel.LinChannels: PtrInt;
begin
  result := 2 * fConfig.LinKeyHeads * fConfig.LinKeyDim +
    fConfig.LinValueHeads * fConfig.LinValueDim;
end;

function TDecoderModel.LinGroup: PtrInt;
begin
  if fConfig.LinTiled or (fConfig.LinKeyHeads <= 0) then
    result := 1
  else
    result := fConfig.LinValueHeads div fConfig.LinKeyHeads;
end;

procedure TDecoderModel.Slide(aCtx: TDecoderContext; aLayer, aPast, aRows: PtrInt);
var
  w, base, first, keep, need, rows, cap, kvw, elem: PtrInt;
  k, v: PAnsiChar;
begin
  w := aCtx.fWindow[aLayer];
  kvw := aCtx.fKvW[aLayer];
  base := aCtx.fBase[aLayer];
  // both buffers: a failed SetLength may have grown only the keys
  if aCtx.fKvF16 then
  begin
    elem := SizeOf(word);
    rows := MinPtrInt(length(aCtx.fKeysH[aLayer]), length(aCtx.fValuesH[aLayer]));
    k := pointer(aCtx.fKeysH[aLayer]);
    v := pointer(aCtx.fValuesH[aLayer]);
  end
  else
  begin
    elem := SizeOf(single);
    rows := MinPtrInt(length(aCtx.fKeys[aLayer]), length(aCtx.fValues[aLayer]));
    k := pointer(aCtx.fKeys[aLayer]);
    v := pointer(aCtx.fValues[aLayer]);
  end;
  rows := rows div kvw;
  // the new rows fit behind the kept ones - unless a large prefill left far
  // more rows than decoding needs: then they shrink back now
  if (aPast + aRows - base <= rows) and ((rows <= 4 * w) or (aRows > w)) then
    exit;
  // the first new token sees aPast - w + 1 .. aPast: older keys are dropped,
  // the newer ones moved to row 0 - the new rows never overwrite a key that
  // one of them still needs
  first := aPast - w + 1;
  if first < base then
    first := base;
  keep := aPast - first;
  if (first > base) and (keep > 0) then
  begin
    MoveFast(k[(first - base) * kvw * elem], k^, keep * kvw * elem);
    MoveFast(v[(first - base) * kvw * elem], v^, keep * kvw * elem);
  end;
  aCtx.fBase[aLayer] := first;
  need := keep + aRows;
  if (need > rows) or (rows > 4 * w) then
  begin
    // twice the window: a decode step moves the rows once every w tokens;
    // growing leaves a quarter more, shrinking (need <= 2w - 1) none
    if need > rows then
      cap := need + need shr 2
    else
      cap := need;
    if cap < 2 * w then
      cap := 2 * w;
    if cap > fConfig.MaxPositions then
      cap := fConfig.MaxPositions;
    if cap < need then
      cap := need;
    if cap > (High(PtrInt) div elem) div kvw then
      EInferError.RaiseUtf8('%.Forward: a KV cache of % tokens is too large for ' +
        'this process', [self, cap]);
    if aCtx.fKvF16 then
    begin
      SetLength(aCtx.fKeysH[aLayer], cap * kvw);
      SetLength(aCtx.fValuesH[aLayer], cap * kvw);
    end
    else
    begin
      SetLength(aCtx.fKeys[aLayer], cap * kvw);
      SetLength(aCtx.fValues[aLayer], cap * kvw);
    end;
  end;
end;

procedure TDecoderModel.RopeFactors(aCtx: TDecoderContext; aRows, aFirstPos: PtrInt);
begin
  // once per Forward: every layer of a set and both Q and K use the same
  Rotary(aFirstPos, aRows, pointer(aCtx.fCos), pointer(aCtx.fSin));
  if fRope2HeadDim > 0 then
    Rotary2(aFirstPos, aRows, pointer(aCtx.fCos2), pointer(aCtx.fSin2));
end;

procedure TDecoderModel.Rotary2(aFirstPos, aRows: PtrInt; aCos, aSin: PSingleArray);
var
  r, i, half: PtrInt;
  angle: single;
begin
  half := fRope2HeadDim shr 1;
  for r := 0 to aRows - 1 do
    for i := 0 to half - 1 do
    begin
      angle := fInvFreq2[i] * (aFirstPos + r); // 0 beyond the rotated share
      aCos^[r * half + i] := Cos(angle);
      aSin^[r * half + i] := Sin(angle);
    end;
end;

procedure TDecoderModel.Rotary(aFirstPos, aRows: PtrInt; aCos, aSin: PSingleArray);
var
  r, i, half: PtrInt;
  angle, c, s: single;
begin
  half := fConfig.RopeDims shr 1;
  for r := 0 to aRows - 1 do
    for i := 0 to half - 1 do
    begin
      // the angle in single, as the reference's float32 product
      angle := fInvFreq[i] * (aFirstPos + r);
      c := Cos(angle);
      s := Sin(angle);
      if fRopeScale <> 1 then
      begin
        // YaRN: both scaled in float32, after the rounding of cos and sin
        c := c * fRopeScale;
        s := s * fRopeScale;
      end;
      aCos^[r * half + i] := c;
      aSin^[r * half + i] := s;
    end;
end;

procedure TDecoderModel.Embed(aIds: PIntegerArray; aCount: PtrInt; aDest: PSingleArray);
var
  i, id: PtrInt;
begin
  if fEmbedSrc = nil then
    EInferError.RaiseUtf8('%.Embed: no token embedding (embedding rows only)', [self]);
  for i := 0 to aCount - 1 do
  begin
    id := aIds^[i];
    if (id < 0) or (id >= fConfig.VocabSize) then
      EInferError.RaiseUtf8('%.Embed: token id % outside the vocabulary', [self, id]);
    InferRowToF32(fEmbedSrc^.Data, fEmbedSrc^.DType, id, fConfig.Hidden,
      @aDest^[i * fConfig.Hidden]);
  end;
  if fConfig.EmbedScale > 0 then
    for i := 0 to aCount * fConfig.Hidden - 1 do
      aDest^[i] := aDest^[i] * fConfig.EmbedScale;
end;

procedure TDecoderModel.Attention(aCtx: TDecoderContext; aLayer, aRows,
  aPast: PtrInt);
var
  kv: PtrInt;
begin
  // the reference backend computes in double; a fast one splits by head and
  // row block - the cache rows start at the base position of the layer, a
  // sliding window masks the older ones (they may be gone)
  // - a layer on the cache of another one reads its rows from its base (the
  // source slid them before its own store, earlier in this Forward); the
  // window, the sinks and the queries are its own
  kv := KvLayer(aLayer);
  if aCtx.fKvF16 then
    fBackend.CausalAttentionF16(pointer(aCtx.fQ), aRows, fConfig.Heads,
      fConfig.Spec[aLayer].HeadDim, pointer(aCtx.fKeysH[kv]),
      pointer(aCtx.fValuesH[kv]), aPast - aCtx.fBase[kv],
      fConfig.Spec[aLayer].KvHeads, pointer(aCtx.fAttn), fConfig.Spec[aLayer].Window,
      fLayer[aLayer].Sinks, fConfig.AttentionScale)
  else
    fBackend.CausalAttention(pointer(aCtx.fQ), aRows, fConfig.Heads,
      fConfig.Spec[aLayer].HeadDim, pointer(aCtx.fKeys[kv]),
      pointer(aCtx.fValues[kv]), aPast - aCtx.fBase[kv],
      fConfig.Spec[aLayer].KvHeads, pointer(aCtx.fAttn), fConfig.Spec[aLayer].Window,
      fLayer[aLayer].Sinks, fConfig.AttentionScale);
end;

/// a[i] := a[i] * sigmoid(gate[i]), the sigmoid rounded to single before the
// product as the float32 reference computes it
procedure GateBySigmoid(a, gate: PSingleArray; aCount: PtrInt);
var
  i: PtrInt;
  d: double;
  s: single;
begin
  for i := 0 to aCount - 1 do
  begin
    d := gate^[i];
    if d < -100 then
      s := 0 // exp would overflow; the sigmoid underflows to 0 in single
    else
      s := 1 / (1 + Exp(-d));
    a^[i] := a^[i] * s;
  end;
end;

/// silu(x) = x / (1 + exp(-x)) rounded to single
function Silu(x: single): single;
var
  d: double;
begin
  d := x;
  if d < -100 then
    result := 0
  else
    result := d / (1 + Exp(-d));
end;

procedure TDecoderModel.AttentionBlock(aCtx: TDecoderContext;
  aLayer, aRows, aPast: PtrInt; const aOnState: TOnDecoderState);
var
  n, h, hd, qw, r: PtrInt;
  ly: ^TDecoderLayer;
  sp: ^TDecoderLayerSpec;
begin
  ly := @fLayer[aLayer];
  sp := @fConfig.Spec[aLayer];
  n := aRows;
  h := fConfig.Hidden;
  hd := sp^.HeadDim;
  qw := fConfig.Heads * hd;
  // pre-norm, projections, per-head norms, rotary positions
  fBackend.RmsNorm(pointer(aCtx.fX), n, h, ly^.InputNorm, fConfig.RmsEps,
    pointer(aCtx.fH));
  if sp^.OutputGate then
  begin
    // per head the query, then its gate: split into fQ and fGateQ
    fBackend.Linear(pointer(aCtx.fH), n, h, ly^.Q, 2 * qw, nil, pointer(aCtx.fQg));
    for r := 0 to n * fConfig.Heads - 1 do
    begin
      MoveFast(aCtx.fQg[r * 2 * hd], aCtx.fQ[r * hd], hd * SizeOf(single));
      MoveFast(aCtx.fQg[r * 2 * hd + hd], aCtx.fGateQ[r * hd], hd * SizeOf(single));
    end;
  end
  else
    fBackend.Linear(pointer(aCtx.fH), n, h, ly^.Q, qw, ly^.QBias, pointer(aCtx.fQ));
  if sp^.KvShare <> 0 then
  begin
    // on the cache of another layer: only the queries, normed and rotated
    if ly^.QNorm <> nil then
      fBackend.RmsNorm(pointer(aCtx.fQ), n * fConfig.Heads, hd, ly^.QNorm,
        fConfig.RmsEps, pointer(aCtx.fQ));
    if not sp^.NoRope then
      if sp^.Rope2 then
        fBackend.Rope(pointer(aCtx.fQ), n, fConfig.Heads, hd, pointer(aCtx.fCos2),
          pointer(aCtx.fSin2), 0)
      else
        fBackend.Rope(pointer(aCtx.fQ), n, fConfig.Heads, hd, pointer(aCtx.fCos),
          pointer(aCtx.fSin), fConfig.RopeDims);
  end
  else
    QueryKeys(aCtx, aLayer, n, aPast);
  Attention(aCtx, aLayer, n, aPast);
  if sp^.OutputGate then
    GateBySigmoid(pointer(aCtx.fAttn), pointer(aCtx.fGateQ), n * qw);
  fBackend.Linear(pointer(aCtx.fAttn), n, qw, ly^.O, h, ly^.OBias, pointer(aCtx.fTmp));
  if Assigned(aOnState) and (aLayer = 0) then
    aOnState('layer00_attn', pointer(aCtx.fTmp), n, h);
  if fConfig.SandwichNorm then
    fBackend.RmsNorm(pointer(aCtx.fTmp), n, h, ly^.AttnNorm, fConfig.RmsEps,
      pointer(aCtx.fTmp));
  fBackend.Add(pointer(aCtx.fX), pointer(aCtx.fTmp), n * h);
end;

procedure TDecoderModel.QueryKeys(aCtx: TDecoderContext; aLayer, aRows,
  aPast: PtrInt);
var
  n, h, hd, kvh, kvw, rot, i: PtrInt;
  ly: ^TDecoderLayer;
  sp: ^TDecoderLayerSpec;
  cs, sn: PSingleArray;
begin
  ly := @fLayer[aLayer];
  sp := @fConfig.Spec[aLayer];
  n := aRows;
  h := fConfig.Hidden;
  hd := sp^.HeadDim;
  kvh := sp^.KvHeads;
  kvw := kvh * hd;
  fBackend.Linear(pointer(aCtx.fH), n, h, ly^.K, kvw, ly^.KBias, pointer(aCtx.fK));
  if sp^.KIsV then
    // the values are the raw keys: normed (ValueNorm) but not rotated
    MoveFast(pointer(aCtx.fK)^, pointer(aCtx.fV)^, n * kvw * SizeOf(single))
  else
    fBackend.Linear(pointer(aCtx.fH), n, h, ly^.V, kvw, ly^.VBias, pointer(aCtx.fV));
  if ly^.QNorm <> nil then
  begin
    fBackend.RmsNorm(pointer(aCtx.fQ), n * fConfig.Heads, hd, ly^.QNorm,
      fConfig.RmsEps, pointer(aCtx.fQ));
    fBackend.RmsNorm(pointer(aCtx.fK), n * kvh, hd, ly^.KNorm, fConfig.RmsEps,
      pointer(aCtx.fK));
  end;
  if fConfig.ValueNorm then
    fBackend.RmsNorm(pointer(aCtx.fV), n * kvh, hd, pointer(fOnes), fConfig.RmsEps,
      pointer(aCtx.fV));
  if not sp^.NoRope then
  begin
    cs := pointer(aCtx.fCos);
    sn := pointer(aCtx.fSin);
    rot := fConfig.RopeDims; // the first set: maybe a part of the head
    if sp^.Rope2 then
    begin
      cs := pointer(aCtx.fCos2);
      sn := pointer(aCtx.fSin2);
      rot := 0;
    end;
    fBackend.Rope(pointer(aCtx.fQ), n, fConfig.Heads, hd, cs, sn, rot);
    fBackend.Rope(pointer(aCtx.fK), n, kvh, hd, cs, sn, rot);
  end;
  if aCtx.fWindow[aLayer] > 0 then
    Slide(aCtx, aLayer, aPast, n);
  if aCtx.fKvF16 then
  begin
    // rounded to nearest even; a value without a finite half fails here,
    // before any attention computes with infinity
    i := InferF32ToHalfRow(pointer(aCtx.fK), n * kvw,
      @aCtx.fKeysH[aLayer][(aPast - aCtx.fBase[aLayer]) * kvw]);
    if i <> 0 then
      EInferError.RaiseUtf8('%.Forward: layer %, position %: a key (bits %) ' +
        'has no half float (KvF16)', [self, aLayer, aPast + (i - 1) div kvw,
        PCardinalArray(aCtx.fK)^[i - 1]]);
    i := InferF32ToHalfRow(pointer(aCtx.fV), n * kvw,
      @aCtx.fValuesH[aLayer][(aPast - aCtx.fBase[aLayer]) * kvw]);
    if i <> 0 then
      EInferError.RaiseUtf8('%.Forward: layer %, position %: a value (bits %) ' +
        'has no half float (KvF16)', [self, aLayer, aPast + (i - 1) div kvw,
        PCardinalArray(aCtx.fV)^[i - 1]]);
  end
  else
  begin
    MoveFast(pointer(aCtx.fK)^, aCtx.fKeys[aLayer][(aPast - aCtx.fBase[aLayer]) * kvw],
      n * kvw * SizeOf(single));
    MoveFast(pointer(aCtx.fV)^, aCtx.fValues[aLayer][(aPast - aCtx.fBase[aLayer]) * kvw],
      n * kvw * SizeOf(single));
  end;
end;

procedure TDecoderModel.DeltaNetBlock(aCtx: TDecoderContext;
  aLayer, aRows, aPast: PtrInt; const aOnState: TOnDecoderState);
var
  n, h, kh, vh, dk, dv, vd, cd, i: PtrInt;
  ly: ^TDecoderLayer;
begin
  ly := @fLayer[aLayer];
  n := aRows;
  h := fConfig.Hidden;
  kh := fConfig.LinKeyHeads;
  vh := fConfig.LinValueHeads;
  dk := fConfig.LinKeyDim;
  dv := fConfig.LinValueDim;
  vd := vh * dv;
  cd := LinChannels;
  // pre-norm and the four projections
  fBackend.RmsNorm(pointer(aCtx.fX), n, h, ly^.InputNorm, fConfig.RmsEps,
    pointer(aCtx.fH));
  fBackend.Linear(pointer(aCtx.fH), n, h, ly^.LinQkv, cd, nil, pointer(aCtx.fQkv));
  fBackend.Linear(pointer(aCtx.fH), n, h, ly^.LinZ, vd, nil, pointer(aCtx.fZ));
  fBackend.Linear(pointer(aCtx.fH), n, h, ly^.LinB, vh, nil, pointer(aCtx.fBeta));
  fBackend.Linear(pointer(aCtx.fH), n, h, ly^.LinA, vh, nil, pointer(aCtx.fDecay));
  if aPast = 0 then
  begin
    // a new sequence: the convolution sees zeros before it, the state is 0
    FillCharFast(pointer(aCtx.fConv[aLayer])^,
      cd * (fConfig.LinConv - 1) * SizeOf(single), 0);
    FillCharFast(pointer(aCtx.fState[aLayer])^, vh * dv * dk * SizeOf(single), 0);
  end;
  // the convolved and normed Q, K, V, and the factors of every value head, on
  // the backend's threads: every item computes as a serial loop would, so the
  // result does not depend on the threads
  aCtx.fDnModel := self;
  aCtx.fDnLayer := aLayer;
  aCtx.fDnRows := n;
  fBackend.RunItems(aCtx.DeltaPrepItem, 2 * kh + vh);
  // the recurrence, then RMSNorm per value head times silu(z) (fZ holds it),
  // the output projection
  fBackend.DeltaRule(pointer(aCtx.fQkv), n, cd, kh, vh, dk, dv, LinGroup,
    pointer(aCtx.fBeta), pointer(aCtx.fDecay), pointer(aCtx.fState[aLayer]),
    pointer(aCtx.fCore));
  fBackend.RmsNorm(pointer(aCtx.fCore), n * vh, dv, ly^.LinNorm, fConfig.RmsEps,
    pointer(aCtx.fCore));
  for i := 0 to n * vd - 1 do
    aCtx.fCore[i] := aCtx.fCore[i] * aCtx.fZ[i];
  fBackend.Linear(pointer(aCtx.fCore), n, vd, ly^.LinOut, h, nil, pointer(aCtx.fTmp));
  if Assigned(aOnState) and (aLayer = 0) then
    aOnState('layer00_attn', pointer(aCtx.fTmp), n, h);
  fBackend.Add(pointer(aCtx.fX), pointer(aCtx.fTmp), n * h);
end;

procedure TDecoderModel.DeltaPrep(aCtx: TDecoderContext;
  aLayer, aRows, aItem: PtrInt);
var
  kh, vh, dk, dv, vd, cd, kw, k1, first, last, t, c, j, i: PtrInt;
  ly: ^TDecoderLayer;
  conv, w, s: PSingleArray;
  acc, e: double;
  a, scale, x, sp: single;
begin
  ly := @fLayer[aLayer];
  kh := fConfig.LinKeyHeads;
  vh := fConfig.LinValueHeads;
  dk := fConfig.LinKeyDim;
  dv := fConfig.LinValueDim;
  vd := vh * dv;
  cd := LinChannels;
  // Q and K heads first ([q all | k all | v all]), then value head i
  i := aItem - 2 * kh;
  if i < 0 then
  begin
    first := aItem * dk;
    last := first + dk - 1;
  end
  else
  begin
    first := 2 * kh * dk + i * dv;
    last := first + dv - 1;
  end;
  kw := fConfig.LinConv;
  k1 := kw - 1;
  conv := pointer(aCtx.fConv[aLayer]);
  w := ly^.LinConvW;
  scale := 1 / Sqrt(1.0 * dk); // Delphi 7: no Sqrt of an Int64
  // token by token, along the rows in memory
  for t := 0 to aRows - 1 do
  begin
    // the causal convolution per channel of the item, in place, then silu:
    // weight kw - 1 takes the new input, the others the last k1 inputs
    // (oldest first)
    for c := first to last do
    begin
      x := aCtx.fQkv[t * cd + c];
      acc := w^[c * kw + k1];
      acc := acc * x;
      for j := 0 to k1 - 1 do
      begin
        e := w^[c * kw + j];
        acc := acc + e * conv^[c * k1 + j];
      end;
      for j := 0 to k1 - 2 do
        conv^[c * k1 + j] := conv^[c * k1 + j + 1]; // oldest out
      if k1 > 0 then
        conv^[c * k1 + k1 - 1] := x;
      a := acc;
      aCtx.fQkv[t * cd + c] := Silu(a);
    end;
    if i >= 0 then
    begin
      // value head i: beta = sigmoid(b); g = -exp(A_log) * softplus(a +
      // dt_bias) (beyond 20 softplus is its input, as torch computes it), the
      // decay exp(g); silu(z) of its gate, applied after the gated RMSNorm
      x := aCtx.fBeta[t * vh + i];
      if x < -100 then
        aCtx.fBeta[t * vh + i] := 0 // exp would overflow; 0 in single anyway
      else
        aCtx.fBeta[t * vh + i] := 1 / (1 + Exp(-x));
      x := aCtx.fDecay[t * vh + i] + ly^.LinDtBias^[i];
      if x > 20 then
        sp := x
      else
      begin
        e := Exp(x);
        if e < 1e-6 then
          sp := e - e * e / 2 // log1p: no digits lost
        else
          sp := Ln(1 + e);
      end;
      sp := ly^.LinNegA^[i] * sp;
      aCtx.fDecay[t * vh + i] := Exp(sp);
      s := @aCtx.fZ[t * vd + i * dv];
      for j := 0 to dv - 1 do
        s^[j] := Silu(s^[j]);
      continue;
    end;
    // a Q or K head: L2-normed (x / sqrt(sum x^2 + 1e-6)), the queries also
    // times dk^-0.5, as a float32 factor
    s := @aCtx.fQkv[t * cd + first];
    acc := 0;
    for j := 0 to dk - 1 do
    begin
      e := s^[j];
      acc := acc + e * e;
    end;
    a := 1 / Sqrt(acc + 1e-6);
    for j := 0 to dk - 1 do
      s^[j] := s^[j] * a;
    if aItem < kh then
      for j := 0 to dk - 1 do
        s^[j] := s^[j] * scale;
  end;
end;

procedure TDecoderModel.Activate(gate, up: PSingleArray; aCount: PtrInt);
begin
  if fConfig.Activation = daGeluTanh then
    fBackend.GeluTanhGlu(gate, up, aCount)
  else
    fBackend.SwiGlu(gate, up, aCount, fConfig.SwiGluAlpha, fConfig.SwiGluLimit);
end;

procedure TDecoderModel.DenseFfn(aCtx: TDecoderContext; aLayer, aRows: PtrInt);
var
  n, h, f: PtrInt;
  ly: ^TDecoderLayer;
begin
  ly := @fLayer[aLayer];
  n := aRows;
  h := fConfig.Hidden;
  f := FfnWidth(aLayer);
  fBackend.Linear(pointer(aCtx.fH), n, h, ly^.Gate, f, nil, pointer(aCtx.fGate));
  fBackend.Linear(pointer(aCtx.fH), n, h, ly^.Up, f, nil, pointer(aCtx.fUp));
  Activate(pointer(aCtx.fGate), pointer(aCtx.fUp), n * f);
  fBackend.Linear(pointer(aCtx.fGate), n, f, ly^.Down, h, nil, pointer(aCtx.fTmp));
end;

procedure TDecoderModel.DenseBlock(aCtx: TDecoderContext; aLayer, aRows: PtrInt;
  const aOnState: TOnDecoderState);
var
  n, h: PtrInt;
  ly: ^TDecoderLayer;
begin
  ly := @fLayer[aLayer];
  n := aRows;
  h := fConfig.Hidden;
  // pre-norm, SwiGLU (or GeGLU), residual - Gemma norms the output first
  fBackend.RmsNorm(pointer(aCtx.fX), n, h, ly^.PostNorm, fConfig.RmsEps,
    pointer(aCtx.fH));
  DenseFfn(aCtx, aLayer, n);
  if Assigned(aOnState) and (aLayer = 0) then
    aOnState('layer00_mlp', pointer(aCtx.fTmp), n, h);
  if fConfig.SandwichNorm then
    fBackend.RmsNorm(pointer(aCtx.fTmp), n, h, ly^.FfnNorm, fConfig.RmsEps,
      pointer(aCtx.fTmp));
  fBackend.Add(pointer(aCtx.fX), pointer(aCtx.fTmp), n * h);
end;

function TDecoderModel.FfnWidth(aLayer: PtrInt): PtrInt;
begin
  result := fConfig.Spec[aLayer].FfnWidth;
  if result = 0 then
    result := fConfig.Intermediate;
end;

function TDecoderModel.KvLayer(aLayer: PtrInt): PtrInt;
begin
  result := fConfig.Spec[aLayer].KvShare - 1;
  if result < 0 then
    result := aLayer;
end;

function TDecoderModel.MaxFfnWidth: PtrInt;
begin
  result := fMaxFfn;
end;

function TDecoderModel.SharedTail: PtrInt;
begin
  result := fSharedTail;
end;

// the byte size of a row of the per-layer table: it may hold more values
// than a 32-bit index reaches (E2B: 2.35 billion), so a row is addressed in
// bytes
function PleRowBytes(aModel: TDecoderModel; aSrc: PInferTensor;
  aWidth: PtrInt): Int64;
begin
  if not InferDTypeBytes(aSrc^.DType, aWidth, result) then
    EInferError.RaiseUtf8('%: per-layer rows of % values as %',
      [aModel, aWidth, INFER_DTYPE_NAME[aSrc^.DType]]);
end;

procedure TDecoderModel.CheckPerLayerRows(aIds: PIntegerArray; aRows: PtrInt);
var
  t, w, nb: PtrInt;
  bytes: Int64;
begin
  if fPleSrc = nil then
    EInferError.RaiseUtf8('%: no per-layer inputs', [self]);
  // no row address is formed for an id outside the table
  for t := 0 to aRows - 1 do
    if (aIds^[t] < 0) or (aIds^[t] >= fConfig.VocabSize) then
      EInferError.RaiseUtf8('%: token id % outside the vocabulary', [self, aIds^[t]]);
  // the scales of a row are checked as it is read, not the whole table at
  // load: that would read all of it from the disk
  if not (fPleSrc^.DType in INFER_BLOCK_DTYPES) then
    exit;
  w := fConfig.Layers * fConfig.PerLayerInput;
  bytes := PleRowBytes(self, fPleSrc, w);
  nb := w div INFER_DTYPE_BLOCK[fPleSrc^.DType];
  for t := 0 to aRows - 1 do
    CheckScaleBlocks(PAnsiChar(fPleSrc^.Data) + Int64(aIds^[t]) * bytes,
      fPleSrc^.DType, nb, aIds^[t] * nb, 'the per-layer table', self);
end;

procedure TDecoderModel.PerLayerTokens(aIds: PIntegerArray; aRows: PtrInt;
  aRow, aDest: PSingleArray);
var
  t, l, j, p, w: PtrInt;
  bytes: Int64;
  scale: single;
  src, dst: PSingleArray;
begin
  p := fConfig.PerLayerInput;
  w := fConfig.Layers * p;
  bytes := PleRowBytes(self, fPleSrc, w);
  // embed_scale of the table: sqrt(P) in float32
  scale := Sqrt(p);
  for t := 0 to aRows - 1 do
  begin
    InferRowToF32(PAnsiChar(fPleSrc^.Data) + Int64(aIds^[t]) * bytes,
      fPleSrc^.DType, 0, w, aRow);
    // layer by layer: the rows of one layer next to each other
    for l := 0 to fConfig.Layers - 1 do
    begin
      src := @aRow^[l * p];
      dst := @aDest^[(l * aRows + t) * p];
      for j := 0 to p - 1 do
        dst^[j] := src^[j] * scale;
    end;
  end;
end;

procedure TDecoderModel.PerLayerRows(aCtx: TDecoderContext; aIds: PIntegerArray;
  aRows: PtrInt);
begin
  CheckPerLayerRows(aIds, aRows);
  PerLayerTokens(aIds, aRows, pointer(aCtx.fPleRow), pointer(aCtx.fPleTok));
  MoveFast(aCtx.fX[0], aCtx.fX0[0], aRows * fConfig.Hidden * SizeOf(single));
end;

procedure TDecoderModel.PerLayerInputs(aCtx: TDecoderContext; aLayer,
  aRows: PtrInt; aDest: PSingleArray);
var
  i, p, h: PtrInt;
  bytes: Int64;
  proj: TInferWeight;
  scale, half: single;
  tok: PSingleArray;
begin
  p := fConfig.PerLayerInput;
  h := fConfig.Hidden;
  // the rows aLayer * P .. of the projection: a matrix of their own
  if not InferDTypeBytes(fPleProj.DType, Int64(aLayer) * p * h, bytes) then
    EInferError.RaiseUtf8('%: per-layer projection as %',
      [self, INFER_DTYPE_NAME[fPleProj.DType]]);
  proj := InferWeight(PAnsiChar(fPleProj.Data) + bytes, fPleProj.DType);
  fBackend.Linear(pointer(aCtx.fX0), aRows, h, proj, p, nil, aDest);
  // per_layer_model_projection_scale (hidden^-0.5), the norm over P, then
  // (projection + table rows) * per_layer_input_scale (2^-0.5), each in
  // float32 as transformers computes it
  scale := 1 / Sqrt(h);
  for i := 0 to aRows * p - 1 do
    aDest^[i] := aDest^[i] * scale;
  fBackend.RmsNorm(aDest, aRows, p, fPleNorm, fConfig.RmsEps, aDest);
  half := Sqrt(0.5);
  tok := @aCtx.fPleTok[aLayer * aRows * p];
  for i := 0 to aRows * p - 1 do
    aDest^[i] := (aDest^[i] + tok^[i]) * half;
end;

procedure TDecoderModel.PerLayerBlock(aCtx: TDecoderContext; aLayer,
  aRows: PtrInt);
var
  n, h, p: PtrInt;
  ly: ^TDecoderLayer;
begin
  ly := @fLayer[aLayer];
  n := aRows;
  h := fConfig.Hidden;
  p := fConfig.PerLayerInput;
  PerLayerInputs(aCtx, aLayer, n, pointer(aCtx.fPle));
  // act(gate x) * inputs, projected back, normed, added (the residual)
  fBackend.Linear(pointer(aCtx.fX), n, h, ly^.PleGate, p, nil, pointer(aCtx.fPleH));
  Activate(pointer(aCtx.fPleH), pointer(aCtx.fPle), n * p);
  fBackend.Linear(pointer(aCtx.fPleH), n, p, ly^.PleProj, h, nil, pointer(aCtx.fTmp));
  fBackend.RmsNorm(pointer(aCtx.fTmp), n, h, ly^.PleNorm, fConfig.RmsEps,
    pointer(aCtx.fTmp));
  fBackend.Add(pointer(aCtx.fX), pointer(aCtx.fTmp), n * h);
end;

procedure TDecoderModel.PerLayerState(aCtx: TDecoderContext; aRows: PtrInt;
  const aOnState: TOnDecoderState);
var
  l, t, p, w: PtrInt;
  all: TSingleDynArray;
begin
  p := fConfig.PerLayerInput;
  w := fConfig.Layers * p;
  SetLength(all, aRows * w);
  for l := 0 to fConfig.Layers - 1 do
  begin
    PerLayerInputs(aCtx, l, aRows, pointer(aCtx.fPle));
    for t := 0 to aRows - 1 do
      MoveFast(aCtx.fPle[t * p], all[t * w + l * p], p * SizeOf(single));
  end;
  aOnState('ple', pointer(all), aRows, w);
end;

procedure TDecoderModel.Route(aLogits: PSingleArray; aChosen: PIntegerArray;
  aWeights: PSingleArray; aExpertScale: PSingleArray);
var
  i, j, t, best, e, k: PtrInt;
  m, sum, picked: double;
  taken: boolean;
begin
  e := fConfig.Experts;
  k := fConfig.ExpertsUsed;
  // softmax in double: the probabilities of all experts
  m := aLogits^[0];
  for i := 1 to e - 1 do
    if aLogits^[i] > m then
      m := aLogits^[i];
  sum := 0;
  for i := 0 to e - 1 do
    sum := sum + Exp(aLogits^[i] - m);
  // the k highest logits (the highest probabilities), the lower id on a tie
  picked := 0;
  for j := 0 to k - 1 do
  begin
    best := -1;
    for i := 0 to e - 1 do
    begin
      taken := false;
      for t := 0 to j - 1 do
        if aChosen^[t] = i then
          taken := true;
      if not taken and ((best < 0) or (aLogits^[i] > aLogits^[best])) then
        best := i;
    end;
    aChosen^[j] := best;
    aWeights^[j] := Exp(aLogits^[best] - m) / sum;
    picked := picked + aWeights^[j];
  end;
  if fConfig.NormTopK then
    for j := 0 to k - 1 do
      aWeights^[j] := aWeights^[j] / picked;
  if aExpertScale <> nil then
    for j := 0 to k - 1 do
      aWeights^[j] := aWeights^[j] * aExpertScale^[aChosen^[j]];
  if fRouteTape <> nil then
    case fRouteTape.Mode of
      drmRecord:
        fRouteTape.Put(aChosen, aWeights, k);
      drmReplay:
        fRouteTape.Take(aLogits, aChosen, aWeights, e, k);
    end;
end;


{ TDecoderRouteTape }

procedure TDecoderRouteTape.Clear;
begin
  fCount := 0;
  fPos := 0;
  fRoutes := 0;
  fDiffers := 0;
  fDiffersGap := 0;
end;

procedure TDecoderRouteTape.Add(aChosen: PIntegerArray; aWeights: PSingleArray;
  aUsed: PtrInt);
begin
  Put(aChosen, aWeights, aUsed);
end;

function TDecoderRouteTape.Pending: PtrInt;
begin
  result := fCount - fPos;
end;

procedure TDecoderRouteTape.Put(aChosen: PIntegerArray; aWeights: PSingleArray;
  aUsed: PtrInt);
begin
  if fPos = fCount then
  begin
    // everything recorded was replayed: start over
    fCount := 0;
    fPos := 0;
  end;
  if (fCount + 1) * aUsed > length(fChosen) then
  begin
    SetLength(fChosen, NextGrow((fCount + 1) * aUsed));
    SetLength(fWeights, length(fChosen));
  end;
  MoveFast(aChosen^[0], fChosen[fCount * aUsed], aUsed * SizeOf(integer));
  MoveFast(aWeights^[0], fWeights[fCount * aUsed], aUsed * SizeOf(single));
  inc(fCount);
end;

procedure TDecoderRouteTape.Take(aLogits: PSingleArray; aChosen: PIntegerArray;
  aWeights: PSingleArray; aExperts, aUsed: PtrInt);
var
  i, j: PtrInt;
  same, mine: boolean;
  kth, best: double;
begin
  if fPos >= fCount then
    EInferError.RaiseUtf8('%: no recorded choice left (% replayed)', [self, fRoutes]);
  // the same set of experts? (both lists hold distinct ids)
  same := true;
  for j := 0 to aUsed - 1 do
  begin
    mine := false;
    for i := 0 to aUsed - 1 do
      if fChosen[fPos * aUsed + i] = aChosen^[j] then
        mine := true;
    if not mine then
      same := false;
  end;
  if not same then
  begin
    inc(fDiffers);
    // the k-th highest logit of this run, and the highest one it left out
    kth := aLogits^[aChosen^[aUsed - 1]];
    best := -1E38;
    for i := 0 to aExperts - 1 do
    begin
      mine := false;
      for j := 0 to aUsed - 1 do
        if aChosen^[j] = i then
          mine := true;
      if not mine and (aLogits^[i] > best) then
        best := aLogits^[i];
    end;
    if kth - best > fDiffersGap then
      fDiffersGap := kth - best;
  end;
  MoveFast(fChosen[fPos * aUsed], aChosen^[0], aUsed * SizeOf(integer));
  MoveFast(fWeights[fPos * aUsed], aWeights^[0], aUsed * SizeOf(single));
  inc(fPos);
  inc(fRoutes);
end;

procedure TDecoderModel.MoeBlock(aCtx: TDecoderContext; aLayer, aRows: PtrInt;
  const aOnState: TOnDecoderState);
var
  n, h: PtrInt;
  ly: ^TDecoderLayer;
begin
  ly := @fLayer[aLayer];
  n := aRows;
  h := fConfig.Hidden;
  // pre-norm, the router: its logits, then the experts of every token
  fBackend.RmsNorm(pointer(aCtx.fX), n, h, ly^.PostNorm, fConfig.RmsEps,
    pointer(aCtx.fH));
  fBackend.Linear(pointer(aCtx.fH), n, h, ly^.Router, fConfig.Experts,
    ly^.RouterBias, pointer(aCtx.fRoute));
  Experts(aCtx, aLayer, n, pointer(aCtx.fTmp));
  if Assigned(aOnState) and (aLayer = 0) then
    aOnState('layer00_mlp', pointer(aCtx.fTmp), n, h);
  fBackend.Add(pointer(aCtx.fX), pointer(aCtx.fTmp), n * h);
end;

procedure TDecoderModel.DenseMoeBlock(aCtx: TDecoderContext; aLayer, aRows: PtrInt;
  const aOnState: TOnDecoderState);
var
  n, h: PtrInt;
  ly: ^TDecoderLayer;
begin
  ly := @fLayer[aLayer];
  n := aRows;
  h := fConfig.Hidden;
  // the dense block on the pre-FFN norm, its output normed
  fBackend.RmsNorm(pointer(aCtx.fX), n, h, ly^.PostNorm, fConfig.RmsEps,
    pointer(aCtx.fH));
  DenseFfn(aCtx, aLayer, n);
  if Assigned(aOnState) and (aLayer = 0) then
    aOnState('layer00_mlp', pointer(aCtx.fTmp), n, h);
  fBackend.RmsNorm(pointer(aCtx.fTmp), n, h, ly^.DenseOutNorm, fConfig.RmsEps,
    pointer(aCtx.fTmp));
  // the router on the residual: an RMSNorm without weight, times its scale
  fBackend.RmsNorm(pointer(aCtx.fX), n, h, ly^.RouterScale, fConfig.RmsEps,
    pointer(aCtx.fH));
  fBackend.Linear(pointer(aCtx.fH), n, h, ly^.Router, fConfig.Experts, nil,
    pointer(aCtx.fRoute));
  // the experts on their own norm of the residual, their sum normed
  fBackend.RmsNorm(pointer(aCtx.fX), n, h, ly^.MoeInNorm, fConfig.RmsEps,
    pointer(aCtx.fH));
  Experts(aCtx, aLayer, n, pointer(aCtx.fMoeOut));
  fBackend.RmsNorm(pointer(aCtx.fMoeOut), n, h, ly^.MoeOutNorm, fConfig.RmsEps,
    pointer(aCtx.fMoeOut));
  // both summed, normed once more, then the residual
  fBackend.Add(pointer(aCtx.fTmp), pointer(aCtx.fMoeOut), n * h);
  fBackend.RmsNorm(pointer(aCtx.fTmp), n, h, ly^.FfnNorm, fConfig.RmsEps,
    pointer(aCtx.fTmp));
  fBackend.Add(pointer(aCtx.fX), pointer(aCtx.fTmp), n * h);
end;

procedure TDecoderModel.Experts(aCtx: TDecoderContext; aLayer, aRows: PtrInt;
  aDest: PSingleArray);
var
  n, h, fi, k, e, r, j, c, cnt, i: PtrInt;
  w: single;
  ly: ^TDecoderLayer;
  src, dst, gb, ub, db: PSingleArray;
begin
  ly := @fLayer[aLayer];
  n := aRows;
  h := fConfig.Hidden;
  fi := fConfig.ExpertIntermediate;
  k := fConfig.ExpertsUsed;
  for r := 0 to n - 1 do
    Route(@aCtx.fRoute[r * fConfig.Experts], @aCtx.fChosen[r * k],
      @aCtx.fChosenW[r * k], ly^.ExpertScale);
  FillCharFast(aDest^, n * h * SizeOf(single), 0);
  // expert by expert, in id order (as the reference adds them): its tokens
  // gathered, one SwiGLU block over them, weighted into their rows
  for e := 0 to fConfig.Experts - 1 do
  begin
    cnt := 0;
    for r := 0 to n - 1 do
      for j := 0 to k - 1 do
        if aCtx.fChosen[r * k + j] = e then
        begin
          aCtx.fRow[cnt] := r;
          aCtx.fRowW[cnt] := aCtx.fChosenW[r * k + j];
          MoveFast(aCtx.fH[r * h], aCtx.fGather[cnt * h], h * SizeOf(single));
          inc(cnt);
        end;
    if cnt = 0 then
      continue;
    gb := nil;
    ub := nil;
    db := nil;
    if ly^.ExpertGateBias <> nil then
      gb := @ly^.ExpertGateBias^[e * fi];
    if ly^.ExpertUpBias <> nil then
      ub := @ly^.ExpertUpBias^[e * fi];
    if ly^.ExpertDownBias <> nil then
      db := @ly^.ExpertDownBias^[e * h];
    fBackend.Linear(pointer(aCtx.fGather), cnt, h, ly^.ExpertGate[e], fi, gb,
      pointer(aCtx.fGate));
    fBackend.Linear(pointer(aCtx.fGather), cnt, h, ly^.ExpertUp[e], fi, ub,
      pointer(aCtx.fUp));
    Activate(pointer(aCtx.fGate), pointer(aCtx.fUp), cnt * fi);
    fBackend.Linear(pointer(aCtx.fGate), cnt, fi, ly^.ExpertDown[e], h, db,
      pointer(aCtx.fExpertOut));
    for c := 0 to cnt - 1 do
    begin
      w := aCtx.fRowW[c];
      src := @aCtx.fExpertOut[c * h];
      dst := @aDest^[aCtx.fRow[c] * h];
      for i := 0 to h - 1 do
        dst^[i] := dst^[i] + w * src^[i];
    end;
  end;
end;

/// 'layerNN' - two digits at least, like the reference ('layer%02d')
function LayerName(aLayer: PtrInt): RawUtf8;
begin
  if aLayer < 10 then
    result := FormatUtf8('layer0%', [aLayer])
  else
    result := FormatUtf8('layer%', [aLayer]);
end;

procedure TDecoderModel.Forward(aCtx: TDecoderContext; aIds: PIntegerArray;
  aCount: PtrInt; aLogits: PSingleArray; aAllLogits: boolean;
  const aOnState: TOnDecoderState);
begin
  if (aIds = nil) and (aCount > 0) then
    EInferError.RaiseUtf8('%.Forward: no ids', [self]);
  ForwardRows(aCtx, aIds, nil, aCount, aLogits, aAllLogits, aOnState, nil, 0);
end;

procedure TDecoderModel.ForwardEmbeds(aCtx: TDecoderContext; aEmbeds: PSingleArray;
  aCount: PtrInt; aLogits: PSingleArray; aAllLogits: boolean;
  const aOnState: TOnDecoderState; aNormed: PSingleArray; aHead: PtrInt);
begin
  if (aEmbeds = nil) and (aCount > 0) then
    EInferError.RaiseUtf8('%.ForwardEmbeds: no rows', [self]);
  ForwardRows(aCtx, nil, aEmbeds, aCount, aLogits, aAllLogits, aOnState, aNormed,
    aHead);
end;

function TDecoderModel.Recurrent: boolean;
var
  l: PtrInt;
begin
  result := true;
  for l := 0 to fConfig.Layers - 1 do
    if fConfig.Spec[l].Mixer = dmDeltaNet then
      exit;
  result := false;
end;

procedure TDecoderModel.ForwardRows(aCtx: TDecoderContext; aIds: PIntegerArray;
  aEmbeds: PSingleArray; aCount: PtrInt; aLogits: PSingleArray;
  aAllLogits: boolean; const aOnState: TOnDecoderState; aNormed: PSingleArray;
  aHead: PtrInt);
var
  i, start, past, vocab: PtrInt;
  part: PSingleArray;
begin
  // the states of aOnState are of one pass: not split (a device gives none)
  if (aCtx = nil) or (aIds = nil) or (aCount <= 0) or
     Assigned(aOnState) or (aCtx.fCheckpointId < 0) or
     (aCtx.fMaxCheckpoints <= 0) or not Recurrent then
  begin
    ForwardPart(aCtx, aIds, aEmbeds, aCount, aLogits, aAllLogits, aOnState,
      aNormed, aHead);
    exit;
  end;
  // what a later part would refuse, refused before the first one runs
  past := aCtx.fLength;
  vocab := fConfig.VocabSize;
  if (aLogits <> nil) and (fHead.Data = nil) then
    EInferError.RaiseUtf8('%.Forward: no head for logits (the normed state only)',
      [self]);
  if aCount > fConfig.MaxPositions - past then
    EInferError.RaiseUtf8('%.Forward: % + % tokens exceed the % positions',
      [self, past, aCount, fConfig.MaxPositions]);
  for i := 0 to aCount - 1 do
    if (aIds^[i] < 0) or (aIds^[i] >= vocab) then
      EInferError.RaiseUtf8('%.Forward: token id % outside the vocabulary',
        [self, aIds^[i]]);
  // a part up to every CheckpointId token, then the states kept: the parts
  // depend on the ids alone
  start := 0;
  for i := 0 to aCount - 1 do
    if (aIds^[i] = aCtx.fCheckpointId) and (past + i > 0) then
    begin
      if i > start then
      begin
        part := nil;
        if aAllLogits and (aLogits <> nil) then
          part := @aLogits^[start * vocab];
        ForwardPart(aCtx, @aIds^[start], nil, i - start, part, aAllLogits, nil, nil,
          aHead);
        start := i;
      end;
      aCtx.SaveCheckpoint;
    end;
  part := aLogits;
  if aAllLogits and (aLogits <> nil) then
    part := @aLogits^[start * vocab];
  ForwardPart(aCtx, @aIds^[start], nil, aCount - start, part, aAllLogits, nil,
    aNormed, aHead);
end;

procedure TDecoderModel.ForwardPart(aCtx: TDecoderContext; aIds: PIntegerArray;
  aEmbeds: PSingleArray; aCount: PtrInt; aLogits: PSingleArray;
  aAllLogits: boolean; const aOnState: TOnDecoderState; aNormed: PSingleArray;
  aHead: PtrInt);
var
  i, l, n, h, f, qw, p, past, id, rows, at, tail: PtrInt;
  scalar: single;
begin
  if aCtx = nil then
    EInferError.RaiseUtf8('%.Forward: no context', [self]);
  if (aIds <> nil) and (fEmbedSrc = nil) then
    EInferError.RaiseUtf8('%.Forward: no token embedding (ForwardEmbeds only)', [self]);
  // the per-layer inputs are looked up by id: embedding rows alone lack them
  // (on a device too, before its cache changes)
  if (aIds = nil) and (fConfig.PerLayerInput > 0) then
    EInferError.RaiseUtf8('%.ForwardEmbeds: the per-layer inputs need the ' +
      'token ids', [self]);
  // before the cache changes
  if (aLogits <> nil) and (fHead.Data = nil) then
    EInferError.RaiseUtf8('%.Forward: no head for logits (the normed state only)',
      [self]);
  if (aHead < 0) or ((aHead > 0) and (aHead >= HeadCount)) then
    EInferError.RaiseUtf8('%.Forward: no head % (% heads)', [self, aHead, HeadCount]);
  if aCtx.fDevice <> nil then
  begin
    // the keys and values are on a device: computed there
    if aCtx.fDevice.fModel <> self then
      EInferError.RaiseUtf8('%.Forward: a context of % for another model',
        [self, aCtx.fDevice]);
    if Assigned(aOnState) then
      EInferError.RaiseUtf8('%.Forward: no states from %', [self, aCtx.fDevice]);
    if aIds <> nil then
      aCtx.fDevice.Forward(aCtx, aIds, aCount, aLogits, aAllLogits)
    else
      aCtx.fDevice.ForwardEmbeds(aCtx, aEmbeds, aCount, aLogits, aAllLogits,
        aNormed, aHead);
    exit;
  end;
  if aCount <= 0 then
    EInferError.RaiseUtf8('%.Forward: no tokens', [self]);
  past := aCtx.fLength;
  if aCount > fConfig.MaxPositions - past then
    EInferError.RaiseUtf8('%.Forward: % + % tokens exceed the % positions',
      [self, past, aCount, fConfig.MaxPositions]);
  n := aCount;
  h := fConfig.Hidden;
  f := MaxPtrInt(fMaxFfn, MaxPtrInt(fConfig.ExpertIntermediate, fConfig.Experts));
  f := MaxPtrInt(f, MaxPtrInt(LinChannels, fConfig.Layers * fConfig.PerLayerInput));
  qw := MaxPtrInt(2 * fMaxQw, fMaxKvw);
  if n > (High(PtrInt) div SizeOf(single)) div MaxPtrInt(f, MaxPtrInt(h, qw)) then
    EInferError.RaiseUtf8('%.Forward: % tokens too many at once', [self, n]);
  if aIds <> nil then
    for i := 0 to n - 1 do
    begin
      id := aIds^[i];
      if (id < 0) or (id >= fConfig.VocabSize) then
        EInferError.RaiseUtf8('%.Forward: token id % outside the vocabulary', [self, id]);
    end;
  Grow(aCtx, past + n, n);
  aCtx.CheckPart(aIds, n);
  aCtx.fStateOk := false;
  RopeFactors(aCtx, n, past);
  // embeddings: of the ids, or the rows as given
  if aIds <> nil then
    for i := 0 to n - 1 do
      InferRowToF32(fEmbedSrc^.Data, fEmbedSrc^.DType, aIds^[i], h,
        @aCtx.fX[i * h])
  else
    MoveFast(aEmbeds^[0], aCtx.fX[0], n * h * SizeOf(single));
  // Gemma scales the embeddings of ids (rows are taken as given, as
  // transformers takes inputs_embeds)
  if (aIds <> nil) and (fConfig.EmbedScale > 0) then
    for i := 0 to n * h - 1 do
      aCtx.fX[i] := aCtx.fX[i] * fConfig.EmbedScale;
  if Assigned(aOnState) then
    aOnState('embed', pointer(aCtx.fX), n, h);
  if fConfig.PerLayerInput > 0 then
  begin
    PerLayerRows(aCtx, aIds, n);
    if Assigned(aOnState) then
      PerLayerState(aCtx, n, aOnState);
  end;
  // the layers of the shared tail store nothing: a prompt needs them only for
  // the rows it outputs - the last one alone, at its own position, or none
  // without logits (unless every row, the states or the routes are asked for)
  tail := fConfig.Layers;
  if (n > 1) and not aAllLogits and not Assigned(aOnState) and
     (fRouteTape = nil) then
    tail := fSharedTail;
  rows := n;
  at := past;
  aCtx.fTailRows := 0;
  for l := 0 to fConfig.Layers - 1 do
  begin
    if l = tail then
    begin
      if (aLogits = nil) and (aNormed = nil) then
        break;
      // the last row to row 0: the state, the embedding the per-layer inputs
      // project, the table rows of every tail layer ([l, n - 1] to [l, 0],
      // ascending: no row is overwritten before it is read), and both rotary
      // sets of its position
      MoveFast(aCtx.fX[(n - 1) * h], aCtx.fX[0], h * SizeOf(single));
      p := fConfig.PerLayerInput;
      if p > 0 then
      begin
        MoveFast(aCtx.fX0[(n - 1) * h], aCtx.fX0[0], h * SizeOf(single));
        for i := tail to fConfig.Layers - 1 do
          MoveFast(aCtx.fPleTok[(i * n + n - 1) * p], aCtx.fPleTok[i * p],
            p * SizeOf(single));
      end;
      rows := 1;
      at := past + n - 1;
      RopeFactors(aCtx, 1, at);
    end;
    if l >= fSharedTail then
      aCtx.fTailRows := rows;
    case fConfig.Spec[l].Mixer of
      dmAttention:
        AttentionBlock(aCtx, l, rows, at, aOnState);
      dmDeltaNet:
        DeltaNetBlock(aCtx, l, rows, at, aOnState);
    end;
    case fConfig.Spec[l].Ffn of
      dfDense:
        DenseBlock(aCtx, l, rows, aOnState);
      dfMoe:
        MoeBlock(aCtx, l, rows, aOnState);
      dfDenseMoe:
        DenseMoeBlock(aCtx, l, rows, aOnState);
    end;
    // Gemma 4 E2B / E4B: the per-layer input gated in, before the scalar
    if fConfig.PerLayerInput > 0 then
      PerLayerBlock(aCtx, l, rows);
    // Gemma: the whole state times the scalar of the layer (0 too)
    if fLayer[l].Scalar <> nil then
    begin
      scalar := fLayer[l].Scalar^[0];
      for i := 0 to rows * h - 1 do
        aCtx.fX[i] := aCtx.fX[i] * scalar;
    end;
    if Assigned(aOnState) then
      aOnState(LayerName(l), pointer(aCtx.fX), rows, h);
  end;
  if aIds <> nil then
    MoveFast(aIds^[0], aCtx.fIds[past], n * SizeOf(integer))
  else
    FillCharFast(aCtx.fIds[past], n * SizeOf(integer), $ff); // -1: no id
  aCtx.fLength := past + n;
  aCtx.fStateOk := true;
  if (aLogits = nil) and (aNormed = nil) and not Assigned(aOnState) then
    exit;
  // rows: 1 after the shared tail ran for the last row alone
  fBackend.RmsNorm(pointer(aCtx.fX), rows, h, fNorm, fConfig.RmsEps,
    pointer(aCtx.fH));
  if Assigned(aOnState) then
    aOnState('norm', pointer(aCtx.fH), rows, h);
  if aNormed <> nil then
    MoveFast(aCtx.fH[(rows - 1) * h], aNormed^[0], h * SizeOf(single));
  if aLogits = nil then
    exit;
  if aAllLogits then
    fBackend.Linear(pointer(aCtx.fH), n, h, HeadOf(aHead), fConfig.VocabSize, nil,
      aLogits)
  else
    fBackend.Linear(@aCtx.fH[(rows - 1) * h], 1, h, HeadOf(aHead),
      fConfig.VocabSize, nil, aLogits);
  if fConfig.LogitSoftcap > 0 then
    if aAllLogits then
      InferSoftcap(aLogits, n * fConfig.VocabSize, fConfig.LogitSoftcap)
    else
      InferSoftcap(aLogits, fConfig.VocabSize, fConfig.LogitSoftcap);
end;

function TDecoderModel.Reuse(aCtx: TDecoderContext; aIds: PIntegerArray;
  aCount: PtrInt): PtrInt;
begin
  if aCtx = nil then
    EInferError.RaiseUtf8('%.Reuse: no context', [self]);
  if aCtx.fDevice <> nil then
  begin
    if aCtx.fDevice.fModel <> self then
      EInferError.RaiseUtf8('%.Reuse: a context of % for another model',
        [self, aCtx.fDevice]);
    result := aCtx.fDevice.Reuse(aCtx, aIds, aCount);
    exit;
  end;
  result := 0;
  if (aCtx.fOwner = fSerial) and (aCount > 0) then
    result := aCtx.Usable(aIds, aCount - 1);
  aCtx.Truncate(result);
end;

function TDecoderModel.Greedy(aCtx: TDecoderContext; const aPrompt: array of integer;
  aMaxNew: PtrInt; const aStop: array of integer): TIntegerDynArray;
var
  logits: TSingleDynArray;
  n, i, next: PtrInt;
  id: integer;
  stop: boolean;
begin
  result := nil;
  if length(aPrompt) = 0 then
    EInferError.RaiseUtf8('%.Greedy: empty prompt', [self]);
  if aMaxNew <= 0 then
    EInferError.RaiseUtf8('%.Greedy: % new tokens', [self, aMaxNew]);
  SetLength(logits, fConfig.VocabSize);
  Forward(aCtx, @aPrompt[0], length(aPrompt), pointer(logits));
  SetLength(result, aMaxNew);
  n := 0;
  repeat
    next := InferArgMax(pointer(logits), fConfig.VocabSize);
    result[n] := next;
    inc(n);
    stop := n = aMaxNew;
    for i := 0 to high(aStop) do
      if aStop[i] = next then
        stop := true;
    // every returned token enters the cache, so a conversation can go on;
    // only a full context leaves the last one out
    if aCtx.fLength >= fConfig.MaxPositions then
      break;
    id := next;
    if stop then
      Forward(aCtx, @id, 1, nil)
    else
      Forward(aCtx, @id, 1, pointer(logits));
  until stop;
  SetLength(result, n);
end;


{ registration }

var
  DecoderClasses: array of TDecoderModelClass;

procedure RegisterDecoderModel(aClass: TDecoderModelClass);
var
  n: PtrInt;
begin
  if aClass = nil then
    exit;
  n := length(DecoderClasses);
  SetLength(DecoderClasses, n + 1);
  DecoderClasses[n] := aClass;
end;

function DecoderModelClass(const aModelType: RawUtf8): TDecoderModelClass;
var
  i: PtrInt;
begin
  for i := 0 to high(DecoderClasses) do
  begin
    result := DecoderClasses[i];
    if result.ModelType = aModelType then
      exit;
  end;
  result := nil;
end;

function DecoderModelClassOfArchitecture(const aArchitecture: RawUtf8): TDecoderModelClass;
var
  i: PtrInt;
begin
  for i := 0 to high(DecoderClasses) do
  begin
    result := DecoderClasses[i];
    if result.Architecture = aArchitecture then
      exit;
  end;
  result := nil;
end;

function DecoderModelClassOfFolder(const aFolder: TFileName): TDecoderModelClass;
var
  doc: TDocVariantData;
  fn: TFileName;
begin
  fn := IncludeTrailingPathDelimiter(aFolder) + 'config.json';
  if not doc.InitJsonFromFile(fn, JSON_FAST_FLOAT) then
    EInferError.RaiseUtf8('DecoderModelClassOfFolder: cannot read %', [fn]);
  result := DecoderModelClass(doc.U['model_type']);
  if result = nil then
    EInferError.RaiseUtf8('DecoderModelClassOfFolder: model_type "%" of % is ' +
      'not supported', [doc.U['model_type'], fn]);
end;

function DecoderCacheRows(aCapacity, aTokens, aReserve,
  aMaxPositions: PtrInt): PtrInt;
begin
  result := aCapacity * 2;
  if result < aTokens + aTokens shr 2 then
    result := aTokens + aTokens shr 2;
  if result < aReserve then
    result := aReserve;
  if result < DECODER_MIN_CACHE then
    result := DECODER_MIN_CACHE;
  if result > aMaxPositions then
    result := aMaxPositions;
end;

function NewDecoderModel(const aFolder: TFileName; aBackend: TInferBackend;
  aWeights: TInferDType): TDecoderModel;
begin
  result := DecoderModelClassOfFolder(aFolder).Create(aFolder, aBackend, aWeights);
end;

function NewDecoderModelFromGguf(const aFileName: TFileName;
  aBackend: TInferBackend): TDecoderModel;
var
  gguf: TGgufFile;
  arch: RawUtf8;
  c: TDecoderModelClass;
begin
  // the file is mapped twice: once for its architecture, once by the family
  gguf := TGgufFile.Create(aFileName);
  try
    arch := gguf.Str('general.architecture');
  finally
    gguf.Free;
  end;
  c := DecoderModelClassOfArchitecture(arch);
  if c = nil then
    EInferError.RaiseUtf8('NewDecoderModelFromGguf: architecture "%" of % is ' +
      'not supported', [arch, aFileName]);
  result := c.CreateFromGguf(aFileName, aBackend);
end;

end.
