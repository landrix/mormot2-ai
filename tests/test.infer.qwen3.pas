/// tests for the Qwen3 decoder of the native inference engine (phase 2b, 2c)
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - 2b: every state and the logits against tests/data/infer-ref/tiny-qwen3
//   (committed, BF16 weights) and tests/data/infer-ref/qwen3 (Qwen3-0.6B, FP32)
// - 2c, the gate of phase 2: greedy continuations token-identical to
//   transformers; the KV cache gives the same logits as a full forward pass
// - the real model needs vendor/models/qwen3-0.6b (or $LAI_QWEN3_DIR) and a
//   64-bit process; it says SKIP otherwise, LAI_REQUIRE_MODEL=1 makes that a
//   failure
unit test.infer.qwen3;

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
  mormot.ai.infer.loader.safetensors,
  mormot.ai.infer.loader.gguf,
  mormot.ai.infer.backend,
  mormot.ai.infer.backend.cpu,
  mormot.ai.infer.kernels,
  mormot.ai.infer.decoder,
  mormot.ai.infer.model.qwen3,
  mormot.ai.infer.model.gptoss,
  mormot.ai.infer.model.gemma4,
  mormot.ai.infer.sampler,
  test.infer.ref,
  test.infer.fast,
  test.infer.bpe;

type
  /// what the decoder tests share: both CPU backends, the states of a Forward
  // kept by name, the comparisons against a reference
  TTestInferDecoder = class(TSynTestCase)
  protected
    fCpu: TInferCpuBackend;
    fFast: TInferCpuFastBackend;
    fNames: TRawUtf8DynArray;
    fStates: array of TSingleDynArray;
    procedure Setup; override;
    procedure CleanUp; override;
    /// the cases of a real model's reference on aModel (case<aFirst> ..
    // case<aCases - 1>, last rows): the last row of every state, the logits,
    // greedy (a step may differ only where the reference itself was less than
    // 1 sure)
    procedure CheckLastRows(aModel: TDecoderModel; aRef: TInferRefSet;
      const aLabel: RawUtf8; aStateCos, aCos, aMaxAbs: double; aCases: PtrInt = 4;
      aFirst: PtrInt = 0; aSure: double = 1);
    /// TOnQwen3State: copy every state, the model reuses its buffers
    procedure KeepState(const aName: RawUtf8; aValues: PSingleArray;
      aRows, aCols: PtrInt);
    function State(const aName: RawUtf8): PSingleArray;
    /// forward <aPrefix>.ids from an empty cache and compare every kept state
    procedure CheckStates(aModel: TDecoderModel; aRef: TInferRefSet;
      const aPrefix: RawUtf8; aAtol, aRtol: double; aAllLogits: boolean);
  end;

  /// phase 2b and 2c: the Qwen3 decoder against the references
  TTestInferQwen3 = class(TTestInferDecoder)
  protected
    fItemThread: array of TThreadID; // the thread of each item of ThreadItem
    procedure CheckArgMaxRandom;
    /// one item of RunItems in LoadOnAllCores: 1 ms, its thread noted
    procedure ThreadItem(aItem: integer);
    /// the real model folder, '' (and SKIP or a failure) when absent
    function RealModel: TFileName;
    /// the tiny Qwen3 quantized to aType: Exact = the scalar reference bit for
    // bit, the float path within aFloatTol, both against FP32 within aRefTol
    procedure TinyQuantized(aType: TInferDType; aFloatTol, aRefTol, aRefCos: double);
    /// Qwen3-0.6B quantized to aType against the FP32 reference: last logits
    // within aCos / aMaxAbs, greedy equal up to a step the reference was less
    // than aMargin sure of
    // - aGguf: the model from that file instead of quantized at load
    // - aRefName / aFolder: another model's reference and folder (Qwen2.5)
    // - aToolCos > 0: the bound of the logits cosine of the chat_tool prompt
    // instead of aCos
    procedure Qwen3Quantized(aType: TInferDType; aCos, aMaxAbs, aMargin: double;
      const aGguf: TFileName = ''; const aRefName: RawUtf8 = 'qwen3';
      const aFolder: TFileName = ''; aToolCos: double = 0;
      aKvF16: boolean = false; aToolMaxAbs: double = 0);
    /// the folder of Qwen2.5-0.5B-Instruct, '' (SKIP, or a failure with
    // LAI_REQUIRE_MODEL=1) when absent or in a 32-bit process
    function Qwen25Folder: TFileName;
    /// D6b: aModel (gemma-4-26B-A4B-it) given the router choices of the
    // reference: the states and logits of every case, and how often the
    // engine would have chosen otherwise
    procedure Gemma4RoutesReplayed(aModel: TDecoderModel; aRef: TInferRefSet);
  published
    /// the tiny Qwen3 (BF16 weights): every state and all logits
    procedure TinyForwardMatchesReference;
    /// token by token through the KV cache = one forward pass, bit for bit
    procedure TinyCacheEqualsFullPass;
    /// the tiny greedy continuations are token-identical
    procedure TinyGreedyMatchesReference;
    /// wrong input and foreign configurations are refused
    procedure RefusesBadInput;
    /// 300 tokens: the cache grows with rows in it and stays bit-identical
    // to one pass
    procedure TinyLongContext;
    /// the size of a KV cache: DecoderCacheRows, Reserve and Capacity
    procedure TinyCacheReserve;
    /// the context limit, Greedy edge cases, a context bound to its model
    procedure TinyLimitsAndContexts;
    /// Reuse: a cached prompt prefix gives the logits of a fresh pass, bit for
    // bit, on both backends and with Q8_0; Truncate, Id, another model
    procedure TinyPromptReuse;
    /// a model with its own lm_head (tie_word_embeddings false)
    procedure TinyUntiedHead;
    /// InferArgMax: ties, NaN, signs, -0, denormals, random bit patterns
    procedure ArgMaxTiesAndNan;
    /// Qwen3-0.6B: states of two prompts, last logits of all
    procedure Qwen3ForwardMatchesReference;
    /// Qwen3-0.6B: greedy continuations token-identical (the phase 2 gate)
    procedure Qwen3GreedyMatchesReference;
    /// the tiny Qwen3 with Q8_0 matrices: Exact = the scalar reference bit for
    // bit, the float path and the reference within a tolerance
    procedure TinyQ8;
    /// Qwen3-0.6B with Q8_0 matrices against the FP32 reference (phase 3):
    // logits within a tolerance, greedy equal up to the first near tie
    procedure Qwen3Q8AgainstReference;
    /// the tiny Qwen3 with Q4_0 layers (and a Q8_0 head)
    procedure TinyQ4;
    /// Qwen3-0.6B with Q4_0 layers against the FP32 reference
    procedure Qwen3Q4AgainstReference;
    /// the tiny Qwen3 from GGUF files: settings, matrices byte for byte like
    // ours, logits, F16 and an untied head, damaged files refused
    procedure TinyGguf;
    /// D5e: the weights converted at load on the threads of the fast backend
    // (Backend.RunItems) - byte for byte those of one thread, in F32, Q8_0 and
    // Q4_0 and from an F16 GGUF; a NaN still refused by name
    procedure LoadOnAllCores;
    /// Qwen's own Q8_0 GGUF of Qwen3-0.6B: every matrix our bytes, the Q8_0 gate
    procedure Qwen3Gguf;
    /// a Q4_K_M GGUF of Qwen3-0.6B (Q4_K and Q6_K matrices) against FP32
    procedure Qwen3GgufQ4KM;
    /// a pure Q5_1 GGUF of Qwen3-0.6B (tools/infer-ref/quantize_q5_1.py from
    // the BF16 weights) against FP32
    procedure Qwen3GgufQ51;
    /// the decoder families: registration, NewDecoderModel by model_type and
    // architecture, the kind of every layer, foreign families refused
    procedure DecoderFamilies;
    /// tiny Qwen3-MoE: every state, the cache, greedy, unnormed top-k weights
    procedure TinyMoeMatchesReference;
    /// tiny Qwen3-MoE in Q8_0 and from GGUF with 3-D expert tensors
    procedure TinyMoeQuantized;
    /// Qwen3-MoE settings refused
    procedure TinyMoeRefused;
    /// TDecoderRouteTape: a run replaying the recorded choice of the same
    // tokens gives the same bits and no differing choice; the choice of other
    // tokens differs (with a gap) and changes the logits; nothing left to
    // replay raises
    procedure RouteTapeReplays;
    /// D1b, the tiny Qwen2 (bias on Q, K, V, no head norm, head_dim = hidden /
    // heads): every state, greedy; from GGUF (no key_length); a file without
    // a bias refused
    procedure TinyQwen2MatchesReference;
    /// Qwen2.5-0.5B-Instruct in FP32: states, last logits, greedy identical
    procedure Qwen25MatchesReference;
    /// Qwen's own GGUF of Qwen2.5-0.5B-Instruct: Q8_0 against FP32; its
    // Q4_K_M (mostly Q5_0: hidden 896 is no multiple of 256) against Qwen's
    // Q8_0 file and FP32
    procedure Qwen25Gguf;
    /// D4, sliding window and NoPE: tiny SmolLM3 (every combination of window
    // and rotary positions) and a tiny Qwen3 with use_sliding_window - every
    // state and greedy continuations that wrap the window
    procedure SlidingWindowMatchesReference;
    /// D4 gate: the sliding cache gives the bits of a full cache in every
    // chunk size, wrapping many times, keeping twice the window; a branch
    // after every length gives the bits of computing it again (Truncate where
    // Restorable, Reuse from scratch where not)
    procedure SlidingWindowCache;
    /// the KV cache in halves (TDecoderModel.KvF16, backlog B22 2c): token by
    // token = the full pass bit for bit, close to the singles, the format
    // taken by an empty context and kept by a filled one, not taken on the
    // reference backend, a value beyond the halves refused
    procedure KvF16Cache;
    /// Qwen3-0.6B Q8_0 with the KV cache in halves: the gate of Qwen3Q8 against
    // the reference, and close to the same model with singles
    procedure Qwen3Q8KvF16;
    /// D4: the layer kinds derived from config.json as transformers does, and
    // the settings refused
    procedure SlidingWindowConfig;
    /// B14: embedding rows in place of ids (ForwardEmbeds) - the rows of Embed
    // give the bits of the ids, mixed with ids over chunks; no id in the cache
    // there, so Reuse stops at the first row
    procedure EmbeddingRows;
    /// B14: a decoder as one stack of a larger checkpoint (CreateStack) - the
    // settings from an object of config.json, the tensors under a prefix, its
    // own head, no embedding; the bits of the plain model; bad stacks refused
    // - D5e: no head either - the normed last row (aNormed) only, logits
    // refused before the cache changes
    procedure StackFromCheckpoint;
    /// B18: a stack with several heads (CreateStack with a list) -
    // ForwardEmbeds picks one per call on the same context: tiny-qwen3's
    // head and its negation (stack/outer.head2.weight) give the logits and
    // their negation, an unknown head refused before the cache changes
    procedure StackWithHeads;
    /// B14: the talker and the code predictor of Qwen3-TTS-12Hz-0.6B-CustomVoice
    // fed with embedding rows, against PyTorch (flydev's qwen3-tts-lm
    // reference): every talker state and its logits, the 15 logit rows and
    // greedy codes of the predictor - skipped without the model
    procedure Qwen3TtsStacks;
    /// D5: tiny gpt-oss against transformers - YaRN factors, sinks, biases,
    // clamped SwiGLU: every state, the cache, greedy continuations
    procedure GptOssMatchesReference;
    /// D5: gpt-oss quantized to Q8_0 at load, and on the fast backend
    procedure GptOssQuantized;
    /// D5: the settings of a gpt-oss config.json - defaults, the transformers
    // 4 form, the YaRN variants, refusals
    procedure GptOssConfig;
    /// D5b: tiny gpt-oss with MXFP4 experts in two files and an index -
    // the repacked experts equal transformers' values, the states within the
    // error of Q8_0 activations, refusals of the quantization settings and
    // of exponents beyond the exact range
    procedure GptOssMxfp4;
    /// D5b: gpt-oss-20b (MXFP4 experts, three files) against transformers in
    // float32 - the last row of every state, the logits, greedy - skipped
    // without vendor/models/gpt-oss-20b
    procedure GptOss20b;
    /// D5b2: tiny gpt-oss as GGUF (llama.cpp's converter layout) - the same
    // settings, the same expert bytes and bit for bit the same logits as the
    // safetensors folder, Q8_0 matrices within tolerance, refusals
    procedure GptOssGguf;
    /// D6a: tiny Gemma 4 against transformers - heads of two shapes, K = V,
    // both rotary sets, the norms around both blocks, GeGLU, the dense block
    // beside the experts, layer scalars, the soft cap: every state, the
    // cache, greedy; a dense model from the default layer types and rope
    procedure Gemma4MatchesReference;
    /// point 9: every TGemma4Variant changes the logits of the model it comes
    // from - the device tests compare a variant on both sides, which could not
    // see a flag both of them ignore
    procedure Gemma4VariantsDiffer;
    /// D6a: tiny Gemma 4 quantized to Q8_0 and Q4_0 at load, and on the fast
    // backend
    procedure Gemma4Quantized;
    /// D6a: the settings of a Gemma 4 config.json refused
    procedure Gemma4Refused;
    /// 8a: tiny Gemma 4 in the form of E2B / E4B against transformers - the
    // per-layer inputs, the shared KV layers (also in a layout a GGUF file is
    // refused with), the double-wide MLP: every state, greedy, the cache in
    // chunks against every key kept (also fast and in halves), going back
    procedure Gemma4PerLayerMatchesReference;
    /// 8c: the shared tail of E2B / E4B (layers that store no keys) for the
    // last row alone, or skipped without logits - the bits of every row
    // computed, the caches alike, on the reference and the fast backend and
    // with halves
    procedure Gemma4SharedTail;
    /// 8c: the normed last row (aNormed of ForwardEmbeds) through the shared
    // tail - tiny-gemma4 without per-layer inputs, two shared layers: the
    // bits of all rows, with and without the head, the tail for one row
    procedure Gemma4SharedTailEmbeds;
    /// 8a: the same as GGUF - BF16 the logits of the folder, Q8_0 with its
    // projection in BF16 near Q8_0 at load; a file in another layout of the
    // shared sources than the published ones refused; the stale K, V and K norm of shared layers loaded past
    // (as the Q8_0 E2B file of ggml-org has them), one of another shape refused
    procedure Gemma4PerLayerGguf;
    /// D6b: google/gemma-4-26B-A4B-it, gemma-4-31B-it and gemma-4-12B-it from
    // their safetensors in Q8_0 against transformers (the last row of every
    // state, the logits, greedy) - only where the folders were put
    procedure Gemma4Checkpoints;
    /// D6d: both tiny Gemma 4 as GGUF (llama.cpp's converter layout) - the
    // settings of the folder, BF16 its logits (the epsilon as float32), Q8_0
    // every weight the bytes of Q8_0 at load
    procedure Gemma4TinyGguf;
    /// D6d: the damaged tiny GGUF files, each refused by its own check; a full
    // head of 44 with 15 rotating pairs keeps its count
    procedure Gemma4GgufRefused;
    /// D6d: ggml-org/gemma-4-26B-A4B-it-GGUF, gemma-4-31B-it-GGUF and
    // gemma-4-12B-it-GGUF (Q8_0) against the references of D6b - only where
    // the files were put
    procedure Gemma4GgufCheckpoints;
  end;

const
  /// the folder of Qwen3-TTS-12Hz-0.6B-CustomVoice under vendor/models
  TTS_MODEL = 'qwen3-tts-12hz-0.6b-customvoice';

/// the folder of Qwen3-TTS-12Hz-0.6B-CustomVoice (with a trailing delimiter),
// '' when absent
function TtsFolder: TFileName;

/// the talker of Qwen3-TTS (28 layers, codec embedding, codec head)
function NewTtsTalker(const aFolder: TFileName; aBackend: TInferBackend): TQwen3Model;

/// the code predictor of Qwen3-TTS (5 layers, no embedding, head of group 0)
function NewTtsPredictor(const aFolder: TFileName; aBackend: TInferBackend): TQwen3Model;

/// B18: Qwen3-TTS's code predictor with its 15 heads, one per code group
// (ForwardEmbeds aHead = g)
function NewTtsPredictorHeads(const aFolder: TFileName;
  aBackend: TInferBackend): TQwen3Model;

/// B18: tiny-qwen3/stack without an embedding, with the heads
// outer.head.weight and outer.head2.weight (its negation)
function NewStackTwoHeads(const aStackDir: TFileName;
  aBackend: TInferBackend): TQwen3Model;

/// B18: the count of aCount values where aNeg is not -aPos
function NegatedMisses(aPos, aNeg: PSingleArray; aCount: PtrInt): PtrInt;

/// true when config.json and model.safetensors in aFolder have the sha256 of
// the manifest of aRef (model.files)
function TtsFilesMatch(const aFolder: TFileName; aRef: TInferRefSet;
  out aWhy: RawUtf8): boolean;

/// the greedy tokens of aPrefix against the reference: the first differing
// step, -1 when all agree; aMargin receives the reference top-2 margin there
function GreedyDiff(const aMine: TIntegerDynArray; aRef: TInferRefSet;
  const aPrefix: RawUtf8; out aMargin: double; out aDetail: RawUtf8): PtrInt;

/// the rotary factors of positions 0..63 of aModel against <aName>.cos and
// <aName>.sin of aRef: within one float32 step of the reference's cosf/sinf
function RotaryMatches(aModel: TDecoderModel; aRef: TInferRefSet;
  const aName: RawUtf8; out aWhy: RawUtf8): boolean;

/// the cases of a real model's reference (case0 .. case3) on aModel with a
// Device set: the logits of the last position against the reference (cosine at
// least aCos, no value off by more than aMaxAbs), greedy (a step may differ
// only where the reference itself was less than 1 sure), the time of each
// prompt and of each continuation on the console
procedure CheckDeviceCases(aTest: TSynTestCase; aModel: TDecoderModel;
  aRef: TInferRefSet; const aLabel: RawUtf8; aCos, aMaxAbs: double);

/// the prompts of a reference (case0 .. case3) on aModel twice - with
// aDevice and on its CPU backend (Device nil) - and the logits of the last
// position compared (cosine at least aCos, no value off by more than aMaxAbs):
// for a file whose own reference does not exist (Gemma 4 QAT Q4_0, backlog
// B2); aModel.Device is nil afterwards
procedure CheckDeviceAgainstCpu(aTest: TSynTestCase; aModel: TDecoderModel;
  aDevice: TDecoderDevice; aRef: TInferRefSet; const aLabel: RawUtf8;
  aCos, aMaxAbs: double);

type
  /// a layout no published model has, made of a loaded tiny Gemma 4 (backlog
  // point 9): gvNoSandwich - no norm of the attention output (a dfDenseMoe
  // block keeps the norm of its sum); gvExpertsOnly - every block experts
  // alone (MoeBlock: no FfnNorm); gvNoRope - the layers of the second rotary
  // set without rotary positions, their heads of their own width
  TGemma4Variant = (gvNoSandwich, gvExpertsOnly, gvNoRope);

/// the model of aFolder on aBackend (F32), changed to aVariant after loading -
// every tensor read as the file has it - and its config checked again (the
// state derived from it computed anew)
function Gemma4VariantModel(const aFolder: TFileName; aBackend: TInferBackend;
  aVariant: TGemma4Variant): TDecoderModel;

/// aDoc.D[aName] := aValue - which FPC 3.2.4 on aarch64-darwin compiles to
// store 0 (TDocVariantData.SetDoubleByName): through a variant instead
procedure SetFloat(var aDoc: TDocVariantData; const aName: RawUtf8; aValue: double);


implementation

type
  /// access to the protected CheckBlockScales
  TDecoderModelAccess = class(TDecoderModel);

function Gemma4VariantModel(const aFolder: TFileName; aBackend: TInferBackend;
  aVariant: TGemma4Variant): TDecoderModel;
var
  a: TDecoderModelAccess;
  l, changed: PtrInt;
begin
  result := NewDecoderModel(aFolder, aBackend);
  try
    a := TDecoderModelAccess(result);
    // a variant which changes nothing would test the model as loaded
    changed := 0;
    case aVariant of
      gvNoSandwich:
        if a.fConfig.SandwichNorm then
        begin
          a.fConfig.SandwichNorm := false;
          changed := 1;
        end;
      gvExpertsOnly:
        for l := 0 to high(a.fConfig.Spec) do
          if a.fConfig.Spec[l].Ffn <> dfMoe then
          begin
            a.fConfig.Spec[l].Ffn := dfMoe;
            inc(changed);
          end;
      gvNoRope:
        for l := 0 to high(a.fConfig.Spec) do
          if a.fConfig.Spec[l].Rope2 then
          begin
            a.fConfig.Spec[l].Rope2 := false;
            a.fConfig.Spec[l].NoRope := true;
            inc(changed);
          end;
    end;
    if changed = 0 then
      EInferError.RaiseUtf8('Gemma4VariantModel(%): % changes nothing',
        [aFolder, ord(aVariant)]);
    a.CheckConfig(aFolder);
    // the config as checked again has the variant
    changed := 0;
    case aVariant of
      gvNoSandwich:
        if result.Config.SandwichNorm then
          changed := 1;
      gvExpertsOnly:
        for l := 0 to high(result.Config.Spec) do
          if result.Config.Spec[l].Ffn <> dfMoe then
            inc(changed);
      gvNoRope:
        begin
          for l := 0 to high(result.Config.Spec) do
            if result.Config.Spec[l].Rope2 then
              inc(changed);
          if result.Rope2HeadDim <> 0 then
            inc(changed);
        end;
    end;
    if changed <> 0 then
      EInferError.RaiseUtf8('Gemma4VariantModel(%): % not in the checked config',
        [aFolder, ord(aVariant)]);
  except
    FreeAndNil(result);
    raise;
  end;
end;

/// two Q5_1 blocks, the second with the half bits aD and aM, through the
// scale check of aModel: true when it refuses them as no finite number
function Q51ScaleRefused(aModel: TDecoderModel; aD, aM: word): boolean;
var
  blk: array[0..1] of TInferBlockQ5_1;
  t: TInferTensor;
begin
  FillChar(blk, SizeOf(blk), 0);
  blk[0].d := $3c00;
  blk[0].m := $bc00;
  blk[1].d := aD;
  blk[1].m := aM;
  t.Name := 'q51';
  t.DType := idtQ5_1;
  t.Shape := nil;
  t.Count := 64;
  t.Bytes := SizeOf(blk);
  t.Data := @blk;
  result := false;
  try
    TDecoderModelAccess(aModel).CheckBlockScales(@t, 'q51');
  except
    on E: EInferError do
      result := PosEx('no finite number', StringToUtf8(E.Message)) > 0;
  end;
end;

{ TTestInferDecoder }

procedure TTestInferDecoder.Setup;
begin
  fCpu := TInferCpuBackend.Create;
  fFast := TInferCpuFastBackend.Create;
end;

procedure TTestInferDecoder.CleanUp;
begin
  FreeAndNil(fFast); // re-entrant, as mORMot requires
  FreeAndNil(fCpu);
end;

procedure TTestInferDecoder.KeepState(const aName: RawUtf8; aValues: PSingleArray;
  aRows, aCols: PtrInt);
var
  n: PtrInt;
begin
  n := length(fNames);
  SetLength(fNames, n + 1);
  SetLength(fStates, n + 1);
  fNames[n] := aName;
  SetLength(fStates[n], aRows * aCols);
  MoveFast(aValues^, fStates[n][0], aRows * aCols * SizeOf(single));
end;

function TTestInferDecoder.State(const aName: RawUtf8): PSingleArray;
var
  i: PtrInt;
begin
  for i := 0 to high(fNames) do
    if fNames[i] = aName then
    begin
      result := pointer(fStates[i]);
      exit;
    end;
  result := nil;
end;

procedure TTestInferDecoder.CheckStates(aModel: TDecoderModel; aRef: TInferRefSet;
  const aPrefix: RawUtf8; aAtol, aRtol: double; aAllLogits: boolean);
var
  ctx: TQwen3Context;
  ids, n, i, count, vocab: PtrInt;
  idp: PIntegerArray;
  logits: TSingleDynArray;
  ref, mine: PSingleArray;
  cmp: TInferCompare;
  t: PInferRefTensor;
  name: RawUtf8;
begin
  fNames := nil;
  fStates := nil;
  idp := aRef.I32(aPrefix + '.ids', ids);
  vocab := aModel.Config.VocabSize;
  if aAllLogits then
    SetLength(logits, ids * vocab)
  else
    SetLength(logits, vocab);
  ctx := aModel.NewContext;
  try
    aModel.Forward(ctx, idp, ids, pointer(logits), aAllLogits, KeepState);
    CheckEqual(ctx.Length, ids, 'tokens cached');
  finally
    ctx.Free;
  end;
  for i := 0 to high(aRef.Tensors) do
  begin
    t := @aRef.Tensors[i];
    if copy(t^.Name, 1, length(aPrefix) + 1) <> aPrefix + '.' then
      continue;
    name := copy(t^.Name, length(aPrefix) + 2, maxInt);
    if (name = 'ids') or (name = 'greedy') or (name = 'greedy_margin') or
       (name = 'logits_steps') then
      continue;
    ref := aRef.F32(t^.Name, n);
    if name = 'logits' then
      mine := pointer(logits)
    else if name = 'logits_last' then
      mine := pointer(logits)
    else
      mine := State(name);
    if CheckFailed(mine <> nil, Utf8ToString(aPrefix + ' has no state ' + name)) then
      continue;
    count := n;
    cmp := InferCompare(mine, ref, count, aAtol, aRtol);
    CheckUtf8(InferCompareOk(cmp), '%.%: %', [aPrefix, name, InferCompareText(cmp)]);
    if (name = 'logits') or (name = 'logits_last') or (name = 'norm') then
      AddConsole(FormatString('%.%: %', [aPrefix, name, InferCompareText(cmp)]));
  end;
end;

procedure TTestInferQwen3.TinyForwardMatchesReference;
var
  dir: TFileName;
  ref: TInferRefSet;
  model: TQwen3Model;
  k: integer;
begin
  dir := FindInferRefDir('tiny-qwen3');
  if CheckFailed(dir <> '', 'tiny-qwen3 found') then
    exit;
  ref := TInferRefSet.CreateFromFolder(dir);
  model := nil;
  try
    model := TQwen3Model.Create(dir, fCpu);
    CheckEqual(model.Config.HeadDim, 32, 'head_dim from the configuration');
    CheckEqual(model.Config.KvHeads, 2, 'grouped-query attention');
    Check(model.Config.TiedEmbeddings, 'tied embeddings');
    for k := 0 to 2 do
      CheckStates(model, ref, FormatUtf8('case%', [k]), 2e-6, 2e-5, true);
  finally
    model.Free;
    ref.Free;
  end;
end;

procedure TTestInferQwen3.TinyCacheEqualsFullPass;
var
  dir: TFileName;
  ref: TInferRefSet;
  model: TQwen3Model;
  full, step: TQwen3Context;
  ids: PIntegerArray;
  n, i, v, vocab: PtrInt;
  all, one: TSingleDynArray;
  same: boolean;
begin
  dir := FindInferRefDir('tiny-qwen3');
  if CheckFailed(dir <> '', 'tiny-qwen3 found') then
    exit;
  ref := TInferRefSet.CreateFromFolder(dir);
  model := nil;
  full := nil;
  step := nil;
  try
    model := TQwen3Model.Create(dir, fCpu);
    vocab := model.Config.VocabSize;
    ids := ref.I32('case2.ids', n);
    full := model.NewContext;
    step := model.NewContext;
    SetLength(all, n * vocab);
    SetLength(one, vocab);
    model.Forward(full, ids, n, pointer(all), true);
    same := true;
    for i := 0 to n - 1 do
    begin
      // one token at a time: the earlier ones come from the KV cache
      model.Forward(step, @ids^[i], 1, pointer(one));
      for v := 0 to vocab - 1 do
        if PCardinal(@one[v])^ <> PCardinal(@all[i * vocab + v])^ then
          same := false;
    end;
    Check(same, 'cached logits bit-identical to the full pass');
    CheckEqual(step.Length, n, 'cache length');
    // the same context, reset: the same result again
    step.Reset;
    model.Forward(step, ids, n, pointer(one));
    same := CompareMem(pointer(one), @all[(n - 1) * vocab], vocab * SizeOf(single));
    Check(same, 'context reused after Reset');
    // prefill in two chunks
    step.Reset;
    model.Forward(step, ids, 4, nil);
    model.Forward(step, @ids^[4], n - 4, pointer(one));
    same := CompareMem(pointer(one), @all[(n - 1) * vocab], vocab * SizeOf(single));
    Check(same, 'prefill in two chunks');
  finally
    step.Free;
    full.Free;
    model.Free;
    ref.Free;
  end;
end;

/// ids as text, for messages
function IdsOf(const aIds: TIntegerDynArray): RawUtf8;
var
  i: PtrInt;
begin
  result := '';
  for i := 0 to high(aIds) do
    result := result + Int32ToUtf8(aIds[i]) + ' ';
end;

function GreedyDiff(const aMine: TIntegerDynArray; aRef: TInferRefSet;
  const aPrefix: RawUtf8; out aMargin: double; out aDetail: RawUtf8): PtrInt;
var
  want: PIntegerArray;
  margins: PSingleArray;
  n, m, i: PtrInt;
begin
  want := aRef.I32(aPrefix + '.greedy', n);
  margins := aRef.F32(aPrefix + '.greedy_margin', m);
  aMargin := 0;
  result := -1;
  for i := 0 to n - 1 do
    if (i >= length(aMine)) or (aMine[i] <> want^[i]) then
    begin
      result := i;
      if i < m then
        aMargin := margins^[i];
      break;
    end;
  if (result < 0) and (length(aMine) <> n) then
    result := n;
  aDetail := FormatUtf8('% tokens, reference %', [length(aMine), n]);
end;

procedure TTestInferQwen3.TinyGreedyMatchesReference;
var
  dir: TFileName;
  ref: TInferRefSet;
  model: TQwen3Model;
  ctx: TQwen3Context;
  ids: PIntegerArray;
  n, k, diff: PtrInt;
  prompt, mine: TIntegerDynArray;
  margin: double;
  detail: RawUtf8;
begin
  dir := FindInferRefDir('tiny-qwen3');
  if CheckFailed(dir <> '', 'tiny-qwen3 found') then
    exit;
  ref := TInferRefSet.CreateFromFolder(dir);
  model := nil;
  try
    model := TQwen3Model.Create(dir, fCpu);
    for k := 0 to 2 do
    begin
      ids := ref.I32(FormatUtf8('case%.ids', [k]), n);
      SetLength(prompt, n);
      MoveFast(ids^, prompt[0], n * SizeOf(integer));
      ctx := model.NewContext;
      try
        mine := model.Greedy(ctx, prompt, 16, [2]);
      finally
        ctx.Free;
      end;
      diff := GreedyDiff(mine, ref, FormatUtf8('case%', [k]), margin, detail);
      CheckUtf8(diff < 0, 'case% differs at step % (margin %, %)',
        [k, diff, margin, detail]);
    end;
  finally
    model.Free;
    ref.Free;
  end;
end;

function Raises(aModel: TQwen3Model; aCtx: TQwen3Context; aId, aCount: integer): boolean;
var
  ids: array[0..1] of integer;
begin
  result := false;
  ids[0] := aId;
  ids[1] := aId;
  try
    aModel.Forward(aCtx, @ids, aCount, nil);
  except
    on EInferError do
      result := true;
  end;
end;

procedure TTestInferQwen3.RefusesBadInput;
var
  dir, tmp: TFileName;
  model: TQwen3Model;
  ctx: TQwen3Context;
  cfg: RawUtf8;
  refused: boolean;
  st, bad: RawByteString;
  hdr: variant;
  pos: PtrInt;

  function LoadRefused(const aFrom, aTo: RawUtf8): boolean;
  begin
    result := false;
    FileFromString(StringReplaceAll(cfg, aFrom, aTo), tmp + 'config.json');
    try
      TQwen3Model.Create(tmp, fCpu).Free;
    except
      on EInferError do
        result := true;
    end;
  end;

begin
  dir := FindInferRefDir('tiny-qwen3');
  if CheckFailed(dir <> '', 'tiny-qwen3 found') then
    exit;
  model := TQwen3Model.Create(dir, fCpu);
  ctx := model.NewContext;
  try
    Check(Raises(model, ctx, -1, 1), 'negative id');
    Check(Raises(model, ctx, model.Config.VocabSize, 1), 'id beyond the vocabulary');
    Check(Raises(model, ctx, 3, 0), 'no tokens');
    CheckEqual(ctx.Length, 0, 'nothing cached by refused calls');
    refused := false;
    try
      model.Forward(nil, nil, 1, nil);
    except
      on EInferError do
        refused := true;
    end;
    Check(refused, 'no context');
  finally
    ctx.Free;
    model.Free;
  end;
  // foreign configurations: a copy of the tiny model with one setting changed
  cfg := StringFromFile(dir + 'config.json');
  tmp := MakePath([GetSystemPath(spTemp), 'lai-qwen3-' + Int64ToUtf8(GetTickCount64)], true);
  ForceDirectories(tmp);
  try
    CopyFile(dir + 'model.safetensors', tmp + 'model.safetensors', false);
    Check(not LoadRefused('"x"', '"x"'), 'the copy loads');
    Check(LoadRefused('"silu"', '"gelu"'), 'other activation');
    // a sliding window is read since D4 (SlidingWindowConfig); a negative
    // size is refused
    Check(LoadRefused('"sliding_window": null', '"sliding_window": -3') = false,
      'a sliding_window without use_sliding_window: ignored');
    cfg := StringReplaceAll(cfg, '"use_sliding_window": false', '"use_sliding_window": true');
    Check(LoadRefused('"sliding_window": null', '"sliding_window": -3'),
      'a negative sliding window');
    cfg := StringReplaceAll(cfg, '"use_sliding_window": true', '"use_sliding_window": false');
    Check(LoadRefused('"head_dim": 32', '"head_dim": 16'), 'head_dim not the weights''');
    Check(LoadRefused('"num_key_value_heads": 2', '"num_key_value_heads": 3'),
      'heads not a multiple of the KV heads');
    Check(LoadRefused('"rope_type": "default"', '"rope_type": "yarn"'), 'scaled RoPE');
    Check(LoadRefused('"qwen3"', '"qwen2"'), 'other model type');
    Check(LoadRefused('"tie_word_embeddings": true', '"tie_word_embeddings": false'),
      'untied without lm_head.weight');
    Check(LoadRefused('"head_dim": 32,', ''), 'no head_dim');
    // a NaN weight: F32 carries it along, Q8_0 has no form for it
    FileFromString(cfg, tmp + 'config.json');
    st := StringFromFile(dir + 'model.safetensors');
    hdr := _JsonFast(copy(st, 9, PInteger(st)^));
    pos := 8 + PInteger(st)^ + _Safe(hdr)^.O['model.layers.0.self_attn.q_proj.weight']^.
      A['data_offsets']^.Values[0];
    FastSetRawByteString(bad, pointer(st), length(st)); // a copy of its own
    PWord(@PByteArray(bad)^[pos])^ := $7fc0; // BF16 quiet NaN
    FileFromString(bad, tmp + 'model.safetensors');
    TQwen3Model.Create(tmp, fCpu).Free;
    refused := false;
    try
      TQwen3Model.Create(tmp, fCpu, idtQ8_0).Free;
    except
      on E: EInferError do
        refused := PosEx('NaN or infinite weight', StringToUtf8(E.Message)) > 0;
    end;
    Check(refused, 'Q8_0 refuses a NaN weight, by name');
    // finite but beyond the Q8_0 range: 9.96e6 / 127 exceeds the largest FP16
    PWord(@PByteArray(bad)^[pos])^ := $4b18;
    FileFromString(bad, tmp + 'model.safetensors');
    TQwen3Model.Create(tmp, fCpu).Free;
    refused := false;
    try
      TQwen3Model.Create(tmp, fCpu, idtQ8_0).Free;
    except
      on E: EInferError do
        refused := PosEx('beyond the Q8_0 range', StringToUtf8(E.Message)) > 0;
    end;
    Check(refused, 'Q8_0 refuses a weight beyond its range, by name');
  finally
    DirectoryDeleteAll(tmp);
    RemoveDir(tmp);
  end;
end;

/// aCount deterministic pseudo-random ids in 3..aVocab-1
function RandomIds(aCount, aVocab: PtrInt): TIntegerDynArray;
var
  i: PtrInt;
  x: cardinal;
begin
  SetLength(result, aCount);
  x := 20261015;
  for i := 0 to aCount - 1 do
  begin
    x := x * 1103515245 + 12345;
    result[i] := 3 + integer((x shr 8) mod cardinal(aVocab - 3));
  end;
end;

procedure TTestInferQwen3.TinyLongContext;
var
  dir: TFileName;
  model: TQwen3Model;
  full, step: TQwen3Context;
  ids: TIntegerDynArray;
  all, one: TSingleDynArray;
  n, i, vocab: PtrInt;
  same: boolean;
begin
  dir := FindInferRefDir('tiny-qwen3');
  if CheckFailed(dir <> '', 'tiny-qwen3 found') then
    exit;
  model := TQwen3Model.Create(dir, fCpu);
  full := model.NewContext;
  step := model.NewContext;
  try
    n := 300; // the cache starts at DECODER_MIN_CACHE (256): it grows to 512
    vocab := model.Config.VocabSize;
    ids := RandomIds(n, vocab);
    SetLength(all, n * vocab);
    SetLength(one, vocab);
    model.Forward(full, pointer(ids), n, pointer(all), true);
    same := true;
    for i := 0 to n - 1 do
    begin
      model.Forward(step, @ids[i], 1, pointer(one));
      if not CompareMem(pointer(one), @all[i * vocab], vocab * SizeOf(single)) then
        same := false;
    end;
    Check(same, 'token by token over 300 positions = one pass, bit for bit');
    CheckEqual(step.Capacity, 512, 'the cache grew once');
    // a fresh context: the last chunk must grow the cache (256 -> 512)
    FreeAndNil(step);
    step := model.NewContext;
    model.Forward(step, pointer(ids), 100, nil);
    model.Forward(step, @ids[100], 100, nil);
    CheckEqual(step.Capacity, DECODER_MIN_CACHE, 'no growth below the minimum');
    model.Forward(step, @ids[200], n - 200, pointer(one));
    CheckEqual(step.Capacity, 512, 'grown by the third chunk');
    Check(CompareMem(pointer(one), @all[(n - 1) * vocab], vocab * SizeOf(single)),
      'three prefill chunks across the growth');
  finally
    step.Free;
    full.Free;
    model.Free;
  end;
end;

procedure TTestInferQwen3.TinyCacheReserve;
var
  dir: TFileName;
  model: TQwen3Model;
  ctx: TQwen3Context;
  ids: TIntegerDynArray;
  one: TSingleDynArray;
begin
  // twice the capacity, a quarter beyond the tokens, the reserve, the
  // minimum, the model's positions - in this order of precedence
  CheckEqual(DecoderCacheRows(0, 1, 0, 512), DECODER_MIN_CACHE, 'minimum');
  CheckEqual(DecoderCacheRows(0, 300, 0, 4096), 375, 'a quarter beyond');
  CheckEqual(DecoderCacheRows(256, 257, 0, 4096), 512, 'doubled');
  CheckEqual(DecoderCacheRows(512, 600, 0, 100000), 1024, 'doubled again');
  CheckEqual(DecoderCacheRows(0, 1, 1000, 4096), 1000, 'the reserve');
  CheckEqual(DecoderCacheRows(256, 257, 300, 4096), 512, 'doubling beats the reserve');
  CheckEqual(DecoderCacheRows(0, 1, 1000, 512), 512, 'the reserve capped');
  CheckEqual(DecoderCacheRows(0, 1, 0, 40), 40, 'the minimum capped');
  dir := FindInferRefDir('tiny-qwen3');
  if CheckFailed(dir <> '', 'tiny-qwen3 found') then
    exit;
  model := TQwen3Model.Create(dir, fCpu);
  ctx := model.NewContext;
  try
    ids := RandomIds(300, model.Config.VocabSize);
    SetLength(one, model.Config.VocabSize);
    CheckEqual(ctx.Capacity, 0, 'no cache before the first Forward');
    model.Forward(ctx, pointer(ids), 1, pointer(one));
    CheckEqual(ctx.Capacity, DECODER_MIN_CACHE, 'a new cache');
    FreeAndNil(ctx);
    ctx := model.NewContext;
    ctx.Reserve := 400;
    model.Forward(ctx, pointer(ids), 1, pointer(one));
    CheckEqual(ctx.Capacity, 400, 'a reserved cache');
    model.Forward(ctx, @ids[1], 299, pointer(one));
    CheckEqual(ctx.Capacity, 400, 'no growth within the reserve');
  finally
    ctx.Free;
    model.Free;
  end;
end;

procedure TTestInferQwen3.TinyLimitsAndContexts;
var
  dir: TFileName;
  a, b: TQwen3Model;
  ctx, fresh: TQwen3Context;
  ids, g1, g2, g3, joined: TIntegerDynArray;
  limit, i: PtrInt;
  one: integer;
  refused: boolean;
begin
  dir := FindInferRefDir('tiny-qwen3');
  if CheckFailed(dir <> '', 'tiny-qwen3 found') then
    exit;
  a := TQwen3Model.Create(dir, fCpu);
  b := TQwen3Model.Create(dir, fCpu);
  ctx := a.NewContext;
  fresh := a.NewContext;
  try
    limit := a.Config.MaxPositions;
    // Greedy: no new tokens wanted is an error, before anything is cached
    refused := false;
    try
      a.Greedy(ctx, [5, 6], 0, []);
    except
      on EInferError do
        refused := true;
    end;
    Check(refused and (ctx.Length = 0), 'aMaxNew = 0 refused, nothing cached');
    // returned tokens enter the cache: a conversation can go on
    g1 := a.Greedy(ctx, [5, 6, 7], 4, []);
    CheckEqual(ctx.Length, 3 + 4, 'prompt and every returned token cached');
    g2 := a.Greedy(ctx, [9], 4, []);
    joined := nil;
    SetLength(joined, 3 + length(g1) + 1);
    joined[0] := 5;
    joined[1] := 6;
    joined[2] := 7;
    for i := 0 to high(g1) do
      joined[3 + i] := g1[i];
    joined[high(joined)] := 9;
    g3 := a.Greedy(fresh, joined, 4, []);
    CheckEqual(IdsOf(g2), IdsOf(g3), 'continued = fed again from scratch');
    // a context of model A is no context of model B, even of the same shape
    refused := false;
    try
      one := 5;
      b.Forward(ctx, @one, 1, nil);
    except
      on EInferError do
        refused := true;
    end;
    Check(refused, 'another model''s cache refused');
    ctx.Reset;
    one := 5;
    b.Forward(ctx, @one, 1, nil);
    CheckEqual(ctx.Length, 1, 'after Reset the other model takes it over');
    // the context limit: Greedy stops there, Forward refuses beyond it
    ctx.Reset;
    ids := RandomIds(limit - 12, b.Config.VocabSize);
    g1 := b.Greedy(ctx, ids, 100, []);
    CheckEqual(length(g1), 13, '12 positions left: 13 tokens, the last uncached');
    CheckEqual(ctx.Length, limit, 'context full');
    refused := false;
    try
      one := 5;
      b.Forward(ctx, @one, 1, nil);
    except
      on EInferError do
        refused := true;
    end;
    Check(refused and (ctx.Length = limit), 'no token beyond MaxPositions');
    // a model freed and another created, maybe at the same address: the cache
    // of the first is still not the second one's
    fresh.Reset;
    one := 5;
    a.Forward(fresh, @one, 1, nil);
    FreeAndNil(a);
    a := TQwen3Model.Create(dir, fCpu);
    refused := false;
    try
      a.Forward(fresh, @one, 1, nil);
    except
      on EInferError do
        refused := true;
    end;
    Check(refused, 'a freed model''s cache refused by a new instance');
  finally
    fresh.Free;
    ctx.Free;
    b.Free;
    a.Free;
  end;
end;

procedure TTestInferQwen3.TinyPromptReuse;
var
  dir: TFileName;
  a, b: TQwen3Model;
  ctx, fresh: TQwen3Context;
  first, second: TIntegerDynArray;
  want, got: TSingleDynArray;
  k, kept, vocab: PtrInt;
  refused: boolean;

  procedure Truncated(aLength: PtrInt);
  begin
    refused := false;
    try
      ctx.Truncate(aLength);
    except
      on EInferError do
        refused := true;
    end;
  end;

begin
  dir := FindInferRefDir('tiny-qwen3');
  if CheckFailed(dir <> '', 'tiny-qwen3 found') then
    exit;
  a := nil;
  b := nil;
  ctx := nil;
  fresh := nil;
  try
    for k := 0 to 2 do
    begin
      // the reference backend, the fast one, the fast one on Q8_0: the cache
      // of position i only depends on tokens 0..i, so a reused prefix gives
      // the same bits
      FreeAndNil(a);
      case k of
        0:
          a := TQwen3Model.Create(dir, fCpu);
        1:
          a := TQwen3Model.Create(dir, fFast);
      else
        a := TQwen3Model.Create(dir, fFast, idtQ8_0);
      end;
      vocab := a.Config.VocabSize;
      SetLength(want, vocab);
      SetLength(got, vocab);
      FreeAndNil(ctx);
      FreeAndNil(fresh);
      ctx := a.NewContext;
      fresh := a.NewContext;
      // a first request, then a second one sharing its first 40 tokens
      first := RandomIds(60, vocab);
      second := RandomIds(90, vocab);
      for kept := 40 to 59 do
        second[kept] := (first[kept] + 1) mod vocab;
      a.Forward(ctx, pointer(first), length(first), pointer(got));
      CheckEqual(ctx.Common(pointer(second), length(second)), 40, 'common prefix');
      CheckEqual(ctx.Id[39], first[39], 'Id of a cached position');
      kept := a.Reuse(ctx, pointer(second), length(second));
      CheckEqual(kept, 40, 'the shared tokens stay');
      CheckEqual(ctx.Length, 40, 'the others are forgotten');
      a.Forward(ctx, @second[kept], length(second) - kept, pointer(got));
      a.Forward(fresh, pointer(second), length(second), pointer(want));
      Check(CompareMem(pointer(got), pointer(want), vocab * SizeOf(single)),
        'logits after a reused prefix bit-identical to a fresh pass');
      // the same prompt again: its last token is computed for the logits
      kept := a.Reuse(ctx, pointer(second), length(second));
      CheckEqual(kept, length(second) - 1, 'all but the last token stay');
      a.Forward(ctx, @second[kept], 1, pointer(got));
      Check(CompareMem(pointer(got), pointer(want), vocab * SizeOf(single)),
        'the same prompt, the same logits');
      // a prompt that is a prefix of the cached sequence
      kept := a.Reuse(ctx, pointer(second), 30);
      CheckEqual(kept, 29, 'a shorter prompt keeps all but its last token');
      fresh.Reset;
      a.Forward(fresh, pointer(second), 30, pointer(want));
      a.Forward(ctx, @second[kept], 1, pointer(got));
      Check(CompareMem(pointer(got), pointer(want), vocab * SizeOf(single)),
        'a shorter prompt, the logits of a fresh pass');
      // nothing shared: everything is computed again
      first[0] := (second[0] + 1) mod vocab;
      CheckEqual(a.Reuse(ctx, pointer(first), length(first)), 0, 'no common token');
      CheckEqual(ctx.Length, 0, 'empty');
    end;
    // Truncate and Id outside the cached tokens
    a.Forward(ctx, pointer(first), 10, nil);
    Truncated(11);
    Check(refused and (ctx.Length = 10), 'Truncate beyond Length refused');
    Truncated(-1);
    Check(refused, 'Truncate(-1) refused');
    Truncated(10);
    Check(not refused and (ctx.Length = 10), 'Truncate(Length) keeps all');
    refused := false;
    try
      Check(ctx.Id[10] = -1, 'no Id beyond Length');
    except
      on EInferError do
        refused := true;
    end;
    Check(refused, 'Id beyond Length refused');
    CheckEqual(a.Reuse(ctx, pointer(first), 0), 0, 'an empty prompt reuses nothing');
    // another model of the same shape never takes the cached keys
    a.Forward(ctx, pointer(first), 10, nil);
    b := TQwen3Model.Create(dir, fCpu);
    CheckEqual(b.Reuse(ctx, pointer(first), length(first)), 0,
      'another model reuses nothing');
    CheckEqual(ctx.Length, 0, 'and empties the context');
    b.Forward(ctx, pointer(first), 5, nil);
    CheckEqual(ctx.Length, 5, 'which it then takes over');
  finally
    fresh.Free;
    ctx.Free;
    b.Free;
    a.Free;
  end;
end;

procedure TTestInferQwen3.TinyUntiedHead;
var
  dir: TFileName;
  ref: TInferRefSet;
  model: TQwen3Model;
begin
  dir := FindInferRefDir('tiny-qwen3');
  if CheckFailed(dir <> '', 'tiny-qwen3 found') then
    exit;
  dir := MakePath([dir, 'untied'], true);
  ref := TInferRefSet.CreateFromFolder(dir);
  model := nil;
  try
    model := TQwen3Model.Create(dir, fCpu);
    Check(not model.Config.TiedEmbeddings, 'untied');
    CheckStates(model, ref, 'case0', 2e-6, 2e-5, true);
  finally
    model.Free;
    ref.Free;
  end;
end;

function SingleBits(aBits: cardinal): single;
begin
  PCardinal(@result)^ := aBits;
end;

procedure TTestInferQwen3.ArgMaxTiesAndNan;
var
  v: array[0..3] of single;
begin
  v[0] := 1;
  v[1] := 3;
  v[2] := 3;
  v[3] := -1;
  CheckEqual(InferArgMax(@v, 4), 1, 'a tie goes to the lowest index');
  v[0] := SingleBits($7fc00000); // NaN
  v[1] := 1;
  v[2] := 1;
  CheckEqual(InferArgMax(@v, 3), 1, 'a NaN is not chosen');
  v[1] := SingleBits($7fc00000);
  v[2] := SingleBits($ffc00000);
  CheckEqual(InferArgMax(@v, 3), 0, 'all NaN: the first');
  v[1] := SingleBits($ff800000); // -Inf
  v[2] := SingleBits($7fc00000);
  CheckEqual(InferArgMax(@v, 3), 1, '-Inf beats a NaN');
  v[0] := -3;
  v[1] := -0.5;
  v[2] := -2;
  v[3] := SingleBits($ff800000);
  CheckEqual(InferArgMax(@v, 4), 1, 'negative values');
  v[0] := SingleBits($80000000); // -0
  v[1] := 0;
  v[2] := SingleBits($80000001); // the negative value closest to 0
  CheckEqual(InferArgMax(@v, 3), 0, '-0 = +0: the first');
  v[0] := SingleBits($80000001);
  v[1] := SingleBits($00000001); // the positive value closest to 0
  v[2] := SingleBits($80000000);
  CheckEqual(InferArgMax(@v, 3), 1, 'denormals');
  CheckArgMaxRandom;
end;

procedure TTestInferQwen3.CheckArgMaxRandom;
var
  v: array[0..999] of single;
  b, seed: cardinal;
  i, n, round, expected: PtrInt;
  ok: boolean;
begin
  // random bit patterns (every exponent, both signs, infinities, denormals,
  // NaN now and then) against a plain float comparison over the non-NaN ones
  seed := 12345;
  ok := true;
  for round := 1 to 200 do
  begin
    n := round * 5; // 5 .. 1000
    for i := 0 to n - 1 do
    begin
      seed := seed * 1103515245 + 12345;
      b := seed;
      seed := seed * 1103515245 + 12345;
      b := (b shl 16) xor (seed shr 8);
      if round mod 3 = 0 then
        b := b and $c07fffff; // exponents near 0: many close values
      // the bits as they are: a signaling NaN returned as a single would
      // trap in the x87 of Delphi Win32
      PCardinal(@v[i])^ := b;
    end;
    expected := -1;
    for i := 0 to n - 1 do
      if PCardinal(@v[i])^ and $7fffffff <= $7f800000 then // no NaN
        if (expected < 0) or (v[i] > v[expected]) then
          expected := i;
    if expected < 0 then
      expected := 0;
    if InferArgMax(@v, n) <> expected then
      ok := false;
  end;
  Check(ok, 'random values as a float comparison');
end;

function TTestInferQwen3.RealModel: TFileName;
begin
  result := '';
  {$ifdef CPU32}
  AddConsole('SKIP Qwen3-0.6B: 2.4 GB of FP32 weights need a 64-bit process');
  exit;
  {$endif CPU32}
  result := FindQwen3Folder('model.safetensors');
  if result <> '' then
    exit;
  CheckUtf8(GetEnvironmentVariable('LAI_REQUIRE_MODEL') <> '1',
    'LAI_REQUIRE_MODEL=1 but no vendor/models/qwen3-0.6b/model.safetensors');
  AddConsole('SKIP Qwen3-0.6B: no vendor/models/qwen3-0.6b (tools/infer-ref, ' +
    'make_reference_qwen3.py)');
end;

procedure TTestInferQwen3.Qwen3ForwardMatchesReference;
var
  dir, refdir: TFileName;
  ref: TInferRefSet;
  model: TQwen3Model;
  prompts, p: PDocVariantData;
  i: PtrInt;
begin
  dir := RealModel;
  if dir = '' then
    exit;
  refdir := FindInferRefDir('qwen3');
  if CheckFailed(refdir <> '', 'qwen3 reference found') then
    exit;
  ref := TInferRefSet.CreateFromFolder(refdir);
  model := nil;
  try
    model := TQwen3Model.Create(dir, fFast);
    CheckEqual(model.Config.Layers, 28, 'Qwen3-0.6B depth');
    CheckEqual(model.Config.HeadDim, 128, 'head_dim 128, not 1024 / 16');
    prompts := ref.Manifest^.A['prompts'];
    for i := 0 to prompts^.Count - 1 do
    begin
      p := _Safe(prompts^.Values[i]);
      CheckStates(model, ref, p^.U['id'], 2e-3, 2e-3, false);
    end;
  finally
    model.Free;
    ref.Free;
  end;
end;

procedure TTestInferQwen3.TinyQuantized(aType: TInferDType; aFloatTol, aRefTol,
  aRefCos: double);
var
  dir: TFileName;
  ref: TInferRefSet;
  exact: TInferCpuFastBackend;
  a, b, c: TQwen3Model;
  ca, cb, cc: TQwen3Context;
  la, lb, lc: TSingleDynArray;
  ids: PIntegerArray;
  n, m, k, v: PtrInt;
  cmp: TInferCompare;
begin
  dir := FindInferRefDir('tiny-qwen3');
  if CheckFailed(dir <> '', 'tiny-qwen3 found') then
    exit;
  ref := TInferRefSet.CreateFromFolder(dir);
  exact := TInferCpuFastBackend.Create;
  exact.Exact := true;
  a := nil;
  b := nil;
  c := nil;
  try
    a := TQwen3Model.Create(dir, fCpu, aType);
    b := TQwen3Model.Create(dir, exact, aType);
    c := TQwen3Model.Create(dir, fFast, aType);
    Check(a.Weights = aType, 'quantized matrices');
    v := a.Config.VocabSize;
    for k := 0 to 2 do
    begin
      ids := ref.I32(FormatUtf8('case%.ids', [k]), n);
      SetLength(la, n * v);
      SetLength(lb, n * v);
      SetLength(lc, n * v);
      ca := a.NewContext;
      cb := b.NewContext;
      cc := c.NewContext;
      try
        a.Forward(ca, ids, n, pointer(la), true);
        b.Forward(cb, ids, n, pointer(lb), true);
        c.Forward(cc, ids, n, pointer(lc), true);
      finally
        ca.Free;
        cb.Free;
        cc.Free;
      end;
      Check(CompareMem(pointer(la), pointer(lb), n * v * SizeOf(single)),
        'Exact on all cores = the scalar reference, bit for bit');
      cmp := InferCompare(pointer(lc), pointer(la), n * v, aFloatTol, aFloatTol / 2);
      CheckUtf8(InferCompareOk(cmp), 'case % % float path: %',
        [k, INFER_DTYPE_NAME[aType], InferCompareText(cmp)]);
      cmp := InferCompare(pointer(la), ref.F32(FormatUtf8('case%.logits', [k]), m),
        n * v, aRefTol, aRefTol);
      CheckUtf8(InferCompareOk(cmp) and (cmp.Cosine > aRefCos), 'case % % vs FP32: %',
        [k, INFER_DTYPE_NAME[aType], InferCompareText(cmp)]);
    end;
    // the untied head: its own matrix quantized, not the embedding
    FreeAndNil(c);
    FreeAndNil(b);
    FreeAndNil(a);
    // against the stored logits of the untied reference: an F32 model of the
    // same code would share a mistake in the head
    dir := MakePath([dir, 'untied'], true);
    ref.Free;
    ref := TInferRefSet.CreateFromFolder(dir);
    a := TQwen3Model.Create(dir, fCpu, aType);
    Check(not a.Config.TiedEmbeddings, 'untied');
    ids := ref.I32('case0.ids', n);
    v := a.Config.VocabSize;
    SetLength(la, n * v);
    ca := a.NewContext;
    try
      a.Forward(ca, ids, n, pointer(la), true);
    finally
      ca.Free;
    end;
    cmp := InferCompare(pointer(la), ref.F32('case0.logits', m), n * v, aRefTol,
      aRefTol);
    CheckUtf8(InferCompareOk(cmp) and (cmp.Cosine > aRefCos),
      'untied % vs the FP32 reference: %', [INFER_DTYPE_NAME[aType],
      InferCompareText(cmp)]);
  finally
    c.Free;
    b.Free;
    a.Free;
    exact.Free;
    ref.Free;
  end;
end;

procedure TTestInferQwen3.Qwen3Quantized(aType: TInferDType; aCos, aMaxAbs,
  aMargin: double; const aGguf: TFileName; const aRefName: RawUtf8;
  const aFolder: TFileName; aToolCos: double; aKvF16: boolean;
  aToolMaxAbs: double);
var
  dir, refdir: TFileName;
  ref: TInferRefSet;
  model: TDecoderModel;
  ctx: TQwen3Context;
  prompts, p: PDocVariantData;
  ids, want: PIntegerArray;
  margins: PSingleArray;
  i, n, m, diff: PtrInt;
  prompt, mine: TIntegerDynArray;
  logits: TSingleDynArray;
  cmp, c16: TInferCompare;
  margin, bound, maxabs: double;
  timer: TPrecisionTimer;
  logits32: TSingleDynArray;
begin
  dir := aFolder;
  if dir = '' then
    dir := RealModel;
  if dir = '' then
    exit;
  refdir := FindInferRefDir(aRefName);
  if CheckFailed(refdir <> '', Utf8ToString(aRefName + ' reference found')) then
    exit;
  ref := TInferRefSet.CreateFromFolder(refdir);
  model := nil;
  try
    timer.Start;
    if aGguf <> '' then
      model := NewDecoderModelFromGguf(aGguf, fFast)
    else
      model := NewDecoderModel(dir, fFast, aType);
    AddConsole(FormatString('% model loaded in %', [INFER_DTYPE_NAME[aType],
      timer.Stop]));
    model.KvF16 := aKvF16;
    prompts := ref.Manifest^.A['prompts'];
    for i := 0 to prompts^.Count - 1 do
    begin
      p := _Safe(prompts^.Values[i]);
      ids := ref.I32(p^.U['id'] + '.ids', n);
      SetLength(prompt, n);
      MoveFast(ids^, prompt[0], n * SizeOf(integer));
      SetLength(logits, model.Config.VocabSize);
      ctx := model.NewContext;
      try
        model.Forward(ctx, pointer(prompt), n, pointer(logits));
        CheckUtf8(ctx.KvF16 = aKvF16, 'KV cache in halves: %', [aKvF16]);
      finally
        ctx.Free;
      end;
      if aKvF16 then
      begin
        // the same model with the cache in singles
        SetLength(logits32, model.Config.VocabSize);
        model.KvF16 := false;
        ctx := model.NewContext;
        try
          model.Forward(ctx, pointer(prompt), n, pointer(logits32));
        finally
          ctx.Free;
          model.KvF16 := true;
        end;
        c16 := InferCompare(pointer(logits), pointer(logits32),
          model.Config.VocabSize, 1, 0);
        AddConsole(FormatString('% KvF16 against singles: cos % maxabs %',
          [p^.U['id'], c16.Cosine, c16.MaxAbs]));
        // chat_tool is chaotic under the Q8_0 activations (see
        // Qwen3Q8AgainstReference): measured 2026-11-30 cos 0.9990 / 0.85 on
        // the i9 and 0.984 / 2.40 on the Snapdragon X, the other prompts
        // 0.9993 .. 0.9998 / up to 0.84 - CUDA, without quantized
        // activations, halves against singles 0.999997 on the same prompt
        if p^.U['id'] = 'chat_tool' then
          CheckUtf8((c16.Cosine >= 0.97) and (c16.MaxAbs <= 3.5),
            '% halves close to singles: cos % maxabs %',
            [p^.U['id'], c16.Cosine, c16.MaxAbs])
        else
          CheckUtf8((c16.Cosine >= 0.998) and (c16.MaxAbs <= 1.5),
            '% halves close to singles: cos % maxabs %',
            [p^.U['id'], c16.Cosine, c16.MaxAbs]);
      end;
      cmp := InferCompare(pointer(logits), ref.F32(p^.U['id'] + '.logits_last', m),
        model.Config.VocabSize, 1, 0);
      want := ref.I32(p^.U['id'] + '.greedy', m);
      margins := ref.F32(p^.U['id'] + '.greedy_margin', m);
      ctx := model.NewContext;
      try
        mine := model.Greedy(ctx, prompt, m, [151645, 151643]);
      finally
        ctx.Free;
      end;
      diff := 0;
      while (diff < m) and (diff < length(mine)) and (mine[diff] = want^[diff]) do
        inc(diff);
      margin := 0;
      if diff < m then
        margin := margins^[diff];
      if (diff < m) and (diff < length(mine)) then
        AddConsole(FormatString('% %: logits cos % maxabs %, greedy equal for ' +
          '% of % tokens, reference margin there % (took %, reference %)',
          [p^.U['id'], INFER_DTYPE_NAME[aType], cmp.Cosine, cmp.MaxAbs, diff, m,
           margin, mine[diff], want^[diff]]))
      else if diff < m then
        AddConsole(FormatString('% %: logits cos % maxabs %, stopped after % ' +
          'of % tokens, reference margin there %', [p^.U['id'],
          INFER_DTYPE_NAME[aType], cmp.Cosine, cmp.MaxAbs, diff, m, margin]))
      else
        AddConsole(FormatString('% %: logits cos % maxabs %, greedy equal for ' +
          'all % tokens', [p^.U['id'], INFER_DTYPE_NAME[aType], cmp.Cosine,
          cmp.MaxAbs, m]));
      bound := aCos;
      if (aToolCos > 0) and (p^.U['id'] = 'chat_tool') then
        bound := aToolCos;
      CheckUtf8(cmp.Cosine >= bound, '% % logits cosine %',
        [p^.U['id'], INFER_DTYPE_NAME[aType], cmp.Cosine]);
      maxabs := aMaxAbs;
      if (aToolMaxAbs > 0) and (p^.U['id'] = 'chat_tool') then
        maxabs := aToolMaxAbs;
      CheckUtf8(cmp.MaxAbs <= maxabs, '% % logits max error %',
        [p^.U['id'], INFER_DTYPE_NAME[aType], cmp.MaxAbs]);
      CheckUtf8((diff >= m) or (margin < aMargin),
        '% % greedy leaves the reference at step % where it was % sure',
        [p^.U['id'], INFER_DTYPE_NAME[aType], diff, margin]);
    end;
  finally
    model.Free;
    ref.Free;
  end;
end;

procedure TTestInferQwen3.TinyQ8;
begin
  TinyQuantized(idtQ8_0, 2e-2, 0.05, 0.999);
end;

procedure TTestInferQwen3.TinyQ4;
begin
  // 4 bits of random weights: measured 2026-10-15 cosine 0.959 to 0.995 and up
  // to 0.77 apart from FP32 - the gate is the real model, here the bits of
  // Exact and the float path count
  TinyQuantized(idtQ4_0, 2e-2, 1, 0.9);
end;

procedure TTestInferQwen3.Qwen3Q8AgainstReference;
begin
  // the gate of Q8_0, measured 2026-10-15 on the 193 tokens of chat_tool,
  // the most sensitive prompt: cosine 0.9935 and max error 1.72 in exact
  // (double) arithmetic - the same bits on aarch64 and x86_64 - and 0.9965 /
  // 1.36 with NEON, 0.9868 / 2.11 with AVX2; float against exact Q8_0
  // alone: cosine 0.998 to 0.999, up to 0.95 apart on both platforms (likely
  // because a changed rounding flips single int8 activations of the next
  // layer - not measured inside). Since the weights round ties away from
  // zero like a GGUF writer (3e-2): 0.9972 / 1.31 with NEON, 0.9961 / 1.40
  // with AVX2.
  // Greedy leaves the FP32 tokens only where the reference itself was less
  // than 0.28 sure. A broken quantizer fails all three by far (shifted rows:
  // cosine 0.23, max error 24)
  Qwen3Quantized(idtQ8_0, 0.98, 3, 0.5);
end;

procedure TTestInferQwen3.Qwen3Q8KvF16;
begin
  // the bounds of Qwen3Q8AgainstReference except for chat_tool, the chaotic
  // prompt of the Q8_0 activations: measured 2026-11-30 against the reference
  // cos 0.993 / 1.59 on the i9 (singles: 0.989 / 2.10) and 0.964 / 3.81 on
  // the Snapdragon X; the greedy tokens within the same margin
  Qwen3Quantized(idtQ8_0, 0.98, 3, 0.5, '', 'qwen3', '', 0.95, true, 4.5);
end;

procedure TTestInferQwen3.Qwen3Q4AgainstReference;
begin
  // Q4_0 layers, Q8_0 head, measured 2026-10-15: cosine 0.89 to 0.96 and max
  // error up to 9.8 on six prompts - 4 bits are too coarse for a 0.6B model:
  // greedy leaves the reference even where it was 1.94 sure (raw_fox, step 1),
  // and chat_tool answers instead of calling the tool. chat_tool is chaotic
  // under Q4_0: rounding the product and the sum of the quantizer once instead
  // of twice changes a few bytes in thousands and moves its cosine from 0.76 to
  // 0.66 (max error 11). No greedy condition then; bounds a broken quantizer
  // or kernel misses by far
  Qwen3Quantized(idtQ4_0, 0.5, 15, 1e9);
end;


/// the matrices of layer aLayer (or the head for -1): weight, rows, columns
procedure LayerMatrices(aModel: TQwen3Model; aLayer: PtrInt;
  var aW: array of TInferWeight; var aRows, aCols: array of PtrInt);
var
  h, f, qw, kvw: PtrInt;
  l: ^TQwen3Layer;
begin
  h := aModel.Config.Hidden;
  f := aModel.Config.Intermediate;
  qw := aModel.Config.Heads * aModel.Config.HeadDim;
  kvw := aModel.Config.KvHeads * aModel.Config.HeadDim;
  if aLayer < 0 then
  begin
    aW[0] := aModel.Head;
    aRows[0] := aModel.Config.VocabSize;
    aCols[0] := h;
    exit;
  end;
  l := @aModel.Layers[aLayer];
  aW[0] := l^.Q;
  aRows[0] := qw;
  aCols[0] := h;
  aW[1] := l^.K;
  aRows[1] := kvw;
  aCols[1] := h;
  aW[2] := l^.V;
  aRows[2] := kvw;
  aCols[2] := h;
  aW[3] := l^.O;
  aRows[3] := h;
  aCols[3] := qw;
  aW[4] := l^.Gate;
  aRows[4] := f;
  aCols[4] := h;
  aW[5] := l^.Up;
  aRows[5] := f;
  aCols[5] := h;
  aW[6] := l^.Down;
  aRows[6] := h;
  aCols[6] := f;
end;

const
  MATRIX_NAMES: array[0..6] of RawUtf8 = (
    'q', 'k', 'v', 'o', 'gate', 'up', 'down');

/// the same type and bytes in every matrix of two models of one shape
function SameMatrices(a, b: TQwen3Model; out aDetail: RawUtf8): boolean;
var
  i, k, n, bytes: PtrInt;
  wa, wb: array[0..6] of TInferWeight;
  rows, cols: array[0..6] of PtrInt;
begin
  aDetail := '';
  result := true;
  for i := -1 to a.Config.Layers - 1 do
  begin
    LayerMatrices(a, i, wa, rows, cols);
    LayerMatrices(b, i, wb, rows, cols);
    n := 7;
    if i < 0 then
      n := 1;
    for k := 0 to n - 1 do
    begin
      bytes := rows[k] * (cols[k] div INFER_DTYPE_BLOCK[wa[k].DType]) *
        INFER_DTYPE_SIZE[wa[k].DType];
      if (wa[k].DType <> wb[k].DType) or
         not CompareMem(wa[k].Data, wb[k].Data, bytes) then
      begin
        if i < 0 then
          aDetail := 'head'
        else
          aDetail := FormatUtf8('layer % %', [i, MATRIX_NAMES[k]]);
        aDetail := FormatUtf8('% (% / %)', [aDetail, INFER_DTYPE_NAME[wa[k].DType],
          INFER_DTYPE_NAME[wb[k].DType]]);
        result := false;
        exit;
      end;
    end;
  end;
end;

procedure TTestInferQwen3.TinyGguf;
var
  dir, gdir: TFileName;
  ref: TInferRefSet;
  g, s, e: TQwen3Model;
  exact: TInferCpuFastBackend;
  lg, le: TSingleDynArray;
  ids: PIntegerArray;
  n, m, k, v: PtrInt;
  cmp: TInferCompare;
  detail: RawUtf8;
  same: boolean;

  function Logits(aModel: TQwen3Model; aCase: PtrInt): TSingleDynArray;
  var
    c: TQwen3Context;
  begin
    ids := ref.I32(FormatUtf8('case%.ids', [aCase]), n);
    result := nil;
    SetLength(result, n * aModel.Config.VocabSize);
    c := aModel.NewContext;
    try
      aModel.Forward(c, ids, n, pointer(result), true);
    finally
      c.Free;
    end;
  end;

  procedure Refused(const aFile, aWhy: RawUtf8);
  var
    raised: boolean;
  begin
    raised := false;
    try
      TQwen3Model.CreateFromGguf(gdir + Utf8ToString(aFile), fCpu).Free;
    except
      on E: EInferError do
        raised := PosEx(aWhy, StringToUtf8(E.Message)) > 0;
    end;
    CheckUtf8(raised, '% refused (%)', [aFile, aWhy]);
  end;

begin
  dir := FindInferRefDir('tiny-qwen3');
  gdir := FindInferRefDir('tiny-qwen3-gguf');
  if CheckFailed((dir <> '') and (gdir <> ''), 'tiny-qwen3 and its GGUF found') then
    exit;
  ref := TInferRefSet.CreateFromFolder(dir);
  exact := TInferCpuFastBackend.Create;
  exact.Exact := true;
  g := nil;
  s := nil;
  e := nil;
  try
    // Q8_0 as llama.cpp writes it: the settings of config.json, the matrices
    // of our own quantizer byte for byte (both are ggml's reference)
    g := TQwen3Model.CreateFromGguf(gdir + 'q8_0.gguf', fCpu);
    s := TQwen3Model.Create(dir, fCpu, idtQ8_0);
    Check(g.Weights = idtQ8_0, 'Q8_0 file');
    Check(g.Config.TiedEmbeddings, 'no output.weight: tied');
    Check((g.Config.VocabSize = s.Config.VocabSize) and
      (g.Config.Hidden = s.Config.Hidden) and (g.Config.Layers = s.Config.Layers) and
      (g.Config.Heads = s.Config.Heads) and (g.Config.KvHeads = s.Config.KvHeads) and
      (g.Config.HeadDim = s.Config.HeadDim) and
      (g.Config.Intermediate = s.Config.Intermediate) and
      (g.Config.MaxPositions = s.Config.MaxPositions) and
      (g.Config.RopeTheta = s.Config.RopeTheta), 'the settings of config.json');
    same := SameMatrices(g, s, detail); // before the message reads detail
    CheckUtf8(same, 'Q8_0 matrices like ours: %', [detail]);
    // the embedding is Q8_0 here too (the safetensors model reads it in BF16):
    // up to 0.07 from FP32 measured, so 0.1; Exact on all cores = the reference
    e := TQwen3Model.CreateFromGguf(gdir + 'q8_0.gguf', exact);
    v := g.Config.VocabSize;
    for k := 0 to 2 do
    begin
      lg := Logits(g, k);
      le := Logits(e, k);
      Check(CompareMem(pointer(lg), pointer(le), n * v * SizeOf(single)),
        'GGUF: Exact = the reference backend');
      cmp := InferCompare(pointer(lg), ref.F32(FormatUtf8('case%.logits', [k]), m),
        n * v, 0.1, 0.1);
      CheckUtf8(InferCompareOk(cmp) and (cmp.Cosine > 0.999),
        'case % GGUF Q8_0 vs FP32: %', [k, InferCompareText(cmp)]);
    end;
    FreeAndNil(e);
    FreeAndNil(g);
    FreeAndNil(s);
    // Q4_0 layers with a Q8_0 embedding and head: our Q4_0 model byte for byte
    g := TQwen3Model.CreateFromGguf(gdir + 'q4_0.gguf', fCpu);
    s := TQwen3Model.Create(dir, fCpu, idtQ4_0);
    Check(g.Weights = idtQ4_0, 'Q4_0 file');
    same := SameMatrices(g, s, detail);
    CheckUtf8(same, 'Q4_0 matrices like ours: %', [detail]);
    FreeAndNil(g);
    FreeAndNil(s);
    // F16 matrices widened, an untied head from output.weight
    ref.Free;
    ref := nil;
    ref := TInferRefSet.CreateFromFolder(MakePath([dir, 'untied'], true));
    g := TQwen3Model.CreateFromGguf(gdir + 'untied-f16.gguf', fCpu);
    Check(g.Weights = idtF32, 'F16 widened to F32');
    Check(not g.Config.TiedEmbeddings, 'output.weight: untied');
    lg := Logits(g, 0);
    cmp := InferCompare(pointer(lg), ref.F32('case0.logits', m), n * g.Config.VocabSize,
      0.01, 0.01);
    CheckUtf8(InferCompareOk(cmp) and (cmp.Cosine > 0.9999),
      'untied F16 GGUF vs FP32: %', [InferCompareText(cmp)]);
    FreeAndNil(g);
    // damaged files
    Refused('bad-arch.gguf', 'architecture');
    Refused('bad-rope.gguf', 'rope scaling');
    Refused('bad-extra.gguf', 'understood');
    Refused('bad-missing.gguf', 'no tensor');
    Refused('bad-scale.gguf', 'no finite number');
    Refused('bad-shape.gguf', 'shaped');
    Refused('bad-ropedim.gguf', 'RoPE over');
    Refused('bad-embscale.gguf', 'no finite number');
    // Q5_1: its minimum m is a half scale as well (CheckScales)
    g := TQwen3Model.CreateFromGguf(gdir + 'q8_0.gguf', fCpu);
    Check(not Q51ScaleRefused(g, $3c00, $3c00), 'Q5_1 finite scales pass');
    Check(Q51ScaleRefused(g, $7c00, $3c00), 'Q5_1 d infinite refused');
    Check(Q51ScaleRefused(g, $3c00, $7c00), 'Q5_1 m infinite refused');
    Check(Q51ScaleRefused(g, $3c00, $fe00), 'Q5_1 m NaN refused');
    FreeAndNil(g);
  finally
    e.Free;
    s.Free;
    g.Free;
    exact.Free;
    ref.Free;
  end;
end;

procedure TTestInferQwen3.ThreadItem(aItem: integer);
begin
  fItemThread[aItem] := GetCurrentThreadId;
  SleepHiRes(1);
end;

procedure TTestInferQwen3.LoadOnAllCores;
var
  dir, gdir, tmp: TFileName;
  one, all: TQwen3Model;
  w: TInferDType;
  detail, why: RawUtf8;
  st, bad: RawByteString;
  hdr: variant;
  pos, i: PtrInt;
  others, missed: boolean;
begin
  dir := FindInferRefDir('tiny-qwen3');
  gdir := FindInferRefDir('tiny-qwen3-gguf');
  if CheckFailed((dir <> '') and (gdir <> ''), 'tiny-qwen3 and its GGUF found') then
    exit;
  if fFast.Threads < 2 then
  begin
    AddConsole('SKIP load on all cores: one thread only');
    exit;
  end;
  // RunItems of the fast backend runs on its pool: 64 items of 1 ms cannot
  // all stay on the calling thread; an entry 0 was not run
  SetLength(fItemThread, 64);
  FillCharFast(fItemThread[0], length(fItemThread) * SizeOf(fItemThread[0]), 0);
  fFast.RunItems(ThreadItem, length(fItemThread));
  others := false;
  missed := false;
  for i := 0 to high(fItemThread) do
    if fItemThread[i] = TThreadID(0) then
      missed := true
    else if fItemThread[i] <> GetCurrentThreadId then
      others := true;
  Check(not missed and others, 'every item run, some on the pool');
  // the base class: in order, on this thread
  FillCharFast(fItemThread[0], length(fItemThread) * SizeOf(fItemThread[0]), 0);
  fCpu.RunItems(ThreadItem, length(fItemThread));
  others := false;
  for i := 0 to high(fItemThread) do
    if fItemThread[i] <> GetCurrentThreadId then
      others := true;
  Check(not others, 'RunItems of the reference backend on this thread');
  one := nil;
  all := nil;
  tmp := '';
  try
    // BF16 widened (embedding rows of 4096 values per item and a rest),
    // Q8_0 and Q4_0 quantized row by row on the pool
    for w := low(w) to high(w) do
      if w in [idtF32, idtQ8_0, idtQ4_0] then
      begin
        one := TQwen3Model.Create(dir, fCpu, w);
        all := TQwen3Model.Create(dir, fFast, w);
        CheckUtf8(SameMatrices(one, all, detail), '% on all cores: %',
          [INFER_DTYPE_NAME[w], detail]);
        FreeAndNil(all);
        FreeAndNil(one);
      end;
    // F16 matrices of a GGUF file widened on the pool
    one := TQwen3Model.CreateFromGguf(gdir + 'untied-f16.gguf', fCpu);
    all := TQwen3Model.CreateFromGguf(gdir + 'untied-f16.gguf', fFast);
    CheckUtf8(SameMatrices(one, all, detail), 'F16 GGUF on all cores: %', [detail]);
    FreeAndNil(all);
    FreeAndNil(one);
    // a NaN in the last row of a matrix: refused by name from the pool too
    tmp := MakePath([GetSystemPath(spTemp), 'lai-cores-' +
      Int64ToUtf8(GetTickCount64)], true);
    ForceDirectories(tmp);
    CopyFile(dir + 'config.json', tmp + 'config.json', false);
    st := StringFromFile(dir + 'model.safetensors');
    hdr := _JsonFast(copy(st, 9, PInteger(st)^));
    pos := 8 + PInteger(st)^ + _Safe(hdr)^.O['model.layers.1.mlp.up_proj.weight']^.
      A['data_offsets']^.Values[1] - 2;
    FastSetRawByteString(bad, pointer(st), length(st));
    PWord(@PByteArray(bad)^[pos])^ := $7fc0; // BF16 quiet NaN
    FileFromString(bad, tmp + 'model.safetensors');
    why := '';
    try
      TQwen3Model.Create(tmp, fFast, idtQ8_0).Free;
    except
      on E: EInferError do
        why := StringToUtf8(E.Message);
    end;
    CheckUtf8(PosEx('model.layers.1.mlp.up_proj.weight has a NaN or infinite weight ' +
      'at row 159 column 63', why) > 0, 'a NaN refused on the pool: %', [why]);
  finally
    all.Free;
    one.Free;
    if tmp <> '' then
    begin
      DirectoryDeleteAll(tmp);
      RemoveDir(tmp);
    end;
  end;
end;

const
  HF_MATRICES: array[0..6] of RawUtf8 = (
    'self_attn.q_proj.weight', 'self_attn.k_proj.weight', 'self_attn.v_proj.weight',
    'self_attn.o_proj.weight', 'mlp.gate_proj.weight', 'mlp.up_proj.weight',
    'mlp.down_proj.weight');

/// the lowest cosine between a quantized matrix of aModel and the same weights
// in aFile (BF16), and the matrix it belongs to
function SourceCosine(aModel: TQwen3Model; aFile: TSafeTensorsFile;
  out aWorst: RawUtf8): double;
var
  i, k, n, r, c: PtrInt;
  w: array[0..6] of TInferWeight;
  rows, cols: array[0..6] of PtrInt;
  t: PInferTensor;
  mine: TSingleDynArray;
  name: RawUtf8;
  a, b, dot, na, nb, cs: double;
begin
  aWorst := '';
  result := 2;
  for i := -1 to aModel.Config.Layers - 1 do
  begin
    LayerMatrices(aModel, i, w, rows, cols);
    n := 7;
    if i < 0 then
      n := 1;
    for k := 0 to n - 1 do
    begin
      if i < 0 then
        name := 'model.embed_tokens.weight'
      else
        name := FormatUtf8('model.layers.%.%', [i, HF_MATRICES[k]]);
      if not (w[k].DType in INFER_BLOCK_DTYPES) then
      begin
        aWorst := FormatUtf8('% is %', [name, INFER_DTYPE_NAME[w[k].DType]]);
        result := -1;
        exit;
      end;
      t := aFile.Tensor(name);
      SetLength(mine, cols[k]);
      dot := 0;
      na := 0;
      nb := 0;
      for r := 0 to rows[k] - 1 do
      begin
        InferRowToF32(w[k].Data, w[k].DType, r, cols[k], pointer(mine));
        for c := 0 to cols[k] - 1 do
        begin
          a := mine[c];
          // the BF16 weight, widened exactly into the same buffer
          PCardinal(@mine[c])^ := cardinal(PWordArray(t^.Data)^[r * cols[k] + c]) shl 16;
          b := mine[c];
          dot := dot + a * b;
          na := na + a * a;
          nb := nb + b * b;
        end;
      end;
      cs := dot / Sqrt(na * nb);
      if cs < result then
      begin
        result := cs;
        aWorst := name;
      end;
    end;
  end;
end;

/// the lowest cosine between the matrices of two models of one architecture:
// every 61st embedding row (read per token), every layer matrix and the head
function ModelCosine(a, b: TQwen3Model; out aWorst: RawUtf8): double;
var
  i, k, n, r, h: PtrInt;
  wa, wb: array[0..6] of TInferWeight;
  rows, cols: array[0..6] of PtrInt;
  ra, rb: TSingleDynArray;
  id: integer;
  dot, na, nb, cs: double;

  procedure Add(aCount: PtrInt);
  var
    j: PtrInt;
  begin
    for j := 0 to aCount - 1 do
    begin
      dot := dot + ra[j] * rb[j];
      na := na + ra[j] * ra[j];
      nb := nb + rb[j] * rb[j];
    end;
  end;

  procedure Take(const aName: RawUtf8);
  begin
    cs := dot / Sqrt(na * nb);
    if cs < result then
    begin
      result := cs;
      aWorst := aName;
    end;
  end;

begin
  result := 2;
  aWorst := '';
  h := a.Config.Hidden;
  SetLength(ra, h);
  SetLength(rb, h);
  dot := 0;
  na := 0;
  nb := 0;
  id := 0;
  while id < a.Config.VocabSize do
  begin
    a.Embed(@id, 1, pointer(ra));
    b.Embed(@id, 1, pointer(rb));
    Add(h);
    inc(id, 61);
  end;
  Take('embedding');
  for i := -1 to a.Config.Layers - 1 do
  begin
    LayerMatrices(a, i, wa, rows, cols);
    LayerMatrices(b, i, wb, rows, cols);
    n := 7;
    if i < 0 then
      n := 1;
    for k := 0 to n - 1 do
    begin
      SetLength(ra, cols[k]);
      SetLength(rb, cols[k]);
      dot := 0;
      na := 0;
      nb := 0;
      for r := 0 to rows[k] - 1 do
      begin
        InferRowToF32(wa[k].Data, wa[k].DType, r, cols[k], pointer(ra));
        InferRowToF32(wb[k].Data, wb[k].DType, r, cols[k], pointer(rb));
        Add(cols[k]);
      end;
      if i < 0 then
        Take('head')
      else
        Take(FormatUtf8('layer % % (% against %)', [i, HF_MATRICES[k],
          INFER_DTYPE_NAME[wa[k].DType], INFER_DTYPE_NAME[wb[k].DType]]));
    end;
  end;
end;

/// vendor/models/qwen3-0.6b-q8_0.gguf next to the model folder, '' if absent
function RealGguf(const aModelDir: TFileName): TFileName;
begin
  result := ExpandFileName(IncludeTrailingPathDelimiter(aModelDir) + '..' +
    PathDelim + 'qwen3-0.6b-q8_0.gguf');
  if not FileExists(result) then
    result := '';
end;

procedure TTestInferQwen3.Qwen3Gguf;
var
  dir, gguf: TFileName;
  g: TQwen3Model;
  st: TSafeTensorsFile;
  detail: RawUtf8;
  cs: double;
  timer: TPrecisionTimer;
begin
  dir := RealModel;
  if dir = '' then
    exit;
  gguf := RealGguf(dir);
  if gguf = '' then
  begin
    CheckUtf8(GetEnvironmentVariable('LAI_REQUIRE_MODEL') <> '1',
      'LAI_REQUIRE_MODEL=1 but no vendor/models/qwen3-0.6b-q8_0.gguf');
    AddConsole('SKIP Qwen3 GGUF: no vendor/models/qwen3-0.6b-q8_0.gguf ' +
      '(Qwen/Qwen3-0.6B-GGUF, see docs/native-inference.md)');
    exit;
  end;
  g := nil;
  st := nil;
  try
    timer.Start;
    g := TQwen3Model.CreateFromGguf(gguf, fFast);
    AddConsole(FormatString('Qwen3-0.6B GGUF loaded in %', [timer.Stop]));
    Check(g.Weights = idtQ8_0, 'Q8_0 file');
    Check(g.Config.TiedEmbeddings and (g.Config.Layers = 28) and
      (g.Config.HeadDim = 128) and (g.Config.MaxPositions = 40960), 'settings');
    // Qwen's file holds other weights than the BF16 release of the reference
    // revision (token_embd alone is the bytes of ggml's quantizer on it; in
    // the layers, scales differ in most blocks and values by a few percent):
    // every matrix close to its BF16 weights - one mapped to the wrong tensor
    // has a cosine near 0
    st := TSafeTensorsFile.Create(IncludeTrailingPathDelimiter(dir) +
      'model.safetensors');
    cs := SourceCosine(g, st, detail);
    AddConsole(FormatString('GGUF matrices against the BF16 weights: lowest ' +
      'cosine % (%)', [cs, detail]));
    // measured 2026-10-15: 0.9998 at worst (layer 2 down_proj)
    CheckUtf8(cs >= 0.999, 'GGUF matrices like the BF16 weights: % %', [cs, detail]);
  finally
    st.Free;
    g.Free;
  end;
  // the gate of Q8_0, but quantized from other weights: greedy leaves
  // raw_fox at a step the reference was 0.71 sure of (measured 2026-10-15),
  // logits cosine 0.997 and max error 1.24 at worst
  Qwen3Quantized(idtQ8_0, 0.98, 3, 1, gguf);
end;

procedure TTestInferQwen3.Qwen3GgufQ4KM;
var
  dir, gguf: TFileName;
  g: TQwen3Model;
  st: TSafeTensorsFile;
  detail: RawUtf8;
  cs: double;
begin
  dir := RealModel;
  if dir = '' then
    exit;
  gguf := ExpandFileName(IncludeTrailingPathDelimiter(dir) + '..' + PathDelim +
    'qwen3-0.6b-q4_k_m.gguf');
  if not FileExists(gguf) then
  begin
    CheckUtf8(GetEnvironmentVariable('LAI_REQUIRE_MODEL') <> '1',
      'LAI_REQUIRE_MODEL=1 but no vendor/models/qwen3-0.6b-q4_k_m.gguf');
    AddConsole('SKIP Qwen3 Q4_K_M: no vendor/models/qwen3-0.6b-q4_k_m.gguf ' +
      '(unsloth/Qwen3-0.6B-GGUF, see docs/native-inference.md)');
    exit;
  end;
  // unsloth's file mixes Q4_K and Q6_K (token_embd, half of attn_v and
  // ffn_down) and was quantized with an importance matrix: every matrix still
  // close to the BF16 weights - a wrong tensor or a broken K-quant unpacking
  // would not be
  g := TQwen3Model.CreateFromGguf(gguf, fFast);
  st := nil;
  try
    Check(g.Weights = idtQ4_K, 'Q4_K layers');
    Check(g.Head.DType = idtQ6_K, 'a Q6_K head (tied to token_embd)');
    st := TSafeTensorsFile.Create(IncludeTrailingPathDelimiter(dir) +
      'model.safetensors');
    cs := SourceCosine(g, st, detail);
    AddConsole(FormatString('Q4_K_M matrices against the BF16 weights: lowest ' +
      'cosine % (%)', [cs, detail]));
    CheckUtf8(cs >= 0.99, 'Q4_K_M matrices like the BF16 weights: % %', [cs, detail]);
  finally
    st.Free;
    g.Free;
  end;
  // measured 2026-10-15 (NEON, exact block sums): logits cosine 0.867
  // (chat_tool) to 0.990, max error up to 9.0; greedy leaves the reference
  // where it was 1.37 sure (chat_en answers "Paris." with a full stop) - far
  // better than Q4_0, still no greedy condition for a 0.6B model
  // - 2026-11-19: the float attention sums its values in tiles of 128 keys
  // (another rounding order): chat_tool 0.867 -> 0.799 on NEON while its Q8_0
  // case went 0.997 -> 0.998 - this case amplifies any rounding, the bound
  // only catches gross errors (wrong weights give a cosine near 0); the other
  // prompts are shorter than one tile and keep 0.8
  Qwen3Quantized(idtQ4_K, 0.8, 12, 1e9, gguf, 'qwen3', '', 0.75);
end;

procedure TTestInferQwen3.Qwen3GgufQ51;
var
  dir, gguf: TFileName;
  g: TQwen3Model;
  st: TSafeTensorsFile;
  detail: RawUtf8;
  cs: double;
begin
  dir := RealModel;
  if dir = '' then
    exit;
  gguf := ExpandFileName(IncludeTrailingPathDelimiter(dir) + '..' + PathDelim +
    'qwen3-0.6b-q5_1.gguf');
  if not FileExists(gguf) then
  begin
    CheckUtf8(GetEnvironmentVariable('LAI_REQUIRE_MODEL') <> '1',
      'LAI_REQUIRE_MODEL=1 but no vendor/models/qwen3-0.6b-q5_1.gguf');
    AddConsole('SKIP Qwen3 Q5_1: no vendor/models/qwen3-0.6b-q5_1.gguf ' +
      '(tools/infer-ref/quantize_q5_1.py, see docs/native-inference.md)');
    exit;
  end;
  // every matrix Q5_1, quantized from model.safetensors itself: close to its
  // BF16 weights - a wrong minimum or fifth bit would not be
  g := TQwen3Model.CreateFromGguf(gguf, fFast);
  st := nil;
  try
    Check(g.Weights = idtQ5_1, 'Q5_1 layers');
    Check(g.Head.DType = idtQ5_1, 'a Q5_1 head (tied to token_embd)');
    st := TSafeTensorsFile.Create(IncludeTrailingPathDelimiter(dir) +
      'model.safetensors');
    cs := SourceCosine(g, st, detail);
    AddConsole(FormatString('Q5_1 matrices against the BF16 weights: lowest ' +
      'cosine % (%)', [cs, detail]));
    // measured 2026-11-17: 0.9992 at worst (layer 16 down_proj)
    CheckUtf8(cs >= 0.998, 'Q5_1 matrices like the BF16 weights: % %', [cs, detail]);
  finally
    st.Free;
    g.Free;
  end;
  // measured 2026-11-17 (RTX 5090, AVX2): logits cosine 0.979 (chat_en) to
  // 0.991, max error 4.3; greedy leaves the reference where it was 0.65 sure
  // at most - the margin gate of Q8_0
  Qwen3Quantized(idtQ5_1, 0.97, 5.5, 1, gguf);
end;

procedure TTestInferQwen3.Qwen3GreedyMatchesReference;
var
  dir, refdir: TFileName;
  ref: TInferRefSet;
  model: TQwen3Model;
  ctx: TQwen3Context;
  prompts, p: PDocVariantData;
  ids: PIntegerArray;
  i, n, diff: PtrInt;
  prompt, mine: TIntegerDynArray;
  margin: double;
  detail: RawUtf8;
  timer: TPrecisionTimer;
begin
  dir := RealModel;
  if dir = '' then
    exit;
  refdir := FindInferRefDir('qwen3');
  if CheckFailed(refdir <> '', 'qwen3 reference found') then
    exit;
  ref := TInferRefSet.CreateFromFolder(refdir);
  model := nil;
  try
    model := TQwen3Model.Create(dir, fFast);
    prompts := ref.Manifest^.A['prompts'];
    for i := 0 to prompts^.Count - 1 do
    begin
      p := _Safe(prompts^.Values[i]);
      ids := ref.I32(p^.U['id'] + '.ids', n);
      SetLength(prompt, n);
      MoveFast(ids^, prompt[0], n * SizeOf(integer));
      ctx := model.NewContext;
      try
        timer.Start;
        mine := model.Greedy(ctx, prompt, 48, [151645, 151643]);
        timer.Stop;
      finally
        ctx.Free;
      end;
      diff := GreedyDiff(mine, ref, p^.U['id'], margin, detail);
      CheckUtf8(diff < 0, '% differs at step % (reference margin %, %)',
        [p^.U['id'], diff, margin, detail]);
      AddConsole(FormatString('% greedy: % + % tokens in %, identical',
        [p^.U['id'], n, length(mine), timer.Time]));
    end;
  finally
    model.Free;
    ref.Free;
  end;
end;


procedure TTestInferQwen3.DecoderFamilies;
var
  dir, gdir, tmp: TFileName;
  m: TDecoderModel;
  i: PtrInt;
  attention: boolean;

  function Refused(const aFolder, aGguf: TFileName; const aWhy: RawUtf8): boolean;
  begin
    result := false;
    try
      if aGguf <> '' then
        NewDecoderModelFromGguf(aGguf, fCpu).Free
      else
        NewDecoderModel(aFolder, fCpu).Free;
    except
      on E: EInferError do
        result := PosEx(aWhy, StringToUtf8(E.Message)) > 0;
    end;
  end;

begin
  Check(DecoderModelClass('qwen3') = TQwen3Model, 'model_type qwen3');
  Check(DecoderModelClassOfArchitecture('qwen3') = TQwen3Model, 'architecture qwen3');
  Check(DecoderModelClass('qwen3_moe') = TQwen3MoeModel, 'model_type qwen3_moe');
  Check(DecoderModelClassOfArchitecture('qwen3moe') = TQwen3MoeModel,
    'architecture qwen3moe');
  Check(DecoderModelClass('qwen2') = TQwen2Model, 'model_type qwen2');
  Check(DecoderModelClass('llama') = nil, 'model_type llama: none');
  Check(DecoderModelClassOfArchitecture('llama') = nil, 'architecture llama: none');
  // registered once: a second registration changes nothing
  RegisterDecoderModel(TQwen3Model);
  Check(DecoderModelClass('qwen3') = TQwen3Model, 'still TQwen3Model');
  dir := FindInferRefDir('tiny-qwen3');
  gdir := FindInferRefDir('tiny-qwen3-gguf');
  if CheckFailed((dir <> '') and (gdir <> ''), 'tiny-qwen3 and its GGUF found') then
    exit;
  Check(DecoderModelClassOfFolder(dir) = TQwen3Model, 'the folder is qwen3');
  m := NewDecoderModel(dir, fCpu, idtQ8_0);
  try
    Check(m is TQwen3Model, 'NewDecoderModel: a TQwen3Model');
    Check(m.Weights = idtQ8_0, 'the weights asked for');
    CheckEqual(length(m.Config.Spec), m.Config.Layers, 'a kind per layer');
    attention := true;
    for i := 0 to high(m.Config.Spec) do
      if (m.Config.Spec[i].Mixer <> dmAttention) or (m.Config.Spec[i].Ffn <> dfDense) then
        attention := false;
    Check(attention, 'every layer attention and dense');
    Check(m.HasOnly(dmAttention, dfDense), 'HasOnly');
  finally
    m.Free;
  end;
  m := NewDecoderModelFromGguf(gdir + 'q8_0.gguf', fCpu);
  try
    Check(m is TQwen3Model, 'NewDecoderModelFromGguf: a TQwen3Model');
    CheckEqual(length(m.Config.Spec), m.Config.Layers, 'a kind per layer (GGUF)');
  finally
    m.Free;
  end;
  Check(Refused('', gdir + 'bad-arch.gguf', 'not supported'), 'GGUF of another architecture');
  // a folder of another model_type, and one without config.json
  tmp := MakePath([GetSystemPath(spTemp), 'lai-dec-' + Int64ToUtf8(GetTickCount64)], true);
  ForceDirectories(tmp);
  try
    Check(Refused(tmp, '', 'cannot read'), 'no config.json');
    FileFromString(StringReplaceAll(StringFromFile(dir + 'config.json'),
      '"qwen3"', '"llama"'), tmp + 'config.json');
    Check(Refused(tmp, '', 'not supported'), 'model_type llama');
  finally
    DirectoryDeleteAll(tmp);
  end;
end;


/// the bytes of a matrix of aRows x aCols as stored
function MatrixBytes(const w: TInferWeight; aRows, aCols: PtrInt): PtrInt;
begin
  result := (aRows * aCols div INFER_DTYPE_BLOCK[w.DType]) * INFER_DTYPE_SIZE[w.DType];
end;

procedure TTestInferQwen3.TinyMoeMatchesReference;
var
  dir: TFileName;
  ref: TInferRefSet;
  model: TDecoderModel;
  full, step, ctx: TDecoderContext;
  ids: PIntegerArray;
  n, i, k, v, vocab, diff: PtrInt;
  all, one: TSingleDynArray;
  prompt, mine: TIntegerDynArray;
  same: boolean;
  margin: double;
  detail: RawUtf8;
begin
  dir := FindInferRefDir('tiny-qwen3moe');
  if CheckFailed(dir <> '', 'tiny-qwen3moe found') then
    exit;
  ref := TInferRefSet.CreateFromFolder(dir);
  model := nil;
  full := nil;
  step := nil;
  try
    model := NewDecoderModel(dir, fCpu);
    Check(model is TQwen3MoeModel, 'qwen3_moe: a TQwen3MoeModel');
    CheckEqual(model.Config.Experts, 8, 'experts');
    CheckEqual(model.Config.ExpertsUsed, 2, 'experts per token');
    CheckEqual(model.Config.ExpertIntermediate, 64, 'expert width');
    Check(model.Config.NormTopK, 'norm_topk_prob');
    Check((model.Config.Spec[0].Ffn = dfMoe) and (model.Config.Spec[1].Ffn = dfDense) and
      (model.Config.Spec[2].Ffn = dfMoe), 'layer 1 dense (mlp_only_layers)');
    Check(not model.HasOnly(dmAttention, dfDense), 'not only dense layers');
    // every state: layer00_mlp is the mixture of experts of layer 0; three
    // layers, so up to 3e-6 apart where tiny-qwen3 stays within 2e-6
    for k := 0 to 2 do
      CheckStates(TQwen3Model(model), ref, FormatUtf8('case%', [k]), 5e-6, 2e-5, true);
    // one token at a time (one row per expert) = the prefill (rows gathered)
    vocab := model.Config.VocabSize;
    ids := ref.I32('case2.ids', n);
    full := model.NewContext;
    step := model.NewContext;
    SetLength(all, n * vocab);
    SetLength(one, vocab);
    model.Forward(full, ids, n, pointer(all), true);
    same := true;
    for i := 0 to n - 1 do
    begin
      model.Forward(step, @ids^[i], 1, pointer(one));
      for v := 0 to vocab - 1 do
        if PCardinal(@one[v])^ <> PCardinal(@all[i * vocab + v])^ then
          same := false;
    end;
    Check(same, 'cached logits bit-identical to the full pass');
    step.Reset;
    model.Forward(step, ids, 4, nil);
    model.Forward(step, @ids^[4], n - 4, pointer(one));
    Check(CompareMem(pointer(one), @all[(n - 1) * vocab], vocab * SizeOf(single)),
      'prefill in two chunks');
    // greedy continuations
    for k := 0 to 2 do
    begin
      ids := ref.I32(FormatUtf8('case%.ids', [k]), n);
      SetLength(prompt, n);
      MoveFast(ids^, prompt[0], n * SizeOf(integer));
      ctx := model.NewContext;
      try
        mine := model.Greedy(ctx, prompt, 16, [2]);
      finally
        ctx.Free;
      end;
      diff := GreedyDiff(mine, ref, FormatUtf8('case%', [k]), margin, detail);
      CheckUtf8(diff < 0, 'MoE case% differs at step % (margin %, %)',
        [k, diff, margin, detail]);
    end;
    // the top-k weights not renormed
    FreeAndNil(step);
    FreeAndNil(full);
    FreeAndNil(model);
    dir := MakePath([dir, 'unnormed'], true);
    ref.Free;
    ref := TInferRefSet.CreateFromFolder(dir);
    model := TQwen3MoeModel.Create(dir, fCpu);
    Check(not model.Config.NormTopK, 'norm_topk_prob false');
    CheckStates(TQwen3Model(model), ref, 'case0', 5e-6, 2e-5, true);
  finally
    step.Free;
    full.Free;
    model.Free;
    ref.Free;
  end;
end;

procedure TTestInferQwen3.TinyMoeQuantized;
var
  dir, gdir: TFileName;
  ref: TInferRefSet;
  a, c, g: TDecoderModel;
  ca, cc: TDecoderContext;
  la, lc: TSingleDynArray;
  ids: PIntegerArray;
  n, m, k, v, l, e: PtrInt;
  cmp: TInferCompare;
  same: boolean;
  t: TInferDType;
  f: RawUtf8;

  function Refused(const aFile, aWhy: RawUtf8): boolean;
  begin
    result := false;
    try
      TQwen3MoeModel.CreateFromGguf(gdir + Utf8ToString(aFile), fCpu).Free;
    except
      on E: EInferError do
        result := PosEx(aWhy, StringToUtf8(E.Message)) > 0;
    end;
  end;

begin
  dir := FindInferRefDir('tiny-qwen3moe');
  if CheckFailed(dir <> '', 'tiny-qwen3moe found') then
    exit;
  gdir := MakePath([dir, 'gguf'], true);
  ref := TInferRefSet.CreateFromFolder(dir);
  a := nil;
  c := nil;
  g := nil;
  try
    // Q8_0 at load: the router stays F32, the experts in Q8_0
    a := TQwen3MoeModel.Create(dir, fCpu, idtQ8_0);
    c := TQwen3MoeModel.Create(dir, fFast, idtQ8_0);
    Check(a.Layers[0].Router.DType = idtF32, 'router in F32');
    Check(a.Layers[0].ExpertGate[3].DType = idtQ8_0, 'experts in Q8_0');
    v := a.Config.VocabSize;
    for k := 0 to 2 do
    begin
      ids := ref.I32(FormatUtf8('case%.ids', [k]), n);
      SetLength(la, n * v);
      SetLength(lc, n * v);
      ca := a.NewContext;
      cc := c.NewContext;
      try
        a.Forward(ca, ids, n, pointer(la), true);
        c.Forward(cc, ids, n, pointer(lc), true);
      finally
        ca.Free;
        cc.Free;
      end;
      cmp := InferCompare(pointer(lc), pointer(la), n * v, 2e-2, 1e-2);
      CheckUtf8(InferCompareOk(cmp), 'MoE case % Q8_0 float path: %',
        [k, InferCompareText(cmp)]);
      // the router of this tiny model is sharp (logits spread by 0.6 weights):
      // Q8_0 moves a state by up to 0.04 per layer, and token 5 of case 1 by
      // 0.2 in layer 2 - measured 2026-10-17 max 0.21, cosine 0.9991
      cmp := InferCompare(pointer(la), ref.F32(FormatUtf8('case%.logits', [k]), m),
        n * v, 0.3, 0.3);
      CheckUtf8(InferCompareOk(cmp) and (cmp.Cosine > 0.998), 'MoE case % Q8_0 vs FP32: %',
        [k, InferCompareText(cmp)]);
      AddConsole(FormatString('MoE case % Q8_0 vs FP32: %', [k, InferCompareText(cmp)]));
    end;
    FreeAndNil(c);
    // GGUF with 3-D expert tensors: every expert byte for byte our own
    // quantization of it (ggml's reference quantizers), the settings alike
    for t := idtQ8_0 to idtQ4_0 do
    begin
      if t = idtQ8_0 then
        f := 'q8_0.gguf'
      else
        f := 'q4_0.gguf';
      FreeAndNil(a);
      FreeAndNil(g);
      a := TQwen3MoeModel.Create(dir, fCpu, t);
      g := NewDecoderModelFromGguf(gdir + Utf8ToString(f), fCpu);
      Check(g is TQwen3MoeModel, 'qwen3moe: a TQwen3MoeModel');
      Check((g.Config.Experts = a.Config.Experts) and
        (g.Config.ExpertsUsed = a.Config.ExpertsUsed) and
        (g.Config.ExpertIntermediate = a.Config.ExpertIntermediate) and
        g.Config.NormTopK, 'the expert settings of the file');
      Check((g.Config.Spec[0].Ffn = dfMoe) and (g.Config.Spec[1].Ffn = dfDense) and
        (g.Config.Spec[2].Ffn = dfMoe), 'dense where ffn_gate_inp is missing');
      same := true;
      for l := 0 to g.Config.Layers - 1 do
        if g.Config.Spec[l].Ffn = dfMoe then
        begin
          if not CompareMem(g.Layers[l].Router.Data, a.Layers[l].Router.Data,
               g.Config.Experts * g.Config.Hidden * SizeOf(single)) then
            same := false;
          for e := 0 to g.Config.Experts - 1 do
            if (g.Layers[l].ExpertGate[e].DType <> t) or
               (g.Layers[l].ExpertDown[e].DType <> t) or
               not CompareMem(g.Layers[l].ExpertGate[e].Data, a.Layers[l].ExpertGate[e].Data,
                 MatrixBytes(g.Layers[l].ExpertGate[e], 64, 64)) or
               not CompareMem(g.Layers[l].ExpertUp[e].Data, a.Layers[l].ExpertUp[e].Data,
                 MatrixBytes(g.Layers[l].ExpertUp[e], 64, 64)) or
               not CompareMem(g.Layers[l].ExpertDown[e].Data, a.Layers[l].ExpertDown[e].Data,
                 MatrixBytes(g.Layers[l].ExpertDown[e], 64, 64)) then
              same := false;
        end
        else if not CompareMem(g.Layers[l].Gate.Data, a.Layers[l].Gate.Data,
                  MatrixBytes(g.Layers[l].Gate, 160, 64)) then
          same := false;
      CheckUtf8(same, '% experts and router like ours', [f]);
    end;
    // the Q4_0 file decodes: its logits close to our Q4_0 model of the same
    // bytes (the embedding is Q8_0 in the file, BF16 in ours)
    ids := ref.I32('case0.ids', n);
    SetLength(la, n * v);
    SetLength(lc, n * v);
    ca := a.NewContext;
    cc := g.NewContext;
    try
      a.Forward(ca, ids, n, pointer(la), true);
      g.Forward(cc, ids, n, pointer(lc), true);
    finally
      ca.Free;
      cc.Free;
    end;
    cmp := InferCompare(pointer(lc), pointer(la), n * v, 0.1, 0.1);
    CheckUtf8(InferCompareOk(cmp) and (cmp.Cosine > 0.999), 'Q4_0 GGUF vs ours: %',
      [InferCompareText(cmp)]);
    Check(Refused('bad-experts.gguf', 'shaped'), 'experts one short refused');
  finally
    g.Free;
    c.Free;
    a.Free;
    ref.Free;
  end;
end;

procedure TTestInferQwen3.RouteTapeReplays;
const
  A: array[0..5] of integer = (5, 17, 33, 9, 70, 41);
  B: array[0..5] of integer = (88, 3, 52, 61, 12, 29);
var
  dir: TFileName;
  model: TDecoderModel;
  c1, c2: TDecoderContext;
  tape: TDecoderRouteTape;
  l1, l2, l3: TSingleDynArray;
  v, routes, i: PtrInt;
  raised: boolean;
  x, y: array[0..7] of single;
  cx, cy: array[0..1] of integer;
  wx, wy: array[0..1] of single;
begin
  dir := FindInferRefDir('tiny-qwen3moe');
  if CheckFailed(dir <> '', 'tiny-qwen3moe found') then
    exit;
  model := nil;
  c1 := nil;
  c2 := nil;
  tape := TDecoderRouteTape.Create;
  try
    model := TQwen3MoeModel.Create(dir, fCpu);
    v := model.Config.VocabSize;
    SetLength(l1, v);
    SetLength(l2, v);
    SetLength(l3, v);
    c1 := model.NewContext;
    c2 := model.NewContext;
    // without a tape: A, and B for the forced choice below
    model.Forward(c1, @A[0], length(A), pointer(l2));
    c1.Reset;
    model.Forward(c1, @B[0], length(B), pointer(l3));
    c1.Reset;
    model.RouteTape := tape;
    tape.Mode := drmRecord;
    model.Forward(c1, @A[0], length(A), pointer(l1));
    Check(SameBits(pointer(l1), pointer(l2), v), 'recording leaves the logits as they were');
    // two layers with experts, one route per token in each
    routes := length(A) * 2;
    CheckUtf8(tape.Pending = routes, '% routes recorded', [tape.Pending]);
    tape.Mode := drmReplay;
    model.Forward(c2, @A[0], length(A), pointer(l2));
    Check(SameBits(pointer(l1), pointer(l2), v), 'the same tokens replayed: the same bits');
    CheckUtf8((tape.Routes = routes) and (tape.Differs = 0) and (tape.Pending = 0),
      'replayed %, differing %, pending %', [tape.Routes, tape.Differs, tape.Pending]);
    // nothing left to replay
    raised := false;
    try
      model.Forward(c2, @A[0], 1, pointer(l2));
    except
      on EInferError do
        raised := true;
    end;
    Check(raised, 'replay with nothing recorded');
    // Route itself: the recorded experts and weights handed out bit for bit,
    // whatever the logits of the replaying run - here experts 0 and 1 against
    // 7 and 6, the gap between the 2nd (6: 0.6) and the best left out (5: 0.5)
    for i := 0 to 7 do
    begin
      x[i] := (7 - i) * 0.25;
      y[i] := i * 0.1;
    end;
    c1.Reset;
    tape.Clear;
    tape.Mode := drmRecord;
    model.Route(@x, @cx, @wx);
    Check((cx[0] = 0) and (cx[1] = 1), 'the two highest logits of x');
    tape.Mode := drmReplay;
    model.Route(@y, @cy, @wy);
    Check((cy[0] = cx[0]) and (cy[1] = cx[1]), 'the recorded experts handed out');
    Check(SameBits(@wy, @wx, 2), 'the recorded weights handed out');
    CheckUtf8((tape.Differs = 1) and (Abs(tape.DiffersGap - 0.1) < 1e-6),
      'one differing choice at a gap of 0.1: %, %', [tape.Differs, tape.DiffersGap]);
    // the choice of A forced on the tokens of B: differing choices, other logits
    c1.Reset;
    c2.Reset;
    tape.Clear;
    tape.Mode := drmRecord;
    model.Forward(c1, @A[0], length(A), pointer(l1));
    tape.Mode := drmReplay;
    model.Forward(c2, @B[0], length(B), pointer(l2));
    CheckUtf8((tape.Differs > 0) and (tape.DiffersGap > 0),
      'other tokens: % differing choices, largest gap %', [tape.Differs, tape.DiffersGap]);
    Check(not SameBits(pointer(l2), pointer(l3), v), 'a forced choice changes the logits');
  finally
    if model <> nil then
      model.RouteTape := nil;
    tape.Free;
    c2.Free;
    c1.Free;
    model.Free;
  end;
end;

procedure TTestInferQwen3.TinyMoeRefused;
var
  dir, tmp: TFileName;
  cfg, why: RawUtf8;

  function LoadRefused(const aFrom, aTo: RawUtf8): boolean;
  begin
    result := false;
    FileFromString(StringReplaceAll(cfg, aFrom, aTo), tmp + 'config.json');
    try
      TQwen3MoeModel.Create(tmp, fCpu).Free;
    except
      on EInferError do
        result := true;
    end;
  end;

begin
  dir := FindInferRefDir('tiny-qwen3moe');
  if CheckFailed(dir <> '', 'tiny-qwen3moe found') then
    exit;
  // LF whatever a checkout made of the line ends: the patterns below rely on it
  cfg := StringReplaceAll(StringFromFile(dir + 'config.json'), #13#10, #10);
  tmp := MakePath([GetSystemPath(spTemp), 'lai-moe-' + Int64ToUtf8(GetTickCount64)], true);
  ForceDirectories(tmp);
  try
    CopyFile(dir + 'model.safetensors', tmp + 'model.safetensors', false);
    Check(not LoadRefused('"x"', '"x"'), 'the copy loads');
    Check(LoadRefused('"decoder_sparse_step": 1', '"decoder_sparse_step": 0'),
      'decoder_sparse_step 0');
    Check(LoadRefused('"num_experts": 8', '"num_expertz": 8'), 'no num_experts');
    Check(LoadRefused('"num_experts_per_tok": 2', '"num_experts_per_tok": 9'),
      'more experts per token than experts');
    Check(LoadRefused('"num_experts": 8', '"num_experts": 7'),
      'the experts of the file one more');
    Check(LoadRefused('"moe_intermediate_size": 64', '"moe_intermediate_size": 32'),
      'the expert width not that of the weights');
    // decoder_sparse_step 2 and no mlp_only_layers: layers 0 and 2 dense, 1
    // with experts - the file has it the other way round, the dense block of
    // layer 0 is missing (the first tensor looked for)
    FileFromString(StringReplaceAll(StringReplaceAll(cfg,
      '"decoder_sparse_step": 1', '"decoder_sparse_step": 2'),
      '"mlp_only_layers": [' + #10 + '  1' + #10 + ' ]', '"mlp_only_layers": []'),
      tmp + 'config.json');
    why := '';
    try
      TQwen3MoeModel.Create(tmp, fCpu).Free;
    except
      on E: EInferError do
        why := StringToUtf8(E.Message);
    end;
    CheckUtf8(PosEx('no tensor model.layers.0.mlp.gate_proj.weight', why) > 0,
      'layer kinds other than the file: %', [why]);
    // a qwen3_moe folder is no qwen3 model
    FileFromString(cfg, tmp + 'config.json');
    Check(not LoadRefused('"x"', '"x"'), 'restored');
    try
      TQwen3Model.Create(tmp, fCpu).Free;
      Check(false, 'TQwen3Model loads qwen3_moe');
    except
      on EInferError do
        Check(true);
    end;
  finally
    DirectoryDeleteAll(tmp);
  end;
end;

function TTestInferQwen3.Qwen25Folder: TFileName;
begin
  result := '';
  {$ifdef CPU32}
  AddConsole('SKIP Qwen2.5-0.5B: 2 GB of FP32 weights need a 64-bit process');
  exit;
  {$endif CPU32}
  result := FindVendorModel('qwen2.5-0.5b-instruct' + PathDelim + 'model.safetensors');
  if result <> '' then
  begin
    result := ExtractFilePath(result);
    exit;
  end;
  CheckUtf8(GetEnvironmentVariable('LAI_REQUIRE_MODEL') <> '1',
    'LAI_REQUIRE_MODEL=1 but no vendor/models/qwen2.5-0.5b-instruct/model.safetensors');
  AddConsole('SKIP Qwen2.5-0.5B: no vendor/models/qwen2.5-0.5b-instruct (tools/infer-ref, ' +
    'make_reference_qwen2.py)');
end;

procedure TTestInferQwen3.TinyQwen2MatchesReference;
var
  dir, gdir: TFileName;
  ref: TInferRefSet;
  model: TDecoderModel;
  ctx: TDecoderContext;
  ids: PIntegerArray;
  prompt, mine: TIntegerDynArray;
  logits: TSingleDynArray;
  why: RawUtf8;
  k, n, diff, m: PtrInt;
  margin: double;
  detail: RawUtf8;
  cmp: TInferCompare;
begin
  dir := FindInferRefDir('tiny-qwen2');
  if CheckFailed(dir <> '', 'tiny-qwen2 found') then
    exit;
  ref := TInferRefSet.CreateFromFolder(dir);
  model := nil;
  try
    // the family from config.json, head_dim from hidden / heads
    model := NewDecoderModel(dir, fCpu);
    Check(model is TQwen2Model, 'model_type qwen2: a TQwen2Model');
    CheckEqual(model.Config.HeadDim, 16, 'head_dim = 64 / 4');
    Check((model.Layers[0].QBias <> nil) and (model.Layers[1].VBias <> nil) and
      (model.Layers[0].QNorm = nil), 'biases, no head norm');
    for k := 0 to 2 do
      CheckStates(TQwen2Model(model), ref, FormatUtf8('case%', [k]), 2e-6, 2e-5, true);
    // greedy, through the KV cache
    for k := 0 to 2 do
    begin
      ids := ref.I32(FormatUtf8('case%.ids', [k]), n);
      SetLength(prompt, n);
      MoveFast(ids^, prompt[0], n * SizeOf(integer));
      ctx := model.NewContext;
      try
        mine := model.Greedy(ctx, prompt, 16, [2]);
      finally
        ctx.Free;
      end;
      diff := GreedyDiff(mine, ref, FormatUtf8('case%', [k]), margin, detail);
      CheckUtf8(diff < 0, 'tiny qwen2 case% greedy differs at step % (margin %, %)',
        [k, diff, margin, detail]);
    end;
    FreeAndNil(model);
    // as llama.cpp writes a qwen2 file: no key_length, the biases F32
    gdir := MakePath([dir, 'gguf'], true);
    model := NewDecoderModelFromGguf(gdir + 'q8_0.gguf', fCpu);
    Check(model is TQwen2Model, 'architecture qwen2: a TQwen2Model');
    CheckEqual(model.Config.HeadDim, 16, 'GGUF head_dim = 64 / 4');
    ids := ref.I32('case2.ids', n);
    SetLength(logits, model.Config.VocabSize);
    ctx := model.NewContext;
    try
      model.Forward(ctx, ids, n, pointer(logits));
    finally
      ctx.Free;
    end;
    cmp := InferCompare(pointer(logits),
      @ref.F32('case2.logits', m)^[(n - 1) * model.Config.VocabSize],
      model.Config.VocabSize, 0.05, 0.05);
    CheckUtf8((cmp.NonFinite = 0) and (cmp.Cosine >= 0.999), 'tiny qwen2 Q8_0 GGUF: %',
      [InferCompareText(cmp)]);
    FreeAndNil(model);
    why := '';
    try
      NewDecoderModelFromGguf(gdir + 'bad-nobias.gguf', fCpu).Free;
    except
      on E: EInferError do
        why := StringToUtf8(E.Message);
    end;
    CheckUtf8(PosEx('attn_k.bias', why) > 0, 'a missing bias refused: %', [why]);
  finally
    model.Free;
    ref.Free;
  end;
end;

procedure TTestInferQwen3.Qwen25MatchesReference;
var
  dir, refdir: TFileName;
  ref: TInferRefSet;
  model: TDecoderModel;
  ctx: TDecoderContext;
  prompts, p: PDocVariantData;
  ids: PIntegerArray;
  i, n, diff: PtrInt;
  prompt, mine: TIntegerDynArray;
  margin: double;
  detail: RawUtf8;
  timer: TPrecisionTimer;
begin
  dir := Qwen25Folder;
  if dir = '' then
    exit;
  refdir := FindInferRefDir('qwen25');
  if CheckFailed(refdir <> '', 'qwen25 reference found') then
    exit;
  ref := TInferRefSet.CreateFromFolder(refdir);
  model := nil;
  try
    model := NewDecoderModel(dir, fFast);
    Check(model is TQwen2Model, 'Qwen2.5: a TQwen2Model');
    CheckEqual(model.Config.Layers, 24, 'Qwen2.5-0.5B depth');
    CheckEqual(model.Config.HeadDim, 64, 'head_dim 896 / 14');
    prompts := ref.Manifest^.A['prompts'];
    for i := 0 to prompts^.Count - 1 do
    begin
      p := _Safe(prompts^.Values[i]);
      CheckStates(TQwen2Model(model), ref, p^.U['id'], 2e-3, 2e-3, false);
      ids := ref.I32(p^.U['id'] + '.ids', n);
      SetLength(prompt, n);
      MoveFast(ids^, prompt[0], n * SizeOf(integer));
      ctx := model.NewContext;
      try
        timer.Start;
        mine := model.Greedy(ctx, prompt, 48, [151645, 151643]);
        timer.Stop;
      finally
        ctx.Free;
      end;
      diff := GreedyDiff(mine, ref, p^.U['id'], margin, detail);
      CheckUtf8(diff < 0, 'Qwen2.5 % differs at step % (reference margin %, %)',
        [p^.U['id'], diff, margin, detail]);
      AddConsole(FormatString('Qwen2.5 % greedy: % + % tokens in %', [p^.U['id'], n,
        length(mine), timer.Time]));
    end;
  finally
    model.Free;
    ref.Free;
  end;
end;

procedure TTestInferQwen3.Qwen25Gguf;
var
  dir, gguf: TFileName;
  f: integer;
  q8: TFileName;
  g, g8: TQwen3Model;
  detail: RawUtf8;
  cs: double;
const
  FILES: array[0..1] of TFileName = (
    'qwen2.5-0.5b-instruct-q8_0.gguf', 'qwen2.5-0.5b-instruct-q4_k_m.gguf');
begin
  dir := Qwen25Folder;
  if dir = '' then
    exit;
  for f := 0 to high(FILES) do
  begin
    gguf := FindVendorModel(FILES[f]);
    if gguf = '' then
    begin
      CheckUtf8(GetEnvironmentVariable('LAI_REQUIRE_MODEL') <> '1',
        'LAI_REQUIRE_MODEL=1 but no vendor/models/%', [FILES[f]]);
      AddConsole('SKIP Qwen2.5 GGUF: no vendor/models/%', [FILES[f]]);
      continue;
    end;
    if f = 0 then
      // close, greedy equal up to a step the reference was less sure of than
      // the logits differ: Qwen2.5-0.5B moves more under Q8_0 than Qwen3-0.6B
      // (measured 2026-10-19: cosine 0.990 to 0.995, max error 2.6; the
      // chat_system answer leaves the reference where it was 1.42 sure)
      Qwen3Quantized(idtQ8_0, 0.98, 3, 3, gguf, 'qwen25', dir)
    else
    begin
      // llama.cpp falls back to Q5_0 where a row is no multiple of 256 (hidden
      // 896): Q5_0 for the embedding and most matrices, Q4_K and Q6_K only for
      // ffn_down, Q8_0 for the head and half of attn_v. Against Qwen's Q8_0
      // file, not the BF16 weights: both GGUF files come from another
      // checkpoint than model.safetensors (Q8_0 itself has cosine 0.81 there
      // for layer 9 k_proj, measured 2026-10-19) - every matrix close to its
      // Q8_0 form, which a wrong fifth bit would not be
      q8 := FindVendorModel(FILES[0]);
      if q8 <> '' then
      begin
        g := NewDecoderModelFromGguf(gguf, fFast) as TQwen3Model;
        g8 := nil;
        try
          Check(g.Layers[0].Q.DType = idtQ5_0, 'Q5_0 layer matrices');
          Check(g.Head.DType = idtQ8_0, 'a Q8_0 head');
          g8 := NewDecoderModelFromGguf(q8, fFast) as TQwen3Model;
          cs := ModelCosine(g, g8, detail);
          AddConsole(FormatString('Qwen2.5 Q4_K_M against Q8_0: lowest cosine % (%)',
            [cs, detail]));
          CheckUtf8(cs >= 0.995, 'Qwen2.5 Q4_K_M like Q8_0: % %', [cs, detail]);
        finally
          g8.Free;
          g.Free;
        end;
      end;
      // against the FP32 reference (measured 2026-10-19, NEON): logits cosine
      // 0.968 (chat_tool) to 0.991, max error 3.9; greedy leaves the reference
      // where it was 0.87 sure at most
      Qwen3Quantized(idtQ5_0, 0.95, 6, 2, gguf, 'qwen25', dir);
    end;
  end;
end;



procedure TTestInferQwen3.SlidingWindowMatchesReference;
const
  NAMES: array[0..1] of RawUtf8 = ('tiny-smollm3', 'tiny-qwen3-sliding');
var
  dir: TFileName;
  ref: TInferRefSet;
  model: TDecoderModel;
  ctx: TDecoderContext;
  ids: PIntegerArray;
  prompt, mine: TIntegerDynArray;
  d, k, n, diff: PtrInt;
  margin: double;
  detail: RawUtf8;
  s: TDecoderLayerSpecDynArray;
begin
  for d := 0 to high(NAMES) do
  begin
    dir := FindInferRefDir(NAMES[d]);
    if CheckFailed(dir <> '', Utf8ToString(NAMES[d] + ' found')) then
      continue;
    ref := TInferRefSet.CreateFromFolder(dir);
    model := nil;
    try
      model := NewDecoderModel(dir, fCpu);
      s := model.Config.Spec;
      if d = 0 then
      begin
        Check(model is TSmolLM3Model, 'model_type smollm3: a TSmolLM3Model');
        CheckEqual(model.Config.HeadDim, 16, 'head_dim = 64 / 4');
        Check((s[0].Window = 0) and not s[0].NoRope and (s[1].Window = 6) and
          s[1].NoRope and (s[2].Window = 6) and not s[2].NoRope and
          (s[3].Window = 0) and s[3].NoRope, 'smollm3: the kind of every layer');
        Check((model.Layers[0].QNorm = nil) and (model.Layers[0].QBias = nil),
          'no head norm, no bias');
      end
      else
      begin
        Check(model.ClassType = TQwen3Model, 'model_type qwen3');
        Check((s[0].Window = 0) and (s[1].Window = 5) and not s[0].NoRope and
          not s[1].NoRope, 'qwen3: the window from max_window_layers');
      end;
      // every state of 5 (inside one window), 13 and 29 tokens - SmolLM3 has
      // four layers, twice tiny-qwen2: its final norm differs by 4.03e-6 (5e-6 allowed)
      for k := 0 to 2 do
        CheckStates(TQwen3Model(model), ref, FormatUtf8('case%', [k]),
          2.5e-6 * model.Config.Layers / 2, 2e-5, true);
      // greedy through the sliding cache: 24 tokens wrap the window again and
      // again
      for k := 0 to 2 do
      begin
        ids := ref.I32(FormatUtf8('case%.ids', [k]), n);
        SetLength(prompt, n);
        MoveFast(ids^, prompt[0], n * SizeOf(integer));
        ctx := model.NewContext;
        try
          mine := model.Greedy(ctx, prompt, 24, []);
        finally
          ctx.Free;
        end;
        diff := GreedyDiff(mine, ref, FormatUtf8('case%', [k]), margin, detail);
        CheckUtf8(diff < 0, '% case% greedy differs at step % (margin %, %)',
          [NAMES[d], k, diff, margin, detail]);
      end;
    finally
      model.Free;
      ref.Free;
    end;
  end;
end;

/// feed aIds[0..aCount-1] in chunks of the sizes of aChunks (cycled), the
// logits of every position into aLogits ([aCount, vocab])
procedure FeedChunks(aModel: TDecoderModel; aCtx: TDecoderContext;
  aIds: PIntegerArray; aCount: PtrInt; const aChunks: array of integer;
  var aLogits: TSingleDynArray);
var
  p, c, k: PtrInt;
begin
  SetLength(aLogits, aCount * aModel.Config.VocabSize);
  p := 0;
  k := 0;
  while p < aCount do
  begin
    c := aChunks[k mod length(aChunks)];
    inc(k);
    if c > aCount - p then
      c := aCount - p;
    aModel.Forward(aCtx, @aIds^[p], c, @aLogits[p * aModel.Config.VocabSize], true);
    inc(p, c);
  end;
end;

procedure TTestInferQwen3.KvF16Cache;
var
  dir: TFileName;
  ref: TInferRefSet;
  model: TQwen3Model;
  full, step, f32: TQwen3Context;
  ids: PIntegerArray;
  n, i, vocab, w: PtrInt;
  all, one, all32: TSingleDynArray;
  same, raised: boolean;
  v: PSingleArray;
  len: PtrInt;
begin
  dir := FindInferRefDir('tiny-qwen3');
  if CheckFailed(dir <> '', 'tiny-qwen3 found') then
    exit;
  ref := TInferRefSet.CreateFromFolder(dir);
  model := nil;
  full := nil;
  step := nil;
  f32 := nil;
  try
    // the reference keeps singles: KvF16 is not taken where not announced
    model := TQwen3Model.Create(dir, fCpu);
    model.KvF16 := true;
    ids := ref.I32('case2.ids', n);
    vocab := model.Config.VocabSize;
    SetLength(one, vocab);
    full := model.NewContext;
    model.Forward(full, ids, 3, pointer(one));
    Check(not full.KvF16, 'the reference backend keeps singles');
    FreeAndNil(full);
    FreeAndNil(model);
    model := TQwen3Model.Create(dir, fFast);
    model.KvF16 := true;
    full := model.NewContext;
    step := model.NewContext;
    SetLength(all, n * vocab);
    model.Forward(full, ids, n, pointer(all), true);
    Check(full.KvF16, 'the cache in halves');
    // token by token: the earlier keys come from the cache, rounded as in the
    // full pass - the same bits
    same := true;
    for i := 0 to n - 1 do
    begin
      model.Forward(step, @ids^[i], 1, pointer(one));
      if not SameBits(pointer(one), @all[i * vocab], vocab) then
        same := false;
    end;
    Check(same, 'halves: cached logits bit-identical to the full pass');
    // against the cache in singles: close, not equal
    model.KvF16 := false;
    // a context holding tokens keeps its format
    model.Forward(step, @ids^[0], 1, pointer(one));
    Check(step.KvF16, 'a filled context keeps its halves');
    f32 := model.NewContext;
    SetLength(all32, n * vocab);
    model.Forward(f32, ids, n, pointer(all32), true);
    Check(not f32.KvF16, 'a new context takes singles');
    CheckUtf8(RelError(pointer(all), pointer(all32), n * vocab) < 2e-2,
      'halves within tolerance of singles: %',
      [RelError(pointer(all), pointer(all32), n * vocab)]);
    // Reset: the next Forward takes the setting again, in both directions
    step.Reset;
    model.Forward(step, ids, n, pointer(all), true);
    Check(not step.KvF16 and SameBits(pointer(all), pointer(all32), n * vocab),
      'after Reset: singles, the bits of a new context');
    model.KvF16 := true;
    f32.Reset;
    model.Forward(f32, ids, n, pointer(all32), true);
    Check(f32.KvF16, 'after Reset: halves');
    // a value without a finite half fails the Forward and leaves the context
    // as it was; the next one works again
    v := model.Layers[0].V.Data;
    CheckUtf8(model.Layers[0].V.DType = idtF32, 'tiny V weights as singles', []);
    w := model.Config.Spec[0].KvHeads * model.Config.Spec[0].HeadDim *
      model.Config.Hidden;
    SetLength(one, w);
    MoveFast(v^, pointer(one)^, w * SizeOf(single));
    for i := 0 to w - 1 do
      v^[i] := 1e9;
    len := f32.Length;
    raised := false;
    try
      model.Forward(f32, ids, 2, nil);
    except
      on e: EInferError do
        raised := Pos('has no half float', e.Message) > 0;
    end;
    MoveFast(pointer(one)^, v^, w * SizeOf(single));
    Check(raised, 'a value beyond the halves raises');
    CheckEqual(f32.Length, len, 'the failed Forward left the cache');
    SetLength(one, vocab);
    model.Forward(f32, ids, 1, pointer(one));
    CheckEqual(f32.Length, len + 1, 'and the next one works');
  finally
    f32.Free;
    step.Free;
    full.Free;
    model.Free;
    ref.Free;
  end;
end;

procedure TTestInferQwen3.SlidingWindowCache;
const
  // chunk sizes: one by one (the window moves at every few tokens), around the
  // window of 6, larger than it, and a mix
  PATTERNS: array[0..6] of array[0..3] of integer = (
    (1, 1, 1, 1), (2, 2, 2, 2), (5, 5, 5, 5), (6, 6, 6, 6), (7, 7, 7, 7),
    (13, 13, 13, 13), (3, 11, 1, 20));
  BRANCHED = 8;
var
  dir: TFileName;
  ref: TInferRefSet;
  model: TDecoderModel;
  ctx, full: TDecoderContext;
  backend: TInferBackend;
  b, p, n, m, t, vocab, used, restorable, lost: PtrInt;
  ids, more: PIntegerArray;
  seq, branch: TIntegerDynArray;
  want, got, one: TSingleDynArray;
  raised: boolean;
begin
  dir := FindInferRefDir('tiny-smollm3');
  if CheckFailed(dir <> '', 'tiny-smollm3 found') then
    exit;
  ref := TInferRefSet.CreateFromFolder(dir);
  try
    // 29 tokens of case 2 and its 24 greedy ones: 53 positions, the window of
    // 6 moves on many times
    ids := ref.I32('case2.ids', n);
    more := ref.I32('case2.greedy', m);
    SetLength(seq, n + m);
    MoveFast(ids^, seq[0], n * SizeOf(integer));
    MoveFast(more^, seq[n], m * SizeOf(integer));
    n := length(seq);
    ids := ref.I32('case1.ids', m);
    SetLength(branch, BRANCHED);
    MoveFast(ids^, branch[0], BRANCHED * SizeOf(integer));
    // 2: the fast backend with the cache in halves - every comparison below
    // within it (chunks, windows, branches) must hold bit for bit as well
    for b := 0 to 2 do
    begin
      if b = 0 then
        backend := fCpu
      else
        backend := fFast;
      model := NewDecoderModel(dir, backend);
      model.KvF16 := b = 2;
      ctx := nil;
      full := nil;
      try
        vocab := model.Config.VocabSize;
        // the reference: every key kept, the window only masks
        full := model.NewContext;
        full.FullCache := true;
        FeedChunks(model, full, pointer(seq), n, [n], want);
        CheckUtf8(full.KvF16 = (b = 2), 'backend %: the format of the cache', [b]);
        Check(full.CachedRows(1) >= n, 'FullCache: every row of a window layer');
        // the sliding cache in every chunk pattern: the same bits
        for p := 0 to high(PATTERNS) do
        begin
          FreeAndNil(ctx);
          ctx := model.NewContext;
          FeedChunks(model, ctx, pointer(seq), n, PATTERNS[p], got);
          CheckUtf8(SameBits(pointer(got), pointer(want), n * vocab),
            'backend %, chunks of %: the logits of the full cache', [b, PATTERNS[p][0]]);
          CheckEqual(ctx.Length, n, 'every token cached');
          if p = 0 then
          begin
            // one by one: twice the window per sliding layer, all for a full one
            CheckUtf8((ctx.CachedRows(1) = 12) and (ctx.CachedRows(2) = 12) and
              (ctx.CachedRows(0) >= n) and (ctx.CachedRows(3) >= n),
              'rows kept: % % % %', [ctx.CachedRows(0), ctx.CachedRows(1),
              ctx.CachedRows(2), ctx.CachedRows(3)]);
            Check((ctx.CachedBase(1) >= n - 12) and (ctx.CachedBase(0) = 0),
              'the window has moved on, the full layer not');
          end;
        end;
        // the full cache fed in chunks: the same bits too
        FreeAndNil(ctx);
        ctx := model.NewContext;
        ctx.FullCache := true;
        FeedChunks(model, ctx, pointer(seq), n, PATTERNS[6], got);
        Check(SameBits(pointer(got), pointer(want), n * vocab), 'full cache in chunks');
        // going back: a branch after every length t of a sliding cache fed one
        // by one, against computing prefix and branch again
        restorable := 0;
        lost := 0;
        SetLength(one, BRANCHED * vocab);
        for t := 0 to 40 do
        begin
          FreeAndNil(ctx);
          ctx := model.NewContext;
          FeedChunks(model, ctx, pointer(seq), 40, [1], got);
          // the next token at t sees t - 5 .. t: the rows from there on must
          // still be in both sliding layers, and only then
          CheckUtf8(ctx.Restorable(t) = ((t = 0) or (t - 5 >= MaxPtrInt(ctx.CachedBase(1),
            ctx.CachedBase(2)))), 'Restorable(%) with the window from %',
            [t, ctx.CachedBase(1)]);
          if ctx.Restorable(t) then
          begin
            inc(restorable);
            ctx.Truncate(t);
          end
          else
          begin
            inc(lost);
            raised := false;
            try
              ctx.Truncate(t);
            except
              on EInferError do
                raised := true;
            end;
            Check(raised, 'Truncate to a length whose window is gone');
            CheckEqual(ctx.Length, 40, 'a refused Truncate keeps the cache');
            // Reuse starts again, the window cannot come back
            used := model.Reuse(ctx, pointer(seq), t + 1);
            CheckEqual(used, 0, 'Reuse of a prefix that cannot be restored');
            if t > 0 then
              model.Forward(ctx, pointer(seq), t, nil);
          end;
          model.Forward(ctx, pointer(branch), BRANCHED, pointer(one), true);
          full.Reset;
          if t > 0 then
            model.Forward(full, pointer(seq), t, nil);
          SetLength(got, BRANCHED * vocab);
          model.Forward(full, pointer(branch), BRANCHED, pointer(got), true);
          CheckUtf8(SameBits(pointer(one), pointer(got), BRANCHED * vocab),
            'backend %: a branch after % tokens', [b, t]);
        end;
        CheckUtf8((restorable > 5) and (lost > 5), 'restorable % and lost % lengths',
          [restorable, lost]);
        // a large prefill leaves many rows, the next decode step gives them back
        FreeAndNil(ctx);
        ctx := model.NewContext;
        FeedChunks(model, ctx, pointer(seq), 40, [40], got);
        Check(ctx.CachedRows(1) >= 40, 'rows of the prefill');
        model.Forward(ctx, @seq[40], 1, pointer(one));
        CheckEqual(ctx.CachedRows(1), 12, 'shrunk to twice the window');
        Check(SameBits(pointer(one), @want[40 * vocab], vocab), 'the logits after shrinking');
        // and after a step of a whole window: twice the window as well
        FreeAndNil(ctx);
        ctx := model.NewContext;
        FeedChunks(model, ctx, pointer(seq), 40, [40], got);
        SetLength(got, 6 * vocab);
        model.Forward(ctx, @seq[40], 6, pointer(got), true);
        CheckEqual(ctx.CachedRows(1), 12, 'shrunk by a step of one window');
        Check(SameBits(pointer(got), @want[40 * vocab], 6 * vocab),
          'the logits of that step');
        // Reuse keeps the longest prefix it can go back to
        FreeAndNil(ctx);
        ctx := model.NewContext;
        FeedChunks(model, ctx, pointer(seq), 40, [1], got);
        CheckEqual(model.Reuse(ctx, pointer(seq), n), 40, 'Reuse of the whole cache');
        CheckEqual(ctx.Usable(pointer(seq), 2), 0, 'a short prefix is gone');
        // a full cache can go back to every length
        FreeAndNil(ctx);
        ctx := model.NewContext;
        ctx.FullCache := true;
        FeedChunks(model, ctx, pointer(seq), 40, [1], got);
        for t := 0 to 40 do
          Check(ctx.Restorable(t), 'FullCache: every length restorable');
        raised := false;
        try
          ctx.FullCache := false;
        except
          on EInferError do
            raised := true;
        end;
        Check(raised, 'FullCache changed on a filled context');
        ctx.Reset;
        ctx.FullCache := false;
        FeedChunks(model, ctx, pointer(seq), n, [4], got);
        Check(SameBits(pointer(got), pointer(want), n * vocab),
          'a reset context switched to the sliding cache');
      finally
        ctx.Free;
        full.Free;
        model.Free;
      end;
    end;
  finally
    ref.Free;
  end;
end;

procedure TTestInferQwen3.SlidingWindowConfig;
var
  dir, qdir, tmp: TFileName;
  base, doc: TDocVariantData;
  why: RawUtf8;
  m: TDecoderModel;
  s: TDecoderLayerSpecDynArray;
  nullv: variant;

  procedure Start(const aFrom: TFileName);
  begin
    base.Clear;
    base.InitJsonFromFile(aFrom + 'config.json', JSON_FAST_FLOAT);
    CopyFile(aFrom + 'model.safetensors', tmp + 'model.safetensors', false);
    doc.Clear;
    doc.InitCopy(variant(base), JSON_FAST_FLOAT);
  end;

  function Load: TDecoderModel;
  begin
    FileFromString(doc.ToJson, tmp + 'config.json');
    doc.Clear;
    doc.InitCopy(variant(base), JSON_FAST_FLOAT); // the next change from the file
    result := NewDecoderModel(tmp, fCpu);
  end;

  function Refused: RawUtf8;
  begin
    result := '';
    try
      Load.Free;
    except
      on E: EInferError do
        result := StringToUtf8(E.Message);
    end;
  end;

begin
  dir := FindInferRefDir('tiny-smollm3');
  qdir := FindInferRefDir('tiny-qwen3-sliding');
  if CheckFailed((dir <> '') and (qdir <> ''), 'tiny-smollm3 and tiny-qwen3-sliding found') then
    exit;
  base.InitFast;
  doc.InitFast;
  SetVariantNull(nullv); // JSON null
  tmp := MakePath([GetSystemPath(spTemp), 'lai-d4-' + Int64ToUtf8(GetTickCount64)], true);
  ForceDirectories(tmp);
  try
    Start(dir);
    // no layer_types, no no_rope_layers: as SmolLM3Config derives them - every
    // second layer without RoPE (interval 2), the window on those
    doc.Delete('layer_types');
    doc.Delete('no_rope_layers');
    doc.I['no_rope_layer_interval'] := 2;
    m := Load;
    try
      s := m.Config.Spec;
      Check(not s[0].NoRope and s[1].NoRope and not s[2].NoRope and s[3].NoRope and
        (s[0].Window = 0) and (s[1].Window = 6) and (s[2].Window = 0) and
        (s[3].Window = 6), 'smollm3: kinds from no_rope_layer_interval');
    finally
      m.Free;
    end;
    // without use_sliding_window: no window anywhere
    doc.Delete('layer_types');
    doc.B['use_sliding_window'] := false;
    m := Load;
    try
      s := m.Config.Spec;
      Check((s[1].Window = 0) and (s[2].Window = 0) and s[1].NoRope and s[3].NoRope,
        'smollm3: no window without use_sliding_window');
    finally
      m.Free;
    end;
    // SmolLM3Config keeps sliding_window without use_sliding_window, and the
    // model masks by layer_types: the explicit sliding layers keep it
    doc.B['use_sliding_window'] := false;
    m := Load;
    try
      s := m.Config.Spec;
      Check((s[1].Window = 6) and (s[2].Window = 6) and (s[0].Window = 0),
        'smollm3: explicit sliding layers without use_sliding_window');
    finally
      m.Free;
    end;
    doc.AddOrUpdateValue('sliding_window', nullv);
    why := Refused;
    CheckUtf8(PosEx('without a sliding window', why) > 0,
      'a sliding layer type, sliding_window null: %', [why]);
    doc.I['sliding_window'] := 1 shl 30;
    why := Refused;
    CheckUtf8(PosEx('a sliding_window of', why) > 0, 'a window beyond the bound: %', [why]);
    doc.AddOrUpdateValue('layer_types', _JsonFast(
      '["full_attention","chunked_attention","sliding_attention","full_attention"]'));
    why := Refused;
    CheckUtf8(PosEx('chunked_attention', why) > 0, 'an unknown layer type: %', [why]);
    doc.AddOrUpdateValue('layer_types', _JsonFast('["full_attention"]'));
    why := Refused;
    CheckUtf8(PosEx('layer types for', why) > 0, 'layer types of another count: %', [why]);
    doc.AddOrUpdateValue('no_rope_layers', _JsonFast('[1,0,1]'));
    why := Refused;
    CheckUtf8(PosEx('no_rope_layers for', why) > 0, 'no_rope_layers of another count: %',
      [why]);
    doc.AddOrUpdateValue('no_rope_layers', _JsonFast('[1,2,1,0]'));
    why := Refused;
    CheckUtf8(PosEx('no_rope_layers[1] = 2', why) > 0, 'no_rope_layers with a 2: %', [why]);
    doc.Delete('no_rope_layers');
    doc.Delete('layer_types');
    doc.I['no_rope_layer_interval'] := 0;
    why := Refused;
    CheckUtf8(PosEx('no_rope_layer_interval = 0', why) > 0, 'no_rope_layer_interval 0: %',
      [why]);
    doc.B['mlp_bias'] := true;
    why := Refused;
    CheckUtf8(PosEx('mlp_bias', why) > 0, 'mlp_bias: %', [why]);
    // SmolLM3 from GGUF: llama.cpp fixes the NoPE layers - refused
    why := '';
    try
      TSmolLM3Model.CreateFromGguf(MakePath([FindInferRefDir('tiny-qwen2'), 'gguf'], true) +
        'q8_0.gguf', fCpu).Free;
    except
      on E: EInferError do
        why := StringToUtf8(E.Message);
    end;
    CheckUtf8(PosEx('GGUF not supported', why) > 0, 'SmolLM3 from GGUF: %', [why]);
    // Qwen3: without max_window_layers its default 28 - no window in 2 layers
    Start(qdir);
    doc.Delete('max_window_layers');
    m := Load;
    try
      Check((m.Config.Spec[0].Window = 0) and (m.Config.Spec[1].Window = 0),
        'qwen3: max_window_layers 28 by default');
    finally
      m.Free;
    end;
    // without a sliding_window key its default 4096, null: none
    doc.Delete('sliding_window');
    m := Load;
    try
      CheckEqual(m.Config.Spec[1].Window, 4096, 'qwen3: sliding_window 4096 by default');
    finally
      m.Free;
    end;
    doc.AddOrUpdateValue('sliding_window', nullv);
    m := Load;
    try
      CheckEqual(m.Config.Spec[1].Window, 0, 'qwen3: sliding_window null');
    finally
      m.Free;
    end;
    // a sliding layer type without use_sliding_window: Qwen3Config drops the
    // window, transformers cannot mask it - refused
    doc.B['use_sliding_window'] := false;
    doc.AddOrUpdateValue('layer_types', _JsonFast('["sliding_attention","full_attention"]'));
    why := Refused;
    CheckUtf8(PosEx('without a sliding window', why) > 0,
      'qwen3: a sliding layer type without use_sliding_window: %', [why]);
    doc.AddOrUpdateValue('layer_types', _JsonFast('["sliding_attention","full_attention"]'));
    m := Load;
    try
      Check((m.Config.Spec[0].Window = 5) and (m.Config.Spec[1].Window = 0),
        'qwen3: the window from layer_types');
    finally
      m.Free;
    end;
    doc.B['use_sliding_window'] := false;
    m := Load;
    try
      Check((m.Config.Spec[0].Window = 0) and (m.Config.Spec[1].Window = 0),
        'qwen3: no window without use_sliding_window');
    finally
      m.Free;
    end;
    // Qwen3-MoE: no max_window_layers, every layer slides
    Start(FindInferRefDir('tiny-qwen3moe'));
    doc.B['use_sliding_window'] := true;
    doc.I['sliding_window'] := 5;
    m := Load;
    try
      Check((m.Config.Spec[0].Window = 5) and (m.Config.Spec[1].Window = 5) and
        (m.Config.Spec[2].Window = 5), 'qwen3_moe: a window on every layer');
    finally
      m.Free;
    end;
  finally
    DirectoryDeleteAll(tmp);
  end;
end;


procedure TTestInferQwen3.EmbeddingRows;
var
  dir: TFileName;
  ref: TInferRefSet;
  model: TQwen3Model;
  a, b: TQwen3Context;
  ids: PIntegerArray;
  n, h, vocab, cut1, cut2: PtrInt;
  rows, all, mine: TSingleDynArray;
  raised: boolean;
  neg: integer;
begin
  dir := FindInferRefDir('tiny-qwen3');
  if CheckFailed(dir <> '', 'tiny-qwen3 found') then
    exit;
  ref := TInferRefSet.CreateFromFolder(dir);
  model := nil;
  a := nil;
  b := nil;
  try
    model := TQwen3Model.Create(dir, fCpu);
    Check(model.HasEmbedding, 'a token embedding');
    ids := ref.I32('case2.ids', n);
    if CheckFailed(n >= 8, 'case2 long enough') then
      exit;
    h := model.Config.Hidden;
    vocab := model.Config.VocabSize;
    SetLength(all, n * vocab);
    SetLength(mine, n * vocab);
    SetLength(rows, n * h);
    a := model.NewContext;
    b := model.NewContext;
    model.Forward(a, ids, n, pointer(all), true);
    // the rows of Embed in place of the ids: the very same logits
    model.Embed(ids, n, pointer(rows));
    model.ForwardEmbeds(b, pointer(rows), n, pointer(mine), true);
    Check(CompareMem(pointer(all), pointer(mine), n * vocab * SizeOf(single)),
      'embedding rows give the bits of their ids');
    Check((b.Length = n) and (b.Id[0] = -1) and (b.Id[n - 1] = -1),
      'no id where a row was fed');
    // not even a caller's own -1 matches such a position
    neg := -1;
    CheckEqual(b.Common(@neg, 1), 0, 'a negative id matches no row');
    // ids, rows, ids in three chunks: the bits of one pass
    b.Reset;
    cut1 := 3;
    cut2 := n - 4;
    FillCharFast(mine[0], n * vocab * SizeOf(single), 0);
    model.Forward(b, ids, cut1, @mine[0], true);
    model.ForwardEmbeds(b, @rows[cut1 * h], cut2 - cut1, @mine[cut1 * vocab], true);
    model.Forward(b, @ids^[cut2], n - cut2, @mine[cut2 * vocab], true);
    Check(CompareMem(pointer(all), pointer(mine), n * vocab * SizeOf(single)),
      'ids and rows mixed over chunks');
    Check((b.Id[cut1 - 1] = ids^[cut1 - 1]) and (b.Id[cut1] = -1) and
      (b.Id[cut2 - 1] = -1) and (b.Id[cut2] = ids^[cut2]), 'ids around the rows');
    // the prompt cache keeps the ids before the first row only
    CheckEqual(model.Reuse(b, ids, n), cut1, 'Reuse stops at the first row');
    CheckEqual(b.Length, cut1, 'cache cut there');
    raised := false;
    try
      model.ForwardEmbeds(b, nil, 2, nil);
    except
      on EInferError do
        raised := true;
    end;
    Check(raised, 'no rows refused');
  finally
    b.Free;
    a.Free;
    model.Free;
    ref.Free;
  end;
end;

/// the message of the EInferError aModel's CreateStack raises, '' if none
function StackRefused(const aDir: TFileName; aBackend: TInferBackend;
  const aConfig, aPrefix, aEmbedding, aHead: RawUtf8): RawUtf8;
begin
  result := '';
  try
    TQwen3Model.CreateStack(aDir, aBackend, aConfig, aPrefix, aEmbedding, aHead).Free;
  except
    on E: EInferError do
      result := StringToUtf8(E.Message);
  end;
end;

procedure TTestInferQwen3.StackFromCheckpoint;
var
  dir, sdir: TFileName;
  ref: TInferRefSet;
  plain, stack, inner, rowsOnly, headless: TQwen3Model;
  ctx: TQwen3Context;
  ids: PIntegerArray;
  n, h, vocab: PtrInt;
  want, mine, rows, normed, normed2: TSingleDynArray;
  why: RawUtf8;
begin
  dir := FindInferRefDir('tiny-qwen3');
  if CheckFailed(dir <> '', 'tiny-qwen3 found') then
    exit;
  sdir := dir + 'stack' + PathDelim;
  ref := TInferRefSet.CreateFromFolder(dir);
  plain := nil;
  stack := nil;
  inner := nil;
  rowsOnly := nil;
  headless := nil;
  ctx := nil;
  try
    plain := TQwen3Model.Create(dir, fCpu);
    // tiny-qwen3 under "outer.model.", its settings in an object of
    // config.json with the multimodal RoPE of a talker, its head on its own
    stack := TQwen3Model.CreateStack(sdir, fCpu, 'outer_config', 'outer.model.',
      'outer.model.embed_tokens.weight', 'outer.head.weight');
    inner := TQwen3Model.CreateStack(sdir, fCpu, 'outer_config.inner',
      'outer.model.', 'outer.model.embed_tokens.weight', 'outer.head.weight');
    rowsOnly := TQwen3Model.CreateStack(sdir, fCpu, 'outer_config', 'outer.model.',
      '', 'outer.head.weight');
    Check(not stack.Config.TiedEmbeddings and (stack.Config.Layers = 2),
      'the settings of the object');
    ids := ref.I32('case2.ids', n);
    h := plain.Config.Hidden;
    vocab := plain.Config.VocabSize;
    SetLength(want, n * vocab);
    SetLength(mine, n * vocab);
    ctx := plain.NewContext;
    plain.Forward(ctx, ids, n, pointer(want), true);
    FreeAndNil(ctx);
    ctx := stack.NewContext;
    stack.Forward(ctx, ids, n, pointer(mine), true);
    FreeAndNil(ctx);
    Check(CompareMem(pointer(want), pointer(mine), n * vocab * SizeOf(single)),
      'the stack gives the bits of the model');
    ctx := inner.NewContext;
    inner.Forward(ctx, ids, n, pointer(mine), true);
    FreeAndNil(ctx);
    Check(CompareMem(pointer(want), pointer(mine), n * vocab * SizeOf(single)),
      'a dotted path to the settings');
    // without a token embedding: rows only
    Check(not rowsOnly.HasEmbedding, 'no embedding');
    SetLength(rows, n * h);
    plain.Embed(ids, n, pointer(rows));
    ctx := rowsOnly.NewContext;
    rowsOnly.ForwardEmbeds(ctx, pointer(rows), n, pointer(mine), true);
    Check(CompareMem(pointer(want), pointer(mine), n * vocab * SizeOf(single)),
      'rows through a stack without embedding');
    why := '';
    try
      rowsOnly.Forward(ctx, ids, 1, nil);
    except
      on E: EInferError do
        why := StringToUtf8(E.Message);
    end;
    CheckUtf8(PosEx('no token embedding', why) > 0, 'ids refused: %', [why]);
    FreeAndNil(ctx);
    // the normed last row: the 'norm' state of that row, with the logits
    // or without them
    SetLength(normed, h);
    SetLength(normed2, h);
    fNames := nil;
    fStates := nil;
    ctx := rowsOnly.NewContext;
    rowsOnly.ForwardEmbeds(ctx, pointer(rows), n, pointer(mine), false, KeepState,
      pointer(normed));
    FreeAndNil(ctx);
    Check(CompareMem(pointer(normed), @State('norm')^[(n - 1) * h], h * SizeOf(single)),
      'aNormed is the normed last row');
    Check(CompareMem(pointer(mine), @want[(n - 1) * vocab], vocab * SizeOf(single)),
      'the logits unchanged by aNormed');
    ctx := rowsOnly.NewContext;
    rowsOnly.ForwardEmbeds(ctx, pointer(rows), n, nil, false, nil, pointer(normed2));
    FreeAndNil(ctx);
    Check(CompareMem(pointer(normed), pointer(normed2), h * SizeOf(single)),
      'aNormed without logits');
    // no head either: the normed row only, logits refused before the cache
    // changes
    headless := TQwen3Model.CreateStack(sdir, fCpu, 'outer_config', 'outer.model.',
      '', '');
    Check(rowsOnly.HasHead and not headless.HasHead and not headless.HasEmbedding,
      'a stack without a head');
    ctx := headless.NewContext;
    FillCharFast(normed2[0], h * SizeOf(single), 0);
    headless.ForwardEmbeds(ctx, pointer(rows), n, nil, false, nil, pointer(normed2));
    Check(CompareMem(pointer(normed), pointer(normed2), h * SizeOf(single)),
      'the normed row without a head');
    why := '';
    try
      headless.ForwardEmbeds(ctx, pointer(rows), 1, pointer(mine));
    except
      on E: EInferError do
        why := StringToUtf8(E.Message);
    end;
    CheckUtf8(PosEx('no head', why) > 0, 'logits refused: %', [why]);
    CheckEqual(ctx.Length, n, 'the cache unchanged by the refused call');
    FreeAndNil(ctx);
    // refused: a tensor the family has not under the layers, a multimodal
    // RoPE whose sections miss a frequency, a scaled RoPE, a missing object,
    // a missing head, no prefix
    why := StackRefused(sdir, fCpu, 'outer_config', 'broken.model.',
      'broken.model.embed_tokens.weight', 'outer.head.weight');
    CheckUtf8(PosEx('understood', why) > 0, 'unknown layer tensor: %', [why]);
    why := StackRefused(sdir, fCpu, 'bad_mrope', 'outer.model.', '', 'outer.head.weight');
    CheckUtf8(PosEx('mrope_section', why) > 0, 'mrope sections: %', [why]);
    why := StackRefused(sdir, fCpu, 'zero_mrope', 'outer.model.', '', 'outer.head.weight');
    CheckUtf8(PosEx('an mrope_section', why) > 0, 'a section not positive: %', [why]);
    why := StackRefused(sdir, fCpu, 'scaled', 'outer.model.', '', 'outer.head.weight');
    CheckUtf8(PosEx('rope_scaling', why) > 0, 'linear scaling: %', [why]);
    why := StackRefused(sdir, fCpu, 'outer_config.none', 'outer.model.', '',
      'outer.head.weight');
    CheckUtf8(PosEx('no object', why) > 0, 'missing object: %', [why]);
    why := StackRefused(sdir, fCpu, 'outer_config', 'outer.model.', '', 'outer.nohead.weight');
    CheckUtf8(why <> '', 'missing head: %', [why]);
    why := StackRefused(sdir, fCpu, 'outer_config', '', '', 'outer.head.weight');
    CheckUtf8(PosEx('needed', why) > 0, 'no prefix: %', [why]);
    // the folder itself is no qwen3 model
    why := '';
    try
      TQwen3Model.Create(sdir, fCpu).Free;
    except
      on E: EInferError do
        why := StringToUtf8(E.Message);
    end;
    CheckUtf8(PosEx('model_type', why) > 0, 'the checkpoint is no qwen3: %', [why]);
  finally
    ctx.Free;
    headless.Free;
    rowsOnly.Free;
    inner.Free;
    stack.Free;
    plain.Free;
    ref.Free;
  end;
end;

procedure TTestInferQwen3.StackWithHeads;
var
  dir, sdir: TFileName;
  ref: TInferRefSet;
  plain, two, one, none: TQwen3Model;
  ctx, ctx2: TQwen3Context;
  ids: PIntegerArray;
  n, h, vocab: PtrInt;
  want, rows, l0, l1, all1: TSingleDynArray;
  noHeads: TRawUtf8DynArray;
  why: RawUtf8;
begin
  dir := FindInferRefDir('tiny-qwen3');
  if CheckFailed(dir <> '', 'tiny-qwen3 found') then
    exit;
  sdir := dir + 'stack' + PathDelim;
  ref := TInferRefSet.CreateFromFolder(dir);
  plain := nil;
  two := nil;
  one := nil;
  none := nil;
  ctx := nil;
  ctx2 := nil;
  try
    plain := TQwen3Model.Create(dir, fCpu);
    two := NewStackTwoHeads(sdir, fCpu);
    CheckEqual(two.HeadCount, 2, 'two heads');
    Check(two.HasHead and (two.HeadOf(0).Data = two.Head.Data) and
      (two.HeadOf(1).Data <> two.Head.Data), 'Head is head 0');
    ids := ref.I32('case2.ids', n);
    h := plain.Config.Hidden;
    vocab := plain.Config.VocabSize;
    SetLength(want, n * vocab);
    SetLength(rows, n * h);
    SetLength(l0, vocab);
    SetLength(l1, vocab);
    SetLength(all1, n * vocab);
    ctx := plain.NewContext;
    plain.Forward(ctx, ids, n, pointer(want), true);
    FreeAndNil(ctx);
    plain.Embed(ids, n, pointer(rows));
    // head 0: the bits of the plain model; head 1: their negation
    ctx := two.NewContext;
    two.ForwardEmbeds(ctx, pointer(rows), n - 1, pointer(l0), false, nil, nil, 0);
    ctx2 := two.NewContext;
    two.ForwardEmbeds(ctx2, pointer(rows), n - 1, pointer(l1), false, nil, nil, 1);
    Check(CompareMem(pointer(l0), @want[(n - 2) * vocab], vocab * SizeOf(single)),
      'head 0 gives the bits of the model');
    CheckEqual(NegatedMisses(pointer(l0), pointer(l1), vocab), 0, 'head 1 negates');
    // per call on one context: the next row through head 1, then all rows of
    // a fresh pass through head 1
    two.ForwardEmbeds(ctx, @rows[(n - 1) * h], 1, pointer(l1), false, nil, nil, 1);
    CheckEqual(NegatedMisses(@want[(n - 1) * vocab], pointer(l1), vocab), 0,
      'head 1 after head 0 on one context');
    FreeAndNil(ctx2);
    ctx2 := two.NewContext;
    two.ForwardEmbeds(ctx2, pointer(rows), n, pointer(all1), true, nil, nil, 1);
    CheckEqual(NegatedMisses(pointer(want), pointer(all1), n * vocab), 0,
      'every row through head 1');
    // an unknown head: refused before the cache changes
    why := '';
    try
      two.ForwardEmbeds(ctx, pointer(rows), 1, pointer(l0), false, nil, nil, 2);
    except
      on E: EInferError do
        why := StringToUtf8(E.Message);
    end;
    CheckUtf8(PosEx('no head 2', why) > 0, 'head 2 refused: %', [why]);
    CheckEqual(ctx.Length, n, 'the cache unchanged by the refused call');
    why := '';
    try
      two.HeadOf(-1);
    except
      on E: EInferError do
        why := StringToUtf8(E.Message);
    end;
    CheckUtf8(PosEx('no head -1', why) > 0, 'HeadOf(-1) refused: %', [why]);
    // a list of one: the one head; an empty list: none
    one := TQwen3Model.CreateStack(sdir, fCpu, 'outer_config', 'outer.model.', '',
      ['outer.head2.weight']);
    noHeads := nil;
    none := TQwen3Model.CreateStack(sdir, fCpu, 'outer_config', 'outer.model.', '',
      noHeads);
    CheckEqual(one.HeadCount, 1, 'a list of one');
    CheckEqual(none.HeadCount, 0, 'an empty list');
    Check(not none.HasHead, 'no head from an empty list');
    FreeAndNil(ctx2);
    ctx2 := one.NewContext;
    one.ForwardEmbeds(ctx2, pointer(rows), n, pointer(l0));
    CheckEqual(NegatedMisses(@want[(n - 1) * vocab], pointer(l0), vocab), 0,
      'the one head of a list');
    // refused: a head without a name, a head that is not in the file
    why := '';
    try
      TQwen3Model.CreateStack(sdir, fCpu, 'outer_config', 'outer.model.', '',
        ['outer.head.weight', '']).Free;
    except
      on E: EInferError do
        why := StringToUtf8(E.Message);
    end;
    CheckUtf8(PosEx('no name', why) > 0, 'a head without a name: %', [why]);
    why := '';
    try
      TQwen3Model.CreateStack(sdir, fCpu, 'outer_config', 'outer.model.', '',
        ['outer.head.weight', 'outer.nohead.weight']).Free;
    except
      on E: EInferError do
        why := StringToUtf8(E.Message);
    end;
    CheckUtf8(PosEx('outer.nohead.weight', why) > 0, 'a second head not in the file: %',
      [why]);
    // a tied head is the embedding: no list of heads there (Gemma 4 ties always)
    why := '';
    try
      TQwen3Model.CreateStack(sdir, fCpu, 'tied', 'outer.model.',
        'outer.model.embed_tokens.weight', ['outer.head.weight', 'outer.head2.weight']).Free;
    except
      on E: EInferError do
        why := StringToUtf8(E.Message);
    end;
    CheckUtf8(PosEx('tied', why) > 0, 'heads of a tied stack: %', [why]);
    // also a list of one there (else the embedding would stand in for it)
    why := '';
    try
      TQwen3Model.CreateStack(sdir, fCpu, 'tied', 'outer.model.',
        'outer.model.embed_tokens.weight', ['outer.head.weight']).Free;
    except
      on E: EInferError do
        why := StringToUtf8(E.Message);
    end;
    CheckUtf8(PosEx('tied', why) > 0, 'a list of one on a tied stack: %', [why]);
  finally
    ctx2.Free;
    ctx.Free;
    none.Free;
    one.Free;
    two.Free;
    plain.Free;
    ref.Free;
  end;
end;

function TtsFolder: TFileName;
begin
  result := FindVendorModel(TTS_MODEL + PathDelim + 'model.safetensors');
  if result <> '' then
    result := ExtractFilePath(result);
end;

function NewTtsTalker(const aFolder: TFileName; aBackend: TInferBackend): TQwen3Model;
begin
  result := TQwen3Model.CreateStack(aFolder, aBackend, 'talker_config',
    'talker.model.', 'talker.model.codec_embedding.weight', 'talker.codec_head.weight');
end;

function NewTtsPredictor(const aFolder: TFileName; aBackend: TInferBackend): TQwen3Model;
begin
  result := TQwen3Model.CreateStack(aFolder, aBackend,
    'talker_config.code_predictor_config', 'talker.code_predictor.model.', '',
    'talker.code_predictor.lm_head.0.weight');
end;

function NewTtsPredictorHeads(const aFolder: TFileName;
  aBackend: TInferBackend): TQwen3Model;
var
  heads: TRawUtf8DynArray;
  g: PtrInt;
begin
  SetLength(heads, 15);
  for g := 0 to high(heads) do
    heads[g] := FormatUtf8('talker.code_predictor.lm_head.%.weight', [g]);
  result := TQwen3Model.CreateStack(aFolder, aBackend,
    'talker_config.code_predictor_config', 'talker.code_predictor.model.', '',
    heads);
end;

function NewStackTwoHeads(const aStackDir: TFileName;
  aBackend: TInferBackend): TQwen3Model;
begin
  result := TQwen3Model.CreateStack(aStackDir, aBackend, 'outer_config',
    'outer.model.', '', ['outer.head.weight', 'outer.head2.weight']);
end;

function NegatedMisses(aPos, aNeg: PSingleArray; aCount: PtrInt): PtrInt;
var
  i: PtrInt;
begin
  result := 0;
  for i := 0 to aCount - 1 do
    if aNeg^[i] <> -aPos^[i] then
      inc(result);
end;

function TtsFilesMatch(const aFolder: TFileName; aRef: TInferRefSet;
  out aWhy: RawUtf8): boolean;
var
  files: PDocVariantData;
  f: PtrInt;
  name, want, got: RawUtf8;
begin
  result := false;
  aWhy := 'no model.files in the manifest';
  if not aRef.Manifest^.GetAsObject('model', files) or
     not files^.GetAsObject('files', files) then
    exit;
  for f := 0 to files^.Count - 1 do
  begin
    name := files^.Names[f];
    want := VariantToUtf8(files^.Values[f]);
    got := HashFileSha256(aFolder + Utf8ToString(name));
    if not IdemPropNameU(got, want) then
    begin
      aWhy := FormatUtf8('% has sha256 %, the manifest %', [name, got, want]);
      exit;
    end;
  end;
  result := files^.Count > 0;
end;

procedure TTestInferQwen3.Qwen3TtsStacks;
var
  dir, refdir: TFileName;
  ref: TInferRefSet;
  model: TQwen3Model;
  st: TSafeTensorsFile;
  ctx: TQwen3Context;
  logits, head: TSingleDynArray;
  x, want: PSingleArray;
  codes: PIntegerArray;
  n, m, g, l, h, vocab: PtrInt;
  cmp: TInferCompare;
  worst: double;
  why, name: RawUtf8;
  t: PInferTensor;
begin
  {$ifdef CPU32}
  AddConsole('SKIP Qwen3-TTS stacks: 1.8 GB mapped and as much widened need a ' +
    '64-bit process');
  exit;
  {$endif CPU32}
  dir := TtsFolder;
  if dir = '' then
  begin
    CheckUtf8(GetEnvironmentVariable('LAI_REQUIRE_MODEL') <> '1',
      'LAI_REQUIRE_MODEL=1 but no vendor/models/%', [TTS_MODEL]);
    AddConsole('SKIP Qwen3-TTS stacks: no vendor/models/% (Hugging Face %, ' +
      'revision in tests/data/infer-ref/qwen3-tts-lm)', [TTS_MODEL, TTS_MODEL]);
    exit;
  end;
  refdir := FindInferRefDir('qwen3-tts-lm');
  if CheckFailed(refdir <> '', 'qwen3-tts-lm found') then
    exit;
  ref := TInferRefSet.CreateFromFolder(refdir);
  model := nil;
  st := nil;
  ctx := nil;
  try
    // the files of the reference: config.json and model.safetensors by hash
    CheckUtf8(TtsFilesMatch(dir, ref, why), 'the model of the reference: %', [why]);
    // the talker: 28 layers fed with the sums of text and codec embeddings
    model := NewTtsTalker(dir, fFast);
    h := model.Config.Hidden;
    x := ref.F32('talker.embed', m);
    n := m div h;
    fNames := nil;
    fStates := nil;
    SetLength(logits, model.Config.VocabSize);
    ctx := model.NewContext;
    model.ForwardEmbeds(ctx, x, n, pointer(logits), false, KeepState);
    FreeAndNil(ctx);
    worst := 0;
    for l := 0 to model.Config.Layers - 2 do
    begin
      name := FormatUtf8('layer%', [l]);
      if l < 10 then
        name := FormatUtf8('layer0%', [l]);
      want := ref.F32('talker.' + name, m);
      cmp := InferCompare(State(name), want, m, 1e-3, 1e-3);
      CheckUtf8(InferCompareOk(cmp), 'talker layer %: %', [l, InferCompareText(cmp)]);
      if cmp.MaxAbs > worst then
        worst := cmp.MaxAbs;
    end;
    cmp := InferCompare(State('norm'), ref.F32('talker.norm', m), m, 1e-3, 1e-3);
    CheckUtf8(InferCompareOk(cmp), 'talker norm: %', [InferCompareText(cmp)]);
    AddConsole(FormatString('Qwen3-TTS talker: largest state error % (27 layers), ' +
      'norm %', [worst, InferCompareText(cmp)]));
    cmp := InferCompare(pointer(logits), ref.F32('talker.logits_last', m), m, 1e-3, 1e-3);
    CheckUtf8(InferCompareOk(cmp), 'talker logits: %', [InferCompareText(cmp)]);
    AddConsole(FormatString('Qwen3-TTS talker logits: %', [InferCompareText(cmp)]));
    FreeAndNil(model);
    // the code predictor: 16 rows, the logits of code group g from head g
    // applied to the normed state of row g + 1
    model := NewTtsPredictor(dir, fFast);
    Check(not model.HasEmbedding, 'the predictor takes rows only');
    vocab := model.Config.VocabSize;
    x := ref.F32('predictor.embed', m);
    n := m div h;
    fNames := nil;
    fStates := nil;
    ctx := model.NewContext;
    model.ForwardEmbeds(ctx, x, n, nil, false, KeepState);
    FreeAndNil(ctx);
    st := TSafeTensorsFile.Create(dir + 'model.safetensors');
    want := ref.F32('predictor.logits', m);
    codes := ref.I32('predictor.codes', m);
    SetLength(logits, (n - 1) * vocab);
    SetLength(head, vocab * h);
    for g := 0 to n - 2 do
    begin
      t := st.Tensor(FormatUtf8('talker.code_predictor.lm_head.%.weight', [g]));
      for l := 0 to vocab * h - 1 do // BF16 widened exactly
        PCardinal(@head[l])^ := cardinal(PWordArray(t^.Data)^[l]) shl 16;
      fFast.Linear(@State('norm')^[(g + 1) * h], 1, h, InferWeight(pointer(head), idtF32),
        vocab, nil, @logits[g * vocab]);
    end;
    cmp := InferCompare(pointer(logits), want, (n - 1) * vocab, 1e-3, 1e-3);
    CheckUtf8(InferCompareOk(cmp), 'predictor logits: %', [InferCompareText(cmp)]);
    AddConsole(FormatString('Qwen3-TTS code predictor logits (15 groups): %',
      [InferCompareText(cmp)]));
    // its greedy codes: code g + 1 is the highest logit of group g
    m := 0;
    for g := 0 to n - 2 do
      if InferArgMax(@logits[g * vocab], vocab) = codes^[g + 1] then
        inc(m);
    CheckEqual(m, n - 1, 'the greedy codes of the reference');
  finally
    ctx.Free;
    st.Free;
    model.Free;
    ref.Free;
  end;
end;


{ gpt-oss (D5) }

procedure SetFloat(var aDoc: TDocVariantData; const aName: RawUtf8; aValue: double);
var
  v: variant;
begin
  v := aValue;
  aDoc.AddOrUpdateValue(aName, v);
end;

function RotaryMatches(aModel: TDecoderModel; aRef: TInferRefSet;
  const aName: RawUtf8; out aWhy: RawUtf8): boolean;
var
  cs, sn: TSingleDynArray;
  half, n: PtrInt;
  cmp, cmp2: TInferCompare;
begin
  half := aModel.Config.RopeDims shr 1;
  SetLength(cs, 64 * half);
  SetLength(sn, 64 * half);
  aModel.Rotary(0, 64, pointer(cs), pointer(sn));
  cmp := InferCompare(pointer(cs), aRef.F32(aName + '.cos', n), 64 * half, 4e-7, 0);
  cmp2 := InferCompare(pointer(sn), aRef.F32(aName + '.sin', n), 64 * half, 4e-7, 0);
  result := (n = 64 * half) and InferCompareOk(cmp) and InferCompareOk(cmp2);
  aWhy := FormatUtf8('cos %, sin %', [InferCompareText(cmp), InferCompareText(cmp2)]);
end;

procedure TTestInferQwen3.GptOssMatchesReference;
var
  dir: TFileName;
  ref: TInferRefSet;
  model: TDecoderModel;
  full, step, ctx: TDecoderContext;
  ids: PIntegerArray;
  n, i, k, v, vocab, diff: PtrInt;
  all, one: TSingleDynArray;
  prompt, mine: TIntegerDynArray;
  same: boolean;
  margin: double;
  detail: RawUtf8;
  s: TDecoderLayerSpecDynArray;
  limit, alpha: single;
  tmp: TFileName;
  cfg: TDocVariantData;
  nullv: variant;
begin
  dir := FindInferRefDir('tiny-gpt-oss');
  if CheckFailed(dir <> '', 'tiny-gpt-oss found') then
    exit;
  ref := TInferRefSet.CreateFromFolder(dir);
  model := nil;
  full := nil;
  step := nil;
  try
    model := NewDecoderModel(dir, fCpu);
    Check(model is TGptOssModel, 'gpt_oss: a TGptOssModel');
    CheckEqual(model.Config.HeadDim, 24, 'head_dim of config.json, not 64 / 4');
    CheckEqual(model.Config.Experts, 8, 'experts');
    CheckEqual(model.Config.ExpertsUsed, 3, 'experts per token');
    CheckEqual(model.Config.ExpertIntermediate, 64, 'expert width');
    Check(model.Config.NormTopK, 'softmax over the chosen logits');
    s := model.Config.Spec;
    Check((s[0].Window = 5) and (s[1].Window = 0) and (s[2].Window = 5) and
      (s[0].Ffn = dfMoe) and (s[1].Ffn = dfMoe) and (s[2].Ffn = dfMoe) and
      not s[0].NoRope and not s[1].NoRope, 'layer kinds');
    limit := 0.8;
    alpha := 1.702;
    Check(model.Config.SwiGluLimit = limit, 'swiglu_limit');
    Check(model.Config.SwiGluAlpha = alpha, 'swiglu_alpha by default');
    Check((model.Config.RopeFactor = 32) and (model.Config.RopeOriginal = 4096) and
      not model.Config.RopeTruncate and (model.Config.RopeTheta = 150000), 'YaRN');
    Check(model.Extras = [dxSinks, dxOutputBias, dxRouterBias, dxExpertBias,
      dxSwiGluLimit], 'every extra of gpt-oss');
    Check((model.Layers[1].Router.DType = idtF32) and
      (model.Layers[1].ExpertGate[5].DType = idtF32), 'F32 weights');
    // YaRN: the rotary factors, the attention factor 0.1 ln 32 + 1 included
    CheckUtf8(RotaryMatches(model, ref, 'rope', detail), 'YaRN factors: %', [detail]);
    // every state of 5, 13 and 29 tokens (the window of 5 slides)
    for k := 0 to 2 do
      CheckStates(model, ref, FormatUtf8('case%', [k]), 5e-6, 2e-5, true);
    // one token at a time = the prefill, bit for bit; two chunks alike
    vocab := model.Config.VocabSize;
    ids := ref.I32('case2.ids', n);
    full := model.NewContext;
    step := model.NewContext;
    SetLength(all, n * vocab);
    SetLength(one, vocab);
    model.Forward(full, ids, n, pointer(all), true);
    same := true;
    for i := 0 to n - 1 do
    begin
      model.Forward(step, @ids^[i], 1, pointer(one));
      for v := 0 to vocab - 1 do
        if PCardinal(@one[v])^ <> PCardinal(@all[i * vocab + v])^ then
          same := false;
    end;
    Check(same, 'cached logits bit-identical to the full pass');
    step.Reset;
    model.Forward(step, ids, 7, nil);
    model.Forward(step, @ids^[7], n - 7, pointer(one));
    Check(CompareMem(pointer(one), @all[(n - 1) * vocab], vocab * SizeOf(single)),
      'prefill in two chunks');
    // greedy continuations of 24 tokens, through the sliding cache
    for k := 0 to 2 do
    begin
      ids := ref.I32(FormatUtf8('case%.ids', [k]), n);
      SetLength(prompt, n);
      MoveFast(ids^, prompt[0], n * SizeOf(integer));
      ctx := model.NewContext;
      try
        mine := model.Greedy(ctx, prompt, 24, []);
      finally
        ctx.Free;
      end;
      diff := GreedyDiff(mine, ref, FormatUtf8('case%', [k]), margin, detail);
      CheckUtf8(diff < 0, 'gpt-oss case% greedy differs at step % (margin %, %)',
        [k, diff, margin, detail]);
    end;
    // experts of width 16 for a hidden width of 64: a row of down_proj is
    // longer than one of gate_up_proj (the buffer of LoadExperts)
    FreeAndNil(step);
    FreeAndNil(full);
    FreeAndNil(model);
    FreeAndNil(ref);
    dir := MakePath([dir, 'narrow'], true);
    ref := TInferRefSet.CreateFromFolder(dir);
    model := NewDecoderModel(dir, fCpu);
    CheckEqual(model.Config.ExpertIntermediate, 16, 'narrow experts');
    for k := 0 to 2 do
      CheckStates(model, ref, FormatUtf8('case%', [k]), 5e-6, 2e-5, true);
    // head_dim null: hidden / heads = 64 / 4, the 16 of this model
    FreeAndNil(model);
    tmp := MakePath([GetSystemPath(spTemp), 'lai-d5n-' + Int64ToUtf8(GetTickCount64)], true);
    ForceDirectories(tmp);
    try
      cfg.InitJsonFromFile(dir + 'config.json', JSON_FAST_FLOAT);
      SetVariantNull(nullv);
      cfg.AddOrUpdateValue('head_dim', nullv);
      FileFromString(cfg.ToJson, tmp + 'config.json');
      CopyFile(dir + 'model.safetensors', tmp + 'model.safetensors', false);
      model := NewDecoderModel(tmp, fCpu);
      CheckEqual(model.Config.HeadDim, 16, 'head_dim null: hidden / heads');
      CheckStates(model, ref, 'case2', 5e-6, 2e-5, true);
    finally
      FreeAndNil(model);
      DirectoryDeleteAll(tmp);
    end;
  finally
    step.Free;
    full.Free;
    model.Free;
    ref.Free;
  end;
end;

/// the factors of the second rotary set of aModel against aName.cos / .sin
function Rotary2Matches(aModel: TDecoderModel; aRef: TInferRefSet;
  const aName: RawUtf8; out aWhy: RawUtf8): boolean;
var
  cs, sn: TSingleDynArray;
  half, n: PtrInt;
  cmp, cmp2: TInferCompare;
begin
  half := aModel.Rope2HeadDim shr 1;
  SetLength(cs, 64 * half);
  SetLength(sn, 64 * half);
  aModel.Rotary2(0, 64, pointer(cs), pointer(sn));
  cmp := InferCompare(pointer(cs), aRef.F32(aName + '.cos', n), 64 * half, 4e-7, 0);
  cmp2 := InferCompare(pointer(sn), aRef.F32(aName + '.sin', n), 64 * half, 4e-7, 0);
  result := (n = 64 * half) and InferCompareOk(cmp) and InferCompareOk(cmp2);
  aWhy := FormatUtf8('cos %, sin %', [InferCompareText(cmp), InferCompareText(cmp2)]);
end;

procedure TTestInferQwen3.Gemma4MatchesReference;
var
  dir: TFileName;
  ref: TInferRefSet;
  model: TDecoderModel;
  full, step, ctx: TDecoderContext;
  ids: PIntegerArray;
  n, i, k, v, vocab, diff: PtrInt;
  all, one, rows, viaRows: TSingleDynArray;
  prompt, mine: TIntegerDynArray;
  same: boolean;
  margin: double;
  detail: RawUtf8;
  s: TDecoderLayerSpecDynArray;
  keep: single;
  zero: boolean;
begin
  dir := FindInferRefDir('tiny-gemma4');
  if CheckFailed(dir <> '', 'tiny-gemma4 found') then
    exit;
  ref := TInferRefSet.CreateFromFolder(dir);
  model := nil;
  full := nil;
  step := nil;
  try
    model := NewDecoderModel(dir, fCpu);
    Check(model is TGemma4Model, 'gemma4: a TGemma4Model');
    s := model.Config.Spec;
    Check((s[0].Window = 5) and (s[1].Window = 0) and (s[2].Window = 5) and
      (s[3].Window = 0), 'sliding and full layers');
    Check((s[0].HeadDim = 16) and (s[0].KvHeads = 2) and not s[0].KIsV and
      not s[0].Rope2 and (s[1].HeadDim = 32) and (s[1].KvHeads = 1) and s[1].KIsV and
      s[1].Rope2 and (s[3].HeadDim = 32), 'the heads of both kinds');
    Check((s[0].Ffn = dfDenseMoe) and (s[3].Ffn = dfDenseMoe), 'dense and experts');
    CheckEqual(model.Rope2HeadDim, 32, 'the head of the second rotary set');
    Check((model.Config.Experts = 8) and (model.Config.ExpertsUsed = 3) and
      (model.Config.ExpertIntermediate = 32) and model.Config.NormTopK, 'experts');
    Check((model.Config.AttentionScale = 1) and (model.Config.EmbedScale = 8) and
      (model.Config.LogitSoftcap = 3) and (model.Config.Activation = daGeluTanh) and
      model.Config.SandwichNorm and model.Config.ValueNorm, 'the Gemma settings');
    Check((model.Config.RopeTheta = 10000) and (model.Config.Rope2Theta = 1000000) and
      (model.Config.Rope2Partial = 0.25), 'the rotary sets');
    Check(model.Extras = [dxLayerShapes, dxAttentionScale, dxGeluTanh, dxSandwichNorm,
      dxValueNorm, dxSharedKv, dxEmbedScale, dxLogitSoftcap, dxLayerScalar,
      dxSecondRope, dxDenseMoe], 'every extra of Gemma 4');
    Check((model.Layers[1].Scalar <> nil) and (model.Layers[1].Scalar^[0] <> 1),
      'a layer scalar');
    CheckUtf8(RotaryMatches(model, ref, 'rope', detail), 'sliding rope: %', [detail]);
    CheckUtf8(Rotary2Matches(model, ref, 'rope2', detail), 'proportional rope: %',
      [detail]);
    // every state of 5, 13 and 29 tokens (the window of 5 slides)
    for k := 0 to 2 do
      CheckStates(model, ref, FormatUtf8('case%', [k]), 1e-4, 1e-4, true);
    // one token at a time = the prefill, bit for bit; two chunks alike
    vocab := model.Config.VocabSize;
    ids := ref.I32('case2.ids', n);
    full := model.NewContext;
    step := model.NewContext;
    SetLength(all, n * vocab);
    SetLength(one, vocab);
    model.Forward(full, ids, n, pointer(all), true);
    same := true;
    for i := 0 to n - 1 do
    begin
      model.Forward(step, @ids^[i], 1, pointer(one));
      for v := 0 to vocab - 1 do
        if PCardinal(@one[v])^ <> PCardinal(@all[i * vocab + v])^ then
          same := false;
    end;
    Check(same, 'cached logits bit-identical to the full pass');
    step.Reset;
    model.Forward(step, ids, 7, nil);
    model.Forward(step, @ids^[7], n - 7, pointer(one));
    Check(CompareMem(pointer(one), @all[(n - 1) * vocab], vocab * SizeOf(single)),
      'prefill in two chunks');
    // the rows of Embed (scaled) through ForwardEmbeds: the logits of the ids
    SetLength(rows, n * model.Config.Hidden);
    SetLength(viaRows, vocab);
    model.Embed(ids, n, pointer(rows));
    step.Reset;
    model.ForwardEmbeds(step, pointer(rows), n, pointer(viaRows));
    Check(CompareMem(pointer(viaRows), @all[(n - 1) * vocab], vocab * SizeOf(single)),
      'embedding rows give the logits of their ids');
    // greedy continuations of 24 tokens, through the sliding cache
    for k := 0 to 2 do
    begin
      ids := ref.I32(FormatUtf8('case%.ids', [k]), n);
      SetLength(prompt, n);
      MoveFast(ids^, prompt[0], n * SizeOf(integer));
      ctx := model.NewContext;
      try
        mine := model.Greedy(ctx, prompt, 24, []);
      finally
        ctx.Free;
      end;
      diff := GreedyDiff(mine, ref, FormatUtf8('case%', [k]), margin, detail);
      CheckUtf8(diff < 0, 'Gemma 4 case% greedy differs at step % (margin %, %)',
        [k, diff, margin, detail]);
    end;
    // a layer scalar of 0 multiplies too: the state after that layer is 0
    // (BF16 weights: the scalar is widened, so it can be changed here)
    keep := model.Layers[1].Scalar^[0];
    model.Layers[1].Scalar^[0] := 0;
    try
      fNames := nil;
      fStates := nil;
      ids := ref.I32('case0.ids', n);
      ctx := model.NewContext;
      try
        model.Forward(ctx, ids, n, nil, false, KeepState);
      finally
        ctx.Free;
      end;
      zero := State('layer01') <> nil;
      if zero then
        for i := 0 to n * model.Config.Hidden - 1 do
          if State('layer01')^[i] <> 0 then
            zero := false;
      Check(zero, 'a layer scalar of 0');
    finally
      model.Layers[1].Scalar^[0] := keep;
    end;
    // the dense model: layer types and rope from the defaults, V of its own
    FreeAndNil(step);
    FreeAndNil(full);
    FreeAndNil(model);
    FreeAndNil(ref);
    dir := MakePath([dir, 'dense'], true);
    ref := TInferRefSet.CreateFromFolder(dir);
    model := NewDecoderModel(dir, fCpu);
    s := model.Config.Spec;
    Check((length(s) = 6) and (s[4].Window = 5) and (s[5].Window = 0) and
      (s[5].HeadDim = 32) and (s[5].KvHeads = 2) and not s[5].KIsV and s[5].Rope2 and
      (s[0].Ffn = dfDense), 'five sliding layers, then a full one');
    Check((model.Config.RopeTheta = 10000) and (model.Config.Rope2Theta = 1000000) and
      (model.Config.Rope2Partial = 0.25), 'the default rotary sets');
    CheckUtf8(RotaryMatches(model, ref, 'rope', detail), 'dense rope: %', [detail]);
    CheckUtf8(Rotary2Matches(model, ref, 'rope2', detail), 'dense rope2: %', [detail]);
    for k := 0 to 2 do
      CheckStates(model, ref, FormatUtf8('case%', [k]), 1e-4, 1e-4, true);
    for k := 0 to 2 do
    begin
      ids := ref.I32(FormatUtf8('case%.ids', [k]), n);
      SetLength(prompt, n);
      MoveFast(ids^, prompt[0], n * SizeOf(integer));
      ctx := model.NewContext;
      try
        mine := model.Greedy(ctx, prompt, 24, []);
      finally
        ctx.Free;
      end;
      diff := GreedyDiff(mine, ref, FormatUtf8('case%', [k]), margin, detail);
      CheckUtf8(diff < 0, 'dense Gemma 4 case% greedy differs at step % (margin %, %)',
        [k, diff, margin, detail]);
    end;
    // the head widths swapped: full layers of 16 (a quarter of them rotating)
    // narrower than the sliding ones of 32 and than the first rotary set
    FreeAndNil(model);
    FreeAndNil(ref);
    dir := MakePath([ExtractFilePath(ExcludeTrailingPathDelimiter(dir)), 'narrow'], true);
    ref := TInferRefSet.CreateFromFolder(dir);
    model := NewDecoderModel(dir, fCpu);
    s := model.Config.Spec;
    Check((s[0].HeadDim = 32) and not s[0].Rope2 and (s[1].HeadDim = 16) and
      s[1].Rope2 and (s[3].HeadDim = 16) and (model.Config.RopeDims = 32),
      'narrow: full layers of 16, sliding ones of 32');
    CheckEqual(model.Rope2HeadDim, 16, 'narrow: the head of the second rotary set');
    CheckUtf8(RotaryMatches(model, ref, 'rope', detail), 'narrow rope: %', [detail]);
    CheckUtf8(Rotary2Matches(model, ref, 'rope2', detail), 'narrow rope2: %', [detail]);
    for k := 0 to 2 do
      CheckStates(model, ref, FormatUtf8('case%', [k]), 1e-4, 1e-4, true);
    for k := 0 to 2 do
    begin
      ids := ref.I32(FormatUtf8('case%.ids', [k]), n);
      SetLength(prompt, n);
      MoveFast(ids^, prompt[0], n * SizeOf(integer));
      ctx := model.NewContext;
      try
        mine := model.Greedy(ctx, prompt, 24, []);
      finally
        ctx.Free;
      end;
      diff := GreedyDiff(mine, ref, FormatUtf8('case%', [k]), margin, detail);
      CheckUtf8(diff < 0, 'narrow Gemma 4 case% greedy differs at step % (margin %, %)',
        [k, diff, margin, detail]);
    end;
  finally
    step.Free;
    full.Free;
    model.Free;
    ref.Free;
  end;
end;

procedure TTestInferQwen3.Gemma4VariantsDiffer;
const
  NAMES: array[TGemma4Variant] of RawUtf8 = (
    'no sandwich norm', 'experts only', 'narrow NoRope');
var
  dir, folder: TFileName;
  ref: TInferRefSet;
  base, model: TDecoderModel;
  ctx: TDecoderContext;
  ids: PIntegerArray;
  n, v, vocab: PtrInt;
  want, got: TSingleDynArray;
  va: TGemma4Variant;
  delta, top: double;
  finite: boolean;
begin
  dir := FindInferRefDir('tiny-gemma4');
  if CheckFailed(dir <> '', 'tiny-gemma4 found') then
    exit;
  ref := TInferRefSet.CreateFromFolder(dir);
  try
    // 29 tokens: past the window of 5 and over several positions
    ids := ref.I32('case2.ids', n);
    for va := low(va) to high(va) do
    begin
      folder := dir;
      if va = gvNoRope then
        folder := MakePath([dir, 'narrow'], true);
      base := nil;
      model := nil;
      ctx := nil;
      try
        base := NewDecoderModel(folder, fCpu);
        vocab := base.Config.VocabSize;
        SetLength(want, vocab);
        SetLength(got, vocab);
        ctx := base.NewContext;
        base.Forward(ctx, ids, n, pointer(want));
        FreeAndNil(ctx);
        model := Gemma4VariantModel(folder, fCpu, va);
        ctx := model.NewContext;
        model.Forward(ctx, ids, n, pointer(got));
        delta := 0;
        top := 0;
        finite := true;
        for v := 0 to vocab - 1 do
        begin
          // an infinite logit would make any difference large enough
          if IsNonFiniteSingle(got[v]) or IsNonFiniteSingle(want[v]) then
          begin
            finite := false;
            continue;
          end;
          if abs(got[v] - want[v]) > delta then
            delta := abs(got[v] - want[v]);
          if abs(want[v]) > top then
            top := abs(want[v]);
        end;
        // far beyond the error of a float32 pass
        CheckUtf8(finite and (delta > 1e-2 * top),
          '%: logits changed by % of % (all finite: %)',
          [NAMES[va], delta, top, finite]);
      finally
        ctx.Free;
        model.Free;
        base.Free;
      end;
    end;
  finally
    ref.Free;
  end;
end;

procedure TTestInferQwen3.Gemma4Quantized;
var
  dir: TFileName;
  ref: TInferRefSet;
  q8, q4, f: TDecoderModel;
  tape: TDecoderRouteTape;
  lq, lf: TSingleDynArray;
  ids: PIntegerArray;
  n, m, k, v, w, e, r, nb, size: PtrInt;
  cmp: TInferCompare;
  q: TDecoderModel;
  sliced: boolean;
  blocks: array[0..63] of TInferBlockQ8_0; // a row of up to 2048 values
  blocks4: array[0..63] of TInferBlockQ4_0;

  /// every row of a quantized expert matrix is the quantization of the same
  // row of the F32 model: the slice of the 3-D tensor is the right one
  function SameRows(const aQ, aF: TInferWeight; aRows, aCols: PtrInt): boolean;
  var
    i: PtrInt;
  begin
    result := false;
    nb := aCols shr 5;
    size := nb * INFER_DTYPE_SIZE[aQ.DType];
    for i := 0 to aRows - 1 do
    begin
      if aQ.DType = idtQ8_0 then
      begin
        InferQuantizeRowQ8_0Ref(@PSingleArray(aF.Data)^[i * aCols], aCols, @blocks);
        if not CompareMem(@blocks, @PByteArray(aQ.Data)^[i * size], size) then
          exit;
      end
      else
      begin
        InferQuantizeRowQ4_0(@PSingleArray(aF.Data)^[i * aCols], aCols, @blocks4);
        if not CompareMem(@blocks4, @PByteArray(aQ.Data)^[i * size], size) then
          exit;
      end;
    end;
    result := true;
  end;

  procedure Run(aModel: TDecoderModel; aMode: TDecoderRouteMode; aLogits: PSingleArray);
  var
    c: TDecoderContext;
  begin
    // the same experts in both runs: the quantized one replays the choice of
    // the F32 one, so only the error of the quantization is measured (the
    // router of the tiny model is sharp: a near tie flips with Q8_0)
    tape.Mode := aMode;
    aModel.RouteTape := tape;
    c := aModel.NewContext;
    try
      aModel.Forward(c, ids, n, aLogits, true);
    finally
      c.Free;
      aModel.RouteTape := nil;
    end;
  end;

begin
  dir := FindInferRefDir('tiny-gemma4');
  if CheckFailed(dir <> '', 'tiny-gemma4 found') then
    exit;
  ref := TInferRefSet.CreateFromFolder(dir);
  q8 := nil;
  q4 := nil;
  f := nil;
  tape := TDecoderRouteTape.Create;
  try
    // F32 on the fast backend; Q8_0 and Q4_0 at load, the experts sliced from
    // the 3-D tensors, the router F32, the tied head Q8_0
    f := TGemma4Model.Create(dir, fFast);
    q8 := TGemma4Model.Create(dir, fFast, idtQ8_0);
    q4 := TGemma4Model.Create(dir, fFast, idtQ4_0);
    Check((q8.Layers[1].Router.DType = idtF32) and
      (q8.Layers[1].ExpertUp[7].DType = idtQ8_0) and (q8.Head.DType = idtQ8_0) and
      (q4.Layers[1].ExpertDown[7].DType = idtQ4_0) and (q4.Head.DType = idtQ8_0),
      'the types of the quantized weights');
    // every expert of every layer: gate, up and down sliced at their rows
    sliced := true;
    for w := 0 to 1 do
    begin
      if w = 0 then
        q := q8
      else
        q := q4;
      for r := 0 to f.Config.Layers - 1 do
        for e := 0 to f.Config.Experts - 1 do
          if not SameRows(q.Layers[r].ExpertGate[e], f.Layers[r].ExpertGate[e], 32, 64) or
             not SameRows(q.Layers[r].ExpertUp[e], f.Layers[r].ExpertUp[e], 32, 64) or
             not SameRows(q.Layers[r].ExpertDown[e], f.Layers[r].ExpertDown[e], 64, 32) then
            sliced := false;
    end;
    Check(sliced, 'every quantized expert row is that of the F32 expert');
    v := f.Config.VocabSize;
    for k := 0 to 2 do
    begin
      ids := ref.I32(FormatUtf8('case%.ids', [k]), n);
      SetLength(lq, n * v);
      SetLength(lf, n * v);
      Run(f, drmOff, pointer(lf));
      cmp := InferCompare(pointer(lf), ref.F32(FormatUtf8('case%.logits', [k]), m),
        n * v, 1e-4, 1e-4);
      CheckUtf8(InferCompareOk(cmp), 'Gemma 4 case % F32 fast path: %',
        [k, InferCompareText(cmp)]);
      for w := 0 to 1 do
      begin
        if w = 0 then
          q := q8
        else
          q := q4;
        tape.Clear;
        Run(f, drmRecord, pointer(lf));
        Run(q, drmReplay, pointer(lq));
        CheckEqual(tape.Pending, 0, 'every choice replayed');
        // the tiny model is chaotic (scores of normed heads at a factor of 1:
        // a sharp softmax), its error grows with the tokens - measured
        // 2026-10-20 with the same experts: Q8_0 max 0.64, cosine 0.989
        // (case 2); Q4_0 max 2.1, cosine 0.705 (case 1)
        cmp := InferCompare(pointer(lq), pointer(lf), n * v, 0.8 + 1.7 * w, 0);
        CheckUtf8(InferCompareOk(cmp) and (cmp.Cosine > 0.985 - w * 0.305),
          'Gemma 4 case % % vs FP32: %', [k, INFER_DTYPE_NAME[q.Weights],
          InferCompareText(cmp)]);
        AddConsole(FormatString('Gemma 4 case % % vs FP32 (the same experts): %',
          [k, INFER_DTYPE_NAME[q.Weights], InferCompareText(cmp)]));
      end;
    end;
  finally
    tape.Free;
    f.Free;
    q4.Free;
    q8.Free;
    ref.Free;
  end;
end;

procedure TTestInferQwen3.Gemma4Refused;
var
  dir, tmp: TFileName;
  cfg, c: TDocVariantData;
  ref: TInferRefSet;
  model: TDecoderModel;
  g1, g2, u1: TSingleDynArray;
  i: PtrInt;
  one, up: single;
  nullv: variant;

  function Loads(const aPath: RawUtf8; const aValue: variant): boolean;
  var
    l: TDocVariantData;
  begin
    l.InitJsonFromFile(dir + 'config.json', JSON_FAST_FLOAT);
    l.SetValueByPath(aPath, aValue, true, '.');
    FileFromString(l.ToJson, tmp + 'config.json');
    result := true;
    try
      TGemma4Model.Create(tmp, fCpu).Free;
    except
      on E: EInferError do
      begin
        AddConsole(FormatString('% = %: "%"', [aPath, aValue, E.Message]));
        result := false;
      end;
    end;
  end;

  function Refused(const aPath: RawUtf8; const aValue: variant;
    const aWhy: RawUtf8): boolean;
  var
    c: TDocVariantData;
    why: RawUtf8;
  begin
    c.InitJsonFromFile(dir + 'config.json', JSON_FAST_FLOAT); // nested objects of its own
    c.SetValueByPath(aPath, aValue, true, '.');
    FileFromString(c.ToJson, tmp + 'config.json');
    why := '';
    try
      TGemma4Model.Create(tmp, fCpu).Free;
    except
      on E: EInferError do
        why := StringToUtf8(E.Message);
    end;
    result := PosEx(aWhy, why) > 0;
    if not result then
      AddConsole(FormatString('% = %: "%"', [aPath, aValue, why]));
  end;

begin
  dir := FindInferRefDir('tiny-gemma4');
  if CheckFailed(dir <> '', 'tiny-gemma4 found') then
    exit;
  tmp := MakePath([GetSystemPath(spTemp), 'lai-d6-' + Int64ToUtf8(GetTickCount64)], true);
  ForceDirectories(tmp);
  try
    cfg.InitJsonFromFile(dir + 'config.json', JSON_FAST_FLOAT);
    CopyFile(dir + 'model.safetensors', tmp + 'model.safetensors', false);
    // the copy itself loads
    FileFromString(cfg.ToJson, tmp + 'config.json');
    TGemma4Model.Create(tmp, fCpu).Free;
    // the settings of E2B / E4B on a model without their tensors, or broken
    Check(Refused('text_config.hidden_size_per_layer_input', 8,
      'embed_tokens_per_layer'), 'per-layer inputs without their table');
    Check(Refused('text_config.num_kv_shared_layers', 4, 'num_kv_shared_layers'),
      'every layer shared');
    Check(Refused('text_config.num_kv_shared_layers', 3, 'no layer before'),
      'a shared full layer without a full one before it');
    // two shared layers: their K of the file is stale and skipped - it loads
    Check(Loads('text_config.num_kv_shared_layers', 2), 'two shared layers');
    Check(Refused('text_config.attention_bias', true, 'attention_bias'), 'bias');
    Check(Refused('text_config.use_bidirectional_attention', 'all', 'bidirectional'),
      'bidirectional attention');
    Check(Refused('tie_word_embeddings', false, 'untied'), 'an untied head');
    Check(Refused('text_config.tie_word_embeddings', false, 'untied'),
      'an untied text head');
    Check(Refused('text_config.hidden_activation', 'silu', 'hidden_activation'),
      'another activation');
    Check(Refused('text_config.rope_parameters.full_attention.rope_type', 'yarn',
      'rope_type'), 'another full rope');
    Check(Refused('text_config.rope_parameters.sliding_attention.partial_rotary_factor',
      0.5, 'sliding rope_type'), 'a partial sliding rope');
    Check(Refused('text_config.rope_parameters.full_attention.factor', 2,
      'rope factor'), 'a scaled rope');
    Check(Refused('text_config.rope_parameters.full_attention.mscale', 1,
      'not supported'), 'an unknown rope key');
    Check(Refused('text_config.layer_types', _Arr(['sliding_attention',
      'chunked_attention', 'sliding_attention', 'full_attention']), 'layer type'),
      'an unknown layer type');
    Check(Refused('text_config.num_experts', 0, 'experts'), 'experts missing');
    Check(Refused('text_config.global_head_dim', 64, 'shaped'),
      'a global head of another width than the weights');
    Check(Refused('text_config.num_global_key_value_heads', 3, 'heads'),
      'global KV heads that do not divide the heads');
    // K of its own: the 2 KV heads of the config, the weights have 1
    Check(Refused('text_config.attention_k_eq_v', false, 'k_proj'),
      'K = V turned off');
    Check(Refused('model_type', 'gemma3', 'model_type'), 'another model_type');
    // no shared layer: the double-wide MLP widens none
    Check(Loads('text_config.use_double_wide_mlp', true),
      'the double-wide MLP without shared layers');
    Check(Refused('text_config.per_layer_config', _ObjFast(['7', _ObjFast(['head_dim',
      32])]), 'names no layer'), 'per_layer_config of a layer that is not there');
    Check(Refused('text_config.per_layer_config', _ObjFast(['1', _ObjFast(['sliding_window',
      8])]), 'not supported'), 'per_layer_config of another setting');
    // a null rope entry: transformers builds no rotary set and fails later
    SetVariantNull(nullv);
    Check(Refused('text_config.rope_parameters.sliding_attention', nullv,
      'no object'), 'a null rope entry');
    // per_layer_config null: the global keys are off all the same - every
    // layer keeps head_dim, so the full layers no longer match the weights
    Check(Refused('text_config.per_layer_config', nullv, 'shaped'),
      'per_layer_config null');
    // accepted: per_layer_config by layer type in place of the global keys,
    // a last sliding layer made full
    Check(Loads('text_config.per_layer_config', _ObjFast(['full_attention',
      _ObjFast(['head_dim', 32, 'num_key_value_heads', 1])])),
      'per_layer_config by layer type');
    ref := TInferRefSet.CreateFromFolder(dir);
    try
      c.InitJsonFromFile(dir + 'config.json', JSON_FAST_FLOAT);
      c.SetValueByPath('text_config.layer_types', _Arr(['sliding_attention',
        'full_attention', 'sliding_attention', 'sliding_attention']), true, '.');
      FileFromString(c.ToJson, tmp + 'config.json');
      model := TGemma4Model.Create(tmp, fCpu);
      try
        Check((model.Config.Spec[3].Window = 0) and model.Config.Spec[3].Rope2,
          'the last layer full whatever layer_types says');
        CheckStates(model, ref, 'case0', 1e-4, 1e-4, true);
      finally
        model.Free;
      end;
      // gemma-4-12B's layout (gemma4_unified): the same model, the same states
      c.InitJsonFromFile(dir + 'config.json', JSON_FAST_FLOAT);
      c.SetValueByPath('model_type', 'gemma4_unified', true, '.');
      FileFromString(c.ToJson, tmp + 'config.json');
      model := NewDecoderModel(tmp, fCpu);
      try
        Check(model is TGemma4UnifiedModel, 'gemma4_unified: TGemma4UnifiedModel');
        CheckStates(model, ref, 'case0', 1e-4, 1e-4, true);
      finally
        model.Free;
      end;
    finally
      ref.Free;
    end;
    // GeluTanhGlu: the fast backend in parallel slices = the reference, bit
    // for bit - or within 1e-6 where its float lanes compute it (backlog B21,
    // test.infer.fast checks them closer)
    SetLength(g1, 5000);
    SetLength(u1, 5000);
    for i := 0 to high(g1) do
    begin
      g1[i] := (i mod 997) / 83 - 6;
      u1[i] := 1 + (i mod 13) / 7;
    end;
    g2 := copy(g1);
    fCpu.GeluTanhGlu(pointer(g1), pointer(u1), length(g1));
    fFast.GeluTanhGlu(pointer(g2), pointer(u1), length(g2));
    if InferHasVecExp then
      Check(InferCompareOk(InferCompare(pointer(g2), pointer(g1), length(g1),
        1e-6, 1e-6)), 'GeluTanhGlu on all cores')
    else
      Check(CompareMem(pointer(g1), pointer(g2), length(g1) * SizeOf(single)),
        'GeluTanhGlu on all cores');
    one := 1;
    up := 1;
    fCpu.GeluTanhGlu(@one, @up, 1);
    CheckSame(one, 0.8411919906, 1e-6, 'gelu_tanh(1)');
    // the form of E2B: the table of another vocabulary, a shared layer of
    // other heads than the layer it reads, the MLP not double-wide
    dir := MakePath([dir, 'ple'], true);
    CopyFile(dir + 'model.safetensors', tmp + 'model.safetensors', false);
    Check(Loads('text_config.rms_norm_eps', 1e-6), 'the copy of ple loads');
    Check(Refused('text_config.vocab_size_per_layer_input', 50, 'per-layer inputs for'),
      'a table of another vocabulary');
    Check(Refused('text_config.per_layer_config', _ObjFast(['6', _ObjFast([
      'num_key_value_heads', 1])]), 'another window, heads'),
      'a shared layer of other heads than its source');
    Check(Refused('text_config.use_double_wide_mlp', false, 'gate_proj'),
      'the shared layers wider than the config says');
  finally
    DirectoryDeleteAll(tmp);
    RemoveDir(tmp);
  end;
end;

// true when aDir (with its delimiter) holds its weights: model.safetensors,
// or every shard its index names (a folder of E2B / E4B may hold config.json
// and the tokenizer alone, or an index without its shards)
function FolderHasWeights(const aDir: TFileName): boolean;
var
  index, map: TDocVariantData;
  i: PtrInt;
begin
  result := FileExists(aDir + 'model.safetensors');
  if result or not FileExists(aDir + 'model.safetensors.index.json') then
    exit;
  index.InitJsonFromFile(aDir + 'model.safetensors.index.json', JSON_FAST);
  if not index.GetAsDocVariantSafe('weight_map')^.IsObject then
    exit;
  map.InitCopy(variant(index.GetAsDocVariantSafe('weight_map')^), JSON_FAST);
  if map.Count = 0 then
    exit;
  for i := 0 to map.Count - 1 do
    if not FileExists(aDir + Utf8ToString(VariantToUtf8(map.Values[i]))) then
      exit;
  result := true;
end;

procedure TTestInferQwen3.Gemma4Checkpoints;
const
  FOLDERS: array[0..4] of RawUtf8 = (
    'gemma-4-26B-A4B-it', 'gemma-4-31B-it', 'gemma-4-12B-it', 'gemma-4-E2B-it',
    'gemma-4-E4B-it');
  DATASETS: array[0..4] of RawUtf8 = ('gemma4-26b-a4b', 'gemma4-31b', 'gemma4-12b',
    'gemma4-e2b', 'gemma4-e4b');
  LAYERS: array[0..4] of integer = (30, 60, 48, 35, 42);
  // the first full layer (after sliding ones) and the window before it
  FULL: array[0..4] of integer = (5, 5, 5, 4, 5);
  WINDOW: array[0..4] of integer = (1024, 1024, 1024, 512, 512);
  // E2B / E4B: the layers on the cache of an earlier one
  SHAREDKV: array[0..4] of integer = (0, 0, 0, 20, 18);
  // the thresholds of cases 1-3, then those of case 0 (raw text)
  // 26B-A4B: the spread of its own routing (see below), the arithmetic itself
  // is held tight by Gemma4RoutesReplayed
  STATECOS: array[0..4] of double = (0.93, 0.995, 0.98, 0.997, 0.995);
  LOGITCOS: array[0..4] of double = (0.99, 0.998, 0.995, 0.9995, 0.998);
  MAXABS: array[0..4] of double = (8, 2.5, 2.5, 2.5, 2.5);
  STATECOS0: array[0..4] of double = (0.9, 0.995, 0.98, 0.997, 0.995);
  LOGITCOS0: array[0..4] of double = (0.99, 0.998, 0.985, 0.9995, 0.998);
  MAXABS0: array[0..4] of double = (20, 2.5, 5, 2.5, 2.5);
  // how sure the reference may be where greedy leaves it
  SURE: array[0..4] of double = (1.5, 1, 1, 1, 1);
var
  dir, refdir: TFileName;
  ref: TInferRefSet;
  model: TDecoderModel;
  timer: TPrecisionTimer;
  f, l, shared: PtrInt;
begin
  {$ifdef CPU32}
  AddConsole('SKIP Gemma 4 checkpoints: a 64-bit process');
  exit;
  {$endif CPU32}
  for f := 0 to high(FOLDERS) do
  begin
    // large models of their own: only where they were put (not LAI_REQUIRE_MODEL)
    dir := FindVendorModel(Utf8ToString(FOLDERS[f]) + PathDelim + 'config.json');
    if (dir = '') or not FolderHasWeights(ExtractFilePath(dir)) then
    begin
      AddConsole(FormatString('SKIP %: no weights in vendor/models/% (revision in ' +
        'UPSTREAM_BASE)', [FOLDERS[f], FOLDERS[f]]));
      continue;
    end;
    dir := ExtractFilePath(dir);
    refdir := FindInferRefDir(DATASETS[f]);
    if CheckFailed(refdir <> '', Utf8ToString(DATASETS[f] + ' reference found')) then
      continue;
    ref := TInferRefSet.CreateFromFolder(refdir);
    model := nil;
    try
      timer.Start;
      model := NewDecoderModel(dir, fFast, idtQ8_0);
      AddConsole(FormatString('% loaded in Q8_0 in %', [FOLDERS[f], timer.Stop]));
      CheckUtf8(model.Config.Layers = LAYERS[f], '% layers', [model.Config.Layers]);
      CheckUtf8((model.Config.Spec[FULL[f]].Window = 0) and
        (model.Config.Spec[FULL[f] - 1].Window = WINDOW[f]),
        'a full layer after % sliding ones', [FULL[f]]);
      shared := 0;
      for l := 0 to model.Config.Layers - 1 do
        if model.Config.Spec[l].KvShare <> 0 then
          inc(shared);
      CheckEqual(shared, SHAREDKV[f], 'layers on the cache of another one');
      if f >= 3 then
        CheckEqual(model.Config.PerLayerInput, 256, 'per-layer inputs');
      if f = 0 then
        Check((model.Config.Experts = 128) and (model.Config.ExpertsUsed = 8),
          '128 experts, 8 of them used')
      else
        Check(model.Config.Experts = 0, 'dense');
      if f = 2 then
        Check(model is TGemma4UnifiedModel, 'gemma4_unified');
      // measured 2026-11-12 on the RTX computer (FPC, 22 threads) against
      // transformers in float32: 31B states >= 0.997, logits >= 0.9986 and max
      // 1.8; 12B states >= 0.988, logits >= 0.9906 and max 4.1 (case 0, the
      // raw text an instruction-tuned model loops on; else >= 0.9977 and 2.1);
      // 26B-A4B states >= 0.98, logits >= 0.992 and max 4.8, but in case 0
      // states 0.933 from layer 24 on and max 10.5 - the choice among 128
      // experts tipped where the router is close (Gemma4RoutesReplayed shows
      // it); greedy as the reference where it was sure
      // measured 2026-12-05 (FPC, RTX computer), 26B-A4B with three GELU
      // arithmetics (double as the reference unit, the same formula with single
      // variables, the float lanes of backlog B21 - 2.1e-7 relative at most against double on 2000 sampled
      // gates): case 0 max 10.1 / 14.2 / 15.2 and states down to 0.923,
      // cases 1-3 states down to 0.947, max up to 6.5, greedy leaving the
      // reference where it was 1.11 sure - a rounding a few ulp apart tips
      // other routes, in any case, so one margin for all; with the reference's
      // routes all three agree (states >= 0.9955, logits >= 0.9989, max <=
      // 3.97)
      // measured 2026-12-03 (FPC, RTX computer): E2B states (and the
      // per-layer inputs) >= 0.9987, logits >= 0.99990 and max 1.39; E4B
      // states >= 0.9975, logits >= 0.99943 and max 1.15 - no case apart
      CheckLastRows(model, ref, FormatUtf8('% Q8_0', [FOLDERS[f]]), STATECOS0[f],
        LOGITCOS0[f], MAXABS0[f], 1, 0, SURE[f]);
      CheckLastRows(model, ref, FormatUtf8('% Q8_0', [FOLDERS[f]]), STATECOS[f],
        LOGITCOS[f], MAXABS[f], 4, 1, SURE[f]);
      if f = 0 then
        Gemma4RoutesReplayed(model, ref);
      if f = 3 then
      begin
        // E2B with its matrices in F32 (the table stays BF16, as stored): only
        // the order of the sums differs from the reference - tight, so an error
        // in the per-layer inputs Q8_0 would hide shows here
        FreeAndNil(model);
        timer.Start;
        model := NewDecoderModel(dir, fFast, idtF32);
        AddConsole(FormatString('% loaded in F32 in %', [FOLDERS[f], timer.Stop]));
        // measured 2026-12-03: states and logits cosine >= 0.99999999999,
        // logits max 1.3e-4
        CheckLastRows(model, ref, FormatUtf8('% F32', [FOLDERS[f]]), 0.9999999,
          0.9999999, 1e-3, 4);
      end;
    finally
      model.Free;
      ref.Free;
    end;
  end;
end;

procedure TTestInferQwen3.Gemma4RoutesReplayed(aModel: TDecoderModel; aRef: TInferRefSet);
var
  tape: TDecoderRouteTape;
  ctx: TDecoderContext;
  ids, rid: PIntegerArray;
  rw, last: PSingleArray;
  prompt: TIntegerDynArray;
  logits: TSingleDynArray;
  k, n, m, l, t, s, h, used, layers: PtrInt;
  cmp: TInferCompare;
  worst: double;
  name: RawUtf8;
begin
  // the choice of transformers' router handed to the engine: what is left is
  // the error of Q8_0 in the arithmetic, and the choices the engine would
  // have made otherwise are counted (Differs) with their router gap
  h := aModel.Config.Hidden;
  used := aModel.Config.ExpertsUsed;
  layers := aModel.Config.Layers;
  SetLength(logits, aModel.Config.VocabSize);
  for k := 0 to 3 do
  begin
    ids := aRef.I32(FormatUtf8('case%.ids', [k]), n);
    SetLength(prompt, n);
    MoveFast(ids^, prompt[0], n * SizeOf(integer));
    rid := aRef.I32(FormatUtf8('case%.route_ids', [k]), m);
    if CheckFailed(m = layers * n * used, 'the routes of every layer and token') then
      exit;
    rw := aRef.F32(FormatUtf8('case%.route_weights', [k]), m);
    if CheckFailed(m = layers * n * used, 'a weight for every route') then
      exit;
    tape := TDecoderRouteTape.Create;
    try
      for l := 0 to layers - 1 do
        for t := 0 to n - 1 do
          tape.Add(@rid^[(l * n + t) * used], @rw^[(l * n + t) * used], used);
      tape.Mode := drmReplay;
      aModel.RouteTape := tape;
      fNames := nil;
      fStates := nil;
      ctx := aModel.NewContext;
      try
        aModel.Forward(ctx, pointer(prompt), n, pointer(logits), false, KeepState);
      finally
        ctx.Free;
        aModel.RouteTape := nil;
      end;
      worst := 1;
      for s := 0 to layers + 1 do
      begin
        if s = 0 then
          name := 'embed'
        else if s <= 10 then
          name := FormatUtf8('layer0%', [s - 1])
        else if s <= layers then
          name := FormatUtf8('layer%', [s - 1])
        else
          name := 'norm';
        last := aRef.F32(FormatUtf8('case%.last.%', [k, name]), m);
        if CheckFailed(State(name) <> nil, Utf8ToString('state ' + name)) then
          continue;
        cmp := InferCompare(@State(name)^[(n - 1) * h], last, h, 1, 1);
        CheckUtf8(cmp.NonFinite = 0, 'case % % finite', [k, name]);
        if cmp.Cosine < worst then
          worst := cmp.Cosine;
      end;
      cmp := InferCompare(pointer(logits), aRef.F32(FormatUtf8('case%.logits_last',
        [k]), m), aModel.Config.VocabSize, 1, 0);
      AddConsole(FormatString('Gemma 4 26B-A4B case % with the routes of the ' +
        'reference: states cosine >= %, logits cos % maxabs %; the engine would have ' +
        'chosen otherwise for % of % routed tokens, router gap up to %',
        [k, worst, cmp.Cosine, cmp.MaxAbs, tape.Differs, tape.Routes, tape.DiffersGap]));
      CheckUtf8(cmp.NonFinite = 0, 'case % logits finite', [k]);
      CheckEqual(tape.Routes, layers * n, 'every route replayed');
      // measured 2026-11-12: states >= 0.995 in every case with the reference's
      // routes - case 0 included, which falls to 0.933 with its own; 2026-12-05
      // with three GELU arithmetics (Gemma4Checkpoints): states >= 0.9955,
      // logits >= 0.9989, max <= 3.97 - this is the tight check of the
      // arithmetic, the free run spreads with the routing
      CheckUtf8(worst >= 0.993, 'case %: states cosine % with the routes of the ' +
        'reference', [k, worst]);
      CheckUtf8(cmp.Cosine >= 0.998, 'case %: logits cosine % with the routes of ' +
        'the reference', [k, cmp.Cosine]);
      CheckUtf8(cmp.MaxAbs <= 6, 'case %: logits max error % with the routes of ' +
        'the reference', [k, cmp.MaxAbs]);
    finally
      tape.Free;
    end;
  end;
end;

/// every weight of aA and aB the same bytes: the matrices and experts in Q8_0,
// the router, the norms, the scales and the layer scalars in F32 (the
// embedding as stored left out: it may differ)
/// the per-layer table of aGguf (Q8_0) against the one of aFolder (BF16 or
// F32): every row within a step of its block
// every row of aQ (Q8_0) within a step of its block of the same row of aSrc
// (any type): the Q8_0 a loader made of aSrc at load - the stored scale d16 of
// each block the half of the single amax / 127, bit for bit as
// InferQuantizeRowQ8_0 rounds it, and each value within half of d16 plus what
// rounding amax / 127 to d16 can add (127 |d - d16|: subnormal halves too); a
// NaN or infinity anywhere fails
function Q8RowsNear(aSrc: pointer; aSrcType: TInferDType; aQ: pointer;
  aRows, aCols: PtrInt): boolean;
var
  r, c, k, blocks: PtrInt;
  lf, lg: TSingleDynArray;
  amax, d16, err: double;
  amaxs, ds: single;
  q: PInferBlockQ8_0;
begin
  result := (aSrc <> nil) and (aQ <> nil) and (aCols and 31 = 0);
  if not result then
    exit;
  blocks := aCols shr 5;
  SetLength(lf, aCols);
  SetLength(lg, aCols);
  for r := 0 to aRows - 1 do
  begin
    // no infinite or NaN scale in the row, checked before it is dequantized
    // (Inf * 0 would raise there instead of failing here)
    for c := 0 to blocks - 1 do
      if PInferBlockQ8_0Array(aQ)^[r * blocks + c].d and $7c00 = $7c00 then
      begin
        result := false;
        exit;
      end;
    InferRowToF32(aSrc, aSrcType, r, aCols, pointer(lf));
    InferRowToF32(aQ, idtQ8_0, r, aCols, pointer(lg));
    for c := 0 to blocks - 1 do
    begin
      q := @PInferBlockQ8_0Array(aQ)^[r * blocks + c];
      d16 := InferHalfToSingle(q^.d);
      amaxs := 0;
      for k := c * 32 to c * 32 + 31 do
        if Abs(lf[k]) > amaxs then
          amaxs := Abs(lf[k]);
      amax := amaxs;
      // the stored scale itself, its bits those of the quantizer: one single
      // division, rounded once to a half - an erased or wrong scale fails here
      ds := amaxs / 127;
      if q^.d <> InferSingleToHalf(ds) then
      begin
        result := false;
        exit;
      end;
      // plus the rounding of the floats themselves (a few ulps of amax)
      err := 0.5 * Abs(d16) + 127 * Abs(amax / 127 - d16) + amax * 1e-6;
      for k := c * 32 to c * 32 + 31 do
        // written so that a NaN fails: no comparison with it is true
        if not (Abs(lf[k] - lg[k]) <= err) then
        begin
          result := false;
          exit;
        end;
    end;
  end;
end;

function PleTableNear(aFolder, aGguf: TDecoderModel): boolean;
begin
  // both tables of the same shape: rows of one stride read from both
  result := (aGguf.Config.VocabSize = aFolder.Config.VocabSize) and
    (aGguf.Config.Layers = aFolder.Config.Layers) and
    (aGguf.Config.PerLayerInput = aFolder.Config.PerLayerInput) and
    (aGguf.PerLayerSource <> nil) and (aFolder.PerLayerSource <> nil) and
    (aGguf.PerLayerSource^.DType = idtQ8_0) and
    Q8RowsNear(aFolder.PerLayerSource^.Data, aFolder.PerLayerSource^.DType,
      aGguf.PerLayerSource^.Data, aGguf.Config.VocabSize,
      aGguf.Config.Layers * aGguf.Config.PerLayerInput);
end;

function SameWeights(aA, aB: TDecoderModel): boolean;
var
  c: TDecoderConfig;
  k, e, h, ff, fi, qw, kvw, hd: PtrInt;

  function Same(const x, y: TInferWeight; aRows, aCols: PtrInt): boolean;
  begin
    result := (x.DType = idtQ8_0) and (y.DType = idtQ8_0) and
      CompareMem(x.Data, y.Data, aRows * (aCols shr 5) * SizeOf(TInferBlockQ8_0));
  end;

  function SameF(x, y: PSingleArray; aCount: PtrInt): boolean;
  begin
    if (x = nil) or (y = nil) then
      result := x = y
    else
      result := CompareMem(x, y, aCount * SizeOf(single));
  end;

  // a matrix of any type: the same type and bytes, or one the Q8_0 of the
  // other (the projection of the per-layer inputs: kept in BF16 from the
  // GGUF files of ggml-org, made Q8_0 at load from a folder)
  function SameAny(const x, y: TInferWeight; aRows, aCols: PtrInt): boolean;
  var
    bytes: Int64;
  begin
    if (x.Data = nil) or (y.Data = nil) then
      result := false
    else if x.DType = y.DType then
      result := InferDTypeBytes(x.DType, Int64(aRows) * aCols, bytes) and
        CompareMem(x.Data, y.Data, bytes)
    else if y.DType = idtQ8_0 then
      result := Q8RowsNear(x.Data, x.DType, y.Data, aRows, aCols)
    else if x.DType = idtQ8_0 then
      result := Q8RowsNear(y.Data, y.DType, x.Data, aRows, aCols)
    else
      result := false;
  end;

begin
  c := aA.Config;
  // the shapes of both first: every buffer below is read with those of aA
  result := (aB.Config.Hidden = c.Hidden) and (aB.Config.Layers = c.Layers) and
    (aB.Config.VocabSize = c.VocabSize) and (aB.Config.Heads = c.Heads) and
    (aB.Config.PerLayerInput = c.PerLayerInput) and
    (aB.Config.Experts = c.Experts) and
    (aB.Config.ExpertIntermediate = c.ExpertIntermediate);
  if result then
    for k := 0 to c.Layers - 1 do
      if (aB.Config.Spec[k].HeadDim <> c.Spec[k].HeadDim) or
         (aB.Config.Spec[k].KvHeads <> c.Spec[k].KvHeads) or
         (aB.Config.Spec[k].KvShare <> c.Spec[k].KvShare) or
         (aB.Config.Spec[k].KIsV <> c.Spec[k].KIsV) or
         (aB.FfnWidth(k) <> aA.FfnWidth(k)) then
        result := false;
  if not result then
    exit;
  h := c.Hidden;
  fi := c.ExpertIntermediate;
  result := Same(aA.Head, aB.Head, c.VocabSize, h) and
    SameF(aA.FinalNorm, aB.FinalNorm, h);
  // the global part of the per-layer inputs (the table: PleTableNear)
  if (c.PerLayerInput > 0) and
     (not SameAny(aA.PerLayerProjection, aB.PerLayerProjection,
        c.Layers * c.PerLayerInput, h) or
      not SameF(aA.PerLayerNorm, aB.PerLayerNorm, c.PerLayerInput)) then
    result := false;
  for k := 0 to c.Layers - 1 do
  begin
    hd := c.Spec[k].HeadDim;
    qw := c.Heads * hd;
    kvw := c.Spec[k].KvHeads * hd;
    ff := aA.FfnWidth(k);
    // a shared KV layer has no K and V of its own
    if c.Spec[k].KvShare <> 0 then
    begin
      if (aA.Layers[k].K.Data <> nil) or (aB.Layers[k].K.Data <> nil) or
         (aA.Layers[k].V.Data <> nil) or (aB.Layers[k].V.Data <> nil) then
        result := false;
    end
    else if not Same(aA.Layers[k].K, aB.Layers[k].K, kvw, h) or
       (not c.Spec[k].KIsV and not Same(aA.Layers[k].V, aB.Layers[k].V, kvw, h)) then
      result := false;
    if (c.PerLayerInput > 0) and
       (not Same(aA.Layers[k].PleGate, aB.Layers[k].PleGate, c.PerLayerInput, h) or
        not Same(aA.Layers[k].PleProj, aB.Layers[k].PleProj, h, c.PerLayerInput) or
        not SameF(aA.Layers[k].PleNorm, aB.Layers[k].PleNorm, h)) then
      result := false;
    if not Same(aA.Layers[k].Q, aB.Layers[k].Q, qw, h) or
       not Same(aA.Layers[k].O, aB.Layers[k].O, h, qw) or
       not Same(aA.Layers[k].Gate, aB.Layers[k].Gate, ff, h) or
       not Same(aA.Layers[k].Up, aB.Layers[k].Up, ff, h) or
       not Same(aA.Layers[k].Down, aB.Layers[k].Down, h, ff) or
       not SameF(aA.Layers[k].QNorm, aB.Layers[k].QNorm, hd) or
       not SameF(aA.Layers[k].KNorm, aB.Layers[k].KNorm, hd) or
       not SameF(aA.Layers[k].InputNorm, aB.Layers[k].InputNorm, h) or
       not SameF(aA.Layers[k].AttnNorm, aB.Layers[k].AttnNorm, h) or
       not SameF(aA.Layers[k].PostNorm, aB.Layers[k].PostNorm, h) or
       not SameF(aA.Layers[k].FfnNorm, aB.Layers[k].FfnNorm, h) or
       not SameF(aA.Layers[k].Scalar, aB.Layers[k].Scalar, 1) then
      result := false;
    if c.Experts = 0 then
      continue;
    if (aA.Layers[k].Router.DType <> idtF32) or (aB.Layers[k].Router.DType <> idtF32) or
       not SameF(aA.Layers[k].Router.Data, aB.Layers[k].Router.Data, c.Experts * h) or
       not SameF(aA.Layers[k].RouterScale, aB.Layers[k].RouterScale, h) or
       not SameF(aA.Layers[k].ExpertScale, aB.Layers[k].ExpertScale, c.Experts) or
       not SameF(aA.Layers[k].DenseOutNorm, aB.Layers[k].DenseOutNorm, h) or
       not SameF(aA.Layers[k].MoeInNorm, aB.Layers[k].MoeInNorm, h) or
       not SameF(aA.Layers[k].MoeOutNorm, aB.Layers[k].MoeOutNorm, h) then
      result := false;
    for e := 0 to c.Experts - 1 do
      if not Same(aA.Layers[k].ExpertGate[e], aB.Layers[k].ExpertGate[e], fi, h) or
         not Same(aA.Layers[k].ExpertUp[e], aB.Layers[k].ExpertUp[e], fi, h) or
         not Same(aA.Layers[k].ExpertDown[e], aB.Layers[k].ExpertDown[e], h, fi) then
        result := false;
  end;
end;

procedure TTestInferQwen3.Gemma4TinyGguf;
var
  dir: TFileName;
  ref: TInferRefSet;
  folder, g, fq: TDecoderModel;
  a, b: TDecoderConfig;
  tape: TDecoderRouteTape;
  ctx: TDecoderContext;
  ids: PIntegerArray;
  lf, lg: TSingleDynArray;
  n, v, w, k: PtrInt;
  cmp: TInferCompare;
  sub, pre: RawUtf8;
  same, bytes: boolean;

  // the file holds its floats as float32 (rms_norm_eps 1e-6 as 9.99999997e-7)
  function SameSingle(x, y: double): boolean;
  var
    sx, sy: single;
  begin
    sx := x;
    sy := y;
    result := sx = sy;
  end;

  procedure Run(aModel: TDecoderModel; aMode: TDecoderRouteMode; aLogits: pointer);
  begin
    tape.Mode := aMode;
    aModel.RouteTape := tape;
    ctx := aModel.NewContext;
    try
      aModel.Forward(ctx, ids, n, aLogits, true);
    finally
      ctx.Free;
      aModel.RouteTape := nil;
    end;
  end;

begin
  dir := FindInferRefDir('tiny-gemma4');
  if CheckFailed(dir <> '', 'tiny-gemma4 found') then
    exit;
  tape := TDecoderRouteTape.Create;
  try
    // 0: experts, K=V and the proportional RoPE; 1: dense, from the defaults
    for w := 0 to 1 do
    begin
      sub := '';
      pre := '';
      if w = 1 then
      begin
        sub := 'dense';
        pre := 'dense-';
      end;
      ref := TInferRefSet.CreateFromFolder(MakePath([dir, sub], true));
      folder := nil;
      g := nil;
      fq := nil;
      try
        folder := NewDecoderModel(MakePath([dir, sub]), fCpu);
        g := NewDecoderModelFromGguf(MakePath([dir, 'gguf', pre + 'bf16.gguf']), fCpu);
        Check(g.ClassType = TGemma4Model, 'gemma4: a TGemma4Model');
        a := folder.Config;
        b := g.Config;
        CheckUtf8((a.Layers = b.Layers) and (a.Hidden = b.Hidden) and
          (a.VocabSize = b.VocabSize) and (a.Heads = b.Heads) and
          (a.HeadDim = b.HeadDim) and (a.KvHeads = b.KvHeads) and
          (a.Intermediate = b.Intermediate) and (a.MaxPositions = b.MaxPositions) and
          SameSingle(a.RmsEps, b.RmsEps) and (a.RopeTheta = b.RopeTheta) and
          (a.Rope2Theta = b.Rope2Theta) and
          (a.RopeDims = b.RopeDims) and (a.LogitSoftcap = b.LogitSoftcap) and
          (a.EmbedScale = b.EmbedScale) and (a.AttentionScale = b.AttentionScale) and
          (a.Activation = b.Activation) and (a.SandwichNorm = b.SandwichNorm) and
          (a.ValueNorm = b.ValueNorm) and (a.TiedEmbeddings = b.TiedEmbeddings) and
          (a.Experts = b.Experts) and (a.ExpertsUsed = b.ExpertsUsed) and
          (a.ExpertIntermediate = b.ExpertIntermediate) and (a.NormTopK = b.NormTopK),
          '% the settings of the folder', [sub]);
        Check(folder.Extras = g.Extras, 'the same extras');
        CheckEqual(g.Rope2HeadDim, folder.Rope2HeadDim, 'the second rotary head');
        // the rotating pairs of the full head (rope_freqs: a count, no share)
        CheckEqual(Trunc(b.Rope2Partial * g.Rope2HeadDim) shr 1,
          Trunc(a.Rope2Partial * folder.Rope2HeadDim) shr 1, 'the rotating pairs');
        for k := 0 to a.Layers - 1 do
          CheckUtf8((a.Spec[k].Window = b.Spec[k].Window) and
            (a.Spec[k].HeadDim = b.Spec[k].HeadDim) and
            (a.Spec[k].KvHeads = b.Spec[k].KvHeads) and
            (a.Spec[k].KIsV = b.Spec[k].KIsV) and (a.Spec[k].Rope2 = b.Spec[k].Rope2) and
            (a.Spec[k].Ffn = b.Spec[k].Ffn), '% layer % kind', [sub, k]);
        // BF16 widened as the folder widens it: the logits of the folder (dense
        // bit for bit; with experts within 1e-6 - the file holds rms_norm_eps as
        // float32, as transformers adds it)
        ids := ref.I32('case2.ids', n);
        v := a.VocabSize;
        SetLength(lf, n * v);
        SetLength(lg, n * v);
        Run(folder, drmOff, pointer(lf));
        Run(g, drmOff, pointer(lg));
        same := CompareMem(pointer(lg), pointer(lf), n * v * SizeOf(single));
        cmp := InferCompare(pointer(lg), pointer(lf), n * v, 1e-5, 1e-5);
        AddConsole(FormatString('Gemma 4 % GGUF BF16 vs folder: %, same bits %',
          [sub, InferCompareText(cmp), same]));
        CheckUtf8(InferCompareOk(cmp), '% GGUF BF16 vs the folder: %',
          [sub, InferCompareText(cmp)]);
        for k := 0 to 2 do
          CheckStates(g, ref, FormatUtf8('case%', [k]), 1e-4, 1e-4, true);
        // Q8_0 as llama-quantize writes it: every matrix the bytes of Q8_0 at
        // load (ggml's reference quantizer); only the embedding rows differ
        // (Q8_0 in the file, BF16 in the folder)
        FreeAndNil(g);
        g := TGemma4Model.CreateFromGguf(MakePath([dir, 'gguf', pre + 'q8_0.gguf']), fCpu);
        fq := TGemma4Model.Create(MakePath([dir, sub]), fCpu, idtQ8_0);
        Check((g.Weights = idtQ8_0) and (g.Head.DType = idtQ8_0) and
          (g.EmbedSource^.DType = idtQ8_0), 'the types of the Q8_0 file');
        bytes := SameWeights(g, fq);
        CheckUtf8(bytes, '% GGUF Q8_0: every weight as Q8_0 at load', [sub]);
        for k := 0 to 2 do
        begin
          ids := ref.I32(FormatUtf8('case%.ids', [k]), n);
          SetLength(lf, n * v);
          SetLength(lg, n * v);
          // the experts of Q8_0 at load given to the file: only the error of
          // the Q8_0 embedding rows is left
          tape.Clear;
          Run(fq, drmRecord, pointer(lf));
          Run(g, drmReplay, pointer(lg));
          CheckEqual(tape.Pending, 0, 'every choice replayed');
          // measured 2026-11-12: cosine 0.9992, 0.9926, 0.9914 with experts,
          // 0.9975, 0.9836, 0.9909 dense (the tiny models are chaotic: Q8_0
          // against F32 lands at 0.989 - Gemma4Quantized)
          cmp := InferCompare(pointer(lg), pointer(lf), n * v, 0.8, 0);
          AddConsole(FormatString('Gemma 4 % GGUF Q8_0 case % vs Q8_0 at load: %',
            [sub, k, InferCompareText(cmp)]));
          CheckUtf8(InferCompareOk(cmp) and (cmp.Cosine > 0.98),
            '% GGUF Q8_0 case % vs Q8_0 at load: %', [sub, k, InferCompareText(cmp)]);
        end;
      finally
        fq.Free;
        g.Free;
        folder.Free;
        ref.Free;
      end;
    end;
  finally
    tape.Free;
  end;
end;

procedure TTestInferQwen3.Gemma4GgufRefused;
var
  dir: TFileName;
  model: TDecoderModel;

  function Refused(const aFile, aWhy: RawUtf8): boolean;
  var
    why: RawUtf8;
  begin
    why := 'accepted';
    try
      TGemma4Model.CreateFromGguf(dir + Utf8ToString(aFile), fCpu).Free;
    except
      on E: EInferError do
        why := StringToUtf8(E.Message);
    end;
    result := PosEx(aWhy, why) > 0;
    if not result then
      AddConsole(FormatString('%: "%"', [aFile, why]));
  end;

begin
  dir := FindInferRefDir('tiny-gemma4');
  if CheckFailed(dir <> '', 'tiny-gemma4 found') then
    exit;
  dir := MakePath([dir, 'gguf'], true);
  Check(Refused('bad-arch.gguf', 'architecture'), 'another architecture');
  Check(Refused('bad-ple.gguf', 'per_layer_token_embd'),
    'per-layer inputs without their table');
  Check(Refused('bad-shared.gguf', 'shared KV layers of'),
    'shared layers with less than 2 layers before them');
  Check(Refused('bad-ffn.gguf', '3 values for 4 layers'),
    'a feed-forward width for some layers');
  Check(Refused('bad-scaling.gguf', 'rope scaling'), 'a rope scaling');
  Check(Refused('bad-rope.gguf', 'rotating 8'), 'a sliding rotary count of 8');
  Check(Refused('bad-pattern.gguf', 'sliding_window_pattern'),
    'a sliding_window_pattern of another count');
  Check(Refused('bad-freqs.gguf', 'rope_freqs.weight[2]'),
    'a rotating pair after one that does not');
  Check(Refused('bad-head.gguf', 'untied head'), 'an output.weight');
  Check(Refused('bad-missing.gguf', 'blk.1.ffn_down_exps.scale'), 'a missing tensor');
  Check(Refused('bad-extra.gguf', 'understood'), 'an extra tensor');
  Check(Refused('bad-swa-v.gguf', 'blk.2.attn_v.weight'), 'a sliding layer without V');
  // 15 pairs of a head of 44: 2 * 15 / 44 * 44 = 29.999... in double
  model := TGemma4Model.CreateFromGguf(dir + 'rope44.gguf', fCpu);
  try
    CheckEqual(model.Rope2HeadDim, 44, 'a full head of 44');
    CheckEqual(Trunc(model.Config.Rope2Partial * model.Rope2HeadDim) shr 1, 15,
      '15 rotating pairs');
  finally
    model.Free;
  end;
end;

procedure TTestInferQwen3.Gemma4PerLayerMatchesReference;
const
  SUBS: array[0..2] of RawUtf8 = ('ple', 'ple32', 'ple-k');
  PLE: array[0..2] of integer = (8, 32, 8);
  // chunk sizes: one by one, across the window of 5, around it, larger
  CHUNKS: array[0..3] of array[0..3] of integer = (
    (1, 1, 1, 1), (3, 9, 1, 20), (5, 5, 5, 5), (13, 13, 13, 13));
var
  dir, sub: TFileName;
  ref: TInferRefSet;
  model: TDecoderModel;
  ctx, full: TDecoderContext;
  s: TDecoderLayerSpecDynArray;
  backend: TInferBackend;
  ids, more: PIntegerArray;
  k, c, b, n, m, t, last, vocab, diff: PtrInt;
  seq, prompt, mine, branch: TIntegerDynArray;
  want, got, rows: TSingleDynArray;
  margin: double;
  detail: RawUtf8;
  raised: boolean;
begin
  dir := FindInferRefDir('tiny-gemma4');
  if CheckFailed(dir <> '', 'tiny-gemma4 found') then
    exit;
  for k := 0 to high(SUBS) do
  begin
    sub := MakePath([dir, SUBS[k]], true);
    ref := TInferRefSet.CreateFromFolder(sub);
    model := nil;
    ctx := nil;
    full := nil;
    try
      model := NewDecoderModel(sub, fCpu);
      s := model.Config.Spec;
      last := high(s);
      // the shared layers read the last layer of their type before them
      if k < 2 then
        CheckUtf8((s[0].KvShare = 0) and (s[4].KvShare = 0) and (s[5].KvShare = 4) and
          (s[6].KvShare = 4) and (s[7].KvShare = 5), '%: layers 5..7 on 3 and 4',
          [SUBS[k]])
      else
        CheckUtf8((s[2].KvShare = 0) and (s[3].KvShare = 3) and (s[4].KvShare = 3) and
          (s[5].KvShare = 2) and s[1].KIsV and not s[5].KIsV,
          '%: layers 3..5 on 2 and 1, K = V only where it has K', [SUBS[k]]);
      if k = 0 then
        Check((s[4].FfnWidth = 0) and (s[5].FfnWidth = 128) and (s[7].FfnWidth = 128) and
          (model.FfnWidth(4) = 64) and (model.FfnWidth(7) = 128),
          'the double-wide MLP of the shared layers')
      else
        CheckUtf8(s[last].FfnWidth = 0, '%: one width', [SUBS[k]]);
      CheckEqual(model.Config.PerLayerInput, PLE[k], 'hidden_size_per_layer_input');
      Check((dxKvShare in model.Extras) and (dxPerLayerInput in model.Extras) and
        ((dxFfnWidth in model.Extras) = (k = 0)), 'the extras of E2B / E4B');
      Check((model.Layers[last].K.Data = nil) and (model.Layers[last].V.Data = nil) and
        (model.Layers[last].KNorm = nil) and (model.Layers[0].K.Data <> nil) and
        (model.Layers[last].PleGate.Data <> nil), 'no K and V in a shared layer');
      // every state (the per-layer inputs too) and greedy, case 3 with the
      // padding id and the highest one - 3e-4: a value of layer 7 of ple32
      // (case 2) sums terms near 10 to one near 0 (measured 2026-12-02: 2.03e-4
      // apart, the logits within 1e-4)
      for c := 0 to 3 do
        CheckStates(model, ref, FormatUtf8('case%', [c]), 3e-4, 1e-4, true);
      for c := 0 to 3 do
      begin
        ids := ref.I32(FormatUtf8('case%.ids', [c]), n);
        SetLength(prompt, n);
        MoveFast(ids^, prompt[0], n * SizeOf(integer));
        FreeAndNil(ctx);
        ctx := model.NewContext;
        mine := model.Greedy(ctx, prompt, 24, []);
        diff := GreedyDiff(mine, ref, FormatUtf8('case%', [c]), margin, detail);
        CheckUtf8(diff < 0, '% case% greedy differs at step % (margin %, %)',
          [SUBS[k], c, diff, margin, detail]);
      end;
      // the embedding rows alone lack the per-layer inputs: refused before
      // the cache changes
      SetLength(rows, model.Config.Hidden);
      model.Embed(ids, 1, pointer(rows));
      FreeAndNil(ctx);
      ctx := model.NewContext;
      raised := false;
      try
        model.ForwardEmbeds(ctx, pointer(rows), 1, nil);
      except
        on EInferError do
          raised := true;
      end;
      Check(raised and (ctx.Length = 0), 'ForwardEmbeds refused');
      // Q8_0 at load: the projection back to Hidden has P inputs, whole
      // blocks of 32 only
      raised := false;
      try
        TGemma4Model.Create(sub, fCpu, idtQ8_0).Free;
      except
        on E: EInferError do
          raised := PosEx('multiples of 32', StringToUtf8(E.Message)) > 0;
      end;
      CheckUtf8(raised = (PLE[k] mod 32 <> 0), '% as Q8_0 at load', [SUBS[k]]);
      // the cache: case 2 and its greedy tokens (53 positions, the window of 5
      // moves on) in chunks against every key kept - the reference backend,
      // the fast one, the fast one with halves - and going back
      ids := ref.I32('case2.ids', n);
      more := ref.I32('case2.greedy', m);
      SetLength(seq, n + m);
      MoveFast(ids^, seq[0], n * SizeOf(integer));
      MoveFast(more^, seq[n], m * SizeOf(integer));
      n := length(seq);
      for b := 0 to 2 do
      begin
        if b = 0 then
          backend := fCpu
        else
          backend := fFast;
        FreeAndNil(ctx);
        FreeAndNil(model);
        model := NewDecoderModel(sub, backend);
        model.KvF16 := b = 2;
        vocab := model.Config.VocabSize;
        full := model.NewContext;
        full.FullCache := true;
        FeedChunks(model, full, pointer(seq), n, [n], want);
        CheckUtf8(full.KvF16 = (b = 2), '% backend %: the format of the cache',
          [SUBS[k], b]);
        for c := 0 to high(CHUNKS) do
        begin
          FreeAndNil(ctx);
          ctx := model.NewContext;
          FeedChunks(model, ctx, pointer(seq), n, CHUNKS[c], got);
          CheckUtf8(SameBits(pointer(got), pointer(want), n * vocab),
            '% backend %, chunks of %: the logits of the full cache',
            [SUBS[k], b, CHUNKS[c][0]]);
          // fed one by one: the windows (of the source layers) hold about
          // twice 5 rows - far back is gone
          if c = 0 then
            CheckUtf8(not ctx.Restorable(n - 15) and ctx.Restorable(n),
              '% backend %: Restorable beyond the window', [SUBS[k], b]);
        end;
        CheckUtf8((ctx.CachedRows(last) = 0) and (ctx.CachedRows(0) > 0),
          '% backend %: a shared layer holds no rows', [SUBS[k], b]);
        // back to a length the windows still hold (the last token: the cache
        // was fed one by one last), the rest again - and on the full cache far
        // back
        t := n - 1;
        CheckUtf8(ctx.Restorable(t), '% backend %: Restorable(%)', [SUBS[k], b, t]);
        ctx.Truncate(t);
        FeedChunks(model, ctx, @seq[t], n - t, [1], got);
        CheckUtf8(SameBits(pointer(got), @want[t * vocab], (n - t) * vocab),
          '% backend %: going back to %', [SUBS[k], b, t]);
        t := 20;
        full.Truncate(t);
        FeedChunks(model, full, @seq[t], n - t, [7], got);
        CheckUtf8(SameBits(pointer(got), @want[t * vocab], (n - t) * vocab),
          '% backend %: the full cache back to %', [SUBS[k], b, t]);
        // Reuse: a branch after 30 tokens keeps them, the rest computed - the
        // bits of a fresh pass
        branch := copy(seq, 0, 36);
        for c := 30 to 35 do
          branch[c] := 3 + (c * 7) mod 90;
        CheckEqual(model.Reuse(full, pointer(branch), 36), 30, 'Reuse keeps 30');
        FeedChunks(model, full, @branch[30], 6, [6], got);
        FreeAndNil(ctx);
        ctx := model.NewContext;
        FeedChunks(model, ctx, pointer(branch), 36, [36], rows);
        CheckUtf8(SameBits(pointer(got), @rows[30 * vocab], 6 * vocab),
          '% backend %: Reuse of a branch', [SUBS[k], b]);
        FreeAndNil(full);
      end;
    finally
      full.Free;
      ctx.Free;
      model.Free;
      ref.Free;
    end;
  end;
end;

procedure TTestInferQwen3.Gemma4SharedTail;
const
  SUBS: array[0..2] of RawUtf8 = ('ple', 'ple32', 'ple-k');
  // ple / ple32: s s F s F | s s F, ple-k: s F s | s s F
  TAILS: array[0..2] of integer = (5, 5, 3);
  // the whole sequence at once, across the window of 5, longer chunks
  CHUNKS: array[0..2] of array[0..3] of integer = (
    (100, 100, 100, 100), (3, 9, 1, 20), (13, 2, 13, 2));
var
  dir, sub: TFileName;
  ref: TInferRefSet;
  model: TDecoderModel;
  ctx: array[0..2] of TDecoderContext;
  backend: TInferBackend;
  ids, more: PIntegerArray;
  k, b, c, n, m, p, i, j, chunk, len, vocab, src: PtrInt;
  seq: TIntegerDynArray;
  wide, one, two, step: array[0..2] of TSingleDynArray;
  same, rows: boolean;
  id: integer;
begin
  dir := FindInferRefDir('tiny-gemma4');
  if CheckFailed(dir <> '', 'tiny-gemma4 found') then
    exit;
  for k := 0 to high(SUBS) do
  begin
    sub := MakePath([dir, SUBS[k]], true);
    ref := TInferRefSet.CreateFromFolder(sub);
    model := nil;
    FillCharFast(ctx, SizeOf(ctx), 0);
    try
      // case 2 and its greedy tokens: 53 positions, the window of 5 moves on
      ids := ref.I32('case2.ids', n);
      more := ref.I32('case2.greedy', m);
      SetLength(seq, n + m);
      MoveFast(ids^, seq[0], n * SizeOf(integer));
      MoveFast(more^, seq[n], m * SizeOf(integer));
      len := length(seq);
      for b := 0 to 2 do
      begin
        if b = 0 then
          backend := fCpu
        else
          backend := fFast;
        FreeAndNil(model);
        model := NewDecoderModel(sub, backend);
        model.KvF16 := b = 2;
        CheckEqual(model.SharedTail, TAILS[k], 'the shared tail');
        vocab := model.Config.VocabSize;
        for c := 0 to high(CHUNKS) do
        begin
          // 0: every row's logits (the whole tail), 1: the last row's (the
          // tail for it alone), 2: none but in the last chunk (the tail
          // skipped before)
          for j := 0 to 2 do
          begin
            FreeAndNil(ctx[j]);
            ctx[j] := model.NewContext;
          end;
          same := true;
          rows := true;
          p := 0;
          i := 0;
          while p < len do
          begin
            chunk := MinPtrInt(CHUNKS[c][i and 3], len - p);
            inc(i);
            SetLength(wide[0], chunk * vocab);
            SetLength(one[0], vocab);
            model.Forward(ctx[0], @seq[p], chunk, pointer(wide[0]), true);
            model.Forward(ctx[1], @seq[p], chunk, pointer(one[0]));
            if p + chunk < len then
              model.Forward(ctx[2], @seq[p], chunk, nil)
            else
            begin
              SetLength(two[0], vocab);
              model.Forward(ctx[2], @seq[p], chunk, pointer(two[0]));
              same := same and SameBits(pointer(two[0]), pointer(one[0]), vocab);
            end;
            same := same and SameBits(pointer(one[0]), @wide[0][(chunk - 1) * vocab],
              vocab);
            // a chunk of one row is a decode step: nothing to leave out
            if chunk > 1 then
              rows := rows and (ctx[0].TailRows = chunk) and (ctx[1].TailRows = 1) and
                ((ctx[2].TailRows = 0) = (p + chunk < len));
            inc(p, chunk);
          end;
          CheckUtf8(same, '% backend %, chunks of %: the last row as of every row',
            [SUBS[k], b, CHUNKS[c][0]]);
          CheckUtf8(rows, '% backend %, chunks of %: the rows of the tail',
            [SUBS[k], b, CHUNKS[c][0]]);
          // the caches alike: three decode steps on each, the same bits
          for j := 0 to 2 do
            SetLength(step[j], 3 * vocab);
          for i := 0 to 2 do
          begin
            id := 3 + i * 11;
            for j := 0 to 2 do
              model.Forward(ctx[j], @id, 1, @step[j][i * vocab]);
          end;
          CheckUtf8(SameBits(pointer(step[1]), pointer(step[0]), 3 * vocab) and
            SameBits(pointer(step[2]), pointer(step[0]), 3 * vocab),
            '% backend %, chunks of %: the caches alike', [SUBS[k], b, CHUNKS[c][0]]);
        end;
        // the sliding source of the last tail layers moved its window on:
        // its base past 0, the last row still saw what it needs
        src := model.KvLayer(model.Config.Layers - 2);
        CheckUtf8((model.Config.Spec[src].Window > 0) and
          (ctx[1].CachedRows(src) < ctx[1].Length), '% backend %: the source ' +
          'layer % slid', [SUBS[k], b, src]);
        // the states asked for: every layer of every row, the tail too (the
        // last row's logits alone would leave it out)
        FreeAndNil(ctx[0]);
        ctx[0] := model.NewContext;
        fNames := nil;
        fStates := nil;
        model.Forward(ctx[0], pointer(seq), 10, pointer(one[0]), false, KeepState);
        CheckUtf8(ctx[0].TailRows = 10, '% backend %: the tail with states',
          [SUBS[k], b]);
      end;
    finally
      for j := 0 to 2 do
        ctx[j].Free;
      model.Free;
      ref.Free;
    end;
  end;
end;

procedure TTestInferQwen3.Gemma4SharedTailEmbeds;
const
  LEN = 40;
  CHUNKS: array[0..3] of integer = (3, 9, 1, 20);
var
  dir: TFileName;
  model: TDecoderModel;
  ctx: array[0..2] of TDecoderContext;
  emb, wide, one: TSingleDynArray;
  normed: array[0..2] of TSingleDynArray;
  b, h, v, i, j, p, chunk, routed: PtrInt;
  same, rows: boolean;
  tape: TDecoderRouteTape;
begin
  dir := TinyGemma4SharedCopy(2);
  if CheckFailed(dir <> '', 'tiny-gemma4 found') then
    exit;
  model := nil;
  FillCharFast(ctx, SizeOf(ctx), 0);
  try
    for b := 0 to 1 do
    begin
      FreeAndNil(model);
      if b = 0 then
        model := NewDecoderModel(dir, fCpu)
      else
        model := NewDecoderModel(dir, fFast);
      CheckEqual(model.SharedTail, model.Config.Layers - 2, 'the shared tail');
      CheckEqual(model.Config.PerLayerInput, 0, 'no per-layer inputs');
      h := model.Config.Hidden;
      v := model.Config.VocabSize;
      Fill(emb, LEN * h, 97, 1);
      for j := 0 to 2 do
      begin
        FreeAndNil(ctx[j]);
        ctx[j] := model.NewContext;
        SetLength(normed[j], h);
      end;
      SetLength(one, v);
      same := true;
      rows := true;
      p := 0;
      i := 0;
      while p < LEN do
      begin
        chunk := MinPtrInt(CHUNKS[i and 3], LEN - p);
        inc(i);
        SetLength(wide, chunk * v);
        // 0: every row (the whole tail), 1: the last row's logits and normed
        // row (the tail for it alone), 2: the normed row alone (no head)
        model.ForwardEmbeds(ctx[0], @emb[p * h], chunk, pointer(wide), true, nil,
          pointer(normed[0]));
        model.ForwardEmbeds(ctx[1], @emb[p * h], chunk, pointer(one), false, nil,
          pointer(normed[1]));
        model.ForwardEmbeds(ctx[2], @emb[p * h], chunk, nil, false, nil,
          pointer(normed[2]));
        same := same and SameBits(pointer(normed[1]), pointer(normed[0]), h) and
          SameBits(pointer(normed[2]), pointer(normed[0]), h) and
          SameBits(pointer(one), @wide[(chunk - 1) * v], v);
        if chunk > 1 then
          rows := rows and (ctx[0].TailRows = chunk) and (ctx[1].TailRows = 1) and
            (ctx[2].TailRows = 1);
        inc(p, chunk);
      end;
      CheckUtf8(same, 'backend %: the normed row as of every row', [b]);
      CheckUtf8(rows, 'backend %: the rows of the tail', [b]);
      // a RouteTape follows every row (its experts): the tail not pruned -
      // one row routes once per layer with experts, three rows three times
      tape := TDecoderRouteTape.Create;
      try
        model.RouteTape := tape;
        tape.Mode := drmRecord;
        FreeAndNil(ctx[0]);
        ctx[0] := model.NewContext;
        model.ForwardEmbeds(ctx[0], pointer(emb), 1, pointer(one));
        routed := tape.Pending;
        model.ForwardEmbeds(ctx[0], @emb[h], 3, pointer(one));
        CheckUtf8((routed = model.Config.Layers) and (tape.Pending = 4 * routed) and
          (ctx[0].TailRows = 3), 'backend %: a route tape, % then % routed, tail %',
          [b, routed, tape.Pending, ctx[0].TailRows]);
      finally
        model.RouteTape := nil;
        tape.Free;
      end;
    end;
  finally
    for j := 0 to 2 do
      ctx[j].Free;
    model.Free;
    Check(TinyGemma4SharedDelete(dir), 'the temporary copy deleted');
  end;
end;

procedure TTestInferQwen3.Gemma4PerLayerGguf;
var
  dir: TFileName;
  ref: TInferRefSet;
  folder, g: TDecoderModel;
  a, b: TDecoderConfig;
  ctx: TDecoderContext;
  ids: PIntegerArray;
  lf, lg: TSingleDynArray;
  n, v, k, c, r, w: PtrInt;
  cmp: TInferCompare;
  why: RawUtf8;
  amax: single;
  near: boolean;
  seq: TIntegerDynArray;
  gg: TGgufFile;
  qrow: array of TInferBlockQ8_0;
  cols: PtrInt;
const
  QCOS: array[0..2] of double = (0.9995, 0.99, 0.99);

  procedure Run(aModel: TDecoderModel; aLogits: pointer);
  begin
    ctx := aModel.NewContext;
    try
      aModel.Forward(ctx, ids, n, aLogits, true);
    finally
      ctx.Free;
    end;
  end;

  function Refused(const aFile, aWhy: RawUtf8): boolean;
  begin
    why := 'accepted';
    try
      TGemma4Model.CreateFromGguf(dir + 'gguf' + PathDelim + Utf8ToString(aFile),
        fCpu).Free;
    except
      on E: EInferError do
        why := StringToUtf8(E.Message);
    end;
    result := PosEx(aWhy, why) > 0;
    if not result then
      AddConsole(FormatString('%: "%"', [aFile, why]));
  end;

begin
  dir := FindInferRefDir('tiny-gemma4');
  if CheckFailed(dir <> '', 'tiny-gemma4 found') then
    exit;
  ref := TInferRefSet.CreateFromFolder(MakePath([dir, 'ple'], true));
  folder := nil;
  g := nil;
  try
    // BF16 as the converter writes E2B: the settings and the logits of the folder
    folder := NewDecoderModel(MakePath([dir, 'ple']), fCpu);
    g := NewDecoderModelFromGguf(MakePath([dir, 'gguf', 'ple-bf16.gguf']), fCpu);
    a := folder.Config;
    b := g.Config;
    Check((a.PerLayerInput = b.PerLayerInput) and (a.Intermediate = b.Intermediate) and
      (folder.Extras = g.Extras), 'the per-layer settings of the folder');
    for k := 0 to a.Layers - 1 do
      CheckUtf8((a.Spec[k].KvShare = b.Spec[k].KvShare) and
        (a.Spec[k].FfnWidth = b.Spec[k].FfnWidth) and
        (a.Spec[k].KIsV = b.Spec[k].KIsV) and (a.Spec[k].Window = b.Spec[k].Window),
        'layer % kind', [k]);
    ids := ref.I32('case2.ids', n);
    v := a.VocabSize;
    SetLength(lf, n * v);
    SetLength(lg, n * v);
    Run(folder, pointer(lf));
    Run(g, pointer(lg));
    cmp := InferCompare(pointer(lg), pointer(lf), n * v, 1e-5, 1e-5);
    AddConsole(FormatString('Gemma 4 ple GGUF BF16 vs folder: %', [InferCompareText(cmp)]));
    CheckUtf8(InferCompareOk(cmp), 'ple GGUF BF16 vs the folder: %', [InferCompareText(cmp)]);
    for c := 0 to 3 do
      CheckStates(g, ref, FormatUtf8('case%', [c]), 1e-4, 1e-4, true);
    // the stale K, V and K norm of the shared layers in the file (as the Q8_0
    // E2B file of ggml-org keeps them): loaded past, never used - the bits of
    // the file without
    FreeAndNil(g);
    g := NewDecoderModelFromGguf(MakePath([dir, 'gguf', 'ple-stale.gguf']), fCpu);
    SetLength(lf, n * v);
    Run(g, pointer(lf));
    Check(CompareMem(pointer(lf), pointer(lg), n * v * 4), 'ple-stale: the logits ' +
      'of the file without');
    // Q8_0 with the projection in BF16 (as in the files of ggml-org): every
    // matrix of a layer the bytes of Q8_0 at load, the table rows Q8_0 of the
    // BF16 ones (within the rounding of their block)
    FreeAndNil(g);
    FreeAndNil(folder);
    FreeAndNil(ref);
    ref := TInferRefSet.CreateFromFolder(MakePath([dir, 'ple32'], true));
    folder := TGemma4Model.Create(MakePath([dir, 'ple32']), fCpu, idtQ8_0);
    g := TGemma4Model.CreateFromGguf(MakePath([dir, 'gguf', 'ple32-q8_0.gguf']), fCpu);
    Check((g.PerLayerSource^.DType = idtQ8_0) and
      (folder.PerLayerSource^.DType = idtBF16), 'the table as stored');
    Check(SameWeights(g, folder), 'GGUF Q8_0: the matrices of Q8_0 at load');
    Check(PleTableNear(folder, g), 'GGUF Q8_0: the table rows within a step of ' +
      'their block');
    // counterproof on a copy of row 0: its first scale one half step off either
    // way, or the block erased, fails
    cols := g.Config.Layers * g.Config.PerLayerInput;
    SetLength(qrow, cols shr 5);
    MoveFast(g.PerLayerSource^.Data^, qrow[0], (cols shr 5) * SizeOf(TInferBlockQ8_0));
    Check(qrow[0].d <> 0, 'a block of row 0 not zero');
    Check(Q8RowsNear(folder.PerLayerSource^.Data, folder.PerLayerSource^.DType,
      pointer(qrow), 1, cols), 'row 0 copied');
    inc(qrow[0].d);
    Check(not Q8RowsNear(folder.PerLayerSource^.Data, folder.PerLayerSource^.DType,
      pointer(qrow), 1, cols), 'a scale one step up');
    dec(qrow[0].d, 2);
    Check(not Q8RowsNear(folder.PerLayerSource^.Data, folder.PerLayerSource^.DType,
      pointer(qrow), 1, cols), 'a scale one step down');
    // an infinite scale on a block with a zero quant fails (Inf * 0 never
    // reached: the scales are checked first, where invalid operations raise)
    MoveFast(g.PerLayerSource^.Data^, qrow[0], (cols shr 5) * SizeOf(TInferBlockQ8_0));
    w := -1;
    for k := 0 to (cols shr 5) - 1 do
    begin
      for r := 0 to 31 do
        if qrow[k].qs[r] = 0 then
          w := k;
      if w >= 0 then
        break;
    end;
    Check(w >= 0, 'a block of row 0 with a zero quant');
    if w >= 0 then
    begin
      qrow[w].d := $7c00;
      Check(not Q8RowsNear(folder.PerLayerSource^.Data, folder.PerLayerSource^.DType,
        pointer(qrow), 1, cols), 'an infinite scale');
      MoveFast(g.PerLayerSource^.Data^, qrow[0], (cols shr 5) * SizeOf(TInferBlockQ8_0));
    end;
    FillCharFast(qrow[0], SizeOf(TInferBlockQ8_0), 0);
    Check(not Q8RowsNear(folder.PerLayerSource^.Data, folder.PerLayerSource^.DType,
      pointer(qrow), 1, cols), 'a block erased');
    for c := 0 to 3 do
    begin
      ids := ref.I32(FormatUtf8('case%.ids', [c]), n);
      SetLength(lf, n * v);
      SetLength(lg, n * v);
      Run(folder, pointer(lf));
      Run(g, pointer(lg));
      // only the table (Q8_0 against BF16) and the projection (BF16 against
      // Q8_0) differ - measured 2026-12-02 on the chaotic tiny model: cosine
      // 0.989, 0.968, 0.936, 0.979
      cmp := InferCompare(pointer(lg), pointer(lf), n * v, 2, 0);
      AddConsole(FormatString('Gemma 4 ple32 GGUF Q8_0 case % vs Q8_0 at load: %',
        [c, InferCompareText(cmp)]));
      CheckUtf8(InferCompareOk(cmp) and (cmp.Cosine > 0.9),
        'ple32 GGUF Q8_0 case % vs Q8_0 at load: %', [c, InferCompareText(cmp)]);
    end;
  finally
    g.Free;
    folder.Free;
    ref.Free;
  end;
  // the per-layer inputs of the quantized models against transformers: Q8_0
  // and Q4_0 at load (the projection a sub-matrix of blocks), the Q4_0 file
  // (the table Q4_0 too, as in ggml-org's E2B) - an error in the addressing
  // of a block row would leave nothing alike
  ref := TInferRefSet.CreateFromFolder(MakePath([dir, 'ple32'], true));
  try
    for k := 0 to 2 do
    begin
      case k of
        0:
          g := TGemma4Model.Create(MakePath([dir, 'ple32']), fCpu, idtQ8_0);
        1:
          g := TGemma4Model.Create(MakePath([dir, 'ple32']), fCpu, idtQ4_0);
      else
        g := TGemma4Model.CreateFromGguf(MakePath([dir, 'gguf', 'ple32-q4_0.gguf']),
          fCpu);
      end;
      try
        if k = 2 then
          Check((g.PerLayerSource^.DType = idtQ4_0) and
            (g.Layers[0].PleGate.DType = idtQ4_0), 'the Q4_0 file: table and matrices');
        fNames := nil;
        fStates := nil;
        ids := ref.I32('case2.ids', n);
        ctx := g.NewContext;
        try
          g.Forward(ctx, ids, n, nil, false, KeepState);
        finally
          ctx.Free;
        end;
        cmp := InferCompare(State('ple'), ref.F32('case2.ple', w), w, 1, 0);
        AddConsole(FormatString('Gemma 4 ple32 % per-layer inputs: %',
          [k, InferCompareText(cmp)]));
        // measured 2026-12-02: cosine 0.99998 (Q8_0 at load), 0.9969 (Q4_0 at
        // load) and 0.9993 (the Q4_0 file: its projection in BF16)
        CheckUtf8(InferCompareOk(cmp) and (cmp.Cosine > QCOS[k]),
          'ple32 % per-layer inputs: %', [k, InferCompareText(cmp)]);
      finally
        FreeAndNil(g);
      end;
    end;
  finally
    FreeAndNil(ref);
  end;
  // a Q4_0 tensor of more values than the file has bytes: read
  gg := TGgufFile.Create(MakePath([dir, 'gguf', 'q4-values.gguf']));
  try
    CheckUtf8((gg.Tensor('x.weight')^.Count = 128 * 1024) and
      (gg.Tensor('x.weight')^.Count > FileSize(MakePath([dir, 'gguf',
      'q4-values.gguf']))), 'q4-values: % values', [gg.Tensor('x.weight')^.Count]);
  finally
    gg.Free;
  end;
  // the shared layers in another layout than the published files, a stale K
  // of another shape than its source's
  CheckUtf8(Refused('bad-kvsource.gguf', 'not decided'), 'bad-kvsource: %', [why]);
  CheckUtf8(Refused('bad-stale.gguf', 'is shaped'), 'bad-stale: %', [why]);
  // an infinite scale in the table row of token 7: the file loads (the table
  // is not read at load), a Forward through token 7 is refused, one without
  g := TGemma4Model.CreateFromGguf(MakePath([dir, 'gguf', 'bad-plescale.gguf']), fCpu);
  try
    SetLength(seq, 3);
    seq[0] := 2;
    seq[1] := 8;
    seq[2] := 9;
    ctx := g.NewContext;
    try
      g.Forward(ctx, pointer(seq), 3, nil);
      CheckEqual(ctx.Length, 3, 'a Forward without token 7');
      seq[1] := 7;
      why := 'accepted';
      try
        ctx.Reset;
        g.Forward(ctx, pointer(seq), 3, nil);
      except
        on E: EInferError do
          why := StringToUtf8(E.Message);
      end;
      CheckUtf8((PosEx('per-layer table', why) > 0) and (ctx.Length = 0),
        'token 7 of an infinite scale: %', [why]);
      // after two cached tokens: refused before any layer writes, the cache
      // goes on as before - token 9 gives the logits of a clean pass
      SetLength(lf, g.Config.VocabSize);
      SetLength(lg, g.Config.VocabSize);
      seq[0] := 2;
      seq[1] := 8;
      seq[2] := 9;
      ctx.Reset;
      g.Forward(ctx, pointer(seq), 3, pointer(lf));
      ctx.Reset;
      g.Forward(ctx, pointer(seq), 2, nil);
      seq[0] := 7;
      why := 'accepted';
      try
        g.Forward(ctx, pointer(seq), 1, nil);
      except
        on E: EInferError do
          why := StringToUtf8(E.Message);
      end;
      g.Forward(ctx, @seq[2], 1, pointer(lg));
      CheckUtf8((PosEx('per-layer table', why) > 0) and (ctx.Length = 3) and
        SameBits(pointer(lf), pointer(lg), g.Config.VocabSize),
        'token 7 after cached ones: %', [why]);
    finally
      ctx.Free;
    end;
  finally
    g.Free;
  end;
end;

procedure TTestInferQwen3.Gemma4GgufCheckpoints;
const
  FILES: array[0..4] of RawUtf8 = ('gemma-4-26b-a4b-it-q8_0.gguf',
    'gemma-4-31b-it-q8_0.gguf', 'gemma-4-12b-it-q8_0.gguf',
    'gemma-4-e2b-it-q8_0.gguf', 'gemma-4-e4b-it-q8_0.gguf');
  FOLDERS: array[0..4] of RawUtf8 = (
    'gemma-4-26B-A4B-it', 'gemma-4-31B-it', 'gemma-4-12B-it', 'gemma-4-E2B-it',
    'gemma-4-E4B-it');
  DATASETS: array[0..4] of RawUtf8 = ('gemma4-26b-a4b', 'gemma4-31b', 'gemma4-12b',
    'gemma4-e2b', 'gemma4-e4b');
  LAYERS: array[0..4] of integer = (30, 60, 48, 35, 42);
  // the first full layer, the window of the sliding ones before it, K=V there
  FULL: array[0..4] of integer = (5, 5, 5, 4, 5);
  WINDOW: array[0..4] of integer = (1024, 1024, 1024, 512, 512);
  KISV: array[0..4] of boolean = (true, true, true, false, false);
  // the thresholds of Gemma4Checkpoints (Q8_0 at load from the folders, the
  // same for 26B-A4B and 31B) - but case 0 of the 12B: the raw text it loops
  // on, where the Q8_0 embedding rows of the file (BF16 in the folder) move
  // the states to 0.946 (measured 2026-11-12; the folder 0.988); checked so
  // only where every other weight was shown byte-equal to the folder's;
  // E2B / E4B (8c) as their folders: measured 2026-12-03 (RTX) states
  // 0.9986 / 0.9978, logits 0.99989 / 0.99943, max 1.44 / 1.43; 26B-A4B
  // widened 2026-12-05 to the spread of its routing (see Gemma4Checkpoints)
  STATECOS: array[0..4] of double = (0.93, 0.995, 0.98, 0.997, 0.995);
  LOGITCOS: array[0..4] of double = (0.99, 0.998, 0.995, 0.9995, 0.998);
  MAXABS: array[0..4] of double = (8, 2.5, 2.5, 2.5, 2.5);
  STATECOS0: array[0..4] of double = (0.9, 0.995, 0.935, 0.997, 0.995);
  LOGITCOS0: array[0..4] of double = (0.99, 0.998, 0.98, 0.9995, 0.998);
  MAXABS0: array[0..4] of double = (20, 2.5, 7.5, 2.5, 2.5);
  // how sure the reference may be where greedy leaves it
  SURE: array[0..4] of double = (1.5, 1, 1, 1, 1);
var
  fn, refdir, dir: TFileName;
  ref: TInferRefSet;
  model, folder: TDecoderModel;
  timer: TPrecisionTimer;
  f: PtrInt;
  same: boolean;
begin
  {$ifdef CPU32}
  AddConsole('SKIP Gemma 4 GGUF checkpoints: a 64-bit process');
  exit;
  {$endif CPU32}
  for f := 0 to high(FILES) do
  begin
    // large files of their own: only where they were put (not LAI_REQUIRE_MODEL)
    fn := FindVendorModel(Utf8ToString(FILES[f]));
    if fn = '' then
    begin
      AddConsole(FormatString('SKIP %: no vendor/models/% (revision in UPSTREAM_BASE)',
        [FILES[f], FILES[f]]));
      continue;
    end;
    refdir := FindInferRefDir(DATASETS[f]);
    if CheckFailed(refdir <> '', Utf8ToString(DATASETS[f] + ' reference found')) then
      continue;
    ref := TInferRefSet.CreateFromFolder(refdir);
    model := nil;
    try
      timer.Start;
      model := NewDecoderModelFromGguf(fn, fFast);
      AddConsole(FormatString('% loaded in %', [FILES[f], timer.Stop]));
      Check(model.ClassType = TGemma4Model, 'gemma4');
      CheckUtf8((model.Config.Layers = LAYERS[f]) and (model.Weights = idtQ8_0) and
        (model.EmbedSource^.DType = idtQ8_0), '% layers in Q8_0',
        [model.Config.Layers]);
      CheckUtf8((model.Config.Spec[FULL[f]].Window = 0) and
        (model.Config.Spec[FULL[f] - 1].Window = WINDOW[f]) and
        (model.Config.Spec[FULL[f]].KIsV = KISV[f]) and
        (model.Config.Spec[FULL[f]].HeadDim = 512) and
        (Trunc(model.Config.Rope2Partial * 512) shr 1 = 64),
        'a full layer (heads of 512, a quarter rotating) after % sliding ones',
        [FULL[f]]);
      if f >= 3 then
        CheckEqual(model.Config.PerLayerInput, 256, 'per-layer inputs');
      if f = 0 then
        Check((model.Config.Experts = 128) and (model.Config.ExpertsUsed = 8),
          '128 experts, 8 of them used')
      else
        Check(model.Config.Experts = 0, 'dense');
      // where the folder was put too, first (both models resident for a
      // moment: about twice the file): every weight of the file the bytes of
      // Q8_0 at load (llama-quantize and ggml's quantizer, as ours) - only the
      // embedding rows differ (Q8_0 in the file)
      same := false;
      dir := FindVendorModel(Utf8ToString(FOLDERS[f]) + PathDelim + 'config.json');
      // the folder with its weights (E2B / E4B: config.json and the tokenizer
      // may be there alone)
      if (dir <> '') and FolderHasWeights(ExtractFilePath(dir)) then
      begin
        timer.Start;
        folder := NewDecoderModel(ExtractFilePath(dir), fFast, idtQ8_0);
        try
          AddConsole(FormatString('% loaded in Q8_0 in % to compare',
            [FOLDERS[f], timer.Stop]));
          same := SameWeights(model, folder);
          CheckUtf8(same, '% GGUF: every weight the bytes of Q8_0 at load',
            [FILES[f]]);
          // E2B / E4B: the table of the per-layer inputs, every row
          if model.Config.PerLayerInput > 0 then
            CheckUtf8(PleTableNear(folder, model), '% GGUF: the per-layer table ' +
              'within a step of its blocks', [FILES[f]]);
        finally
          folder.Free;
        end;
      end;
      if (f = 2) and not same then
        AddConsole(FormatString('SKIP % case 0: its bounds need the folder ' +
          'vendor/models/% (the embedding shown to be the only difference)',
          [FILES[f], FOLDERS[f]]))
      else
        CheckLastRows(model, ref, FormatUtf8('% GGUF', [FILES[f]]), STATECOS0[f],
          LOGITCOS0[f], MAXABS0[f], 1, 0, SURE[f]);
      CheckLastRows(model, ref, FormatUtf8('% GGUF', [FILES[f]]), STATECOS[f],
        LOGITCOS[f], MAXABS[f], 4, 1, SURE[f]);
      if f = 0 then
        Gemma4RoutesReplayed(model, ref);
    finally
      model.Free;
      ref.Free;
    end;
  end;
end;

procedure TTestInferQwen3.GptOssQuantized;
var
  dir: TFileName;
  ref: TInferRefSet;
  a, c, f: TDecoderModel;
  ca, cc, cf: TDecoderContext;
  la, lc, lf: TSingleDynArray;
  ids: PIntegerArray;
  n, m, k, v: PtrInt;
  cmp: TInferCompare;
begin
  dir := FindInferRefDir('tiny-gpt-oss');
  if CheckFailed(dir <> '', 'tiny-gpt-oss found') then
    exit;
  ref := TInferRefSet.CreateFromFolder(dir);
  a := nil;
  c := nil;
  f := nil;
  try
    // F32 on the fast backend: float lanes, sinks in its attention too
    f := TGptOssModel.Create(dir, fFast);
    // Q8_0 at load: the experts reordered, then quantized; the router F32
    a := TGptOssModel.Create(dir, fCpu, idtQ8_0);
    c := TGptOssModel.Create(dir, fFast, idtQ8_0);
    Check(a.Layers[0].Router.DType = idtF32, 'router in F32');
    Check((a.Layers[2].ExpertGate[7].DType = idtQ8_0) and
      (a.Layers[2].ExpertDown[7].DType = idtQ8_0), 'experts in Q8_0');
    v := a.Config.VocabSize;
    for k := 0 to 2 do
    begin
      ids := ref.I32(FormatUtf8('case%.ids', [k]), n);
      SetLength(la, n * v);
      SetLength(lc, n * v);
      SetLength(lf, n * v);
      ca := a.NewContext;
      cc := c.NewContext;
      cf := f.NewContext;
      try
        a.Forward(ca, ids, n, pointer(la), true);
        c.Forward(cc, ids, n, pointer(lc), true);
        f.Forward(cf, ids, n, pointer(lf), true);
      finally
        ca.Free;
        cc.Free;
        cf.Free;
      end;
      cmp := InferCompare(pointer(lf), ref.F32(FormatUtf8('case%.logits', [k]), m),
        n * v, 1e-4, 1e-4);
      CheckUtf8(InferCompareOk(cmp), 'gpt-oss case % F32 fast path: %',
        [k, InferCompareText(cmp)]);
      cmp := InferCompare(pointer(lc), pointer(la), n * v, 2e-2, 1e-2);
      CheckUtf8(InferCompareOk(cmp), 'gpt-oss case % Q8_0 float path: %',
        [k, InferCompareText(cmp)]);
      // the clamp (limit 0.8) and the top-3 router are sharp in this tiny
      // model: Q8_0 moves a logit by up to 0.49 - measured 2026-10-19 max
      // 0.49, cosine 0.9968 (case 1)
      cmp := InferCompare(pointer(la), ref.F32(FormatUtf8('case%.logits', [k]), m),
        n * v, 0.6, 0.3);
      CheckUtf8(InferCompareOk(cmp) and (cmp.Cosine > 0.995),
        'gpt-oss case % Q8_0 vs FP32: %', [k, InferCompareText(cmp)]);
      AddConsole(FormatString('gpt-oss case % Q8_0 vs FP32: %',
        [k, InferCompareText(cmp)]));
    end;
  finally
    f.Free;
    c.Free;
    a.Free;
    ref.Free;
  end;
end;

/// true if creating a TGptOssModel over aDir raises an EInferError with aReason
function GptOssRefused(const aDir: TFileName; aBackend: TInferBackend;
  const aReason: RawUtf8; out aWhy: RawUtf8): boolean;
var
  m: TDecoderModel;
begin
  result := false;
  aWhy := 'accepted';
  try
    m := TGptOssModel.Create(aDir, aBackend);
    m.Free;
  except
    on E: Exception do
    begin
      aWhy := StringToUtf8(E.Message);
      result := (E is EInferError) and (PosEx(aReason, aWhy) > 0);
    end;
  end;
end;

/// the byte offset in a safetensors file of the data of tensor aName
function TensorOffset(const aContent: RawByteString; const aName: RawUtf8): PtrInt;
var
  len: Int64;
  doc: TDocVariantData;
  json: RawUtf8;
begin
  MoveFast(pointer(aContent)^, len, 8);
  FastSetString(json, @PByteArray(aContent)^[8], len);
  doc.InitJson(json, JSON_FAST);
  result := 8 + len + VariantToInt64Def(doc.O[aName]^.A['data_offsets']^.Values[0], -1);
end;

procedure TTestInferQwen3.GptOssMxfp4;
const
  SHARD1 = 'model-00001-of-00002.safetensors';
  SHARD2 = 'model-00002-of-00002.safetensors';
var
  dir, tmp: TFileName;
  ref: TInferRefSet;
  m, q, f: TDecoderModel;
  cm, cf: TDecoderContext;
  l, e, r, n, k, h, fi, v: PtrInt;
  row, lm, lf: TSingleDynArray;
  want: PSingleArray;
  ids: PIntegerArray;
  ok: boolean;
  cmp: TInferCompare;
  doc: TDocVariantData;
  content: RawByteString;
  why: RawUtf8;
  nullv: variant;

  procedure SameRows(const aWeight: TInferWeight; const aName: RawUtf8;
    aRows, aCols: PtrInt);
  var
    i, c: PtrInt;
  begin
    want := ref.F32(aName, c);
    CheckEqual(c, aRows * aCols, aName);
    SetLength(row, aCols);
    ok := true;
    for i := 0 to aRows - 1 do
    begin
      InferRowToF32(aWeight.Data, aWeight.DType, i, aCols, pointer(row));
      for c := 0 to aCols - 1 do
        if row[c] <> want^[i * aCols + c] then
          ok := false;
    end;
    CheckUtf8(ok, '% repacked = transformers', [aName]);
  end;

  procedure CopyFolder;
  begin
    tmp := MakePath([GetSystemPath(spTemp), 'lai-d5b-' +
      Int64ToUtf8(GetTickCount64)], true);
    ForceDirectories(tmp);
    CopyFile(dir + 'config.json', tmp + 'config.json', false);
    CopyFile(dir + 'model.safetensors.index.json',
      tmp + 'model.safetensors.index.json', false);
    CopyFile(dir + SHARD1, tmp + SHARD1, false);
    CopyFile(dir + SHARD2, tmp + SHARD2, false);
  end;

begin
  dir := FindInferRefDir('tiny-gpt-oss');
  if CheckFailed(dir <> '', 'tiny-gpt-oss found') then
    exit;
  dir := MakePath([dir, 'mxfp4'], true);
  ref := TInferRefSet.CreateFromFolder(dir);
  m := nil;
  q := nil;
  f := nil;
  tmp := '';
  try
    // no model.safetensors: the two files of the index
    m := NewDecoderModel(dir, fCpu);
    Check(m is TGptOssModel, 'gpt_oss: a TGptOssModel');
    h := m.Config.Hidden;
    fi := m.Config.ExpertIntermediate;
    ok := true;
    for l := 0 to m.Config.Layers - 1 do
      for e := 0 to m.Config.Experts - 1 do
        if (m.Layers[l].ExpertGate[e].DType <> idtMXFP4) or
           (m.Layers[l].ExpertUp[e].DType <> idtMXFP4) or
           (m.Layers[l].ExpertDown[e].DType <> idtMXFP4) then
          ok := false;
    Check(ok, 'every expert in MXFP4');
    Check((m.Layers[0].Q.DType = idtF32) and (m.Layers[0].Router.DType = idtF32),
      'the other matrices as asked (F32)');
    // the repacking: gate and up from the interleaved rows, the nibble pairs,
    // the scales - expert 3 of every layer as transformers dequantized it
    for l := 0 to m.Config.Layers - 1 do
    begin
      SameRows(m.Layers[l].ExpertGate[3], FormatUtf8('experts.l%.e3.gate', [l]), fi, h);
      SameRows(m.Layers[l].ExpertUp[3], FormatUtf8('experts.l%.e3.up', [l]), fi, h);
      SameRows(m.Layers[l].ExpertDown[3], FormatUtf8('experts.l%.e3.down', [l]), h, fi);
    end;
    // layer 0 expert 1: a zero block with the exponent 0 (gate row 0, block
    // 0) and one of -0 values with the exponent 255 (up row 0, block 1) -
    // accepted, both zero
    SetLength(row, h);
    InferRowToF32(m.Layers[0].ExpertGate[1].Data, idtMXFP4, 0, h, pointer(row));
    ok := true;
    for k := 0 to 31 do
      if row[k] <> 0 then
        ok := false;
    InferRowToF32(m.Layers[0].ExpertUp[1].Data, idtMXFP4, 0, h, pointer(row));
    for k := 32 to 63 do
      if row[k] <> 0 then
        ok := false;
    Check(ok, 'zero blocks outside the exact range accepted as zero');
    // and they really are outside it: the exponents as the generator wrote them
    Check((PInferBlockMxfp4Array(m.Layers[0].ExpertGate[1].Data)^[0].e = 0) and
      (PInferBlockMxfp4Array(m.Layers[0].ExpertUp[1].Data)^[1].e = 255),
      'the zero blocks keep the exponents 0 and 255');
    // every state: the experts see Q8_0 activations, the rest is exact -
    // measured 2026-10-20: logits within 0.0098, cosine 0.999992
    for k := 0 to 2 do
      CheckStates(m, ref, FormatUtf8('case%', [k]), 0.05, 0.02, true);
    // the fast backend: float lanes over the same MXFP4 tiles
    f := TGptOssModel.Create(dir, fFast);
    v := m.Config.VocabSize;
    for k := 0 to 2 do
    begin
      ids := ref.I32(FormatUtf8('case%.ids', [k]), n);
      SetLength(lm, n * v);
      SetLength(lf, n * v);
      cm := m.NewContext;
      cf := f.NewContext;
      try
        m.Forward(cm, ids, n, pointer(lm), true);
        f.Forward(cf, ids, n, pointer(lf), true);
      finally
        cm.Free;
        cf.Free;
      end;
      cmp := InferCompare(pointer(lf), pointer(lm), n * v, 1e-3, 1e-3);
      CheckUtf8(InferCompareOk(cmp), 'gpt-oss MXFP4 case % fast path: %',
        [k, InferCompareText(cmp)]);
    end;
    // Q8_0 asked for: the other matrices in Q8_0, the experts stay MXFP4
    q := TGptOssModel.Create(dir, fCpu, idtQ8_0);
    Check((q.Layers[1].Q.DType = idtQ8_0) and (q.Layers[1].Router.DType = idtF32) and
      (q.Layers[1].ExpertDown[5].DType = idtMXFP4), 'Q8_0 around MXFP4 experts');
    FreeAndNil(q);
    FreeAndNil(f);
    FreeAndNil(m);
    // refusals, on a copy
    CopyFolder;
    FileFromString(StringReplaceAll(StringFromFile(dir + 'config.json'),
      '"mxfp4"', '"fp8"'), tmp + 'config.json');
    CheckUtf8(GptOssRefused(tmp, fCpu, 'quantization "fp8"', why),
      'another quantization: %', [why]);
    doc.InitJsonFromFile(dir + 'config.json', JSON_FAST_FLOAT);
    SetVariantNull(nullv);
    doc.AddOrUpdateValue('quantization_config', nullv);
    FileFromString(doc.ToJson, tmp + 'config.json');
    CheckUtf8(GptOssRefused(tmp, fCpu, 'no object', why),
      'quantization_config null: %', [why]);
    // MXFP4 blocks without the quantization_config: unknown tensors
    doc.Clear;
    doc.InitJsonFromFile(dir + 'config.json', JSON_FAST_FLOAT);
    doc.Delete('quantization_config');
    FileFromString(doc.ToJson, tmp + 'config.json');
    CheckUtf8(GptOssRefused(tmp, fCpu, 'gate_up_proj', why),
      'blocks without quantization_config: %', [why]);
    CopyFile(dir + 'config.json', tmp + 'config.json', false);
    // a block with values and an exponent beyond the exact range (expert 0,
    // gate row 0, block 0 of layer 0)
    content := StringFromFile(tmp + SHARD1);
    n := TensorOffset(content, 'model.layers.0.mlp.experts.gate_up_proj_scales');
    PByteArray(content)^[n] := 150;
    FileFromString(content, tmp + SHARD1);
    CheckUtf8(GptOssRefused(tmp, fCpu, 'beyond the range', why),
      'exponent 150 with values: %', [why]);
    PByteArray(content)^[n] := 100;
    FileFromString(content, tmp + SHARD1);
    CheckUtf8(GptOssRefused(tmp, fCpu, 'beyond the range', why),
      'exponent 100 with values: %', [why]);
    // the index is needed: without it, no model.safetensors
    CopyFile(dir + SHARD1, tmp + SHARD1, false);
    DeleteFile(tmp + 'model.safetensors.index.json');
    CheckUtf8(GptOssRefused(tmp, fCpu, 'missing or empty file', why) and
      (PosEx('model.safetensors', why) > 0),
      'no index, no single file: %', [why]);
  finally
    f.Free;
    q.Free;
    m.Free;
    ref.Free;
    if tmp <> '' then
      DirectoryDeleteAll(tmp);
  end;
end;

/// two digits, as the state names of the decoder
function Pad0(i: PtrInt): RawUtf8;
begin
  result := UInt32ToUtf8(i);
  if i < 10 then
    result := '0' + result;
end;

procedure TTestInferDecoder.CheckLastRows(aModel: TDecoderModel; aRef: TInferRefSet;
  const aLabel: RawUtf8; aStateCos, aCos, aMaxAbs: double; aCases, aFirst: PtrInt;
  aSure: double);
var
  ctx: TDecoderContext;
  ids, want: PIntegerArray;
  margins, last: PSingleArray;
  k, n, m, h, s, w, diff: PtrInt;
  prompt, mine: TIntegerDynArray;
  logits: TSingleDynArray;
  cmp: TInferCompare;
  margin, worst: double;
  name: RawUtf8;
  timer: TPrecisionTimer;
begin
  h := aModel.Config.Hidden;
  for k := aFirst to aCases - 1 do
  begin
    ids := aRef.I32(FormatUtf8('case%.ids', [k]), n);
    SetLength(prompt, n);
    MoveFast(ids^, prompt[0], n * SizeOf(integer));
    SetLength(logits, aModel.Config.VocabSize);
    fNames := nil;
    fStates := nil;
    ctx := aModel.NewContext;
    try
      timer.Start;
      aModel.Forward(ctx, pointer(prompt), n, pointer(logits), false, KeepState);
      AddConsole(FormatString('% case % prefill of % tokens: %',
        [aLabel, k, n, timer.Stop]));
    finally
      ctx.Free;
    end;
    // the last row of every state
    worst := 1;
    for s := 0 to aModel.Config.Layers + 1 do
    begin
      if s = 0 then
        name := 'embed'
      else if s <= aModel.Config.Layers then
        name := FormatUtf8('layer%', [Pad0(s - 1)])
      else
        name := 'norm';
      last := aRef.F32(FormatUtf8('case%.last.%', [k, name]), m);
      if CheckFailed(State(name) <> nil, Utf8ToString('state ' + name)) then
        continue;
      cmp := InferCompare(@State(name)^[(n - 1) * h], last, h, 1, 1);
      CheckUtf8(cmp.NonFinite = 0, '% case % % finite', [aLabel, k, name]);
      if cmp.Cosine < worst then
        worst := cmp.Cosine;
      CheckUtf8(cmp.Cosine >= aStateCos, '% case % % cosine %',
        [aLabel, k, name, cmp.Cosine]);
    end;
    // Gemma 4 E2B / E4B: the per-layer inputs of the last row, all layers
    if aModel.Config.PerLayerInput > 0 then
    begin
      w := aModel.Config.Layers * aModel.Config.PerLayerInput;
      last := aRef.F32(FormatUtf8('case%.last.ple', [k]), m);
      if not CheckFailed((State('ple') <> nil) and (m = w), 'state ple') then
      begin
        cmp := InferCompare(@State('ple')^[(n - 1) * w], last, w, 1, 1);
        CheckUtf8(cmp.NonFinite = 0, '% case % ple finite', [aLabel, k]);
        if cmp.Cosine < worst then
          worst := cmp.Cosine;
        CheckUtf8(cmp.Cosine >= aStateCos, '% case % ple cosine %',
          [aLabel, k, cmp.Cosine]);
      end;
    end;
    cmp := InferCompare(pointer(logits), aRef.F32(FormatUtf8('case%.logits_last',
      [k]), m), aModel.Config.VocabSize, 1, 0);
    want := aRef.I32(FormatUtf8('case%.greedy', [k]), m);
    margins := aRef.F32(FormatUtf8('case%.greedy_margin', [k]), m);
    ctx := aModel.NewContext;
    try
      timer.Start;
      mine := aModel.Greedy(ctx, prompt, m, []);
      AddConsole(FormatString('% case % greedy of % tokens: %',
        [aLabel, k, m, timer.Stop]));
    finally
      ctx.Free;
    end;
    diff := 0;
    while (diff < m) and (diff < length(mine)) and (mine[diff] = want^[diff]) do
      inc(diff);
    margin := 0;
    if diff < m then
      margin := margins^[diff];
    AddConsole(FormatString('% case %: states cosine >= %, logits cos % maxabs %, ' +
      'greedy equal for % of % tokens (reference margin there %)',
      [aLabel, k, worst, cmp.Cosine, cmp.MaxAbs, diff, m, margin]));
    CheckUtf8(cmp.NonFinite = 0, '% case % logits finite', [aLabel, k]);
    CheckUtf8(cmp.Cosine >= aCos, '% case % logits cosine %', [aLabel, k, cmp.Cosine]);
    CheckUtf8(cmp.MaxAbs <= aMaxAbs, '% case % logits max error %',
      [aLabel, k, cmp.MaxAbs]);
    CheckUtf8((diff >= m) or (margin < aSure),
      '% case % greedy leaves the reference at step % where it was % sure',
      [aLabel, k, diff, margin]);
  end;
end;

procedure CheckDeviceCases(aTest: TSynTestCase; aModel: TDecoderModel;
  aRef: TInferRefSet; const aLabel: RawUtf8; aCos, aMaxAbs: double);
var
  ctx: TDecoderContext;
  ids, want: PIntegerArray;
  margins: PSingleArray;
  prompt, mine: TIntegerDynArray;
  logits: TSingleDynArray;
  cmp: TInferCompare;
  k, n, m, diff: PtrInt;
  margin: double;
  timer: TPrecisionTimer;
  took, went: RawUtf8;
begin
  SetLength(logits, aModel.Config.VocabSize);
  for k := 0 to 3 do
  begin
    ids := aRef.I32(FormatUtf8('case%.ids', [k]), n);
    SetLength(prompt, n);
    MoveFast(ids^, prompt[0], n * SizeOf(integer));
    ctx := aModel.NewContext;
    try
      timer.Start;
      aModel.Forward(ctx, pointer(prompt), n, pointer(logits));
      took := timer.Stop;
    finally
      ctx.Free;
    end;
    cmp := InferCompare(pointer(logits), aRef.F32(FormatUtf8('case%.logits_last',
      [k]), m), aModel.Config.VocabSize, 1, 0);
    want := aRef.I32(FormatUtf8('case%.greedy', [k]), m);
    margins := aRef.F32(FormatUtf8('case%.greedy_margin', [k]), m);
    ctx := aModel.NewContext;
    try
      timer.Start;
      mine := aModel.Greedy(ctx, prompt, m, []);
      went := timer.Stop;
    finally
      ctx.Free;
    end;
    diff := 0;
    while (diff < m) and (diff < length(mine)) and (mine[diff] = want^[diff]) do
      inc(diff);
    margin := 0;
    if diff < m then
      margin := margins^[diff];
    aTest.AddConsole(FormatString('% case %: prompt of % tokens in %, % tokens ' +
      'with it in %; logits cos % maxabs %, greedy equal for % of % tokens ' +
      '(reference margin there %)', [aLabel, k, n, took, length(mine), went,
      cmp.Cosine, cmp.MaxAbs, diff, m, margin]));
    aTest.CheckUtf8(cmp.NonFinite = 0, '% case % logits finite', [aLabel, k]);
    aTest.CheckUtf8(cmp.Cosine >= aCos, '% case % logits cosine %',
      [aLabel, k, cmp.Cosine]);
    aTest.CheckUtf8(cmp.MaxAbs <= aMaxAbs, '% case % logits max error %',
      [aLabel, k, cmp.MaxAbs]);
    aTest.CheckUtf8((diff >= m) or (margin < 1), '% case % greedy leaves the ' +
      'reference at step % where it was % sure', [aLabel, k, diff, margin]);
  end;
end;

procedure CheckDeviceAgainstCpu(aTest: TSynTestCase; aModel: TDecoderModel;
  aDevice: TDecoderDevice; aRef: TInferRefSet; const aLabel: RawUtf8;
  aCos, aMaxAbs: double);
var
  ctx: TDecoderContext;
  ids: PIntegerArray;
  prompt: TIntegerDynArray;
  cpu, dev: TSingleDynArray;
  cmp: TInferCompare;
  k, n, pass: PtrInt;
begin
  SetLength(cpu, aModel.Config.VocabSize);
  SetLength(dev, aModel.Config.VocabSize);
  for k := 0 to 3 do
  begin
    ids := aRef.I32(FormatUtf8('case%.ids', [k]), n);
    SetLength(prompt, n);
    MoveFast(ids^, prompt[0], n * SizeOf(integer));
    for pass := 0 to 1 do
    begin
      if pass = 0 then
        aModel.Device := nil
      else
        aModel.Device := aDevice;
      ctx := aModel.NewContext;
      try
        if pass = 0 then
          aModel.Forward(ctx, pointer(prompt), n, pointer(cpu))
        else
          aModel.Forward(ctx, pointer(prompt), n, pointer(dev));
      finally
        ctx.Free;
      end;
    end;
    aModel.Device := nil;
    cmp := InferCompare(pointer(dev), pointer(cpu), aModel.Config.VocabSize, 1, 0);
    aTest.AddConsole(FormatString('% case %: % tokens, logits against the CPU ' +
      'cos % maxabs %', [aLabel, k, n, cmp.Cosine, cmp.MaxAbs]));
    aTest.CheckUtf8(cmp.NonFinite = 0, '% case % logits finite', [aLabel, k]);
    aTest.CheckUtf8(cmp.Cosine >= aCos, '% case % logits cosine against the CPU %',
      [aLabel, k, cmp.Cosine]);
    aTest.CheckUtf8(cmp.MaxAbs <= aMaxAbs, '% case % logits max error against ' +
      'the CPU %', [aLabel, k, cmp.MaxAbs]);
  end;
end;

procedure TTestInferQwen3.GptOss20b;
const
  GPTOSS20B = 'gpt-oss-20b';
  GPTOSS20B_GGUF = 'gpt-oss-20b-mxfp4.gguf';
var
  dir, refdir, gguf: TFileName;
  ref: TInferRefSet;
  model, g: TDecoderModel;
  l, e, bytes: PtrInt;
  same: boolean;
  timer: TPrecisionTimer;
begin
  {$ifdef CPU32}
  AddConsole('SKIP gpt-oss-20b: 13 GB of weights need a 64-bit process');
  exit;
  {$endif CPU32}
  dir := FindVendorModel(GPTOSS20B + PathDelim + 'model.safetensors.index.json');
  if dir = '' then
  begin
    CheckUtf8(GetEnvironmentVariable('LAI_REQUIRE_MODEL') <> '1',
      'LAI_REQUIRE_MODEL=1 but no vendor/models/gpt-oss-20b');
    AddConsole('SKIP gpt-oss-20b: no vendor/models/gpt-oss-20b (revision in ' +
      'tests/data/infer-ref/gpt-oss-20b/manifest.json)');
    exit;
  end;
  dir := ExtractFilePath(dir);
  refdir := FindInferRefDir(GPTOSS20B);
  if CheckFailed(refdir <> '', 'gpt-oss-20b reference found') then
    exit;
  ref := TInferRefSet.CreateFromFolder(refdir);
  model := nil;
  g := nil;
  try
    timer.Start;
    model := NewDecoderModel(dir, fFast);
    AddConsole(FormatString('gpt-oss-20b loaded in %', [timer.Stop]));
    Check(model is TGptOssModel, 'a TGptOssModel');
    Check(model.Layers[23].ExpertDown[31].DType = idtMXFP4, 'MXFP4 experts');
    // the experts see Q8_0 activations, as in ggml. The chat case (78 tokens,
    // Harmony tokens) loses most there: transformers itself with Q8_0 expert
    // inputs gives logits at cosine 0.99258 / max 3.32 from float32 (measured
    // 2026-10-20), the engine 0.99327 / 3.27; the other cases 0.99999
    CheckLastRows(model, ref, 'safetensors', 0.985, 0.99, 4);
    // the GGUF of the same revision (ggml-org/gpt-oss-20b-GGUF): its experts
    // byte for byte ours, its matrices and embedding in Q8_0
    gguf := FindVendorModel(GPTOSS20B_GGUF);
    if gguf = '' then
    begin
      CheckUtf8(GetEnvironmentVariable('LAI_REQUIRE_MODEL') <> '1',
        'LAI_REQUIRE_MODEL=1 but no vendor/models/gpt-oss-20b-mxfp4.gguf');
      AddConsole('SKIP gpt-oss-20b GGUF: no vendor/models/gpt-oss-20b-mxfp4.gguf');
      exit;
    end;
    timer.Start;
    g := NewDecoderModelFromGguf(gguf, fFast);
    AddConsole(FormatString('gpt-oss-20b GGUF loaded in %', [timer.Stop]));
    Check(g is TGptOssModel, 'GGUF: a TGptOssModel');
    Check((g.Layers[0].Q.DType = idtQ8_0) and (g.Layers[5].ExpertUp[7].DType = idtMXFP4),
      'GGUF: Q8_0 matrices, MXFP4 experts');
    bytes := (model.Config.ExpertIntermediate * model.Config.Hidden div 32) *
      SizeOf(TInferBlockMxfp4);
    same := true;
    for l := 0 to model.Config.Layers - 1 do
      for e := 0 to model.Config.Experts - 1 do
        if not CompareMem(g.Layers[l].ExpertGate[e].Data,
             model.Layers[l].ExpertGate[e].Data, bytes) or
           not CompareMem(g.Layers[l].ExpertUp[e].Data,
             model.Layers[l].ExpertUp[e].Data, bytes) or
           not CompareMem(g.Layers[l].ExpertDown[e].Data,
             model.Layers[l].ExpertDown[e].Data, bytes) then
          same := false;
    Check(same, 'GGUF: every expert byte for byte as repacked from safetensors');
    FreeAndNil(model);
    CheckLastRows(g, ref, 'GGUF', 0.98, 0.99, 4);
  finally
    g.Free;
    model.Free;
    ref.Free;
  end;
end;

procedure TTestInferQwen3.GptOssGguf;
const
  SHARD1 = 'model-00001-of-00002.safetensors';
  SHARD2 = 'model-00002-of-00002.safetensors';
var
  dir, src, tmp: TFileName;
  ref: TInferRefSet;
  s, g, q: TDecoderModel;
  cs, cg: TDecoderContext;
  ls, lg: TSingleDynArray;
  ids: PIntegerArray;
  l, e, k, n, v, bytes: PtrInt;
  ok: boolean;
  cmp: TInferCompare;
  why: RawUtf8;

  function Refused(const aFile, aWhy: RawUtf8): boolean;
  var
    m: TDecoderModel;
  begin
    result := false;
    why := 'accepted';
    try
      m := TGptOssModel.CreateFromGguf(dir + Utf8ToString(aFile), fCpu);
      m.Free;
    except
      on E: Exception do
      begin
        why := StringToUtf8(E.Message);
        result := (E is EInferError) and (PosEx(aWhy, why) > 0);
      end;
    end;
  end;

begin
  dir := FindInferRefDir('tiny-gpt-oss');
  if CheckFailed(dir <> '', 'tiny-gpt-oss found') then
    exit;
  src := MakePath([dir, 'mxfp4'], true);
  dir := MakePath([dir, 'gguf'], true);
  ref := TInferRefSet.CreateFromFolder(src);
  s := nil;
  g := nil;
  q := nil;
  // llama.cpp fixes the SwiGLU limit of gpt-oss at 7 (no metadata for it):
  // the safetensors folder with that limit is the counterpart of the file
  tmp := MakePath([GetSystemPath(spTemp), 'lai-d5b2-' +
    Int64ToUtf8(GetTickCount64)], true);
  ForceDirectories(tmp);
  try
    FileFromString(StringReplaceAll(StringFromFile(src + 'config.json'),
      '"swiglu_limit": 0.8', '"swiglu_limit": 7'), tmp + 'config.json');
    CopyFile(src + 'model.safetensors.index.json',
      tmp + 'model.safetensors.index.json', false);
    CopyFile(src + SHARD1, tmp + SHARD1, false);
    CopyFile(src + SHARD2, tmp + SHARD2, false);
    s := TGptOssModel.Create(tmp, fCpu);
    CheckUtf8(s.Config.SwiGluLimit = 7, 'the counterpart has the limit 7');
    g := NewDecoderModelFromGguf(dir + 'bf16.gguf', fCpu);
    Check(g is TGptOssModel, 'architecture gpt-oss: a TGptOssModel');
    // the settings of the metadata = those of config.json
    Check((g.Config.Hidden = s.Config.Hidden) and (g.Config.Layers = s.Config.Layers) and
      (g.Config.Heads = s.Config.Heads) and (g.Config.KvHeads = s.Config.KvHeads) and
      (g.Config.HeadDim = s.Config.HeadDim) and (g.Config.VocabSize = s.Config.VocabSize) and
      (g.Config.Experts = s.Config.Experts) and
      (g.Config.ExpertsUsed = s.Config.ExpertsUsed) and
      (g.Config.ExpertIntermediate = s.Config.ExpertIntermediate) and
      (g.Config.MaxPositions = s.Config.MaxPositions), 'sizes');
    Check((g.Config.RopeTheta = s.Config.RopeTheta) and
      (g.Config.RopeFactor = s.Config.RopeFactor) and
      (g.Config.RopeOriginal = s.Config.RopeOriginal) and
      (g.Config.RopeBetaFast = s.Config.RopeBetaFast) and
      (g.Config.RopeBetaSlow = s.Config.RopeBetaSlow) and
      (g.Config.RopeTruncate = s.Config.RopeTruncate) and
      (g.Config.RopeAttention = s.Config.RopeAttention), 'YaRN');
    Check((g.Config.SwiGluLimit = s.Config.SwiGluLimit) and
      (g.Config.SwiGluAlpha = s.Config.SwiGluAlpha), 'SwiGLU of llama.cpp');
    ok := length(g.Config.Spec) = length(s.Config.Spec);
    if ok then
      for l := 0 to high(g.Config.Spec) do
        if (g.Config.Spec[l].Window <> s.Config.Spec[l].Window) or
           (g.Config.Spec[l].Ffn <> dfMoe) then
          ok := false;
    Check(ok, 'the even layers slide, all with experts');
    Check(g.Extras = s.Extras, 'the same extras');
    // the experts in place: the converter's repacking = ours, byte for byte
    bytes := (s.Config.ExpertIntermediate * s.Config.Hidden div 32) *
      SizeOf(TInferBlockMxfp4);
    ok := true;
    for l := 0 to g.Config.Layers - 1 do
      for e := 0 to g.Config.Experts - 1 do
        if (g.Layers[l].ExpertGate[e].DType <> idtMXFP4) or
           not CompareMem(g.Layers[l].ExpertGate[e].Data,
             s.Layers[l].ExpertGate[e].Data, bytes) or
           not CompareMem(g.Layers[l].ExpertUp[e].Data,
             s.Layers[l].ExpertUp[e].Data, bytes) or
           not CompareMem(g.Layers[l].ExpertDown[e].Data,
             s.Layers[l].ExpertDown[e].Data, bytes) then
          ok := false;
    Check(ok, 'the MXFP4 experts byte for byte as repacked from safetensors');
    // the logits bit for bit, every position
    v := s.Config.VocabSize;
    for k := 0 to 2 do
    begin
      ids := ref.I32(FormatUtf8('case%.ids', [k]), n);
      SetLength(ls, n * v);
      SetLength(lg, n * v);
      cs := s.NewContext;
      cg := g.NewContext;
      try
        s.Forward(cs, ids, n, pointer(ls), true);
        g.Forward(cg, ids, n, pointer(lg), true);
      finally
        cs.Free;
        cg.Free;
      end;
      CheckUtf8(CompareMem(pointer(ls), pointer(lg), n * v * SizeOf(single)),
        'case % GGUF = safetensors bit for bit', [k]);
    end;
    // the matrices in Q8_0 as the published file: within the Q8_0 error
    q := NewDecoderModelFromGguf(dir + 'q8_0.gguf', fFast);
    Check((q.Layers[0].Q.DType = idtQ8_0) and (q.Layers[0].ExpertUp[2].DType = idtMXFP4),
      'Q8_0 matrices, MXFP4 experts');
    for k := 0 to 2 do
    begin
      ids := ref.I32(FormatUtf8('case%.ids', [k]), n);
      SetLength(lg, n * v);
      SetLength(ls, n * v);
      cs := s.NewContext;
      cg := q.NewContext;
      try
        s.Forward(cs, ids, n, pointer(ls), true);
        q.Forward(cg, ids, n, pointer(lg), true);
      finally
        cs.Free;
        cg.Free;
      end;
      // measured 2026-10-20: logits within 0.042, cosine 0.99985
      cmp := InferCompare(pointer(lg), pointer(ls), n * v, 0.1, 0.05);
      CheckUtf8(InferCompareOk(cmp) and (cmp.Cosine > 0.999),
        'case % Q8_0 GGUF: %', [k, InferCompareText(cmp)]);
      AddConsole(FormatString('gpt-oss GGUF case % Q8_0 vs BF16: %',
        [k, InferCompareText(cmp)]));
    end;
    // YaRN betas of the file, not llama.cpp's defaults
    FreeAndNil(q);
    q := NewDecoderModelFromGguf(dir + 'betas.gguf', fCpu);
    Check((q.Config.RopeBetaFast = 16) and (q.Config.RopeBetaSlow = 2),
      'the YaRN betas of the metadata');
    // refusals
    CheckUtf8(Refused('bad-arch.gguf', 'architecture'), 'another architecture: %', [why]);
    CheckUtf8(Refused('bad-rope.gguf', 'rope scaling'), 'another rope scaling: %', [why]);
    CheckUtf8(Refused('bad-yarn.gguf', 'attention factor'), 'a YaRN attn_factor: %', [why]);
    CheckUtf8(Refused('bad-tied.gguf', 'tied embeddings'), 'no output.weight: %', [why]);
    CheckUtf8(Refused('bad-missing.gguf', 'attn_sinks'), 'a missing sink: %', [why]);
    CheckUtf8(Refused('bad-extra.gguf', 'understood'), 'an extra tensor: %', [why]);
    CheckUtf8(Refused('bad-scale.gguf', 'beyond the range'), 'an MXFP4 exponent of 150: %',
      [why]);
  finally
    q.Free;
    g.Free;
    s.Free;
    ref.Free;
    DirectoryDeleteAll(tmp);
  end;
end;

procedure TTestInferQwen3.GptOssConfig;
var
  dir, tmp: TFileName;
  ref: TInferRefSet;
  base, doc: TDocVariantData;
  rope: PDocVariantData;
  why, detail: RawUtf8;
  m, b: TDecoderModel;
  s: TDecoderLayerSpecDynArray;
  nullv: variant;
  la, lb: TSingleDynArray;
  ids: PIntegerArray;
  n: PtrInt;
  theta, r: variant;

  function Load: TDecoderModel;
  begin
    FileFromString(doc.ToJson, tmp + 'config.json');
    doc.Clear;
    doc.InitCopy(variant(base), JSON_FAST_FLOAT); // the next change from the file
    result := NewDecoderModel(tmp, fCpu);
  end;

  function Refused: RawUtf8;
  begin
    result := '';
    try
      Load.Free;
    except
      on E: EInferError do
        result := StringToUtf8(E.Message);
    end;
  end;

  /// the logits of case 2 of aModel into aLogits
  procedure Logits(aModel: TDecoderModel; var aLogits: TSingleDynArray);
  var
    ctx: TDecoderContext;
  begin
    SetLength(aLogits, aModel.Config.VocabSize);
    ctx := aModel.NewContext;
    try
      aModel.Forward(ctx, ids, n, pointer(aLogits));
    finally
      ctx.Free;
    end;
  end;

  /// the rope settings of doc (a copy of base)
  function RopeOf: PDocVariantData;
  begin
    if not doc.GetAsObject('rope_parameters', result) then
      result := nil;
  end;

begin
  dir := FindInferRefDir('tiny-gpt-oss');
  if CheckFailed(dir <> '', 'tiny-gpt-oss found') then
    exit;
  ref := TInferRefSet.CreateFromFolder(dir);
  base.InitFast;
  doc.InitFast;
  SetVariantNull(nullv); // JSON null
  ids := ref.I32('case2.ids', n);
  tmp := MakePath([GetSystemPath(spTemp), 'lai-d5-' + Int64ToUtf8(GetTickCount64)], true);
  ForceDirectories(tmp);
  b := nil;
  try
    base.InitJsonFromFile(dir + 'config.json', JSON_FAST_FLOAT);
    CopyFile(dir + 'model.safetensors', tmp + 'model.safetensors', false);
    doc.InitCopy(variant(base), JSON_FAST_FLOAT);
    b := Load;
    Logits(b, la);
    // the transformers 4 form: rope_scaling, rope_theta at the top level -
    // the very same model
    // (copied first: adding to doc may move the object rope points into)
    rope := RopeOf;
    theta := rope^.Value['rope_theta'];
    rope^.Delete('rope_theta');
    r := variant(rope^);
    doc.Delete('rope_parameters');
    doc.AddValue('rope_theta', theta);
    doc.AddValue('rope_scaling', r);
    m := Load;
    try
      Logits(m, lb);
      Check(CompareMem(pointer(la), pointer(lb), length(la) * SizeOf(single)),
        'rope_scaling and rope_theta: the same logits');
    finally
      m.Free;
    end;
    // a theta in both places: the one of rope_parameters (transformers moves
    // the top-level one in by setdefault)
    SetFloat(doc, 'rope_theta', 10000);
    m := Load;
    try
      Check(m.Config.RopeTheta = 150000, 'rope_theta of rope_parameters first');
    finally
      m.Free;
    end;
    // rope_parameters without a theta: the one at the top level, else
    // GptOssConfig's 150000
    RopeOf^.Delete('rope_theta');
    SetFloat(doc, 'rope_theta', 10000);
    m := Load;
    try
      Check(m.Config.RopeTheta = 10000, 'rope_theta at the top level');
    finally
      m.Free;
    end;
    RopeOf^.Delete('rope_theta');
    m := Load;
    try
      Check(m.Config.RopeTheta = 150000, 'rope_theta 150000 by default');
    finally
      m.Free;
    end;
    // no rope settings at all: GptOssConfig's YaRN, which tiny-gpt-oss uses
    doc.Delete('rope_parameters');
    m := Load;
    try
      Check((m.Config.RopeFactor = 32) and (m.Config.RopeOriginal = 4096) and
        not m.Config.RopeTruncate, 'YaRN by default');
      Logits(m, lb);
      Check(CompareMem(pointer(la), pointer(lb), length(la) * SizeOf(single)),
        'no rope settings: the same logits');
    finally
      m.Free;
    end;
    // factor null: max_position_embeddings / original, as transformers
    RopeOf^.AddOrUpdateValue('factor', nullv);
    doc.I['max_position_embeddings'] := 131072;
    m := Load;
    try
      Check(m.Config.RopeFactor = 32, 'factor null: 131072 / 4096');
      Logits(m, lb);
      Check(CompareMem(pointer(la), pointer(lb), length(la) * SizeOf(single)),
        'factor null: the same logits');
    finally
      m.Free;
    end;
    // attention_factor null: none, derived from the factor
    RopeOf^.AddOrUpdateValue('attention_factor', nullv);
    m := Load;
    try
      Logits(m, lb);
      Check(CompareMem(pointer(la), pointer(lb), length(la) * SizeOf(single)),
        'attention_factor null: the same logits');
    finally
      m.Free;
    end;
    // the YaRN variants against their reference factors
    RopeOf^.B['truncate'] := true;
    m := Load;
    try
      Check(m.Config.RopeTruncate, 'truncate');
      CheckUtf8(RotaryMatches(m, ref, 'rope_t', detail), 'YaRN truncate: %', [detail]);
    finally
      m.Free;
    end;
    // truncate missing: true, as rope_parameters.get("truncate", True)
    RopeOf^.Delete('truncate');
    m := Load;
    try
      Check(m.Config.RopeTruncate, 'truncate true by default');
    finally
      m.Free;
    end;
    rope := RopeOf;
    SetFloat(rope^, 'attention_factor', 1.25);
    SetFloat(rope^, 'beta_fast', 16);
    SetFloat(rope^, 'beta_slow', 2);
    m := Load;
    try
      CheckUtf8(RotaryMatches(m, ref, 'rope_a', detail), 'YaRN attention_factor: %',
        [detail]);
    finally
      m.Free;
    end;
    // no layer_types: the even layers slide (GptOssConfig); no sliding_window
    // either: 128
    doc.Delete('layer_types');
    m := Load;
    try
      s := m.Config.Spec;
      Check((s[0].Window = 5) and (s[1].Window = 0) and (s[2].Window = 5),
        'gpt-oss: the even layers slide by default');
    finally
      m.Free;
    end;
    doc.Delete('sliding_window');
    m := Load;
    try
      s := m.Config.Spec;
      Check((s[0].Window = 128) and (s[1].Window = 0) and (s[2].Window = 128),
        'gpt-oss: sliding_window 128 by default');
    finally
      m.Free;
    end;
    // swiglu_alpha is read: another one, other logits
    SetFloat(doc, 'swiglu_alpha', 2);
    m := Load;
    try
      Check(m.Config.SwiGluAlpha = 2, 'swiglu_alpha 2');
      Logits(m, lb);
      Check(not CompareMem(pointer(la), pointer(lb), length(la) * SizeOf(single)),
        'swiglu_alpha changes the logits');
    finally
      m.Free;
    end;
    doc.Delete('swiglu_limit');
    m := Load;
    try
      Check(m.Config.SwiGluLimit = 7, 'swiglu_limit 7 by default');
    finally
      m.Free;
    end;
    // refused
    doc.AddOrUpdateValue('sliding_window', nullv);
    why := Refused;
    CheckUtf8(PosEx('without a sliding window', why) > 0, 'sliding_window null: %', [why]);
    doc.I['sliding_window'] := 0;
    why := Refused;
    CheckUtf8(PosEx('a sliding_window of 0', why) > 0, 'sliding_window 0: %', [why]);
    doc.AddOrUpdateValue('layer_types', _JsonFast('["full_attention"]'));
    why := Refused;
    CheckUtf8(PosEx('layer types for', why) > 0, 'layer types of another count: %', [why]);
    doc.AddOrUpdateValue('layer_types', _JsonFast(
      '["full_attention","chunked_attention","sliding_attention"]'));
    why := Refused;
    CheckUtf8(PosEx('chunked_attention', why) > 0, 'an unknown layer type: %', [why]);
    doc.AddOrUpdateValue('quantization_config', _JsonFast('{"quant_method":"mxfp4"}'));
    why := Refused;
    // MXFP4 settings over BF16 experts: the blocks are missing
    CheckUtf8(PosEx('gate_up_proj_blocks', why) > 0, 'MXFP4 without blocks: %', [why]);
    doc.B['attention_bias'] := false;
    why := Refused;
    CheckUtf8(PosEx('attention_bias', why) > 0, 'attention_bias false: %', [why]);
    doc.B['tie_word_embeddings'] := true;
    why := Refused;
    CheckUtf8(PosEx('tied', why) > 0, 'tied embeddings: %', [why]);
    SetFloat(doc, 'swiglu_limit', 0);
    why := Refused;
    CheckUtf8(PosEx('swiglu_limit', why) > 0, 'swiglu_limit 0: %', [why]);
    // num_key_value_heads null: every head its own KV head - 4 here, the file
    // has 2: refused by the shapes
    doc.AddOrUpdateValue('num_key_value_heads', nullv);
    why := Refused;
    CheckUtf8(PosEx('k_proj.weight is shaped', why) > 0, 'num_key_value_heads null: %',
      [why]);
    doc.Delete('head_dim');
    why := Refused;
    CheckUtf8(PosEx('"head_dim"', why) > 0, 'no head_dim: %', [why]);
    RopeOf^.U['rope_type'] := 'default';
    why := Refused;
    CheckUtf8(PosEx('rope_type "default"', why) > 0, 'plain RoPE: %', [why]);
    SetFloat(RopeOf^, 'mscale', 1);
    why := Refused;
    CheckUtf8(PosEx('rope setting mscale', why) > 0, 'mscale: %', [why]);
    RopeOf^.Delete('factor');
    why := Refused;
    CheckUtf8(PosEx('without a factor', why) > 0, 'no factor: %', [why]);
    SetFloat(RopeOf^, 'factor', 0);
    why := Refused;
    CheckUtf8(PosEx('a YaRN factor of', why) > 0, 'a factor of 0: %', [why]);
    SetFloat(RopeOf^, 'factor', 0.5);
    why := Refused;
    CheckUtf8(PosEx('invalid YaRN', why) > 0, 'a factor below 1: %', [why]);
    RopeOf^.Delete('original_max_position_embeddings');
    why := Refused;
    CheckUtf8(PosEx('original_max_position_embeddings', why) > 0, 'no original: %', [why]);
    // fewer layers than the file holds: a tensor not understood
    doc.I['num_hidden_layers'] := 2;
    doc.AddOrUpdateValue('layer_types', _JsonFast('["sliding_attention","full_attention"]'));
    why := Refused;
    CheckUtf8(PosEx('tensors in the file', why) > 0, 'a tensor left over: %', [why]);
  finally
    b.Free;
    DirectoryDeleteAll(tmp);
    ref.Free;
  end;
end;

end.
