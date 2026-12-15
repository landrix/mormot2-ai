/// native inference engine - the Qwen3 forward pass on a Vulkan device
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - phases 4c/4d of docs/native-inference.md: TQwen3Vulkan runs the layers of a
//   TQwen3Model on the device of a TInferVulkanBackend - RMSNorm, the
//   projections, rotary positions, causal attention over a KV cache that lives
//   on the device, SwiGLU, the residuals, the final norm and the head - as one
//   recorded batch per chunk of tokens: the embeddings and rotary factors go
//   up, the logits come down, and the host waits once
// - the arithmetic is float throughout (the weights dequantized as
//   InferRowToF32 does): logits match the CPU within a tolerance, not in bits
// - the KV cache holds half floats by default (KvF16): decoding a long
//   context reads every cached key and value per token, half the bytes
// - the model's weights are uploaded once, at Create; the model and the
//   backend must outlive the TQwen3Vulkan and its contexts
// - a mixture of experts (dfMoe, phase D slice D3): the router logits on the
//   device, then the batch is submitted and the host chooses the experts
//   (TDecoderModel.Route, one wait per layer with experts) and starts the next
//   batch with their token rows and weights; then expert by expert in id order
//   its tokens gathered, its SwiGLU block by the Linear shaders, its output
//   added back with the router weights (gatherrows.comp, scatteradd.comp); the
//   experts of a layer stay one buffer when they are one tensor in the file
//   (GGUF) and each lies at a multiple of minStorageBufferOffsetAlignment,
//   each expert then bound at its offset (TInferVulkan.BatchDispatchAt)
// - a decode step (one token, slice D3c) chooses on the device when every
//   layer with experts has them in one buffer the device binds whole:
//   route.comp writes the expert ids and weights (as TDecoderModel.Route, the
//   weights in float, sorted by id), linear8.comp built with -DIDS computes
//   gate, up and down of the k chosen experts at once, moecombine.comp sums
//   them in id order - the token is one batch without a wait (RouteOnDevice);
//   a prefill and a run with a RouteTape choose on the host
// - sliding-window layers and layers without rotary positions (NoPE, backlog
//   D4b): the attention reads only the keys of the window, qkrope leaves q and
//   k unrotated; the cache on the device keeps every row (as
//   TDecoderContext.FullCache on the CPU), so a context can go back to any
//   length - the narrow cache of the CPU only saves memory
// - gpt-oss (TDecoderModel.Extras, slice D5d2): attention sinks in every
//   attention shader (binding 5, attnmerge.comp binding 2), the output, router
//   and expert biases (an expert's row as an index in the push constants),
//   the clamped SwiGLU (swiglu.comp with alpha and limit) and its MXFP4
//   experts through linear8.comp and gemm8.comp
// - Qwen3.5 (phase D, slice D7e2): the Gated DeltaNet layers (dnconv.comp,
//   dnprep.comp, deltarule.comp, gatednorm.comp) with their states on the
//   device - zeroed when a sequence starts, copied to and from the restore
//   points of TDecoderContext (SaveStates, LoadStates) -, the output gate of
//   the full attention (splitgate.comp, gatemul.comp) and the partial rotary
//   share (qkrope.comp with rot); the KV cache only for the attention layers
// - Gemma 4 (phase D, slice D6e2): heads of their own shape per layer (the
//   buffers sized for the widest, the cache per layer, the attention planned
//   per layer), heads of 512 values (attention.comp built with 4 queries per
//   work group and 4 outputs per invocation: SPV_ATTENTION512), K=V (v bound
//   to the raw keys), the value norm (qkrope.comp with vnorm), the second
//   rotary set (its factors in fDevCos2), the attention scale, the norms
//   around both blocks (SandwichNorm), GeGLU (geglu.comp), the dense block
//   beside the experts (dfDenseMoe: the router on its own norm in fDevH2, the
//   experts' sum in fDevMoeOut), the expert scales (route.comp, or
//   TDecoderModel.Route on the host), the layer scalar (scale.comp) and the
//   logit softcap on the logits read back; gate and up of the experts of a
//   GGUF file (one tensor, per expert its gate rows then its up rows) one
//   buffer, so a decode step routes on the device (linear8.comp -DIDS from a
//   base byte)
unit mormot.ai.infer.model.qwen3.vulkan;

{
  *****************************************************************************

    - TQwen3VkContext: a sequence and its KV cache on the device
    - TQwen3Vulkan: Forward and Greedy of a TQwen3Model on the device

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
  mormot.ai.infer.tensor,
  mormot.ai.infer.backend,
  mormot.ai.infer.vulkan,
  mormot.ai.infer.backend.vulkan,
  mormot.ai.infer.decoder,
  mormot.ai.infer.model.qwen3;

type
  TQwen3Vulkan = class;

  /// one device buffer per layer
  TInferVkBufferDynArray = array of TInferVkBuffer;

  /// one sequence: its token ids and its KV cache on the device
  // - a TQwen3Context of TQwen3Vulkan: Length, Common, Truncate, Reset and the
  // ids at every position as there (Capacity: of the device cache); the CPU
  // arrays stay empty
  TQwen3VkContext = class(TQwen3Context)
  protected
    fRows: PtrInt;
    fDevKeys, fDevValues: TInferVkBufferDynArray; // per layer [capacity, kvWidth]
    // device scratch for up to fRows token rows
    fDevX, fDevH, fDevQ, fDevK, fDevV, fDevAttn, fDevTmp, fDevGate, fDevUp, fDevCos: TInferVkBuffer;
    fPart, fLogits: TInferVkBuffer;
    // a layer with experts: router logits (on the device, then read back),
    // the rows of one expert (gathered input, output), the token rows and
    // weights of every expert in id order (written into fMoeIn, then copied)
    fDevRoute, fRouteOut, fDevGather, fDevExpOut, fDevIdx, fDevW,
      fMoeIn: TInferVkBuffer;
    fRoute, fChosenW: TSingleDynArray;
    fChosen, fStart: TIntegerDynArray;
    // a decode step routed on the device (slice D3c): the k expert ids and
    // weights, the gate / up and down rows of the k experts; CheckRoute reads
    // the choice back through fKOut
    fDevKIds, fDevKW, fDevKGate, fDevKUp, fDevKDown, fKOut: TInferVkBuffer;
    fKIds: TIntegerDynArray;
    fKW: TSingleDynArray;
    // the head in parts (TQwen3Vulkan.fHeadPart < VocabSize): one part's logits
    fHeadTemp: TInferVkBuffer;
    // host-visible: the inputs of a batch, and the logits it returns
    fIn, fOut: TInferVkBuffer;
    // Qwen3.5: the Q rows with their gates and the gates alone; the
    // convolved Q, K, V rows, z, beta, the decay and the output of a DeltaNet
    // layer; per DeltaNet layer its states (nil for the others), and their
    // copies per restore point slot
    fDevQg, fDevGateQ, fDevQkv, fDevZ, fDevBeta, fDevDecay,
      fDevCore: TInferVkBuffer;
    fDevConv, fDevState: TInferVkBufferDynArray;
    fDevSlotConv, fDevSlotState: array of TInferVkBufferDynArray;
    // Gemma 4: the rotary factors of the second set, the router input
    // (dfDenseMoe), the experts' sum
    fDevCos2, fDevH2, fDevMoeOut: TInferVkBuffer;
    // Gemma 4 E2B / E4B: the projection of the embeddings to the per-layer
    // inputs ([rows, Layers * P]), the inputs ([Layers, rows, P]; copied in as
    // the table rows), the gated input of a layer ([rows, P]); a table row on
    // the host
    fDevPleProj, fDevPle, fDevPleH: TInferVkBuffer;
    fPleRow: TSingleDynArray;
    procedure FreeScratch;
    procedure FreeCache;
    procedure FreeStates;
    /// the states into restore point slot aSlot, on the device
    procedure SaveStates(aSlot: PtrInt); override;
    /// the states of slot aSlot back, on the device
    procedure LoadStates(aSlot: PtrInt); override;
  public
    destructor Destroy; override;
  end;

  /// how the attention of one layer runs (TQwen3Vulkan.Plan): its shader, the
  // heads and rows of a work group and the key ranges of a row - for every
  // layer, and for one with a sliding window (W...)
  TVkAttentionPlan = record
    Att, WAtt: TInferVkPipeline;
    Hb, Rb, Splits, WHb, WSplits: PtrInt;
  end;

  /// the forward pass of a TQwen3Model on the device of a TInferVulkanBackend
  // - a TQwen3Device: Model.Device := this instance makes Model.NewContext
  // (and so a TNativeLlmClient) decode here
  TQwen3Vulkan = class(TQwen3Device)
  protected
    fBackend: TInferVulkanBackend;
    fVk: TInferVulkan;
    fNorm, fSwiGlu, fAttention, fMerge, fAdd, fQkRope, fAddNorm,
      fFlash: TInferVkPipeline;
    fFill0, fGather, fScatter: TInferVkPipeline; // a mixture of experts
    fRouteP, fCombine: TInferVkPipeline; // routed on the device (D3c)
    // Qwen3.5 (D7e2): a Gated DeltaNet and an output gate; a layer is
    // dmDeltaNet
    fDnConv, fDnPrep, fDeltaRule, fGatedNorm, fSplitGate,
      fGateMul: TInferVkPipeline;
    fRecurrent: boolean;
    fMoe: boolean; // a layer with experts
    // every layer with experts can route on the device (one buffer each,
    // bound whole)
    fDeviceRoutable, fRouteOnDevice, fCheckRoute: boolean;
    fRouteChecks, fRouteMismatches: Int64;
    fRouteMaxDiff: double;
    // per layer with experts: the buffer and byte offset of every expert's
    // gate, up and down, and the bytes from one expert to the next when they
    // are one buffer RecordLinearIds can bind (else 0)
    fExpertGate, fExpertUp, fExpertDown: array of TInferVkBufferDynArray;
    fExpertGateAt, fExpertUpAt, fExpertDownAt: array of TInt64DynArray;
    fStrideGate, fStrideUp, fStrideDown: TInt64DynArray;
    // the same for a KV cache of half floats
    fQkRope16, fAttention16, fFlash16: TInferVkPipeline;
    // attndec.comp, for a float or a half-float cache
    fDecode, fDecode16: TInferVkPipeline;
    // attndec.comp -DFAST (NVIDIA, B22 2e): 2 queries, 4 keys per pass
    fDecode2, fDecode2_16: TInferVkPipeline;
    fDecodeRuns: Int64;
    // flashcm.comp: the prefill attention on the matrix units (B31 P2), for a
    // half-float cache
    fFlashCm16: TInferVkPipeline;
    fFlashCmRuns, fFlashCmSplitRuns: Int64;
    fUseFlashCm: boolean;
    // addnorm.comp, swiglu.comp, attnmerge.comp -DXHALF (B31 P2): their
    // output in half floats too, for the next products on the matrix units
    // (TInferVulkanBackend.HalfInputOf) - with CoopMat only (shaderFloat16)
    fAddNormXh, fSwiGluXh, fMergeXh: TInferVkPipeline;
    fFuseHalf: boolean;
    // the O and down projections leave their partial sums of split-K to
    // addnorm.comp (B31 P2): no splitsum.comp for them; RecordDense's output
    fFoldSums: boolean;
    fDenseOut: TInferVkBuffer;
    fDenseSplits: integer;
    fUseFlash, fKvF16, fUseDecode: boolean;
    fDecodeKeys: integer;
    fEpoch: integer; // the backend's WeightEpoch of the uploaded weights
    // the vocabulary rows of the head per binding (LinearPart): below
    // VocabSize, the head runs in parts
    fHeadPart: PtrInt;
    fSplitKeys, fSplitGroups, fDecodeGroups: integer;
    fFlashCmSplitKeys, fFlashCmSplitGroups: integer;
    // Gemma 4: attention.comp for heads of up to 512, GeGLU, the layer scalar;
    // the widest query and KV rows and head of all layers, and the rotary
    // factors per row of the second set (Rope2HeadDim / 2, 0 without)
    fAttention512, fAttention512_16, fGeGlu, fScale, fPleInputs: TInferVkPipeline;
    fMaxQw, fMaxKvw, fMaxHeadDim, fHalf2: PtrInt;
    procedure UploadWeights;
    function Vector(v: PSingleArray; aCount: PtrInt): TInferVkBuffer;
    /// the attention of a layer whose KV heads serve aGroup heads each, its
    // heads of aHeadDim values, for aRows rows after aPast cached ones
    procedure Plan(aCtx: TQwen3VkContext; aGroup, aHeadDim, aWindow, aRows, aPast: PtrInt;
      out aPlan: TVkAttentionPlan);
    /// SwiGLU or GeGLU (Config.Activation) of aCount values
    procedure RecordGlu(aGate, aUp: TInferVkBuffer; aCount: PtrInt);
    /// the dense feed-forward block of layer aLayer: fDevH in, fDevTmp out -
    // with aFold, the down projection's partial sums may be left for the next
    // kernel (TInferVulkanBackend.RecordLinearParts): its output then in
    // fDenseOut as fDenseSplits blocks (else fDevTmp and 1)
    procedure RecordDense(aCtx: TQwen3VkContext; aLayer, aRows: PtrInt;
      aFold: boolean = false);
    // the buffer for the half floats of x, the input of products of aRows x
    // aIn on weights of aType, written by the kernel that makes x (nil: the
    // plain kernel)
    function HalfOut(aX: TInferVkBuffer; aRows, aIn: PtrInt;
      aType: TInferDType): TInferVkBuffer;
    // aSide plus the work groups of one more product side by side on the
    // matrix units (TInferVulkanBackend.CmSideGroups) - -1 once a product of
    // the group runs elsewhere (another weight type): another kernel between
    // them (and its barrier, a new conversion to half floats) - then none
    // counts, each product splits on its own; -1 stays -1
    function SideGroups(aType: TInferDType; aIn, aRows, aOut: PtrInt;
      aSide: Int64): Int64;
    // the residual and the next norm (addnorm.comp): aX += aT, aY = norm(aX)
    // - aRows of aCols; in half floats too where aFuse and the products on
    // aY, on weights of aNextType, take them; aT as aSplits partial sums
    // (RecordLinearParts), or 1
    procedure RecordAddNorm(aX, aT, aWeight, aY: TInferVkBuffer; aRows, aCols: PtrInt;
      aFuse: boolean; aNextType: TInferDType; aSplits: integer);
    /// Gemma 4 E2B / E4B: the per-layer inputs of every layer from fDevX (the
    // scaled embeddings) and the table rows in fDevPle, into fDevPle
    procedure RecordPerLayerInputs(aCtx: TQwen3VkContext; aRows: PtrInt);
    /// Gemma 4 E2B / E4B: the per-layer input of layer aLayer gated into fDevX
    // - aRows rows from row aFirst of the aStride rows of fDevPle (the shared
    // tail: the last row alone)
    procedure RecordPerLayer(aCtx: TQwen3VkContext; aLayer, aRows, aStride,
      aFirst: PtrInt);
    function ChunkRows(aCount: PtrInt; aAllLogits: boolean): PtrInt;
    /// the buffers of a chunk: aOutRows rows of logits, aNormed the normed
    // last row read back too
    procedure Prepare(aCtx: TQwen3VkContext; aTokens, aRows, aOutRows: PtrInt;
      aNormed: boolean);
    /// aCount rows of aIds or of aEmbeds (the other one nil) in one pass;
    // aNormed <> nil receives the normed last row
    // aHead: the head of the logits (TDecoderModel.HeadOf)
    procedure Chunk(aCtx: TQwen3VkContext; aIds: PIntegerArray; aEmbeds: PSingleArray;
      aCount: PtrInt; aLogits: PSingleArray; aAllLogits: boolean;
      aNormed: PSingleArray; aHead: PtrInt);
    /// Forward of aIds or of aEmbeds (the other one nil), chunk by chunk
    procedure ForwardRows(aCtx: TQwen3Context; aIds: PIntegerArray; aEmbeds: PSingleArray;
      aCount: PtrInt; aLogits: PSingleArray; aAllLogits: boolean;
      aNormed: PSingleArray; aHead: PtrInt);
    procedure RecordNorm(x: TInferVkBuffer; aRows, aCols: PtrInt;
      w: PSingleArray; y: TInferVkBuffer);
    procedure RecordElementwise(aPipeline: TInferVkPipeline;
      const aBuffers: array of TInferVkBuffer; aCount: PtrInt);
    /// swiglu.comp over aCount values: the plain SwiGLU, or the clamped one
    // of gpt-oss (SwiGluLimit)
    procedure RecordSwiGlu(aGate, aUp: TInferVkBuffer; aCount: PtrInt);
    /// the device copies of the expert biases of a layer (gpt-oss), nil each
    // without
    procedure ExpertBiases(const aLayer: TQwen3Layer; out aGate, aUp,
      aDown: TInferVkBuffer);
    /// the experts of layer aLayer: the router on aRouterIn, the experts on
    // fDevH, their weighted sum into aOut - submits the batch so far and
    // begins the next one
    procedure RecordMoe(aCtx: TQwen3VkContext; aLayer, aRows: PtrInt;
      aRouterIn, aOut: TInferVkBuffer);
    /// the same for one token row, the experts chosen on the device - no
    // submit in between
    procedure RecordMoeDevice(aCtx: TQwen3VkContext; aLayer: PtrInt;
      aRouterIn, aOut: TInferVkBuffer);
    /// CheckRoute: submit, compare the device's choice with
    // TDecoderModel.Route on the same logits, begin the next batch
    procedure CheckDeviceRoute(aCtx: TQwen3VkContext; aLayer: PtrInt);
    /// submit the batch being recorded and begin the next one when it has
    // room for fewer than aSets dispatches (TInferVulkan.BatchRoom)
    procedure NeedRoom(aSets: PtrInt);
    /// the dmDeltaNet mixer of layer aLayer: fDevH in, fDevTmp out, its
    // states moved on
    procedure RecordDeltaNet(aCtx: TQwen3VkContext; aLayer, aRows: PtrInt);
  public
    /// upload every weight of aModel to the device of aBackend; raises
    // EInferError when a matrix type has no shader (F32 and the GGUF block
    // types have one)
    // - aModel and aBackend are not owned and must outlive this instance
    constructor Create(aModel: TDecoderModel; aBackend: TInferVulkanBackend);
    destructor Destroy; override;
    /// a context for this model on this device (owned by the caller)
    function NewContext: TQwen3VkContext;
    /// NewContext, for TQwen3Model.NewContext
    function NewDeviceContext: TQwen3Context; override;
    /// TQwen3Model.Forward on the device: append aCount tokens to aCtx (a
    // context of this instance) and compute them; aLogits: nil, the last
    // token's [VocabSize] or, when aAllLogits, [aCount, VocabSize]
    procedure Forward(aCtx: TQwen3Context; aIds: PIntegerArray; aCount: PtrInt;
      aLogits: PSingleArray; aAllLogits: boolean = false); override;
    /// TQwen3Model.ForwardEmbeds on the device: aCount embedding rows
    // ([aCount, Hidden] floats) in place of the embeddings of ids, as Forward;
    // aNormed <> nil receives the last row after the final norm ([Hidden]);
    // aHead picks the head of the logits (CreateStack with several heads: all
    // of them are on the device, the product stays in the pass)
    procedure ForwardEmbeds(aCtx: TQwen3Context; aEmbeds: PSingleArray;
      aCount: PtrInt; aLogits: PSingleArray; aAllLogits: boolean = false;
      aNormed: PSingleArray = nil; aHead: PtrInt = 0); override;
    /// keep the cached tokens of aCtx that start aIds, at most aCount - 1
    function Reuse(aCtx: TQwen3Context; aIds: PIntegerArray;
      aCount: PtrInt): PtrInt; override;
    /// TQwen3Model.Greedy on the device
    function Greedy(aCtx: TQwen3Context; const aPrompt: array of integer;
      aMaxNew: PtrInt; const aStop: array of integer): TIntegerDynArray;
    property Backend: TInferVulkanBackend
      read fBackend;
    /// the attention cuts the keys of a row into ranges of about this many
    // keys while there are few work groups (decoding); 0 = never - for tests
    // and tuning, the default (64) suits a discrete GPU
    property SplitKeys: integer
      read fSplitKeys write fSplitKeys;
    /// the blocks of all key ranges of an attention call at most (2048)
    property SplitGroups: integer
      read fSplitGroups write fSplitGroups;
    /// the work groups of the plain attndec.comp build in all (Apple, 256);
    // the FAST build on NVIDIA cuts ranges of DECODE2_KEYS keys instead
    property DecodeGroups: integer
      read fDecodeGroups write fDecodeGroups;
    /// the attention of FLASH_ROWS token rows or more (prefill) through the
    // tiled flash.comp instead of attention.comp - possible with a head
    // dimension up to 128, work groups of 256 and 27 KB of shared memory, by
    // default on an Apple GPU (VendorId $106B) only: there Qwen3-0.6B Q8_0
    // prefills 4000 tokens at 708 instead of 381 tokens/s, while an RTX 5090
    // drops from 9880 to 5840 with it (backlog B8)
    property UseFlash: boolean
      read fUseFlash write fUseFlash;
    /// true when the device runs flash.comp (UseFlash can take it)
    function HasFlash: boolean;
    /// how many device buffers hold the gate matrices of the experts of
    // layer aLayer: 1 when they are one tensor bound at offsets, the number of
    // experts when each has its own, 0 for a dense layer - for tests
    function ExpertBuffers(aLayer: PtrInt): PtrInt;
    /// the attention of a decoded token (one row) from DecodeKeys cached keys
    // on through attndec.comp - one subgroup per work group, no shared memory -
    // instead of attention.comp; default true where HasDecodeAttention
    // - an Apple GPU (VendorId $106B): the plain build in 256 work groups,
    // Qwen3-0.6B decodes with 4000 tokens of context 2.6 times as fast in the
    // attention
    // - NVIDIA ($10DE): the FAST build (2 queries, 4 keys per pass) for a GQA
    // group of up to 2, in ranges of 32-64 keys - the plain one in 256 work
    // groups was half as fast as attention.comp on an RTX 5090 (B22 2e)
    property UseDecodeAttention: boolean
      read fUseDecode write fUseDecode;
    /// UseDecodeAttention from this many keys (default 512 on Apple: below,
    // both kernels take about as long; 4096 on NVIDIA, see DECODE2_MIN_KEYS)
    // - 0: always, for tests
    property DecodeKeys: integer
      read fDecodeKeys write fDecodeKeys;
    /// the layers recorded through attndec.comp so far (for the tests)
    property DecodeRuns: Int64
      read fDecodeRuns;
    /// the attention of FLASH_ROWS token rows or more (prefill) through
    // flashcm.comp on the matrix units of the GPU (backlog B31 P2): queries
    // and the weights of the softmax as half floats too, the products summed
    // in floats - with a cache of half floats (KvF16; a float cache keeps
    // its exact kernels), where the backend runs its products there
    // (TInferVulkan.CoopMat, subgroups of 32), for heads of a multiple of 16
    // up to 128 values; on by default there, before UseFlash
    property UseFlashCm: boolean
      read fUseFlashCm write fUseFlashCm;
    /// true when the device runs flashcm.comp (UseFlashCm can take it)
    function HasFlashCm: boolean;
    /// the kernels that make the inputs of the products on the matrix units
    // (the norms before the attention and the feed-forward block, SwiGLU, the
    // merge of the key ranges) write them in half floats too, so that
    // tohalf.comp does not convert them (backlog B31 P2) - the same values;
    // on by default where the device has the matrix units (CoopMat), used
    // where the backend reads half floats (TInferVulkanBackend.UseCmHalf,
    // HalfInputOf); false: for comparisons
    property FuseHalfInputs: boolean
      read fFuseHalf write fFuseHalf;
    /// the O and down projections split over their inputs (split-K on the
    // matrix units, backlog B31 P2) leave their partial sums to the residual
    // and norm after them (addnorm.comp sums them as splitsum.comp would:
    // the same values, one dispatch less each) - where nothing else comes in
    // between: no output bias, no norm of the block output; the down
    // projection not in the last layer, nor with a layer scalar or per-layer
    // inputs (Gemma 4); on by default; false: for comparisons
    property FoldSplitSums: boolean
      read fFoldSums write fFoldSums;
    /// the layers recorded through flashcm.comp so far (for the tests)
    property FlashCmRuns: Int64
      read fFlashCmRuns;
    /// those of them with more than one key range (attnmerge.comp after)
    property FlashCmSplitRuns: Int64
      read fFlashCmSplitRuns;
    /// flashcm.comp cuts the keys a row sees into ranges of about this many
    // keys (256); 0 = one range - for tests and tuning, like SplitKeys
    property FlashCmSplitKeys: integer
      read fFlashCmSplitKeys write fFlashCmSplitKeys;
    /// the budget of work groups for its key ranges in a call (1024): no more
    // ranges than fit in it, but always one range per row
    property FlashCmSplitGroups: integer
      read fFlashCmSplitGroups write fFlashCmSplitGroups;
    /// true when the device runs attndec.comp: an Apple or NVIDIA GPU (a work
    // group of 32 is one subgroup there), subgroups of 32 with arithmetic
    // (TInferVulkanBackend.SubgroupLinear), a head dimension up to 128 - the
    // plain build on Apple, the FAST one (a GQA group of up to 2) on NVIDIA
    function HasDecodeAttention: boolean;
    /// the KV cache in half floats (default) instead of floats: half the
    // memory, and half the bytes the attention reads per decoded token -
    // the keys and values rounded to 11 significant bits, the logits then
    // within a looser tolerance of the CPU's
    // - what it buys grows with the context: Qwen3-0.6B Q8_0 on an RTX 5090
    // decodes 2-3 % faster at 200 tokens, 6-8 % at 4000, 16-32 % at 16000
    // - what it costs: logits about 1e-3 off instead of 1e-4, harmless where
    // every step ends in a token id; set it false where floats are fed back
    // step after step (ForwardEmbeds loops of a speech model: the error grows,
    // measured 7e-3 on the Qwen3-TTS talker against 3e-5) and to compare
    // with a reference
    // - a context takes it when its cache is allocated, and again on its
    // next Forward while it is empty (after Reset)
    property KvF16: boolean
      read fKvF16 write fKvF16;
    /// a decode step chooses the experts on the device (default true) when
    // every layer with experts holds them in one buffer the device binds
    // whole (DeviceRoutable) and no RouteTape is set - the token is one batch
    // without a wait; false: on the host, one wait per layer with experts
    property RouteOnDevice: boolean
      read fRouteOnDevice write fRouteOnDevice;
    /// true when a decode step can route on the device (see RouteOnDevice)
    property DeviceRoutable: boolean
      read fDeviceRoutable;
    /// diagnosis and tests: after every route on the device the batch is
    // submitted, the router logits and the choice read back and compared
    // with TDecoderModel.Route on the same logits
    property CheckRoute: boolean
      read fCheckRoute write fCheckRoute;
    /// CheckRoute: rows compared, rows whose ids differ, the largest weight
    // difference of the rows with the same ids (the shader computes the
    // weights in float, the host in double)
    property RouteChecks: Int64
      read fRouteChecks;
    property RouteMismatches: Int64
      read fRouteMismatches;
    property RouteMaxDiff: double
      read fRouteMaxDiff;
  end;

var
  /// token rows per recorded batch of a Forward at most - fewer where a
  // dispatch would have more than 65535 work groups or a binding would be too
  // large (TQwen3Vulkan.ChunkRows); 1024 measured fastest on an RTX 5090
  // (backlog B31 P2: a matrix product of 256 rows took about as long as one of
  // 512, pp1024 20,900 -> 39,200 tokens/s against 256) - the tests lower it to
  // cover the borders of chunks
  Qwen3VulkanChunkRows: PtrInt = 1024;


implementation

type
  TNormPush = record
    Rows, Cols: cardinal;
    Eps: single;
  end;

  /// addnorm.comp: t as Splits partial sums (TInferVulkanBackend.
  // RecordLinearParts), 1: as it is
  TAddNormPush = record
    Rows, Cols: cardinal;
    Eps: single;
    Splits: cardinal;
  end;

  TAttentionPush = record
    Rows, Heads, HeadDim, KvHeads, Past, Splits, HeadBlock, RowBlock: cardinal;
    Window: cardinal; // > 0: the keys of the last Window positions only
    HasSinks: cardinal; // 1: the attention sinks of binding 5 (gpt-oss)
    Scale: single; // attention.comp: the factor of the scores, 0: 1 / sqrt(d)
  end;

  TMergePush = record
    Rows, Heads, HeadDim, Splits: cardinal;
    HasSinks: cardinal; // 1: the attention sinks of binding 2
  end;

  /// geglu.comp: the up values from Off on
  TGluPush = record
    N, Off: cardinal;
  end;

  /// pleinputs.comp
  TPleInputsPush = record
    Rows, Layers, P: cardinal;
    Eps, PScale, IScale: single;
  end;

  /// swiglu.comp: Limit > 0 for the clamped SwiGLU of gpt-oss
  TSwiGluPush = record
    N: cardinal;
    Alpha, Limit: single;
  end;

  TQkRopePush = record
    Rows, Heads, KvHeads, HeadDim, Past: cardinal;
    Eps: single;
    Norm: cardinal; // 1: RMSNorm of every Q and K head (QNorm, KNorm)
    Rope: cardinal; // 0: no rotary positions (a NoPE layer)
    Rot: cardinal; // the rotated share of a head (Qwen3.5), 0: all of it
    VNorm: cardinal; // 1: the value norm (Gemma 4)
  end;

  /// dnconv.comp
  TDnConvPush = record
    Rows, Channels, Kw: cardinal;
  end;

  /// dnprep.comp
  TDnPrepPush = record
    KeyHeads, ValueHeads, KeyDim, ValueDim, Channels: cardinal;
  end;

  /// deltarule.comp
  TDeltaRulePush = record
    Rows, Stride, KeyHeads, ValueHeads, KeyDim, ValueDim, Group: cardinal;
  end;

  /// splitgate.comp
  TSplitGatePush = record
    N, D: cardinal;
  end;

  /// gatherrows.comp and scatteradd.comp
  TRowsPush = record
    Cols, First: cardinal;
  end;

const
  /// the logits of every row of a chunk (rows * vocabulary floats, on the
  // device and again to read back): the chunk rows are halved down to this
  // size, as TQwen3Cuda does
  LOGITS_MAX = 256 shl 20;
  /// the queries of one attention.comp work group at most (MAXQ there): the
  // heads of one KV head times rows, which share every key and value read
  ATTENTION_QUERIES = 8;
  /// the same for heads of more than 256 values (SPV_ATTENTION512: MAXQ 4)
  ATTENTION_QUERIES_512 = 4;
  /// attention.comp cuts the keys of a row into ranges of about SPLIT_KEYS
  // when there are few work groups - decoding one token - at most
  // SPLIT_GROUPS work groups in all (then attnmerge.comp combines them)
  SPLIT_KEYS = 64;
  SPLIT_GROUPS = 2048;
  /// the queries of one flash.comp work group at most (QN there)
  FLASH_QUERIES = 32;
  /// from this many token rows on the attention runs flash.comp (UseFlash)
  // or flashcm.comp (UseFlashCm)
  FLASH_ROWS = 16;
  /// flashcm.comp: subgroups of 32 per work group (NSG there), keys per tile
  // (KT), the queries of a work group (16 per subgroup)
  FLASH_CM_NSG = 4;
  FLASH_CM_KT = 32;
  FLASH_CM_QUERIES = 16 * FLASH_CM_NSG;
  /// its key ranges (FlashCmSplitKeys, FlashCmSplitGroups): fewer than
  // attention.comp takes - a work group of 64 queries has more to do, and
  // each range more costs attnmerge.comp. On an RTX 5090 with Qwen3-0.6B
  // Q8_0 (B31 P2) they give 2 ranges at 512 tokens, as the best budget of
  // 256 groups did, and up to 4 per chunk of 1024 rows, as 1024 groups did
  // (the best from 2048 tokens on; at 1024 tokens 2 ranges were 3 % faster)
  FLASH_CM_SPLIT_KEYS = 256;
  FLASH_CM_SPLIT_GROUPS = 1024;
  /// its shared memory in bytes: the queries or a tile of keys or values as
  // half floats (FLASH_CM_ROWS = KVROWS there, the larger of both: rows of
  // 128 + 8), the scores of each subgroup, its weights
  // as half floats (rows of KT + 8), a float per invocation
  FLASH_CM_ROWS = (FLASH_CM_QUERIES + FLASH_CM_KT + abs(FLASH_CM_QUERIES - FLASH_CM_KT)) div 2;
  FLASH_CM_SHARED = 2 * FLASH_CM_ROWS * 136 + 4 * FLASH_CM_NSG * 16 * FLASH_CM_KT +
    2 * FLASH_CM_NSG * 16 * (FLASH_CM_KT + 8) + 4 * 32 * FLASH_CM_NSG;
  /// attndec.comp: the work groups of a decoded token's attention (head
  // blocks times key ranges), and the keys from which it is taken
  DECODE_GROUPS = 256;
  /// attndec.comp -DFAST (NVIDIA): the queries of a work group (a GQA group
  // of up to 2), ranges of DECODE2_KEYS keys - unlike CUDA, more ranges of
  // 32 keys beat fewer of 64 at 8,000 keys on an RTX 5090 (B22 2e)
  DECODE2_QUERIES = 2;
  DECODE2_KEYS = 32;
  /// DecodeKeys on NVIDIA: below about 3,500 keys attention.comp is faster
  // (RTX 5090, Qwen3-0.6B: -9 % at 1,000-3,000 keys, +2 / +5 / +25 % at
  // 4,000 / 8,000 / 12,000)
  DECODE2_MIN_KEYS = 4096;
  /// the key ranges of a row at most: the work groups in z every Vulkan
  // device takes (maxComputeWorkGroupCount[2] >= 65535)
  MAX_SPLITS = 65535;
  /// fPart grows in steps of this many ranges (as TQwen3Cuda)
  PART_STEP = 32;
  DECODE_KEYS = 512;
  /// the shared memory of flash.comp in bytes: queries, a tile of keys or
  // values, the scores and three floats per query
  FLASH_SHARED = 32 * 32 * 16 + 16 * 32 * 16 + 32 * 16 * 4 + 3 * 32 * 4;
  /// the dispatches of a layer (up to 15 for attention with a gate or a
  // DeltaNet block, and a dense block - plus one for each of its 7 or 8
  // products the backend splits over the inputs, split-K of RecordLinear,
  // and one for each of its 4 inputs of products the backend converts to
  // half floats, UseCmHalf - more where weight types on the matrix units and
  // others alternate on one input: about 27 at most), and of one expert of a
  // mixture of experts (8 with the conversions of its two inputs, never
  // split: RecordLinearAt), with a margin: a batch with less
  // room left is submitted first - a model of hundreds of experts fills the
  // 4096 descriptor sets of a batch within one layer
  LAYER_ROOM = 32;
  /// the dispatches of the feed-forward half of a Gemma 4 layer with the
  // dense block beside the experts (routed on the device: about 20, plus one
  // for each of the 4 products that may be split over the inputs, and one
  // for each of the 3 inputs converted to half floats - the router's on the
  // host), checked again before it
  DENSEMOE_ROOM = 31;
  /// the dispatches after its experts: their norm, the sum, the FFN norm,
  // the residual, the layer scalar and the next input norm
  DENSEMOE_TAIL = 8;
  /// the dispatches of the per-layer input of a layer (Gemma 4 E2B / E4B):
  // gate, GeGLU, projection, norm, residual - plus one for each of the 2
  // products that may be split over the inputs, and one for each of their
  // inputs converted to half floats
  PLE_ROOM = 9;
  /// one expert of RecordMoe: gather, gate, up, GLU, down, scatter and the
  // conversions of its two inputs to half floats (8), with a margin
  EXPERT_ROOM = 10;

/// the key ranges fPart holds for aMost ranges of aRows rows: a decoded
// token (one row) in steps of PART_STEP, so the buffer is not reallocated
// every few tokens; several rows exactly (a step there would multiply by the
// rows and could pass a device's binding limit - Codex review)
function PartRanges(aMost, aRows: PtrInt): PtrInt;
begin
  result := aMost;
  if aRows = 1 then
    result := (aMost + PART_STEP - 1) div PART_STEP * PART_STEP;
end;

/// a device buffer of at least aBytes, reallocated (content lost) when smaller
procedure NeedDevice(aVk: TInferVulkan; var aBuffer: TInferVkBuffer;
  aBytes: Int64);
begin
  if (aBuffer <> nil) and (aBuffer.Size >= aBytes) then
    exit;
  FreeAndNil(aBuffer);
  aBuffer := TInferVkBuffer.Create(aVk, aBytes, true);
end;

/// a device buffer of exactly aBytes: a copy of a state takes its size
procedure NeedDeviceOf(aVk: TInferVulkan; var aBuffer: TInferVkBuffer;
  aBytes: Int64);
begin
  if (aBuffer <> nil) and (aBuffer.Size = aBytes) then
    exit;
  FreeAndNil(aBuffer);
  aBuffer := TInferVkBuffer.Create(aVk, aBytes, true);
end;


{ TQwen3VkContext }

destructor TQwen3VkContext.Destroy;
begin
  FreeScratch;
  FreeCache;
  FreeStates;
  inherited Destroy;
end;

procedure TQwen3VkContext.FreeScratch;
begin
  FreeAndNil(fDevX);
  FreeAndNil(fDevH);
  FreeAndNil(fDevQ);
  FreeAndNil(fDevK);
  FreeAndNil(fDevV);
  FreeAndNil(fDevAttn);
  FreeAndNil(fDevTmp);
  FreeAndNil(fDevGate);
  FreeAndNil(fDevUp);
  FreeAndNil(fDevCos);
  FreeAndNil(fIn);
  FreeAndNil(fDevRoute);
  FreeAndNil(fRouteOut);
  FreeAndNil(fDevGather);
  FreeAndNil(fDevExpOut);
  FreeAndNil(fDevIdx);
  FreeAndNil(fDevW);
  FreeAndNil(fMoeIn);
  FreeAndNil(fDevKIds);
  FreeAndNil(fDevKW);
  FreeAndNil(fDevKGate);
  FreeAndNil(fDevKUp);
  FreeAndNil(fDevKDown);
  FreeAndNil(fKOut);
  FreeAndNil(fDevQg);
  FreeAndNil(fDevGateQ);
  FreeAndNil(fDevQkv);
  FreeAndNil(fDevZ);
  FreeAndNil(fDevBeta);
  FreeAndNil(fDevDecay);
  FreeAndNil(fDevCore);
  FreeAndNil(fDevCos2);
  FreeAndNil(fDevH2);
  FreeAndNil(fDevMoeOut);
  FreeAndNil(fDevPleProj);
  FreeAndNil(fDevPle);
  FreeAndNil(fDevPleH);
  fRows := 0;
end;

procedure TQwen3VkContext.FreeCache;
var
  i: PtrInt;
begin
  for i := 0 to high(fDevKeys) do
  begin
    FreeAndNil(fDevKeys[i]);
    FreeAndNil(fDevValues[i]);
  end;
  fDevKeys := nil;
  fDevValues := nil;
  FreeAndNil(fPart);
  FreeAndNil(fLogits);
  FreeAndNil(fHeadTemp);
  FreeAndNil(fOut);
  fCapacity := 0;
end;

procedure FreeBuffers(var aBuffers: TInferVkBufferDynArray);
var
  i: PtrInt;
begin
  for i := 0 to high(aBuffers) do
    FreeAndNil(aBuffers[i]);
  aBuffers := nil;
end;

procedure TQwen3VkContext.FreeStates;
var
  i: PtrInt;
begin
  FreeBuffers(fDevConv);
  FreeBuffers(fDevState);
  for i := 0 to high(fDevSlotConv) do
  begin
    FreeBuffers(fDevSlotConv[i]);
    FreeBuffers(fDevSlotState[i]);
  end;
  fDevSlotConv := nil;
  fDevSlotState := nil;
end;

procedure TQwen3VkContext.SaveStates(aSlot: PtrInt);
var
  l: PtrInt;
  dev: TQwen3Vulkan;
begin
  dev := TQwen3Vulkan(fDevice);
  dev.fBackend.GpuLock;
  try
    if aSlot >= system.length(fDevSlotState) then
    begin
      SetLength(fDevSlotConv, aSlot + 1);
      SetLength(fDevSlotState, aSlot + 1);
    end;
    if system.length(fDevSlotState[aSlot]) <> system.length(fDevState) then
    begin
      FreeBuffers(fDevSlotConv[aSlot]);
      FreeBuffers(fDevSlotState[aSlot]);
      SetLength(fDevSlotConv[aSlot], system.length(fDevConv));
      SetLength(fDevSlotState[aSlot], system.length(fDevState));
    end;
    for l := 0 to high(fDevState) do
      if fDevState[l] <> nil then
      begin
        NeedDeviceOf(dev.fVk, fDevSlotConv[aSlot][l], fDevConv[l].Size);
        NeedDeviceOf(dev.fVk, fDevSlotState[aSlot][l], fDevState[l].Size);
      end;
    // one batch of copies, waited for
    dev.fVk.BatchBegin;
    try
      for l := 0 to high(fDevState) do
        if fDevState[l] <> nil then
        begin
          dev.fVk.BatchCopy(fDevConv[l], 0, fDevSlotConv[aSlot][l], 0, fDevConv[l].Size);
          dev.fVk.BatchCopy(fDevState[l], 0, fDevSlotState[aSlot][l], 0,
            fDevState[l].Size);
        end;
    except
      dev.fVk.BatchAbort;
      raise;
    end;
    dev.fVk.BatchSubmit;
  finally
    dev.fBackend.GpuUnLock;
  end;
end;

procedure TQwen3VkContext.LoadStates(aSlot: PtrInt);
var
  l: PtrInt;
  dev: TQwen3Vulkan;
begin
  dev := TQwen3Vulkan(fDevice);
  dev.fBackend.GpuLock;
  try
    dev.fVk.BatchBegin;
    try
      for l := 0 to high(fDevState) do
        if fDevState[l] <> nil then
        begin
          dev.fVk.BatchCopy(fDevSlotConv[aSlot][l], 0, fDevConv[l], 0, fDevConv[l].Size);
          dev.fVk.BatchCopy(fDevSlotState[aSlot][l], 0, fDevState[l], 0,
            fDevState[l].Size);
        end;
    except
      dev.fVk.BatchAbort;
      raise;
    end;
    dev.fVk.BatchSubmit;
  finally
    dev.fBackend.GpuUnLock;
  end;
end;


{ TQwen3Vulkan }

constructor TQwen3Vulkan.Create(aModel: TDecoderModel; aBackend: TInferVulkanBackend);
var
  l, hd: PtrInt;
  wide: cardinal;
begin
  inherited Create;
  if (aModel = nil) or (aBackend = nil) then
    EInferError.RaiseUtf8('%.Create: no model or no backend', [self]);
  // the layers it runs: attention or a Gated DeltaNet (Qwen3.5, slice D7e2),
  // and a dense SwiGLU block or experts
  fRecurrent := false;
  for l := 0 to high(aModel.Config.Spec) do
    case aModel.Config.Spec[l].Mixer of
      dmAttention:
        ;
      dmDeltaNet:
        fRecurrent := true;
    else
      EInferError.RaiseUtf8('%: layers of another kind not supported', [self]);
    end;
  // attention sinks, the output, router and expert biases and the clamped
  // SwiGLU of gpt-oss run here too (slice D5d2)
  fMoe := false;
  for l := 0 to high(aModel.Config.Spec) do
    if aModel.Config.Spec[l].Ffn <> dfDense then
      fMoe := true;
  // gpt-oss, Qwen3.5 and Gemma 4 (slice D6e2)
  if aModel.Extras - DECODER_EXTRAS_GPTOSS - DECODER_EXTRAS_GEMMA4 -
     [dxOutputGate, dxPartialRope] <> [] then
    EInferError.RaiseUtf8('%: % computes what this device does not', [self, aModel]);
  // the per-layer inputs of a layer go through geglu.comp (Gemma 4 E2B / E4B)
  if (aModel.Config.PerLayerInput > 0) and
     (aModel.Config.Activation <> daGeluTanh) then
    EInferError.RaiseUtf8('%: per-layer inputs without GeGLU not supported', [self]);
  // deltarule.comp keeps a column of S in 32 invocations of 8 values each,
  // dnconv.comp the inputs of a channel in one
  if fRecurrent and ((aModel.Config.LinKeyDim > 256) or
     (aModel.Config.LinConv < 1) or (aModel.Config.LinConv > 8) or
     (aModel.Config.LinValueHeads mod aModel.Config.LinKeyHeads <> 0)) then
    EInferError.RaiseUtf8('%: a Gated DeltaNet of key dim % and kernel % not ' +
      'supported', [self, aModel.Config.LinKeyDim, aModel.Config.LinConv]);
  // qkrope.comp keeps one normalized head in shared memory
  // and attention.comp reads it as vec4 (SPV_ATTENTION512 for a head of more
  // than 256 values)
  fMaxQw := 0;
  fMaxKvw := 0;
  fMaxHeadDim := 0;
  for l := 0 to high(aModel.Config.Spec) do
  begin
    if aModel.Config.Spec[l].Mixer <> dmAttention then
      continue;
    hd := aModel.Config.Spec[l].HeadDim;
    if (hd > 512) or (hd and 3 <> 0) then
      EInferError.RaiseUtf8('%: head dimension % not supported', [self, hd]);
    fMaxQw := MaxPtrInt(fMaxQw, aModel.Config.Heads * hd);
    fMaxKvw := MaxPtrInt(fMaxKvw, aModel.Config.Spec[l].KvHeads * hd);
    fMaxHeadDim := MaxPtrInt(fMaxHeadDim, hd);
  end;
  fHalf2 := aModel.Rope2HeadDim shr 1;
  fModel := aModel;
  fBackend := aBackend;
  fSplitKeys := SPLIT_KEYS;
  fFlashCmSplitKeys := FLASH_CM_SPLIT_KEYS;
  fFlashCmSplitGroups := FLASH_CM_SPLIT_GROUPS;
  fSplitGroups := SPLIT_GROUPS;
  fDecodeGroups := DECODE_GROUPS;
  fKvF16 := true;
  fVk := aBackend.Vulkan;
  // the row norms with work groups of 1024 or 512 where the device has them:
  // a decode step norms one row, so one work group waits out the latency of
  // its loads (backlog B20: 4 of 25 ms per token of Qwen3.8-27B with 128)
  // - addnorm.comp with half as many invocations, each on two columns
  // (B31 P2): as many rounds of loads, two per round, and the work groups
  // of a prefill (one per row) fit the GPU more at once
  wide := 128;
  if (fVk.MaxInvocations >= 1024) and (fVk.MaxGroupSizeX >= 1024) then
    wide := 1024
  else if (fVk.MaxInvocations >= 512) and (fVk.MaxGroupSizeX >= 512) then
    wide := 512;
  case wide of
    1024:
      fNorm := TInferVkPipeline.Create(fVk, @SPV_RMSNORM1024, length(SPV_RMSNORM1024),
        3, SizeOf(TNormPush));
    512:
      fNorm := TInferVkPipeline.Create(fVk, @SPV_RMSNORM512, length(SPV_RMSNORM512),
        3, SizeOf(TNormPush));
  else
    fNorm := TInferVkPipeline.Create(fVk, @SPV_RMSNORM, length(SPV_RMSNORM), 3,
      SizeOf(TNormPush));
  end;
  fSwiGlu := TInferVkPipeline.Create(fVk, @SPV_SWIGLU, length(SPV_SWIGLU), 2,
    SizeOf(TSwiGluPush));
  fAttention := TInferVkPipeline.Create(fVk, @SPV_ATTENTION, length(SPV_ATTENTION),
    6, SizeOf(TAttentionPush));
  fAttention16 := TInferVkPipeline.Create(fVk, @SPV_ATTENTION_F16,
    length(SPV_ATTENTION_F16), 6, SizeOf(TAttentionPush));
  fMerge := TInferVkPipeline.Create(fVk, @SPV_ATTNMERGE, length(SPV_ATTNMERGE), 3,
    SizeOf(TMergePush));
  // flash.comp and attndec.comp: heads of up to 128 values, the scale of
  // 1 / sqrt(headDim)
  if (fMaxHeadDim <= 128) and (aModel.Config.AttentionScale = 0) and
     (fVk.MaxInvocations >= 256) and
     (fVk.MaxGroupSizeX >= 256) and (fVk.MaxSharedMemory >= FLASH_SHARED) then
  begin
    fFlash := TInferVkPipeline.Create(fVk, @SPV_FLASH, length(SPV_FLASH), 6,
      SizeOf(TAttentionPush));
    fFlash.Name := 'flash';
    fFlash16 := TInferVkPipeline.Create(fVk, @SPV_FLASH_F16,
      length(SPV_FLASH_F16), 6, SizeOf(TAttentionPush));
    fFlash16.Name := 'flash';
    fUseFlash := fVk.VendorId = $106B; // Apple
  end;
  // flashcm.comp: the matrix units as the backend's gemm8.comp -DCOOPMAT
  // (whole subgroups of 32), heads of up to 128 values and the scale of
  // 1 / sqrt(headDim); a head of no multiple of 16 keeps the others (Plan)
  if (fMaxHeadDim <= 128) and (aModel.Config.AttentionScale = 0) and
     fVk.CoopMat and (fVk.CoopSubgroupSize = 32) and
     (fVk.CoopMaxSubgroups >= FLASH_CM_NSG) and
     (fVk.SubgroupStages and VK_SHADER_STAGE_COMPUTE_BIT <> 0) and
     (fVk.SubgroupOperations and VK_SUBGROUP_FEATURE_BASIC_BIT <> 0) and
     (fVk.MaxInvocations >= 32 * FLASH_CM_NSG) and
     (fVk.MaxGroupSizeX >= 32 * FLASH_CM_NSG) and
     (fVk.MaxSharedMemory >= FLASH_CM_SHARED) then
  begin
    fFlashCm16 := TInferVkPipeline.Create(fVk, @SPV_FLASH_CM_F16,
      length(SPV_FLASH_CM_F16), 6, SizeOf(TAttentionPush), {fullsubgroups=}true);
    fFlashCm16.Name := 'flashcm';
    fUseFlashCm := true;
  end;
  // attndec.comp needs a work group of 32 to be one subgroup: the hardware
  // makes it so on Apple and NVIDIA GPUs
  if fBackend.SubgroupLinear and (fVk.SubgroupSize = 32) and
     ((fVk.VendorId = $106B) or (fVk.VendorId = $10DE)) and
     (fMaxHeadDim <= 128) and (aModel.Config.AttentionScale = 0) then
  begin
    if fVk.VendorId <> $10DE then // Apple: the plain build
    begin
      fDecode := TInferVkPipeline.Create(fVk, @SPV_ATTNDEC, length(SPV_ATTNDEC), 6,
        SizeOf(TAttentionPush));
      fDecode.Name := 'attndec';
      fDecode16 := TInferVkPipeline.Create(fVk, @SPV_ATTNDEC_F16,
        length(SPV_ATTNDEC_F16), 6, SizeOf(TAttentionPush));
      fDecode16.Name := 'attndec';
    end
    else // NVIDIA: the FAST build only
    begin
      fDecode2 := TInferVkPipeline.Create(fVk, @SPV_ATTNDEC2, length(SPV_ATTNDEC2),
        6, SizeOf(TAttentionPush));
      fDecode2.Name := 'attndec2';
      fDecode2_16 := TInferVkPipeline.Create(fVk, @SPV_ATTNDEC2_F16,
        length(SPV_ATTNDEC2_F16), 6, SizeOf(TAttentionPush));
      fDecode2_16.Name := 'attndec2';
    end;
    fUseDecode := true;
  end;
  fDecodeKeys := DECODE_KEYS;
  if fDecode2 <> nil then
    fDecodeKeys := DECODE2_MIN_KEYS;
  fAdd := TInferVkPipeline.Create(fVk, @SPV_ADD, length(SPV_ADD), 3, 4);
  fFill0 := TInferVkPipeline.Create(fVk, @SPV_FILL0, length(SPV_FILL0), 1, 4);
  fGather := TInferVkPipeline.Create(fVk, @SPV_GATHERROWS, length(SPV_GATHERROWS), 3,
    SizeOf(TRowsPush));
  fScatter := TInferVkPipeline.Create(fVk, @SPV_SCATTERADD, length(SPV_SCATTERADD),
    4, SizeOf(TRowsPush));
  fRouteP := TInferVkPipeline.Create(fVk, @SPV_ROUTE, length(SPV_ROUTE), 4, 16);
  fCombine := TInferVkPipeline.Create(fVk, @SPV_MOECOMBINE, length(SPV_MOECOMBINE),
    3, 8);
  fRouteP.Name := 'route';
  fCombine.Name := 'moecombine';
  fRouteOnDevice := true;
  fDnConv := TInferVkPipeline.Create(fVk, @SPV_DNCONV, length(SPV_DNCONV), 3,
    SizeOf(TDnConvPush));
  fDnPrep := TInferVkPipeline.Create(fVk, @SPV_DNPREP, length(SPV_DNPREP), 6,
    SizeOf(TDnPrepPush));
  fDeltaRule := TInferVkPipeline.Create(fVk, @SPV_DELTARULE, length(SPV_DELTARULE), 5,
    SizeOf(TDeltaRulePush));
  fGatedNorm := TInferVkPipeline.Create(fVk, @SPV_GATEDNORM, length(SPV_GATEDNORM), 4,
    SizeOf(TNormPush));
  fSplitGate := TInferVkPipeline.Create(fVk, @SPV_SPLITGATE, length(SPV_SPLITGATE), 3,
    SizeOf(TSplitGatePush));
  fGateMul := TInferVkPipeline.Create(fVk, @SPV_GATEMUL, length(SPV_GATEMUL), 2, 4);
  fDnConv.Name := 'dnconv';
  fDnPrep.Name := 'dnprep';
  fDeltaRule.Name := 'deltarule';
  fGatedNorm.Name := 'gatednorm';
  fSplitGate.Name := 'splitgate';
  fGateMul.Name := 'gatemul';
  fFill0.Name := 'fill0';
  fGather.Name := 'gatherrows';
  fScatter.Name := 'scatteradd';
  fQkRope := TInferVkPipeline.Create(fVk, @SPV_QKROPE, length(SPV_QKROPE), 8,
    SizeOf(TQkRopePush));
  fQkRope16 := TInferVkPipeline.Create(fVk, @SPV_QKROPE_F16,
    length(SPV_QKROPE_F16), 8, SizeOf(TQkRopePush));
  case wide of
    1024:
      fAddNorm := TInferVkPipeline.Create(fVk, @SPV_ADDNORM512,
        length(SPV_ADDNORM512), 4, SizeOf(TAddNormPush));
    512:
      fAddNorm := TInferVkPipeline.Create(fVk, @SPV_ADDNORM256, length(SPV_ADDNORM256),
        4, SizeOf(TAddNormPush));
  else
    fAddNorm := TInferVkPipeline.Create(fVk, @SPV_ADDNORM, length(SPV_ADDNORM), 4,
      SizeOf(TAddNormPush));
  end;
  fFoldSums := true;
  fQkRope.Name := 'qkrope';
  fQkRope16.Name := 'qkrope';
  fAddNorm.Name := 'addnorm';
  // the same kernels writing their output in half floats too: float16_t,
  // which the device has with the matrix units
  if fVk.CoopMat then
  begin
    case wide of
      1024:
        fAddNormXh := TInferVkPipeline.Create(fVk, @SPV_ADDNORM512_XH,
          length(SPV_ADDNORM512_XH), 5, SizeOf(TAddNormPush));
      512:
        fAddNormXh := TInferVkPipeline.Create(fVk, @SPV_ADDNORM256_XH,
          length(SPV_ADDNORM256_XH), 5, SizeOf(TAddNormPush));
    else
      fAddNormXh := TInferVkPipeline.Create(fVk, @SPV_ADDNORM_XH,
        length(SPV_ADDNORM_XH), 5, SizeOf(TAddNormPush));
    end;
    fAddNormXh.Name := 'addnorm';
    fSwiGluXh := TInferVkPipeline.Create(fVk, @SPV_SWIGLU_XH, length(SPV_SWIGLU_XH),
      3, SizeOf(TSwiGluPush));
    fSwiGluXh.Name := 'swiglu';
    fMergeXh := TInferVkPipeline.Create(fVk, @SPV_ATTNMERGE_XH,
      length(SPV_ATTNMERGE_XH), 4, SizeOf(TMergePush));
    fMergeXh.Name := 'attnmerge';
    fFuseHalf := true;
  end;
  fAttention512 := TInferVkPipeline.Create(fVk, @SPV_ATTENTION512,
    length(SPV_ATTENTION512), 6, SizeOf(TAttentionPush));
  fAttention512_16 := TInferVkPipeline.Create(fVk, @SPV_ATTENTION512_F16,
    length(SPV_ATTENTION512_F16), 6, SizeOf(TAttentionPush));
  fGeGlu := TInferVkPipeline.Create(fVk, @SPV_GEGLU, length(SPV_GEGLU), 2,
    SizeOf(TGluPush));
  fScale := TInferVkPipeline.Create(fVk, @SPV_SCALE, length(SPV_SCALE), 1, 8);
  fPleInputs := TInferVkPipeline.Create(fVk, @SPV_PLEINPUTS, length(SPV_PLEINPUTS),
    3, SizeOf(TPleInputsPush));
  fPleInputs.Name := 'pleinputs';
  fAttention512.Name := 'attention';
  fAttention512_16.Name := 'attention';
  fGeGlu.Name := 'geglu';
  fScale.Name := 'scale';
  fNorm.Name := 'rmsnorm';
  fSwiGlu.Name := 'swiglu';
  fAttention.Name := 'attention';
  fAttention16.Name := 'attention';
  fMerge.Name := 'attnmerge';
  fAdd.Name := 'add';
  fBackend.GpuLock;
  try
    UploadWeights;
  finally
    fBackend.GpuUnLock;
  end;
end;

function TQwen3Vulkan.HasFlash: boolean;
begin
  result := fFlash <> nil;
end;

function TQwen3Vulkan.HasFlashCm: boolean;
begin
  result := fFlashCm16 <> nil;
end;

function TQwen3Vulkan.ExpertBuffers(aLayer: PtrInt): PtrInt;
var
  e, j: PtrInt;
  seen: boolean;
begin
  result := 0;
  if (aLayer < 0) or (aLayer >= length(fExpertGate)) then
    exit;
  for e := 0 to high(fExpertGate[aLayer]) do
  begin
    seen := false;
    for j := 0 to e - 1 do
      if fExpertGate[aLayer][j] = fExpertGate[aLayer][e] then
        seen := true;
    if not seen then
      inc(result);
  end;
end;

function TQwen3Vulkan.HasDecodeAttention: boolean;
begin
  result := (fDecode <> nil) or (fDecode2 <> nil);
end;

destructor TQwen3Vulkan.Destroy;
begin
  // the model no longer hands out contexts of this device
  if (fModel <> nil) and (fModel.Device = self) then
    fModel.Device := nil;
  // the copies of the model's weights on the backend: the model may compute
  // with another backend (it forgets only there when freed), and memory it
  // frees later may come back at the same address with other weights
  if (fModel <> nil) and (fBackend <> nil) then
    fModel.ForgetWeights(fBackend);
  fPleInputs.Free;
  fScale.Free;
  fGeGlu.Free;
  fAttention512_16.Free;
  fAttention512.Free;
  fGateMul.Free;
  fSplitGate.Free;
  fGatedNorm.Free;
  fDeltaRule.Free;
  fDnPrep.Free;
  fDnConv.Free;
  fCombine.Free;
  fRouteP.Free;
  fScatter.Free;
  fGather.Free;
  fFill0.Free;
  fMergeXh.Free;
  fSwiGluXh.Free;
  fAddNormXh.Free;
  fAddNorm.Free;
  fQkRope16.Free;
  fQkRope.Free;
  fAdd.Free;
  fFlashCm16.Free;
  fFlash16.Free;
  fFlash.Free;
  fDecode2_16.Free;
  fDecode2.Free;
  fDecode16.Free;
  fDecode.Free;
  fMerge.Free;
  fAttention16.Free;
  fAttention.Free;
  fSwiGlu.Free;
  fNorm.Free;
  inherited Destroy;
end;

function TQwen3Vulkan.Vector(v: PSingleArray; aCount: PtrInt): TInferVkBuffer;
begin
  result := fBackend.DeviceWeight(v, idtF32, Int64(aCount) * 4);
end;

procedure TQwen3Vulkan.ExpertBiases(const aLayer: TQwen3Layer; out aGate, aUp,
  aDown: TInferVkBuffer);
var
  ne, fi: PtrInt;
begin
  ne := fModel.Config.Experts;
  fi := fModel.Config.ExpertIntermediate;
  aGate := nil;
  aUp := nil;
  aDown := nil;
  if aLayer.ExpertGateBias <> nil then
    aGate := Vector(aLayer.ExpertGateBias, ne * fi);
  if aLayer.ExpertUpBias <> nil then
    aUp := Vector(aLayer.ExpertUpBias, ne * fi);
  if aLayer.ExpertDownBias <> nil then
    aDown := Vector(aLayer.ExpertDownBias, ne * fModel.Config.Hidden);
end;

procedure TQwen3Vulkan.UploadWeights;
var
  c: TQwen3Config;
  l, qw, kvw, cd, vd, hd, f: PtrInt;
  ly: ^TQwen3Layer;

  // a vector that may be absent
  procedure Maybe(v: PSingleArray; aCount: PtrInt);
  begin
    if v <> nil then
      Vector(v, aCount);
  end;

  // a layer matrix in one binding; the head (aParts) also in several
  function Matrix(const w: TInferWeight; aRows, aCols: PtrInt;
    aParts: boolean = false): PtrInt;
  begin
    if not fBackend.GpuLinear(w.DType, aCols) then
      EInferError.RaiseUtf8('%: no shader for a % matrix of % columns',
        [self, INFER_DTYPE_NAME[w.DType], aCols]);
    result := fBackend.LinearPart(w.DType, aCols, aRows);
    if (result < aRows) and not aParts then
      EInferError.RaiseUtf8('%: a % x % % matrix exceeds what the device binds',
        [self, aRows, aCols, INFER_DTYPE_NAME[w.DType]]);
    fBackend.UploadLinear(w, aCols, aRows);
  end;

  // the experts of a layer: one buffer when they lie one after the other in
  // host memory (a tensor of a GGUF file) at offsets the device can bind,
  // else one buffer per expert
  procedure Experts(const w: TInferWeightDynArray; aRows, aCols: PtrInt;
    out aBuf: TInferVkBufferDynArray; out aAt: TInt64DynArray; out aStride: Int64);
  var
    e: PtrInt;
    slice, align: Int64;
    one: boolean;
    buf: TInferVkBuffer;
  begin
    SetLength(aBuf, length(w));
    SetLength(aAt, length(w));
    aStride := 0;
    if length(w) = 0 then
      exit;
    slice := Int64(aRows) * (aCols div INFER_DTYPE_BLOCK[w[0].DType]) *
      INFER_DTYPE_SIZE[w[0].DType];
    // the shaders read the weights as 4-byte words from the bound offset
    align := fVk.MinStorageAlignment;
    if align < 4 then
      align := 4;
    one := slice mod align = 0;
    for e := 0 to high(w) do
    begin
      if not fBackend.GpuLinear(w[e].DType, aCols) then
        EInferError.RaiseUtf8('%: no shader for a % expert of % columns',
          [self, INFER_DTYPE_NAME[w[e].DType], aCols]);
      if fBackend.LinearPart(w[e].DType, aCols, aRows) < aRows then
        EInferError.RaiseUtf8('%: a % x % % expert exceeds what the device binds',
          [self, aRows, aCols, INFER_DTYPE_NAME[w[e].DType]]);
      if (w[e].DType <> w[0].DType) or
         (PtrUInt(w[e].Data) <> PtrUInt(w[0].Data) + PtrUInt(e) * PtrUInt(slice)) then
        one := false;
    end;
    if one then
    begin
      buf := fBackend.DeviceWeight(w[0].Data, w[0].DType, slice * length(w));
      for e := 0 to high(w) do
      begin
        aBuf[e] := buf;
        aAt[e] := e * slice;
      end;
      // RecordLinearIds binds the whole buffer, an expert at id * stride
      if fBackend.GpuLinearIds(w[0].DType, aCols, buf) and (slice and 3 = 0) then
        aStride := slice;
    end
    else
      for e := 0 to high(w) do
      begin
        aBuf[e] := fBackend.DeviceWeight(w[e].Data, w[e].DType, Int64(aRows) *
          (aCols div INFER_DTYPE_BLOCK[w[e].DType]) * INFER_DTYPE_SIZE[w[e].DType]);
        aAt[e] := 0;
      end;
  end;

  // gate and up of the experts of a layer as one GGUF tensor stores them
  // (Gemma 4, ffn_gate_up_exps): per expert its gate rows, then its up rows -
  // one buffer for both, each bound at its offset and every expert 2 slices
  // on; false (nothing uploaded) when they do not lie so in host memory, or a
  // slice is no multiple of the offset alignment of the device
  function GateUp(aLayer: PtrInt): boolean;
  var
    e: PtrInt;
    slice, align: Int64;
    buf: TInferVkBuffer;
    g, u: ^TInferWeightDynArray;
  begin
    result := false;
    g := @fModel.Layers[aLayer].ExpertGate;
    u := @fModel.Layers[aLayer].ExpertUp;
    if (length(g^) = 0) or (length(u^) <> length(g^)) or
       not fBackend.GpuLinear(g^[0].DType, c.Hidden) or
       (fBackend.LinearPart(g^[0].DType, c.Hidden, c.ExpertIntermediate) <
        c.ExpertIntermediate) then
      exit;
    slice := Int64(c.ExpertIntermediate) * (c.Hidden div INFER_DTYPE_BLOCK[g^[0].DType]) *
      INFER_DTYPE_SIZE[g^[0].DType];
    align := fVk.MinStorageAlignment;
    if align < 4 then
      align := 4;
    if slice mod align <> 0 then
      exit;
    for e := 0 to high(g^) do
      if (g^[e].DType <> g^[0].DType) or (u^[e].DType <> g^[0].DType) or
         (PtrUInt(g^[e].Data) <> PtrUInt(g^[0].Data) + PtrUInt(e * 2 * slice)) or
         (PtrUInt(u^[e].Data) <> PtrUInt(g^[e].Data) + PtrUInt(slice)) then
        exit;
    buf := fBackend.DeviceWeight(g^[0].Data, g^[0].DType, 2 * slice * length(g^));
    SetLength(fExpertGate[aLayer], length(g^));
    SetLength(fExpertUp[aLayer], length(g^));
    SetLength(fExpertGateAt[aLayer], length(g^));
    SetLength(fExpertUpAt[aLayer], length(g^));
    for e := 0 to high(g^) do
    begin
      fExpertGate[aLayer][e] := buf;
      fExpertUp[aLayer][e] := buf;
      fExpertGateAt[aLayer][e] := e * 2 * slice;
      fExpertUpAt[aLayer][e] := e * 2 * slice + slice;
    end;
    // RecordLinearIds binds the whole buffer, an expert at its base plus id
    // times the stride
    fStrideGate[aLayer] := 0;
    fStrideUp[aLayer] := 0;
    if fBackend.GpuLinearIds(g^[0].DType, c.Hidden, buf) then
    begin
      fStrideGate[aLayer] := 2 * slice;
      fStrideUp[aLayer] := 2 * slice;
    end;
    result := true;
  end;

begin
  // everything up front: a batch cannot upload (and the first token would
  // otherwise carry the whole transfer)
  // the caller holds GpuLock
  c := fModel.Config;
  fExpertGate := nil;
  fExpertUp := nil;
  fExpertDown := nil;
  fExpertGateAt := nil;
  fExpertUpAt := nil;
  fExpertDownAt := nil;
  SetLength(fExpertGate, c.Layers);
  SetLength(fExpertUp, c.Layers);
  SetLength(fExpertDown, c.Layers);
  SetLength(fExpertGateAt, c.Layers);
  SetLength(fExpertUpAt, c.Layers);
  SetLength(fExpertDownAt, c.Layers);
  fStrideGate := nil;
  fStrideUp := nil;
  fStrideDown := nil;
  SetLength(fStrideGate, c.Layers);
  SetLength(fStrideUp, c.Layers);
  SetLength(fStrideDown, c.Layers);
  // route.comp keeps the choice of up to 64 of 4096 experts
  fDeviceRoutable := fMoe and (c.ExpertsUsed <= 64) and (c.Experts <= 4096);
  for l := 0 to c.Layers - 1 do
  begin
    ly := @fModel.Layers[l];
    // the shape of the heads of this layer (Gemma 4: per layer)
    hd := c.Spec[l].HeadDim;
    qw := c.Heads * hd;
    kvw := c.Spec[l].KvHeads * hd;
    if c.Spec[l].Mixer = dmDeltaNet then
    begin
      // the four projections, the output, the convolution and the factors
      cd := fModel.LinChannels;
      vd := c.LinValueHeads * c.LinValueDim;
      Matrix(ly^.LinQkv, cd, c.Hidden);
      Matrix(ly^.LinZ, vd, c.Hidden);
      Matrix(ly^.LinB, c.LinValueHeads, c.Hidden);
      Matrix(ly^.LinA, c.LinValueHeads, c.Hidden);
      Matrix(ly^.LinOut, c.Hidden, vd);
      Vector(ly^.LinConvW, cd * c.LinConv);
      Vector(ly^.LinDtBias, c.LinValueHeads);
      Vector(ly^.LinNegA, c.LinValueHeads);
      Vector(ly^.LinNorm, c.LinValueDim);
    end
    else
    begin
      // an output gate: per head the query, then its gate
      if c.Spec[l].OutputGate then
        Matrix(ly^.Q, 2 * qw, c.Hidden)
      else
        Matrix(ly^.Q, qw, c.Hidden);
      // a layer sharing the cache of an earlier one (Gemma 4 E2B / E4B)
      // has no K and V
      if c.Spec[l].KvShare = 0 then
      begin
        Matrix(ly^.K, kvw, c.Hidden);
        if not c.Spec[l].KIsV then // K=V: the raw keys are the values
          Matrix(ly^.V, kvw, c.Hidden);
      end;
      Matrix(ly^.O, c.Hidden, qw);
    end;
    if c.Spec[l].Ffn in [dfMoe, dfDenseMoe] then
    begin
      Matrix(ly^.Router, c.Experts, c.Hidden);
      if not GateUp(l) then
      begin
        Experts(ly^.ExpertGate, c.ExpertIntermediate, c.Hidden, fExpertGate[l],
          fExpertGateAt[l], fStrideGate[l]);
        Experts(ly^.ExpertUp, c.ExpertIntermediate, c.Hidden, fExpertUp[l],
          fExpertUpAt[l], fStrideUp[l]);
      end;
      Experts(ly^.ExpertDown, c.Hidden, c.ExpertIntermediate, fExpertDown[l],
        fExpertDownAt[l], fStrideDown[l]);
      if (fStrideGate[l] = 0) or (fStrideUp[l] = 0) or (fStrideDown[l] = 0) then
        fDeviceRoutable := false;
    end;
    if c.Spec[l].Ffn in [dfDense, dfDenseMoe] then
    begin
      f := fModel.FfnWidth(l); // Gemma 4 E2B: twice as wide in some layers
      Matrix(ly^.Gate, f, c.Hidden);
      Matrix(ly^.Up, f, c.Hidden);
      Matrix(ly^.Down, c.Hidden, f);
    end;
    Vector(ly^.InputNorm, c.Hidden);
    Vector(ly^.PostNorm, c.Hidden);
    // a layer sharing the cache of an earlier one has a q_norm only
    Maybe(ly^.QNorm, hd);
    Maybe(ly^.KNorm, hd);
    // Gemma 4 E2B / E4B: the gate and projection of the per-layer input
    if c.PerLayerInput > 0 then
    begin
      Matrix(ly^.PleGate, c.PerLayerInput, c.Hidden);
      Matrix(ly^.PleProj, c.Hidden, c.PerLayerInput);
      Vector(ly^.PleNorm, c.Hidden);
    end;
    // Gemma 4: the norms around both blocks, those of the dense block beside
    // the experts, the router scale and the expert scales
    Maybe(ly^.AttnNorm, c.Hidden);
    Maybe(ly^.FfnNorm, c.Hidden);
    Maybe(ly^.DenseOutNorm, c.Hidden);
    Maybe(ly^.MoeInNorm, c.Hidden);
    Maybe(ly^.MoeOutNorm, c.Hidden);
    Maybe(ly^.RouterScale, c.Hidden);
    Maybe(ly^.ExpertScale, c.Experts);
    if ly^.QBias <> nil then
    begin
      Vector(ly^.QBias, qw);
      Vector(ly^.KBias, kvw);
      Vector(ly^.VBias, kvw);
    end;
    // gpt-oss: the output, router and expert biases, the sinks
    if ly^.OBias <> nil then
      Vector(ly^.OBias, c.Hidden);
    if ly^.Sinks <> nil then
      Vector(ly^.Sinks, c.Heads);
    if ly^.RouterBias <> nil then
      Vector(ly^.RouterBias, c.Experts);
    if ly^.ExpertGateBias <> nil then
      Vector(ly^.ExpertGateBias, c.Experts * c.ExpertIntermediate);
    if ly^.ExpertUpBias <> nil then
      Vector(ly^.ExpertUpBias, c.Experts * c.ExpertIntermediate);
    if ly^.ExpertDownBias <> nil then
      Vector(ly^.ExpertDownBias, c.Experts * c.Hidden);
  end;
  Vector(fModel.FinalNorm, c.Hidden);
  // the projection of the embeddings to the per-layer inputs of every layer
  // (in one binding: E2B 52.5 MiB, E4B 105 MiB as F32 - beyond what the
  // device binds refused) and their norm; the table stays on the host
  if c.PerLayerInput > 0 then
  begin
    Matrix(fModel.PerLayerProjection, c.Layers * c.PerLayerInput, c.Hidden);
    Vector(fModel.PerLayerNorm, c.PerLayerInput);
  end;
  // the head: 165 MB in Qwen3-0.6B Q8_0, more than some GPUs bind at once
  // (a stack without one: the normed state only)
  // every head of a stack with several (CreateStack): one shape, one split
  fHeadPart := c.VocabSize;
  for l := 0 to fModel.HeadCount - 1 do
    fHeadPart := Matrix(fModel.HeadOf(l), c.VocabSize, c.Hidden, true);
  fEpoch := fBackend.WeightEpoch;
end;

function TQwen3Vulkan.NewContext: TQwen3VkContext;
begin
  result := TQwen3VkContext.Create;
  result.fDevice := self;
end;

function TQwen3Vulkan.NewDeviceContext: TQwen3Context;
begin
  result := NewContext;
end;

function TQwen3Vulkan.ChunkRows(aCount: PtrInt; aAllLogits: boolean): PtrInt;
var
  widest: Int64;
  c: TQwen3Config;
begin
  c := fModel.Config;
  result := aCount;
  if (Qwen3VulkanChunkRows > 0) and (result > Qwen3VulkanChunkRows) then
    result := Qwen3VulkanChunkRows;
  // RecordLinear takes at most 65535 rows (whatever Qwen3VulkanChunkRows says)
  if result > 65535 then
    result := 65535;
  // an element-wise dispatch (one invocation per value, 128 per work group)
  // has at most 65535 work groups
  widest := fModel.MaxFfnWidth;
  if c.PerLayerInput > widest then
    widest := c.PerLayerInput;
  if c.ExpertIntermediate > widest then
    widest := c.ExpertIntermediate;
  if c.Hidden > widest then
    widest := c.Hidden;
  if Int64(fMaxQw) shr 1 > widest then
    widest := Int64(fMaxQw) shr 1;
  // the output gate: splitgate.comp and gatemul.comp per value of the queries
  if (dxOutputGate in fModel.Extras) and (fMaxQw > widest) then
    widest := fMaxQw;
  if Int64(result) * widest > Int64(65535) * 128 then
    result := (Int64(65535) * 128) div widest;
  // the per-head norms take one work group per row and head
  if Int64(result) * c.Heads > 65535 then
    result := 65535 div c.Heads;
  // gatednorm.comp: one per row and value head of a DeltaNet layer
  if fRecurrent and (Int64(result) * c.LinValueHeads > 65535) then
    result := 65535 div c.LinValueHeads;
  // the projected q, k and v of every row of a DeltaNet layer in one binding
  // (the widest scratch the element-wise limit above leaves out)
  if fRecurrent and (Int64(result) * fModel.LinChannels * 4 > fVk.MaxStorageRange) then
    result := fVk.MaxStorageRange div (Int64(fModel.LinChannels) * 4);
  // the per-layer inputs of every layer of the rows in one binding
  if (c.PerLayerInput > 0) and (Int64(result) * c.Layers * c.PerLayerInput * 4 >
     fVk.MaxStorageRange) then
    result := fVk.MaxStorageRange div (Int64(c.Layers) * c.PerLayerInput * 4);
  // the logits of every row of the chunk in one buffer, and as much to read
  // back: no larger than the device binds, nor than LOGITS_MAX
  if aAllLogits then
    while (result > 1) and ((Int64(result) * c.VocabSize * 4 > fVk.MaxStorageRange) or
          (Int64(result) * c.VocabSize * 4 > LOGITS_MAX)) do
      result := result shr 1;
end;

procedure TQwen3Vulkan.Prepare(aCtx: TQwen3VkContext; aTokens, aRows,
  aOutRows: PtrInt; aNormed: boolean);
var
  c: TQwen3Config;
  cap, kvw, l, half, es: PtrInt;
  back: Int64;
  keys, values: TInferVkBufferDynArray;
begin
  c := fModel.Config;
  kvw := MaxPtrInt(fMaxKvw, 1); // the widest layer
  half := c.RopeDims shr 1; // the rotary factors of a row (of the first set)
  // the states of the DeltaNet layers: each one that is not there yet (an
  // allocation that failed is tried again)
  if fRecurrent then
  begin
    if length(aCtx.fDevState) <> c.Layers then
    begin
      aCtx.FreeStates;
      SetLength(aCtx.fDevConv, c.Layers);
      SetLength(aCtx.fDevState, c.Layers);
    end;
    for l := 0 to c.Layers - 1 do
      if c.Spec[l].Mixer = dmDeltaNet then
      begin
        if aCtx.fDevConv[l] = nil then
          aCtx.fDevConv[l] := TInferVkBuffer.Create(fVk,
            Int64(fModel.LinChannels) * MaxPtrInt(c.LinConv - 1, 1) * 4, true);
        if aCtx.fDevState[l] = nil then
          aCtx.fDevState[l] := TInferVkBuffer.Create(fVk, Int64(c.LinValueHeads) *
            c.LinValueDim * c.LinKeyDim * 4, true);
      end;
  end;
  aCtx.fRecurrent := fRecurrent;
  // an empty context takes the cache format of KvF16
  if (aCtx.fLength = 0) and (aCtx.fCapacity > 0) and (aCtx.fKvF16 <> fKvF16) then
    aCtx.FreeCache;
  if aCtx.fCapacity = 0 then
    aCtx.fKvF16 := fKvF16;
  es := 4; // bytes per cached value
  if aCtx.fKvF16 then
    es := 2;
  // the KV cache: sized as on the CPU (DecoderCacheRows), the cached tokens
  // copied into the new buffers
  if aTokens > aCtx.fCapacity then
  begin
    cap := DecoderCacheRows(aCtx.fCapacity, aTokens, aCtx.fReserve,
      c.MaxPositions);
    // no more than one layer's buffer the device can bind
    if Int64(cap) * kvw * es > fVk.MaxStorageRange then
      cap := fVk.MaxStorageRange div (Int64(kvw) * es);
    if cap < aTokens then
      EInferError.RaiseUtf8('%: a KV cache of % tokens is too large for this device',
        [self, aTokens]);
    SetLength(keys, c.Layers);
    SetLength(values, c.Layers);
    try
      // a DeltaNet layer: its state; a layer sharing the cache of an earlier
      // one (Gemma 4 E2B / E4B) reads that one
      for l := 0 to c.Layers - 1 do
        if (c.Spec[l].Mixer = dmAttention) and (c.Spec[l].KvShare = 0) then
        begin
          // the width of this layer (Gemma 4: per layer)
          kvw := c.Spec[l].KvHeads * c.Spec[l].HeadDim;
          keys[l] := TInferVkBuffer.Create(fVk, Int64(cap) * kvw * es, true);
          values[l] := TInferVkBuffer.Create(fVk, Int64(cap) * kvw * es, true);
        end;
      if aCtx.fLength > 0 then
      begin
        fVk.BatchBegin;
        try
          for l := 0 to c.Layers - 1 do
            if keys[l] <> nil then
            begin
              kvw := c.Spec[l].KvHeads * c.Spec[l].HeadDim;
              fVk.BatchCopy(aCtx.fDevKeys[l], 0, keys[l], 0,
                Int64(aCtx.fLength) * kvw * es);
              fVk.BatchCopy(aCtx.fDevValues[l], 0, values[l], 0,
                Int64(aCtx.fLength) * kvw * es);
            end;
        except
          fVk.BatchAbort;
          raise;
        end;
        fVk.BatchSubmit;
      end;
    except
      for l := 0 to high(keys) do
      begin
        keys[l].Free;
        values[l].Free;
      end;
      raise;
    end;
    for l := 0 to high(aCtx.fDevKeys) do
    begin
      aCtx.fDevKeys[l].Free;
      aCtx.fDevValues[l].Free;
    end;
    aCtx.fDevKeys := keys;
    aCtx.fDevValues := values;
    SetLength(aCtx.fIds, cap);
    aCtx.fCapacity := cap;
  end;
  // the scratch of a chunk
  if aRows > aCtx.fRows then
  begin
    aCtx.FreeScratch;
    NeedDevice(fVk, aCtx.fDevX, Int64(aRows) * c.Hidden * 4);
    NeedDevice(fVk, aCtx.fDevH, Int64(aRows) * c.Hidden * 4);
    NeedDevice(fVk, aCtx.fDevTmp, Int64(aRows) * c.Hidden * 4);
    // (a model of DeltaNet layers alone has no attention: a word each)
    NeedDevice(fVk, aCtx.fDevQ, Int64(aRows) * MaxPtrInt(fMaxQw, 1) * 4);
    NeedDevice(fVk, aCtx.fDevAttn, Int64(aRows) * MaxPtrInt(fMaxQw, 1) * 4);
    NeedDevice(fVk, aCtx.fDevK, Int64(aRows) * MaxPtrInt(fMaxKvw, 1) * 4);
    NeedDevice(fVk, aCtx.fDevV, Int64(aRows) * MaxPtrInt(fMaxKvw, 1) * 4);
    NeedDevice(fVk, aCtx.fDevGate, Int64(aRows) *
      MaxPtrInt(fModel.MaxFfnWidth, c.ExpertIntermediate) * 4);
    NeedDevice(fVk, aCtx.fDevUp, Int64(aRows) *
      MaxPtrInt(fModel.MaxFfnWidth, c.ExpertIntermediate) * 4);
    NeedDevice(fVk, aCtx.fDevCos, Int64(aRows) * MaxPtrInt(half, 1) * 2 * 4); // cos, sin
    // host-visible: embeddings, then cos, then sin - of both sets, then the
    // table rows of the per-layer inputs (Gemma 4 E2B / E4B)
    // (and the rotary factors of one row for the shared tail, Chunk)
    aCtx.fIn := TInferVkBuffer.Create(fVk, (Int64(aRows) *
      (c.Hidden + 2 * half + 2 * fHalf2 + c.Layers * c.PerLayerInput) + 2 * half +
      2 * fHalf2) * 4);
    if c.PerLayerInput > 0 then
    begin
      NeedDevice(fVk, aCtx.fDevPleProj, Int64(aRows) * c.Layers * c.PerLayerInput * 4);
      NeedDevice(fVk, aCtx.fDevPle, Int64(aRows) * c.Layers * c.PerLayerInput * 4);
      NeedDevice(fVk, aCtx.fDevPleH, Int64(aRows) * c.PerLayerInput * 4);
      SetLength(aCtx.fPleRow, c.Layers * c.PerLayerInput);
    end;
    if dxOutputGate in fModel.Extras then
    begin
      NeedDevice(fVk, aCtx.fDevQg, Int64(aRows) * 2 * MaxPtrInt(fMaxQw, 1) * 4);
      NeedDevice(fVk, aCtx.fDevGateQ, Int64(aRows) * MaxPtrInt(fMaxQw, 1) * 4);
    end;
    // Gemma 4: the factors of the second rotary set; the router input and the
    // experts' sum of a dfDenseMoe layer
    if fHalf2 > 0 then
      NeedDevice(fVk, aCtx.fDevCos2, Int64(aRows) * fHalf2 * 2 * 4);
    if dxDenseMoe in fModel.Extras then
    begin
      NeedDevice(fVk, aCtx.fDevH2, Int64(aRows) * c.Hidden * 4);
      NeedDevice(fVk, aCtx.fDevMoeOut, Int64(aRows) * c.Hidden * 4);
    end;
    if fRecurrent then
    begin
      NeedDevice(fVk, aCtx.fDevQkv, Int64(aRows) * fModel.LinChannels * 4);
      NeedDevice(fVk, aCtx.fDevZ, Int64(aRows) * c.LinValueHeads * c.LinValueDim * 4);
      NeedDevice(fVk, aCtx.fDevCore, Int64(aRows) * c.LinValueHeads *
        c.LinValueDim * 4);
      NeedDevice(fVk, aCtx.fDevBeta, Int64(aRows) * c.LinValueHeads * 4);
      NeedDevice(fVk, aCtx.fDevDecay, Int64(aRows) * c.LinValueHeads * 4);
    end;
    if fMoe then
    begin
      NeedDevice(fVk, aCtx.fDevRoute, Int64(aRows) * c.Experts * 4);
      aCtx.fRouteOut := TInferVkBuffer.CreateReadback(fVk, Int64(aRows) * c.Experts * 4);
      NeedDevice(fVk, aCtx.fDevGather, Int64(aRows) * c.Hidden * 4);
      NeedDevice(fVk, aCtx.fDevExpOut, Int64(aRows) * c.Hidden * 4);
      NeedDevice(fVk, aCtx.fDevIdx, Int64(aRows) * c.ExpertsUsed * 4);
      NeedDevice(fVk, aCtx.fDevW, Int64(aRows) * c.ExpertsUsed * 4);
      // host-visible: the token rows, then the weights
      aCtx.fMoeIn := TInferVkBuffer.Create(fVk, Int64(aRows) * c.ExpertsUsed * 8);
      SetLength(aCtx.fRoute, aRows * c.Experts);
      SetLength(aCtx.fChosen, aRows * c.ExpertsUsed);
      SetLength(aCtx.fChosenW, aRows * c.ExpertsUsed);
      SetLength(aCtx.fStart, c.Experts + 1);
      NeedDevice(fVk, aCtx.fDevKIds, Int64(c.ExpertsUsed) * 4);
      NeedDevice(fVk, aCtx.fDevKW, Int64(c.ExpertsUsed) * 4);
      NeedDevice(fVk, aCtx.fDevKGate, Int64(c.ExpertsUsed) * c.ExpertIntermediate * 4);
      NeedDevice(fVk, aCtx.fDevKUp, Int64(c.ExpertsUsed) * c.ExpertIntermediate * 4);
      NeedDevice(fVk, aCtx.fDevKDown, Int64(c.ExpertsUsed) * c.Hidden * 4);
      // host-visible for CheckRoute: the ids, then the weights
      aCtx.fKOut := TInferVkBuffer.CreateReadback(fVk, Int64(c.ExpertsUsed) * 8);
      SetLength(aCtx.fKIds, c.ExpertsUsed);
      SetLength(aCtx.fKW, c.ExpertsUsed);
    end;
    aCtx.fRows := aRows;
  end;
  if aOutRows > 0 then
  begin
    NeedDevice(fVk, aCtx.fLogits, Int64(aOutRows) * c.VocabSize * 4);
    if fHeadPart < c.VocabSize then
      NeedDevice(fVk, aCtx.fHeadTemp, Int64(aOutRows) * fHeadPart * 4);
  end;
  // read back: the logits, then the normed row
  back := Int64(aOutRows) * c.VocabSize * 4;
  if aNormed then
    inc(back, Int64(c.Hidden) * 4);
  if (back > 0) and ((aCtx.fOut = nil) or (aCtx.fOut.Size < back)) then
  begin
    FreeAndNil(aCtx.fOut);
    aCtx.fOut := TInferVkBuffer.CreateReadback(fVk, back);
  end;
end;

procedure TQwen3Vulkan.RecordNorm(x: TInferVkBuffer; aRows, aCols: PtrInt;
  w: PSingleArray; y: TInferVkBuffer);
var
  push: TNormPush;
begin
  push.Rows := aRows;
  push.Cols := aCols;
  push.Eps := fModel.Config.RmsEps;
  fVk.BatchDispatch(fNorm, [x, Vector(w, aCols), y], @push, aRows);
end;

procedure TQwen3Vulkan.RecordElementwise(aPipeline: TInferVkPipeline;
  const aBuffers: array of TInferVkBuffer; aCount: PtrInt);
var
  n: cardinal;
begin
  n := aCount;
  fVk.BatchDispatch(aPipeline, aBuffers, @n, (aCount + 127) div 128);
end;

procedure TQwen3Vulkan.RecordSwiGlu(aGate, aUp: TInferVkBuffer; aCount: PtrInt);
var
  push: TSwiGluPush;
begin
  push.N := aCount;
  push.Alpha := fModel.Config.SwiGluAlpha;
  push.Limit := fModel.Config.SwiGluLimit;
  fVk.BatchDispatch(fSwiGlu, [aGate, aUp], @push, (aCount + 127) div 128);
end;

procedure TQwen3Vulkan.NeedRoom(aSets: PtrInt);
begin
  if fVk.BatchRoom >= aSets then
    exit;
  // e.g. a head in more parts than a batch of BatchMaxSets takes
  if aSets > fVk.BatchMaxSets then
    EInferError.RaiseUtf8('%: % dispatches do not fit a batch of %',
      [self, aSets, fVk.BatchMaxSets]);
  fVk.BatchSubmit;
  fVk.BatchBegin;
end;

procedure TQwen3Vulkan.RecordMoe(aCtx: TQwen3VkContext; aLayer, aRows: PtrInt;
  aRouterIn, aOut: TInferVkBuffer);
var
  ly: ^TQwen3Layer;
  n, h, fi, k, ne, r, j, e, cnt, total: PtrInt;
  idx: PIntegerArray;
  w: PSingleArray;
  push: TRowsPush;
  count: cardinal;
  gb, ub, db: TInferVkBuffer;
begin
  ly := @fModel.Layers[aLayer];
  n := aRows;
  h := fModel.Config.Hidden;
  fi := fModel.Config.ExpertIntermediate;
  k := fModel.Config.ExpertsUsed;
  ne := fModel.Config.Experts;
  ExpertBiases(ly^, gb, ub, db);
  // the router logits down: the batch so far submitted and waited for
  fBackend.RecordLinear(aRouterIn, n, h, ly^.Router, ne, aCtx.fDevRoute, true,
    nil, ly^.RouterBias);
  fVk.BatchCopy(aCtx.fDevRoute, 0, aCtx.fRouteOut, 0, Int64(n) * ne * 4);
  fVk.BatchSubmit;
  MoveFast(aCtx.fRouteOut.Mapped^, pointer(aCtx.fRoute)^, n * ne * SizeOf(single));
  // the choice on the host, as on the CPU - with the scale of every expert
  // (Gemma 4)
  for r := 0 to n - 1 do
    fModel.Route(@aCtx.fRoute[r * ne], @aCtx.fChosen[r * k], @aCtx.fChosenW[r * k],
      ly^.ExpertScale);
  // the token rows and weights of every expert, expert by expert (no batch is
  // pending: fMoeIn may be written)
  idx := aCtx.fMoeIn.Mapped;
  w := @idx^[n * k];
  total := 0;
  for e := 0 to ne - 1 do
  begin
    aCtx.fStart[e] := total;
    for r := 0 to n - 1 do
      for j := 0 to k - 1 do
        if aCtx.fChosen[r * k + j] = e then
        begin
          idx^[total] := r;
          w^[total] := aCtx.fChosenW[r * k + j];
          inc(total);
        end;
  end;
  aCtx.fStart[ne] := total;
  fVk.BatchBegin;
  fVk.BatchCopy(aCtx.fMoeIn, 0, aCtx.fDevIdx, 0, Int64(total) * 4);
  fVk.BatchCopy(aCtx.fMoeIn, Int64(n) * k * 4, aCtx.fDevW, 0, Int64(total) * 4);
  count := n * h;
  fVk.BatchDispatch(fFill0, [aOut], @count, (count + 127) div 128);
  push.Cols := h;
  for e := 0 to ne - 1 do
  begin
    cnt := aCtx.fStart[e + 1] - aCtx.fStart[e];
    if cnt = 0 then
      continue;
    NeedRoom(EXPERT_ROOM);
    push.First := aCtx.fStart[e];
    fVk.BatchDispatch(fGather, [aCtx.fDevH, aCtx.fDevIdx, aCtx.fDevGather], @push, cnt);
    // the biases of expert e (gpt-oss): row e of the biases of all experts
    fBackend.RecordLinearAt(aCtx.fDevGather, cnt, h, ly^.ExpertGate[e].DType,
      fExpertGate[aLayer][e], fExpertGateAt[aLayer][e], fi, aCtx.fDevGate, false,
      gb, e * fi);
    fBackend.RecordLinearAt(aCtx.fDevGather, cnt, h, ly^.ExpertUp[e].DType,
      fExpertUp[aLayer][e], fExpertUpAt[aLayer][e], fi, aCtx.fDevUp, true,
      ub, e * fi);
    RecordGlu(aCtx.fDevGate, aCtx.fDevUp, cnt * fi);
    fBackend.RecordLinearAt(aCtx.fDevGate, cnt, fi, ly^.ExpertDown[e].DType,
      fExpertDown[aLayer][e], fExpertDownAt[aLayer][e], h, aCtx.fDevExpOut, true,
      db, e * h);
    fVk.BatchDispatch(fScatter, [aCtx.fDevExpOut, aCtx.fDevIdx, aCtx.fDevW,
      aOut], @push, cnt);
  end;
end;

type
  /// the push constants of route.comp and moecombine.comp
  TRoutePush = record
    Experts, K, Norm: cardinal;
    HasScale: cardinal; // 1: the scale of every expert (binding 3, Gemma 4)
  end;
  TCombinePush = record
    K, N: cardinal;
  end;

procedure TQwen3Vulkan.RecordMoeDevice(aCtx: TQwen3VkContext; aLayer: PtrInt;
  aRouterIn, aOut: TInferVkBuffer);
var
  ly: ^TQwen3Layer;
  h, fi, k: PtrInt;
  rp: TRoutePush;
  cp: TCombinePush;
  gb, ub, db, scale: TInferVkBuffer;
begin
  ly := @fModel.Layers[aLayer];
  ExpertBiases(ly^, gb, ub, db);
  h := fModel.Config.Hidden;
  fi := fModel.Config.ExpertIntermediate;
  k := fModel.Config.ExpertsUsed;
  // the router logits, the choice into fDevKIds / fDevKW - no submit
  fBackend.RecordLinear(aRouterIn, 1, h, ly^.Router, fModel.Config.Experts,
    aCtx.fDevRoute, true, nil, ly^.RouterBias);
  rp.Experts := fModel.Config.Experts;
  rp.K := k;
  rp.Norm := ord(fModel.Config.NormTopK);
  // the scale of every expert (Gemma 4); without, any buffer is bound
  rp.HasScale := ord(ly^.ExpertScale <> nil);
  scale := aCtx.fDevRoute;
  if ly^.ExpertScale <> nil then
    scale := Vector(ly^.ExpertScale, fModel.Config.Experts);
  fVk.BatchDispatch(fRouteP, [aCtx.fDevRoute, aCtx.fDevKIds, aCtx.fDevKW, scale],
    @rp, 1);
  if fCheckRoute then
    CheckDeviceRoute(aCtx, aLayer);
  // gate and up of the k experts side by side, the activation, down per slot
  // - each from its first expert's byte on (Gemma 4: up behind gate)
  fBackend.RecordLinearIds(aCtx.fDevH, h, ly^.ExpertGate[0].DType,
    fExpertGate[aLayer][0], fStrideGate[aLayer], fi, aCtx.fDevKIds, k, false,
    aCtx.fDevKGate, false, gb, fExpertGateAt[aLayer][0]);
  fBackend.RecordLinearIds(aCtx.fDevH, h, ly^.ExpertUp[0].DType,
    fExpertUp[aLayer][0], fStrideUp[aLayer], fi, aCtx.fDevKIds, k, false,
    aCtx.fDevKUp, true, ub, fExpertUpAt[aLayer][0]);
  RecordGlu(aCtx.fDevKGate, aCtx.fDevKUp, k * fi);
  fBackend.RecordLinearIds(aCtx.fDevKGate, fi, ly^.ExpertDown[0].DType,
    fExpertDown[aLayer][0], fStrideDown[aLayer], h, aCtx.fDevKIds, k, true,
    aCtx.fDevKDown, true, db, fExpertDownAt[aLayer][0]);
  // the weighted sum in id order into aOut
  cp.K := k;
  cp.N := h;
  fVk.BatchDispatch(fCombine, [aCtx.fDevKDown, aCtx.fDevKW, aOut], @cp,
    (h + 127) div 128);
end;

procedure TQwen3Vulkan.CheckDeviceRoute(aCtx: TQwen3VkContext; aLayer: PtrInt);
var
  k, ne, j, t, id: PtrInt;
  v: single;
  d: double;
  same: boolean;
begin
  k := fModel.Config.ExpertsUsed;
  ne := fModel.Config.Experts;
  fVk.BatchCopy(aCtx.fDevRoute, 0, aCtx.fRouteOut, 0, Int64(ne) * 4);
  fVk.BatchCopy(aCtx.fDevKIds, 0, aCtx.fKOut, 0, Int64(k) * 4);
  fVk.BatchCopy(aCtx.fDevKW, 0, aCtx.fKOut, Int64(k) * 4, Int64(k) * 4);
  fVk.BatchSubmit;
  MoveFast(aCtx.fRouteOut.Mapped^, pointer(aCtx.fRoute)^, ne * SizeOf(single));
  MoveFast(aCtx.fKOut.Mapped^, pointer(aCtx.fKIds)^, k * SizeOf(integer));
  MoveFast(PAnsiChar(aCtx.fKOut.Mapped)[k * 4], pointer(aCtx.fKW)^, k * SizeOf(single));
  fVk.BatchBegin;
  fModel.Route(pointer(aCtx.fRoute), pointer(aCtx.fChosen), pointer(aCtx.fChosenW),
    fModel.Layers[aLayer].ExpertScale);
  // the host's choice by id, as the shader writes it
  for j := 1 to k - 1 do
  begin
    id := aCtx.fChosen[j];
    v := aCtx.fChosenW[j];
    t := j;
    while (t > 0) and (aCtx.fChosen[t - 1] > id) do
    begin
      aCtx.fChosen[t] := aCtx.fChosen[t - 1];
      aCtx.fChosenW[t] := aCtx.fChosenW[t - 1];
      dec(t);
    end;
    aCtx.fChosen[t] := id;
    aCtx.fChosenW[t] := v;
  end;
  inc(fRouteChecks);
  same := true;
  for j := 0 to k - 1 do
    if aCtx.fChosen[j] <> aCtx.fKIds[j] then
      same := false;
  if not same then
  begin
    inc(fRouteMismatches);
    exit;
  end;
  for j := 0 to k - 1 do
  begin
    d := Abs(aCtx.fChosenW[j] - aCtx.fKW[j]);
    if not (d <= 1) then
      d := 1e30; // a NaN or an infinity of the device: never within a tolerance
    if d > fRouteMaxDiff then
      fRouteMaxDiff := d;
  end;
end;

procedure TQwen3Vulkan.RecordDeltaNet(aCtx: TQwen3VkContext; aLayer, aRows: PtrInt);
var
  c: TQwen3Config;
  ly: ^TQwen3Layer;
  h, cd, vd: PtrInt;
  conv: TDnConvPush;
  prep: TDnPrepPush;
  rule: TDeltaRulePush;
  norm: TNormPush;
begin
  c := fModel.Config;
  ly := @fModel.Layers[aLayer];
  h := c.Hidden;
  cd := fModel.LinChannels;
  vd := c.LinValueHeads * c.LinValueDim;
  // the four projections of the normed rows side by side (a product split
  // over its inputs brings two barriers)
  fBackend.RecordLinear(aCtx.fDevH, aRows, h, ly^.LinQkv, cd, aCtx.fDevQkv, false);
  fBackend.RecordLinear(aCtx.fDevH, aRows, h, ly^.LinZ, vd, aCtx.fDevZ, false);
  fBackend.RecordLinear(aCtx.fDevH, aRows, h, ly^.LinB, c.LinValueHeads,
    aCtx.fDevBeta, false);
  fBackend.RecordLinear(aCtx.fDevH, aRows, h, ly^.LinA, c.LinValueHeads,
    aCtx.fDevDecay);
  conv.Rows := aRows;
  conv.Channels := cd;
  conv.Kw := c.LinConv;
  fVk.BatchDispatch(fDnConv, [aCtx.fDevQkv, Vector(ly^.LinConvW, cd * c.LinConv),
    aCtx.fDevConv[aLayer]], @conv, (cd + 127) div 128);
  prep.KeyHeads := c.LinKeyHeads;
  prep.ValueHeads := c.LinValueHeads;
  prep.KeyDim := c.LinKeyDim;
  prep.ValueDim := c.LinValueDim;
  prep.Channels := cd;
  fVk.BatchDispatch(fDnPrep, [aCtx.fDevQkv, aCtx.fDevBeta, aCtx.fDevDecay, aCtx.fDevZ,
    Vector(ly^.LinDtBias, c.LinValueHeads), Vector(ly^.LinNegA, c.LinValueHeads)],
    @prep, 2 * c.LinKeyHeads + c.LinValueHeads, aRows);
  rule.Rows := aRows;
  rule.Stride := cd;
  rule.KeyHeads := c.LinKeyHeads;
  rule.ValueHeads := c.LinValueHeads;
  rule.KeyDim := c.LinKeyDim;
  rule.ValueDim := c.LinValueDim;
  rule.Group := fModel.LinGroup;
  fVk.BatchDispatch(fDeltaRule, [aCtx.fDevQkv, aCtx.fDevBeta, aCtx.fDevDecay,
    aCtx.fDevState[aLayer], aCtx.fDevCore], @rule, c.LinValueHeads,
    (c.LinValueDim + 3) div 4);
  // RMSNorm per value head times silu(z), the output projection
  norm.Rows := aRows * c.LinValueHeads;
  norm.Cols := c.LinValueDim;
  norm.Eps := c.RmsEps;
  fVk.BatchDispatch(fGatedNorm, [aCtx.fDevCore, Vector(ly^.LinNorm, c.LinValueDim),
    aCtx.fDevZ, aCtx.fDevCore], @norm, aRows * c.LinValueHeads);
  fBackend.RecordLinear(aCtx.fDevCore, aRows, vd, ly^.LinOut, h, aCtx.fDevTmp);
end;

procedure TQwen3Vulkan.Plan(aCtx: TQwen3VkContext; aGroup, aHeadDim, aWindow, aRows,
  aPast: PtrInt; out aPlan: TVkAttentionPlan);
var
  queries, blocks, most, group, visible: PtrInt;
  span: Int64;
  f16: boolean;
begin
  f16 := aCtx.fKvF16;
  group := aGroup;
  // the shaders of the cache format of aCtx (set by Prepare); a head of more
  // than 256 values (Gemma 4): attention.comp in blocks of 4 queries
  if aHeadDim > 256 then
  begin
    aPlan.Att := fAttention512;
    if f16 then
      aPlan.Att := fAttention512_16;
    queries := ATTENTION_QUERIES_512;
  end
  else
  begin
    aPlan.Att := fAttention;
    if f16 then
      aPlan.Att := fAttention16;
    queries := ATTENTION_QUERIES;
    // flashcm.comp (a cache of half floats) or flash.comp for FLASH_ROWS
    // rows or more
    if f16 and fUseFlashCm and (fFlashCm16 <> nil) and (aRows >= FLASH_ROWS) and
       (aHeadDim and 15 = 0) then
    begin
      aPlan.Att := fFlashCm16;
      queries := FLASH_CM_QUERIES;
    end
    else if fUseFlash and (fFlash <> nil) and (aRows >= FLASH_ROWS) then
    begin
      aPlan.Att := fFlash;
      if f16 then
        aPlan.Att := fFlash16;
      queries := FLASH_QUERIES;
    end;
  end;
  // the attention work groups: hb heads of one KV head (hb divides the
  // group) times rb rows, the keys of a row cut into splits ranges unless
  // there are enough work groups without
  aPlan.Hb := group;
  while (aPlan.Hb > queries) or (group mod aPlan.Hb <> 0) do
    dec(aPlan.Hb);
  aPlan.Rb := queries div aPlan.Hb;
  blocks := (aRows + aPlan.Rb - 1) div aPlan.Rb;
  // the keys the last row sees: more ranges than that would stay empty
  visible := aPast + aRows;
  if (aWindow > 0) and (visible > aWindow) then
    visible := aWindow;
  aPlan.Splits := 1;
  if aPlan.Att = fFlashCm16 then
  begin
    if fFlashCmSplitKeys > 0 then
      aPlan.Splits := (visible + fFlashCmSplitKeys - 1) div fFlashCmSplitKeys;
    most := fFlashCmSplitGroups div ((fModel.Config.Heads div aPlan.Hb) * blocks);
  end
  else
  begin
    if fSplitKeys > 0 then
      aPlan.Splits := (visible + fSplitKeys - 1) div fSplitKeys;
    most := fSplitGroups div ((fModel.Config.Heads div aPlan.Hb) * blocks);
  end;
  if aPlan.Splits > most then
    aPlan.Splits := most;
  if fUseDecode and (aRows = 1) and (visible >= fDecodeKeys) then
    if fDecode2 <> nil then
    begin
      // NVIDIA: the FAST build for a GQA group of up to 2 (more queries per
      // subgroup lost against attention.comp on CUDA), ranges of
      // DECODE2_KEYS keys up to SplitGroups work groups (B22 2e)
      if group <= DECODE2_QUERIES then
      begin
        aPlan.Att := fDecode2;
        if f16 then
          aPlan.Att := fDecode2_16;
        if fSplitKeys > 0 then // else one range, as attention.comp
        begin
          aPlan.Splits := (visible + DECODE2_KEYS - 1) div DECODE2_KEYS;
          most := fSplitGroups div (fModel.Config.Heads div aPlan.Hb);
          if aPlan.Splits > most then
            aPlan.Splits := most;
        end;
      end;
    end
    else if fDecode <> nil then
    begin
      // Apple: attndec.comp in DECODE_GROUPS work groups
      aPlan.Att := fDecode;
      if f16 then
        aPlan.Att := fDecode16;
      if fSplitKeys > 0 then // else one range, as attention.comp
        aPlan.Splits := fDecodeGroups div (fModel.Config.Heads div aPlan.Hb);
    end;
  if aPlan.Splits > visible then
    aPlan.Splits := visible;
  if aPlan.Splits > MAX_SPLITS then // the least maxComputeWorkGroupCount[2]
    aPlan.Splits := MAX_SPLITS;
  // the parts of all ranges within one binding: SplitKeys, SplitGroups and
  // the FlashCm ones may ask for more (and their size in floats then stays
  // a PtrInt on 32-bit too - Codex review)
  span := Int64(aRows) * fModel.Config.Heads * (aHeadDim + 2) * 4;
  if Int64(aPlan.Splits) * span > fVk.MaxStorageRange then
    aPlan.Splits := fVk.MaxStorageRange div span;
  if aPlan.Splits < 1 then
    aPlan.Splits := 1;
  // a layer with a sliding window: one token row per work group, so all its
  // queries share one key range - the others' rows would sum values outside
  // their window with a weight of 0, and 0 times a NaN or infinite value is
  // NaN (attention.comp, not flash.comp: a block of one row)
  aPlan.WAtt := aPlan.Att;
  aPlan.WSplits := aPlan.Splits;
  aPlan.WHb := aPlan.Hb;
  if aRows > 1 then
  begin
    queries := ATTENTION_QUERIES;
    if aHeadDim > 256 then
    begin
      aPlan.WAtt := fAttention512;
      if f16 then
        aPlan.WAtt := fAttention512_16;
      queries := ATTENTION_QUERIES_512;
    end
    else
    begin
      aPlan.WAtt := fAttention;
      if f16 then
        aPlan.WAtt := fAttention16;
    end;
    // the head block of attention.comp (hb may be sized for flash.comp)
    aPlan.WHb := group;
    while (aPlan.WHb > queries) or (group mod aPlan.WHb <> 0) do
      dec(aPlan.WHb);
    aPlan.WSplits := 1;
    if fSplitKeys > 0 then
      aPlan.WSplits := (visible + fSplitKeys - 1) div fSplitKeys;
    most := fSplitGroups div ((fModel.Config.Heads div aPlan.WHb) * aRows);
    if aPlan.WSplits > most then
      aPlan.WSplits := most;
    if aPlan.WSplits > visible then
      aPlan.WSplits := visible;
    if aPlan.WSplits > MAX_SPLITS then
      aPlan.WSplits := MAX_SPLITS;
    if Int64(aPlan.WSplits) * span > fVk.MaxStorageRange then
      aPlan.WSplits := fVk.MaxStorageRange div span;
    if aPlan.WSplits < 1 then
      aPlan.WSplits := 1;
  end;
end;

procedure TQwen3Vulkan.RecordGlu(aGate, aUp: TInferVkBuffer; aCount: PtrInt);
var
  push: TGluPush;
begin
  if fModel.Config.Activation = daGeluTanh then
  begin
    push.N := aCount;
    push.Off := 0;
    fVk.BatchDispatch(fGeGlu, [aGate, aUp], @push, (aCount + 127) div 128);
  end
  else
    RecordSwiGlu(aGate, aUp, aCount);
end;

procedure TQwen3Vulkan.RecordDense(aCtx: TQwen3VkContext; aLayer, aRows: PtrInt;
  aFold: boolean);
var
  ly: ^TQwen3Layer;
  h, f: PtrInt;
  hx: TInferVkBuffer;
  push: TSwiGluPush;
  side: Int64;
begin
  ly := @fModel.Layers[aLayer];
  h := fModel.Config.Hidden;
  f := fModel.FfnWidth(aLayer); // Gemma 4 E2B: twice as wide in some layers
  // gate and up side by side (a product split over its inputs brings two
  // barriers), the activation, down
  side := SideGroups(ly^.Up.DType, h, aRows, f,
    SideGroups(ly^.Gate.DType, h, aRows, f, 0)); // as Q, K and V
  if side < 0 then
    side := 0;
  fBackend.CmSideGroups := side;
  try
    fBackend.RecordLinear(aCtx.fDevH, aRows, h, ly^.Gate, f, aCtx.fDevGate, false);
    fBackend.RecordLinear(aCtx.fDevH, aRows, h, ly^.Up, f, aCtx.fDevUp);
  finally
    fBackend.CmSideGroups := 0;
  end;
  // SwiGLU in half floats too where down takes them (two values per
  // invocation)
  hx := nil;
  if fModel.Config.Activation <> daGeluTanh then
    hx := HalfOut(aCtx.fDevGate, aRows, f, ly^.Down.DType);
  if hx <> nil then
  begin
    push.N := aRows * f;
    push.Alpha := fModel.Config.SwiGluAlpha;
    push.Limit := fModel.Config.SwiGluLimit;
    fVk.BatchDispatch(fSwiGluXh, [aCtx.fDevGate, aCtx.fDevUp, hx], @push,
      (aRows * f div 2 + 127) div 128);
    fBackend.HalfInputWritten(aCtx.fDevGate, aRows, f);
  end
  else
    RecordGlu(aCtx.fDevGate, aCtx.fDevUp, aRows * f);
  if aFold then
    fDenseOut := fBackend.RecordLinearParts(aCtx.fDevGate, aRows, f, ly^.Down, h,
      aCtx.fDevTmp, fDenseSplits)
  else
  begin
    fBackend.RecordLinear(aCtx.fDevGate, aRows, f, ly^.Down, h, aCtx.fDevTmp);
    fDenseOut := aCtx.fDevTmp;
    fDenseSplits := 1;
  end;
end;

function TQwen3Vulkan.SideGroups(aType: TInferDType; aIn, aRows, aOut: PtrInt;
  aSide: Int64): Int64;
var
  g: Int64;
begin
  result := -1;
  if aSide < 0 then
    exit;
  g := fBackend.CmGroups(aType, aIn, aRows, aOut);
  if g > 0 then
    result := aSide + g;
end;

function TQwen3Vulkan.HalfOut(aX: TInferVkBuffer; aRows, aIn: PtrInt;
  aType: TInferDType): TInferVkBuffer;
begin
  result := nil;
  // fAddNormXh: the three -DXHALF builds are made together, with CoopMat
  if fFuseHalf and (fAddNormXh <> nil) then
    result := fBackend.HalfInputOf(aX, aRows, aIn, aType);
end;

procedure TQwen3Vulkan.RecordAddNorm(aX, aT, aWeight, aY: TInferVkBuffer;
  aRows, aCols: PtrInt; aFuse: boolean; aNextType: TInferDType; aSplits: integer);
var
  push: TAddNormPush;
  hx: TInferVkBuffer;
begin
  push.Rows := aRows;
  push.Cols := aCols;
  push.Eps := fModel.Config.RmsEps;
  push.Splits := aSplits;
  hx := nil;
  // the -DXHALF build packs column pairs: HalfInputOf gives a buffer only
  // for aCols a multiple of GEMM_CM_K, so never for an odd count
  if aFuse then
    hx := HalfOut(aY, aRows, aCols, aNextType);
  if hx <> nil then
  begin
    fVk.BatchDispatch(fAddNormXh, [aX, aT, aWeight, aY, hx], @push, aRows);
    fBackend.HalfInputWritten(aY, aRows, aCols);
  end
  else
    fVk.BatchDispatch(fAddNorm, [aX, aT, aWeight, aY], @push, aRows);
end;

procedure TQwen3Vulkan.RecordPerLayerInputs(aCtx: TQwen3VkContext; aRows: PtrInt);
var
  c: TQwen3Config;
  push: TPleInputsPush;
begin
  c := fModel.Config;
  // the projection of every layer at once ([rows, Layers * P]), then per layer
  // and row: times Hidden^-0.5, normed over P, plus the table rows, times
  // 1 / sqrt(2) - as TDecoderModel.PerLayerInputs
  fBackend.RecordLinear(aCtx.fDevX, aRows, c.Hidden, fModel.PerLayerProjection,
    c.Layers * c.PerLayerInput, aCtx.fDevPleProj);
  push.Rows := aRows;
  push.Layers := c.Layers;
  push.P := c.PerLayerInput;
  push.Eps := c.RmsEps;
  push.PScale := 1 / Sqrt(c.Hidden);
  push.IScale := Sqrt(0.5);
  fVk.BatchDispatch(fPleInputs, [aCtx.fDevPleProj,
    Vector(fModel.PerLayerNorm, c.PerLayerInput), aCtx.fDevPle], @push, c.Layers,
    aRows);
end;

procedure TQwen3Vulkan.RecordPerLayer(aCtx: TQwen3VkContext; aLayer, aRows, aStride,
  aFirst: PtrInt);
var
  ly: ^TQwen3Layer;
  h, p: PtrInt;
  push: TGluPush;
begin
  ly := @fModel.Layers[aLayer];
  h := fModel.Config.Hidden;
  p := fModel.Config.PerLayerInput;
  // gelu(gate x) * the inputs of this layer (from their offset in fDevPle:
  // a binding offset would have to be aligned), projected back, normed, added
  fBackend.RecordLinear(aCtx.fDevX, aRows, h, ly^.PleGate, p, aCtx.fDevPleH);
  push.N := aRows * p;
  push.Off := (aLayer * aStride + aFirst) * p;
  fVk.BatchDispatch(fGeGlu, [aCtx.fDevPleH, aCtx.fDevPle], @push,
    (aRows * p + 127) div 128);
  fBackend.RecordLinear(aCtx.fDevPleH, aRows, p, ly^.PleProj, h, aCtx.fDevTmp);
  RecordNorm(aCtx.fDevTmp, aRows, h, ly^.PleNorm, aCtx.fDevTmp);
  RecordElementwise(fAdd, [aCtx.fDevX, aCtx.fDevTmp, aCtx.fDevX], aRows * h);
end;

type
  /// scale.comp
  TScalePush = record
    N: cardinal;
    S: single;
  end;

procedure TQwen3Vulkan.Chunk(aCtx: TQwen3VkContext; aIds: PIntegerArray;
  aEmbeds: PSingleArray; aCount: PtrInt; aLogits: PSingleArray; aAllLogits: boolean;
  aNormed: PSingleArray; aHead: PtrInt);
var
  c: TQwen3Config;
  n, h, qw, kvw, hd, half, past, l, outRows, most, last, w, src, groups, tail, m,
    at, tailIn, nsplits: PtrInt;
  pl: TVkAttentionPlan;
  layerAtt: TInferVkPipeline;
  qn, kn, vb, cs: TInferVkBuffer;
  ly: ^TQwen3Layer;
  p: PSingleArray;
  qk: TQkRopePush;
  att: TAttentionPush;
  merge: TMergePush;
  hx: TInferVkBuffer;
  split: TSplitGatePush;
  sc: TScalePush;
  sinks: TInferVkBuffer;
  part: TInferVkBuffer;
  side: Int64; // the work groups of Q, K and V together (CmSideGroups)
  device, share, parts, foldDown, nextNorm: boolean;
  t: TInferVkBuffer; // the block output for addnorm.comp, as ts partial sums
  ts: integer;
begin
  c := fModel.Config;
  n := aCount;
  h := c.Hidden;
  half := c.RopeDims shr 1; // the rotary factors of a row (of the first set)
  past := aCtx.fLength;
  outRows := 0;
  if aLogits <> nil then
    if aAllLogits then
      outRows := n
    else
      outRows := 1;
  Prepare(aCtx, past + n, n, outRows, aNormed <> nil);
  // the shared tail computed for the last row alone, unless every row's
  // logits are asked for or a RouteTape follows every row (as
  // TDecoderModel.ForwardPart; a device gives no states)
  tail := c.Layers;
  if (n > 1) and not aAllLogits and (fModel.RouteTape = nil) then
    tail := fModel.SharedTail;
  // the key ranges of all rows of the widest layer (Gemma 4: the layers
  // group their heads differently) - per layer its own rows: the one row of
  // the shared tail may have many ranges, which times the rows of the chunk
  // could pass the binding limit (Codex review)
  // - in floats, each layer with its own head width (the parts of a range
  // are HeadDim + 2 wide): the most ranges times the widest head together
  // could pass the binding limit where no layer does (Codex review); the
  // tail of a chunk without output never runs
  most := 0;
  parts := false;
  for l := 0 to c.Layers - 1 do
    if (c.Spec[l].Mixer = dmAttention) and
       ((l < tail) or (outRows > 0) or (aNormed <> nil)) then
    begin
      // a layer of the shared tail: one row at past + n - 1
      if l >= tail then
      begin
        Plan(aCtx, c.Heads div c.Spec[l].KvHeads, c.Spec[l].HeadDim,
          c.Spec[l].Window, 1, past + n - 1, pl);
        m := 1;
      end
      else
      begin
        Plan(aCtx, c.Heads div c.Spec[l].KvHeads, c.Spec[l].HeadDim,
          c.Spec[l].Window, n, past, pl);
        m := n;
      end;
      // the plan the dispatch below takes: the windowed one for a sliding
      // layer (the other one is never run there - Codex review)
      if c.Spec[l].Window > 0 then
        nsplits := pl.WSplits
      else
        nsplits := pl.Splits;
      if nsplits > 1 then
      begin
        parts := true;
        // the rounded ranges of one row within the binding too: Plan keeps
        // nsplits there, PartRanges may round past it (Codex review)
        w := PartRanges(nsplits, m);
        if Int64(c.Heads) * m * w * (c.Spec[l].HeadDim + 2) * 4 > fVk.MaxStorageRange then
          w := nsplits;
        most := MaxPtrInt(most, m * w * (c.Spec[l].HeadDim + 2));
      end;
    end;
  if parts then
  begin
    NeedDevice(fVk, aCtx.fPart, Int64(c.Heads) * most * 4);
    part := aCtx.fPart;
  end
  else
    part := aCtx.fDevAttn; // bound, but not accessed by attention.comp
  // the inputs, written into the host-visible buffer before the batch: the
  // embeddings, then the rotary factors (cos, then sin) of the first set and
  // of the second (Gemma 4)
  p := aCtx.fIn.Mapped;
  if aIds <> nil then
    fModel.Embed(aIds, n, p)
  else
    MoveFast(aEmbeds^[0], p^[0], n * h * SizeOf(single));
  fModel.Rotary(past, n, @p^[n * h], @p^[n * h + n * half]);
  if fHalf2 > 0 then
    fModel.Rotary2(past, n, @p^[n * h + 2 * n * half],
      @p^[n * h + 2 * n * half + n * fHalf2]);
  // Gemma 4 E2B / E4B: the table rows of the per-layer inputs, layer by layer
  // (the ids are there: ForwardRows refuses rows without, and has checked
  // the rows)
  w := c.Layers * c.PerLayerInput;
  if w > 0 then
    fModel.PerLayerTokens(aIds, n, pointer(aCtx.fPleRow),
      @p^[n * h + 2 * n * (half + fHalf2)]);
  // the shared tail: the rotary factors of its row at past + n - 1 behind the
  // rest (copied into place when the tail starts)
  tailIn := n * h + 2 * n * (half + fHalf2) + n * w;
  if tail < c.Layers then
  begin
    fModel.Rotary(past + n - 1, 1, @p^[tailIn], @p^[tailIn + half]);
    if fHalf2 > 0 then
      fModel.Rotary2(past + n - 1, 1, @p^[tailIn + 2 * half],
        @p^[tailIn + 2 * half + fHalf2]);
  end;
  // a single token with experts chosen on the device: no submit in between,
  // unless a RouteTape needs the host's choice (TDecoderModel.Route)
  device := (n = 1) and fRouteOnDevice and fDeviceRoutable and
    (fModel.RouteTape = nil);
  // the states move on from here: undone until the batch went through
  aCtx.fStateOk := false;
  fVk.BatchBegin;
  try
    fVk.BatchCopy(aCtx.fIn, 0, aCtx.fDevX, 0, Int64(n) * h * 4);
    fVk.BatchCopy(aCtx.fIn, Int64(n) * h * 4, aCtx.fDevCos, 0, Int64(n) * half * 2 * 4);
    if fHalf2 > 0 then
      fVk.BatchCopy(aCtx.fIn, (Int64(n) * h + Int64(n) * half * 2) * 4, aCtx.fDevCos2, 0,
        Int64(n) * fHalf2 * 2 * 4);
    if w > 0 then
      fVk.BatchCopy(aCtx.fIn, (Int64(n) * h + Int64(n) * (half + fHalf2) * 2) * 4,
        aCtx.fDevPle, 0, Int64(n) * w * 4);
    // a new sequence: the states of the DeltaNet layers start at 0
    if fRecurrent and (past = 0) then
      for l := 0 to c.Layers - 1 do
        if aCtx.fDevState[l] <> nil then
        begin
          NeedRoom(2);
          RecordElementwise(fFill0, [aCtx.fDevConv[l]], aCtx.fDevConv[l].Size div 4);
          RecordElementwise(fFill0, [aCtx.fDevState[l]], aCtx.fDevState[l].Size div 4);
        end;
    qk.Rows := n;
    qk.Heads := c.Heads;
    qk.Past := past;
    qk.Eps := c.RmsEps;
    qk.VNorm := ord(c.ValueNorm);
    split.N := n * c.Heads;
    att.Rows := n;
    att.Heads := c.Heads;
    att.Past := past;
    att.Scale := c.AttentionScale; // 0: 1 / sqrt(headDim) in the shader
    merge.Rows := n;
    merge.Heads := c.Heads;
    m := n;
    at := past;
    aCtx.fTailRows := 0;
    // the input norm of layer 0; every later one comes with the residual of
    // the layer before (addnorm) - the zeroing may have filled the batch; the
    // projection of the per-layer inputs may take three dispatches (its
    // input to half floats, split-K)
    NeedRoom(5);
    // the per-layer inputs of every layer, from the embeddings
    if w > 0 then
      RecordPerLayerInputs(aCtx, n);
    RecordNorm(aCtx.fDevX, n, h, fModel.Layers[0].InputNorm, aCtx.fDevH);
    for l := 0 to c.Layers - 1 do
    begin
      NeedRoom(LAYER_ROOM);
      // the shared tail (Gemma 4 E2B / E4B): its layers store no keys or
      // values, so only the row of the output goes on - none in a chunk for
      // the cache alone; the last row of the state and of the input norm of
      // this layer to row 0, the rotary factors of its position to the start
      // of the sets (a binding offset would have to be aligned; the barriers
      // of the batch order them after every read of the rows before)
      if l = tail then
      begin
        if (outRows = 0) and (aNormed = nil) then
          break;
        fVk.BatchCopy(aCtx.fDevX, Int64(n - 1) * h * 4, aCtx.fDevX, 0, Int64(h) * 4);
        fVk.BatchCopy(aCtx.fDevH, Int64(n - 1) * h * 4, aCtx.fDevH, 0, Int64(h) * 4);
        if half > 0 then
          fVk.BatchCopy(aCtx.fIn, Int64(tailIn) * 4, aCtx.fDevCos, 0,
            Int64(half) * 2 * 4);
        if fHalf2 > 0 then
          fVk.BatchCopy(aCtx.fIn, (Int64(tailIn) + 2 * half) * 4, aCtx.fDevCos2, 0,
            Int64(fHalf2) * 2 * 4);
        m := 1;
        at := past + n - 1;
        qk.Rows := 1;
        qk.Past := at;
        split.N := c.Heads;
        att.Rows := 1;
        att.Past := at;
        merge.Rows := 1;
      end;
      if l >= fModel.SharedTail then
        aCtx.fTailRows := m;
      ly := @fModel.Layers[l];
      t := aCtx.fDevTmp;
      ts := 1;
      if c.Spec[l].Mixer = dmDeltaNet then
        RecordDeltaNet(aCtx, l, m)
      else
      begin
        // the shape of the heads of this layer (Gemma 4: per layer)
        hd := c.Spec[l].HeadDim;
        qw := c.Heads * hd;
        kvw := c.Spec[l].KvHeads * hd;
        qk.KvHeads := c.Spec[l].KvHeads;
        qk.HeadDim := hd;
        split.D := hd;
        att.HeadDim := hd;
        att.KvHeads := c.Spec[l].KvHeads;
        merge.HeadDim := hd;
        Plan(aCtx, c.Heads div c.Spec[l].KvHeads, hd, c.Spec[l].Window, m, at, pl);
        // Gemma 4 E2B / E4B: a layer sharing the cache of an earlier one has
        // its queries only, and attends to the keys and values of that layer
        share := c.Spec[l].KvShare > 0;
        src := fModel.KvLayer(l);
        // attention block: the three projections side by side (no barrier
        // between them: they only read fDevH - but a product split over its
        // inputs brings two), then per head the norms, rotary
        // positions and the store of k and v into the cache
        // (a shared layer: no K and V after it, the barrier comes with Q)
        // split-K counts their work groups together (CmSideGroups): filling
        // the GPU side by side, they need no input ranges
        side := SideGroups(ly^.Q.DType, h, m, qw * (1 + ord(c.Spec[l].OutputGate)), 0);
        if not share then
        begin
          side := SideGroups(ly^.K.DType, h, m, kvw, side);
          if not c.Spec[l].KIsV then
            side := SideGroups(ly^.V.DType, h, m, kvw, side);
        end;
        if side < 0 then
          side := 0; // a product of the group runs elsewhere: none counts
        fBackend.CmSideGroups := side;
        try
          if c.Spec[l].OutputGate then
            // per head the query, then its gate - apart after the projections
            fBackend.RecordLinear(aCtx.fDevH, m, h, ly^.Q, 2 * qw, aCtx.fDevQg, share)
          else
            fBackend.RecordLinear(aCtx.fDevH, m, h, ly^.Q, qw, aCtx.fDevQ, share, nil,
              ly^.QBias);
          // K=V (Gemma 4): the raw keys are the values, read before qkrope.comp
          // norms the keys (it only reads k); a shared layer: bound, not read
          if share then
            vb := aCtx.fDevV
          else if c.Spec[l].KIsV then
          begin
            fBackend.RecordLinear(aCtx.fDevH, m, h, ly^.K, kvw, aCtx.fDevK, true, nil,
              ly^.KBias);
            vb := aCtx.fDevK;
          end
          else
          begin
            fBackend.RecordLinear(aCtx.fDevH, m, h, ly^.K, kvw, aCtx.fDevK, false, nil,
              ly^.KBias);
            fBackend.RecordLinear(aCtx.fDevH, m, h, ly^.V, kvw, aCtx.fDevV, true, nil,
              ly^.VBias);
            vb := aCtx.fDevV;
          end;
        finally
          fBackend.CmSideGroups := 0;
        end;
        if c.Spec[l].OutputGate then
          fVk.BatchDispatch(fSplitGate, [aCtx.fDevQg, aCtx.fDevQ, aCtx.fDevGateQ], @split,
            (m * qw + 127) div 128);
        // without head norms (Qwen2) the shader reads no qn or kn: bound to
        // the rotary factors, any buffer would do
        qk.Norm := ord(ly^.QNorm <> nil);
        qk.Rope := ord(not c.Spec[l].NoRope);
        // the rotary set: the first (maybe a share of the head), or the second
        // over the whole head (its factors 0 beyond the rotated share); a
        // layer without rotary positions may have a head of its own width:
        // rot never beyond it
        cs := aCtx.fDevCos;
        qk.Rot := c.RopeDims; // the whole head unless a share of it rotates
        if c.Spec[l].Rope2 or c.Spec[l].NoRope then
        begin
          if c.Spec[l].Rope2 then
            cs := aCtx.fDevCos2;
          qk.Rot := 0;
        end;
        att.Window := c.Spec[l].Window;
        layerAtt := pl.Att;
        att.Splits := pl.Splits;
        att.HeadBlock := pl.Hb;
        att.RowBlock := pl.Rb;
        merge.Splits := pl.Splits;
        if c.Spec[l].Window > 0 then
        begin
          layerAtt := pl.WAtt;
          att.Splits := pl.WSplits;
          att.HeadBlock := pl.WHb;
          att.RowBlock := 1;
          merge.Splits := pl.WSplits;
        end;
        // the same plans sized fPart above: never more ranges than it holds -
        // cannot fire as the code is, kept as an assertion (a device overrun,
        // or with one range fDevAttn bound as the parts)
        if (att.Splits > 1) and
           (not parts or (m * PtrInt(att.Splits) * (hd + 2) > most)) then
          EInferError.RaiseUtf8('%.Chunk: % key ranges of % rows in layer % - % ' +
            'floats sized', [self, att.Splits, m, l, most]);
        if (layerAtt = fDecode) or (layerAtt = fDecode16) or (layerAtt = fDecode2) or
           (layerAtt = fDecode2_16) then
          inc(fDecodeRuns)
        else if layerAtt = fFlashCm16 then
        begin
          inc(fFlashCmRuns);
          if att.Splits > 1 then
            inc(fFlashCmSplitRuns);
        end;
        qn := cs;
        kn := cs;
        if ly^.QNorm <> nil then
          qn := Vector(ly^.QNorm, hd);
        if ly^.KNorm <> nil then // none in a shared layer
          kn := Vector(ly^.KNorm, hd);
        // the work groups of the KV heads store into the cache: none in a
        // shared layer (a group works on its head alone)
        groups := c.Heads + c.Spec[l].KvHeads;
        if share then
          groups := c.Heads;
        if aCtx.fKvF16 then
          fVk.BatchDispatch(fQkRope16, [aCtx.fDevQ, aCtx.fDevK, vb, qn, kn, cs,
            aCtx.fDevKeys[src], aCtx.fDevValues[src]], @qk, groups, m)
        else
          fVk.BatchDispatch(fQkRope, [aCtx.fDevQ, aCtx.fDevK, vb, qn, kn, cs,
            aCtx.fDevKeys[src], aCtx.fDevValues[src]], @qk, groups, m);
        // the attention sinks of gpt-oss; without, any buffer is bound
        att.HasSinks := ord(ly^.Sinks <> nil);
        merge.HasSinks := att.HasSinks;
        if ly^.Sinks <> nil then
          sinks := Vector(ly^.Sinks, c.Heads)
        else
          sinks := aCtx.fDevCos;
        fVk.BatchDispatch(layerAtt, [aCtx.fDevQ, aCtx.fDevKeys[src],
          aCtx.fDevValues[src], aCtx.fDevAttn, part, sinks], @att, c.Heads div PtrInt(att.HeadBlock),
          (m + PtrInt(att.RowBlock) - 1) div PtrInt(att.RowBlock), att.Splits);
        if att.Splits > 1 then
        begin
          // the merge in half floats too where the O projection takes them
          // (two values of a head per pair: an even head width)
          hx := nil;
          if not c.Spec[l].OutputGate and (hd and 1 = 0) then
            hx := HalfOut(aCtx.fDevAttn, m, qw, ly^.O.DType);
          if hx <> nil then
          begin
            fVk.BatchDispatch(fMergeXh, [part, aCtx.fDevAttn, sinks, hx], @merge,
              c.Heads, m);
            fBackend.HalfInputWritten(aCtx.fDevAttn, m, qw);
          end
          else
            fVk.BatchDispatch(fMerge, [part, aCtx.fDevAttn, sinks], @merge, c.Heads, m);
        end;
        if c.Spec[l].OutputGate then
          RecordElementwise(fGateMul, [aCtx.fDevAttn, aCtx.fDevGateQ], m * qw);
        // its partial sums summed by the addnorm.comp after it (no bias, no
        // norm in between)
        if fFoldSums and (ly^.OBias = nil) and not c.SandwichNorm then
          t := fBackend.RecordLinearParts(aCtx.fDevAttn, m, qw, ly^.O, h,
            aCtx.fDevTmp, ts)
        else
          fBackend.RecordLinear(aCtx.fDevAttn, m, qw, ly^.O, h, aCtx.fDevTmp, true,
            nil, ly^.OBias);
        // Gemma: the attention output normed before the residual
        if c.SandwichNorm then
          RecordNorm(aCtx.fDevTmp, m, h, ly^.AttnNorm, aCtx.fDevTmp);
      end;
      // residual and the feed-forward pre-norm, then the block
      RecordAddNorm(aCtx.fDevX, t, Vector(ly^.PostNorm, h), aCtx.fDevH,
        m, h, c.Spec[l].Ffn = dfDense, ly^.Gate.DType, ts);
      // the residual and the next layer's input norm in one addnorm.comp at
      // the end of the layer (below) - then the down projection's partial
      // sums summed by it where nothing comes in between
      nextNorm := (l < c.Layers - 1) and (ly^.Scalar = nil) and (w = 0);
      foldDown := fFoldSums and nextNorm and (c.Spec[l].Ffn = dfDense) and
        not c.SandwichNorm;
      t := aCtx.fDevTmp;
      ts := 1;
      case c.Spec[l].Ffn of
        dfMoe:
          if device then
            RecordMoeDevice(aCtx, l, aCtx.fDevH, aCtx.fDevTmp)
          else
            RecordMoe(aCtx, l, m, aCtx.fDevH, aCtx.fDevTmp);
        dfDenseMoe:
          begin
            // Gemma 4: the dense block on the pre-FFN norm, its output normed;
            // the router on its own norm of the residual, the experts on
            // theirs, their sum normed; both added
            NeedRoom(DENSEMOE_ROOM);
            RecordDense(aCtx, l, m);
            RecordNorm(aCtx.fDevTmp, m, h, ly^.DenseOutNorm, aCtx.fDevTmp);
            RecordNorm(aCtx.fDevX, m, h, ly^.RouterScale, aCtx.fDevH2);
            RecordNorm(aCtx.fDevX, m, h, ly^.MoeInNorm, aCtx.fDevH);
            if device then
              RecordMoeDevice(aCtx, l, aCtx.fDevH2, aCtx.fDevMoeOut)
            else
              RecordMoe(aCtx, l, m, aCtx.fDevH2, aCtx.fDevMoeOut);
            // the rest of the layer: RecordMoe may leave a batch with 2 sets
            // to spare (Codex review)
            NeedRoom(DENSEMOE_TAIL);
            RecordNorm(aCtx.fDevMoeOut, m, h, ly^.MoeOutNorm, aCtx.fDevMoeOut);
            RecordElementwise(fAdd, [aCtx.fDevTmp, aCtx.fDevMoeOut, aCtx.fDevTmp], m * h);
          end;
      else
        begin
          RecordDense(aCtx, l, m, foldDown);
          t := fDenseOut;
          ts := fDenseSplits;
        end;
      end;
      // the rest of the layer (the experts may have left a batch with 2 sets
      // to spare), with the per-layer input
      if w > 0 then
        NeedRoom(DENSEMOE_TAIL + PLE_ROOM)
      else
        NeedRoom(DENSEMOE_TAIL);
      // Gemma: the feed-forward output normed before the residual - of a
      // dense block with SandwichNorm, of the sum of a dfDenseMoe block always
      // (TDecoderModel.DenseBlock, DenseMoeBlock; MoeBlock has none)
      if (c.SandwichNorm and (c.Spec[l].Ffn = dfDense)) or
         (c.Spec[l].Ffn = dfDenseMoe) then
        RecordNorm(aCtx.fDevTmp, m, h, ly^.FfnNorm, aCtx.fDevTmp);
      // the residual, and the input norm of the next layer - Gemma 4 gates
      // the per-layer input in, then scales the whole state by the layer
      // scalar in between
      if nextNorm then
        RecordAddNorm(aCtx.fDevX, t,
          Vector(fModel.Layers[l + 1].InputNorm, h), aCtx.fDevH, m, h,
          c.Spec[l + 1].Mixer = dmAttention, fModel.Layers[l + 1].Q.DType, ts)
      else
      begin
        RecordElementwise(fAdd, [aCtx.fDevX, aCtx.fDevTmp, aCtx.fDevX], m * h);
        if w > 0 then
          RecordPerLayer(aCtx, l, m, n, n - m);
        if ly^.Scalar <> nil then
        begin
          sc.N := m * h;
          sc.S := ly^.Scalar^[0];
          fVk.BatchDispatch(fScale, [aCtx.fDevX], @sc, (m * h + 127) div 128);
        end;
        if (l < c.Layers - 1) and ((ly^.Scalar <> nil) or (w > 0)) then
          RecordNorm(aCtx.fDevX, m, h, fModel.Layers[l + 1].InputNorm, aCtx.fDevH);
      end;
      // the device starts on the first layer, then gets every fourth while
      // the host records the rest (BatchFlush: at most 7 per batch)
      if (l = 0) or (l and 3 = 3) then
        fVk.BatchFlush;
    end;
    if (outRows > 0) or (aNormed <> nil) then
    begin
      // the norm, then one dispatch per part of the head (the copies take no
      // descriptor set; a head in one part may take three, its input to half
      // floats and split-K - within the margin of 4)
      NeedRoom((c.VocabSize + fHeadPart - 1) div fHeadPart + 4);
      if outRows <= 1 then
      begin
        // the last row only: to the start of the scratch, its norm, the head
        fVk.BatchCopy(aCtx.fDevX, Int64(m - 1) * h * 4, aCtx.fDevTmp, 0, Int64(h) * 4);
        RecordNorm(aCtx.fDevTmp, 1, h, fModel.FinalNorm, aCtx.fDevH);
        last := 0;
      end
      else
      begin
        RecordNorm(aCtx.fDevX, n, h, fModel.FinalNorm, aCtx.fDevH);
        last := n - 1;
      end;
      if outRows > 0 then
      begin
        fBackend.RecordLinear(aCtx.fDevH, outRows, h, fModel.HeadOf(aHead),
          c.VocabSize, aCtx.fLogits, true, aCtx.fHeadTemp);
        fVk.BatchCopy(aCtx.fLogits, 0, aCtx.fOut, 0,
          Int64(outRows) * c.VocabSize * 4);
      end;
      if aNormed <> nil then
        fVk.BatchCopy(aCtx.fDevH, Int64(last) * h * 4, aCtx.fOut,
          Int64(outRows) * c.VocabSize * 4, Int64(h) * 4);
    end;
  except
    fVk.BatchAbort;
    raise;
  end;
  fVk.BatchSubmit;
  // Gemma caps the logits
  if outRows > 0 then
  begin
    MoveFast(aCtx.fOut.Mapped^, aLogits^, outRows * c.VocabSize * SizeOf(single));
    if c.LogitSoftcap > 0 then
      InferSoftcap(aLogits, outRows * c.VocabSize, c.LogitSoftcap);
  end;
  if aNormed <> nil then
    MoveFast(PSingleArray(aCtx.fOut.Mapped)^[outRows * c.VocabSize], aNormed^[0],
      h * SizeOf(single));
  if aIds <> nil then
    MoveFast(aIds^[0], aCtx.fIds[past], n * SizeOf(integer))
  else
    FillCharFast(aCtx.fIds[past], n * SizeOf(integer), $ff); // -1: no id
  aCtx.fLength := past + n;
  aCtx.fStateOk := true;
end;

procedure TQwen3Vulkan.ForwardRows(aCtx: TQwen3Context; aIds: PIntegerArray;
  aEmbeds: PSingleArray; aCount: PtrInt; aLogits: PSingleArray; aAllLogits: boolean;
  aNormed: PSingleArray; aHead: PtrInt);
var
  i, n, done, vocab, h, es: PtrInt;
  last: boolean;
  ids: PIntegerArray;
  embeds, normed: PSingleArray;
  ctx: TQwen3VkContext;
begin
  if (aCtx = nil) or (aCtx.Device <> self) then
    EInferError.RaiseUtf8('%.Forward: no context of this instance', [self]);
  ctx := TQwen3VkContext(aCtx); // only NewContext gives this device
  if aCount <= 0 then
    EInferError.RaiseUtf8('%.Forward: no tokens', [self]);
  if aCount > fModel.Config.MaxPositions - ctx.fLength then
    EInferError.RaiseUtf8('%.Forward: % + % tokens exceed the % positions',
      [self, ctx.fLength, aCount, fModel.Config.MaxPositions]);
  if (aLogits <> nil) and not fModel.HasHead then
    EInferError.RaiseUtf8('%.Forward: no head for logits (the normed state only)',
      [self]);
  if (aHead < 0) or ((aHead > 0) and (aHead >= fModel.HeadCount)) then
    EInferError.RaiseUtf8('%.Forward: no head % (% heads)',
      [self, aHead, fModel.HeadCount]);
  vocab := fModel.Config.VocabSize;
  h := fModel.Config.Hidden;
  if aIds <> nil then
    for i := 0 to aCount - 1 do
      if (aIds^[i] < 0) or (aIds^[i] >= vocab) then
        EInferError.RaiseUtf8('%.Forward: token id % outside the vocabulary',
          [self, aIds^[i]]);
  // the cache of the whole Forward in one binding per layer, before its first
  // chunk changes the context (Prepare checks it per chunk; Codex review) -
  // in the format an empty context takes, or the one it has
  es := 4;
  if (ctx.fLength = 0) or (ctx.fCapacity = 0) then
  begin
    if fKvF16 then
      es := 2;
  end
  else if ctx.fKvF16 then
    es := 2;
  if Int64(ctx.fLength + aCount) * MaxPtrInt(fMaxKvw, 1) * es > fVk.MaxStorageRange then
    EInferError.RaiseUtf8('%: a KV cache of % tokens is too large for this device',
      [self, ctx.fLength + aCount]);
  // Gemma 4 E2B / E4B: the per-layer inputs are looked up by id, and every
  // row of this Forward is checked before its first chunk changes the cache
  if fModel.Config.PerLayerInput > 0 then
  begin
    if aIds = nil then
      EInferError.RaiseUtf8('%.ForwardEmbeds: the per-layer inputs need the ' +
        'token ids', [self]);
    fModel.CheckPerLayerRows(aIds, aCount);
  end;
  // an undone recurrent state refused, a part noted that a fresh pass would
  // not make (as TDecoderModel.Forward)
  ctx.CheckPart(aIds, aCount);
  fBackend.GpuLock;
  try
    // the backend forgot the weights (ClearWeights): up again, before a batch
    if fEpoch <> fBackend.WeightEpoch then
      UploadWeights;
    done := 0;
    while done < aCount do
    begin
      n := ChunkRows(aCount - done, aAllLogits and (aLogits <> nil));
      last := done + n = aCount;
      ids := nil;
      embeds := nil;
      if aIds <> nil then
        ids := @aIds^[done]
      else
        embeds := @aEmbeds^[done * h];
      normed := nil;
      if last then
        normed := aNormed;
      if aAllLogits and (aLogits <> nil) then
        Chunk(ctx, ids, embeds, n, @aLogits^[done * vocab], true, normed, aHead)
      else if last then
        Chunk(ctx, ids, embeds, n, aLogits, false, normed, aHead)
      else
        Chunk(ctx, ids, embeds, n, nil, false, nil, aHead);
      inc(done, n);
    end;
  finally
    fBackend.GpuUnLock;
  end;
end;

procedure TQwen3Vulkan.Forward(aCtx: TQwen3Context; aIds: PIntegerArray;
  aCount: PtrInt; aLogits: PSingleArray; aAllLogits: boolean);
begin
  if (aIds = nil) and (aCount > 0) then
    EInferError.RaiseUtf8('%.Forward: no ids', [self]);
  if not fModel.HasEmbedding then
    EInferError.RaiseUtf8('%.Forward: no token embedding (ForwardEmbeds only)', [self]);
  ForwardRows(aCtx, aIds, nil, aCount, aLogits, aAllLogits, nil, 0);
end;

procedure TQwen3Vulkan.ForwardEmbeds(aCtx: TQwen3Context; aEmbeds: PSingleArray;
  aCount: PtrInt; aLogits: PSingleArray; aAllLogits: boolean; aNormed: PSingleArray;
  aHead: PtrInt);
begin
  if (aEmbeds = nil) and (aCount > 0) then
    EInferError.RaiseUtf8('%.ForwardEmbeds: no rows', [self]);
  ForwardRows(aCtx, nil, aEmbeds, aCount, aLogits, aAllLogits, aNormed, aHead);
end;

function TQwen3Vulkan.Reuse(aCtx: TQwen3Context; aIds: PIntegerArray;
  aCount: PtrInt): PtrInt;
begin
  if (aCtx = nil) or (aCtx.Device <> self) then
    EInferError.RaiseUtf8('%.Reuse: no context of this instance', [self]);
  // the cache keeps every row: the common prefix, or a restore point of the
  // states of a DeltaNet layer before it
  result := 0;
  if aCount > 0 then
    result := aCtx.Usable(aIds, aCount - 1);
  aCtx.Truncate(result);
end;

function TQwen3Vulkan.Greedy(aCtx: TQwen3Context; const aPrompt: array of integer;
  aMaxNew: PtrInt; const aStop: array of integer): TIntegerDynArray;
begin
  if (aCtx = nil) or (aCtx.Device <> self) then
    EInferError.RaiseUtf8('%.Greedy: no context of this instance', [self]);
  // the model hands a context of this device to Forward here
  result := fModel.Greedy(aCtx, aPrompt, aMaxNew, aStop);
end;

end.
