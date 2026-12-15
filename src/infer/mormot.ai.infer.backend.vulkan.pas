/// native inference engine - the Vulkan backend: Linear on the GPU
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - phase 4b of docs/native-inference.md: TInferVulkanBackend is the fast CPU
//   backend whose Linear runs on a Vulkan device for F32 and every GGUF block
//   type the CPU reads (Q8_0, Q4_0, Q5_0, Q5_1, Q4_K, Q6_K, MXFP4); every other operation, every other weight type and every
//   call while the device is busy stay on the CPU
// - weights and biases are uploaded once, on first use, and kept on the
//   device, keyed by their address, type and size: they must neither change
//   nor be freed while the backend lives, unless their owner forgets them
//   first (ForgetWeights for an address range - a TDecoderModel does it for
//   its own in its destructor; a temporary bias would be served stale from
//   its reused address) - ClearWeights forgets them all
// - activations go up and results come down on every call, and each call
//   waits for the device: a correctness step, not yet a speed-up for decoding
//   (that needs the whole forward pass on the device, phase 4d)
// - arithmetic: the weights dequantized in float, as InferRowToF32 does, times
//   F32 activations, summed in another order than the CPU - a tolerance
unit mormot.ai.infer.backend.vulkan;

{
  *****************************************************************************

    - TInferVulkanBackend: TInferCpuFastBackend with Linear on a Vulkan device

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
  mormot.ai.infer.backend.cpu,
  mormot.ai.infer.vulkan;

type
  /// the fast CPU backend with Linear on a Vulkan device
  TInferVulkanBackend = class(TInferCpuFastBackend)
  protected
    fVk: TInferVulkan;
    fLinear, fLinear8, fLinear8Sg, fGemm8: TInferVkPipeline;
    // gemm8.comp on the matrix units (-DCOOPMAT, backlog B31), and
    // splitsum.comp for its split-K form
    fGemmCm, fSplitSum: TInferVkPipeline;
    // the partial sums of split-K: GEMM_CM_PART_BYTES, made on first use and
    // never resized (a recorded batch may still point at it)
    fCmPart: TInferVkBuffer;
    fCmSplitGroups, fCmSplitMinK: integer;
    // CmSideGroups: the work groups of the products recorded side by side
    fCmSideGroups: Int64;
    fCmSplitLinears, fCmSplitFolds: Int64;
    // RecordLinearParts: no splitsum.comp after a split product, its splits
    fCmFold: boolean;
    fCmFoldSplits: integer;
    // gemm8.comp -DCOOPMAT -DXHALF and tohalf.comp (backlog B31 P2): the
    // activations once in half floats into fCmHalf (GEMM_CM_HALF_BYTES, made
    // on first use and never resized), for every product on them while
    // fVk.BatchOps stays fCmHalfOps - fCmHalfX, fCmHalfRows, fCmHalfIn the
    // input they hold (a product never writes its own x: RecordProduct
    // refuses y = x, and the row copies of a matrix in parts write y)
    fGemmCmHalf, fToHalf: TInferVkPipeline;
    fCmHalf, fCmHalfX: TInferVkBuffer;
    fCmHalfRows, fCmHalfIn: cardinal; // as in TLinearPush
    fCmHalfOps, fCmHalfConversions, fCmHalfMaxBytes, fCmHalfFills: Int64;
    fUseCmHalf, fUseHalfWritten: boolean;
    // HalfInputOf: the BatchOps then, and the input it gave fCmHalf for
    fCmHalfPendingOps: Int64;
    fCmHalfPendingX: TInferVkBuffer;
    fCmHalfPendingRows, fCmHalfPendingIn: PtrInt;
    // linear8.comp for the experts chosen on the device (-DIDS), both builds
    fLinear8Ids, fLinear8IdsSg: TInferVkPipeline;
    // matvec8.comp with 1 or 2 features per 32 invocations, per LINEAR_DTYPE
    // (2 Q8_0, 3 Q4_K, 4 Q6_K, 5 Q5_0, 7 Q4_0, 8 Q5_1; none for 6 MXFP4),
    // plain and with subgroup reductions
    fMatvec, fMatvecSg: array[1..2, 2..8] of TInferVkPipeline;
    fUseSubgroups, fUseMatvec, fUseGemm, fUseCoopMat, fPlainLinear: boolean;
    fMatvecPairsFrom: PtrInt;
    fGpu: TLightLock;
    // the weight cache: parallel arrays, searched linearly (a model has a few
    // hundred matrices)
    fWeightData: array of pointer;
    fWeightType: array of TInferDType;
    fWeightBytes: TInt64DynArray;
    fWeightBuffer: array of TInferVkBuffer;
    fWeightCount: PtrInt;
    fX, fY, fNoBias: TInferVkBuffer;
    fGpuLinears, fCoopMatLinears: Int64;
    fWeightEpoch: integer;
    fMaxLinearBytes: Int64;
    function Weight(aData: pointer; aType: TInferDType;
      aBytes: Int64): TInferVkBuffer;
    function Scratch(var aBuffer: TInferVkBuffer; aBytes: Int64): TInferVkBuffer;
    // the shader and work groups of a Linear: matvec8.comp for one row of
    // MATVEC_TYPES weights when UseMatvec (4 features per work
    // group; 8 when aOut reaches MatvecPairsFrom), else
    // linear8.comp (4 features and 8 rows per work group) when the inputs
    // allow it, else linear.comp - the subgroup builds when UseSubgroups
    function LinearShape(aType: TInferDType; aIn, aRows, aOut: PtrInt;
      out aX, aY: cardinal): TInferVkPipeline;
    // the product goes to gemm8.comp -DCOOPMAT (LinearShape)
    function CmProduct(aType: TInferDType; aIn, aRows, aOut: PtrInt): boolean;
    // fCmHalf for aBytes of an input in half floats, made on first use:
    // false where UseCmHalf is off or the input does not fit
    function CmHalfReady(aBytes: Int64): boolean;
    // split-K of gemm8.comp -DCOOPMAT: how many input ranges for aGroups work
    // groups (1: none), and the inputs of each in aK
    function CmSplits(aIn, aRows, aOut: PtrInt; aGroups: Int64;
      out aK: cardinal): integer;
    // record a product through pipe - fGemmCm in key ranges and splitsum.comp
    // where CmSplits says so (then always followed by a barrier: fCmPart is
    // reused), else as one dispatch; aBuffers = weights, x, bias, y, the
    // weights from byte aOffset (aBytes, 0: the whole buffer), aPush a
    // TLinearPush; aSplit false keeps one dispatch (for callers that count
    // their dispatches: the experts and the matrices in parts)
    // - fGemmCm with UseCmHalf: on x in half floats (fGemmCmHalf), converted
    // first by tohalf.comp unless fCmHalf holds it already - one dispatch
    // more for the first product on an input (and again after any other
    // dispatch on it, e.g. a product of F32 or MXFP4 weights, which does not
    // run on the matrix units)
    procedure RecordProduct(pipe: TInferVkPipeline;
      const aBuffers: array of TInferVkBuffer; aOffset, aBytes: Int64;
      var aPush; gx, gy: cardinal; aBarrier, aSplit: boolean);
  public
    /// the CPU part as TInferCpuFastBackend.Create, plus the Vulkan device
    // (TInferVulkan.Create: raises EInferVulkan without one)
    constructor Create(aThreads: integer = 0); reintroduce;
    destructor Destroy; override;
    /// y = x * w^T + bias on the device for F32 and the GGUF block types (see
    // LINEAR_DTYPE), on the CPU otherwise (and while another thread uses the device)
    procedure Linear(x: PSingleArray; aRows, aIn: PtrInt; const w: TInferWeight;
      aOut: PtrInt; bias: PSingleArray; y: PSingleArray); override;
    /// release every weight kept on the device
    procedure ClearWeights;
    /// release the device copy of every weight whose host memory overlaps
    // aFrom .. aTo - 1 (see TInferBackend.ForgetWeights); WeightEpoch moves
    // on when one went, so a holder of uploaded weights looks them up again
    procedure ForgetWeights(aFrom, aTo: pointer); override;
    /// take the device for a sequence of batch operations (a forward pass on
    // the GPU): Linear computes on the CPU meanwhile
    procedure GpuLock;
    procedure GpuUnLock;
    /// the device copy of a weight (uploaded on first use) - GpuLock held
    function DeviceWeight(aData: pointer; aType: TInferDType;
      aBytes: Int64): TInferVkBuffer;
    /// true when RecordLinear takes weights of aType with aIn inputs
    function GpuLinear(aType: TInferDType; aIn: PtrInt): boolean;
    /// record y = x * w^T (+ aBias) into the running batch of Vulkan, the
    // weights from the cache - GpuLock held, BatchBegin called; x and y are
    // [aRows, aIn] and [aRows, aOut] at offset 0, different buffers (and
    // aTemp neither of them)
    // - aBias ([aOut] floats) comes from the cache too: uploaded beforehand
    // (DeviceWeight), as a batch cannot upload; no bias for a matrix in parts
    // - a matrix larger than one binding (LinearPart < aOut) goes part by
    // part into aTemp - at least [aRows, LinearPart] floats, given by the
    // caller (no buffer of the caller's is made or freed while a batch is
    // recorded; the scratch of split-K is made once, at the first split, and
    // kept) - whose rows are then copied into y; the weights uploaded by
    // UploadLinear
    procedure RecordLinear(x: TInferVkBuffer; aRows, aIn: PtrInt;
      const w: TInferWeight; aOut: PtrInt; y: TInferVkBuffer;
      aBarrier: boolean = true; aTemp: TInferVkBuffer = nil;
      aBias: PSingleArray = nil);
    /// record y = x * w^T as RecordLinear (no bias, no matrix in parts:
    // nothing else to give), but a product split over its inputs (backlog B31
    // P2) leaves its aSplits partial sums - aRows * aOut floats each, one after
    // another - in the returned buffer instead of summing them into y: the next
    // kernel reads value i as part[i] + part[n + i] + .. in this order (as
    // splitsum.comp, so the result is the same bit for bit) - recorded before
    // any other product, which may write that buffer; otherwise returns y
    // with aSplits 1
    // - a barrier follows the product, as with aBarrier of RecordLinear
    function RecordLinearParts(x: TInferVkBuffer; aRows, aIn: PtrInt;
      const w: TInferWeight; aOut: PtrInt; y: TInferVkBuffer;
      out aSplits: integer): TInferVkBuffer;
    /// the buffer in which the kernel that makes aX - the input of the next
    // products of aRows x aIn on weights of aType - may write aX in half floats
    // too (UseCmHalf, backlog B31 P2): then those products read them and
    // tohalf.comp does not run; nil where they would not read half floats
    // (no matrix units, too few rows, a weight type outside COOPMAT_TYPES, too
    // large) - that kernel then makes aX alone
    // - the checks are those of the input and the weight type; a product of
    // more outputs than gemm8.comp -DCOOPMAT takes, or another type among the
    // products on x, reads x in floats (the half floats are then not used)
    // - records a barrier first where the last dispatch had none (a product
    // may still read the buffer), and forgets what it held: then record that
    // kernel as the next dispatch, writing all aRows * aIn values as
    // tohalf.comp would (packFloat2x16 of float16_t pairs, 8 per uvec4), and
    // call HalfInputWritten(aX, aRows, aIn) right after it
    function HalfInputOf(aX: TInferVkBuffer; aRows, aIn: PtrInt;
      aType: TInferDType): TInferVkBuffer;
    /// the dispatch recorded right after HalfInputOf wrote x in half floats:
    // the next products of aRows x aIn on x read them while nothing else is
    // recorded - only if that dispatch was the one operation in between (else
    // the products convert x again); raises for another buffer, rows or inputs
    // than the last HalfInputOf was given, or without it
    procedure HalfInputWritten(aX: TInferVkBuffer; aRows, aIn: PtrInt);
    /// record y = x * w^T (no bias) as RecordLinear, the aOut x aIn weights of
    // aType at byte aOffset of aWeight (e.g. one expert of a buffer which holds
    // every expert of a layer): aOffset a multiple of the device's
    // MinStorageAlignment, the matrix within one binding (LinearPart = aOut)
    // - aBias: [aOut] floats from float aBiasFirst of that buffer (one expert's
    // row of the biases of all experts, gpt-oss), nil for none
    procedure RecordLinearAt(x: TInferVkBuffer; aRows, aIn: PtrInt;
      aType: TInferDType; aWeight: TInferVkBuffer; aOffset: Int64; aOut: PtrInt;
      y: TInferVkBuffer; aBarrier: boolean = true; aBias: TInferVkBuffer = nil;
      aBiasFirst: PtrInt = 0);
    /// true when RecordLinearIds runs an aOut x aIn matrix of aType per expert
    // from aWeight: the form of linear8 (any block type, F32 with aIn a
    // multiple of 8) and the whole buffer in one binding
    function GpuLinearIds(aType: TInferDType; aIn: PtrInt;
      aWeight: TInferVkBuffer): boolean;
    /// record one token row through aSlots experts chosen on the device: slot
    // s reads its expert id from aIds[s] (int32), the expert's aOut x aIn
    // matrix of aType at byte id * aStride of aWeight (the experts of a layer
    // one buffer, bound whole); x is row s of x when aXPerSlot, else row 0;
    // y receives row s - linear8.comp built with -DIDS
    // - aBias: [experts, aOut] floats, slot s adds row aIds[s]; nil for none
    // - aBase: the byte of expert 0 in aWeight (Gemma 4: the up rows of an
    // expert behind its gate rows, both in one buffer); a multiple of 4
    procedure RecordLinearIds(x: TInferVkBuffer; aIn: PtrInt; aType: TInferDType;
      aWeight: TInferVkBuffer; aStride: Int64; aOut: PtrInt; aIds: TInferVkBuffer;
      aSlots: PtrInt; aXPerSlot: boolean; y: TInferVkBuffer; aBarrier: boolean = true;
      aBias: TInferVkBuffer = nil; aBase: Int64 = 0);
    /// the output features of one part of an aOut x aIn matrix of aType on
    // the device: aOut when its bytes fit one binding (maxStorageBufferRange,
    // or MaxLinearBytes), else as many as do - e.g. the 165 MB head of
    // Qwen3-0.6B Q8_0 on a GPU binding 128 MB (Adreno X1-85)
    function LinearPart(aType: TInferDType; aIn, aOut: PtrInt): PtrInt;
    /// the work groups of a product of aRows x aIn inputs on aOut x aIn weights of
    // aType on the matrix units (gemm8.comp -DCOOPMAT, before any split-K),
    // 0 where it does not run there or is a matrix in parts - for
    // CmSideGroups
    function CmGroups(aType: TInferDType; aIn, aRows, aOut: PtrInt): Int64;
    /// upload the weights of an aOut x aIn matrix, in the parts of
    // LinearPart - GpuLock held, outside a batch
    procedure UploadLinear(const w: TInferWeight; aIn, aOut: PtrInt);
    /// the device context
    property Vulkan: TInferVulkan read fVk;
    /// true when the device runs the subgroup build of linear8.comp: Vulkan
    // 1.1, subgroups of at least 32 invocations (a power of two) with basic,
    // arithmetic and clustered operations in compute shaders
    function SubgroupLinear: boolean;
    /// use the subgroup build when SubgroupLinear (the default) - false: the
    // shared-memory build, for comparisons
    property UseSubgroups: boolean read fUseSubgroups write fUseSubgroups;
    /// one row of Q8_0, Q4_0, Q5_0, Q5_1, Q4_K or Q6_K weights (decoding)
    // through matvec8.comp
    // instead of linear8.comp - by default on an Apple GPU (VendorId $106B):
    // there Qwen3-0.6B decodes at 98 instead of 66 tokens/s (Q8_0) and at 84
    // instead of 56 (Q4_K_M) (backlog B8); and on NVIDIA ($10DE) with pairs of
    // features for wide matrices: Qwen3.8-27B Q4_K_M at 53 instead of 44
    // tokens/s on an RTX 5090 (backlog B20); every other device keeps linear8
    property UseMatvec: boolean read fUseMatvec write fUseMatvec;
    /// from how many output features on matvec8.comp computes two features
    // per 32 invocations (the _F2 build, backlog B20) - MaxInt: never
    property MatvecPairsFrom: PtrInt read fMatvecPairsFrom write fMatvecPairsFrom;
    /// many rows (prefill) through the tiled gemm8.comp instead of linear8.comp
    // - by default where the device runs work groups of 256 invocations
    property UseGemm: boolean read fUseGemm write fUseGemm;
    /// many rows of COOPMAT_TYPES weights through gemm8.comp on the matrix
    // units (backlog B31), together with UseGemm: activations and weights
    // rounded to half floats, summed in floats - by default where
    // the device allows (CoopMat, CoopSubgroupSize 32, see Create); F32 and MXFP4
    // weights stay on gemm8.comp
    // - half floats end at 65504: a larger activation or dequantized weight
    // becomes infinite (and a product with it NaN), where gemm8.comp keeps it
    property UseCoopMat: boolean read fUseCoopMat write fUseCoopMat;
    /// every Linear through the plain linear.comp (one feature per work group,
    // the weights dequantized one by one) - for tests only: by default
    // linear.comp runs only for F32 inputs that are no multiple of 8
    property PlainLinear: boolean read fPlainLinear write fPlainLinear;
    /// how many Linear calls ran on the device
    property GpuLinears: Int64 read fGpuLinears;
    /// how many Linear dispatches were recorded for the matrix units
    // (UseCoopMat) - for tests
    property CoopMatLinears: Int64 read fCoopMatLinears;
    /// split-K on the matrix units (backlog B31 P2): the budget of work groups
    // (GEMM_CM_SPLIT_GROUPS) - a product of n work groups cuts its inputs into
    // budget div n ranges at most (none above half the budget),
    // summed by splitsum.comp - a matrix of few outputs then fills the GPU;
    // 0 = never (also set when the device has no memory left for the scratch
    // of the partial sums)
    property CmSplitGroups: integer read fCmSplitGroups write fCmSplitGroups;
    /// the inputs of one such range at least (GEMM_CM_SPLIT_MIN_K) - but the
    // last range of a product, which may be shorter
    property CmSplitMinK: integer read fCmSplitMinK write fCmSplitMinK;
    /// the work groups of the products recorded side by side with the next
    // ones (no barrier between them, e.g. Q, K and V on the same input):
    // where they reach CmSplitGroups together, none of them is split -
    // products filling the GPU together need no input ranges, which bring
    // two barriers each and splitsum.comp (backlog B31 P2: Q, K and V of 512
    // rows of Qwen3-0.6B are 256 work groups together); below, each is split
    // on its own work groups as before (split products run apart anyway,
    // between their barriers); 0 by default, set by the caller around those
    // products (CmGroups) and back to 0 after them, also on an exception
    property CmSideGroups: Int64 read fCmSideGroups write fCmSideGroups;
    /// how many products ran in input ranges - for tests
    property CmSplitLinears: Int64 read fCmSplitLinears;
    /// how many of those left their partial sums to the next kernel
    // (RecordLinearParts) - for tests
    property CmSplitFolds: Int64 read fCmSplitFolds;
    /// the products on the matrix units read their activations in half
    // floats, converted once per input (tohalf.comp, backlog B31 P2) - by
    // default where UseCoopMat is; the sums are the same (the same conversion
    // as the products on F32 activations); false: every product converts its
    // tiles itself, for comparisons
    // - an input of more than GEMM_CM_HALF_BYTES in half floats stays in floats
    property UseCmHalf: boolean read fUseCmHalf write fUseCmHalf;
    /// how many inputs tohalf.comp converted - for tests
    property CmHalfConversions: Int64 read fCmHalfConversions;
    /// how many inputs the kernels that make them wrote in half floats too,
    // registered for the products (HalfInputWritten) - whether a product then
    // reads them is not counted (a later NeedRoom submit drops them) - for
    // tests
    property CmHalfFills: Int64 read fCmHalfFills;
    /// false: the half floats a kernel wrote (HalfInputWritten) are not used,
    // the products convert its float output again - for tests of that output
    // (true by default)
    property UseHalfInputsWritten: boolean read fUseHalfWritten write fUseHalfWritten;
    /// the bytes of an input in half floats at most (UseCmHalf): 32 MiB by
    // default, the size of the buffer - lower for tests of the inputs that
    // stay in floats
    property CmHalfMaxBytes: Int64 read fCmHalfMaxBytes write fCmHalfMaxBytes;
    /// the bytes of a weight binding at most, below maxStorageBufferRange -
    // 0 (default): the device limit; for tests of LinearPart - change it,
    // then ClearWeights (a TQwen3Vulkan uploads in the new parts)
    property MaxLinearBytes: Int64 read fMaxLinearBytes write fMaxLinearBytes;
    /// incremented by ClearWeights: a holder of uploaded weights uploads again
    property WeightEpoch: integer read fWeightEpoch;
  end;


implementation

const
  /// from how many output features matvec8.comp takes two per 32 invocations
  // on NVIDIA: Qwen3.8-27B (RTX 5090) decodes Q4_K_M at 53 instead of 48
  // tokens/s with pairs, Qwen3-0.6B slower with pairs in its narrow matrices
  MATVEC_PAIRS_NVIDIA = 4096;

  /// the dtype push constant of tools/vk/linear.comp
  // - Unknown, F32, F16, BF16, I32, I64, U8, I8, Q8_0, Q4_0, Q4_K, Q6_K, Q5_0,
  // MXFP4, Q5_1;
  // 0 = CPU
  LINEAR_DTYPE: array[TInferDType] of cardinal = (
    0, 1, 0, 0, 0, 0, 0, 0, 2, 7, 3, 4, 5, 6, 8);

  /// the weight types matvec8.comp takes (backlog B8/B20; the 32-value
  // blocks Q4_0, Q5_0, Q5_1 since B2/B16 7b)
  MATVEC_TYPES = [idtQ8_0, idtQ4_0, idtQ5_0, idtQ5_1, idtQ4_K, idtQ6_K];
  /// the weights gemm8.comp takes on the matrix units: not F32 (kept exact)
  // nor MXFP4 (its subnormal scales are below the range of half floats)
  COOPMAT_TYPES = MATVEC_TYPES;
  /// gemm8.comp -DCOOPMAT as built by tools/vk/build-shaders.sh (its NSG,
  // CK, CN, RPS, WN): NSG subgroups of 32 per work group, WN of them side by
  // side along the features, each RPS blocks of 16 rows against
  // GEMM_CM_N / GEMM_CM_WN features, GEMM_CM_K inputs per step - 128 rows x
  // 64 features was the fastest tile measured on the RTX 5090 (backlog B31),
  // 32 x 32 per subgroup 1 % faster than 16 x 64
  GEMM_CM_NSG = 8;
  GEMM_CM_K = 32;
  GEMM_CM_N = 64;
  GEMM_CM_RPS = 2;
  GEMM_CM_WN = 2;
  GEMM_CM_ROWS = 16 * GEMM_CM_NSG * GEMM_CM_RPS div GEMM_CM_WN;
  /// its shared memory: xh and wh in half floats, a 16 x 16 block of floats
  // per subgroup
  GEMM_CM_SHARED = 2 * (GEMM_CM_ROWS + GEMM_CM_N) * (GEMM_CM_K + 8) +
    4 * 256 * GEMM_CM_NSG;

  /// split-K (CmSplitGroups, CmSplitMinK): a product of n work groups is cut
  // into GEMM_CM_SPLIT_GROUPS div n ranges of its inputs at most (none
  // above half the budget), of GEMM_CM_SPLIT_MIN_K inputs or more but the
  // last, the partial sums within GEMM_CM_PART_BYTES
  GEMM_CM_SPLIT_GROUPS = 256;
  GEMM_CM_SPLIT_MIN_K = 256;
  GEMM_CM_PART_BYTES = 32 shl 20;
  /// the activations of the matrix units in half floats (UseCmHalf): [rows,
  // nin] of a product at most - 1024 rows of 16384 inputs; TQwen3Vulkan
  // keeps the rows of a chunk times its widest element-wise row within
  // 65535 x 128 values (16 MiB in half floats; the input of the output
  // projection of the attention up to twice that), a larger input (a wide
  // DeltaNet output projection) stays in floats
  GEMM_CM_HALF_BYTES = 32 shl 20;

  /// from this many rows on a Linear runs the tiled gemm8.comp (UseGemm)
  GEMM_ROWS = 16;

type
  /// the push constants of tools/vk/linear.comp
  TLinearPush = record
    Rows, InCount, OutCount, DType, HasBias: cardinal;
    BiasOff: cardinal; // the first bias of the matrix in the bias binding
    KSplit: cardinal; // gemm8.comp -DCOOPMAT: the inputs of work group z (0: all)
  end;

  /// the push constants of tools/vk/splitsum.comp
  TSplitSumPush = record
    N, NOut, Splits, HasBias, BiasOff: cardinal;
  end;

  /// the push constants of tools/vk/tohalf.comp
  TToHalfPush = record
    N8: cardinal;
  end;

  /// the push constants of linear8.comp built with -DIDS
  TLinearIdsPush = record
    Rows, InCount, OutCount, DType, HasBias, Stride, XSlot, Base: cardinal;
  end;


{ TInferVulkanBackend }

constructor TInferVulkanBackend.Create(aThreads: integer);
var
  i, f: PtrInt;
begin
  inherited Create(aThreads);
  fVk := TInferVulkan.Create;
  fLinear := TInferVkPipeline.Create(fVk, @SPV_LINEAR, length(SPV_LINEAR), 4,
    SizeOf(TLinearPush));
  fLinear.Name := 'linear';
  fLinear8 := TInferVkPipeline.Create(fVk, @SPV_LINEAR8, length(SPV_LINEAR8), 4,
    SizeOf(TLinearPush));
  fLinear8.Name := 'linear';
  fLinear8Ids := TInferVkPipeline.Create(fVk, @SPV_LINEAR8_IDS,
    length(SPV_LINEAR8_IDS), 5, SizeOf(TLinearIdsPush));
  fLinear8Ids.Name := 'linear';
  fMatvec[1, 2] := TInferVkPipeline.Create(fVk, @SPV_MATVEC8_Q8,
    length(SPV_MATVEC8_Q8), 4, SizeOf(TLinearPush));
  fMatvec[1, 3] := TInferVkPipeline.Create(fVk, @SPV_MATVEC8_Q4K,
    length(SPV_MATVEC8_Q4K), 4, SizeOf(TLinearPush));
  fMatvec[1, 4] := TInferVkPipeline.Create(fVk, @SPV_MATVEC8_Q6K,
    length(SPV_MATVEC8_Q6K), 4, SizeOf(TLinearPush));
  fMatvec[2, 2] := TInferVkPipeline.Create(fVk, @SPV_MATVEC8_Q8_F2,
    length(SPV_MATVEC8_Q8_F2), 4, SizeOf(TLinearPush));
  fMatvec[2, 3] := TInferVkPipeline.Create(fVk, @SPV_MATVEC8_Q4K_F2,
    length(SPV_MATVEC8_Q4K_F2), 4, SizeOf(TLinearPush));
  fMatvec[2, 4] := TInferVkPipeline.Create(fVk, @SPV_MATVEC8_Q6K_F2,
    length(SPV_MATVEC8_Q6K_F2), 4, SizeOf(TLinearPush));
  fMatvec[1, 5] := TInferVkPipeline.Create(fVk, @SPV_MATVEC8_Q50,
    length(SPV_MATVEC8_Q50), 4, SizeOf(TLinearPush));
  fMatvec[1, 7] := TInferVkPipeline.Create(fVk, @SPV_MATVEC8_Q40,
    length(SPV_MATVEC8_Q40), 4, SizeOf(TLinearPush));
  fMatvec[1, 8] := TInferVkPipeline.Create(fVk, @SPV_MATVEC8_Q51,
    length(SPV_MATVEC8_Q51), 4, SizeOf(TLinearPush));
  fMatvec[2, 5] := TInferVkPipeline.Create(fVk, @SPV_MATVEC8_Q50_F2,
    length(SPV_MATVEC8_Q50_F2), 4, SizeOf(TLinearPush));
  fMatvec[2, 7] := TInferVkPipeline.Create(fVk, @SPV_MATVEC8_Q40_F2,
    length(SPV_MATVEC8_Q40_F2), 4, SizeOf(TLinearPush));
  fMatvec[2, 8] := TInferVkPipeline.Create(fVk, @SPV_MATVEC8_Q51_F2,
    length(SPV_MATVEC8_Q51_F2), 4, SizeOf(TLinearPush));
  for f := low(fMatvec) to high(fMatvec) do
    for i := low(fMatvec[f]) to high(fMatvec[f]) do
      if fMatvec[f, i] <> nil then
        fMatvec[f, i].Name := 'linear';
  // 256 invocations per work group: more than Vulkan guarantees (128)
  if (fVk.MaxInvocations >= 256) and (fVk.MaxGroupSizeX >= 256) then
  begin
    fGemm8 := TInferVkPipeline.Create(fVk, @SPV_GEMM8, length(SPV_GEMM8), 4,
      SizeOf(TLinearPush));
    fGemm8.Name := 'linear';
    fUseGemm := true;
  end;
  // the matrix units: GEMM_CM_NSG subgroups of 32 per work group
  if fVk.CoopMat and (fVk.CoopSubgroupSize = 32) and
     (fVk.CoopMaxSubgroups >= GEMM_CM_NSG) and
     (fVk.SubgroupStages and VK_SHADER_STAGE_COMPUTE_BIT <> 0) and
     (fVk.SubgroupOperations and VK_SUBGROUP_FEATURE_BASIC_BIT <> 0) and
     (fVk.MaxInvocations >= 32 * GEMM_CM_NSG) and
     (fVk.MaxGroupSizeX >= 32 * GEMM_CM_NSG) and
     (fVk.MaxSharedMemory >= GEMM_CM_SHARED) then
  begin
    fGemmCm := TInferVkPipeline.Create(fVk, @SPV_GEMM8_CM, length(SPV_GEMM8_CM), 4,
      SizeOf(TLinearPush), {fullsubgroups=}true);
    fGemmCm.Name := 'linear';
    fSplitSum := TInferVkPipeline.Create(fVk, @SPV_SPLITSUM, length(SPV_SPLITSUM), 3,
      SizeOf(TSplitSumPush));
    fSplitSum.Name := 'splitsum';
    fGemmCmHalf := TInferVkPipeline.Create(fVk, @SPV_GEMM8_CM_XH,
      length(SPV_GEMM8_CM_XH), 4, SizeOf(TLinearPush), {fullsubgroups=}true);
    fGemmCmHalf.Name := 'linear';
    fToHalf := TInferVkPipeline.Create(fVk, @SPV_TOHALF, length(SPV_TOHALF), 2,
      SizeOf(TToHalfPush));
    fToHalf.Name := 'tohalf';
    fUseCoopMat := true;
    fUseCmHalf := true;
  end;
  fCmSplitGroups := GEMM_CM_SPLIT_GROUPS;
  fCmSplitMinK := GEMM_CM_SPLIT_MIN_K;
  fCmHalfMaxBytes := GEMM_CM_HALF_BYTES;
  fUseHalfWritten := true;
  if (fVk.ApiVersion >= VK_API_VERSION_1_1) and
     (fVk.SubgroupStages and VK_SHADER_STAGE_COMPUTE_BIT <> 0) and
     (fVk.SubgroupOperations and (VK_SUBGROUP_FEATURE_BASIC_BIT or
       VK_SUBGROUP_FEATURE_ARITHMETIC_BIT or VK_SUBGROUP_FEATURE_CLUSTERED_BIT) =
       VK_SUBGROUP_FEATURE_BASIC_BIT or VK_SUBGROUP_FEATURE_ARITHMETIC_BIT or
       VK_SUBGROUP_FEATURE_CLUSTERED_BIT) and
     (fVk.SubgroupSize >= 32) and (fVk.SubgroupSize <= 128) and
     (fVk.SubgroupSize and (fVk.SubgroupSize - 1) = 0) then
  begin
    fLinear8Sg := TInferVkPipeline.Create(fVk, @SPV_LINEAR8_SG,
      length(SPV_LINEAR8_SG), 4, SizeOf(TLinearPush));
    fLinear8Sg.Name := 'linear';
    fLinear8IdsSg := TInferVkPipeline.Create(fVk, @SPV_LINEAR8_IDS_SG,
      length(SPV_LINEAR8_IDS_SG), 5, SizeOf(TLinearIdsPush));
    fLinear8IdsSg.Name := 'linear';
    fMatvecSg[1, 2] := TInferVkPipeline.Create(fVk, @SPV_MATVEC8_Q8_SG,
      length(SPV_MATVEC8_Q8_SG), 4, SizeOf(TLinearPush));
    fMatvecSg[1, 3] := TInferVkPipeline.Create(fVk, @SPV_MATVEC8_Q4K_SG,
      length(SPV_MATVEC8_Q4K_SG), 4, SizeOf(TLinearPush));
    fMatvecSg[1, 4] := TInferVkPipeline.Create(fVk, @SPV_MATVEC8_Q6K_SG,
      length(SPV_MATVEC8_Q6K_SG), 4, SizeOf(TLinearPush));
    fMatvecSg[2, 2] := TInferVkPipeline.Create(fVk, @SPV_MATVEC8_Q8_F2_SG,
      length(SPV_MATVEC8_Q8_F2_SG), 4, SizeOf(TLinearPush));
    fMatvecSg[2, 3] := TInferVkPipeline.Create(fVk, @SPV_MATVEC8_Q4K_F2_SG,
      length(SPV_MATVEC8_Q4K_F2_SG), 4, SizeOf(TLinearPush));
    fMatvecSg[2, 4] := TInferVkPipeline.Create(fVk, @SPV_MATVEC8_Q6K_F2_SG,
      length(SPV_MATVEC8_Q6K_F2_SG), 4, SizeOf(TLinearPush));
    fMatvecSg[1, 5] := TInferVkPipeline.Create(fVk, @SPV_MATVEC8_Q50_SG,
      length(SPV_MATVEC8_Q50_SG), 4, SizeOf(TLinearPush));
    fMatvecSg[1, 7] := TInferVkPipeline.Create(fVk, @SPV_MATVEC8_Q40_SG,
      length(SPV_MATVEC8_Q40_SG), 4, SizeOf(TLinearPush));
    fMatvecSg[1, 8] := TInferVkPipeline.Create(fVk, @SPV_MATVEC8_Q51_SG,
      length(SPV_MATVEC8_Q51_SG), 4, SizeOf(TLinearPush));
    fMatvecSg[2, 5] := TInferVkPipeline.Create(fVk, @SPV_MATVEC8_Q50_F2_SG,
      length(SPV_MATVEC8_Q50_F2_SG), 4, SizeOf(TLinearPush));
    fMatvecSg[2, 7] := TInferVkPipeline.Create(fVk, @SPV_MATVEC8_Q40_F2_SG,
      length(SPV_MATVEC8_Q40_F2_SG), 4, SizeOf(TLinearPush));
    fMatvecSg[2, 8] := TInferVkPipeline.Create(fVk, @SPV_MATVEC8_Q51_F2_SG,
      length(SPV_MATVEC8_Q51_F2_SG), 4, SizeOf(TLinearPush));
    for f := low(fMatvecSg) to high(fMatvecSg) do
      for i := low(fMatvecSg[f]) to high(fMatvecSg[f]) do
        if fMatvecSg[f, i] <> nil then
          fMatvecSg[f, i].Name := 'linear';
    fUseSubgroups := true;
  end;
  // matvec8.comp on Apple GPUs and on NVIDIA; two features per 32
  // invocations on NVIDIA from MATVEC_PAIRS_NVIDIA features on (backlog B20)
  fUseMatvec := (fVk.VendorId = $106B) or (fVk.VendorId = $10DE);
  fMatvecPairsFrom := MaxInt;
  if fVk.VendorId = $10DE then
    fMatvecPairsFrom := MATVEC_PAIRS_NVIDIA;
  fNoBias := TInferVkBuffer.Create(fVk, 4, true);
end;

destructor TInferVulkanBackend.Destroy;
var
  i, f: PtrInt;
begin
  if fVk <> nil then
  begin
    ClearWeights;
    FreeAndNil(fX);
    FreeAndNil(fY);
    FreeAndNil(fNoBias);
    FreeAndNil(fGemm8);
    FreeAndNil(fGemmCm);
    FreeAndNil(fSplitSum);
    FreeAndNil(fCmPart);
    FreeAndNil(fGemmCmHalf);
    FreeAndNil(fToHalf);
    FreeAndNil(fCmHalf);
    for f := low(fMatvec) to high(fMatvec) do
      for i := low(fMatvec[f]) to high(fMatvec[f]) do
      begin
        FreeAndNil(fMatvecSg[f, i]);
        FreeAndNil(fMatvec[f, i]);
      end;
    FreeAndNil(fLinear8IdsSg);
    FreeAndNil(fLinear8Ids);
    FreeAndNil(fLinear8Sg);
    FreeAndNil(fLinear8);
    FreeAndNil(fLinear);
    FreeAndNil(fVk);
  end;
  inherited Destroy;
end;

procedure TInferVulkanBackend.ClearWeights;
var
  i: PtrInt;
begin
  fGpu.Lock;
  try
    for i := 0 to fWeightCount - 1 do
      FreeAndNil(fWeightBuffer[i]);
    fWeightCount := 0;
    inc(fWeightEpoch);
  finally
    fGpu.UnLock;
  end;
end;

procedure TInferVulkanBackend.ForgetWeights(aFrom, aTo: pointer);
var
  i, n: PtrInt;
begin
  if PtrUInt(aTo) <= PtrUInt(aFrom) then
    exit;
  fGpu.Lock;
  try
    n := 0;
    for i := 0 to fWeightCount - 1 do
      if (PtrUInt(fWeightData[i]) < PtrUInt(aTo)) and
         (PtrUInt(fWeightData[i]) + PtrUInt(fWeightBytes[i]) > PtrUInt(aFrom)) then
        FreeAndNil(fWeightBuffer[i])
      else
      begin
        // kept: moved down over the forgotten ones
        fWeightData[n] := fWeightData[i];
        fWeightType[n] := fWeightType[i];
        fWeightBytes[n] := fWeightBytes[i];
        fWeightBuffer[n] := fWeightBuffer[i];
        inc(n);
      end;
    if n <> fWeightCount then
    begin
      for i := n to fWeightCount - 1 do
        fWeightBuffer[i] := nil;
      fWeightCount := n;
      inc(fWeightEpoch);
    end;
  finally
    fGpu.UnLock;
  end;
end;

procedure TInferVulkanBackend.GpuLock;
begin
  fGpu.Lock;
end;

procedure TInferVulkanBackend.GpuUnLock;
begin
  fGpu.UnLock;
end;

function TInferVulkanBackend.DeviceWeight(aData: pointer; aType: TInferDType;
  aBytes: Int64): TInferVkBuffer;
begin
  result := Weight(aData, aType, aBytes);
end;

function TInferVulkanBackend.GpuLinear(aType: TInferDType; aIn: PtrInt): boolean;
begin
  result := (LINEAR_DTYPE[aType] <> 0) and (aIn > 0) and
    (aIn mod INFER_DTYPE_BLOCK[aType] = 0);
end;

function TInferVulkanBackend.SubgroupLinear: boolean;
begin
  result := fLinear8Sg <> nil;
end;

function TInferVulkanBackend.CmProduct(aType: TInferDType; aIn, aRows,
  aOut: PtrInt): boolean;
begin
  result := not fPlainLinear and fUseGemm and fUseCoopMat and (fGemmCm <> nil) and
    (aType in COOPMAT_TYPES) and (aRows >= GEMM_ROWS) and
    (aIn mod GEMM_CM_K = 0) and ((aOut + GEMM_CM_N - 1) div GEMM_CM_N <= 65535);
end;

function TInferVulkanBackend.CmGroups(aType: TInferDType; aIn, aRows,
  aOut: PtrInt): Int64;
begin
  // as LinearShape; 0 for a matrix in parts, whose parts follow each other
  result := 0;
  if (aRows < 1) or (aIn < 1) or (aOut < 1) or not GpuLinear(aType, aIn) or
     (LinearPart(aType, aIn, aOut) < aOut) or
     not CmProduct(aType, aIn, aRows, aOut) then
    exit;
  result := Int64((aOut + GEMM_CM_N - 1) div GEMM_CM_N) *
    ((aRows + GEMM_CM_ROWS - 1) div GEMM_CM_ROWS);
end;

function TInferVulkanBackend.LinearShape(aType: TInferDType; aIn, aRows,
  aOut: PtrInt; out aX, aY: cardinal): TInferVkPipeline;
var
  n, f: PtrInt;
begin
  if not fPlainLinear and fUseMatvec and (aType in MATVEC_TYPES) and
     (aRows = 1) then
  begin
    f := 1;
    if aOut >= fMatvecPairsFrom then
      f := 2;
    if fUseSubgroups and (fMatvecSg[f, LINEAR_DTYPE[aType]] <> nil) then
      result := fMatvecSg[f, LINEAR_DTYPE[aType]]
    else
      result := fMatvec[f, LINEAR_DTYPE[aType]];
    n := (aOut + 4 * f - 1) div (4 * f); // f features per 32 invocations
    aY := 1;
  end
  else if CmProduct(aType, aIn, aRows, aOut) then
  begin
    // GEMM_CM_ROWS rows x GEMM_CM_N features on the matrix units
    inc(fCoopMatLinears);
    result := fGemmCm;
    aX := (aOut + GEMM_CM_N - 1) div GEMM_CM_N;
    aY := (aRows + GEMM_CM_ROWS - 1) div GEMM_CM_ROWS;
    exit;
  end
  else if not fPlainLinear and fUseGemm and (fGemm8 <> nil) and (aRows >= GEMM_ROWS) and
          (aIn and 31 = 0) and
          ((aOut + 63) shr 6 <= 65535) then
  begin
    // 64 rows x 64 features per work group
    result := fGemm8;
    aX := (aOut + 63) shr 6;
    aY := (aRows + 63) shr 6;
    exit;
  end
  else if not fPlainLinear and ((aType <> idtF32) or (aIn and 7 = 0)) then
  begin
    // 8 weights per step: every block type qualifies, F32 when aIn allows
    if fUseSubgroups and (fLinear8Sg <> nil) then
      result := fLinear8Sg
    else
      result := fLinear8;
    n := (aOut + 3) shr 2;
    aY := (aRows + 7) shr 3;
  end
  else
  begin
    result := fLinear;
    n := aOut;
    aY := aRows;
  end;
  if n > 65535 then
    n := 65535; // both shaders loop over the features
  aX := n;
end;

function TInferVulkanBackend.LinearPart(aType: TInferDType; aIn, aOut: PtrInt): PtrInt;
var
  rowBytes, most: Int64;
begin
  rowBytes := Int64(aIn div INFER_DTYPE_BLOCK[aType]) * INFER_DTYPE_SIZE[aType];
  most := fVk.MaxStorageRange;
  if (fMaxLinearBytes > 0) and (fMaxLinearBytes < most) then
    most := fMaxLinearBytes;
  most := most and not Int64(3); // allocated in whole 4-byte words
  if rowBytes * aOut <= most then
    result := aOut
  else
    result := most div rowBytes;
  if result < 1 then
    raise EInferVulkan.CreateUtf8('%.LinearPart: one row of % % binds more than % bytes',
      [self, aIn, INFER_DTYPE_NAME[aType], most]);
end;

procedure TInferVulkanBackend.UploadLinear(const w: TInferWeight; aIn, aOut: PtrInt);
var
  rowBytes: Int64;
  part, o, n: PtrInt;
begin
  rowBytes := Int64(aIn div INFER_DTYPE_BLOCK[w.DType]) * INFER_DTYPE_SIZE[w.DType];
  part := LinearPart(w.DType, aIn, aOut);
  o := 0;
  while o < aOut do
  begin
    n := aOut - o;
    if n > part then
      n := part;
    DeviceWeight(PAnsiChar(w.Data) + Int64(o) * rowBytes, w.DType, n * rowBytes);
    inc(o, n);
  end;
end;

procedure TInferVulkanBackend.RecordLinear(x: TInferVkBuffer; aRows, aIn: PtrInt;
  const w: TInferWeight; aOut: PtrInt; y: TInferVkBuffer; aBarrier: boolean;
  aTemp: TInferVkBuffer; aBias: PSingleArray);
var
  push: TLinearPush;
  gx, gy: cardinal;
  pipe: TInferVkPipeline;
  bias: TInferVkBuffer;
  rowBytes, ops: Int64;
  part, o, n: PtrInt;
begin
  if not GpuLinear(w.DType, aIn) or (aRows < 1) or (aRows > 65535) or (aOut < 1) then
    raise EInferVulkan.CreateUtf8('%.RecordLinear: % rows of % % into %',
      [self, aRows, aIn, INFER_DTYPE_NAME[w.DType], aOut]);
  rowBytes := Int64(aIn div INFER_DTYPE_BLOCK[w.DType]) * INFER_DTYPE_SIZE[w.DType];
  push.Rows := aRows;
  push.InCount := aIn;
  push.DType := LINEAR_DTYPE[w.DType];
  push.HasBias := ord(aBias <> nil);
  push.BiasOff := 0;
  push.KSplit := 0;
  part := LinearPart(w.DType, aIn, aOut);
  if part >= aOut then
  begin
    push.OutCount := aOut;
    pipe := LinearShape(w.DType, aIn, aRows, aOut, gx, gy);
    if aBias = nil then
      bias := fNoBias
    else
      bias := DeviceWeight(aBias, idtF32, Int64(aOut) * 4);
    RecordProduct(pipe, [DeviceWeight(w.Data, w.DType, aOut * rowBytes), x,
      bias, y], 0, 0, push, gx, gy, aBarrier, true);
    exit;
  end;
  if aBias <> nil then
    raise EInferVulkan.CreateUtf8('%.RecordLinear: a bias for a matrix in parts',
      [self]);
  // part by part into aTemp, its rows copied to their columns of y
  if (aTemp = x) or (y = x) or (aTemp = y) then
    raise EInferVulkan.CreateUtf8('%.RecordLinear: x, y and aTemp of a matrix ' +
      'in parts must differ', [self]);
  // the row copies would overwrite the half floats the next part reads
  if (fCmHalf <> nil) and (y = fCmHalf) then
    raise EInferVulkan.CreateUtf8('%.RecordLinear: y is the half input scratch',
      [self]);
  if (aTemp = nil) or (aTemp.Size < Int64(aRows) * part * 4) then
    raise EInferVulkan.CreateUtf8('%.RecordLinear: % % x % in parts of % ' +
      'needs a buffer of % x % floats', [self, INFER_DTYPE_NAME[w.DType], aOut,
      aIn, part, aRows, part]);
  o := 0;
  while o < aOut do
  begin
    n := aOut - o;
    if n > part then
      n := part;
    push.OutCount := n;
    pipe := LinearShape(w.DType, aIn, aRows, n, gx, gy);
    RecordProduct(pipe, [DeviceWeight(PAnsiChar(w.Data) + Int64(o) * rowBytes,
      w.DType, n * rowBytes), x, fNoBias, aTemp], 0, 0, push, gx, gy, true, false);
    ops := fVk.BatchOps;
    fVk.BatchCopyRows(aTemp, 0, Int64(n) * 4, y, Int64(o) * 4, Int64(aOut) * 4,
      Int64(n) * 4, aRows);
    // the copy writes y, not x: the next part reads the same half floats
    if fCmHalfOps = ops then
      fCmHalfOps := fVk.BatchOps;
    inc(o, n);
  end;
end;

function TInferVulkanBackend.CmSplits(aIn, aRows, aOut: PtrInt; aGroups: Int64;
  out aK: cardinal): integer;
var
  s, most: Int64;
  k: PtrInt;
begin
  result := 1;
  aK := 0;
  if (aGroups < 1) or (fCmSplitGroups <= 0) or (aGroups >= fCmSplitGroups) or
     (fCmSideGroups >= fCmSplitGroups) then
    exit; // products side by side may fill the GPU together
  // rounded down: a product near the budget gains less from two ranges than
  // their sum costs (3072 outputs of 512 rows, 192 groups, on an RTX 5090)
  s := fCmSplitGroups div aGroups;
  // the work groups of one dispatch along z (maxComputeWorkGroupCount[2] is
  // at least 65535)
  if s > 65535 then
    s := 65535;
  // ranges of CmSplitMinK inputs or more
  if fCmSplitMinK > GEMM_CM_K then
    most := aIn div fCmSplitMinK
  else
    most := aIn div GEMM_CM_K;
  if s > most then
    s := most;
  // the partial sums within fCmPart (and one binding)
  most := GEMM_CM_PART_BYTES;
  if fVk.MaxStorageRange < most then
    most := fVk.MaxStorageRange;
  most := most div (Int64(aRows) * aOut * 4);
  if s > most then
    s := most;
  if s <= 1 then
    exit;
  // whole steps of GEMM_CM_K per range, the last one shorter - down to
  // GEMM_CM_K inputs, below CmSplitMinK (the rounding up of the others)
  k := (aIn + s - 1) div s;
  k := (k + GEMM_CM_K - 1) div GEMM_CM_K * GEMM_CM_K;
  s := (aIn + k - 1) div k;
  if s <= 1 then
    exit;
  result := s;
  aK := k;
end;

function TInferVulkanBackend.CmHalfReady(aBytes: Int64): boolean;
begin
  result := false;
  if not fUseCmHalf or (fGemmCmHalf = nil) or (aBytes > GEMM_CM_HALF_BYTES) or
     (aBytes > fCmHalfMaxBytes) or
     (GEMM_CM_HALF_BYTES > fVk.MaxStorageRange) then // fCmHalf is bound whole
    exit;
  if fCmHalf = nil then
    try
      fCmHalf := TInferVkBuffer.Create(fVk, GEMM_CM_HALF_BYTES, true);
    except
      on EInferVulkan do
      begin
        // no device memory left: the products convert their tiles from now on
        fUseCmHalf := false;
        exit;
      end;
    end;
  result := true;
end;

function TInferVulkanBackend.HalfInputOf(aX: TInferVkBuffer; aRows, aIn: PtrInt;
  aType: TInferDType): TInferVkBuffer;
begin
  result := nil;
  // nothing pending until this call succeeds: a HalfInputWritten without it
  // raises - also one for the x of an earlier reservation, whose halves the
  // kernel recorded since may have overwritten
  fCmHalfPendingX := nil;
  fCmHalfPendingRows := 0;
  fCmHalfPendingIn := 0;
  // the products on x would take fGemmCm (LinearShape) and read fCmHalf
  // (RecordProduct)
  if (aX = nil) or (aX = fCmHalf) or fPlainLinear or not fUseGemm or not fUseCoopMat or (fGemmCm = nil) or
     not (aType in COOPMAT_TYPES) or (aRows < GEMM_ROWS) or (aRows > 65535) or
     (aIn < GEMM_CM_K) or (aIn mod GEMM_CM_K <> 0) or
     (aIn mod INFER_DTYPE_BLOCK[aType] <> 0) or
     not CmHalfReady(Int64(aRows) * aIn * 2) then
    exit;
  // a product recorded without a barrier may still read fCmHalf; from now on
  // it holds no input until HalfInputWritten
  fVk.BatchBarrier;
  fCmHalfX := nil;
  fCmHalfPendingOps := fVk.BatchOps;
  fCmHalfPendingX := aX;
  fCmHalfPendingRows := aRows;
  fCmHalfPendingIn := aIn;
  result := fCmHalf;
end;

procedure TInferVulkanBackend.HalfInputWritten(aX: TInferVkBuffer; aRows, aIn: PtrInt);
var
  pending: boolean;
  rows, ins: PtrInt;
begin
  pending := (aX <> nil) and (aX = fCmHalfPendingX) and
    (aRows = fCmHalfPendingRows) and (aIn = fCmHalfPendingIn) and (aRows >= 1) and
    (aIn >= 1);
  rows := fCmHalfPendingRows;
  ins := fCmHalfPendingIn;
  // one call per reservation, also when it raises
  fCmHalfPendingX := nil;
  fCmHalfPendingRows := 0;
  fCmHalfPendingIn := 0;
  if not pending then
    raise EInferVulkan.CreateUtf8('%.HalfInputWritten: % rows of % after ' +
      'HalfInputOf(% rows of %) for another or no buffer', [self, aRows, aIn,
      rows, ins]);
  // the writing kernel the one operation since HalfInputOf: anything else
  // might have written x after it
  if not fUseHalfWritten or (fVk.BatchOps <> fCmHalfPendingOps + 1) then
    exit;
  fCmHalfX := aX;
  fCmHalfRows := cardinal(aRows);
  fCmHalfIn := cardinal(aIn);
  fCmHalfOps := fVk.BatchOps;
  inc(fCmHalfFills);
end;

procedure TInferVulkanBackend.RecordProduct(pipe: TInferVkPipeline;
  const aBuffers: array of TInferVkBuffer; aOffset, aBytes: Int64;
  var aPush; gx, gy: cardinal; aBarrier, aSplit: boolean);
var
  push: TLinearPush absolute aPush;
  gp: TLinearPush;
  sp: TSplitSumPush;
  hp: TToHalfPush;
  s, i: integer;
  k: cardinal;
  n, groups: Int64;
  b: array[0..3] of TInferVkBuffer;
begin
  if length(aBuffers) <> 4 then
    raise EInferVulkan.CreateUtf8('%.RecordProduct: % buffers', [self, length(aBuffers)]);
  // y = x would also leave fCmHalf holding the old x as if it were current
  if aBuffers[3] = aBuffers[1] then
    raise EInferVulkan.CreateUtf8('%.RecordProduct: y is x', [self]);
  // fCmHalf (HalfInputOf gives it out) only as the half floats of x: a product
  // writing it would leave its key on the old x (Codex review)
  for i := 0 to 3 do
  begin
    if (fCmHalf <> nil) and (aBuffers[i] = fCmHalf) then
      raise EInferVulkan.CreateUtf8('%.RecordProduct: buffer % is the half ' +
        'input scratch', [self, i]);
    b[i] := aBuffers[i];
  end;
  // the activations in half floats: converted unless fCmHalf holds them and
  // nothing was recorded since (which could have written x)
  n := Int64(push.Rows) * push.InCount * 2;
  if (pipe = fGemmCm) and CmHalfReady(n) then
  begin
    if (fCmHalfX <> b[1]) or (fCmHalfRows <> push.Rows) or
       (fCmHalfIn <> push.InCount) or (fCmHalfOps <> fVk.BatchOps) then
    begin
      // a product recorded without a barrier may still read fCmHalf
      fVk.BatchBarrier;
      hp.N8 := cardinal(n shr 4);
      groups := (hp.N8 + 255) shr 8;
      if groups > 65535 then
        groups := 65535; // tohalf.comp loops over the values
      fVk.BatchDispatch(fToHalf, [b[1], fCmHalf], @hp, cardinal(groups), 1, 1, true);
      inc(fCmHalfConversions);
      fCmHalfX := b[1];
      fCmHalfRows := push.Rows;
      fCmHalfIn := push.InCount;
    end;
    pipe := fGemmCmHalf;
    b[1] := fCmHalf;
  end;
  s := 1;
  if aSplit and ((pipe = fGemmCm) or (pipe = fGemmCmHalf)) then
    s := CmSplits(push.InCount, push.Rows, push.OutCount, Int64(gx) * gy, k);
  if (s > 1) and (fCmPart = nil) then
    try
      fCmPart := TInferVkBuffer.Create(fVk, GEMM_CM_PART_BYTES, true);
    except
      on EInferVulkan do
      begin
        // no device memory left for the scratch: no split-K from now on, the
        // product as one dispatch (Codex review) - for the lifetime of the
        // backend; any other error of the device shows at the next submit
        fCmSplitGroups := 0;
        s := 1;
      end;
    end;
  if s <= 1 then
  begin
    fVk.BatchDispatchAt(pipe, b, [aOffset, 0, 0, 0], [aBytes, 0, 0, 0],
      @push, gx, gy, 1, aBarrier);
    if pipe = fGemmCmHalf then
      fCmHalfOps := fVk.BatchOps; // the product reads x through fCmHalf only
    exit;
  end;
  // the partial sums of each range into fCmPart, then their sum (and the
  // bias) into y
  inc(fCmSplitLinears);
  gp := push;
  gp.KSplit := k;
  gp.HasBias := 0; // the bias once, in splitsum.comp
  fVk.BatchDispatchAt(pipe, [b[0], b[1], fNoBias, fCmPart],
    [aOffset, 0, 0, 0], [aBytes, 0, 0, 0], @gp, gx, gy, s, true);
  if fCmFold and (push.HasBias = 0) then
  begin
    // RecordLinearParts: the next kernel sums them
    inc(fCmSplitFolds);
    fCmFoldSplits := s;
    if pipe = fGemmCmHalf then
      fCmHalfOps := fVk.BatchOps; // the product writes fCmPart, not x
    exit;
  end;
  n := Int64(push.Rows) * push.OutCount;
  sp.N := cardinal(n);
  sp.NOut := push.OutCount;
  sp.Splits := s;
  sp.HasBias := push.HasBias;
  sp.BiasOff := push.BiasOff;
  groups := (n + 255) shr 8;
  if groups > 65535 then
    groups := 65535; // splitsum.comp loops over the values
  fVk.BatchDispatch(fSplitSum, [fCmPart, b[2], b[3]], @sp, cardinal(groups),
    1, 1, true);
  if pipe = fGemmCmHalf then
    fCmHalfOps := fVk.BatchOps; // splitsum.comp writes y, not x
end;

function TInferVulkanBackend.RecordLinearParts(x: TInferVkBuffer; aRows,
  aIn: PtrInt; const w: TInferWeight; aOut: PtrInt; y: TInferVkBuffer;
  out aSplits: integer): TInferVkBuffer;
begin
  fCmFold := true;
  fCmFoldSplits := 1;
  try
    RecordLinear(x, aRows, aIn, w, aOut, y, true);
  finally
    fCmFold := false;
  end;
  aSplits := fCmFoldSplits;
  if aSplits > 1 then
    result := fCmPart
  else
    result := y;
end;

procedure TInferVulkanBackend.RecordLinearAt(x: TInferVkBuffer; aRows,
  aIn: PtrInt; aType: TInferDType; aWeight: TInferVkBuffer; aOffset: Int64;
  aOut: PtrInt; y: TInferVkBuffer; aBarrier: boolean; aBias: TInferVkBuffer;
  aBiasFirst: PtrInt);
var
  push: TLinearPush;
  gx, gy: cardinal;
  pipe: TInferVkPipeline;
  bytes: Int64;
  bias: TInferVkBuffer;
begin
  if not GpuLinear(aType, aIn) or (aRows < 1) or (aRows > 65535) or (aOut < 1) or
     (aWeight = nil) or (LinearPart(aType, aIn, aOut) < aOut) then
    raise EInferVulkan.CreateUtf8('%.RecordLinearAt: % rows of % % into %',
      [self, aRows, aIn, INFER_DTYPE_NAME[aType], aOut]);
  bytes := Int64(aOut) * (aIn div INFER_DTYPE_BLOCK[aType]) * INFER_DTYPE_SIZE[aType];
  if (aOffset < 0) or (aOffset > aWeight.Size) or (bytes > aWeight.Size - aOffset) then
    raise EInferVulkan.CreateUtf8('%.RecordLinearAt: % bytes at % of a buffer of %',
      [self, bytes, aOffset, aWeight.Size]);
  // the shaders read whole 4-byte words: the last one may reach up to 3 bytes
  // beyond the matrix (into the next one, or into the rounding of the buffer)
  bytes := (bytes + 3) and not Int64(3);
  if aOffset + bytes > aWeight.Size then
    bytes := aWeight.Size - aOffset;
  push.Rows := aRows;
  push.InCount := aIn;
  push.OutCount := aOut;
  push.DType := LINEAR_DTYPE[aType];
  push.HasBias := ord(aBias <> nil);
  push.BiasOff := 0;
  bias := fNoBias;
  if aBias <> nil then
  begin
    if (aBiasFirst < 0) or ((Int64(aBiasFirst) + aOut) * 4 > aBias.Size) then
      raise EInferVulkan.CreateUtf8('%.RecordLinearAt: % biases from % of a buffer ' +
        'of %', [self, aOut, aBiasFirst, aBias.Size]);
    push.BiasOff := aBiasFirst;
    bias := aBias;
  end;
  push.KSplit := 0;
  pipe := LinearShape(aType, aIn, aRows, aOut, gx, gy);
  RecordProduct(pipe, [aWeight, x, bias, y], aOffset, bytes, push, gx, gy, aBarrier,
    false);
end;

function TInferVulkanBackend.GpuLinearIds(aType: TInferDType; aIn: PtrInt;
  aWeight: TInferVkBuffer): boolean;
begin
  // the whole buffer in one binding - below MaxLinearBytes too, as LinearPart
  result := GpuLinear(aType, aIn) and ((aType <> idtF32) or (aIn and 7 = 0)) and
    (aWeight <> nil) and (aWeight.Size <= fVk.MaxStorageRange) and
    ((fMaxLinearBytes <= 0) or (aWeight.Size <= fMaxLinearBytes));
end;

procedure TInferVulkanBackend.RecordLinearIds(x: TInferVkBuffer; aIn: PtrInt;
  aType: TInferDType; aWeight: TInferVkBuffer; aStride: Int64; aOut: PtrInt;
  aIds: TInferVkBuffer; aSlots: PtrInt; aXPerSlot: boolean; y: TInferVkBuffer;
  aBarrier: boolean; aBias: TInferVkBuffer; aBase: Int64);
var
  push: TLinearIdsPush;
  pipe: TInferVkPipeline;
  n: PtrInt;
  bias: TInferVkBuffer;
begin
  // the byte address of a weight is a 32-bit value in the shader
  if not GpuLinearIds(aType, aIn, aWeight) or (aSlots < 1) or (aSlots > 65535) or
     (aOut < 1) or (aStride <= 0) or (aStride > aWeight.Size) or
     (aStride and 3 <> 0) or (aBase < 0) or (aBase >= aWeight.Size) or
     (aBase and 3 <> 0) or (aIds = nil) then
    raise EInferVulkan.CreateUtf8('%.RecordLinearIds: % slots of % % into %',
      [self, aSlots, aIn, INFER_DTYPE_NAME[aType], aOut]);
  // fCmHalf only as the half floats of x, as in RecordProduct (Codex review):
  // a product recorded without a barrier may still read it
  if (fCmHalf <> nil) and ((aWeight = fCmHalf) or (x = fCmHalf) or
     (aBias = fCmHalf) or (y = fCmHalf) or (aIds = fCmHalf)) then
    raise EInferVulkan.CreateUtf8('%.RecordLinearIds: a buffer is the half ' +
      'input scratch', [self]);
  push.Rows := 1;
  push.InCount := aIn;
  push.OutCount := aOut;
  push.DType := LINEAR_DTYPE[aType];
  push.HasBias := ord(aBias <> nil);
  push.Stride := aStride;
  push.XSlot := ord(aXPerSlot);
  push.Base := aBase;
  bias := fNoBias;
  if aBias <> nil then
    bias := aBias;
  if fUseSubgroups and (fLinear8IdsSg <> nil) then
    pipe := fLinear8IdsSg
  else
    pipe := fLinear8Ids;
  n := (aOut + 3) shr 2;
  if n > 65535 then
    n := 65535; // the shader loops over the features
  fVk.BatchDispatch(pipe, [aWeight, x, bias, y, aIds], @push, n, aSlots, 1,
    aBarrier);
end;

function TInferVulkanBackend.Weight(aData: pointer; aType: TInferDType;
  aBytes: Int64): TInferVkBuffer;
var
  i: PtrInt;
begin
  for i := 0 to fWeightCount - 1 do
    if (fWeightData[i] = aData) and (fWeightType[i] = aType) and
       (fWeightBytes[i] = aBytes) then
    begin
      result := fWeightBuffer[i];
      exit;
    end;
  result := TInferVkBuffer.Create(fVk, aBytes, true);
  try
    fVk.Upload(result, 0, aData, aBytes);
  except
    result.Free;
    raise;
  end;
  if fWeightCount = length(fWeightData) then
  begin
    i := NextGrow(fWeightCount);
    SetLength(fWeightData, i);
    SetLength(fWeightType, i);
    SetLength(fWeightBytes, i);
    SetLength(fWeightBuffer, i);
  end;
  fWeightData[fWeightCount] := aData;
  fWeightType[fWeightCount] := aType;
  fWeightBytes[fWeightCount] := aBytes;
  fWeightBuffer[fWeightCount] := result;
  inc(fWeightCount);
end;

function TInferVulkanBackend.Scratch(var aBuffer: TInferVkBuffer;
  aBytes: Int64): TInferVkBuffer;
var
  grown: Int64;
begin
  if (aBuffer = nil) or (aBuffer.Size < aBytes) then
  begin
    FreeAndNil(aBuffer);
    // 25 % more: a growing context does not reallocate on every token - but
    // never beyond what Run may bind (aBytes itself was checked by Linear)
    grown := aBytes + aBytes shr 2;
    if (grown + 3) and not Int64(3) > fVk.MaxStorageRange then // as allocated
      grown := aBytes;
    aBuffer := TInferVkBuffer.Create(fVk, grown, true);
  end;
  result := aBuffer;
end;

procedure TInferVulkanBackend.Linear(x: PSingleArray; aRows, aIn: PtrInt;
  const w: TInferWeight; aOut: PtrInt; bias: PSingleArray; y: PSingleArray);
var
  wbytes: Int64;
  wb, bb, xb, yb: TInferVkBuffer;
  push: TLinearPush;
  gx, gy: cardinal;
  pipe: TInferVkPipeline;
begin
  if (LINEAR_DTYPE[w.DType] = 0) or (aRows < 1) or (aRows > 65535) or
     (aIn < 1) or (aOut < 1) or (aIn mod INFER_DTYPE_BLOCK[w.DType] <> 0) then
  begin
    inherited Linear(x, aRows, aIn, w, aOut, bias, y);
    exit;
  end;
  wbytes := Int64(aOut) * (aIn div INFER_DTYPE_BLOCK[w.DType]) *
    INFER_DTYPE_SIZE[w.DType];
  // the sizes as allocated: whole 4-byte words (see TInferVkBuffer.Create)
  if ((wbytes + 3) and not Int64(3) > fVk.MaxStorageRange) or
     (Int64(aRows) * aIn * 4 > fVk.MaxStorageRange) or
     (Int64(aRows) * aOut * 4 > fVk.MaxStorageRange) or
     not fGpu.TryLock then
  begin
    inherited Linear(x, aRows, aIn, w, aOut, bias, y);
    exit;
  end;
  try
    wb := Weight(w.Data, w.DType, wbytes);
    if bias <> nil then
      bb := Weight(bias, idtF32, Int64(aOut) * 4)
    else
      bb := fNoBias;
    xb := Scratch(fX, Int64(aRows) * aIn * 4);
    yb := Scratch(fY, Int64(aRows) * aOut * 4);
    fVk.Upload(xb, 0, x, Int64(aRows) * aIn * 4);
    push.Rows := aRows;
    push.InCount := aIn;
    push.OutCount := aOut;
    push.BiasOff := 0;
    push.DType := LINEAR_DTYPE[w.DType];
    push.HasBias := ord(bias <> nil);
    push.KSplit := 0; // one dispatch: no split-K outside a batch
    pipe := LinearShape(w.DType, aIn, aRows, aOut, gx, gy);
    fVk.Run(pipe, [wb, xb, bb, yb], @push, gx, gy);
    fVk.Download(yb, 0, y, Int64(aRows) * aOut * 4);
    inc(fGpuLinears);
  finally
    fGpu.UnLock;
  end;
end;

end.
