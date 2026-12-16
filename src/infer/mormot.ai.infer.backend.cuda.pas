/// native inference engine - the CUDA backend: Linear on an NVIDIA GPU
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - backlog B3, slice C2: TInferCudaBackend is the fast CPU backend whose
//   Linear runs on a CUDA device for F32 and every GGUF block type the CPU
//   reads (Q8_0, Q4_0, Q5_0, Q5_1, Q4_K, Q6_K, MXFP4);
//   every other operation, every other weight type and every call while the
//   device is busy stay on the CPU (as TInferVulkanBackend)
// - weights and biases are uploaded once, on first use, and kept on the
//   device, keyed by their address, type and size: they must neither change
//   nor be freed while the backend lives, unless their owner forgets them
//   first (ForgetWeights for an address range - a TDecoderModel does it for
//   its own in its destructor; a temporary bias would be served stale from
//   its reused address) - ClearWeights forgets them all
// - activations go up and results come down on every call, and each call
//   waits for the device: a correctness step, the forward pass on the device
//   comes with slice C4
// - arithmetic: the weights dequantized in float, as InferRowToF32 does, times
//   F32 activations, summed in another order than the CPU - a tolerance
unit mormot.ai.infer.backend.cuda;

{
  *****************************************************************************

    - TInferCudaBackend: TInferCpuFastBackend with Linear on a CUDA device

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
  mormot.ai.infer.cuda;

type
  /// one product of TInferCudaBackend.EnqueueLinears: [rows, Out] floats of
  // x * W^T (+ Bias) into Y
  TInferCuSide = record
    W: TInferWeight;
    Out: PtrInt;
    Y: TInferCuBuffer;
    Bias: PSingleArray;
  end;

  /// the fast CPU backend with Linear on a CUDA device
  TInferCudaBackend = class(TInferCpuFastBackend)
  protected
    fCu: TInferCuda;
    // the kernels of tools/cuda/linear.cu and mma.cu (PTX_MMA80 on compute
    // capability 8 and newer: fMmaK16)
    fLinearModule, fMmaModule: TInferCuModule;
    fLinear, fLinear8, fGemm8, fLinear8Ids: TCuHandle;
    fGemmMma, fGemmMmaH, fGemmMmaG, fToHalf, fSplitSum: TCuHandle;
    // matvec8 with 1 or 2 features per warp, per LINEAR_DTYPE (2 Q8_0, 3 Q4_K,
    // 4 Q6_K, 5 Q5_0, 7 Q4_0, 8 Q5_1; none for 6 MXFP4)
    fMatvec8: array[1..2, 2..8] of TCuHandle;
    fFastLinear, fUseMatvec, fUseMma: boolean;
    fMmaLinears, fMmaSplitLinears, fMmaSideLaunches: Int64;
    fMmaSplitBlocks, fMmaSplitMinK: integer;
    // the partial sums of split-K: MMA_PART_BYTES, made on first use and
    // kept (never freed while an enqueued product may still use it)
    fMmaPart: TInferCuBuffer;
    // the activations of gemmmmah in half floats (UseMmaHalf): fMmaHalf
    // (MMA_HALF_BYTES, made on first use and kept) holds those of the
    // fMmaHalfRows x fMmaHalfIn input at fMmaHalfX while fCu.Ops stays
    // fMmaHalfOps (no call since could have written x); fMmaHalfX 0: none
    fMmaHalf: TInferCuBuffer;
    fMmaHalfX: TCuDevicePtr;
    fMmaHalfRows, fMmaHalfIn: cardinal;
    fMmaHalfOps: PtrUInt;
    fMmaHalfConversions: Int64;
    fUseMmaHalf, fUseMmaSide, fMmaK16: boolean;
    fMatvecPairsFrom: PtrInt;
    fGpu: TLightLock;
    // the weight cache: parallel arrays, searched linearly (a model has a few
    // hundred matrices)
    fWeightData: array of pointer;
    fWeightType: array of TInferDType;
    fWeightBytes: TInt64DynArray;
    fWeightBuffer: array of TInferCuBuffer;
    fWeightCount: PtrInt;
    fX, fY: TInferCuBuffer;
    fGpuLinears: Int64;
    fWeightEpoch: integer;
    function Weight(aData: pointer; aType: TInferDType;
      aBytes: Int64): TInferCuBuffer;
    function Scratch(var aBuffer: TInferCuBuffer; aBytes: Int64): TInferCuBuffer;
    // the kernel and grid of a Linear: gemmmma (UseMma, MMA_TYPES) or gemm8
    // for GEMM_ROWS rows or more,
    // matvec8 for one row of MATVEC_TYPES when UseMatvec (Q4_K only at
    // a weight address aWeight that is a multiple of 16: it reads 16-byte
    // words), linear8 when the inputs allow, linear otherwise
    procedure LinearShape(aType: TInferDType; aIn, aRows, aOut: PtrInt;
      aWeight: TCuDevicePtr; out aKernel: TCuHandle; out aX, aY, aBlock: cardinal);
    // true when LinearShape gives the product gemmmma
    function IsMma(aType: TInferDType; aIn, aRows: PtrInt;
      aWeight: TCuDevicePtr): boolean;
    // split-K of gemmmma: how many input ranges (of aK inputs, the last one
    // shorter) for a product of aBlocks blocks - 1 (aK 0): not split
    function MmaSplits(aIn, aRows, aOut: PtrInt; aBlocks: Int64;
      out aK: cardinal): integer;
    // true when a gemmmma product may read its aBytes of activations in half
    // floats from fMmaHalf: UseMmaHalf, within MMA_HALF_BYTES, the scratch
    // made (not during a capture; none on the device: UseMmaHalf false)
    function MmaHalfReady(aBytes: Int64): boolean;
    // true when a gemmmma product reads the aRows x aIn activations at px in
    // half floats from fMmaHalf (MmaHalfReady): enqueues tohalf unless
    // fMmaHalf holds them since aOps (the count before the product), its two
    // counts added to aOwn
    function MmaHalfInput(px: TCuDevicePtr; aRows, aIn: cardinal; aOps: PtrUInt;
      var aOwn: PtrUInt): boolean;
    // the kernels of mma.cu: PTX_MMA80 (aK16) or PTX_MMA
    procedure LoadMma(aK16: boolean);
    procedure SetMmaK16(aValue: boolean);
    // after a product on fMmaHalf: it holds the half floats of the aRows x
    // aIn input at aX (0: the product did not read them) - when Ops is aOps,
    // the count before the product plus its own calls
    procedure MmaHalfKeep(aX: TCuDevicePtr; aRows, aIn: cardinal;
      aOps: PtrUInt);
    // raise EInferCuda when the [aRows, aOut] floats at py overlap the
    // [aRows, aIn] at px
    procedure CheckOverlap(px, py: TCuDevicePtr; aRows, aIn, aOut: PtrInt);
    // raise EInferCuda when x or y is nil or smaller than [aRows, aIn] /
    // [aRows, aOut] floats, or y a buffer of the weight cache
    procedure CheckBuffers(x, y: TInferCuBuffer; aRows, aIn, aOut: PtrInt);
    // raise EInferCuda when the aYBytes at py overlap the [aOut, aIn] weights
    // of aType at pw or the [aOut] bias at pb (0: none) - weights of
    // EnqueueLinearAt in a buffer of the caller's that is also y
    procedure CheckOverlapWeights(py: TCuDevicePtr; aYBytes: Int64;
      pw, pb: TCuDevicePtr; aType: TInferDType; aIn, aOut: PtrInt);
    // y = x * w^T (+ the bias at pb when hasBias) at the device addresses:
    // the kernel of LinearShape, enqueued or launched (and waited for); a
    // split gemmmma writes its partial sums to fMmaPart, then splitsum
    // adds them (and the bias) into y
    procedure RunLinear(aEnqueue: boolean; aType: TInferDType; aIn, aRows,
      aOut: PtrInt; pw, px, pb, py: TCuDevicePtr; hasBias: cardinal);
  public
    /// the CPU part as TInferCpuFastBackend.Create, plus the CUDA device
    // (TInferCuda.Create: raises EInferCuda without one)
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
    /// true when Linear runs weights of aType with aIn inputs on the device
    function GpuLinear(aType: TInferDType; aIn: PtrInt): boolean;
    /// take the device for a sequence of enqueued operations (a forward pass
    // on the GPU): Linear computes on the CPU meanwhile
    procedure GpuLock;
    procedure GpuUnLock;
    /// the device copy of a weight (uploaded on first use) - GpuLock held
    // - the buffer of the cache itself: a product refuses it as y (raises
    // EInferCuda before anything is uploaded or enqueued)
    function DeviceWeight(aData: pointer; aType: TInferDType;
      aBytes: Int64): TInferCuBuffer;
    /// enqueue y = x * w^T (+ aBias), the weights from the cache - GpuLock
    // held; x and y are [aRows, aIn] and [aRows, aOut] at offset 0, in two
    // buffers (y over x, an x or y too small or y a buffer of the weight
    // cache raise EInferCuda before anything is uploaded, also in
    // EnqueueLinearAt and EnqueueLinears); no wait
    // - aBias ([aOut] floats) from the cache too: upload it beforehand
    // (DeviceWeight) when the call is captured into a graph
    procedure EnqueueLinear(x: TInferCuBuffer; aRows, aIn: PtrInt;
      const w: TInferWeight; aOut: PtrInt; y: TInferCuBuffer;
      aBias: PSingleArray = nil);
    /// the same with weights of aType already on the device at aWeight - e.g.
    // one expert inside the buffer of all experts of a layer (DeviceWeight of
    // the whole tensor, then an offset); aRows up to 65535; aBias: a device
    // address of [aOut] floats, or 0
    procedure EnqueueLinearAt(x: TInferCuBuffer; aRows, aIn: PtrInt;
      aType: TInferDType; aWeight: TCuDevicePtr; aOut: PtrInt; y: TInferCuBuffer;
      aBias: TCuDevicePtr = 0);
    /// enqueue the products of aSides (the first aCount, -1: all) on the same
    // x as EnqueueLinear does each - GpuLock held; no y over x nor over
    // another y, every buffer as EnqueueLinear checks it (raises EInferCuda
    // before anything is uploaded)
    // - two or three products on the tensor cores, reading x in half floats
    // (UseMmaHalf, UseMmaSide, within MMA_HALF_BYTES), whose blocks together
    // reach MmaSplitBlocks run side by side in one launch (gemmmmag: queries,
    // keys and values; gate and up), never split - the sums of each the bits
    // of the product alone unsplit; otherwise one after another, each split
    // on its own blocks as EnqueueLinear does
    procedure EnqueueLinears(x: TInferCuBuffer; aRows, aIn: PtrInt;
      const aSides: array of TInferCuSide; aCount: PtrInt = -1);
    /// true when EnqueueLinearIds runs weights of aType with aIn inputs (the
    // form of linear8: any block type, F32 with aIn a multiple of 8)
    function GpuLinearIds(aType: TInferDType; aIn: PtrInt): boolean;
    /// enqueue one token row through aSlots experts chosen on the device:
    // slot s reads its expert id from aIds[s] (int32 at a device address), the
    // expert's [aOut, aIn] matrix of aType at aWeight + id * aStride bytes (the
    // experts of a layer in one buffer); x is row s of x when aXPerSlot, else
    // row 0; y receives row s - linear8ids, the arithmetic of linear8
    // - aBias: a device address of [experts, aOut] floats (row id added), or 0
    // - an x or y too small or nil, y over x, or y a buffer of the weight
    // cache raise EInferCuda before anything is enqueued; y over the memory
    // of aWeight, aBias or aIds is the caller's to avoid (not checked)
    procedure EnqueueLinearIds(x: TInferCuBuffer; aIn: PtrInt; aType: TInferDType;
      aWeight: TCuDevicePtr; aStride: Int64; aOut: PtrInt; aIds: TCuDevicePtr;
      aSlots: PtrInt; aXPerSlot: boolean; y: TInferCuBuffer;
      aBias: TCuDevicePtr = 0);
    /// the device context
    property Cuda: TInferCuda read fCu;
    /// how many Linear calls ran on the device
    property GpuLinears: Int64 read fGpuLinears;
    /// incremented by ClearWeights: a holder of uploaded weights uploads again
    property WeightEpoch: integer read fWeightEpoch;
    /// the fast kernels of tools/cuda/linear.cu (linear8, matvec8, gemm8) - default
    // true; false: the plain linear kernel only (the tests compare both)
    property FastLinear: boolean read fFastLinear write fFastLinear;
    /// products of GEMM_ROWS rows or more on the tensor cores (gemmmma,
    // backlog B31 P3): the activations and the dequantized weights rounded
    // to half floats, their products summed in float - default true (with
    // FastLinear); for Q8_0, Q4_0, Q5_0, Q5_1, Q4_K and Q6_K as on Vulkan
    // (F32 stays exact on gemm8; MXFP4 scales may leave the half-float range)
    // - as on the matrix units of Vulkan, an activation or a dequantized
    // weight that rounds past the largest half float (65504) becomes infinite
    // there, where gemm8 keeps it: e.g. a Q8_0 block of scale 1024 with a
    // quant of 64 (65536)
    property UseMma: boolean read fUseMma write fUseMma;
    /// how many products LinearShape gave gemmmma (enqueued or launched)
    property MmaLinears: Int64 read fMmaLinears;
    /// split-K on the tensor cores (as CmSplitGroups on Vulkan): the budget
    // of blocks (MMA_SPLIT_BLOCKS) - a gemmmma product of n blocks cuts its
    // inputs into MmaSplitBlocks div n ranges at most, whose partial sums
    // splitsum adds in a fixed order: a matrix of few outputs then fills
    // the GPU; 0: never split (set when the device had no memory for the
    // scratch of 32 MiB)
    property MmaSplitBlocks: integer read fMmaSplitBlocks write fMmaSplitBlocks;
    /// the inputs of one such range at least (MMA_SPLIT_MIN_K)
    property MmaSplitMinK: integer read fMmaSplitMinK write fMmaSplitMinK;
    /// how many gemmmma products were split
    property MmaSplitLinears: Int64 read fMmaSplitLinears;
    /// how many launches of EnqueueLinears ran products side by side
    // (gemmmmag)
    property MmaSideLaunches: Int64 read fMmaSideLaunches;
    /// EnqueueLinears runs products side by side where it may - default
    // true; false: one after another, for comparisons
    property UseMmaSide: boolean read fUseMmaSide write fUseMmaSide;
    /// the products on the tensor cores read their activations in half
    // floats, converted once per input by tohalf (tools/cuda/mma.cu; as
    // tohalf.comp on Vulkan): products on the same input one after another
    // (queries, keys and values; gate and up) convert it once - default
    // true; the sums are the same bits (the same rounding, done once);
    // false: every product converts its tiles itself, for comparisons
    // - an input of more than MMA_HALF_BYTES in half floats stays in floats,
    // as does a product captured into a graph before the scratch was made
    property UseMmaHalf: boolean read fUseMmaHalf write fUseMmaHalf;
    /// how many inputs tohalf converted - for tests
    property MmaHalfConversions: Int64 read fMmaHalfConversions;
    /// true when gemmmma runs mma.sync m16n8k16 (PTX_MMA80), false m16n8k8
    // (PTX_MMA) - by default true from compute capability 8 on; false loads
    // the kernels of compute 7.5 on any device, for comparisons (true stays
    // false below compute 8)
    // - waits for the kernels enqueued; raises during a capture and while
    // the device is taken (GpuLock, also by this thread); not while a graph
    // captured before is still launched (its kernels are unloaded)
    property MmaK16: boolean read fMmaK16 write SetMmaK16;
    /// one row of Q8_0, Q4_0, Q5_0, Q5_1, Q4_K or Q6_K weights (decoding)
    // through matvec8
    // instead of linear8 - default true (with FastLinear; backlog B20)
    property UseMatvec: boolean read fUseMatvec write fUseMatvec;
    /// from how many output features on matvec8 computes two features per
    // warp - default MATVEC_PAIRS; MaxInt: never
    property MatvecPairsFrom: PtrInt read fMatvecPairsFrom write fMatvecPairsFrom;
  end;

/// a TInferCuSide of these fields
function InferCuSide(const w: TInferWeight; aOut: PtrInt; y: TInferCuBuffer;
  aBias: PSingleArray = nil): TInferCuSide;


implementation

const
  /// the dtype parameter of tools/cuda/linear.cu
  // - Unknown, F32, F16, BF16, I32, I64, U8, I8, Q8_0, Q4_0, Q4_K, Q6_K, Q5_0,
  // MXFP4, Q5_1;
  // 0 = CPU
  LINEAR_DTYPE: array[TInferDType] of cardinal = (
    0, 1, 0, 0, 0, 0, 0, 0, 2, 7, 3, 4, 5, 6, 8);

  /// the threads of a block of linear, linear8 and matvec8 in tools/cuda/linear.cu
  LINEAR_BLOCK = 128;
  /// the threads of a gemm8 block (a tile of 64 rows x 64 features), and of
  // a gemmmma block (128 rows x 64 features, 8 warps)
  GEMM_BLOCK = 256;
  /// from this many rows on a Linear runs gemm8 (as GEMM_ROWS on Vulkan)
  GEMM_ROWS = 16;
  /// from how many output features matvec8 takes two per warp (as
  // MATVEC_PAIRS_NVIDIA on Vulkan)
  MATVEC_PAIRS = 4096;
  /// the kernels of matvec8 per features and LINEAR_DTYPE
  MATVEC8_NAME: array[1..2, 2..8] of RawUtf8 = (
    ('matvec8q8', 'matvec8q4k', 'matvec8q6k', 'matvec8q50', '', 'matvec8q40',
     'matvec8q51'),
    ('matvec8q8f2', 'matvec8q4kf2', 'matvec8q6kf2', 'matvec8q50f2', '',
     'matvec8q40f2', 'matvec8q51f2'));
  /// the weight types matvec8 takes (backlog B20; B16/B2: the 32-value
  // blocks Q4_0, Q5_0, Q5_1 since 7b)
  MATVEC_TYPES = [idtQ8_0, idtQ4_0, idtQ5_0, idtQ5_1, idtQ4_K, idtQ6_K];
  /// the weight types gemmmma takes (UseMma, backlog B31 P3): those of the
  // matrix units on Vulkan (COOPMAT_TYPES)
  MMA_TYPES = MATVEC_TYPES;
  /// the inputs of a step of gemmmma (MM_K in tools/cuda/mma.cu)
  MMA_K = 32;
  /// split-K of gemmmma (MmaSplitBlocks, MmaSplitMinK): the minimum range and
  // the budget of Vulkan (GEMM_CM_SPLIT_MIN_K, 256 groups) - on an RTX 5090
  // the products of Qwen3-0.6B Q8_0 (linear-bench, mma.sync m16n8k16 on half
  // activations) took 6.02 / 9.52 / 16.1 ms for 512 / 1024 / 2048 rows with
  // 256 blocks, 6.02 / 10.16 / 16.96 ms with 1024 (the budget of the m16n8k8
  // kernel on float activations, which needed it at 512 rows) and 9.54 /
  // 10.85 / 16.09 ms unsplit (2026-12-15)
  MMA_SPLIT_BLOCKS = 256;
  MMA_SPLIT_MIN_K = 256;
  /// the scratch of the partial sums: splits * rows * outputs floats at most
  MMA_PART_BYTES = 32 shl 20;
  /// the scratch of the activations in half floats (UseMmaHalf): rows *
  // inputs * 2 bytes at most - 2048 rows of 8192 inputs
  MMA_HALF_BYTES = 32 shl 20;


function InferCuSide(const w: TInferWeight; aOut: PtrInt; y: TInferCuBuffer;
  aBias: PSingleArray): TInferCuSide;
begin
  result.W := w;
  result.Out := aOut;
  result.Y := y;
  result.Bias := aBias;
end;


type
  /// a buffer of the weight cache (TInferCudaBackend.Weight): CheckBuffers
  // refuses it as y
  TInferCuWeightBuffer = class(TInferCuBuffer);


{ TInferCudaBackend }

constructor TInferCudaBackend.Create(aThreads: integer);
var
  f, i: PtrInt;
begin
  inherited Create(aThreads);
  fCu := TInferCuda.Create;
  fLinearModule := TInferCuModule.Create(fCu, @PTX_LINEAR);
  fLinear := fLinearModule.Kernel('linear');
  fLinear8 := fLinearModule.Kernel('linear8');
  fGemm8 := fLinearModule.Kernel('gemm8');
  fLinear8Ids := fLinearModule.Kernel('linear8ids');
  // mma.sync m16n8k16 from compute capability 8 on (Ampere): half the
  // instructions of m16n8k8 per input
  LoadMma(fCu.ComputeMajor >= 8);
  for f := low(fMatvec8) to high(fMatvec8) do
    for i := low(fMatvec8[f]) to high(fMatvec8[f]) do
      if MATVEC8_NAME[f, i] <> '' then
        fMatvec8[f, i] := fLinearModule.Kernel(MATVEC8_NAME[f, i]);
  fFastLinear := true;
  fUseMatvec := true;
  fUseMma := true;
  fUseMmaHalf := true;
  fUseMmaSide := true;
  fMmaSplitBlocks := MMA_SPLIT_BLOCKS;
  fMmaSplitMinK := MMA_SPLIT_MIN_K;
  fMatvecPairsFrom := MATVEC_PAIRS;
end;

procedure TInferCudaBackend.LinearShape(aType: TInferDType; aIn, aRows,
  aOut: PtrInt; aWeight: TCuDevicePtr; out aKernel: TCuHandle;
  out aX, aY, aBlock: cardinal);
var
  f: PtrInt;
  whole: boolean;
begin
  // the fast kernels read the weights as 32-bit words from a 4-aligned
  // address; EnqueueLinearAt may name any one (a Q4_0 matrix behind an odd
  // number of 18-byte blocks starts 2-aligned only, review B2): the plain
  // kernel then, which reads bytes
  whole := aWeight and 3 = 0;
  if IsMma(aType, aIn, aRows, aWeight) then
  begin
    // 128 rows x 64 features per block, on the tensor cores
    aKernel := fGemmMma;
    aX := (aOut + 63) shr 6;
    aY := (aRows + 127) shr 7;
    aBlock := GEMM_BLOCK;
    inc(fMmaLinears);
  end
  else if fFastLinear and whole and (aRows >= GEMM_ROWS) and (aIn and 31 = 0) then
  begin
    // 64 rows x 64 features per block
    aKernel := fGemm8;
    aX := (aOut + 63) shr 6;
    aY := (aRows + 63) shr 6;
    aBlock := GEMM_BLOCK;
  end
  else if fFastLinear and whole and fUseMatvec and (aRows = 1) and
          (aType in MATVEC_TYPES) and
          ((aType <> idtQ4_K) or (aWeight and 15 = 0)) then
  begin
    // f features per warp, 4 warps per block
    f := 1;
    if aOut >= fMatvecPairsFrom then
      f := 2;
    aKernel := fMatvec8[f, LINEAR_DTYPE[aType]];
    aX := (aOut + 4 * f - 1) div (4 * f);
    aY := 1;
    aBlock := LINEAR_BLOCK;
  end
  else if fFastLinear and whole and ((aType <> idtF32) or (aIn and 7 = 0)) then
  begin
    // 8 weights per step: every block type qualifies, F32 when aIn allows;
    // 4 features (one per warp) x 8 rows per block
    aKernel := fLinear8;
    aX := (aOut + 3) shr 2;
    aY := (aRows + 7) shr 3;
    aBlock := LINEAR_BLOCK;
  end
  else
  begin
    aKernel := fLinear;
    aX := aOut;
    aY := aRows;
    aBlock := LINEAR_BLOCK;
  end;
end;

function TInferCudaBackend.IsMma(aType: TInferDType; aIn, aRows: PtrInt;
  aWeight: TCuDevicePtr): boolean;
begin
  result := fFastLinear and (aWeight and 3 = 0) and fUseMma and
    (aRows >= GEMM_ROWS) and (aIn and 31 = 0) and (aType in MMA_TYPES);
end;

function TInferCudaBackend.MmaSplits(aIn, aRows, aOut: PtrInt; aBlocks: Int64;
  out aK: cardinal): integer;
var
  s, most: Int64;
  k: PtrInt;
begin
  result := 1;
  aK := 0;
  // no scratch made during a capture: a graph splits once a product outside
  // one made it (the graphs of the models have single rows: no gemmmma)
  if (aBlocks < 1) or (fMmaSplitBlocks <= 0) or (aBlocks >= fMmaSplitBlocks) or
     (fCu.Capturing and (fMmaPart = nil)) then
    exit;
  s := fMmaSplitBlocks div aBlocks; // rounded down, as CmSplits
  // ranges of MmaSplitMinK inputs or more
  if fMmaSplitMinK > MMA_K then
    most := aIn div fMmaSplitMinK
  else
    most := aIn div MMA_K;
  if s > most then
    s := most;
  // the partial sums within fMmaPart; the grid along z: at most 65535
  most := MMA_PART_BYTES div (Int64(aRows) * aOut * 4);
  if s > most then
    s := most;
  if s > 65535 then
    s := 65535;
  if s <= 1 then
    exit;
  // whole steps of MMA_K per range, the last one shorter
  k := (aIn + s - 1) div s;
  k := (k + MMA_K - 1) div MMA_K * MMA_K;
  s := (aIn + k - 1) div k;
  if s <= 1 then
    exit;
  result := s;
  aK := k;
end;

procedure TInferCudaBackend.LoadMma(aK16: boolean);
var
  m: TInferCuModule;
  g, h, gg, c, s: TCuHandle;
begin
  // the new module and its kernels first: when one fails, the old ones stay
  if aK16 then
    m := TInferCuModule.Create(fCu, @PTX_MMA80)
  else
    m := TInferCuModule.Create(fCu, @PTX_MMA);
  try
    g := m.Kernel('gemmmma');
    h := m.Kernel('gemmmmah');
    gg := m.Kernel('gemmmmag');
    c := m.Kernel('tohalf');
    s := m.Kernel('splitsum');
  except
    m.Free;
    raise;
  end;
  FreeAndNil(fMmaModule);
  fMmaModule := m;
  fGemmMma := g;
  fGemmMmaH := h;
  fGemmMmaG := gg;
  fToHalf := c;
  fSplitSum := s;
  fMmaK16 := aK16;
  fMmaHalfX := 0; // other kernels: convert again
end;

procedure TInferCudaBackend.SetMmaK16(aValue: boolean);
begin
  aValue := aValue and (fCu.ComputeMajor >= 8);
  if aValue = fMmaK16 then
    exit;
  // not while a product may be between LinearShape and its launch
  if not fGpu.TryLock then
    raise EInferCuda.CreateUtf8('%.MmaK16 set with the device in use (GpuLock)',
      [self]);
  try
    if fCu.Capturing then
      raise EInferCuda.CreateUtf8('%.MmaK16 set during a capture', [self]);
    fCu.Synchronize; // no kernel of the module still enqueued
    LoadMma(aValue);
  finally
    fGpu.UnLock;
  end;
end;

function TInferCudaBackend.MmaHalfReady(aBytes: Int64): boolean;
begin
  result := false;
  if not fUseMmaHalf or (aBytes > MMA_HALF_BYTES) then
    exit;
  if fMmaHalf = nil then
  begin
    // no scratch made during a capture (as fMmaPart)
    if fCu.Capturing then
      exit;
    try
      fMmaHalf := TInferCuBuffer.Create(fCu, MMA_HALF_BYTES);
    except
      on E: EInferCuda do
      begin
        // no device memory left: the products convert their tiles
        // themselves until UseMmaHalf is set again
        if E.CuResult <> CUDA_ERROR_OUT_OF_MEMORY then
          raise;
        fUseMmaHalf := false;
        exit;
      end;
    end;
  end;
  result := true;
end;

function TInferCudaBackend.MmaHalfInput(px: TCuDevicePtr; aRows, aIn: cardinal;
  aOps: PtrUInt; var aOwn: PtrUInt): boolean;
var
  ph: TCuDevicePtr;
  n8, gh: cardinal;
begin
  result := MmaHalfReady(Int64(aRows) * aIn * 2);
  if not result or ((fMmaHalfX = px) and (fMmaHalfRows = aRows) and
     (fMmaHalfIn = aIn) and (fMmaHalfOps = aOps)) then
    exit;
  fMmaHalfX := 0; // unknown until the product is enqueued
  ph := fMmaHalf.Ptr;
  n8 := (aRows * aIn) shr 3; // aIn a multiple of 32 (IsMma), within MMA_HALF_BYTES
  gh := (n8 + LINEAR_BLOCK - 1) div LINEAR_BLOCK;
  if gh > 65535 then
    gh := 65535; // the blocks loop over the values
  fCu.Enqueue(fToHalf, [@px, @ph, @n8], gh, LINEAR_BLOCK);
  inc(aOwn, 2); // TInferCuda.Ops counts a call twice
  inc(fMmaHalfConversions);
end;

function Overlaps(a: TCuDevicePtr; aBytes: Int64; b: TCuDevicePtr;
  bBytes: Int64): boolean;
begin
  result := (a < b + TCuDevicePtr(bBytes)) and (b < a + TCuDevicePtr(aBytes));
end;

function WeightBytes(aType: TInferDType; aIn, aOut: PtrInt): Int64;
begin
  result := Int64(aOut) * (aIn div INFER_DTYPE_BLOCK[aType]) * INFER_DTYPE_SIZE[aType];
end;

procedure TInferCudaBackend.CheckOverlap(px, py: TCuDevicePtr; aRows, aIn,
  aOut: PtrInt);
begin
  // y over x: the blocks of one product would read inputs others overwrite
  if Overlaps(py, Int64(aRows) * aOut * 4, px, Int64(aRows) * aIn * 4) then
    raise EInferCuda.CreateUtf8('%.Linear: y overlaps x', [self]);
end;

procedure TInferCudaBackend.CheckBuffers(x, y: TInferCuBuffer; aRows, aIn,
  aOut: PtrInt);
begin
  if (x = nil) or (y = nil) or (x.Size < Int64(aRows) * aIn * 4) or
     (y.Size < Int64(aRows) * aOut * 4) then
    raise EInferCuda.CreateUtf8('%.Linear: % rows of % into % beyond x or y',
      [self, aRows, aIn, aOut]);
  // a buffer of the weight cache is never written: another product (of
  // this call or a later one) may read it
  if y is TInferCuWeightBuffer then
    raise EInferCuda.CreateUtf8('%.Linear: y is a weight of the cache', [self]);
end;

procedure TInferCudaBackend.CheckOverlapWeights(py: TCuDevicePtr; aYBytes: Int64;
  pw, pb: TCuDevicePtr; aType: TInferDType; aIn, aOut: PtrInt);
begin
  // the same with the weights and the bias: never written by a product
  if Overlaps(py, aYBytes, pw, WeightBytes(aType, aIn, aOut)) or
     ((pb <> 0) and Overlaps(py, aYBytes, pb, Int64(aOut) * 4)) then
    raise EInferCuda.CreateUtf8('%.Linear: y overlaps the weights or the bias',
      [self]);
end;

procedure TInferCudaBackend.RunLinear(aEnqueue: boolean; aType: TInferDType;
  aIn, aRows, aOut: PtrInt; pw, px, pb, py: TCuDevicePtr; hasBias: cardinal);
var
  rows, nin, nout, dtype, gx, gy, block, ksplit, splits, n, noBias: cardinal;
  kernel: TCuHandle;
  part, halfX: TCuDevicePtr;
  ops, own: PtrUInt;
begin
  CheckOverlap(px, py, aRows, aIn, aOut);
  if hasBias = 0 then
    CheckOverlapWeights(py, Int64(aRows) * aOut * 4, pw, 0, aType, aIn, aOut)
  else
    CheckOverlapWeights(py, Int64(aRows) * aOut * 4, pw, pb, aType, aIn, aOut);
  rows := aRows;
  nin := aIn;
  nout := aOut;
  dtype := LINEAR_DTYPE[aType];
  LinearShape(aType, aIn, aRows, aOut, pw, kernel, gx, gy, block);
  ksplit := 0; // gemmmma: all inputs
  splits := 1;
  if kernel = fGemmMma then
    splits := MmaSplits(aIn, aRows, aOut, Int64(gx) * gy, ksplit);
  if (splits > 1) and (fMmaPart = nil) then
    try
      fMmaPart := TInferCuBuffer.Create(fCu, MMA_PART_BYTES);
    except
      on E: EInferCuda do
      begin
        // no device memory left for the scratch: no split-K until
        // MmaSplitBlocks is set again, the product in one launch (as on
        // Vulkan, Codex review); any other failure of the device goes on
        if E.CuResult <> CUDA_ERROR_OUT_OF_MEMORY then
          raise;
        fMmaSplitBlocks := 0;
        splits := 1;
        ksplit := 0;
      end;
    end;
  // the activations in half floats (UseMmaHalf): converted by tohalf unless
  // fMmaHalf holds those of px and no call since could have written them;
  // in stream order before the product
  // - ops: the calls of every thread and instance before, own: those of
  // this product - fMmaHalf is kept only when no other call came in between
  halfX := 0;
  own := 0;
  ops := fCu.Ops;
  if (kernel = fGemmMma) and MmaHalfInput(px, rows, nin, ops, own) then
  begin
    halfX := px;
    kernel := fGemmMmaH;
    px := fMmaHalf.Ptr;
  end;
  if splits <= 1 then
  begin
    // gemmmma and gemmmmah alone have the ksplit parameter
    if (kernel <> fGemmMma) and (kernel <> fGemmMmaH) then
      if aEnqueue then
        fCu.Enqueue(kernel, [@pw, @px, @pb, @py, @rows, @nin, @nout, @dtype,
          @hasBias], gx, block, gy)
      else
        fCu.Launch(kernel, [@pw, @px, @pb, @py, @rows, @nin, @nout, @dtype,
          @hasBias], gx, block, gy)
    else if aEnqueue then
      fCu.Enqueue(kernel, [@pw, @px, @pb, @py, @rows, @nin, @nout, @dtype,
        @hasBias, @ksplit], gx, block, gy)
    else
      fCu.Launch(kernel, [@pw, @px, @pb, @py, @rows, @nin, @nout, @dtype,
        @hasBias, @ksplit], gx, block, gy);
    MmaHalfKeep(halfX, rows, nin, ops + own + 2);
    exit;
  end;
  // the partial sums of each range into fMmaPart (grid z), then their sum
  // and the bias into y - stream order: the next product writes fMmaPart
  // after splitsum read it
  part := fMmaPart.Ptr;
  noBias := 0;
  n := rows * nout; // splits * n floats within MMA_PART_BYTES (MmaSplits)
  fCu.Enqueue(kernel, [@pw, @px, @pb, @part, @rows, @nin, @nout, @dtype,
    @noBias, @ksplit], gx, block, gy, splits);
  gx := (n + LINEAR_BLOCK - 1) div LINEAR_BLOCK;
  if gx > 65535 then
    gx := 65535; // the blocks loop over the values
  if aEnqueue then
    fCu.Enqueue(fSplitSum, [@part, @pb, @py, @n, @nout, @splits, @hasBias],
      gx, LINEAR_BLOCK)
  else
    fCu.Launch(fSplitSum, [@part, @pb, @py, @n, @nout, @splits, @hasBias],
      gx, LINEAR_BLOCK);
  inc(fMmaSplitLinears);
  MmaHalfKeep(halfX, rows, nin, ops + own + 4); // the product and splitsum
end;

procedure TInferCudaBackend.MmaHalfKeep(aX: TCuDevicePtr; aRows, aIn: cardinal;
  aOps: PtrUInt);
begin
  if aX = 0 then
    exit; // not converted: what fMmaHalf holds is unchanged
  if fCu.Ops <> aOps then
  begin
    // another call came in between (another thread or instance): it may
    // have written x
    fMmaHalfX := 0;
    exit;
  end;
  fMmaHalfX := aX;
  fMmaHalfRows := aRows;
  fMmaHalfIn := aIn;
  fMmaHalfOps := aOps;
end;

destructor TInferCudaBackend.Destroy;
begin
  if fCu <> nil then
  begin
    ClearWeights;
    FreeAndNil(fX);
    FreeAndNil(fY);
    FreeAndNil(fMmaPart);
    FreeAndNil(fMmaHalf);
    FreeAndNil(fMmaModule);
    FreeAndNil(fLinearModule);
    FreeAndNil(fCu); // last: the buffers and the module live in its context
  end;
  inherited Destroy;
end;

procedure TInferCudaBackend.ClearWeights;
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

procedure TInferCudaBackend.ForgetWeights(aFrom, aTo: pointer);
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

function TInferCudaBackend.GpuLinear(aType: TInferDType; aIn: PtrInt): boolean;
begin
  result := (LINEAR_DTYPE[aType] <> 0) and (aIn > 0) and
    (aIn mod INFER_DTYPE_BLOCK[aType] = 0);
end;

procedure TInferCudaBackend.GpuLock;
begin
  fGpu.Lock;
end;

procedure TInferCudaBackend.GpuUnLock;
begin
  fGpu.UnLock;
end;

function TInferCudaBackend.DeviceWeight(aData: pointer; aType: TInferDType;
  aBytes: Int64): TInferCuBuffer;
begin
  result := Weight(aData, aType, aBytes);
end;

procedure TInferCudaBackend.EnqueueLinear(x: TInferCuBuffer; aRows, aIn: PtrInt;
  const w: TInferWeight; aOut: PtrInt; y: TInferCuBuffer; aBias: PSingleArray);
var
  pb: TCuDevicePtr;
begin
  if not GpuLinear(w.DType, aIn) or (aOut < 1) or (Int64(aOut) > high(integer)) or
     (Int64(aIn) > high(integer)) then
    raise EInferCuda.CreateUtf8('%.EnqueueLinear: % rows of % % into %',
      [self, aRows, aIn, INFER_DTYPE_NAME[w.DType], aOut]);
  CheckBuffers(x, y, aRows, aIn, aOut); // before any weight upload
  CheckOverlap(x.Ptr, y.Ptr, aRows, aIn, aOut);
  pb := 0;
  if aBias <> nil then
    pb := Weight(aBias, idtF32, Int64(aOut) * 4).Ptr;
  EnqueueLinearAt(x, aRows, aIn, w.DType, Weight(w.Data, w.DType,
    WeightBytes(w.DType, aIn, aOut)).Ptr, aOut, y, pb);
end;

procedure TInferCudaBackend.EnqueueLinearAt(x: TInferCuBuffer; aRows, aIn: PtrInt;
  aType: TInferDType; aWeight: TCuDevicePtr; aOut: PtrInt; y: TInferCuBuffer;
  aBias: TCuDevicePtr);
begin
  if not GpuLinear(aType, aIn) or (aRows < 1) or (aRows > 65535) or
     (aOut < 1) or (Int64(aOut) > high(integer)) or
     (Int64(aIn) > high(integer)) or (aWeight = 0) then
    raise EInferCuda.CreateUtf8('%.EnqueueLinearAt: % rows of % % into %',
      [self, aRows, aIn, INFER_DTYPE_NAME[aType], aOut]);
  CheckBuffers(x, y, aRows, aIn, aOut);
  // aBias: never read without a bias
  RunLinear(true, aType, aIn, aRows, aOut, aWeight, x.Ptr, aBias, y.Ptr,
    ord(aBias <> 0));
end;

procedure TInferCudaBackend.EnqueueLinears(x: TInferCuBuffer; aRows, aIn: PtrInt;
  const aSides: array of TInferCuSide; aCount: PtrInt);
var
  i, j, n: PtrInt;
  pw, pb, py: array[0..2] of TCuDevicePtr;
  nout, dtype, hasBias: array[0..2] of cardinal;
  rows, nin, gx, gy, cut1, cut2: cardinal;
  blocks: Int64;
  ph: TCuDevicePtr;
  ops, own: PtrUInt;
  side: boolean;
begin
  n := aCount;
  if (n < 0) or (n > length(aSides)) then
    n := length(aSides);
  // the checks of EnqueueLinear and EnqueueLinearAt for every product, before
  // any upload: no y over x, none over another y (side by side, the blocks
  // of one product would race with those of the other)
  for i := 0 to n - 1 do
  begin
    if not GpuLinear(aSides[i].W.DType, aIn) or (aRows < 1) or (aRows > 65535) or
       (aSides[i].Out < 1) or (Int64(aSides[i].Out) > high(integer)) or
       (Int64(aIn) > high(integer)) then
      raise EInferCuda.CreateUtf8('%.EnqueueLinears: % rows of % % into %',
        [self, aRows, aIn, INFER_DTYPE_NAME[aSides[i].W.DType], aSides[i].Out]);
    CheckBuffers(x, aSides[i].Y, aRows, aIn, aSides[i].Out);
    CheckOverlap(x.Ptr, aSides[i].Y.Ptr, aRows, aIn, aSides[i].Out);
    for j := 0 to i - 1 do
      if Overlaps(aSides[i].Y.Ptr, Int64(aRows) * aSides[i].Out * 4,
           aSides[j].Y.Ptr, Int64(aRows) * aSides[j].Out * 4) then
        raise EInferCuda.CreateUtf8('%.EnqueueLinears: y of product % overlaps ' +
          'that of product %', [self, i, j]);
  end;
  // side by side: two or three products on the tensor cores whose blocks
  // together fill the budget of split-K (MmaSplits would split none of them
  // then, or only the smaller ones, Vulkan step 7) - and all reading the
  // half floats of x; decided by the shapes before the weights are looked up
  // (one row of a decode step never runs side by side)
  side := fUseMmaSide and (n >= 2) and (n <= 3) and fFastLinear and fUseMma and
    (aRows >= GEMM_ROWS) and (aIn and 31 = 0) and fUseMmaHalf and
    (Int64(aRows) * aIn * 2 <= MMA_HALF_BYTES);
  blocks := 0;
  gy := (aRows + 127) shr 7;
  if side then
    for i := 0 to n - 1 do
      if aSides[i].W.DType in MMA_TYPES then
        inc(blocks, Int64((aSides[i].Out + 63) shr 6) * gy)
      else
        side := false;
  side := side and ((fMmaSplitBlocks <= 0) or (blocks >= fMmaSplitBlocks));
  if side then
  begin
    // the weights and biases from the cache (IsMma: their alignment too)
    for i := 0 to n - 1 do
    begin
      pw[i] := Weight(aSides[i].W.Data, aSides[i].W.DType,
        WeightBytes(aSides[i].W.DType, aIn, aSides[i].Out)).Ptr;
      pb[i] := 0; // never read without a bias
      if aSides[i].Bias <> nil then
        pb[i] := Weight(aSides[i].Bias, idtF32, Int64(aSides[i].Out) * 4).Ptr;
      py[i] := aSides[i].Y.Ptr;
      nout[i] := aSides[i].Out;
      dtype[i] := LINEAR_DTYPE[aSides[i].W.DType];
      hasBias[i] := ord(aSides[i].Bias <> nil);
      if not IsMma(aSides[i].W.DType, aIn, aRows, pw[i]) then
        side := false;
    end;
    // no y over the weights or biases of the group: they all come from the
    // cache, whose buffers CheckBuffers refused as y above
  end;
  own := 0;
  ops := fCu.Ops;
  if side then
    side := MmaHalfInput(x.Ptr, aRows, aIn, ops, own);
  if not side then
  begin
    for i := 0 to n - 1 do
      EnqueueLinear(x, aRows, aIn, aSides[i].W, aSides[i].Out, aSides[i].Y,
        aSides[i].Bias);
    exit;
  end;
  // one launch: the tiles of features of product 0, then 1, then 2 - with
  // two, cut2 is past the grid (product 2 never chosen: the fields of 1)
  if n = 2 then
  begin
    pw[2] := pw[1];
    pb[2] := pb[1];
    py[2] := py[1];
    nout[2] := nout[1];
    dtype[2] := dtype[1];
    hasBias[2] := hasBias[1];
  end;
  rows := aRows;
  nin := aIn;
  cut1 := (nout[0] + 63) shr 6;
  cut2 := cut1 + (nout[1] + 63) shr 6;
  gx := cut2;
  if n = 3 then
    inc(gx, (nout[2] + 63) shr 6);
  ph := fMmaHalf.Ptr;
  fCu.Enqueue(fGemmMmaG, [@ph, @rows, @nin,
    @pw[0], @pb[0], @py[0], @nout[0], @dtype[0], @hasBias[0],
    @pw[1], @pb[1], @py[1], @nout[1], @dtype[1], @hasBias[1],
    @pw[2], @pb[2], @py[2], @nout[2], @dtype[2], @hasBias[2],
    @cut1, @cut2], gx, GEMM_BLOCK, gy);
  inc(fMmaLinears, n);
  inc(fMmaSideLaunches);
  MmaHalfKeep(x.Ptr, rows, nin, ops + own + 2);
end;

function TInferCudaBackend.GpuLinearIds(aType: TInferDType; aIn: PtrInt): boolean;
begin
  result := GpuLinear(aType, aIn) and ((aType <> idtF32) or (aIn and 7 = 0));
end;

procedure TInferCudaBackend.EnqueueLinearIds(x: TInferCuBuffer; aIn: PtrInt;
  aType: TInferDType; aWeight: TCuDevicePtr; aStride: Int64; aOut: PtrInt;
  aIds: TCuDevicePtr; aSlots: PtrInt; aXPerSlot: boolean; y: TInferCuBuffer;
  aBias: TCuDevicePtr);
var
  pw, px, pids, py, pb: TCuDevicePtr;
  stride: Int64;
  nin, nout, dtype, xslot: cardinal;
begin
  if not GpuLinearIds(aType, aIn) or (aSlots < 1) or (aSlots > 65535) or
     (aOut < 1) or (Int64(aOut) > high(integer)) or
     (Int64(aIn) > high(integer)) or (aStride <= 0) or
     (aWeight = 0) or (aIds = 0) then
    raise EInferCuda.CreateUtf8('%.EnqueueLinearIds: % slots of % % into %',
      [self, aSlots, aIn, INFER_DTYPE_NAME[aType], aOut]);
  // x of one row per slot or of one, y of one per slot: as CheckBuffers
  // checks the others (and y never a buffer of the weight cache)
  if aXPerSlot then
    CheckBuffers(x, y, aSlots, aIn, aOut)
  else
  begin
    CheckBuffers(x, y, 1, aIn, 0);
    if y.Size < Int64(aSlots) * aOut * 4 then
      raise EInferCuda.CreateUtf8('%.EnqueueLinearIds: % slots into % beyond y',
        [self, aSlots, aOut]);
  end;
  // y over x: the blocks of a slot would read inputs others overwrite
  if Overlaps(y.Ptr, Int64(aSlots) * aOut * 4, x.Ptr,
     Int64(ord(aXPerSlot) * (aSlots - 1) + 1) * aIn * 4) then
    raise EInferCuda.CreateUtf8('%.EnqueueLinearIds: y overlaps x', [self]);
  pw := aWeight;
  px := x.Ptr;
  pids := aIds;
  py := y.Ptr;
  stride := aStride;
  nin := aIn;
  nout := aOut;
  dtype := LINEAR_DTYPE[aType];
  xslot := ord(aXPerSlot);
  pb := aBias;
  fCu.Enqueue(fLinear8Ids, [@pw, @px, @pids, @py, @stride, @nin, @nout, @dtype,
    @xslot, @pb], (aOut + 3) shr 2, LINEAR_BLOCK, aSlots);
end;

function TInferCudaBackend.Weight(aData: pointer; aType: TInferDType;
  aBytes: Int64): TInferCuBuffer;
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
  // rounded up to whole 32-bit words: linear8 and gemm8 read the weights as
  // words, the last one of a Q8_0 or Q6_K row (34 and 210 bytes per block)
  // reaches up to 2 bytes beyond the data (both sizes are even)
  result := TInferCuWeightBuffer.Create(fCu, (aBytes + 3) and not Int64(3));
  try
    result.Upload(0, aData, aBytes);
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

function TInferCudaBackend.Scratch(var aBuffer: TInferCuBuffer;
  aBytes: Int64): TInferCuBuffer;
begin
  if (aBuffer = nil) or (aBuffer.Size < aBytes) then
  begin
    FreeAndNil(aBuffer);
    // 25 % more: a growing context does not reallocate on every token - and
    // the exact size where the device has no room for the margin
    try
      aBuffer := TInferCuBuffer.Create(fCu, aBytes + aBytes shr 2);
    except
      on EInferCuda do
        aBuffer := TInferCuBuffer.Create(fCu, aBytes);
    end;
  end;
  result := aBuffer;
end;

procedure TInferCudaBackend.Linear(x: PSingleArray; aRows, aIn: PtrInt;
  const w: TInferWeight; aOut: PtrInt; bias: PSingleArray; y: PSingleArray);
var
  wbytes: Int64;
  wb, bb, xb, yb: TInferCuBuffer;
  pb: TCuDevicePtr;
begin
  // grid y holds the rows (at most 65535), grid x the outputs
  if not GpuLinear(w.DType, aIn) or (aRows < 1) or (aRows > 65535) or
     (aOut < 1) or (Int64(aOut) > high(integer)) or (Int64(aIn) > high(integer)) or
     not fGpu.TryLock then
  begin
    inherited Linear(x, aRows, aIn, w, aOut, bias, y);
    exit;
  end;
  try
    wbytes := Int64(aOut) * (aIn div INFER_DTYPE_BLOCK[w.DType]) *
      INFER_DTYPE_SIZE[w.DType];
    wb := Weight(w.Data, w.DType, wbytes);
    bb := nil;
    if bias <> nil then
      bb := Weight(bias, idtF32, Int64(aOut) * 4);
    xb := Scratch(fX, Int64(aRows) * aIn * 4);
    yb := Scratch(fY, Int64(aRows) * aOut * 4);
    xb.Upload(0, x, Int64(aRows) * aIn * 4);
    pb := 0; // never read without a bias
    if bb <> nil then
      pb := bb.Ptr;
    RunLinear(false, w.DType, aIn, aRows, aOut, wb.Ptr, xb.Ptr, pb, yb.Ptr,
      ord(bias <> nil));
    yb.Download(0, y, Int64(aRows) * aOut * 4);
    inc(fGpuLinears);
  finally
    fGpu.UnLock;
  end;
end;

end.
