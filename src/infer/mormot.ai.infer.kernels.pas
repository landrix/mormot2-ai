/// native inference engine - CPU-specific kernels of the fast backend
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - one job only so far: the int32 dot product of Q8_0 block pairs, the inner
//   loop of every quantized matrix product. Integer sums are exact, so every
//   kernel returns the same numbers as the plain Pascal loop - the fast backend
//   stays bit-identical to the reference
// - the 4-row variant multiplies one activation block with four weight rows:
//   the activations come from L2, the weight tile from L1, and loading each
//   activation block once per four rows instead of once per row is what lets
//   more than three cores share one L2 (Snapdragon X: 4 cores per 12 MB L2)
// - aarch64 with the dot product extension (ARMv8.2 SDOT, detected at runtime):
//   NEON; FPC 3.2.x cannot assemble NEON register lists, so the vector
//   instructions are embedded as their encodings, each commented with its
//   mnemonic
// - x86_64 with AVX2, FMA and F16C (detected at runtime), FPC and Delphi 11+ on
//   Windows and System V: every kernel takes one record holding its parameters
//   and room for the registers the ABI wants back, so one assembler body serves
//   both calling conventions. Everything else: the Pascal loop
// - the vector exponential (InferExpSumF32, InferSwiGluF32) is ported from
//   ggml_v_expf / ggml_v_silu of llama.cpp f5e6915c28f10330885fcb9243a93ae98d3115ab
//   (MIT, Copyright (c) 2023-2026 The ggml authors; see NOTICE and UPSTREAM_BASE)
unit mormot.ai.infer.kernels;

{
  *****************************************************************************

    - InferQ8BlockDots: int32 dot of Q8_0 block pairs, dispatched per CPU
    - INFER_HALF: every FP16 value as single, for the scale lookups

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
  mormot.ai.infer.tensor;

type
  /// aSums[b] := sum over i of w[b].qs[i] * x[b].qs[i], for b in 0..aBlocks-1
  TInferQ8BlockDots = procedure(w, x: PInferBlockQ8_0; aBlocks: PtrInt;
    aSums: PIntegerArray);
  /// for the four weight rows w + k aStride (k = 0..3, aStride in bytes)
  // against one activation row x with block scales aDx (as double):
  // aAcc[k] := aAcc[k] + sum over b of int(block b) * (scale(w block) * aDx[b]),
  // block by block in order - the exact arithmetic of the reference Linear
  TInferQ8Linear4 = procedure(w, x: PInferBlockQ8_0; aBlocks: PtrInt;
    aDx: PDoubleArray; aStride: PtrInt; aAcc: PDoubleArray);
  /// a Q4_K or Q6_K block unpacked for TInferKDotX4: its dot product with a
  // Q8_K block x is d * dx * isum - dmin * dx * msum, isum the sum of scale * q *
  // x and msum that of the minimums times the group sums of x
  // - Q6_K: the minimums are 32 * scale (q - 32 stored as q) and belong to the
  // integer sum: fold = -1 and dmin = 0, then d * dx * (isum - msum)
  TInferBlockKUnpacked = packed record
    /// the 256 quants: 0..15 (Q4_K) or 0..63 (Q6_K)
    qs: array[0..255] of byte;
    /// the scale of each group of 16 quants, eight times: the two groups of 32
    // quants in the two halves of a 32-byte vector
    scales: array[0..15, 0..7] of smallint;
    /// the minimum of each group of 16 quants
    mins: array[0..15] of smallint;
    d, dmin: double;
    /// -1 (16 bytes) to take msum out of isum, 0 to leave it
    fold: array[0..1] of Int64;
  end;
  PInferBlockKUnpacked = ^TInferBlockKUnpacked;

  /// unpack aBlocks blocks of a Q4_K or Q6_K weight row
  TInferKUnpack = procedure(w: pointer; aType: TInferDType; aBlocks: PtrInt;
    y: PInferBlockKUnpacked);
  /// one unpacked weight row against four Q8_K activation rows, aXStride bytes
  // apart: aAcc[i] += the dot product with row i, block by block in doubles as
  // the reference adds them - the same bits
  TInferKDotX4 = procedure(w: PInferBlockKUnpacked; x: pointer; aBlocks: PtrInt;
    aAcc: PDoubleArray; aXStride: PtrInt);

  /// a Q4_K or Q6_K block unpacked for TInferKGroupX4, as TInferBlockKUnpacked
  // but for the order of the quants: 32-bit lane g of vector j (of 32 bytes,
  // j = 0..3) holds the quants 4 * j .. 4 * j + 3 of group g, that of vector
  // 4 + j those of group 8 + g, so a lane adds up one group and is scaled once
  TInferBlockKGroup = packed record
    qs: array[0..255] of byte;
    /// the scales of the 16 groups: 0..3, 8..11, 4..7, 12..15
    scales: array[0..15] of smallint;
    /// the scales in order - Q4_K: twice, as two int16
    wide: array[0..15] of integer;
    mins: array[0..15] of smallint;
    d, dmin: double;
    fold: array[0..1] of Int64;
  end;
  PInferBlockKGroup = ^TInferBlockKGroup;

  /// a Q8_K activation block in the order of TInferBlockKGroup, 320 bytes: at
  // an address divisible by 32 no vector of it crosses a cache line
  TInferBlockXGroup = packed record
    qs: array[0..255] of shortint;
    bsums: array[0..15] of smallint;
    d: single;
    _pad: array[0..6] of single;
  end;
  PInferBlockXGroup = ^TInferBlockXGroup;

  /// unpack aBlocks blocks of a Q4_K or Q6_K weight row
  TInferKGroupUnpack = procedure(w: pointer; aType: TInferDType; aBlocks: PtrInt;
    y: PInferBlockKGroup);
  /// aBlocks activation blocks in the order of the groups
  TInferKGroupRow = procedure(x: PInferBlockQ8_K; aBlocks: PtrInt;
    y: PInferBlockXGroup);
  /// TInferKDotX4 over grouped blocks: the same bits
  TInferKGroupX4 = procedure(w: PInferBlockKGroup; x: PInferBlockXGroup;
    aBlocks: PtrInt; aAcc: PDoubleArray; aXStride: PtrInt);

  /// aSums[i] := the sum of the squares of row i, in double and in the order of
  // the columns, for four rows aStride bytes apart; aCols a multiple of 4
  TInferRowSquares4 = procedure(x: PSingle; aStride, aCols: PtrInt;
    aSums: PDoubleArray);
  /// y[i] := w[i] * single(x[i] * aFactor), the inner product in double - aCount
  // a multiple of 8; y may be x
  TInferScaleRow = procedure(x: PSingle; const aFactor: double; w: PSingle;
    aCount: PtrInt; y: PSingle);

  /// x[i] := x[i] * aFactor in double, rounded to single - aCount a multiple of 8
  TInferScaleF32 = procedure(x: PSingle; const aFactor: double; aCount: PtrInt);
  /// the same, and aMax[lane] := the larger one of aMax[lane] and every new
  // value of that lane (never a NaN of x)
  TInferScaleMaxF32 = procedure(x: PSingle; const aFactor: double;
    aCount: PtrInt; aMax: PSingleArray);
  /// y[i] := y[i] + p[i] - aCount a multiple of 16
  TInferAddF32 = procedure(y, p: PSingle; aCount: PtrInt);

  /// a block of four Q4_K or Q6_K weight rows unpacked for TInferKPanel4x4
  // - Q6_K has no minimums: mins and dmin are neither set nor read
  TInferBlockKPanel = packed record
    /// the 4 x 256 quants, 0..15 (Q4_K) or -32..31 (Q6_K): eight of row 0,
    // eight of row 1, of row 2, of row 3, then the next eight of each
    qs: array[0..31, 0..3, 0..7] of shortint;
    /// per group of 32 (Q4_K, the first eight) or 16 quants (Q6_K) the scale
    // of each row, twice
    scales: array[0..15, 0..7] of integer;
    /// the minimum of each row per group of 32 quants
    mins: array[0..7, 0..3] of smallint;
    /// the scales of the block, per row
    d, dmin: array[0..3] of double;
  end;
  PInferBlockKPanel = ^TInferBlockKPanel;

  /// unpack aBlocks blocks of weight row aRow (0..3) into the panel y
  TInferKPanelUnpack = procedure(w: pointer; aType: TInferDType;
    aBlocks, aRow: PtrInt; y: PInferBlockKPanel);
  /// four unpacked weight rows against four Q8_K activation rows, aXStride
  // bytes apart and interleaved by InferKPanelPair (rows 0 + 1, rows 2 + 3):
  // aAcc[4 * i + k] += the dot product of activation row i with weight row k,
  // block by block in doubles as the reference adds them - the same bits
  // - aNoMins: 0 for a Q4_K panel, 1 for Q6_K
  TInferKPanel4x4 = procedure(w: PInferBlockKPanel; x: pointer; aBlocks: PtrInt;
    aAcc: PDoubleArray; aXStride, aNoMins: PtrInt);

  /// four Q4_K or Q6_K weight rows, aWStride bytes apart, against one Q8_K
  // activation row: aAcc[k] += the dot product with weight row k, block by block
  // in doubles as the reference adds them - the same bits
  TInferKDotRows4 = procedure(w, x: pointer; aBlocks, aWStride: PtrInt;
    aAcc: PDoubleArray);

  /// quantize aBlocks blocks of 256 singles (see InferQ8KQuantizeRow)
  TInferQ8KQuantizeRow = function(x: PSingle; aBlocks: PtrInt;
    y: PInferBlockQ8_K): PtrInt;
  /// quantize aBlocks blocks of 32 singles (see InferQ8QuantizeRow)
  TInferQ8QuantizeRow = function(x: PSingle; aBlocks: PtrInt;
    y: PInferBlockQ8_0): PtrInt;
  /// the pointers of four queries for TInferRowsF32x4: Src = the query rows
  // (InferDotsF32x4) or the weights (InferAxpyRowsF32x4), Dst = the score rows
  // or the output rows - one per query, any spacing
  TInferRowsF32x4 = record
    Src: array[0..3] of PSingle;
    Dst: array[0..3] of PSingle;
  end;
  PInferRowsF32x4 = ^TInferRowsF32x4;
  /// the four-query attention kernels of the fast backend (see InferDotsF32x4)
  TInferRowsF32x4Kernel = procedure(aPtr: PInferRowsF32x4; a: PSingle; aStride,
    aKeys, aDim: PtrInt);
  /// the float row kernels of the fast backend's attention (see InferDotsF32)
  TInferDotsF32 = procedure(a, b: PSingle; aStride, aCount, aDim: PtrInt;
    aOut: PSingleArray);
  /// aRows rows of aDim halves (raw bits) at aSrc, aStride bytes apart, as aDim
  // singles each, packed at aDst - aDim a multiple of 16, the halves finite
  // (the KV cache holds no other: InferF32ToHalfRow refuses them)
  TInferHalfRows = procedure(aSrc: PWord; aStride, aRows, aDim: PtrInt;
    aDst: PSingle);
  /// aCount singles (a multiple of 8) at aSrc as halves at aDst, rounded to
  // nearest even; 0, or not 0 when one has no finite half (aDst undefined then)
  TInferF32HalfRow = function(aSrc: PSingle; aCount: PtrInt; aDst: PWord): PtrInt;
  /// the rows of one value head of the gated delta rule for one token, in
  // float lanes: for j in 0 .. aRows - 1, row r = s + j * aDim (aDim singles,
  // a multiple of 16): r := r * aCoef[0] (the decay); delta := (v[j] - r . k)
  // * aCoef[1] (beta); r := r + delta * k; aOut[j] := r . q
  TInferDeltaRowsF32 = procedure(s, k, q, v: PSingle; aRows, aDim: PtrInt;
    aCoef, aOut: PSingleArray);
  /// aOut[k] / aOut[4 + k] := the dot product of weight row w + k aStride with
  // activation row xA / xB, in float lanes: no bias, not the double reference
  TInferQ8DotF32x4x2 = procedure(w, xA, xB: PInferBlockQ8_0; aBlocks: PtrInt;
    aDxA, aDxB: PSingleArray; aStride: PtrInt; aOut: PSingleArray);
  /// the integer part of a K-quant dot product, aBlocks super-blocks of w
  // (Q4_K or Q6_K) against Q8_K activations x: per block two int32 in aOut -
  // Q4_K: isum = sum over the sub-blocks of scale * (nibbles . x), msum = sum
  // of min * (the two activation block sums of the sub-block); Q6_K: isum =
  // sum over the groups of scale * ((q - 32) . x), then 0
  // - exact, so every kernel gives the same ints; the caller only scales
  TInferKSums = procedure(w, x: pointer; aBlocks: PtrInt; aOut: PIntegerArray);
  /// TInferKSums for one weight row against two activation rows x and
  // x + aXStride (bytes): aOut[b * 4] and aOut[b * 4 + 1] of row x,
  // aOut[b * 4 + 2] and aOut[b * 4 + 3] of the other - the same ints as two
  // TInferKSums calls, the weights unpacked once for both (backlog B1)
  TInferKSums2 = procedure(w, x: pointer; aBlocks: PtrInt; aOut: PIntegerArray;
    aXStride: PtrInt);
  /// aBlocks Q4_0 blocks at aSrc as Q8_0 blocks at aDst: the same scale,
  // q - 8 as the signed value (see InferQ4ToQ8 in mormot.ai.infer.backend.cpu)
  TInferQ4Unpack = procedure(aSrc: pointer; aBlocks: PtrInt; aDst: pointer);
  /// aBlocks MXFP4 blocks at aSrc as Q8_0 blocks at aDst: aHalf[e] (256 FP16
  // scales, raw bits) as the scale, the 16 int8 of aValues for the low and the
  // high nibbles (see InferMxfp4ToQ8 in mormot.ai.infer.backend.cpu)
  TInferMxfp4Unpack = procedure(aSrc: pointer; aBlocks: PtrInt; aDst, aHalf,
    aValues: pointer);
  /// the same for the four weight rows w, w + aStride, w + 2 aStride and
  // w + 3 aStride (aStride in bytes) against one row x:
  // aSums[b * 4 + k] = block b of row k
  TInferQ8BlockDots4 = procedure(w, x: PInferBlockQ8_0; aBlocks: PtrInt;
    aSums: PIntegerArray; aStride: PtrInt);

var
  /// the Q8_0 block dot kernel of this CPU (set at unit initialization)
  InferQ8BlockDots: TInferQ8BlockDots;
  /// the 4-row Q8_0 block dot kernel of this CPU
  InferQ8BlockDots4: TInferQ8BlockDots4;
  /// the fused 4-row Q8_0 Linear kernel of this CPU, nil without one: the
  // caller then combines InferQ8BlockDots4 with its own scaling loop
  InferQ8Linear4: TInferQ8Linear4;
  /// the fused kernel for four weight rows against two activation rows x and
  // x + aStride (scales aDx and aDx + aBlocks); aAcc is [row A: 4, row B: 4];
  // nil without one
  InferQ8Linear4x2: TInferQ8Linear4;
  /// the FP32 kernel of the fast backend, nil without one: four weight rows
  // against two activation rows, float lanes (see Q8DotF32x4x2Pascal)
  InferQ8DotF32x4x2: TInferQ8DotF32x4x2;
  /// float attention scores of the fast backend, nil without a kernel:
  // aOut[j] := dot(q, k + j * aStride bytes) over aDim (a multiple of 16)
  InferDotsF32: TInferDotsF32;
  /// the activation quantizer of this CPU, nil without one: same bytes as
  // InferQuantizeRowQ8_0; returns 0, or 1 + the first block with a NaN or Inf
  InferQ8QuantizeRow: TInferQ8QuantizeRow;
  /// the K-quant activation quantizer of this CPU, nil without one: same bytes
  // as InferQuantizeRowQ8_KPascal; returns 0, or 1 + the first block with a NaN
  // or Inf
  InferQ8KQuantizeRow: TInferQ8KQuantizeRow;
  /// float weighted value sum of the fast backend, nil without a kernel:
  // y += sum over j of p[j] * (v + j * aStride bytes), aDim a multiple of 16
  InferAxpyRowsF32: TInferDotsF32;
  /// four InferDotsF32 at once, nil without a kernel: Dst[i][j] := Src[i] . (a +
  // j * aStride bytes) over aDim for the four queries i, every score with the
  // bits of the single call; the keys are read once for the four (backlog B22 2f)
  InferDotsF32x4: TInferRowsF32x4Kernel;
  /// four InferAxpyRowsF32 at once, nil without a kernel: Dst[i] += sum over j
  // of Src[i][j] * (a + j * aStride bytes), the bits of the single call; the
  // value rows are read once for the four and the outputs stay in registers
  InferAxpyRowsF32x4: TInferRowsF32x4Kernel;
  /// the half to single widening of this CPU (see TInferHalfRows), nil without
  // a kernel: InferHalfRowsToF32 then copies from INFER_HALF (backlog B22 2c)
  InferHalfRowsF32: TInferHalfRows;
  /// the single to half narrowing of this CPU (see TInferF32HalfRow), nil
  // without a kernel: InferF32ToHalfRow then calls InferSingleToHalf
  InferF32HalfRow: TInferF32HalfRow;
  /// the float gated delta rule of the fast backend, nil without a kernel
  // (see TInferDeltaRowsF32)
  InferDeltaRowsF32: TInferDeltaRowsF32;
  /// the Q4_K sub-block sums of this CPU (see TInferKSums)
  InferQ4KSums: TInferKSums;
  /// the Q6_K group sums of this CPU (see TInferKSums)
  InferQ6KSums: TInferKSums;
  /// the Q4_K sums of two activation rows (see TInferKSums2), nil without a
  // kernel: the caller then calls InferQ4KSums per row
  InferQ4KSums2: TInferKSums2;
  /// the Q6_K sums of two activation rows (see TInferKSums2), nil without a
  // kernel: the caller then calls InferQ6KSums per row
  InferQ6KSums2: TInferKSums2;
  /// the Q4_K and Q6_K unpacking and the kernel for four activation rows that
  // takes it (see TInferKDotX4), nil without them: the caller then works with
  // the kernels for one or two rows
  InferKUnpack: TInferKUnpack;
  InferKDotX4: TInferKDotX4;
  /// the same over grouped blocks, taken before InferKDotX4: Q4_K with AVX2,
  // faster with AVX-VNNI; Q6_K with AVX-VNNI only - nil without a kernel
  InferQ4KGroupX4: TInferKGroupX4;
  InferQ6KGroupX4: TInferKGroupX4;
  /// the InferQ4KGroupX4 of CPUs with AVX2 but without AVX-VNNI, for tests
  InferQ4KGroupX4NoVnni: TInferKGroupX4;
  /// what they need, set whenever one of them is
  InferKGroupUnpack: TInferKGroupUnpack;
  InferKGroupRow: TInferKGroupRow;
  /// the two passes of RmsNorm, nil without them: the bits of the reference
  InferRowSquares4: TInferRowSquares4;
  InferScaleRow: TInferScaleRow;
  /// four Q4_K or Q6_K weight rows against one activation row (a token at a
  // time), nil without them: the caller then works with the sums above
  InferQ4KDotRows4: TInferKDotRows4;
  InferQ6KDotRows4: TInferKDotRows4;
  /// four Q4_K or Q6_K weight rows against four activation rows (the matrix
  // instructions of ARM), nil without them - taken before InferKDotX4
  InferKPanelUnpack: TInferKPanelUnpack;
  InferKPanel4x4: TInferKPanel4x4;
  /// the Q4_0 to Q8_0 unpacking of this CPU (see TInferQ4Unpack), nil without
  // a kernel: the caller then uses the Pascal InferQ4ToQ8
  InferQ4Unpack: TInferQ4Unpack;
  /// the Q5_0 to Q8_0 unpacking of this CPU (as TInferQ4Unpack: q - 16 as the
  // signed value), nil without a kernel: the caller then uses the Pascal
  // InferQ5ToQ8
  InferQ5Unpack: TInferQ4Unpack;
  /// the Q5_1 to Q8_0 unpacking of this CPU (as TInferQ4Unpack: d and q, the
  // minimum left out), nil without a kernel: the caller then uses the Pascal
  // InferQ51ToQ8
  InferQ51Unpack: TInferQ4Unpack;
  /// the MXFP4 to Q8_0 unpacking of this CPU (see TInferMxfp4Unpack), nil
  // without a kernel: the caller then uses the Pascal InferMxfp4ToQ8
  InferMxfp4Unpack: TInferMxfp4Unpack;
  /// which kernel InferQ8BlockDots is: 'pascal', 'neon-dotprod', 'avx2'
  InferQ8KernelName: RawUtf8;
  /// every IEEE half (raw bits) as single - 256 KB, filled at initialization
  INFER_HALF: array[word] of single;

/// true when this CPU has the vector exponential of the fast backend (NEON on
// aarch64, AVX2 + FMA on x86_64): InferExpSumF32 and InferSwiGluF32 may be
// called; otherwise the caller keeps its System.Exp loop
function InferHasVecExp: boolean;

/// x[i] := x[i] * aFactor in double, each rounded to single; the largest new
// value, as x[0] and then every larger one would give it - a NaN counts only as
// x[0]; aCount > 0
// - with a kernel (AVX2) or in Pascal: the same bits, but for the sign of a
// maximum of zero
function InferScaleMaxF32(x: PSingleArray; const aFactor: double;
  aCount: PtrInt): single;

/// InferScaleMaxF32 in Pascal - the yardstick of the kernel
function InferScaleMaxF32Pascal(x: PSingleArray; const aFactor: double;
  aCount: PtrInt): single;

/// x[i] := x[i] * aFactor in double, each rounded to single
procedure InferScaleF32(x: PSingleArray; const aFactor: double; aCount: PtrInt);

/// y[i] := y[i] + p[i]
procedure InferAddF32(y, p: PSingleArray; aCount: PtrInt);

/// y[j] := exp(x[j] - aSub) in float lanes for j in 0 .. aCount - 1, returns the
// sum of the y in double - x = y allowed; for x[j] - aSub <= 0 (a softmax with
// aSub the maximum): about 2 ulp, exactly 0 below -87 (the true value is below
// 1.7e-38), a NaN stays a NaN, and no FP exception but underflow/inexact is
// raised; InferHasVecExp must be true
// - assumes round-to-nearest (as the whole engine) and on aarch64 FPCR.AH = 0,
// the defaults nobody here changes; the flush below -87 is an absolute error
// under 1.7e-38 times the value it weighs
// - the exponential of ggml_v_expf (llama.cpp, MIT; see the kernels)
function InferExpSumF32(x, y: PSingle; aCount: PtrInt; aSub: single): double;

/// gate[i] := swiglu(gate[i], up[i]) in float lanes, the steps of
// TInferCpuBackend.SwiGlu (aLimit > 0: the clamped gpt-oss form with aAlpha)
// with the sigmoid from InferExpSumF32's exponential of -|x| - no overflow for
// any finite gate; the sigmoid is 0 below an argument of -87 (plain: the gate,
// silu then under 1.6e-36 in truth; clamped: alpha * min(gate, limit));
// InferHasVecExp must be true
procedure InferSwiGluF32(gate, up: PSingle; aCount: PtrInt; aAlpha, aLimit: single);

/// aRows rows of aDim halves (raw bits) at aSrc, aStride bytes apart, as aDim
// singles each, packed at aDst: exact - InferHalfRowsF32 when aDim is a
// multiple of 16, InferHalfRowsToF32Pascal otherwise
// - the halves must be finite: a SIMD conversion makes a signaling NaN quiet
// (and may raise on x86_64); InferF32ToHalfRow never writes another
procedure InferHalfRowsToF32(aSrc: pointer; aStride, aRows, aDim: PtrInt;
  aDst: PSingleArray);

/// InferHalfRowsToF32 in Pascal: the bits of INFER_HALF, copied as integers
procedure InferHalfRowsToF32Pascal(aSrc: pointer; aStride, aRows, aDim: PtrInt;
  aDst: PSingleArray);

/// aCount singles as IEEE halves at aDst, rounded to nearest even (the bits of
// InferSingleToHalf, with InferF32HalfRow where there is one)
// - returns 0, or 1 + the index of the first single without a finite half
// (NaN, infinity, |x| >= 65520, which rounds to infinity) - aDst is undefined
// then: a KV cache refuses such a row rather than computing with infinity
function InferF32ToHalfRow(aSrc: PSingleArray; aCount: PtrInt;
  aDst: PWordArray): PtrInt;

/// InferF32ToHalfRow in Pascal - the yardstick of the kernels
function InferF32ToHalfRowPascal(aSrc: PSingleArray; aCount: PtrInt;
  aDst: PWordArray): PtrInt;

/// the plain Pascal kernel - the yardstick of every other one
procedure InferQ8BlockDotsPascal(w, x: PInferBlockQ8_0; aBlocks: PtrInt;
  aSums: PIntegerArray);

/// the plain Pascal 4-row kernel
procedure InferQ8BlockDots4Pascal(w, x: PInferBlockQ8_0; aBlocks: PtrInt;
  aSums: PIntegerArray; aStride: PtrInt);

/// the plain Pascal Q4_K sums - the yardstick of the SIMD ones
procedure InferQ4KSumsPascal(w, x: pointer; aBlocks: PtrInt; aSums: PIntegerArray);

/// the plain Pascal Q6_K sums
procedure InferQ6KSumsPascal(w, x: pointer; aBlocks: PtrInt; aSums: PIntegerArray);

/// interleave the quants of two Q8_K activation rows of aBlocks blocks for
// InferKPanel4x4, in place: eight of row a, eight of row b, and so on - the
// first 256 of a pair of blocks in the block of a, the rest in that of b
// - d and bsums stay where they are
procedure InferKPanelPair(a, b: PInferBlockQ8_K; aBlocks: PtrInt);

/// the plain Pascal Q4_K sums of two activation rows: InferQ4KSumsPascal per
// block and row - the yardstick of the SIMD ones
procedure InferQ4KSums2Pascal(w, x: pointer; aBlocks: PtrInt; aOut: PIntegerArray;
  aXStride: PtrInt);

/// the plain Pascal Q6_K sums of two activation rows: InferQ6KSumsPascal per
// block and row - the yardstick of the SIMD ones
procedure InferQ6KSums2Pascal(w, x: pointer; aBlocks: PtrInt; aOut: PIntegerArray;
  aXStride: PtrInt);


implementation

{$ifdef CPUAARCH64}
{$ifdef FPC}
{$ifdef OSDARWIN}
uses
  sysctl; // FPsysctlbyname
{$endif OSDARWIN}
{$endif FPC}
{$endif CPUAARCH64}

procedure InferQ8BlockDotsPascal(w, x: PInferBlockQ8_0; aBlocks: PtrInt;
  aSums: PIntegerArray);
var
  b, j: PtrInt;
  sum: integer;
begin
  for b := 0 to aBlocks - 1 do
  begin
    sum := 0; // at most 32 * 128 * 128: no overflow
    for j := 0 to 31 do
      inc(sum, integer(w^.qs[j]) * x^.qs[j]);
    aSums^[b] := sum;
    inc(w);
    inc(x);
  end;
end;

procedure InferQ8BlockDots4Pascal(w, x: PInferBlockQ8_0; aBlocks: PtrInt;
  aSums: PIntegerArray; aStride: PtrInt);
var
  b, k, j: PtrInt;
  sum: integer;
  wk, xb: PInferBlockQ8_0;
begin
  xb := x;
  for b := 0 to aBlocks - 1 do
  begin
    for k := 0 to 3 do
    begin
      wk := pointer(PAnsiChar(w) + k * aStride + b * SizeOf(TInferBlockQ8_0));
      sum := 0;
      for j := 0 to 31 do
        inc(sum, integer(wk^.qs[j]) * xb^.qs[j]);
      aSums^[b * 4 + k] := sum;
    end;
    inc(xb);
  end;
end;

procedure InferQ4KSumsPascal(w, x: pointer; aBlocks: PtrInt; aSums: PIntegerArray);
var
  b, j, l, k: PtrInt;
  s, sc, m, isum, msum: integer;
  wb: PInferBlockQ4_K;
  xb: PInferBlockQ8_K;
begin
  wb := w;
  xb := x;
  for b := 0 to aBlocks - 1 do
  begin
    isum := 0; // at most 8 * 63 * 32 * 15 * 128: fits an integer
    msum := 0;
    for j := 0 to 7 do
    begin
      // sub-block 2k: the low nibbles of qs[32k..], 2k + 1: their high ones
      k := 32 * (j shr 1);
      s := 0;
      if odd(j) then
        for l := 0 to 31 do
          inc(s, integer(wb^.qs[k + l] shr 4) * xb^.qs[32 * j + l])
      else
        for l := 0 to 31 do
          inc(s, integer(wb^.qs[k + l] and 15) * xb^.qs[32 * j + l]);
      InferScaleMinK4(j, @wb^.scales, sc, m);
      inc(isum, sc * s);
      inc(msum, m * (xb^.bsums[2 * j] + xb^.bsums[2 * j + 1]));
    end;
    aSums^[b * 2] := isum;
    aSums^[b * 2 + 1] := msum;
    inc(wb);
    inc(xb);
  end;
end;

procedure InferKPanelPair(a, b: PInferBlockQ8_K; aBlocks: PtrInt);
var
  i, n: PtrInt;
  t: array[0..63] of Int64;
  pa, pb: PInt64Array;
begin
  for n := 1 to aBlocks do
  begin
    pa := @a^.qs;
    pb := @b^.qs;
    for i := 0 to 31 do
    begin
      t[i * 2] := pa^[i];
      t[i * 2 + 1] := pb^[i];
    end;
    MoveFast(t[0], pa^, 256);
    MoveFast(t[32], pb^, 256);
    inc(a);
    inc(b);
  end;
end;

procedure InferQ4KSums2Pascal(w, x: pointer; aBlocks: PtrInt; aOut: PIntegerArray;
  aXStride: PtrInt);
var
  b: PtrInt;
begin
  for b := 0 to aBlocks - 1 do
  begin
    InferQ4KSumsPascal(PAnsiChar(w) + b * SizeOf(TInferBlockQ4_K),
      PAnsiChar(x) + b * SizeOf(TInferBlockQ8_K), 1, @aOut^[b * 4]);
    InferQ4KSumsPascal(PAnsiChar(w) + b * SizeOf(TInferBlockQ4_K),
      PAnsiChar(x) + aXStride + b * SizeOf(TInferBlockQ8_K), 1, @aOut^[b * 4 + 2]);
  end;
end;

procedure InferQ6KSums2Pascal(w, x: pointer; aBlocks: PtrInt; aOut: PIntegerArray;
  aXStride: PtrInt);
var
  b: PtrInt;
begin
  for b := 0 to aBlocks - 1 do
  begin
    InferQ6KSumsPascal(PAnsiChar(w) + b * SizeOf(TInferBlockQ6_K),
      PAnsiChar(x) + b * SizeOf(TInferBlockQ8_K), 1, @aOut^[b * 4]);
    InferQ6KSumsPascal(PAnsiChar(w) + b * SizeOf(TInferBlockQ6_K),
      PAnsiChar(x) + aXStride + b * SizeOf(TInferBlockQ8_K), 1, @aOut^[b * 4 + 2]);
  end;
end;

procedure InferQ6KSumsPascal(w, x: pointer; aBlocks: PtrInt; aSums: PIntegerArray);
var
  b, g, l, i, n, q: PtrInt;
  s, isum: integer;
  wb: PInferBlockQ6_K;
  xb: PInferBlockQ8_K;
begin
  wb := w;
  xb := x;
  for b := 0 to aBlocks - 1 do
  begin
    isum := 0; // at most 16 * 128 * 16 * 32 * 128: fits an integer
    for g := 0 to 15 do
    begin
      s := 0;
      for l := 0 to 15 do
      begin
        // the 4 low bits from ql, the 2 high ones from qh (see TInferBlockQ6_K)
        i := 16 * g + l;
        n := i shr 7;
        q := wb^.qh[32 * n + (i and 31)] shr (2 * ((i and 127) shr 5)) and 3;
        case (i and 127) shr 5 of
          0:
            q := (wb^.ql[64 * n + (i and 31)] and 15) or (q shl 4);
          1:
            q := (wb^.ql[64 * n + (i and 31) + 32] and 15) or (q shl 4);
          2:
            q := (wb^.ql[64 * n + (i and 31)] shr 4) or (q shl 4);
        else
          q := (wb^.ql[64 * n + (i and 31) + 32] shr 4) or (q shl 4);
        end;
        inc(s, integer(q - 32) * xb^.qs[i]);
      end;
      inc(isum, wb^.scales[g] * s);
    end;
    aSums^[b * 2] := isum;
    aSums^[b * 2 + 1] := 0;
    inc(wb);
    inc(xb);
  end;
end;

{$ifdef CPUAARCH64}
{$ifdef FPC}

/// NEON with SDOT: two 16-byte loads per side, two SDOT, one horizontal add
procedure Q8BlockDotsNeonDot(w, x: PInferBlockQ8_0; aBlocks: PtrInt;
  aSums: PIntegerArray); assembler; nostackframe;
asm
  // x0 = w, x1 = x, x2 = aBlocks, x3 = aSums; the 32 qs follow the 2-byte scale
  cbz x2, .Ldone
.Lloop:
  .long 0x3cc02000 // ldur q0, [x0, #2]
  .long 0x3cc12001 // ldur q1, [x0, #18]
  .long 0x3cc02022 // ldur q2, [x1, #2]
  .long 0x3cc12023 // ldur q3, [x1, #18]
  .long 0x4f000404 // movi v4.4s, #0
  .long 0x4e829404 // sdot v4.4s, v0.16b, v2.16b
  .long 0x4e839424 // sdot v4.4s, v1.16b, v3.16b
  .long 0x4eb1b884 // addv s4, v4.4s
  .long 0xbc004464 // str s4, [x3], #4
  add x0, x0, #34
  add x1, x1, #34
  subs x2, x2, #1
  b.ne .Lloop
.Ldone:
end;

/// four weight rows against one activation row: 8 SDOT per block, one load of
// the activation block; v16..v26 only (v8..v15 are callee-saved)
procedure Q8BlockDots4NeonDot(w, x: PInferBlockQ8_0; aBlocks: PtrInt;
  aSums: PIntegerArray; aStride: PtrInt); assembler; nostackframe;
asm
  // x0 = w row 0, x1 = x, x2 = aBlocks, x3 = aSums, x4 = aStride
  cbz x2, .Ldone4
  add x5, x0, x4
  add x6, x5, x4
  add x7, x6, x4
.Lloop4:
  .long 0x3cc02020 // ldur q0, [x1, #2]
  .long 0x3cc12021 // ldur q1, [x1, #18]
  .long 0x3cc02002 // ldur q2, [x0, #2]
  .long 0x3cc12003 // ldur q3, [x0, #18]
  .long 0x3cc020a5 // ldur q5, [x5, #2]
  .long 0x3cc120a6 // ldur q6, [x5, #18]
  .long 0x3cc020d0 // ldur q16, [x6, #2]
  .long 0x3cc120d1 // ldur q17, [x6, #18]
  .long 0x3cc020f2 // ldur q18, [x7, #2]
  .long 0x3cc120f3 // ldur q19, [x7, #18]
  .long 0x4f000414 // movi v20.4s, #0
  .long 0x4f000415 // movi v21.4s, #0
  .long 0x4f000416 // movi v22.4s, #0
  .long 0x4f000417 // movi v23.4s, #0
  .long 0x4e809454 // sdot v20.4s, v2.16b, v0.16b
  .long 0x4e8094b5 // sdot v21.4s, v5.16b, v0.16b
  .long 0x4e809616 // sdot v22.4s, v16.16b, v0.16b
  .long 0x4e809657 // sdot v23.4s, v18.16b, v0.16b
  .long 0x4e819474 // sdot v20.4s, v3.16b, v1.16b
  .long 0x4e8194d5 // sdot v21.4s, v6.16b, v1.16b
  .long 0x4e819636 // sdot v22.4s, v17.16b, v1.16b
  .long 0x4e819677 // sdot v23.4s, v19.16b, v1.16b
  .long 0x4eb5be98 // addp v24.4s, v20.4s, v21.4s
  .long 0x4eb7bed9 // addp v25.4s, v22.4s, v23.4s
  .long 0x4eb9bf1a // addp v26.4s, v24.4s, v25.4s - the four row sums
  .long 0x3c81047a // str q26, [x3], #16
  add x0, x0, #34
  add x1, x1, #34
  add x5, x5, #34
  add x6, x6, #34
  add x7, x7, #34
  subs x2, x2, #1
  b.ne .Lloop4
.Ldone4:
end;

/// fused Q8_0 x Q8_0 for four weight rows against one activation row, the whole
// Linear inner loop of TInferCpuFastBackend: per block the int32 sums (SDOT), then
// in float64 lanes acc[k] := acc[k] + sum[k] * (dw[k] * dx[b]) - lane-wise
// IEEE double, separate multiply and add (no FMA), so each row accumulates
// exactly as the Pascal reference does; aAcc holds the 4 start values (bias)
// and receives the 4 results
procedure Q8Linear4NeonDot(w, x: PInferBlockQ8_0; aBlocks: PtrInt;
  aDx: PDoubleArray; aStride: PtrInt; aAcc: PDoubleArray); assembler; nostackframe;
asm
  // x0 = w row 0, x1 = x, x2 = aBlocks, x3 = aDx, x4 = aStride, x5 = aAcc
  cbz x2, .Ldonel4
  add x6, x0, x4
  add x7, x6, x4
  add x9, x7, x4
  .long 0xad407cbe // ldp q30, q31, [x5]
.Lloopl4:
  .long 0x7d400012 // ldr h18, [x0]
  .long 0x7d4000d3 // ldr h19, [x6]
  .long 0x7d4000f4 // ldr h20, [x7]
  .long 0x7d400135 // ldr h21, [x9]
  .long 0x1ee2c252 // fcvt d18, h18
  .long 0x1ee2c273 // fcvt d19, h19
  .long 0x1ee2c294 // fcvt d20, h20
  .long 0x1ee2c2b5 // fcvt d21, h21
  .long 0x6e08065b // mov v27.d[0], v18.d[0]
  .long 0x6e18067b // mov v27.d[1], v19.d[0]
  .long 0x6e08069c // mov v28.d[0], v20.d[0]
  .long 0x6e1806bc // mov v28.d[1], v21.d[0]
  .long 0x4ddfcc7d // ld1r {v29.2d}, [x3], #8
  .long 0x6e7ddf7b // fmul v27.2d, v27.2d, v29.2d
  .long 0x6e7ddf9c // fmul v28.2d, v28.2d, v29.2d
  .long 0x3cc02020 // ldur q0, [x1, #2]
  .long 0x3cc12021 // ldur q1, [x1, #18]
  .long 0x3cc02002 // ldur q2, [x0, #2]
  .long 0x3cc12003 // ldur q3, [x0, #18]
  .long 0x3cc020c4 // ldur q4, [x6, #2]
  .long 0x3cc120c5 // ldur q5, [x6, #18]
  .long 0x3cc020e6 // ldur q6, [x7, #2]
  .long 0x3cc120e7 // ldur q7, [x7, #18]
  .long 0x3cc02130 // ldur q16, [x9, #2]
  .long 0x3cc12131 // ldur q17, [x9, #18]
  .long 0x4f000412 // movi v18.4s, #0x0
  .long 0x4f000413 // movi v19.4s, #0x0
  .long 0x4f000414 // movi v20.4s, #0x0
  .long 0x4f000415 // movi v21.4s, #0x0
  .long 0x4e809452 // sdot v18.4s, v2.16b, v0.16b
  .long 0x4e809493 // sdot v19.4s, v4.16b, v0.16b
  .long 0x4e8094d4 // sdot v20.4s, v6.16b, v0.16b
  .long 0x4e809615 // sdot v21.4s, v16.16b, v0.16b
  .long 0x4e819472 // sdot v18.4s, v3.16b, v1.16b
  .long 0x4e8194b3 // sdot v19.4s, v5.16b, v1.16b
  .long 0x4e8194f4 // sdot v20.4s, v7.16b, v1.16b
  .long 0x4e819635 // sdot v21.4s, v17.16b, v1.16b
  .long 0x4eb3be56 // addp v22.4s, v18.4s, v19.4s
  .long 0x4eb5be97 // addp v23.4s, v20.4s, v21.4s
  .long 0x4eb7bed8 // addp v24.4s, v22.4s, v23.4s
  .long 0x0f20a719 // sxtl v25.2d, v24.2s
  .long 0x4f20a71a // sxtl2 v26.2d, v24.4s
  .long 0x4e61db39 // scvtf v25.2d, v25.2d
  .long 0x4e61db5a // scvtf v26.2d, v26.2d
  .long 0x6e7bdf39 // fmul v25.2d, v25.2d, v27.2d
  .long 0x6e7cdf5a // fmul v26.2d, v26.2d, v28.2d
  .long 0x4e79d7de // fadd v30.2d, v30.2d, v25.2d
  .long 0x4e7ad7ff // fadd v31.2d, v31.2d, v26.2d
  add x0, x0, #34
  add x1, x1, #34
  add x6, x6, #34
  add x7, x7, #34
  add x9, x9, #34
  subs x2, x2, #1
  b.ne .Lloopl4
  .long 0xad007cbe // stp q30, q31, [x5]
.Ldonel4:
end;

/// fused Q8_0 x Q8_0 for four weight rows against TWO activation rows (x and
// x + aStride, scales aDx and aDx + aBlocks): each weight block and its scale
// are loaded once for both rows. Same per-row arithmetic as Q8Linear4NeonDot;
// aAcc holds [row A: 4, row B: 4] start values and receives the results.
// Uses v8..v15, whose low halves are callee-saved: d8..d15 kept on the stack
procedure Q8Linear4x2NeonDot(w, x: PInferBlockQ8_0; aBlocks: PtrInt;
  aDx: PDoubleArray; aStride: PtrInt; aAcc: PDoubleArray); assembler; nostackframe;
asm
  // x0 = w row 0, x1 = x row A, x2 = aBlocks, x3 = aDx row A, x4 = aStride,
  // x5 = aAcc; x6/x7/x9 = w rows 1..3, x11 = x row B, x10 = aDx row B
  cbz x2, .Ldone42
  add x6, x0, x4
  add x7, x6, x4
  add x9, x7, x4
  add x11, x1, x4
  .long 0x8b020c6a // add x10, x3, x2, lsl #3
  .long 0x6dbc27e8 // stp d8, d9, [sp, #-64]!
  .long 0x6d012fea // stp d10, d11, [sp, #16]
  .long 0x6d0237ec // stp d12, d13, [sp, #32]
  .long 0x6d033fee // stp d14, d15, [sp, #48]
  .long 0xad4074bc // ldp q28, q29, [x5]
  .long 0xad417cbe // ldp q30, q31, [x5, #32]
.Lloop42:
  .long 0x7d400014 // ldr h20, [x0]
  .long 0x7d4000d5 // ldr h21, [x6]
  .long 0x7d4000f6 // ldr h22, [x7]
  .long 0x7d400137 // ldr h23, [x9]
  .long 0x1ee2c294 // fcvt d20, h20
  .long 0x1ee2c2b5 // fcvt d21, h21
  .long 0x1ee2c2d6 // fcvt d22, h22
  .long 0x1ee2c2f7 // fcvt d23, h23
  .long 0x6e08068e // mov v14.d[0], v20.d[0]
  .long 0x6e1806ae // mov v14.d[1], v21.d[0]
  .long 0x6e0806cf // mov v15.d[0], v22.d[0]
  .long 0x6e1806ef // mov v15.d[1], v23.d[0]
  .long 0x3cc02020 // ldur q0, [x1, #2]
  .long 0x3cc12021 // ldur q1, [x1, #18]
  .long 0x3cc02162 // ldur q2, [x11, #2]
  .long 0x3cc12163 // ldur q3, [x11, #18]
  .long 0x3cc02004 // ldur q4, [x0, #2]
  .long 0x3cc12005 // ldur q5, [x0, #18]
  .long 0x3cc020c6 // ldur q6, [x6, #2]
  .long 0x3cc120c7 // ldur q7, [x6, #18]
  .long 0x3cc020f0 // ldur q16, [x7, #2]
  .long 0x3cc120f1 // ldur q17, [x7, #18]
  .long 0x3cc02132 // ldur q18, [x9, #2]
  .long 0x3cc12133 // ldur q19, [x9, #18]
  .long 0x4f000414 // movi v20.4s, #0x0
  .long 0x4f000415 // movi v21.4s, #0x0
  .long 0x4f000416 // movi v22.4s, #0x0
  .long 0x4f000417 // movi v23.4s, #0x0
  .long 0x4f000418 // movi v24.4s, #0x0
  .long 0x4f000419 // movi v25.4s, #0x0
  .long 0x4f00041a // movi v26.4s, #0x0
  .long 0x4f00041b // movi v27.4s, #0x0
  .long 0x4e809494 // sdot v20.4s, v4.16b, v0.16b
  .long 0x4e8094d5 // sdot v21.4s, v6.16b, v0.16b
  .long 0x4e809616 // sdot v22.4s, v16.16b, v0.16b
  .long 0x4e809657 // sdot v23.4s, v18.16b, v0.16b
  .long 0x4e829498 // sdot v24.4s, v4.16b, v2.16b
  .long 0x4e8294d9 // sdot v25.4s, v6.16b, v2.16b
  .long 0x4e82961a // sdot v26.4s, v16.16b, v2.16b
  .long 0x4e82965b // sdot v27.4s, v18.16b, v2.16b
  .long 0x4e8194b4 // sdot v20.4s, v5.16b, v1.16b
  .long 0x4e8194f5 // sdot v21.4s, v7.16b, v1.16b
  .long 0x4e819636 // sdot v22.4s, v17.16b, v1.16b
  .long 0x4e819677 // sdot v23.4s, v19.16b, v1.16b
  .long 0x4e8394b8 // sdot v24.4s, v5.16b, v3.16b
  .long 0x4e8394f9 // sdot v25.4s, v7.16b, v3.16b
  .long 0x4e83963a // sdot v26.4s, v17.16b, v3.16b
  .long 0x4e83967b // sdot v27.4s, v19.16b, v3.16b
  .long 0x4eb5be88 // addp v8.4s, v20.4s, v21.4s
  .long 0x4eb7bec9 // addp v9.4s, v22.4s, v23.4s
  .long 0x4ea9bd0a // addp v10.4s, v8.4s, v9.4s
  .long 0x4eb9bf0b // addp v11.4s, v24.4s, v25.4s
  .long 0x4ebbbf4c // addp v12.4s, v26.4s, v27.4s
  .long 0x4eacbd6d // addp v13.4s, v11.4s, v12.4s
  .long 0x0f20a554 // sxtl v20.2d, v10.2s
  .long 0x4f20a555 // sxtl2 v21.2d, v10.4s
  .long 0x0f20a5b6 // sxtl v22.2d, v13.2s
  .long 0x4f20a5b7 // sxtl2 v23.2d, v13.4s
  .long 0x4e61da94 // scvtf v20.2d, v20.2d
  .long 0x4e61dab5 // scvtf v21.2d, v21.2d
  .long 0x4e61dad6 // scvtf v22.2d, v22.2d
  .long 0x4e61daf7 // scvtf v23.2d, v23.2d
  .long 0x4ddfcc78 // ld1r {v24.2d}, [x3], #8
  .long 0x4ddfcd59 // ld1r {v25.2d}, [x10], #8
  .long 0x6e78ddda // fmul v26.2d, v14.2d, v24.2d
  .long 0x6e78ddfb // fmul v27.2d, v15.2d, v24.2d
  .long 0x6e7ade94 // fmul v20.2d, v20.2d, v26.2d
  .long 0x6e7bdeb5 // fmul v21.2d, v21.2d, v27.2d
  .long 0x6e79ddda // fmul v26.2d, v14.2d, v25.2d
  .long 0x6e79ddfb // fmul v27.2d, v15.2d, v25.2d
  .long 0x6e7aded6 // fmul v22.2d, v22.2d, v26.2d
  .long 0x6e7bdef7 // fmul v23.2d, v23.2d, v27.2d
  .long 0x4e74d79c // fadd v28.2d, v28.2d, v20.2d
  .long 0x4e75d7bd // fadd v29.2d, v29.2d, v21.2d
  .long 0x4e76d7de // fadd v30.2d, v30.2d, v22.2d
  .long 0x4e77d7ff // fadd v31.2d, v31.2d, v23.2d
  add x0, x0, #34
  add x1, x1, #34
  add x6, x6, #34
  add x7, x7, #34
  add x9, x9, #34
  add x11, x11, #34
  subs x2, x2, #1
  b.ne .Lloop42
  .long 0xad0074bc // stp q28, q29, [x5]
  .long 0xad017cbe // stp q30, q31, [x5, #32]
  .long 0x6d433fee // ldp d14, d15, [sp, #48]
  .long 0x6d4237ec // ldp d12, d13, [sp, #32]
  .long 0x6d412fea // ldp d10, d11, [sp, #16]
  .long 0x6cc427e8 // ldp d8, d9, [sp], #64
.Ldone42:
end;

/// FP32 Q8_0 x Q8_0 for four weight rows against two activation rows (the fast
// arithmetic, ggml's way): per block the exact int32 SDOT lane sums are
// converted to float and multiply-added (FMA) by the float scale dw * dx into
// four float lanes per output; the lanes are added (pairwise) only at the end.
// aOut receives [row A: 4, row B: 4] dot products without bias. Not the double
// reference - checked against it within a tolerance. For one activation row
// pass xB = xA. Uses v8..v15: d8..d15 kept on the stack
procedure Q8DotF32x4x2NeonDot(w, xA, xB: PInferBlockQ8_0; aBlocks: PtrInt;
  aDxA, aDxB: PSingleArray; aStride: PtrInt; aOut: PSingleArray); assembler; nostackframe;
asm
  // x0 = w row 0, x1 = xA, x2 = xB, x3 = aBlocks, x4 = aDxA, x5 = aDxB,
  // x6 = aStride, x7 = aOut; x9/x10/x11 = w rows 1..3
  add x9, x0, x6
  add x10, x9, x6
  add x11, x10, x6
  .long 0x6dbc27e8 // stp d8, d9, [sp, #-64]!
  .long 0x6d012fea // stp d10, d11, [sp, #16]
  .long 0x6d0237ec // stp d12, d13, [sp, #32]
  .long 0x6d033fee // stp d14, d15, [sp, #48]
  .long 0x4f000418 // movi v24.4s, #0x0
  .long 0x4f000419 // movi v25.4s, #0x0
  .long 0x4f00041a // movi v26.4s, #0x0
  .long 0x4f00041b // movi v27.4s, #0x0
  .long 0x4f00041c // movi v28.4s, #0x0
  .long 0x4f00041d // movi v29.4s, #0x0
  .long 0x4f00041e // movi v30.4s, #0x0
  .long 0x4f00041f // movi v31.4s, #0x0
  cbz x3, .Lendf42
.Lloopf42:
  .long 0x0d404014 // ld1 {v20.h}[0], [x0]
  .long 0x0d404934 // ld1 {v20.h}[1], [x9]
  .long 0x0d405154 // ld1 {v20.h}[2], [x10]
  .long 0x0d405974 // ld1 {v20.h}[3], [x11]
  .long 0x0e217a94 // fcvtl v20.4s, v20.4h
  .long 0x4ddfc895 // ld1r {v21.4s}, [x4], #4
  .long 0x4ddfc8b6 // ld1r {v22.4s}, [x5], #4
  .long 0x6e35de95 // fmul v21.4s, v20.4s, v21.4s
  .long 0x6e36de96 // fmul v22.4s, v20.4s, v22.4s
  .long 0x3cc02020 // ldur q0, [x1, #2]
  .long 0x3cc12021 // ldur q1, [x1, #18]
  .long 0x3cc02042 // ldur q2, [x2, #2]
  .long 0x3cc12043 // ldur q3, [x2, #18]
  .long 0x3cc02004 // ldur q4, [x0, #2]
  .long 0x3cc12005 // ldur q5, [x0, #18]
  .long 0x3cc02126 // ldur q6, [x9, #2]
  .long 0x3cc12127 // ldur q7, [x9, #18]
  .long 0x3cc02150 // ldur q16, [x10, #2]
  .long 0x3cc12151 // ldur q17, [x10, #18]
  .long 0x3cc02172 // ldur q18, [x11, #2]
  .long 0x3cc12173 // ldur q19, [x11, #18]
  .long 0x4f000408 // movi v8.4s, #0x0
  .long 0x4f000409 // movi v9.4s, #0x0
  .long 0x4f00040a // movi v10.4s, #0x0
  .long 0x4f00040b // movi v11.4s, #0x0
  .long 0x4f00040c // movi v12.4s, #0x0
  .long 0x4f00040d // movi v13.4s, #0x0
  .long 0x4f00040e // movi v14.4s, #0x0
  .long 0x4f00040f // movi v15.4s, #0x0
  .long 0x4e809488 // sdot v8.4s, v4.16b, v0.16b
  .long 0x4e8094c9 // sdot v9.4s, v6.16b, v0.16b
  .long 0x4e80960a // sdot v10.4s, v16.16b, v0.16b
  .long 0x4e80964b // sdot v11.4s, v18.16b, v0.16b
  .long 0x4e82948c // sdot v12.4s, v4.16b, v2.16b
  .long 0x4e8294cd // sdot v13.4s, v6.16b, v2.16b
  .long 0x4e82960e // sdot v14.4s, v16.16b, v2.16b
  .long 0x4e82964f // sdot v15.4s, v18.16b, v2.16b
  .long 0x4e8194a8 // sdot v8.4s, v5.16b, v1.16b
  .long 0x4e8194e9 // sdot v9.4s, v7.16b, v1.16b
  .long 0x4e81962a // sdot v10.4s, v17.16b, v1.16b
  .long 0x4e81966b // sdot v11.4s, v19.16b, v1.16b
  .long 0x4e8394ac // sdot v12.4s, v5.16b, v3.16b
  .long 0x4e8394ed // sdot v13.4s, v7.16b, v3.16b
  .long 0x4e83962e // sdot v14.4s, v17.16b, v3.16b
  .long 0x4e83966f // sdot v15.4s, v19.16b, v3.16b
  .long 0x4e21d908 // scvtf v8.4s, v8.4s
  .long 0x4e21d929 // scvtf v9.4s, v9.4s
  .long 0x4e21d94a // scvtf v10.4s, v10.4s
  .long 0x4e21d96b // scvtf v11.4s, v11.4s
  .long 0x4e21d98c // scvtf v12.4s, v12.4s
  .long 0x4e21d9ad // scvtf v13.4s, v13.4s
  .long 0x4e21d9ce // scvtf v14.4s, v14.4s
  .long 0x4e21d9ef // scvtf v15.4s, v15.4s
  .long 0x4f951118 // fmla v24.4s, v8.4s, v21.s[0]
  .long 0x4fb51139 // fmla v25.4s, v9.4s, v21.s[1]
  .long 0x4f95195a // fmla v26.4s, v10.4s, v21.s[2]
  .long 0x4fb5197b // fmla v27.4s, v11.4s, v21.s[3]
  .long 0x4f96119c // fmla v28.4s, v12.4s, v22.s[0]
  .long 0x4fb611bd // fmla v29.4s, v13.4s, v22.s[1]
  .long 0x4f9619de // fmla v30.4s, v14.4s, v22.s[2]
  .long 0x4fb619ff // fmla v31.4s, v15.4s, v22.s[3]
  add x0, x0, #34
  add x1, x1, #34
  add x2, x2, #34
  add x9, x9, #34
  add x10, x10, #34
  add x11, x11, #34
  subs x3, x3, #1
  b.ne .Lloopf42
.Lendf42:
  .long 0x6e39d718 // faddp v24.4s, v24.4s, v25.4s
  .long 0x6e3bd75a // faddp v26.4s, v26.4s, v27.4s
  .long 0x6e3ad718 // faddp v24.4s, v24.4s, v26.4s
  .long 0x6e3dd79c // faddp v28.4s, v28.4s, v29.4s
  .long 0x6e3fd7de // faddp v30.4s, v30.4s, v31.4s
  .long 0x6e3ed79c // faddp v28.4s, v28.4s, v30.4s
  .long 0xad0070f8 // stp q24, q28, [x7]
  .long 0x6d433fee // ldp d14, d15, [sp, #48]
  .long 0x6d4237ec // ldp d12, d13, [sp, #32]
  .long 0x6d412fea // ldp d10, d11, [sp, #16]
  .long 0x6cc427e8 // ldp d8, d9, [sp], #64
end;

/// aOut[j] := dot(q, k + j * aStride) over aDim singles (aDim a multiple of 16),
// for j in 0 .. aKeys - 1: four float lanes per 16 values, FMA, pairwise sum
procedure DotsF32Neon(q, k: PSingle; aStride, aKeys, aDim: PtrInt;
  aOut: PSingleArray); assembler; nostackframe;
asm
  // x0 = q, x1 = k, x2 = aStride (bytes), x3 = aKeys, x4 = aDim, x5 = aOut
  cbz x3, .Ldonedots
.Lkeydots:
  mov x6, x1
  mov x7, x0
  mov x8, x4
  .long 0x4f000400 // movi v0.4s, #0
  .long 0x4f000401 // movi v1.4s, #0
  .long 0x4f000402 // movi v2.4s, #0
  .long 0x4f000403 // movi v3.4s, #0
.Ldimdots:
  .long 0x4cdf28e4 // ld1 {v4.4s-v7.4s}, [x7], #64
  .long 0x4cdf28d0 // ld1 {v16.4s-v19.4s}, [x6], #64
  .long 0x4e30cc80 // fmla v0.4s, v4.4s, v16.4s
  .long 0x4e31cca1 // fmla v1.4s, v5.4s, v17.4s
  .long 0x4e32ccc2 // fmla v2.4s, v6.4s, v18.4s
  .long 0x4e33cce3 // fmla v3.4s, v7.4s, v19.4s
  subs x8, x8, #16
  b.ne .Ldimdots
  .long 0x4e21d400 // fadd v0.4s, v0.4s, v1.4s
  .long 0x4e23d442 // fadd v2.4s, v2.4s, v3.4s
  .long 0x4e22d400 // fadd v0.4s, v0.4s, v2.4s
  .long 0x6e20d400 // faddp v0.4s, v0.4s, v0.4s
  .long 0x7e30d800 // faddp s0, v0.2s
  .long 0xbc0044a0 // str s0, [x5], #4
  add x1, x1, x2
  subs x3, x3, #1
  b.ne .Lkeydots
.Ldonedots:
end;

/// y[0 .. aDim) += sum over j of p[j] * (v + j * aStride)[0 .. aDim), aDim a
// multiple of 16, j in order; y stays in L1 between the keys
procedure AxpyRowsF32Neon(p, v: PSingle; aStride, aKeys, aDim: PtrInt;
  y: PSingleArray); assembler; nostackframe;
asm
  // x0 = p, x1 = v, x2 = aStride (bytes), x3 = aKeys, x4 = aDim, x5 = y
  cbz x3, .Ldoneaxpy
.Lkeyaxpy:
  .long 0x4ddfc81f // ld1r {v31.4s}, [x0], #4
  mov x6, x1
  mov x7, x5
  mov x8, x4
.Ldimaxpy:
  .long 0x4cdf28c4 // ld1 {v4.4s-v7.4s}, [x6], #64
  .long 0x4c4028f0 // ld1 {v16.4s-v19.4s}, [x7]
  .long 0x4e3fcc90 // fmla v16.4s, v4.4s, v31.4s
  .long 0x4e3fccb1 // fmla v17.4s, v5.4s, v31.4s
  .long 0x4e3fccd2 // fmla v18.4s, v6.4s, v31.4s
  .long 0x4e3fccf3 // fmla v19.4s, v7.4s, v31.4s
  .long 0x4c9f28f0 // st1 {v16.4s-v19.4s}, [x7], #64
  subs x8, x8, #16
  b.ne .Ldimaxpy
  add x1, x1, x2
  subs x3, x3, #1
  b.ne .Lkeyaxpy
.Ldoneaxpy:
end;

/// TInferDeltaRowsF32: per row two passes of 16 values, four float lanes per
// accumulator, FMA, pairwise sums; the row stays in L1 between the passes
procedure DeltaRowsF32Neon(s, k, q, v: PSingle; aRows, aDim: PtrInt;
  aCoef, aOut: PSingleArray); assembler; nostackframe;
asm
  // x0 = s, x1 = k, x2 = q, x3 = v, x4 = aRows, x5 = aDim, x6 = aCoef,
  // x7 = aOut; v30 = the decay in every lane, s29 = beta
  cbz x4, .Ldonedelta
  .long 0x4d40c8de // ld1r {v30.4s}, [x6]
  .long 0xbd4004dd // ldr s29, [x6, #4]
.Lrowdelta:
  mov x10, x0
  mov x11, x1
  mov x12, x5
  .long 0x4f000400 // movi v0.4s, #0
  .long 0x4f000401 // movi v1.4s, #0
  .long 0x4f000402 // movi v2.4s, #0
  .long 0x4f000403 // movi v3.4s, #0
.Ldecaydelta:
  // r := r * decay, kept; v0..v3 += r * k
  .long 0x4c402944 // ld1 {v4.4s-v7.4s}, [x10]
  .long 0x4cdf2970 // ld1 {v16.4s-v19.4s}, [x11], #64
  .long 0x6e3edc84 // fmul v4.4s, v4.4s, v30.4s
  .long 0x6e3edca5 // fmul v5.4s, v5.4s, v30.4s
  .long 0x6e3edcc6 // fmul v6.4s, v6.4s, v30.4s
  .long 0x6e3edce7 // fmul v7.4s, v7.4s, v30.4s
  .long 0x4c9f2944 // st1 {v4.4s-v7.4s}, [x10], #64
  .long 0x4e30cc80 // fmla v0.4s, v4.4s, v16.4s
  .long 0x4e31cca1 // fmla v1.4s, v5.4s, v17.4s
  .long 0x4e32ccc2 // fmla v2.4s, v6.4s, v18.4s
  .long 0x4e33cce3 // fmla v3.4s, v7.4s, v19.4s
  subs x12, x12, #16
  b.ne .Ldecaydelta
  .long 0x4e21d400 // fadd v0.4s, v0.4s, v1.4s
  .long 0x4e23d442 // fadd v2.4s, v2.4s, v3.4s
  .long 0x4e22d400 // fadd v0.4s, v0.4s, v2.4s
  .long 0x6e20d400 // faddp v0.4s, v0.4s, v0.4s
  .long 0x7e30d800 // faddp s0, v0.2s
  // delta := (v[j] - r . k) * beta in every lane of v20
  .long 0xbc404461 // ldr s1, [x3], #4
  .long 0x1e203821 // fsub s1, s1, s0
  .long 0x1e3d0821 // fmul s1, s1, s29
  .long 0x4e040434 // dup v20.4s, v1.s[0]
  mov x10, x0
  mov x11, x1
  mov x13, x2
  mov x12, x5
  .long 0x4f000400 // movi v0.4s, #0
  .long 0x4f000401 // movi v1.4s, #0
  .long 0x4f000402 // movi v2.4s, #0
  .long 0x4f000403 // movi v3.4s, #0
.Lupdatedelta:
  // r := r + delta * k, kept; v0..v3 += r * q
  .long 0x4c402944 // ld1 {v4.4s-v7.4s}, [x10]
  .long 0x4cdf2970 // ld1 {v16.4s-v19.4s}, [x11], #64
  .long 0x4cdf29b8 // ld1 {v24.4s-v27.4s}, [x13], #64
  .long 0x4e34ce04 // fmla v4.4s, v16.4s, v20.4s
  .long 0x4e34ce25 // fmla v5.4s, v17.4s, v20.4s
  .long 0x4e34ce46 // fmla v6.4s, v18.4s, v20.4s
  .long 0x4e34ce67 // fmla v7.4s, v19.4s, v20.4s
  .long 0x4c9f2944 // st1 {v4.4s-v7.4s}, [x10], #64
  .long 0x4e38cc80 // fmla v0.4s, v4.4s, v24.4s
  .long 0x4e39cca1 // fmla v1.4s, v5.4s, v25.4s
  .long 0x4e3accc2 // fmla v2.4s, v6.4s, v26.4s
  .long 0x4e3bcce3 // fmla v3.4s, v7.4s, v27.4s
  subs x12, x12, #16
  b.ne .Lupdatedelta
  .long 0x4e21d400 // fadd v0.4s, v0.4s, v1.4s
  .long 0x4e23d442 // fadd v2.4s, v2.4s, v3.4s
  .long 0x4e22d400 // fadd v0.4s, v0.4s, v2.4s
  .long 0x6e20d400 // faddp v0.4s, v0.4s, v0.4s
  .long 0x7e30d800 // faddp s0, v0.2s
  .long 0xbc0044e0 // str s0, [x7], #4
  mov x0, x10 // the next row follows this one
  subs x4, x4, #1
  b.ne .Lrowdelta
.Ldonedelta:
end;

/// quantize aBlocks blocks of 32 singles at x into Q8_0 blocks at y, exactly
// as InferQuantizeRowQ8_0: d = max|x| / 127 (single, kept as FP16 rounded to
// nearest even), q = x * (1 / d) rounded to nearest even (FCVTNS, as ggml's NEON
// path), all q = 0 when d <= 2^-128; returns 0, or 1 + the index of the first
// block holding a NaN or an infinity (nothing is written for it or after it)
function Q8QuantizeRowNeon(x: PSingle; aBlocks: PtrInt;
  y: PInferBlockQ8_0): PtrInt; assembler; nostackframe;
asm
  // x0 = x, x1 = aBlocks, x2 = y; x11 = aBlocks for the status
  mov x11, x1
  cbz x1, .Lokq
  .long 0x52a85fc9 // mov w9, #0x42fe0000 // #1123942400
  .long 0x1e270139 // fmov s25, w9
  .long 0x12b01009 // mov w9, #0x7f7fffff // #2139095039
  .long 0x1e270138 // fmov s24, w9
  .long 0x52a00409 // mov w9, #0x200000 // #2097152
  .long 0x1e27013a // fmov s26, w9
  .long 0x1e2e101b // fmov s27, #1.000000000000000000e+00
  .long 0x529e0009 // mov w9, #0xf000
  .long 0x72a8efe9 // movk w9, #0x477f, lsl #16
  .long 0x1e27013d // fmov s29, w9 (65520.0)
.Lloopq:
  .long 0x4cdf2800 // ld1 {v0.4s-v3.4s}, [x0], #64
  .long 0x4cdf2804 // ld1 {v4.4s-v7.4s}, [x0], #64
  .long 0x4ea0f810 // fabs v16.4s, v0.4s
  .long 0x4ea0f831 // fabs v17.4s, v1.4s
  .long 0x4ea0f852 // fabs v18.4s, v2.4s
  .long 0x4ea0f873 // fabs v19.4s, v3.4s
  .long 0x4ea0f894 // fabs v20.4s, v4.4s
  .long 0x4ea0f8b5 // fabs v21.4s, v5.4s
  .long 0x4ea0f8d6 // fabs v22.4s, v6.4s
  .long 0x4ea0f8f7 // fabs v23.4s, v7.4s
  .long 0x4e31f610 // fmax v16.4s, v16.4s, v17.4s
  .long 0x4e33f652 // fmax v18.4s, v18.4s, v19.4s
  .long 0x4e35f694 // fmax v20.4s, v20.4s, v21.4s
  .long 0x4e37f6d6 // fmax v22.4s, v22.4s, v23.4s
  .long 0x4e32f610 // fmax v16.4s, v16.4s, v18.4s
  .long 0x4e36f694 // fmax v20.4s, v20.4s, v22.4s
  .long 0x4e34f610 // fmax v16.4s, v16.4s, v20.4s
  .long 0x6e30fa10 // fmaxv s16, v16.4s
  .long 0x1e382200 // fcmp s16, s24
  b.vs .Lbadq
  b.gt .Lbadq
  .long 0x1e391a11 // fdiv s17, s16, s25
  // a scale beyond the largest half: +Inf, written as bits - fcvt would
  // raise the overflow trap FPC enables (InferSingleToHalf gives the same)
  .long 0x1e3d2220 // fcmp s17, s29 (65520: rounds to +Inf in FP16)
  b.ge .Lhinfq
  .long 0x1e23c233 // fcvt h19, s17
  .long 0x7d000053 // str h19, [x2]
  b .Lhdoneq
.Lhinfq:
  .long 0x528f8009 // mov w9, #0x7c00
  .long 0x79000049 // strh w9, [x2]
.Lhdoneq:
  .long 0x1e3a2220 // fcmp s17, s26
  b.ls .Lzeroq
  .long 0x1e311b74 // fdiv s20, s27, s17
  .long 0x4f949000 // fmul v0.4s, v0.4s, v20.s[0]
  .long 0x4f949021 // fmul v1.4s, v1.4s, v20.s[0]
  .long 0x4f949042 // fmul v2.4s, v2.4s, v20.s[0]
  .long 0x4f949063 // fmul v3.4s, v3.4s, v20.s[0]
  .long 0x4f949084 // fmul v4.4s, v4.4s, v20.s[0]
  .long 0x4f9490a5 // fmul v5.4s, v5.4s, v20.s[0]
  .long 0x4f9490c6 // fmul v6.4s, v6.4s, v20.s[0]
  .long 0x4f9490e7 // fmul v7.4s, v7.4s, v20.s[0]
  .long 0x4e21a800 // fcvtns v0.4s, v0.4s
  .long 0x4e21a821 // fcvtns v1.4s, v1.4s
  .long 0x4e21a842 // fcvtns v2.4s, v2.4s
  .long 0x4e21a863 // fcvtns v3.4s, v3.4s
  .long 0x4e21a884 // fcvtns v4.4s, v4.4s
  .long 0x4e21a8a5 // fcvtns v5.4s, v5.4s
  .long 0x4e21a8c6 // fcvtns v6.4s, v6.4s
  .long 0x4e21a8e7 // fcvtns v7.4s, v7.4s
  .long 0x0e614800 // sqxtn v0.4h, v0.4s
  .long 0x4e614820 // sqxtn2 v0.8h, v1.4s
  .long 0x0e614842 // sqxtn v2.4h, v2.4s
  .long 0x4e614862 // sqxtn2 v2.8h, v3.4s
  .long 0x0e614884 // sqxtn v4.4h, v4.4s
  .long 0x4e6148a4 // sqxtn2 v4.8h, v5.4s
  .long 0x0e6148c6 // sqxtn v6.4h, v6.4s
  .long 0x4e6148e6 // sqxtn2 v6.8h, v7.4s
  .long 0x0e214800 // sqxtn v0.8b, v0.8h
  .long 0x4e214840 // sqxtn2 v0.16b, v2.8h
  .long 0x0e214884 // sqxtn v4.8b, v4.8h
  .long 0x4e2148c4 // sqxtn2 v4.16b, v6.8h
  .long 0x3c802040 // stur q0, [x2, #2]
  .long 0x3c812044 // stur q4, [x2, #18]
  b .Lnextq
.Lzeroq:
  .long 0x4f00041c // movi v28.4s, #0x0
  .long 0x3c80205c // stur q28, [x2, #2]
  .long 0x3c81205c // stur q28, [x2, #18]
.Lnextq:
  add x2, x2, #34
  subs x1, x1, #1
  b.ne .Lloopq
.Lokq:
  mov x0, #0
  b .Lretq
.Lbadq:
  sub x0, x11, x1
  add x0, x0, #1
.Lretq:
end;

/// the integer sums of one Q4_K weight row with a Q8_K row, in memory order: per
// block b four int32 that add up to isum at aOut + 128 * b, and four of msum behind them
// - v0..v7, v16..v31, x0..x10; the opcodes from clang (aarch64), the
//   disassembly beside each
procedure Q4KRowSumsNeonDot(w, x: pointer; aBlocks: PtrInt; aOut: pointer);
  assembler; nostackframe;
asm
  // x0 = w (144-byte blocks), x1 = x (292-byte Q8_K blocks), x2 = aBlocks,
  // x3 = aOut
  cbz x2, .Lendks4
  .long 0x4f01e7fe // movi v30.16b, #0x3f
  .long 0x4f00e5ff // movi v31.16b, #0x0f
.Lblockks4:
  add x9, x1, #4
  add x10, x1, #260
  .long 0x4c40a554 // ld1 {v20.8h-v21.8h}, [x10]
  .long 0x4e75be95 // addp v21.8h, v20.8h, v21.8h
  .long 0x3dc00010 // ldr q16, [x0]
  .long 0x4e3e1e11 // and v17.16b, v16.16b, v30.16b
  .long 0x6f0a0612 // ushr v18.16b, v16.16b, #6
  .long 0x4e3f1e00 // and v0.16b, v16.16b, v31.16b
  .long 0x6f0c0601 // ushr v1.16b, v16.16b, #4
  .long 0x4f0c5652 // shl v18.16b, v18.16b, #4
  .long 0x4e817800 // zip2 v0.4s, v0.4s, v1.4s
  .long 0x6e126252 // ext v18.16b, v18.16b, v18.16b, #12
  .long 0x6e112231 // ext v17.16b, v17.16b, v17.16b, #4
  .long 0x4eb21c00 // orr v0.16b, v0.16b, v18.16b
  .long 0x6e004000 // ext v0.16b, v0.16b, v0.16b, #8
  .long 0x4e803a30 // zip1 v16.4s, v17.4s, v0.4s
  .long 0x2f08a611 // ushll v17.8h, v16.8b, #0
  .long 0x6f08a610 // ushll2 v16.8h, v16.16b, #0
  .long 0x2f10a632 // ushll v18.4s, v17.4h, #0
  .long 0x6f10a633 // ushll2 v19.4s, v17.8h, #0
  .long 0x0e75c216 // smull v22.4s, v16.4h, v21.4h
  .long 0x4e758216 // smlal2 v22.4s, v16.8h, v21.8h
  .long 0xad408400 // ldp q0, q1, [x0, #16]
  .long 0x4f000404 // movi v4.4s, #0
  .long 0x4f000405 // movi v5.4s, #0
  .long 0xad404530 // ldp q16, q17, [x9, #0]
  .long 0x6f0c0402 // ushr v2.16b, v0.16b, #4
  .long 0x6f0c0423 // ushr v3.16b, v1.16b, #4
  .long 0x4e3f1c00 // and v0.16b, v0.16b, v31.16b
  .long 0x4e3f1c21 // and v1.16b, v1.16b, v31.16b
  .long 0x4e909404 // sdot v4.4s, v0.16b, v16.16b
  .long 0x4e919424 // sdot v4.4s, v1.16b, v17.16b
  .long 0xad414530 // ldp q16, q17, [x9, #32]
  .long 0x4e909445 // sdot v5.4s, v2.16b, v16.16b
  .long 0x4e919465 // sdot v5.4s, v3.16b, v17.16b
  .long 0xad418400 // ldp q0, q1, [x0, #48]
  .long 0x4f000406 // movi v6.4s, #0
  .long 0x4f000407 // movi v7.4s, #0
  .long 0xad424530 // ldp q16, q17, [x9, #64]
  .long 0x6f0c0402 // ushr v2.16b, v0.16b, #4
  .long 0x6f0c0423 // ushr v3.16b, v1.16b, #4
  .long 0x4e3f1c00 // and v0.16b, v0.16b, v31.16b
  .long 0x4e3f1c21 // and v1.16b, v1.16b, v31.16b
  .long 0x4e909406 // sdot v6.4s, v0.16b, v16.16b
  .long 0x4e919426 // sdot v6.4s, v1.16b, v17.16b
  .long 0xad434530 // ldp q16, q17, [x9, #96]
  .long 0x4e909447 // sdot v7.4s, v2.16b, v16.16b
  .long 0x4e919467 // sdot v7.4s, v3.16b, v17.16b
  .long 0x4ea5bc84 // addp v4.4s, v4.4s, v5.4s
  .long 0x4ea7bcc6 // addp v6.4s, v6.4s, v7.4s
  .long 0x4ea6bc84 // addp v4.4s, v4.4s, v6.4s
  .long 0x4eb29c9a // mul v26.4s, v4.4s, v18.4s
  .long 0xad428400 // ldp q0, q1, [x0, #80]
  .long 0x4f000404 // movi v4.4s, #0
  .long 0x4f000405 // movi v5.4s, #0
  .long 0xad444530 // ldp q16, q17, [x9, #128]
  .long 0x6f0c0402 // ushr v2.16b, v0.16b, #4
  .long 0x6f0c0423 // ushr v3.16b, v1.16b, #4
  .long 0x4e3f1c00 // and v0.16b, v0.16b, v31.16b
  .long 0x4e3f1c21 // and v1.16b, v1.16b, v31.16b
  .long 0x4e909404 // sdot v4.4s, v0.16b, v16.16b
  .long 0x4e919424 // sdot v4.4s, v1.16b, v17.16b
  .long 0xad454530 // ldp q16, q17, [x9, #160]
  .long 0x4e909445 // sdot v5.4s, v2.16b, v16.16b
  .long 0x4e919465 // sdot v5.4s, v3.16b, v17.16b
  .long 0xad438400 // ldp q0, q1, [x0, #112]
  .long 0x4f000406 // movi v6.4s, #0
  .long 0x4f000407 // movi v7.4s, #0
  .long 0xad464530 // ldp q16, q17, [x9, #192]
  .long 0x6f0c0402 // ushr v2.16b, v0.16b, #4
  .long 0x6f0c0423 // ushr v3.16b, v1.16b, #4
  .long 0x4e3f1c00 // and v0.16b, v0.16b, v31.16b
  .long 0x4e3f1c21 // and v1.16b, v1.16b, v31.16b
  .long 0x4e909406 // sdot v6.4s, v0.16b, v16.16b
  .long 0x4e919426 // sdot v6.4s, v1.16b, v17.16b
  .long 0xad474530 // ldp q16, q17, [x9, #224]
  .long 0x4e909447 // sdot v7.4s, v2.16b, v16.16b
  .long 0x4e919467 // sdot v7.4s, v3.16b, v17.16b
  .long 0x4ea5bc84 // addp v4.4s, v4.4s, v5.4s
  .long 0x4ea7bcc6 // addp v6.4s, v6.4s, v7.4s
  .long 0x4ea6bc84 // addp v4.4s, v4.4s, v6.4s
  .long 0x4eb3949a // mla v26.4s, v4.4s, v19.4s
  .long 0xac84587a // stp q26, q22, [x3], #128
  add x0, x0, #144
  add x1, x1, #292
  subs x2, x2, #1
  b.ne .Lblockks4
.Lendks4:
end;

/// the double arithmetic of four Q4_K rows on the sums of Q4KRowSumsNeonDot, as
// the reference does it: no fused operations
// - v0..v6, v16, v17, v22..v29, x0..x12
procedure Q4KRowsTailNeon(w, x: pointer; aBlocks, aWStride: PtrInt;
  aAcc: PDoubleArray; aSums: pointer); assembler; nostackframe;
asm
  // x0 = w, x1 = x, x2 = aBlocks, x3 = aWStride, x4 = aAcc, x5 = aSums
  cbz x2, .Lendkt4
  add x6, x0, x3
  add x7, x6, x3
  add x8, x7, x3
  .long 0xad404490 // ldp q16, q17, [x4]
.Lblockkt4:
  .long 0xad4058ba // ldp q26, q22, [x5, #0]
  .long 0xad415cbb // ldp q27, q23, [x5, #32]
  .long 0xad4260bc // ldp q28, q24, [x5, #64]
  .long 0xad4364bd // ldp q29, q25, [x5, #96]
  add x5, x5, #128
  .long 0x4ebbbf5a // addp v26.4s, v26.4s, v27.4s
  .long 0x4ebdbf9c // addp v28.4s, v28.4s, v29.4s
  .long 0x4ebcbf40 // addp v0.4s, v26.4s, v28.4s
  .long 0x4eb7bed6 // addp v22.4s, v22.4s, v23.4s
  .long 0x4eb9bf18 // addp v24.4s, v24.4s, v25.4s
  .long 0x4eb8bec1 // addp v1.4s, v22.4s, v24.4s
  .long 0xbd400024 // ldr s4, [x1]
  .long 0x1e22c084 // fcvt d4, s4
  .long 0x7d400002 // ldr h2, [x0]
  .long 0x0d4048c2 // ld1 {v2.h}[1], [x6]
  .long 0x0d4050e2 // ld1 {v2.h}[2], [x7]
  .long 0x0d405902 // ld1 {v2.h}[3], [x8]
  .long 0x0e217842 // fcvtl v2.4s, v2.4h
  .long 0x0f20a405 // sxtl v5.2d, v0.2s
  .long 0x4f20a406 // sxtl2 v6.2d, v0.4s
  .long 0x4e617843 // fcvtl2 v3.2d, v2.4s
  .long 0x0e617842 // fcvtl v2.2d, v2.2s
  .long 0x4e61d8a5 // scvtf v5.2d, v5.2d
  .long 0x4e61d8c6 // scvtf v6.2d, v6.2d
  .long 0x4fc49042 // fmul v2.2d, v2.2d, v4.d[0]
  .long 0x4fc49063 // fmul v3.2d, v3.2d, v4.d[0]
  .long 0x6e65dc45 // fmul v5.2d, v2.2d, v5.2d
  .long 0x6e66dc66 // fmul v6.2d, v3.2d, v6.2d
  .long 0x4e65d610 // fadd v16.2d, v16.2d, v5.2d
  .long 0x4e66d631 // fadd v17.2d, v17.2d, v6.2d
  add x12, x0, #2
  .long 0x7d400182 // ldr h2, [x12]
  add x12, x6, #2
  .long 0x0d404982 // ld1 {v2.h}[1], [x12]
  add x12, x7, #2
  .long 0x0d405182 // ld1 {v2.h}[2], [x12]
  add x12, x8, #2
  .long 0x0d405982 // ld1 {v2.h}[3], [x12]
  .long 0x0e217842 // fcvtl v2.4s, v2.4h
  .long 0x0f20a425 // sxtl v5.2d, v1.2s
  .long 0x4f20a426 // sxtl2 v6.2d, v1.4s
  .long 0x4e617843 // fcvtl2 v3.2d, v2.4s
  .long 0x0e617842 // fcvtl v2.2d, v2.2s
  .long 0x4e61d8a5 // scvtf v5.2d, v5.2d
  .long 0x4e61d8c6 // scvtf v6.2d, v6.2d
  .long 0x4fc49042 // fmul v2.2d, v2.2d, v4.d[0]
  .long 0x4fc49063 // fmul v3.2d, v3.2d, v4.d[0]
  .long 0x6e65dc45 // fmul v5.2d, v2.2d, v5.2d
  .long 0x6e66dc66 // fmul v6.2d, v3.2d, v6.2d
  .long 0x4ee5d610 // fsub v16.2d, v16.2d, v5.2d
  .long 0x4ee6d631 // fsub v17.2d, v17.2d, v6.2d
  add x0, x0, #144
  add x6, x6, #144
  add x7, x7, #144
  add x8, x8, #144
  add x1, x1, #292
  subs x2, x2, #1
  b.ne .Lblockkt4
  .long 0xad004490 // stp q16, q17, [x4]
.Lendkt4:
end;

/// the integer sums of one Q6_K weight row with a Q8_K row, in memory order: per
// block b four int32 that add up to isum at aOut + 128 * b
// - v0..v7, v16..v31, x0..x10; the opcodes from clang (aarch64), the
//   disassembly beside each
procedure Q6KRowSumsNeonDot(w, x: pointer; aBlocks: PtrInt; aOut: pointer);
  assembler; nostackframe;
asm
  // x0 = w (210-byte blocks), x1 = x (292-byte Q8_K blocks), x2 = aBlocks,
  // x3 = aOut
  cbz x2, .Lendks6
  .long 0x4f01e7fe // movi v30.16b, #0x3f
  .long 0x4f01e61f // movi v31.16b, #0x30
.Lblockks6:
  add x9, x1, #4
  add x10, x1, #260
  .long 0x4c40a554 // ld1 {v20.8h-v21.8h}, [x10]
  .long 0x3dc03010 // ldr q16, [x0, #192]
  .long 0x4f00041a // movi v26.4s, #0
  .long 0x0f08a611 // sxtl v17.8h, v16.8b
  .long 0x4f08a612 // sxtl2 v18.8h, v16.16b
  .long 0x0e74a23a // smlsl v26.4s, v17.4h, v20.4h
  .long 0x4e521a33 // uzp1 v19.8h, v17.8h, v18.8h
  .long 0x4e525a30 // uzp2 v16.8h, v17.8h, v18.8h
  .long 0x4e74a23a // smlsl2 v26.4s, v17.8h, v20.8h
  .long 0x0e75a25a // smlsl v26.4s, v18.4h, v21.4h
  .long 0x4e75a25a // smlsl2 v26.4s, v18.8h, v21.8h
  .long 0x0f10a671 // sxtl v17.4s, v19.4h
  .long 0x4f10a672 // sxtl2 v18.4s, v19.8h
  .long 0x0f10a613 // sxtl v19.4s, v16.4h
  .long 0x4f10a610 // sxtl2 v16.4s, v16.8h
  .long 0x4f25575a // shl v26.4s, v26.4s, #5
  .long 0x3dc00000 // ldr q0, [x0, #0]
  .long 0x3dc00801 // ldr q1, [x0, #32]
  .long 0x3dc02002 // ldr q2, [x0, #128]
  .long 0x6f0c0404 // ushr v4.16b, v0.16b, #4
  .long 0x6f0c0425 // ushr v5.16b, v1.16b, #4
  .long 0x6f0e0443 // ushr v3.16b, v2.16b, #2
  .long 0x6f0c5440 // sli v0.16b, v2.16b, #4
  .long 0x4e3f1c46 // and v6.16b, v2.16b, v31.16b
  .long 0x6f0c5461 // sli v1.16b, v3.16b, #4
  .long 0x4e3f1c67 // and v7.16b, v3.16b, v31.16b
  .long 0x4e3e1c00 // and v0.16b, v0.16b, v30.16b
  .long 0x4e3e1c21 // and v1.16b, v1.16b, v30.16b
  .long 0x4ea61c84 // orr v4.16b, v4.16b, v6.16b
  .long 0x4ea71ca5 // orr v5.16b, v5.16b, v7.16b
  .long 0x3dc00136 // ldr q22, [x9, #0]
  .long 0x3dc00937 // ldr q23, [x9, #32]
  .long 0x3dc01138 // ldr q24, [x9, #64]
  .long 0x3dc01939 // ldr q25, [x9, #96]
  .long 0x4f000402 // movi v2.4s, #0
  .long 0x4f000403 // movi v3.4s, #0
  .long 0x4f000406 // movi v6.4s, #0
  .long 0x4f000407 // movi v7.4s, #0
  .long 0x4e969402 // sdot v2.4s, v0.16b, v22.16b
  .long 0x4e979423 // sdot v3.4s, v1.16b, v23.16b
  .long 0x4e989486 // sdot v6.4s, v4.16b, v24.16b
  .long 0x4e9994a7 // sdot v7.4s, v5.16b, v25.16b
  .long 0x4ea3bc42 // addp v2.4s, v2.4s, v3.4s
  .long 0x4ea7bcc6 // addp v6.4s, v6.4s, v7.4s
  .long 0x4ea6bc42 // addp v2.4s, v2.4s, v6.4s
  .long 0x4eb1945a // mla v26.4s, v2.4s, v17.4s
  .long 0x3dc00400 // ldr q0, [x0, #16]
  .long 0x3dc00c01 // ldr q1, [x0, #48]
  .long 0x3dc02402 // ldr q2, [x0, #144]
  .long 0x6f0c0404 // ushr v4.16b, v0.16b, #4
  .long 0x6f0c0425 // ushr v5.16b, v1.16b, #4
  .long 0x6f0e0443 // ushr v3.16b, v2.16b, #2
  .long 0x6f0c5440 // sli v0.16b, v2.16b, #4
  .long 0x4e3f1c46 // and v6.16b, v2.16b, v31.16b
  .long 0x6f0c5461 // sli v1.16b, v3.16b, #4
  .long 0x4e3f1c67 // and v7.16b, v3.16b, v31.16b
  .long 0x4e3e1c00 // and v0.16b, v0.16b, v30.16b
  .long 0x4e3e1c21 // and v1.16b, v1.16b, v30.16b
  .long 0x4ea61c84 // orr v4.16b, v4.16b, v6.16b
  .long 0x4ea71ca5 // orr v5.16b, v5.16b, v7.16b
  .long 0x3dc00536 // ldr q22, [x9, #16]
  .long 0x3dc00d37 // ldr q23, [x9, #48]
  .long 0x3dc01538 // ldr q24, [x9, #80]
  .long 0x3dc01d39 // ldr q25, [x9, #112]
  .long 0x4f000402 // movi v2.4s, #0
  .long 0x4f000403 // movi v3.4s, #0
  .long 0x4f000406 // movi v6.4s, #0
  .long 0x4f000407 // movi v7.4s, #0
  .long 0x4e969402 // sdot v2.4s, v0.16b, v22.16b
  .long 0x4e979423 // sdot v3.4s, v1.16b, v23.16b
  .long 0x4e989486 // sdot v6.4s, v4.16b, v24.16b
  .long 0x4e9994a7 // sdot v7.4s, v5.16b, v25.16b
  .long 0x4ea3bc42 // addp v2.4s, v2.4s, v3.4s
  .long 0x4ea7bcc6 // addp v6.4s, v6.4s, v7.4s
  .long 0x4ea6bc42 // addp v2.4s, v2.4s, v6.4s
  .long 0x4eb3945a // mla v26.4s, v2.4s, v19.4s
  .long 0x3dc01000 // ldr q0, [x0, #64]
  .long 0x3dc01801 // ldr q1, [x0, #96]
  .long 0x3dc02802 // ldr q2, [x0, #160]
  .long 0x6f0c0404 // ushr v4.16b, v0.16b, #4
  .long 0x6f0c0425 // ushr v5.16b, v1.16b, #4
  .long 0x6f0e0443 // ushr v3.16b, v2.16b, #2
  .long 0x6f0c5440 // sli v0.16b, v2.16b, #4
  .long 0x4e3f1c46 // and v6.16b, v2.16b, v31.16b
  .long 0x6f0c5461 // sli v1.16b, v3.16b, #4
  .long 0x4e3f1c67 // and v7.16b, v3.16b, v31.16b
  .long 0x4e3e1c00 // and v0.16b, v0.16b, v30.16b
  .long 0x4e3e1c21 // and v1.16b, v1.16b, v30.16b
  .long 0x4ea61c84 // orr v4.16b, v4.16b, v6.16b
  .long 0x4ea71ca5 // orr v5.16b, v5.16b, v7.16b
  .long 0x3dc02136 // ldr q22, [x9, #128]
  .long 0x3dc02937 // ldr q23, [x9, #160]
  .long 0x3dc03138 // ldr q24, [x9, #192]
  .long 0x3dc03939 // ldr q25, [x9, #224]
  .long 0x4f000402 // movi v2.4s, #0
  .long 0x4f000403 // movi v3.4s, #0
  .long 0x4f000406 // movi v6.4s, #0
  .long 0x4f000407 // movi v7.4s, #0
  .long 0x4e969402 // sdot v2.4s, v0.16b, v22.16b
  .long 0x4e979423 // sdot v3.4s, v1.16b, v23.16b
  .long 0x4e989486 // sdot v6.4s, v4.16b, v24.16b
  .long 0x4e9994a7 // sdot v7.4s, v5.16b, v25.16b
  .long 0x4ea3bc42 // addp v2.4s, v2.4s, v3.4s
  .long 0x4ea7bcc6 // addp v6.4s, v6.4s, v7.4s
  .long 0x4ea6bc42 // addp v2.4s, v2.4s, v6.4s
  .long 0x4eb2945a // mla v26.4s, v2.4s, v18.4s
  .long 0x3dc01400 // ldr q0, [x0, #80]
  .long 0x3dc01c01 // ldr q1, [x0, #112]
  .long 0x3dc02c02 // ldr q2, [x0, #176]
  .long 0x6f0c0404 // ushr v4.16b, v0.16b, #4
  .long 0x6f0c0425 // ushr v5.16b, v1.16b, #4
  .long 0x6f0e0443 // ushr v3.16b, v2.16b, #2
  .long 0x6f0c5440 // sli v0.16b, v2.16b, #4
  .long 0x4e3f1c46 // and v6.16b, v2.16b, v31.16b
  .long 0x6f0c5461 // sli v1.16b, v3.16b, #4
  .long 0x4e3f1c67 // and v7.16b, v3.16b, v31.16b
  .long 0x4e3e1c00 // and v0.16b, v0.16b, v30.16b
  .long 0x4e3e1c21 // and v1.16b, v1.16b, v30.16b
  .long 0x4ea61c84 // orr v4.16b, v4.16b, v6.16b
  .long 0x4ea71ca5 // orr v5.16b, v5.16b, v7.16b
  .long 0x3dc02536 // ldr q22, [x9, #144]
  .long 0x3dc02d37 // ldr q23, [x9, #176]
  .long 0x3dc03538 // ldr q24, [x9, #208]
  .long 0x3dc03d39 // ldr q25, [x9, #240]
  .long 0x4f000402 // movi v2.4s, #0
  .long 0x4f000403 // movi v3.4s, #0
  .long 0x4f000406 // movi v6.4s, #0
  .long 0x4f000407 // movi v7.4s, #0
  .long 0x4e969402 // sdot v2.4s, v0.16b, v22.16b
  .long 0x4e979423 // sdot v3.4s, v1.16b, v23.16b
  .long 0x4e989486 // sdot v6.4s, v4.16b, v24.16b
  .long 0x4e9994a7 // sdot v7.4s, v5.16b, v25.16b
  .long 0x4ea3bc42 // addp v2.4s, v2.4s, v3.4s
  .long 0x4ea7bcc6 // addp v6.4s, v6.4s, v7.4s
  .long 0x4ea6bc42 // addp v2.4s, v2.4s, v6.4s
  .long 0x4eb0945a // mla v26.4s, v2.4s, v16.4s
  .long 0x3c88047a // str q26, [x3], #128
  add x0, x0, #210
  add x1, x1, #292
  subs x2, x2, #1
  b.ne .Lblockks6
.Lendks6:
end;

/// the double arithmetic of four Q6_K rows on the sums of Q6KRowSumsNeonDot, as
// the reference does it: no fused operations
// - v0, v2..v6, v16, v17, v26..v29, x0..x12
procedure Q6KRowsTailNeon(w, x: pointer; aBlocks, aWStride: PtrInt;
  aAcc: PDoubleArray; aSums: pointer); assembler; nostackframe;
asm
  // x0 = w, x1 = x, x2 = aBlocks, x3 = aWStride, x4 = aAcc, x5 = aSums
  cbz x2, .Lendkt6
  add x6, x0, x3
  add x7, x6, x3
  add x8, x7, x3
  .long 0xad404490 // ldp q16, q17, [x4]
.Lblockkt6:
  .long 0x3dc000ba // ldr q26, [x5]
  .long 0x3dc008bb // ldr q27, [x5, #32]
  .long 0x3dc010bc // ldr q28, [x5, #64]
  .long 0x3dc018bd // ldr q29, [x5, #96]
  add x5, x5, #128
  .long 0x4ebbbf5a // addp v26.4s, v26.4s, v27.4s
  .long 0x4ebdbf9c // addp v28.4s, v28.4s, v29.4s
  .long 0x4ebcbf40 // addp v0.4s, v26.4s, v28.4s
  .long 0xbd400024 // ldr s4, [x1]
  .long 0x1e22c084 // fcvt d4, s4
  add x12, x0, #208
  .long 0x7d400182 // ldr h2, [x12]
  add x12, x6, #208
  .long 0x0d404982 // ld1 {v2.h}[1], [x12]
  add x12, x7, #208
  .long 0x0d405182 // ld1 {v2.h}[2], [x12]
  add x12, x8, #208
  .long 0x0d405982 // ld1 {v2.h}[3], [x12]
  .long 0x0e217842 // fcvtl v2.4s, v2.4h
  .long 0x0f20a405 // sxtl v5.2d, v0.2s
  .long 0x4f20a406 // sxtl2 v6.2d, v0.4s
  .long 0x4e617843 // fcvtl2 v3.2d, v2.4s
  .long 0x0e617842 // fcvtl v2.2d, v2.2s
  .long 0x4e61d8a5 // scvtf v5.2d, v5.2d
  .long 0x4e61d8c6 // scvtf v6.2d, v6.2d
  .long 0x4fc49042 // fmul v2.2d, v2.2d, v4.d[0]
  .long 0x4fc49063 // fmul v3.2d, v3.2d, v4.d[0]
  .long 0x6e65dc45 // fmul v5.2d, v2.2d, v5.2d
  .long 0x6e66dc66 // fmul v6.2d, v3.2d, v6.2d
  .long 0x4e65d610 // fadd v16.2d, v16.2d, v5.2d
  .long 0x4e66d631 // fadd v17.2d, v17.2d, v6.2d
  add x0, x0, #210
  add x6, x6, #210
  add x7, x7, #210
  add x8, x8, #210
  add x1, x1, #292
  subs x2, x2, #1
  b.ne .Lblockkt6
  .long 0xad004490 // stp q16, q17, [x4]
.Lendkt6:
end;

const
  /// blocks of one weight row before the next row of the four
  KROWS4_BLOCKS = 16;

/// TInferKDotRows4 for Q4_K: the rows one after the other, up to 4096 quants of
// each - weights come from memory, and short pieces of four rows in turn made
// the decode slower there
procedure Q4KDotRows4Neon(w, x: pointer; aBlocks, aWStride: PtrInt;
  aAcc: PDoubleArray);
var
  sums: array[0..KROWS4_BLOCKS * 32 - 1] of integer;
  n, k: PtrInt;
begin
  while aBlocks > 0 do
  begin
    n := aBlocks;
    if n > KROWS4_BLOCKS then
      n := KROWS4_BLOCKS;
    for k := 0 to 3 do
      Q4KRowSumsNeonDot(PAnsiChar(w) + k * aWStride, x, n, @sums[k * 8]);
    Q4KRowsTailNeon(w, x, n, aWStride, aAcc, @sums);
    w := PAnsiChar(w) + n * SizeOf(TInferBlockQ4_K);
    x := PAnsiChar(x) + n * SizeOf(TInferBlockQ8_K);
    dec(aBlocks, n);
  end;
end;

/// TInferKDotRows4 for Q6_K: the rows one after the other, up to 4096 quants of
// each - weights come from memory, and short pieces of four rows in turn made
// the decode slower there
procedure Q6KDotRows4Neon(w, x: pointer; aBlocks, aWStride: PtrInt;
  aAcc: PDoubleArray);
var
  sums: array[0..KROWS4_BLOCKS * 32 - 1] of integer;
  n, k: PtrInt;
begin
  while aBlocks > 0 do
  begin
    n := aBlocks;
    if n > KROWS4_BLOCKS then
      n := KROWS4_BLOCKS;
    for k := 0 to 3 do
      Q6KRowSumsNeonDot(PAnsiChar(w) + k * aWStride, x, n, @sums[k * 8]);
    Q6KRowsTailNeon(w, x, n, aWStride, aAcc, @sums);
    w := PAnsiChar(w) + n * SizeOf(TInferBlockQ6_K);
    x := PAnsiChar(x) + n * SizeOf(TInferBlockQ8_K);
    dec(aBlocks, n);
  end;
end;

/// the quants of KPanelUnpackNeon, Q4_K: aBlocks blocks of a weight row at w
// to every fourth group of eight bytes from y on
// - plain NEON, v0..v5, v31; the opcodes from clang (aarch64), the disassembly
//   beside each
procedure Q4KPanelQuantsNeon(w, y: pointer; aBlocks: PtrInt); assembler; nostackframe;
asm
  // x0 = w (144-byte blocks), x1 = y (1664-byte blocks), x2 = aBlocks
  cbz x2, .Lendku4
  .long 0x4f00e5ff // movi v31.16b, #0xf
  mov x5, #32
.Lblockku4:
  add x4, x0, #16
  mov x3, x1
  .long 0x52800086 // mov w6, #4
.Lpartku4:
  .long 0xacc10480 // ldp q0, q1, [x4], #32
  .long 0x4e3f1c02 // and v2.16b, v0.16b, v31.16b
  .long 0x4e3f1c23 // and v3.16b, v1.16b, v31.16b
  .long 0x6f0c0404 // ushr v4.16b, v0.16b, #4
  .long 0x6f0c0425 // ushr v5.16b, v1.16b, #4
  .long 0x0d858462 // st1 {v2.d}[0], [x3], x5
  .long 0x4d858462 // st1 {v2.d}[1], [x3], x5
  .long 0x0d858463 // st1 {v3.d}[0], [x3], x5
  .long 0x4d858463 // st1 {v3.d}[1], [x3], x5
  .long 0x0d858464 // st1 {v4.d}[0], [x3], x5
  .long 0x4d858464 // st1 {v4.d}[1], [x3], x5
  .long 0x0d858465 // st1 {v5.d}[0], [x3], x5
  .long 0x4d858465 // st1 {v5.d}[1], [x3], x5
  .long 0x710004c6 // subs w6, w6, #1
  b.ne .Lpartku4
  add x0, x0, #144
  add x1, x1, #1664
  subs x2, x2, #1
  b.ne .Lblockku4
.Lendku4:
end;

/// the quants of KPanelUnpackNeon, Q6_K, less 32 (see Q4KPanelQuantsNeon)
// - plain NEON, v0..v6, v16..v23, v29..v31
procedure Q6KPanelQuantsNeon(w, y: pointer; aBlocks: PtrInt); assembler; nostackframe;
asm
  // x0 = w (210-byte blocks), x1 = y (1664-byte blocks), x2 = aBlocks
  cbz x2, .Lendku6
  .long 0x4f00e5ff // movi v31.16b, #0xf
  .long 0x4f01e61e // movi v30.16b, #0x30
  .long 0x4f01e41d // movi v29.16b, #0x20
  mov x5, #32
.Lblockku6:
  mov x4, x0
  add x7, x0, #128
  mov x3, x1
  .long 0x52800046 // mov w6, #2
.Lpartku6:
  .long 0x4cdf2080 // ld1 {v0.16b-v3.16b}, [x4], #64
  .long 0xacc114e4 // ldp q4, q5, [x7], #32
  .long 0x4e3f1c10 // and v16.16b, v0.16b, v31.16b
  .long 0x4f0c5486 // shl v6.16b, v4.16b, #4
  .long 0x4e3e1cc6 // and v6.16b, v6.16b, v30.16b
  .long 0x4ea61e10 // orr v16.16b, v16.16b, v6.16b
  .long 0x6e3d8610 // sub v16.16b, v16.16b, v29.16b
  .long 0x4e3f1c31 // and v17.16b, v1.16b, v31.16b
  .long 0x4f0c54a6 // shl v6.16b, v5.16b, #4
  .long 0x4e3e1cc6 // and v6.16b, v6.16b, v30.16b
  .long 0x4ea61e31 // orr v17.16b, v17.16b, v6.16b
  .long 0x6e3d8631 // sub v17.16b, v17.16b, v29.16b
  .long 0x4e3f1c52 // and v18.16b, v2.16b, v31.16b
  .long 0x4f0a5486 // shl v6.16b, v4.16b, #2
  .long 0x4e3e1cc6 // and v6.16b, v6.16b, v30.16b
  .long 0x4ea61e52 // orr v18.16b, v18.16b, v6.16b
  .long 0x6e3d8652 // sub v18.16b, v18.16b, v29.16b
  .long 0x4e3f1c73 // and v19.16b, v3.16b, v31.16b
  .long 0x4f0a54a6 // shl v6.16b, v5.16b, #2
  .long 0x4e3e1cc6 // and v6.16b, v6.16b, v30.16b
  .long 0x4ea61e73 // orr v19.16b, v19.16b, v6.16b
  .long 0x6e3d8673 // sub v19.16b, v19.16b, v29.16b
  .long 0x6f0c0414 // ushr v20.16b, v0.16b, #4
  .long 0x4e3e1c86 // and v6.16b, v4.16b, v30.16b
  .long 0x4ea61e94 // orr v20.16b, v20.16b, v6.16b
  .long 0x6e3d8694 // sub v20.16b, v20.16b, v29.16b
  .long 0x6f0c0435 // ushr v21.16b, v1.16b, #4
  .long 0x4e3e1ca6 // and v6.16b, v5.16b, v30.16b
  .long 0x4ea61eb5 // orr v21.16b, v21.16b, v6.16b
  .long 0x6e3d86b5 // sub v21.16b, v21.16b, v29.16b
  .long 0x6f0c0456 // ushr v22.16b, v2.16b, #4
  .long 0x6f0e0486 // ushr v6.16b, v4.16b, #2
  .long 0x4e3e1cc6 // and v6.16b, v6.16b, v30.16b
  .long 0x4ea61ed6 // orr v22.16b, v22.16b, v6.16b
  .long 0x6e3d86d6 // sub v22.16b, v22.16b, v29.16b
  .long 0x6f0c0477 // ushr v23.16b, v3.16b, #4
  .long 0x6f0e04a6 // ushr v6.16b, v5.16b, #2
  .long 0x4e3e1cc6 // and v6.16b, v6.16b, v30.16b
  .long 0x4ea61ef7 // orr v23.16b, v23.16b, v6.16b
  .long 0x6e3d86f7 // sub v23.16b, v23.16b, v29.16b
  .long 0x0d858470 // st1 {v16.d}[0], [x3], x5
  .long 0x4d858470 // st1 {v16.d}[1], [x3], x5
  .long 0x0d858471 // st1 {v17.d}[0], [x3], x5
  .long 0x4d858471 // st1 {v17.d}[1], [x3], x5
  .long 0x0d858472 // st1 {v18.d}[0], [x3], x5
  .long 0x4d858472 // st1 {v18.d}[1], [x3], x5
  .long 0x0d858473 // st1 {v19.d}[0], [x3], x5
  .long 0x4d858473 // st1 {v19.d}[1], [x3], x5
  .long 0x0d858474 // st1 {v20.d}[0], [x3], x5
  .long 0x4d858474 // st1 {v20.d}[1], [x3], x5
  .long 0x0d858475 // st1 {v21.d}[0], [x3], x5
  .long 0x4d858475 // st1 {v21.d}[1], [x3], x5
  .long 0x0d858476 // st1 {v22.d}[0], [x3], x5
  .long 0x4d858476 // st1 {v22.d}[1], [x3], x5
  .long 0x0d858477 // st1 {v23.d}[0], [x3], x5
  .long 0x4d858477 // st1 {v23.d}[1], [x3], x5
  .long 0x710004c6 // subs w6, w6, #1
  b.ne .Lpartku6
  add x0, x0, #210
  add x1, x1, #1664
  subs x2, x2, #1
  b.ne .Lblockku6
.Lendku6:
end;

/// TInferKPanelUnpack
procedure KPanelUnpackNeon(w: pointer; aType: TInferDType; aBlocks, aRow: PtrInt;
  y: PInferBlockKPanel);
var
  b, g: PtrInt;
  sc, m: integer;
  w4: PInferBlockQ4_K;
  w6: PInferBlockQ6_K;
begin
  if aType = idtQ4_K then
  begin
    Q4KPanelQuantsNeon(w, @y^.qs[0, aRow], aBlocks);
    w4 := w;
    for b := 1 to aBlocks do
    begin
      for g := 0 to 7 do
      begin
        InferScaleMinK4(g, @w4^.scales, sc, m);
        y^.scales[g, aRow * 2] := sc;
        y^.scales[g, aRow * 2 + 1] := sc;
        y^.mins[g, aRow] := m;
      end;
      y^.d[aRow] := INFER_HALF[w4^.d];
      y^.dmin[aRow] := INFER_HALF[w4^.dmin];
      inc(w4);
      inc(y);
    end;
  end
  else
  begin
    Q6KPanelQuantsNeon(w, @y^.qs[0, aRow], aBlocks);
    w6 := w;
    for b := 1 to aBlocks do
    begin
      for g := 0 to 15 do
      begin
        sc := w6^.scales[g];
        y^.scales[g, aRow * 2] := sc;
        y^.scales[g, aRow * 2 + 1] := sc;
      end;
      y^.d[aRow] := INFER_HALF[w6^.d];
      inc(w6);
      inc(y);
    end;
  end;
end;

/// TInferKPanel4x4 with SMMLA: eight quants of two weight rows times eight of
// two activation rows each, exact int32 sums, then the double arithmetic of
// the reference without fused operations
// - needs FEAT_I8MM; v0..v7, v16..v31, x0..x14; the opcodes from clang
//   (aarch64), the disassembly beside each
procedure KPanel4x4NeonMm(w: PInferBlockKPanel; x: pointer; aBlocks: PtrInt;
  aAcc: PDoubleArray; aXStride, aNoMins: PtrInt); assembler; nostackframe;
asm
  // x0 = w, x1 = x (292-byte Q8_K blocks), x2 = aBlocks, x3 = aAcc,
  // x4 = aXStride, x5 = aNoMins
  cbz x2, .Lendkp
  add x6, x1, x4
  add x7, x6, x4
  add x8, x7, x4
.Lblockkp:
  .long 0x4f000414 // movi v20.4s, #0
  .long 0x4f000415 // movi v21.4s, #0
  .long 0x4f000416 // movi v22.4s, #0
  .long 0x4f000417 // movi v23.4s, #0
  add x9, x1, #4
  add x10, x7, #4
  mov x11, x0
  add x12, x0, #1024
  .long 0x5280004d // mov w13, #2
.Lhalfkp:
  cbnz x5, .Lsixkp
  .long 0x5280008e // mov w14, #4
.Lfourkp:
  .long 0x4f000410 // movi v16.4s, #0
  .long 0x4f000411 // movi v17.4s, #0
  .long 0x4f000412 // movi v18.4s, #0
  .long 0x4f000413 // movi v19.4s, #0
  .long 0xacc10520 // ldp q0, q1, [x9], #32
  .long 0xacc10d42 // ldp q2, q3, [x10], #32
  .long 0xacc11564 // ldp q4, q5, [x11], #32
  .long 0xacc11d66 // ldp q6, q7, [x11], #32
  .long 0x4e80a490 // smmla v16.4s, v4.16b, v0.16b
  .long 0x4e82a491 // smmla v17.4s, v4.16b, v2.16b
  .long 0x4e80a4b2 // smmla v18.4s, v5.16b, v0.16b
  .long 0x4e82a4b3 // smmla v19.4s, v5.16b, v2.16b
  .long 0x4e81a4d0 // smmla v16.4s, v6.16b, v1.16b
  .long 0x4e83a4d1 // smmla v17.4s, v6.16b, v3.16b
  .long 0x4e81a4f2 // smmla v18.4s, v7.16b, v1.16b
  .long 0x4e83a4f3 // smmla v19.4s, v7.16b, v3.16b
  .long 0xacc10520 // ldp q0, q1, [x9], #32
  .long 0xacc10d42 // ldp q2, q3, [x10], #32
  .long 0xacc11564 // ldp q4, q5, [x11], #32
  .long 0xacc11d66 // ldp q6, q7, [x11], #32
  .long 0x4e80a490 // smmla v16.4s, v4.16b, v0.16b
  .long 0x4e82a491 // smmla v17.4s, v4.16b, v2.16b
  .long 0x4e80a4b2 // smmla v18.4s, v5.16b, v0.16b
  .long 0x4e82a4b3 // smmla v19.4s, v5.16b, v2.16b
  .long 0x4e81a4d0 // smmla v16.4s, v6.16b, v1.16b
  .long 0x4e83a4d1 // smmla v17.4s, v6.16b, v3.16b
  .long 0x4e81a4f2 // smmla v18.4s, v7.16b, v1.16b
  .long 0x4e83a4f3 // smmla v19.4s, v7.16b, v3.16b
  .long 0xacc16598 // ldp q24, q25, [x12], #32
  .long 0x4eb89614 // mla v20.4s, v16.4s, v24.4s
  .long 0x4eb89635 // mla v21.4s, v17.4s, v24.4s
  .long 0x4eb99656 // mla v22.4s, v18.4s, v25.4s
  .long 0x4eb99677 // mla v23.4s, v19.4s, v25.4s
  .long 0x710005ce // subs w14, w14, #1
  b.ne .Lfourkp
  b .Lnextkp
.Lsixkp:
  .long 0x5280010e // mov w14, #8
.Lsixteenkp:
  .long 0x4f000410 // movi v16.4s, #0
  .long 0x4f000411 // movi v17.4s, #0
  .long 0x4f000412 // movi v18.4s, #0
  .long 0x4f000413 // movi v19.4s, #0
  .long 0xacc10520 // ldp q0, q1, [x9], #32
  .long 0xacc10d42 // ldp q2, q3, [x10], #32
  .long 0xacc11564 // ldp q4, q5, [x11], #32
  .long 0xacc11d66 // ldp q6, q7, [x11], #32
  .long 0x4e80a490 // smmla v16.4s, v4.16b, v0.16b
  .long 0x4e82a491 // smmla v17.4s, v4.16b, v2.16b
  .long 0x4e80a4b2 // smmla v18.4s, v5.16b, v0.16b
  .long 0x4e82a4b3 // smmla v19.4s, v5.16b, v2.16b
  .long 0x4e81a4d0 // smmla v16.4s, v6.16b, v1.16b
  .long 0x4e83a4d1 // smmla v17.4s, v6.16b, v3.16b
  .long 0x4e81a4f2 // smmla v18.4s, v7.16b, v1.16b
  .long 0x4e83a4f3 // smmla v19.4s, v7.16b, v3.16b
  .long 0xacc16598 // ldp q24, q25, [x12], #32
  .long 0x4eb89614 // mla v20.4s, v16.4s, v24.4s
  .long 0x4eb89635 // mla v21.4s, v17.4s, v24.4s
  .long 0x4eb99656 // mla v22.4s, v18.4s, v25.4s
  .long 0x4eb99677 // mla v23.4s, v19.4s, v25.4s
  .long 0x710005ce // subs w14, w14, #1
  b.ne .Lsixteenkp
.Lnextkp:
  add x9, x6, #4
  add x10, x8, #4
  .long 0x710005ad // subs w13, w13, #1
  b.ne .Lhalfkp
  add x12, x0, #1600
  .long 0xad404590 // ldp q16, q17, [x12]
  cbnz x5, .Lnominkp
  .long 0xad414d92 // ldp q18, q19, [x12, #32]
  add x12, x0, #1536
  .long 0x4c402580 // ld1 {v0.8h-v3.8h}, [x12]
  add x12, x1, #260
  .long 0x4c40a598 // ld1 {v24.8h-v25.8h}, [x12]
  .long 0x4e79bf04 // addp v4.8h, v24.8h, v25.8h
  add x12, x6, #260
  .long 0x4c40a598 // ld1 {v24.8h-v25.8h}, [x12]
  .long 0x4e79bf05 // addp v5.8h, v24.8h, v25.8h
  add x12, x7, #260
  .long 0x4c40a598 // ld1 {v24.8h-v25.8h}, [x12]
  .long 0x4e79bf06 // addp v6.8h, v24.8h, v25.8h
  add x12, x8, #260
  .long 0x4c40a598 // ld1 {v24.8h-v25.8h}, [x12]
  .long 0x4e79bf07 // addp v7.8h, v24.8h, v25.8h
  .long 0x0f44a01a // smull v26.4s, v0.4h, v4.h[0]
  .long 0x0f45a01b // smull v27.4s, v0.4h, v5.h[0]
  .long 0x0f46a01c // smull v28.4s, v0.4h, v6.h[0]
  .long 0x0f47a01d // smull v29.4s, v0.4h, v7.h[0]
  .long 0x4f54201a // smlal2 v26.4s, v0.8h, v4.h[1]
  .long 0x4f55201b // smlal2 v27.4s, v0.8h, v5.h[1]
  .long 0x4f56201c // smlal2 v28.4s, v0.8h, v6.h[1]
  .long 0x4f57201d // smlal2 v29.4s, v0.8h, v7.h[1]
  .long 0x0f64203a // smlal v26.4s, v1.4h, v4.h[2]
  .long 0x0f65203b // smlal v27.4s, v1.4h, v5.h[2]
  .long 0x0f66203c // smlal v28.4s, v1.4h, v6.h[2]
  .long 0x0f67203d // smlal v29.4s, v1.4h, v7.h[2]
  .long 0x4f74203a // smlal2 v26.4s, v1.8h, v4.h[3]
  .long 0x4f75203b // smlal2 v27.4s, v1.8h, v5.h[3]
  .long 0x4f76203c // smlal2 v28.4s, v1.8h, v6.h[3]
  .long 0x4f77203d // smlal2 v29.4s, v1.8h, v7.h[3]
  .long 0x0f44285a // smlal v26.4s, v2.4h, v4.h[4]
  .long 0x0f45285b // smlal v27.4s, v2.4h, v5.h[4]
  .long 0x0f46285c // smlal v28.4s, v2.4h, v6.h[4]
  .long 0x0f47285d // smlal v29.4s, v2.4h, v7.h[4]
  .long 0x4f54285a // smlal2 v26.4s, v2.8h, v4.h[5]
  .long 0x4f55285b // smlal2 v27.4s, v2.8h, v5.h[5]
  .long 0x4f56285c // smlal2 v28.4s, v2.8h, v6.h[5]
  .long 0x4f57285d // smlal2 v29.4s, v2.8h, v7.h[5]
  .long 0x0f64287a // smlal v26.4s, v3.4h, v4.h[6]
  .long 0x0f65287b // smlal v27.4s, v3.4h, v5.h[6]
  .long 0x0f66287c // smlal v28.4s, v3.4h, v6.h[6]
  .long 0x0f67287d // smlal v29.4s, v3.4h, v7.h[6]
  .long 0x4f74287a // smlal2 v26.4s, v3.8h, v4.h[7]
  .long 0x4f75287b // smlal2 v27.4s, v3.8h, v5.h[7]
  .long 0x4f76287c // smlal2 v28.4s, v3.8h, v6.h[7]
  .long 0x4f77287d // smlal2 v29.4s, v3.8h, v7.h[7]
.Lnominkp:
  .long 0x4e961a80 // uzp1 v0.4s, v20.4s, v22.4s
  .long 0x4e965a81 // uzp2 v1.4s, v20.4s, v22.4s
  .long 0x4e971aa2 // uzp1 v2.4s, v21.4s, v23.4s
  .long 0x4e975aa3 // uzp2 v3.4s, v21.4s, v23.4s
  mov x12, x3
  cbnz x5, .Ltailkp
  .long 0xbd400038 // ldr s24, [x1]
  .long 0x1e22c318 // fcvt d24, s24
  .long 0xad407d9e // ldp q30, q31, [x12]
  .long 0x0f20a406 // sxtl v6.2d, v0.2s
  .long 0x4f20a407 // sxtl2 v7.2d, v0.4s
  .long 0x4fd89204 // fmul v4.2d, v16.2d, v24.d[0]
  .long 0x4fd89225 // fmul v5.2d, v17.2d, v24.d[0]
  .long 0x4e61d8c6 // scvtf v6.2d, v6.2d
  .long 0x4e61d8e7 // scvtf v7.2d, v7.2d
  .long 0x6e66dc86 // fmul v6.2d, v4.2d, v6.2d
  .long 0x6e67dca7 // fmul v7.2d, v5.2d, v7.2d
  .long 0x4e66d7de // fadd v30.2d, v30.2d, v6.2d
  .long 0x4e67d7ff // fadd v31.2d, v31.2d, v7.2d
  .long 0x0f20a746 // sxtl v6.2d, v26.2s
  .long 0x4f20a747 // sxtl2 v7.2d, v26.4s
  .long 0x4fd89244 // fmul v4.2d, v18.2d, v24.d[0]
  .long 0x4fd89265 // fmul v5.2d, v19.2d, v24.d[0]
  .long 0x4e61d8c6 // scvtf v6.2d, v6.2d
  .long 0x4e61d8e7 // scvtf v7.2d, v7.2d
  .long 0x6e66dc86 // fmul v6.2d, v4.2d, v6.2d
  .long 0x6e67dca7 // fmul v7.2d, v5.2d, v7.2d
  .long 0x4ee6d7de // fsub v30.2d, v30.2d, v6.2d
  .long 0x4ee7d7ff // fsub v31.2d, v31.2d, v7.2d
  .long 0xac817d9e // stp q30, q31, [x12], #32
  .long 0xbd4000d8 // ldr s24, [x6]
  .long 0x1e22c318 // fcvt d24, s24
  .long 0xad407d9e // ldp q30, q31, [x12]
  .long 0x0f20a426 // sxtl v6.2d, v1.2s
  .long 0x4f20a427 // sxtl2 v7.2d, v1.4s
  .long 0x4fd89204 // fmul v4.2d, v16.2d, v24.d[0]
  .long 0x4fd89225 // fmul v5.2d, v17.2d, v24.d[0]
  .long 0x4e61d8c6 // scvtf v6.2d, v6.2d
  .long 0x4e61d8e7 // scvtf v7.2d, v7.2d
  .long 0x6e66dc86 // fmul v6.2d, v4.2d, v6.2d
  .long 0x6e67dca7 // fmul v7.2d, v5.2d, v7.2d
  .long 0x4e66d7de // fadd v30.2d, v30.2d, v6.2d
  .long 0x4e67d7ff // fadd v31.2d, v31.2d, v7.2d
  .long 0x0f20a766 // sxtl v6.2d, v27.2s
  .long 0x4f20a767 // sxtl2 v7.2d, v27.4s
  .long 0x4fd89244 // fmul v4.2d, v18.2d, v24.d[0]
  .long 0x4fd89265 // fmul v5.2d, v19.2d, v24.d[0]
  .long 0x4e61d8c6 // scvtf v6.2d, v6.2d
  .long 0x4e61d8e7 // scvtf v7.2d, v7.2d
  .long 0x6e66dc86 // fmul v6.2d, v4.2d, v6.2d
  .long 0x6e67dca7 // fmul v7.2d, v5.2d, v7.2d
  .long 0x4ee6d7de // fsub v30.2d, v30.2d, v6.2d
  .long 0x4ee7d7ff // fsub v31.2d, v31.2d, v7.2d
  .long 0xac817d9e // stp q30, q31, [x12], #32
  .long 0xbd4000f8 // ldr s24, [x7]
  .long 0x1e22c318 // fcvt d24, s24
  .long 0xad407d9e // ldp q30, q31, [x12]
  .long 0x0f20a446 // sxtl v6.2d, v2.2s
  .long 0x4f20a447 // sxtl2 v7.2d, v2.4s
  .long 0x4fd89204 // fmul v4.2d, v16.2d, v24.d[0]
  .long 0x4fd89225 // fmul v5.2d, v17.2d, v24.d[0]
  .long 0x4e61d8c6 // scvtf v6.2d, v6.2d
  .long 0x4e61d8e7 // scvtf v7.2d, v7.2d
  .long 0x6e66dc86 // fmul v6.2d, v4.2d, v6.2d
  .long 0x6e67dca7 // fmul v7.2d, v5.2d, v7.2d
  .long 0x4e66d7de // fadd v30.2d, v30.2d, v6.2d
  .long 0x4e67d7ff // fadd v31.2d, v31.2d, v7.2d
  .long 0x0f20a786 // sxtl v6.2d, v28.2s
  .long 0x4f20a787 // sxtl2 v7.2d, v28.4s
  .long 0x4fd89244 // fmul v4.2d, v18.2d, v24.d[0]
  .long 0x4fd89265 // fmul v5.2d, v19.2d, v24.d[0]
  .long 0x4e61d8c6 // scvtf v6.2d, v6.2d
  .long 0x4e61d8e7 // scvtf v7.2d, v7.2d
  .long 0x6e66dc86 // fmul v6.2d, v4.2d, v6.2d
  .long 0x6e67dca7 // fmul v7.2d, v5.2d, v7.2d
  .long 0x4ee6d7de // fsub v30.2d, v30.2d, v6.2d
  .long 0x4ee7d7ff // fsub v31.2d, v31.2d, v7.2d
  .long 0xac817d9e // stp q30, q31, [x12], #32
  .long 0xbd400118 // ldr s24, [x8]
  .long 0x1e22c318 // fcvt d24, s24
  .long 0xad407d9e // ldp q30, q31, [x12]
  .long 0x0f20a466 // sxtl v6.2d, v3.2s
  .long 0x4f20a467 // sxtl2 v7.2d, v3.4s
  .long 0x4fd89204 // fmul v4.2d, v16.2d, v24.d[0]
  .long 0x4fd89225 // fmul v5.2d, v17.2d, v24.d[0]
  .long 0x4e61d8c6 // scvtf v6.2d, v6.2d
  .long 0x4e61d8e7 // scvtf v7.2d, v7.2d
  .long 0x6e66dc86 // fmul v6.2d, v4.2d, v6.2d
  .long 0x6e67dca7 // fmul v7.2d, v5.2d, v7.2d
  .long 0x4e66d7de // fadd v30.2d, v30.2d, v6.2d
  .long 0x4e67d7ff // fadd v31.2d, v31.2d, v7.2d
  .long 0x0f20a7a6 // sxtl v6.2d, v29.2s
  .long 0x4f20a7a7 // sxtl2 v7.2d, v29.4s
  .long 0x4fd89244 // fmul v4.2d, v18.2d, v24.d[0]
  .long 0x4fd89265 // fmul v5.2d, v19.2d, v24.d[0]
  .long 0x4e61d8c6 // scvtf v6.2d, v6.2d
  .long 0x4e61d8e7 // scvtf v7.2d, v7.2d
  .long 0x6e66dc86 // fmul v6.2d, v4.2d, v6.2d
  .long 0x6e67dca7 // fmul v7.2d, v5.2d, v7.2d
  .long 0x4ee6d7de // fsub v30.2d, v30.2d, v6.2d
  .long 0x4ee7d7ff // fsub v31.2d, v31.2d, v7.2d
  .long 0xac817d9e // stp q30, q31, [x12], #32
  b .Ldonekp
.Ltailkp:
  .long 0xbd400038 // ldr s24, [x1]
  .long 0x1e22c318 // fcvt d24, s24
  .long 0xad407d9e // ldp q30, q31, [x12]
  .long 0x0f20a406 // sxtl v6.2d, v0.2s
  .long 0x4f20a407 // sxtl2 v7.2d, v0.4s
  .long 0x4fd89204 // fmul v4.2d, v16.2d, v24.d[0]
  .long 0x4fd89225 // fmul v5.2d, v17.2d, v24.d[0]
  .long 0x4e61d8c6 // scvtf v6.2d, v6.2d
  .long 0x4e61d8e7 // scvtf v7.2d, v7.2d
  .long 0x6e66dc86 // fmul v6.2d, v4.2d, v6.2d
  .long 0x6e67dca7 // fmul v7.2d, v5.2d, v7.2d
  .long 0x4e66d7de // fadd v30.2d, v30.2d, v6.2d
  .long 0x4e67d7ff // fadd v31.2d, v31.2d, v7.2d
  .long 0xac817d9e // stp q30, q31, [x12], #32
  .long 0xbd4000d8 // ldr s24, [x6]
  .long 0x1e22c318 // fcvt d24, s24
  .long 0xad407d9e // ldp q30, q31, [x12]
  .long 0x0f20a426 // sxtl v6.2d, v1.2s
  .long 0x4f20a427 // sxtl2 v7.2d, v1.4s
  .long 0x4fd89204 // fmul v4.2d, v16.2d, v24.d[0]
  .long 0x4fd89225 // fmul v5.2d, v17.2d, v24.d[0]
  .long 0x4e61d8c6 // scvtf v6.2d, v6.2d
  .long 0x4e61d8e7 // scvtf v7.2d, v7.2d
  .long 0x6e66dc86 // fmul v6.2d, v4.2d, v6.2d
  .long 0x6e67dca7 // fmul v7.2d, v5.2d, v7.2d
  .long 0x4e66d7de // fadd v30.2d, v30.2d, v6.2d
  .long 0x4e67d7ff // fadd v31.2d, v31.2d, v7.2d
  .long 0xac817d9e // stp q30, q31, [x12], #32
  .long 0xbd4000f8 // ldr s24, [x7]
  .long 0x1e22c318 // fcvt d24, s24
  .long 0xad407d9e // ldp q30, q31, [x12]
  .long 0x0f20a446 // sxtl v6.2d, v2.2s
  .long 0x4f20a447 // sxtl2 v7.2d, v2.4s
  .long 0x4fd89204 // fmul v4.2d, v16.2d, v24.d[0]
  .long 0x4fd89225 // fmul v5.2d, v17.2d, v24.d[0]
  .long 0x4e61d8c6 // scvtf v6.2d, v6.2d
  .long 0x4e61d8e7 // scvtf v7.2d, v7.2d
  .long 0x6e66dc86 // fmul v6.2d, v4.2d, v6.2d
  .long 0x6e67dca7 // fmul v7.2d, v5.2d, v7.2d
  .long 0x4e66d7de // fadd v30.2d, v30.2d, v6.2d
  .long 0x4e67d7ff // fadd v31.2d, v31.2d, v7.2d
  .long 0xac817d9e // stp q30, q31, [x12], #32
  .long 0xbd400118 // ldr s24, [x8]
  .long 0x1e22c318 // fcvt d24, s24
  .long 0xad407d9e // ldp q30, q31, [x12]
  .long 0x0f20a466 // sxtl v6.2d, v3.2s
  .long 0x4f20a467 // sxtl2 v7.2d, v3.4s
  .long 0x4fd89204 // fmul v4.2d, v16.2d, v24.d[0]
  .long 0x4fd89225 // fmul v5.2d, v17.2d, v24.d[0]
  .long 0x4e61d8c6 // scvtf v6.2d, v6.2d
  .long 0x4e61d8e7 // scvtf v7.2d, v7.2d
  .long 0x6e66dc86 // fmul v6.2d, v4.2d, v6.2d
  .long 0x6e67dca7 // fmul v7.2d, v5.2d, v7.2d
  .long 0x4e66d7de // fadd v30.2d, v30.2d, v6.2d
  .long 0x4e67d7ff // fadd v31.2d, v31.2d, v7.2d
  .long 0xac817d9e // stp q30, q31, [x12], #32
.Ldonekp:
  add x0, x0, #1664
  add x1, x1, #292
  add x6, x6, #292
  add x7, x7, #292
  add x8, x8, #292
  subs x2, x2, #1
  b.ne .Lblockkp
.Lendkp:
end;

/// quantize aBlocks blocks of 256 singles at x into Q8_K blocks at y, exactly
// as InferQuantizeRowQ8_KPascal; returns 0, or 1 + the index of the first block
// holding a NaN or an infinity (nothing is written for it or after it)
// - the magnitudes are compared as integers: the order of finite singles, and
// NaN and infinity above all of them
// - plain NEON, v0..v7, v16..v21, v30, v31; the opcodes from clang (aarch64),
//   the disassembly beside each
function Q8KQuantizeRowNeon(x: PSingle; aBlocks: PtrInt;
  y: PInferBlockQ8_K): PtrInt; assembler; nostackframe;
asm
  // x0 = x, x1 = aBlocks, x2 = y; x11 = aBlocks for the status
  mov x11, x1
  cbz x1, .Lokqk
  .long 0x52aff009 // movz w9, #0x7f80, lsl #16
  .long 0x5280002d // mov w13, #0x0001
  .long 0x72a05fcd // movk w13, #0x02fe, lsl #16
  .long 0x52b85fca // movz w10, #0xc2fe, lsl #16
  .long 0x1e27015e // fmov s30, w10
  .long 0x1e2e101f // fmov s31, #1.0
.Lblockqk:
  .long 0x4f000410 // movi v16.4s, #0
  .long 0x4f000411 // movi v17.4s, #0
  .long 0x4f000412 // movi v18.4s, #0
  .long 0x4f000413 // movi v19.4s, #0
  mov x3, x0
  .long 0x52800104 // mov w4, #8
.Lmaxqk:
  .long 0x4cdf2860 // ld1 {v0.4s-v3.4s}, [x3], #64
  .long 0x4cdf2864 // ld1 {v4.4s-v7.4s}, [x3], #64
  .long 0x4ea0f800 // fabs v0.4s, v0.4s
  .long 0x4ea0f821 // fabs v1.4s, v1.4s
  .long 0x4ea0f842 // fabs v2.4s, v2.4s
  .long 0x4ea0f863 // fabs v3.4s, v3.4s
  .long 0x4ea0f884 // fabs v4.4s, v4.4s
  .long 0x4ea0f8a5 // fabs v5.4s, v5.4s
  .long 0x4ea0f8c6 // fabs v6.4s, v6.4s
  .long 0x4ea0f8e7 // fabs v7.4s, v7.4s
  .long 0x6ea06610 // umax v16.4s, v16.4s, v0.4s
  .long 0x6ea16631 // umax v17.4s, v17.4s, v1.4s
  .long 0x6ea26652 // umax v18.4s, v18.4s, v2.4s
  .long 0x6ea36673 // umax v19.4s, v19.4s, v3.4s
  .long 0x6ea46610 // umax v16.4s, v16.4s, v4.4s
  .long 0x6ea56631 // umax v17.4s, v17.4s, v5.4s
  .long 0x6ea66652 // umax v18.4s, v18.4s, v6.4s
  .long 0x6ea76673 // umax v19.4s, v19.4s, v7.4s
  .long 0x71000484 // subs w4, w4, #1
  b.ne .Lmaxqk
  .long 0x6eb16610 // umax v16.4s, v16.4s, v17.4s
  .long 0x6eb36652 // umax v18.4s, v18.4s, v19.4s
  .long 0x6eb26610 // umax v16.4s, v16.4s, v18.4s
  .long 0x6eb0aa10 // umaxv s16, v16.4s
  .long 0x1e260205 // fmov w5, s16
  .long 0x6b0900bf // cmp w5, w9
  b.hs .Lbadqk
  .long 0x6b0d00bf // cmp w5, w13
  b.lo .Lzeroqk
  mov x3, x0
.Lfindqk:
  .long 0xb8404466 // ldr w6, [x3], #4
  .long 0x120078c7 // and w7, w6, #0x7fffffff
  .long 0x6b0500ff // cmp w7, w5
  b.ne .Lfindqk
  .long 0x1e2700d4 // fmov s20, w6
  .long 0x1e341bd4 // fdiv s20, s30, s20
  .long 0x1e341bf5 // fdiv s21, s31, s20
  .long 0xbd000055 // str s21, [x2]
  add x3, x2, #4
  add x7, x2, #260
  .long 0x52800104 // mov w4, #8
.Lconvqk:
  .long 0x4cdf2800 // ld1 {v0.4s-v3.4s}, [x0], #64
  .long 0x4cdf2804 // ld1 {v4.4s-v7.4s}, [x0], #64
  .long 0x4f949000 // fmul v0.4s, v0.4s, v20.s[0]
  .long 0x4f949021 // fmul v1.4s, v1.4s, v20.s[0]
  .long 0x4f949042 // fmul v2.4s, v2.4s, v20.s[0]
  .long 0x4f949063 // fmul v3.4s, v3.4s, v20.s[0]
  .long 0x4f949084 // fmul v4.4s, v4.4s, v20.s[0]
  .long 0x4f9490a5 // fmul v5.4s, v5.4s, v20.s[0]
  .long 0x4f9490c6 // fmul v6.4s, v6.4s, v20.s[0]
  .long 0x4f9490e7 // fmul v7.4s, v7.4s, v20.s[0]
  .long 0x4e21a800 // fcvtns v0.4s, v0.4s
  .long 0x4e21a821 // fcvtns v1.4s, v1.4s
  .long 0x4e21a842 // fcvtns v2.4s, v2.4s
  .long 0x4e21a863 // fcvtns v3.4s, v3.4s
  .long 0x4e21a884 // fcvtns v4.4s, v4.4s
  .long 0x4e21a8a5 // fcvtns v5.4s, v5.4s
  .long 0x4e21a8c6 // fcvtns v6.4s, v6.4s
  .long 0x4e21a8e7 // fcvtns v7.4s, v7.4s
  .long 0x0e614800 // sqxtn v0.4h, v0.4s
  .long 0x4e614820 // sqxtn2 v0.8h, v1.4s
  .long 0x0e614842 // sqxtn v2.4h, v2.4s
  .long 0x4e614862 // sqxtn2 v2.8h, v3.4s
  .long 0x0e614884 // sqxtn v4.4h, v4.4s
  .long 0x4e6148a4 // sqxtn2 v4.8h, v5.4s
  .long 0x0e6148c6 // sqxtn v6.4h, v6.4s
  .long 0x4e6148e6 // sqxtn2 v6.8h, v7.4s
  .long 0x4e71b810 // addv h16, v0.8h
  .long 0x4e71b851 // addv h17, v2.8h
  .long 0x4e71b892 // addv h18, v4.8h
  .long 0x4e71b8d3 // addv h19, v6.8h
  .long 0x0e214800 // sqxtn v0.8b, v0.8h
  .long 0x4e214840 // sqxtn2 v0.16b, v2.8h
  .long 0x0e214884 // sqxtn v4.8b, v4.8h
  .long 0x4e2148c4 // sqxtn2 v4.16b, v6.8h
  .long 0x0e718610 // add v16.4h, v16.4h, v17.4h
  .long 0x0e738652 // add v18.4h, v18.4h, v19.4h
  .long 0x7c0024f0 // str h16, [x7], #2
  .long 0x7c0024f2 // str h18, [x7], #2
  .long 0x3c810460 // str q0, [x3], #16
  .long 0x3c810464 // str q4, [x3], #16
  .long 0x71000484 // subs w4, w4, #1
  b.ne .Lconvqk
.Lnextqk:
  add x2, x2, #292
  subs x1, x1, #1
  b.ne .Lblockqk
.Lokqk:
  mov x0, #0
  b .Lretqk
.Lzeroqk:
  .long 0x4f000400 // movi v0.4s, #0
  .long 0x4f000401 // movi v1.4s, #0
  mov x3, x2
  .long 0x52800124 // mov w4, #9
.Lclearqk:
  .long 0x4c9fa860 // st1 {v0.4s-v1.4s}, [x3], #32
  .long 0x71000484 // subs w4, w4, #1
  b.ne .Lclearqk
  .long 0xbd000060 // str s0, [x3]
  add x0, x0, #1024
  b .Lnextqk
.Lbadqk:
  sub x0, x11, x1
  add x0, x0, #1
.Lretqk:
end;

/// Q4_K x Q8_K, fused: per block the sub-block sums (SDOT; nibbles 0..15,
// activations -127..127), the 6-bit scales and mins unpacked with ggml's
// masks, isum = sum scale * sum, msum = sum min * (two activation block sums)
// - exact int32, as InferQ4KSumsPascal; v0..v7, v16..v31 (v8..v15 are
// callee-saved), x0..x15
procedure Q4KSumsNeonDot(w, x: pointer; aBlocks: PtrInt;
  aOut: PIntegerArray); assembler; nostackframe;
asm
  // x0 = w (144-byte blocks), x1 = x (292-byte Q8_K blocks), x2 = aBlocks,
  // x3 = aOut (isum, msum per block)
  cbz x2, .Lq4k2_1
  .long 0x4f00e5ff // movi v31.16b, #0xf
.Lq4k2_0:
  .long 0xb9400409 // ldr w9, [x0, #4]
  .long 0xb940080a // ldr w10, [x0, #8]
  .long 0xb9400c0b // ldr w11, [x0, #12]
  .long 0x1200d52c // and w12, w9, #0x3f3f3f3f
  .long 0x53047d6d // lsr w13, w11, #4
  .long 0x1200cdad // and w13, w13, #0xf0f0f0f
  .long 0x53067d4e // lsr w14, w10, #6
  .long 0x1200c5ce // and w14, w14, #0x3030303
  .long 0x2a0e11ad // orr w13, w13, w14, lsl #4
  .long 0x1200d54f // and w15, w10, #0x3f3f3f3f
  .long 0x1200cd6e // and w14, w11, #0xf0f0f0f
  .long 0x53067d2b // lsr w11, w9, #6
  .long 0x1200c56b // and w11, w11, #0x3030303
  .long 0x2a0b11ce // orr w14, w14, w11, lsl #4
  .long 0x1e270194 // fmov s20, w12
  .long 0x4e0c1dd4 // mov v20.s[1], w14
  .long 0x1e2701f5 // fmov s21, w15
  .long 0x4e0c1db5 // mov v21.s[1], w13
  add x4, x0, #16
  add x5, x1, #4
  .long 0x4cdfa080 // ld1 {v0.16b-v1.16b}, [x4], #32
  .long 0x4cdf20a2 // ld1 {v2.16b-v5.16b}, [x5], #64
  .long 0x4e3f1c06 // and v6.16b, v0.16b, v31.16b
  .long 0x4e3f1c27 // and v7.16b, v1.16b, v31.16b
  .long 0x6f0c0410 // ushr v16.16b, v0.16b, #4
  .long 0x6f0c0431 // ushr v17.16b, v1.16b, #4
  .long 0x4f000416 // movi v22.4s, #0x0
  .long 0x4f000417 // movi v23.4s, #0x0
  .long 0x4e8294d6 // sdot v22.4s, v6.16b, v2.16b
  .long 0x4e8394f6 // sdot v22.4s, v7.16b, v3.16b
  .long 0x4e849617 // sdot v23.4s, v16.16b, v4.16b
  .long 0x4e859637 // sdot v23.4s, v17.16b, v5.16b
  .long 0x4cdfa080 // ld1 {v0.16b-v1.16b}, [x4], #32
  .long 0x4cdf20a2 // ld1 {v2.16b-v5.16b}, [x5], #64
  .long 0x4e3f1c06 // and v6.16b, v0.16b, v31.16b
  .long 0x4e3f1c27 // and v7.16b, v1.16b, v31.16b
  .long 0x6f0c0410 // ushr v16.16b, v0.16b, #4
  .long 0x6f0c0431 // ushr v17.16b, v1.16b, #4
  .long 0x4f000418 // movi v24.4s, #0x0
  .long 0x4f000419 // movi v25.4s, #0x0
  .long 0x4e8294d8 // sdot v24.4s, v6.16b, v2.16b
  .long 0x4e8394f8 // sdot v24.4s, v7.16b, v3.16b
  .long 0x4e849619 // sdot v25.4s, v16.16b, v4.16b
  .long 0x4e859639 // sdot v25.4s, v17.16b, v5.16b
  .long 0x4cdfa080 // ld1 {v0.16b-v1.16b}, [x4], #32
  .long 0x4cdf20a2 // ld1 {v2.16b-v5.16b}, [x5], #64
  .long 0x4e3f1c06 // and v6.16b, v0.16b, v31.16b
  .long 0x4e3f1c27 // and v7.16b, v1.16b, v31.16b
  .long 0x6f0c0410 // ushr v16.16b, v0.16b, #4
  .long 0x6f0c0431 // ushr v17.16b, v1.16b, #4
  .long 0x4f00041a // movi v26.4s, #0x0
  .long 0x4f00041b // movi v27.4s, #0x0
  .long 0x4e8294da // sdot v26.4s, v6.16b, v2.16b
  .long 0x4e8394fa // sdot v26.4s, v7.16b, v3.16b
  .long 0x4e84961b // sdot v27.4s, v16.16b, v4.16b
  .long 0x4e85963b // sdot v27.4s, v17.16b, v5.16b
  .long 0x4cdfa080 // ld1 {v0.16b-v1.16b}, [x4], #32
  .long 0x4cdf20a2 // ld1 {v2.16b-v5.16b}, [x5], #64
  .long 0x4e3f1c06 // and v6.16b, v0.16b, v31.16b
  .long 0x4e3f1c27 // and v7.16b, v1.16b, v31.16b
  .long 0x6f0c0410 // ushr v16.16b, v0.16b, #4
  .long 0x6f0c0431 // ushr v17.16b, v1.16b, #4
  .long 0x4f00041c // movi v28.4s, #0x0
  .long 0x4f00041d // movi v29.4s, #0x0
  .long 0x4e8294dc // sdot v28.4s, v6.16b, v2.16b
  .long 0x4e8394fc // sdot v28.4s, v7.16b, v3.16b
  .long 0x4e84961d // sdot v29.4s, v16.16b, v4.16b
  .long 0x4e85963d // sdot v29.4s, v17.16b, v5.16b
  .long 0x4eb7bede // addp v30.4s, v22.4s, v23.4s
  .long 0x4eb9bf12 // addp v18.4s, v24.4s, v25.4s
  .long 0x4eb2bfd6 // addp v22.4s, v30.4s, v18.4s
  .long 0x4ebbbf5e // addp v30.4s, v26.4s, v27.4s
  .long 0x4ebdbf92 // addp v18.4s, v28.4s, v29.4s
  .long 0x4eb2bfd7 // addp v23.4s, v30.4s, v18.4s
  .long 0x2f08a694 // uxtl v20.8h, v20.8b
  .long 0x2f10a698 // uxtl v24.4s, v20.4h
  .long 0x6f10a699 // uxtl2 v25.4s, v20.8h
  .long 0x4eb89ed6 // mul v22.4s, v22.4s, v24.4s
  .long 0x4eb996f6 // mla v22.4s, v23.4s, v25.4s
  .long 0x4eb1bad6 // addv s22, v22.4s
  .long 0x4c40a4ba // ld1 {v26.8h-v27.8h}, [x5]
  .long 0x4e7bbf5a // addp v26.8h, v26.8h, v27.8h
  .long 0x2f08a6b5 // uxtl v21.8h, v21.8b
  .long 0x0e75c35c // smull v28.4s, v26.4h, v21.4h
  .long 0x4e75835c // smlal2 v28.4s, v26.8h, v21.8h
  .long 0x4eb1bb9c // addv s28, v28.4s
  .long 0xbc004476 // str s22, [x3], #4
  .long 0xbc00447c // str s28, [x3], #4
  add x0, x0, #144
  add x1, x1, #292
  subs x2, x2, #1
  b.ne .Lq4k2_0
.Lq4k2_1:
end;

/// Q4_K x two Q8_K rows, fused: Q4KSumsNeonDot with the nibbles and the
// scales and mins unpacked once per block for both rows; the activations of
// row A, then of row B, go through the same registers (v2..v5)
// - exact int32, as InferQ4KSums2Pascal; v0..v7, v16..v31, x0..x15
// - written as assembler source (armv8.2-a+dotprod), the opcodes from GNU as
//   2.42 (aarch64), the disassembly beside each
procedure Q4KSums2NeonDot(w, x: pointer; aBlocks: PtrInt; aOut: PIntegerArray;
  aXStride: PtrInt); assembler; nostackframe;
asm
  // x0 = w (144-byte blocks), x1 = x (292-byte Q8_K blocks, row A),
  // x2 = aBlocks, x3 = aOut (isumA, msumA, isumB, msumB per block),
  // x4 = aXStride (row B = x1 + x4)
  cbz x2, .Lq4kx_0
  .long 0x4f00e5ff // movi v31.16b, #0xf
.Lq4kx_1:
  .long 0xb9400409 // ldr w9, [x0, #4]
  .long 0xb940080a // ldr w10, [x0, #8]
  .long 0xb9400c0b // ldr w11, [x0, #12]
  .long 0x1200d52c // and w12, w9, #0x3f3f3f3f
  .long 0x53047d6d // lsr w13, w11, #4
  .long 0x1200cdad // and w13, w13, #0xf0f0f0f
  .long 0x53067d4e // lsr w14, w10, #6
  .long 0x1200c5ce // and w14, w14, #0x3030303
  .long 0x2a0e11ad // orr w13, w13, w14, lsl #4
  .long 0x1200d54f // and w15, w10, #0x3f3f3f3f
  .long 0x1200cd6e // and w14, w11, #0xf0f0f0f
  .long 0x53067d2b // lsr w11, w9, #6
  .long 0x1200c56b // and w11, w11, #0x3030303
  .long 0x2a0b11ce // orr w14, w14, w11, lsl #4
  .long 0x1e270194 // fmov s20, w12
  .long 0x4e0c1dd4 // mov v20.s[1], w14
  .long 0x1e2701f5 // fmov s21, w15
  .long 0x4e0c1db5 // mov v21.s[1], w13
  add x6, x0, #16
  add x5, x1, #4
  add x7, x5, x4
  .long 0x4cdfa0c0 // ld1 {v0.16b-v1.16b}, [x6], #32
  .long 0x4e3f1c06 // and v6.16b, v0.16b, v31.16b
  .long 0x4e3f1c27 // and v7.16b, v1.16b, v31.16b
  .long 0x6f0c0410 // ushr v16.16b, v0.16b, #4
  .long 0x6f0c0431 // ushr v17.16b, v1.16b, #4
  .long 0x4cdf20a2 // ld1 {v2.16b-v5.16b}, [x5], #64
  .long 0x4f000416 // movi v22.4s, #0x0
  .long 0x4f000417 // movi v23.4s, #0x0
  .long 0x4e8294d6 // sdot v22.4s, v6.16b, v2.16b
  .long 0x4e8394f6 // sdot v22.4s, v7.16b, v3.16b
  .long 0x4e849617 // sdot v23.4s, v16.16b, v4.16b
  .long 0x4e859637 // sdot v23.4s, v17.16b, v5.16b
  .long 0x4cdf20e2 // ld1 {v2.16b-v5.16b}, [x7], #64
  .long 0x4f000418 // movi v24.4s, #0x0
  .long 0x4f000419 // movi v25.4s, #0x0
  .long 0x4e8294d8 // sdot v24.4s, v6.16b, v2.16b
  .long 0x4e8394f8 // sdot v24.4s, v7.16b, v3.16b
  .long 0x4e849619 // sdot v25.4s, v16.16b, v4.16b
  .long 0x4e859639 // sdot v25.4s, v17.16b, v5.16b
  .long 0x4eb7beda // addp v26.4s, v22.4s, v23.4s
  .long 0x4eb9bf1b // addp v27.4s, v24.4s, v25.4s
  .long 0x4cdfa0c0 // ld1 {v0.16b-v1.16b}, [x6], #32
  .long 0x4e3f1c06 // and v6.16b, v0.16b, v31.16b
  .long 0x4e3f1c27 // and v7.16b, v1.16b, v31.16b
  .long 0x6f0c0410 // ushr v16.16b, v0.16b, #4
  .long 0x6f0c0431 // ushr v17.16b, v1.16b, #4
  .long 0x4cdf20a2 // ld1 {v2.16b-v5.16b}, [x5], #64
  .long 0x4f000416 // movi v22.4s, #0x0
  .long 0x4f000417 // movi v23.4s, #0x0
  .long 0x4e8294d6 // sdot v22.4s, v6.16b, v2.16b
  .long 0x4e8394f6 // sdot v22.4s, v7.16b, v3.16b
  .long 0x4e849617 // sdot v23.4s, v16.16b, v4.16b
  .long 0x4e859637 // sdot v23.4s, v17.16b, v5.16b
  .long 0x4cdf20e2 // ld1 {v2.16b-v5.16b}, [x7], #64
  .long 0x4f000418 // movi v24.4s, #0x0
  .long 0x4f000419 // movi v25.4s, #0x0
  .long 0x4e8294d8 // sdot v24.4s, v6.16b, v2.16b
  .long 0x4e8394f8 // sdot v24.4s, v7.16b, v3.16b
  .long 0x4e849619 // sdot v25.4s, v16.16b, v4.16b
  .long 0x4e859639 // sdot v25.4s, v17.16b, v5.16b
  .long 0x4eb7bed6 // addp v22.4s, v22.4s, v23.4s
  .long 0x4eb9bf18 // addp v24.4s, v24.4s, v25.4s
  .long 0x4eb6bf5a // addp v26.4s, v26.4s, v22.4s
  .long 0x4eb8bf7b // addp v27.4s, v27.4s, v24.4s
  .long 0x4cdfa0c0 // ld1 {v0.16b-v1.16b}, [x6], #32
  .long 0x4e3f1c06 // and v6.16b, v0.16b, v31.16b
  .long 0x4e3f1c27 // and v7.16b, v1.16b, v31.16b
  .long 0x6f0c0410 // ushr v16.16b, v0.16b, #4
  .long 0x6f0c0431 // ushr v17.16b, v1.16b, #4
  .long 0x4cdf20a2 // ld1 {v2.16b-v5.16b}, [x5], #64
  .long 0x4f000416 // movi v22.4s, #0x0
  .long 0x4f000417 // movi v23.4s, #0x0
  .long 0x4e8294d6 // sdot v22.4s, v6.16b, v2.16b
  .long 0x4e8394f6 // sdot v22.4s, v7.16b, v3.16b
  .long 0x4e849617 // sdot v23.4s, v16.16b, v4.16b
  .long 0x4e859637 // sdot v23.4s, v17.16b, v5.16b
  .long 0x4cdf20e2 // ld1 {v2.16b-v5.16b}, [x7], #64
  .long 0x4f000418 // movi v24.4s, #0x0
  .long 0x4f000419 // movi v25.4s, #0x0
  .long 0x4e8294d8 // sdot v24.4s, v6.16b, v2.16b
  .long 0x4e8394f8 // sdot v24.4s, v7.16b, v3.16b
  .long 0x4e849619 // sdot v25.4s, v16.16b, v4.16b
  .long 0x4e859639 // sdot v25.4s, v17.16b, v5.16b
  .long 0x4eb7bedc // addp v28.4s, v22.4s, v23.4s
  .long 0x4eb9bf1d // addp v29.4s, v24.4s, v25.4s
  .long 0x4cdfa0c0 // ld1 {v0.16b-v1.16b}, [x6], #32
  .long 0x4e3f1c06 // and v6.16b, v0.16b, v31.16b
  .long 0x4e3f1c27 // and v7.16b, v1.16b, v31.16b
  .long 0x6f0c0410 // ushr v16.16b, v0.16b, #4
  .long 0x6f0c0431 // ushr v17.16b, v1.16b, #4
  .long 0x4cdf20a2 // ld1 {v2.16b-v5.16b}, [x5], #64
  .long 0x4f000416 // movi v22.4s, #0x0
  .long 0x4f000417 // movi v23.4s, #0x0
  .long 0x4e8294d6 // sdot v22.4s, v6.16b, v2.16b
  .long 0x4e8394f6 // sdot v22.4s, v7.16b, v3.16b
  .long 0x4e849617 // sdot v23.4s, v16.16b, v4.16b
  .long 0x4e859637 // sdot v23.4s, v17.16b, v5.16b
  .long 0x4cdf20e2 // ld1 {v2.16b-v5.16b}, [x7], #64
  .long 0x4f000418 // movi v24.4s, #0x0
  .long 0x4f000419 // movi v25.4s, #0x0
  .long 0x4e8294d8 // sdot v24.4s, v6.16b, v2.16b
  .long 0x4e8394f8 // sdot v24.4s, v7.16b, v3.16b
  .long 0x4e849619 // sdot v25.4s, v16.16b, v4.16b
  .long 0x4e859639 // sdot v25.4s, v17.16b, v5.16b
  .long 0x4eb7bed6 // addp v22.4s, v22.4s, v23.4s
  .long 0x4eb9bf18 // addp v24.4s, v24.4s, v25.4s
  .long 0x4eb6bf9c // addp v28.4s, v28.4s, v22.4s
  .long 0x4eb8bfbd // addp v29.4s, v29.4s, v24.4s
  .long 0x2f08a694 // uxtl v20.8h, v20.8b
  .long 0x2f10a692 // uxtl v18.4s, v20.4h
  .long 0x6f10a693 // uxtl2 v19.4s, v20.8h
  .long 0x4eb29f5a // mul v26.4s, v26.4s, v18.4s
  .long 0x4eb3979a // mla v26.4s, v28.4s, v19.4s
  .long 0x4eb1bb5a // addv s26, v26.4s
  .long 0x4eb29f7b // mul v27.4s, v27.4s, v18.4s
  .long 0x4eb397bb // mla v27.4s, v29.4s, v19.4s
  .long 0x4eb1bb7b // addv s27, v27.4s
  .long 0x2f08a6b5 // uxtl v21.8h, v21.8b
  .long 0x4c40a4b6 // ld1 {v22.8h-v23.8h}, [x5]
  .long 0x4e77bed6 // addp v22.8h, v22.8h, v23.8h
  .long 0x0e75c2d8 // smull v24.4s, v22.4h, v21.4h
  .long 0x4e7582d8 // smlal2 v24.4s, v22.8h, v21.8h
  .long 0x4eb1bb18 // addv s24, v24.4s
  .long 0x4c40a4f6 // ld1 {v22.8h-v23.8h}, [x7]
  .long 0x4e77bed6 // addp v22.8h, v22.8h, v23.8h
  .long 0x0e75c2d9 // smull v25.4s, v22.4h, v21.4h
  .long 0x4e7582d9 // smlal2 v25.4s, v22.8h, v21.8h
  .long 0x4eb1bb39 // addv s25, v25.4s
  .long 0xbc00447a // str s26, [x3], #4
  .long 0xbc004478 // str s24, [x3], #4
  .long 0xbc00447b // str s27, [x3], #4
  .long 0xbc004479 // str s25, [x3], #4
  add x0, x0, #144
  add x1, x1, #292
  subs x2, x2, #1
  b.ne .Lq4kx_1
.Lq4kx_0:
end;

/// Q6_K x Q8_K, fused: per half block the 6-bit values rebuilt from ql and qh,
// the group sums (SDOT), minus 32 times the activation block sums, times the
// int8 group scales: isum per block (then 0), exact int32
procedure Q6KSumsNeonDot(w, x: pointer; aBlocks: PtrInt;
  aOut: PIntegerArray); assembler; nostackframe;
asm
  // x0 = w (210-byte blocks), x1 = x, x2 = aBlocks, x3 = aOut
  cbz x2, .Lq6k2_2
  .long 0x4f00e5ff // movi v31.16b, #0xf
  .long 0x4f00e47e // movi v30.16b, #0x3
.Lq6k2_0:
  mov x4, x0
  add x5, x0, #128
  add x6, x1, #4
  add x10, x1, #260
  add x11, x0, #192
  .long 0x52800009 // mov w9, #0x0
  mov x7, #2
.Lq6k2_1:
  .long 0x4cdf2080 // ld1 {v0.16b-v3.16b}, [x4], #64
  .long 0x4cdfa0a4 // ld1 {v4.16b-v5.16b}, [x5], #32
  .long 0x4e3f1c06 // and v6.16b, v0.16b, v31.16b
  .long 0x4e3e1c87 // and v7.16b, v4.16b, v30.16b
  .long 0x4f0c54e7 // shl v7.16b, v7.16b, #4
  .long 0x4ea71cc6 // orr v6.16b, v6.16b, v7.16b
  .long 0x4e3f1c30 // and v16.16b, v1.16b, v31.16b
  .long 0x4e3e1cb1 // and v17.16b, v5.16b, v30.16b
  .long 0x4f0c5631 // shl v17.16b, v17.16b, #4
  .long 0x4eb11e10 // orr v16.16b, v16.16b, v17.16b
  .long 0x4e3f1c52 // and v18.16b, v2.16b, v31.16b
  .long 0x6f0e0493 // ushr v19.16b, v4.16b, #2
  .long 0x4e3e1e73 // and v19.16b, v19.16b, v30.16b
  .long 0x4f0c5673 // shl v19.16b, v19.16b, #4
  .long 0x4eb31e52 // orr v18.16b, v18.16b, v19.16b
  .long 0x4e3f1c74 // and v20.16b, v3.16b, v31.16b
  .long 0x6f0e04b5 // ushr v21.16b, v5.16b, #2
  .long 0x4e3e1eb5 // and v21.16b, v21.16b, v30.16b
  .long 0x4f0c56b5 // shl v21.16b, v21.16b, #4
  .long 0x4eb51e94 // orr v20.16b, v20.16b, v21.16b
  .long 0x6f0c0416 // ushr v22.16b, v0.16b, #4
  .long 0x6f0c0497 // ushr v23.16b, v4.16b, #4
  .long 0x4e3e1ef7 // and v23.16b, v23.16b, v30.16b
  .long 0x4f0c56f7 // shl v23.16b, v23.16b, #4
  .long 0x4eb71ed6 // orr v22.16b, v22.16b, v23.16b
  .long 0x6f0c0438 // ushr v24.16b, v1.16b, #4
  .long 0x6f0c04b9 // ushr v25.16b, v5.16b, #4
  .long 0x4e3e1f39 // and v25.16b, v25.16b, v30.16b
  .long 0x4f0c5739 // shl v25.16b, v25.16b, #4
  .long 0x4eb91f18 // orr v24.16b, v24.16b, v25.16b
  .long 0x6f0c045a // ushr v26.16b, v2.16b, #4
  .long 0x6f0a049b // ushr v27.16b, v4.16b, #6
  .long 0x4f0c577b // shl v27.16b, v27.16b, #4
  .long 0x4ebb1f5a // orr v26.16b, v26.16b, v27.16b
  .long 0x6f0c047c // ushr v28.16b, v3.16b, #4
  .long 0x6f0a04bd // ushr v29.16b, v5.16b, #6
  .long 0x4f0c57bd // shl v29.16b, v29.16b, #4
  .long 0x4ebd1f9c // orr v28.16b, v28.16b, v29.16b
  .long 0x4cdf20c0 // ld1 {v0.16b-v3.16b}, [x6], #64
  .long 0x4cdfa0c4 // ld1 {v4.16b-v5.16b}, [x6], #32
  .long 0x4cdf70c7 // ld1 {v7.16b}, [x6], #16
  .long 0x4cdf70d1 // ld1 {v17.16b}, [x6], #16
  .long 0x4f000413 // movi v19.4s, #0x0
  .long 0x4e8094d3 // sdot v19.4s, v6.16b, v0.16b
  .long 0x4f000415 // movi v21.4s, #0x0
  .long 0x4e819615 // sdot v21.4s, v16.16b, v1.16b
  .long 0x4eb5be73 // addp v19.4s, v19.4s, v21.4s
  .long 0x4f000415 // movi v21.4s, #0x0
  .long 0x4e829655 // sdot v21.4s, v18.16b, v2.16b
  .long 0x4f000417 // movi v23.4s, #0x0
  .long 0x4e839697 // sdot v23.4s, v20.16b, v3.16b
  .long 0x4eb7beb5 // addp v21.4s, v21.4s, v23.4s
  .long 0x4eb5be73 // addp v19.4s, v19.4s, v21.4s
  .long 0x4f000415 // movi v21.4s, #0x0
  .long 0x4e8496d5 // sdot v21.4s, v22.16b, v4.16b
  .long 0x4f000417 // movi v23.4s, #0x0
  .long 0x4e859717 // sdot v23.4s, v24.16b, v5.16b
  .long 0x4eb7beb5 // addp v21.4s, v21.4s, v23.4s
  .long 0x4f000417 // movi v23.4s, #0x0
  .long 0x4e879757 // sdot v23.4s, v26.16b, v7.16b
  .long 0x4f000419 // movi v25.4s, #0x0
  .long 0x4e919799 // sdot v25.4s, v28.16b, v17.16b
  .long 0x4eb9bef7 // addp v23.4s, v23.4s, v25.4s
  .long 0x4eb7beb5 // addp v21.4s, v21.4s, v23.4s
  .long 0x4cdf755b // ld1 {v27.8h}, [x10], #16
  .long 0x0f10a77d // sxtl v29.4s, v27.4h
  .long 0x4f10a77b // sxtl2 v27.4s, v27.8h
  .long 0x4f2557bd // shl v29.4s, v29.4s, #5
  .long 0x4f25577b // shl v27.4s, v27.4s, #5
  .long 0x6ebd8673 // sub v19.4s, v19.4s, v29.4s
  .long 0x6ebb86b5 // sub v21.4s, v21.4s, v27.4s
  .long 0x0cdf7177 // ld1 {v23.8b}, [x11], #8
  .long 0x0f08a6f7 // sxtl v23.8h, v23.8b
  .long 0x0f10a6f9 // sxtl v25.4s, v23.4h
  .long 0x4f10a6f7 // sxtl2 v23.4s, v23.8h
  .long 0x4eb99e73 // mul v19.4s, v19.4s, v25.4s
  .long 0x4eb796b3 // mla v19.4s, v21.4s, v23.4s
  .long 0x4eb1ba73 // addv s19, v19.4s
  .long 0x1e26026c // fmov w12, s19
  .long 0x0b0c0129 // add w9, w9, w12
  subs x7, x7, #1
  b.ne .Lq6k2_1
  .long 0x28817c69 // stp w9, wzr, [x3], #8
  add x0, x0, #210
  add x1, x1, #292
  subs x2, x2, #1
  b.ne .Lq6k2_0
.Lq6k2_2:
end;

/// Q4_0 -> Q8_0: per block the scale copied, the low nibbles and the high ones
// minus 8 as 32 int8 (plain NEON); x0 = aSrc (18-byte blocks), x1 = aBlocks,
// x2 = aDst (34-byte blocks); the opcodes from GNU as 2.42
procedure Q4UnpackNeon(aSrc: pointer; aBlocks: PtrInt; aDst: pointer);
  assembler; nostackframe;
asm
  cbz x1, .Lq4u_0
  .long 0x4f00e5ff // movi v31.16b, #0xf
  .long 0x4f00e51e // movi v30.16b, #0x8
.Lq4u_1:
  .long 0x78402409 // ldrh w9, [x0], #2
  .long 0x4cdf7000 // ld1 {v0.16b}, [x0], #16
  .long 0x4e3f1c01 // and v1.16b, v0.16b, v31.16b
  .long 0x6f0c0402 // ushr v2.16b, v0.16b, #4
  .long 0x6e3e8421 // sub v1.16b, v1.16b, v30.16b
  .long 0x6e3e8442 // sub v2.16b, v2.16b, v30.16b
  .long 0x78002449 // strh w9, [x2], #2
  .long 0x4c9fa041 // st1 {v1.16b-v2.16b}, [x2], #32
  subs x1, x1, #1
  b.ne .Lq4u_1
.Lq4u_0:
end;

/// Q5_0 -> Q8_0 (backlog B16): per block the scale copied, value j = the low
// (j < 16) or high nibble of qs[j and 15] with bit j of qh as its fifth bit,
// minus 16, as 32 int8 (plain NEON): the four qh bytes spread to the 32 lanes
// by tbl (byte j shr 3 to lane j), tested against the bits 1 .. 128 (cmtst),
// masked to 16; x0 = aSrc (22-byte blocks), x1 = aBlocks, x2 = aDst (34-byte
// blocks); the opcodes from GNU as 2.42
procedure Q5UnpackNeon(aSrc: pointer; aBlocks: PtrInt; aDst: pointer);
  assembler; nostackframe;
asm
  cbz x1, .Lq5u_0
  .long 0x4f00e5ff // movi v31.16b, #0xf
  .long 0x4f00e61e // movi v30.16b, #0x10
  .long 0xd2804029 // mov x9, #0x201
  .long 0xf2a10089 // movk x9, #0x804, lsl #16
  .long 0xf2c40209 // movk x9, #0x2010, lsl #32
  .long 0xf2f00809 // movk x9, #0x8040, lsl #48
  .long 0x4e080d3d // dup v29.2d, x9 (the bits 1, 2, 4 .. 128 per byte)
  .long 0x4f00e43c // movi v28.16b, #0x1
  .long 0x4e081ffc // mov v28.d[0], xzr (tbl: byte 0 x 8, byte 1 x 8)
  .long 0x4f00e45b // movi v27.16b, #0x2
  .long 0x4e3c877b // add v27.16b, v27.16b, v28.16b (byte 2 x 8, byte 3 x 8)
.Lq5u_1:
  .long 0x78402409 // ldrh w9, [x0], #2 (d)
  .long 0xbc404400 // ldr s0, [x0], #4 (qh)
  .long 0x4cdf7001 // ld1 {v1.16b}, [x0], #16 (qs)
  .long 0x4e1c0002 // tbl v2.16b, {v0.16b}, v28.16b
  .long 0x4e1b0003 // tbl v3.16b, {v0.16b}, v27.16b
  .long 0x4e3d8c42 // cmtst v2.16b, v2.16b, v29.16b
  .long 0x4e3d8c63 // cmtst v3.16b, v3.16b, v29.16b
  .long 0x4e3e1c42 // and v2.16b, v2.16b, v30.16b
  .long 0x4e3e1c63 // and v3.16b, v3.16b, v30.16b
  .long 0x4e3f1c24 // and v4.16b, v1.16b, v31.16b
  .long 0x6f0c0425 // ushr v5.16b, v1.16b, #4
  .long 0x4ea21c84 // orr v4.16b, v4.16b, v2.16b
  .long 0x4ea31ca5 // orr v5.16b, v5.16b, v3.16b
  .long 0x6e3e8484 // sub v4.16b, v4.16b, v30.16b
  .long 0x6e3e84a5 // sub v5.16b, v5.16b, v30.16b
  .long 0x78002449 // strh w9, [x2], #2
  .long 0x4c9fa044 // st1 {v4.16b-v5.16b}, [x2], #32
  subs x1, x1, #1
  b.ne .Lq5u_1
.Lq5u_0:
end;

/// Q5_1 -> Q8_0 (backlog B16): as Q5UnpackNeon without the offset (q stays
// 0..31) and with the minimum m skipped (the caller adds m * sum(x) per
// block, see InferQ51ToQ8); x0 = aSrc (24-byte blocks), x1 = aBlocks, x2 =
// aDst (34-byte blocks); the opcodes from GNU as 2.42
procedure Q51UnpackNeon(aSrc: pointer; aBlocks: PtrInt; aDst: pointer);
  assembler; nostackframe;
asm
  cbz x1, .Lq51u_0
  .long 0x4f00e5ff // movi v31.16b, #0xf
  .long 0x4f00e61e // movi v30.16b, #0x10
  .long 0xd2804029 // mov x9, #0x201
  .long 0xf2a10089 // movk x9, #0x804, lsl #16
  .long 0xf2c40209 // movk x9, #0x2010, lsl #32
  .long 0xf2f00809 // movk x9, #0x8040, lsl #48
  .long 0x4e080d3d // dup v29.2d, x9 (the bits 1, 2, 4 .. 128 per byte)
  .long 0x4f00e43c // movi v28.16b, #0x1
  .long 0x4e081ffc // mov v28.d[0], xzr (tbl: byte 0 x 8, byte 1 x 8)
  .long 0x4f00e45b // movi v27.16b, #0x2
  .long 0x4e3c877b // add v27.16b, v27.16b, v28.16b (byte 2 x 8, byte 3 x 8)
.Lq51u_1:
  .long 0x78404409 // ldrh w9, [x0], #4 (d, m skipped)
  .long 0xbc404400 // ldr s0, [x0], #4 (qh)
  .long 0x4cdf7001 // ld1 {v1.16b}, [x0], #16 (qs)
  .long 0x4e1c0002 // tbl v2.16b, {v0.16b}, v28.16b
  .long 0x4e1b0003 // tbl v3.16b, {v0.16b}, v27.16b
  .long 0x4e3d8c42 // cmtst v2.16b, v2.16b, v29.16b
  .long 0x4e3d8c63 // cmtst v3.16b, v3.16b, v29.16b
  .long 0x4e3e1c42 // and v2.16b, v2.16b, v30.16b
  .long 0x4e3e1c63 // and v3.16b, v3.16b, v30.16b
  .long 0x4e3f1c24 // and v4.16b, v1.16b, v31.16b
  .long 0x6f0c0425 // ushr v5.16b, v1.16b, #4
  .long 0x4ea21c84 // orr v4.16b, v4.16b, v2.16b
  .long 0x4ea31ca5 // orr v5.16b, v5.16b, v3.16b
  .long 0x78002449 // strh w9, [x2], #2
  .long 0x4c9fa044 // st1 {v4.16b-v5.16b}, [x2], #32
  subs x1, x1, #1
  b.ne .Lq51u_1
.Lq51u_0:
end;

/// MXFP4 -> Q8_0: per block the FP16 scale of the exponent from the table x3,
// the low and the high nibbles through the 16-byte table x4 (tbl) as 32 int8
// (plain NEON); x0 = aSrc (17-byte blocks), x1 = aBlocks, x2 = aDst (34-byte
// blocks); the opcodes from GNU as 2.42
procedure Mxfp4UnpackNeon(aSrc: pointer; aBlocks: PtrInt; aDst, aHalf,
  aValues: pointer); assembler; nostackframe;
asm
  cbz x1, .Lmxu_0
  .long 0x4c40709d // ld1 {v29.16b}, [x4]
  .long 0x4f00e5ff // movi v31.16b, #0xf
.Lmxu_1:
  .long 0x38401409 // ldrb w9, [x0], #1
  .long 0x78697869 // ldrh w9, [x3, x9, lsl #1]
  .long 0x4cdf7000 // ld1 {v0.16b}, [x0], #16
  .long 0x4e3f1c01 // and v1.16b, v0.16b, v31.16b
  .long 0x6f0c0402 // ushr v2.16b, v0.16b, #4
  .long 0x4e0103a1 // tbl v1.16b, {v29.16b}, v1.16b
  .long 0x4e0203a2 // tbl v2.16b, {v29.16b}, v2.16b
  .long 0x78002449 // strh w9, [x2], #2
  .long 0x4c9fa041 // st1 {v1.16b-v2.16b}, [x2], #32
  subs x1, x1, #1
  b.ne .Lmxu_1
.Lmxu_0:
end;

/// Q6_K x two Q8_K rows, fused: Q6KSumsNeonDot with the 6-bit values and the
// group scales rebuilt once per half block for both rows; the activations of
// row A, then of row B, go through the same registers (v0..v5, v7, v17)
// - exact int32, as InferQ6KSums2Pascal; v0..v7, v16..v31, x0..x15
// - written as assembler source (armv8.2-a+dotprod), the opcodes from GNU as
//   2.42 (aarch64), the disassembly beside each
procedure Q6KSums2NeonDot(w, x: pointer; aBlocks: PtrInt; aOut: PIntegerArray;
  aXStride: PtrInt); assembler; nostackframe;
asm
  // x0 = w (210-byte blocks), x1 = x (292-byte Q8_K blocks, row A),
  // x2 = aBlocks, x3 = aOut (isumA, 0, isumB, 0 per block),
  // x4 = aXStride (row B = x1 + x4)
  cbz x2, .Lq6kp_0
  .long 0x4f00e5ff // movi v31.16b, #0xf
  .long 0x4f00e47e // movi v30.16b, #0x3
.Lq6kp_2:
  .long 0xaa0003e5 // mov x5, x0
  add x8, x0, #128
  add x6, x1, #4
  add x10, x1, #260
  add x13, x6, x4
  add x14, x10, x4
  add x11, x0, #192
  .long 0x52800009 // mov w9, #0x0
  .long 0x5280000f // mov w15, #0x0
  .long 0xd2800047 // mov x7, #0x2
.Lq6kp_1:
  .long 0x4cdf20a0 // ld1 {v0.16b-v3.16b}, [x5], #64
  .long 0x4cdfa104 // ld1 {v4.16b-v5.16b}, [x8], #32
  .long 0x4e3f1c06 // and v6.16b, v0.16b, v31.16b
  .long 0x4e3e1c87 // and v7.16b, v4.16b, v30.16b
  .long 0x4f0c54e7 // shl v7.16b, v7.16b, #4
  .long 0x4ea71cc6 // orr v6.16b, v6.16b, v7.16b
  .long 0x4e3f1c30 // and v16.16b, v1.16b, v31.16b
  .long 0x4e3e1cb1 // and v17.16b, v5.16b, v30.16b
  .long 0x4f0c5631 // shl v17.16b, v17.16b, #4
  .long 0x4eb11e10 // orr v16.16b, v16.16b, v17.16b
  .long 0x4e3f1c52 // and v18.16b, v2.16b, v31.16b
  .long 0x6f0e0493 // ushr v19.16b, v4.16b, #2
  .long 0x4e3e1e73 // and v19.16b, v19.16b, v30.16b
  .long 0x4f0c5673 // shl v19.16b, v19.16b, #4
  .long 0x4eb31e52 // orr v18.16b, v18.16b, v19.16b
  .long 0x4e3f1c74 // and v20.16b, v3.16b, v31.16b
  .long 0x6f0e04b5 // ushr v21.16b, v5.16b, #2
  .long 0x4e3e1eb5 // and v21.16b, v21.16b, v30.16b
  .long 0x4f0c56b5 // shl v21.16b, v21.16b, #4
  .long 0x4eb51e94 // orr v20.16b, v20.16b, v21.16b
  .long 0x6f0c0416 // ushr v22.16b, v0.16b, #4
  .long 0x6f0c0497 // ushr v23.16b, v4.16b, #4
  .long 0x4e3e1ef7 // and v23.16b, v23.16b, v30.16b
  .long 0x4f0c56f7 // shl v23.16b, v23.16b, #4
  .long 0x4eb71ed6 // orr v22.16b, v22.16b, v23.16b
  .long 0x6f0c0438 // ushr v24.16b, v1.16b, #4
  .long 0x6f0c04b9 // ushr v25.16b, v5.16b, #4
  .long 0x4e3e1f39 // and v25.16b, v25.16b, v30.16b
  .long 0x4f0c5739 // shl v25.16b, v25.16b, #4
  .long 0x4eb91f18 // orr v24.16b, v24.16b, v25.16b
  .long 0x6f0c045a // ushr v26.16b, v2.16b, #4
  .long 0x6f0a049b // ushr v27.16b, v4.16b, #6
  .long 0x4f0c577b // shl v27.16b, v27.16b, #4
  .long 0x4ebb1f5a // orr v26.16b, v26.16b, v27.16b
  .long 0x6f0c047c // ushr v28.16b, v3.16b, #4
  .long 0x6f0a04bd // ushr v29.16b, v5.16b, #6
  .long 0x4f0c57bd // shl v29.16b, v29.16b, #4
  .long 0x4ebd1f9c // orr v28.16b, v28.16b, v29.16b
  .long 0x0cdf7177 // ld1 {v23.8b}, [x11], #8
  .long 0x0f08a6f7 // sxtl v23.8h, v23.8b
  .long 0x0f10a6fd // sxtl v29.4s, v23.4h
  .long 0x4f10a6fb // sxtl2 v27.4s, v23.8h
  .long 0x4cdf20c0 // ld1 {v0.16b-v3.16b}, [x6], #64
  .long 0x4cdfa0c4 // ld1 {v4.16b-v5.16b}, [x6], #32
  .long 0x4cdf70c7 // ld1 {v7.16b}, [x6], #16
  .long 0x4cdf70d1 // ld1 {v17.16b}, [x6], #16
  .long 0x4f000413 // movi v19.4s, #0x0
  .long 0x4e8094d3 // sdot v19.4s, v6.16b, v0.16b
  .long 0x4f000415 // movi v21.4s, #0x0
  .long 0x4e819615 // sdot v21.4s, v16.16b, v1.16b
  .long 0x4eb5be73 // addp v19.4s, v19.4s, v21.4s
  .long 0x4f000415 // movi v21.4s, #0x0
  .long 0x4e829655 // sdot v21.4s, v18.16b, v2.16b
  .long 0x4f000417 // movi v23.4s, #0x0
  .long 0x4e839697 // sdot v23.4s, v20.16b, v3.16b
  .long 0x4eb7beb5 // addp v21.4s, v21.4s, v23.4s
  .long 0x4eb5be73 // addp v19.4s, v19.4s, v21.4s
  .long 0x4f000415 // movi v21.4s, #0x0
  .long 0x4e8496d5 // sdot v21.4s, v22.16b, v4.16b
  .long 0x4f000417 // movi v23.4s, #0x0
  .long 0x4e859717 // sdot v23.4s, v24.16b, v5.16b
  .long 0x4eb7beb5 // addp v21.4s, v21.4s, v23.4s
  .long 0x4f000417 // movi v23.4s, #0x0
  .long 0x4e879757 // sdot v23.4s, v26.16b, v7.16b
  .long 0x4f000419 // movi v25.4s, #0x0
  .long 0x4e919799 // sdot v25.4s, v28.16b, v17.16b
  .long 0x4eb9bef7 // addp v23.4s, v23.4s, v25.4s
  .long 0x4eb7beb5 // addp v21.4s, v21.4s, v23.4s
  .long 0x4cdf7557 // ld1 {v23.8h}, [x10], #16
  .long 0x0f10a6f9 // sxtl v25.4s, v23.4h
  .long 0x4f10a6f7 // sxtl2 v23.4s, v23.8h
  .long 0x4f255739 // shl v25.4s, v25.4s, #5
  .long 0x4f2556f7 // shl v23.4s, v23.4s, #5
  .long 0x6eb98673 // sub v19.4s, v19.4s, v25.4s
  .long 0x6eb786b5 // sub v21.4s, v21.4s, v23.4s
  .long 0x4ebd9e73 // mul v19.4s, v19.4s, v29.4s
  .long 0x4ebb96b3 // mla v19.4s, v21.4s, v27.4s
  .long 0x4eb1ba73 // addv s19, v19.4s
  .long 0x1e26026c // fmov w12, s19
  .long 0x0b0c0129 // add w9, w9, w12
  .long 0x4cdf21a0 // ld1 {v0.16b-v3.16b}, [x13], #64
  .long 0x4cdfa1a4 // ld1 {v4.16b-v5.16b}, [x13], #32
  .long 0x4cdf71a7 // ld1 {v7.16b}, [x13], #16
  .long 0x4cdf71b1 // ld1 {v17.16b}, [x13], #16
  .long 0x4f000413 // movi v19.4s, #0x0
  .long 0x4e8094d3 // sdot v19.4s, v6.16b, v0.16b
  .long 0x4f000415 // movi v21.4s, #0x0
  .long 0x4e819615 // sdot v21.4s, v16.16b, v1.16b
  .long 0x4eb5be73 // addp v19.4s, v19.4s, v21.4s
  .long 0x4f000415 // movi v21.4s, #0x0
  .long 0x4e829655 // sdot v21.4s, v18.16b, v2.16b
  .long 0x4f000417 // movi v23.4s, #0x0
  .long 0x4e839697 // sdot v23.4s, v20.16b, v3.16b
  .long 0x4eb7beb5 // addp v21.4s, v21.4s, v23.4s
  .long 0x4eb5be73 // addp v19.4s, v19.4s, v21.4s
  .long 0x4f000415 // movi v21.4s, #0x0
  .long 0x4e8496d5 // sdot v21.4s, v22.16b, v4.16b
  .long 0x4f000417 // movi v23.4s, #0x0
  .long 0x4e859717 // sdot v23.4s, v24.16b, v5.16b
  .long 0x4eb7beb5 // addp v21.4s, v21.4s, v23.4s
  .long 0x4f000417 // movi v23.4s, #0x0
  .long 0x4e879757 // sdot v23.4s, v26.16b, v7.16b
  .long 0x4f000419 // movi v25.4s, #0x0
  .long 0x4e919799 // sdot v25.4s, v28.16b, v17.16b
  .long 0x4eb9bef7 // addp v23.4s, v23.4s, v25.4s
  .long 0x4eb7beb5 // addp v21.4s, v21.4s, v23.4s
  .long 0x4cdf75d7 // ld1 {v23.8h}, [x14], #16
  .long 0x0f10a6f9 // sxtl v25.4s, v23.4h
  .long 0x4f10a6f7 // sxtl2 v23.4s, v23.8h
  .long 0x4f255739 // shl v25.4s, v25.4s, #5
  .long 0x4f2556f7 // shl v23.4s, v23.4s, #5
  .long 0x6eb98673 // sub v19.4s, v19.4s, v25.4s
  .long 0x6eb786b5 // sub v21.4s, v21.4s, v23.4s
  .long 0x4ebd9e73 // mul v19.4s, v19.4s, v29.4s
  .long 0x4ebb96b3 // mla v19.4s, v21.4s, v27.4s
  .long 0x4eb1ba73 // addv s19, v19.4s
  .long 0x1e26026c // fmov w12, s19
  .long 0x0b0c01ef // add w15, w15, w12
  subs x7, x7, #1
  b.ne .Lq6kp_1
  .long 0x28817c69 // stp w9, wzr, [x3], #8
  .long 0x28817c6f // stp w15, wzr, [x3], #8
  add x0, x0, #210
  add x1, x1, #292
  subs x2, x2, #1
  b.ne .Lq6kp_2
.Lq6kp_0:
end;

/// TInferDotsF32x4 on NEON: four queries against the same keys - per query the
// accumulators, lanes, FMA order and reduction of DotsF32Neon, so every score
// has the bits of a DotsF32Neon call; each key chunk is loaded once for all four
procedure DotsF32x4Neon(aPtr: PInferRowsF32x4; k: PSingle; aStride, aKeys,
  aDim: PtrInt); assembler; nostackframe;
asm
  // x0 = aPtr (Src = the queries, Dst = the outputs), x1 = k, x2 = aStride,
  // x3 = aKeys, x4 = aDim; v0..v7 and v16..v23 the accumulators of the four
  // queries, v24..v27 the key chunk, v28..v31 the query chunk
  .long 0xa942380d // ldp x13, x14, [x0, #32]
  .long 0xa943400f // ldp x15, x16, [x0, #48]
  cbz x3, .Ldonedots4
.Lkeydots4:
  .long 0xa9402809 // ldp x9, x10, [x0]
  .long 0xa941300b // ldp x11, x12, [x0, #16]
  mov x6, x1
  mov x8, x4
  .long 0x4f000400 // movi v0.4s, #0
  .long 0x4f000401 // movi v1.4s, #0
  .long 0x4f000402 // movi v2.4s, #0
  .long 0x4f000403 // movi v3.4s, #0
  .long 0x4f000404 // movi v4.4s, #0
  .long 0x4f000405 // movi v5.4s, #0
  .long 0x4f000406 // movi v6.4s, #0
  .long 0x4f000407 // movi v7.4s, #0
  .long 0x4f000410 // movi v16.4s, #0
  .long 0x4f000411 // movi v17.4s, #0
  .long 0x4f000412 // movi v18.4s, #0
  .long 0x4f000413 // movi v19.4s, #0
  .long 0x4f000414 // movi v20.4s, #0
  .long 0x4f000415 // movi v21.4s, #0
  .long 0x4f000416 // movi v22.4s, #0
  .long 0x4f000417 // movi v23.4s, #0
.Ldimdots4:
  .long 0x4cdf28d8 // ld1 {v24.4s-v27.4s}, [x6], #64
  .long 0x4cdf293c // ld1 {v28.4s-v31.4s}, [x9], #64
  .long 0x4e38cf80 // fmla v0.4s, v28.4s, v24.4s
  .long 0x4e39cfa1 // fmla v1.4s, v29.4s, v25.4s
  .long 0x4e3acfc2 // fmla v2.4s, v30.4s, v26.4s
  .long 0x4e3bcfe3 // fmla v3.4s, v31.4s, v27.4s
  .long 0x4cdf295c // ld1 {v28.4s-v31.4s}, [x10], #64
  .long 0x4e38cf84 // fmla v4.4s, v28.4s, v24.4s
  .long 0x4e39cfa5 // fmla v5.4s, v29.4s, v25.4s
  .long 0x4e3acfc6 // fmla v6.4s, v30.4s, v26.4s
  .long 0x4e3bcfe7 // fmla v7.4s, v31.4s, v27.4s
  .long 0x4cdf297c // ld1 {v28.4s-v31.4s}, [x11], #64
  .long 0x4e38cf90 // fmla v16.4s, v28.4s, v24.4s
  .long 0x4e39cfb1 // fmla v17.4s, v29.4s, v25.4s
  .long 0x4e3acfd2 // fmla v18.4s, v30.4s, v26.4s
  .long 0x4e3bcff3 // fmla v19.4s, v31.4s, v27.4s
  .long 0x4cdf299c // ld1 {v28.4s-v31.4s}, [x12], #64
  .long 0x4e38cf94 // fmla v20.4s, v28.4s, v24.4s
  .long 0x4e39cfb5 // fmla v21.4s, v29.4s, v25.4s
  .long 0x4e3acfd6 // fmla v22.4s, v30.4s, v26.4s
  .long 0x4e3bcff7 // fmla v23.4s, v31.4s, v27.4s
  subs x8, x8, #16
  b.ne .Ldimdots4
  .long 0x4e21d400 // fadd v0.4s, v0.4s, v1.4s
  .long 0x4e23d442 // fadd v2.4s, v2.4s, v3.4s
  .long 0x4e22d400 // fadd v0.4s, v0.4s, v2.4s
  .long 0x6e20d400 // faddp v0.4s, v0.4s, v0.4s
  .long 0x7e30d800 // faddp s0, v0.2s
  .long 0xbc0045a0 // str s0, [x13], #4
  .long 0x4e25d484 // fadd v4.4s, v4.4s, v5.4s
  .long 0x4e27d4c6 // fadd v6.4s, v6.4s, v7.4s
  .long 0x4e26d484 // fadd v4.4s, v4.4s, v6.4s
  .long 0x6e24d484 // faddp v4.4s, v4.4s, v4.4s
  .long 0x7e30d884 // faddp s4, v4.2s
  .long 0xbc0045c4 // str s4, [x14], #4
  .long 0x4e31d610 // fadd v16.4s, v16.4s, v17.4s
  .long 0x4e33d652 // fadd v18.4s, v18.4s, v19.4s
  .long 0x4e32d610 // fadd v16.4s, v16.4s, v18.4s
  .long 0x6e30d610 // faddp v16.4s, v16.4s, v16.4s
  .long 0x7e30da10 // faddp s16, v16.2s
  .long 0xbc0045f0 // str s16, [x15], #4
  .long 0x4e35d694 // fadd v20.4s, v20.4s, v21.4s
  .long 0x4e37d6d6 // fadd v22.4s, v22.4s, v23.4s
  .long 0x4e36d694 // fadd v20.4s, v20.4s, v22.4s
  .long 0x6e34d694 // faddp v20.4s, v20.4s, v20.4s
  .long 0x7e30da94 // faddp s20, v20.2s
  .long 0xbc004614 // str s20, [x16], #4
  add x1, x1, x2
  subs x3, x3, #1
  b.ne .Lkeydots4
.Ldonedots4:
end;

/// TInferAxpyRowsF32x4 on NEON: four outputs over the same value rows, chunk
// by chunk of 16 values - the chunk of every output stays in registers over all
// the keys (per lane the FMAs of AxpyRowsF32Neon in key order: the same bits),
// each value chunk loaded once for the four
procedure AxpyRowsF32x4Neon(aPtr: PInferRowsF32x4; v: PSingle; aStride, aKeys,
  aDim: PtrInt); assembler; nostackframe;
asm
  // x0 = aPtr (Src = the weights p, Dst = the outputs y), x1 = v,
  // x2 = aStride, x3 = aKeys, x4 = aDim; x7 = the value chunk of key 0
  .long 0xa942380d // ldp x13, x14, [x0, #32]
  .long 0xa943400f // ldp x15, x16, [x0, #48]
  mov x7, x1
.Lchunkaxpy4:
  .long 0x4c4029a0 // ld1 {v0.4s-v3.4s}, [x13]
  .long 0x4c4029c4 // ld1 {v4.4s-v7.4s}, [x14]
  .long 0x4c4029f0 // ld1 {v16.4s-v19.4s}, [x15]
  .long 0x4c402a14 // ld1 {v20.4s-v23.4s}, [x16]
  .long 0xa9402809 // ldp x9, x10, [x0]
  .long 0xa941300b // ldp x11, x12, [x0, #16]
  mov x6, x7
  mov x8, x3
  cbz x8, .Lstoreaxpy4
.Lkeyaxpy4:
  .long 0x4c4028d8 // ld1 {v24.4s-v27.4s}, [x6]
  add x6, x6, x2
  .long 0x4ddfc93c // ld1r {v28.4s}, [x9], #4
  .long 0x4ddfc95d // ld1r {v29.4s}, [x10], #4
  .long 0x4ddfc97e // ld1r {v30.4s}, [x11], #4
  .long 0x4ddfc99f // ld1r {v31.4s}, [x12], #4
  .long 0x4e3ccf00 // fmla v0.4s, v24.4s, v28.4s
  .long 0x4e3ccf21 // fmla v1.4s, v25.4s, v28.4s
  .long 0x4e3ccf42 // fmla v2.4s, v26.4s, v28.4s
  .long 0x4e3ccf63 // fmla v3.4s, v27.4s, v28.4s
  .long 0x4e3dcf04 // fmla v4.4s, v24.4s, v29.4s
  .long 0x4e3dcf25 // fmla v5.4s, v25.4s, v29.4s
  .long 0x4e3dcf46 // fmla v6.4s, v26.4s, v29.4s
  .long 0x4e3dcf67 // fmla v7.4s, v27.4s, v29.4s
  .long 0x4e3ecf10 // fmla v16.4s, v24.4s, v30.4s
  .long 0x4e3ecf31 // fmla v17.4s, v25.4s, v30.4s
  .long 0x4e3ecf52 // fmla v18.4s, v26.4s, v30.4s
  .long 0x4e3ecf73 // fmla v19.4s, v27.4s, v30.4s
  .long 0x4e3fcf14 // fmla v20.4s, v24.4s, v31.4s
  .long 0x4e3fcf35 // fmla v21.4s, v25.4s, v31.4s
  .long 0x4e3fcf56 // fmla v22.4s, v26.4s, v31.4s
  .long 0x4e3fcf77 // fmla v23.4s, v27.4s, v31.4s
  subs x8, x8, #1
  b.ne .Lkeyaxpy4
.Lstoreaxpy4:
  .long 0x4c9f29a0 // st1 {v0.4s-v3.4s}, [x13], #64
  .long 0x4c9f29c4 // st1 {v4.4s-v7.4s}, [x14], #64
  .long 0x4c9f29f0 // st1 {v16.4s-v19.4s}, [x15], #64
  .long 0x4c9f2a14 // st1 {v20.4s-v23.4s}, [x16], #64
  add x7, x7, #64
  subs x4, x4, #16
  b.ne .Lchunkaxpy4
end;

// the vector exponential of the fast backend (backlog B21 / B22 2b), ported from
// ggml_v_expf of llama.cpp f5e6915c28f10330885fcb9243a93ae98d3115ab
// (ggml/src/ggml-cpu/vec.h, MIT, "adapted from arm limited optimized routine"),
// for inputs x <= 0 or NaN: x below -87 gives exactly 0 (the true value is below
// 1.7e-38), so n stays within -126 .. 0, k = 2^n is always a normal and ggml's
// branch for |n| > 126 is not needed; a NaN stays a NaN. Only integer compares
// and fcmeq (quiet) select the lanes: no Invalid flag for a quiet NaN
// - v0 = x in and the result out, v1 .. v7 scratch; constants (INFER_EXP_CONST):
// v16 r, v17 log2e, v18 ln2hi, v19 ln2lo, v20 .. v24 the polynomial, v25 1.0,
// v26 -87.0, v27 the sign bit

/// y[j] := exp(x[j] - aSub^) for j in 0 .. aCount - 1 (a multiple of 4, x = y
// allowed), aSum^ := the sum of the y in double
procedure ExpSumF32Neon(x, y: PSingle; aCount: PtrInt; aSub: PSingle;
  aConst: pointer; aSum: PDouble); assembler; nostackframe;
asm
  // x0 = x, x1 = y, x2 = aCount, x3 = aSub, x4 = aConst, x5 = aSum
  .long 0x3dc00090 // ldr q16, [x4]
  .long 0x3dc00891 // ldr q17, [x4, #32]
  .long 0x3dc01092 // ldr q18, [x4, #64]
  .long 0x3dc01893 // ldr q19, [x4, #96]
  .long 0x3dc02094 // ldr q20, [x4, #128]
  .long 0x3dc02895 // ldr q21, [x4, #160]
  .long 0x3dc03096 // ldr q22, [x4, #192]
  .long 0x3dc03897 // ldr q23, [x4, #224]
  .long 0x3dc04098 // ldr q24, [x4, #256]
  .long 0x3dc04899 // ldr q25, [x4, #288]
  .long 0x3dc0509a // ldr q26, [x4, #320]
  .long 0x3dc0589b // ldr q27, [x4, #352]
  .long 0x4d40c87c // ld1r {v28.4s}, [x3]
  .long 0x6f00e41d // movi v29.2d, #0
  .long 0x6f00e41e // movi v30.2d, #0
  cbz x2, .Ldoneexps
.Lexps:
  .long 0x4cdf7800 // ld1 {v0.4s}, [x0], #16
  .long 0x4ebcd400 // fsub v0.4s, v0.4s, v28.4s
  .long 0x4e20e402 // fcmeq v2.4s, v0.4s, v0.4s     (not NaN)
  .long 0x6ea03f41 // cmhs v1.4s, v26.4s, v0.4s     (bits: x >= -87 or x >= 0)
  .long 0x4e221c21 // and v1.16b, v1.16b, v2.16b
  .long 0x4ea11c23 // mov v3.16b, v1.16b
  .long 0x6e7a1c03 // bsl v3.16b, v0.16b, v26.16b   (x or -87)
  .long 0x4eb01e04 // mov v4.16b, v16.16b
  .long 0x4e31cc64 // fmla v4.4s, v3.4s, v17.4s     (z)
  .long 0x4eb0d485 // fsub v5.4s, v4.4s, v16.4s     (n)
  .long 0x4eb2cca3 // fmls v3.4s, v5.4s, v18.4s     (b)
  .long 0x4eb3cca3 // fmls v3.4s, v5.4s, v19.4s
  .long 0x4f375484 // shl v4.4s, v4.4s, #23
  .long 0x4eb98484 // add v4.4s, v4.4s, v25.4s      (k)
  .long 0x6e23dc65 // fmul v5.4s, v3.4s, v3.4s      (u)
  .long 0x4eb51ea6 // mov v6.16b, v21.16b
  .long 0x4e23ce86 // fmla v6.4s, v20.4s, v3.4s
  .long 0x4eb71ee7 // mov v7.16b, v23.16b
  .long 0x4e23cec7 // fmla v7.4s, v22.4s, v3.4s
  .long 0x4e25ccc7 // fmla v7.4s, v6.4s, v5.4s
  .long 0x6e23df06 // fmul v6.4s, v24.4s, v3.4s
  .long 0x4e25cce6 // fmla v6.4s, v7.4s, v5.4s      (j)
  .long 0x4ea41c83 // mov v3.16b, v4.16b
  .long 0x4e24ccc3 // fmla v3.4s, v6.4s, v4.4s      (k + j k)
  .long 0x4e211c63 // and v3.16b, v3.16b, v1.16b
  .long 0x4e621c00 // bic v0.16b, v0.16b, v2.16b    (the NaN lanes)
  .long 0x4ea01c60 // orr v0.16b, v3.16b, v0.16b
  .long 0x4c9f7820 // st1 {v0.4s}, [x1], #16
  .long 0x0e617801 // fcvtl v1.2d, v0.2s
  .long 0x4e61d7bd // fadd v29.2d, v29.2d, v1.2d
  .long 0x4e617801 // fcvtl2 v1.2d, v0.4s
  .long 0x4e61d7de // fadd v30.2d, v30.2d, v1.2d
  subs x2, x2, #4
  b.ne .Lexps
.Ldoneexps:
  .long 0x4e7ed7bd // fadd v29.2d, v29.2d, v30.2d
  .long 0x7e70dbbd // faddp d29, v29.2d
  .long 0xfd0000bd // str d29, [x5]
end;

/// gate[i] := silu(gate[i]) * up[i] for i in 0 .. aCount - 1 (a multiple of 4):
// silu(g) = g * sigmoid(g), the sigmoid from e = exp(-|g|) as 1 / (1 + e) or
// e / (1 + e) - no overflow for any finite g
procedure SiluMulF32Neon(gate, up: PSingle; aCount: PtrInt; aParams: PSingle;
  aConst: pointer); assembler; nostackframe;
asm
  // x0 = gate, x1 = up, x2 = aCount, x3 = aParams (unused), x4 = aConst
  .long 0x3dc00090 // ldr q16, [x4]
  .long 0x3dc00891 // ldr q17, [x4, #32]
  .long 0x3dc01092 // ldr q18, [x4, #64]
  .long 0x3dc01893 // ldr q19, [x4, #96]
  .long 0x3dc02094 // ldr q20, [x4, #128]
  .long 0x3dc02895 // ldr q21, [x4, #160]
  .long 0x3dc03096 // ldr q22, [x4, #192]
  .long 0x3dc03897 // ldr q23, [x4, #224]
  .long 0x3dc04098 // ldr q24, [x4, #256]
  .long 0x3dc04899 // ldr q25, [x4, #288]
  .long 0x3dc0509a // ldr q26, [x4, #320]
  .long 0x3dc0589b // ldr q27, [x4, #352]
  cbz x2, .Ldonesilu
.Lsilu:
  .long 0x4c40781e // ld1 {v30.4s}, [x0]
  .long 0x4ebb1fc0 // orr v0.16b, v30.16b, v27.16b  (-|g|)
  .long 0x4e20e402 // fcmeq v2.4s, v0.4s, v0.4s
  .long 0x6ea03f41 // cmhs v1.4s, v26.4s, v0.4s
  .long 0x4e221c21 // and v1.16b, v1.16b, v2.16b
  .long 0x4ea11c23 // mov v3.16b, v1.16b
  .long 0x6e7a1c03 // bsl v3.16b, v0.16b, v26.16b
  .long 0x4eb01e04 // mov v4.16b, v16.16b
  .long 0x4e31cc64 // fmla v4.4s, v3.4s, v17.4s
  .long 0x4eb0d485 // fsub v5.4s, v4.4s, v16.4s
  .long 0x4eb2cca3 // fmls v3.4s, v5.4s, v18.4s
  .long 0x4eb3cca3 // fmls v3.4s, v5.4s, v19.4s
  .long 0x4f375484 // shl v4.4s, v4.4s, #23
  .long 0x4eb98484 // add v4.4s, v4.4s, v25.4s
  .long 0x6e23dc65 // fmul v5.4s, v3.4s, v3.4s
  .long 0x4eb51ea6 // mov v6.16b, v21.16b
  .long 0x4e23ce86 // fmla v6.4s, v20.4s, v3.4s
  .long 0x4eb71ee7 // mov v7.16b, v23.16b
  .long 0x4e23cec7 // fmla v7.4s, v22.4s, v3.4s
  .long 0x4e25ccc7 // fmla v7.4s, v6.4s, v5.4s
  .long 0x6e23df06 // fmul v6.4s, v24.4s, v3.4s
  .long 0x4e25cce6 // fmla v6.4s, v7.4s, v5.4s
  .long 0x4ea41c83 // mov v3.16b, v4.16b
  .long 0x4e24ccc3 // fmla v3.4s, v6.4s, v4.4s
  .long 0x4e211c63 // and v3.16b, v3.16b, v1.16b
  .long 0x4e621c00 // bic v0.16b, v0.16b, v2.16b
  .long 0x4ea01c60 // orr v0.16b, v3.16b, v0.16b   (e)
  .long 0x4e39d401 // fadd v1.4s, v0.4s, v25.4s    (1 + e)
  .long 0x4ea0abc2 // cmlt v2.4s, v30.4s, #0       (sign bit of g)
  .long 0x4ea21c43 // mov v3.16b, v2.16b
  .long 0x6e791c03 // bsl v3.16b, v0.16b, v25.16b  (e or 1)
  .long 0x6e21fc60 // fdiv v0.4s, v3.4s, v1.4s     (sigmoid)
  .long 0x6e20dfc0 // fmul v0.4s, v30.4s, v0.4s    (silu)
  .long 0x4cdf783f // ld1 {v31.4s}, [x1], #16
  .long 0x6e3fdc00 // fmul v0.4s, v0.4s, v31.4s
  .long 0x4c9f7800 // st1 {v0.4s}, [x0], #16
  subs x2, x2, #4
  b.ne .Lsilu
.Ldonesilu:
end;

/// the clamped SwiGLU of gpt-oss on aCount values (a multiple of 4), the steps
// of TInferCpuBackend.SwiGlu: g := min(g, limit), u := clamp(u, -limit,
// limit), gate := (u + 1) * (g * sigmoid(alpha * g)); aParams = [alpha,
// limit]; fmin/fmax keep a NaN without signalling it
procedure SwiGluClampF32Neon(gate, up: PSingle; aCount: PtrInt; aParams: PSingle;
  aConst: pointer); assembler; nostackframe;
asm
  // x0 = gate, x1 = up, x2 = aCount, x3 = aParams, x4 = aConst
  .long 0x3dc00090 // ldr q16, [x4]
  .long 0x3dc00891 // ldr q17, [x4, #32]
  .long 0x3dc01092 // ldr q18, [x4, #64]
  .long 0x3dc01893 // ldr q19, [x4, #96]
  .long 0x3dc02094 // ldr q20, [x4, #128]
  .long 0x3dc02895 // ldr q21, [x4, #160]
  .long 0x3dc03096 // ldr q22, [x4, #192]
  .long 0x3dc03897 // ldr q23, [x4, #224]
  .long 0x3dc04098 // ldr q24, [x4, #256]
  .long 0x3dc04899 // ldr q25, [x4, #288]
  .long 0x3dc0509a // ldr q26, [x4, #320]
  .long 0x3dc0589b // ldr q27, [x4, #352]
  .long 0x4ddfc87d // ld1r {v29.4s}, [x3], #4      (alpha)
  .long 0x4d40c87c // ld1r {v28.4s}, [x3]          (limit)
  cbz x2, .Ldoneclamp
.Lclamp:
  .long 0x4c40781e // ld1 {v30.4s}, [x0]
  .long 0x4ebcf7de // fmin v30.4s, v30.4s, v28.4s  (g)
  .long 0x4cdf783f // ld1 {v31.4s}, [x1], #16
  .long 0x4ebcf7ff // fmin v31.4s, v31.4s, v28.4s
  .long 0x6ea0fb81 // fneg v1.4s, v28.4s
  .long 0x4e21f7ff // fmax v31.4s, v31.4s, v1.4s
  .long 0x4e39d7ff // fadd v31.4s, v31.4s, v25.4s  (u + 1)
  .long 0x6e3ddfc0 // fmul v0.4s, v30.4s, v29.4s   (b = alpha g)
  .long 0x4ebb1c00 // orr v0.16b, v0.16b, v27.16b  (-|b|)
  .long 0x4e20e402 // fcmeq v2.4s, v0.4s, v0.4s
  .long 0x6ea03f41 // cmhs v1.4s, v26.4s, v0.4s
  .long 0x4e221c21 // and v1.16b, v1.16b, v2.16b
  .long 0x4ea11c23 // mov v3.16b, v1.16b
  .long 0x6e7a1c03 // bsl v3.16b, v0.16b, v26.16b
  .long 0x4eb01e04 // mov v4.16b, v16.16b
  .long 0x4e31cc64 // fmla v4.4s, v3.4s, v17.4s
  .long 0x4eb0d485 // fsub v5.4s, v4.4s, v16.4s
  .long 0x4eb2cca3 // fmls v3.4s, v5.4s, v18.4s
  .long 0x4eb3cca3 // fmls v3.4s, v5.4s, v19.4s
  .long 0x4f375484 // shl v4.4s, v4.4s, #23
  .long 0x4eb98484 // add v4.4s, v4.4s, v25.4s
  .long 0x6e23dc65 // fmul v5.4s, v3.4s, v3.4s
  .long 0x4eb51ea6 // mov v6.16b, v21.16b
  .long 0x4e23ce86 // fmla v6.4s, v20.4s, v3.4s
  .long 0x4eb71ee7 // mov v7.16b, v23.16b
  .long 0x4e23cec7 // fmla v7.4s, v22.4s, v3.4s
  .long 0x4e25ccc7 // fmla v7.4s, v6.4s, v5.4s
  .long 0x6e23df06 // fmul v6.4s, v24.4s, v3.4s
  .long 0x4e25cce6 // fmla v6.4s, v7.4s, v5.4s
  .long 0x4ea41c83 // mov v3.16b, v4.16b
  .long 0x4e24ccc3 // fmla v3.4s, v6.4s, v4.4s
  .long 0x4e211c63 // and v3.16b, v3.16b, v1.16b
  .long 0x4e621c00 // bic v0.16b, v0.16b, v2.16b
  .long 0x4ea01c60 // orr v0.16b, v3.16b, v0.16b   (e)
  .long 0x4e39d401 // fadd v1.4s, v0.4s, v25.4s
  .long 0x6e3ddfc2 // fmul v2.4s, v30.4s, v29.4s   (b again, for its sign)
  .long 0x4ea0a842 // cmlt v2.4s, v2.4s, #0
  .long 0x4ea21c43 // mov v3.16b, v2.16b
  .long 0x6e791c03 // bsl v3.16b, v0.16b, v25.16b
  .long 0x6e21fc60 // fdiv v0.4s, v3.4s, v1.4s     (sigmoid)
  .long 0x6e20dfc0 // fmul v0.4s, v30.4s, v0.4s    (g * sigmoid)
  .long 0x6e20dfe0 // fmul v0.4s, v31.4s, v0.4s    ((u + 1) * ...)
  .long 0x4c9f7800 // st1 {v0.4s}, [x0], #16
  subs x2, x2, #4
  b.ne .Lclamp
.Ldoneclamp:
end;

/// TInferHalfRows on NEON: 16 halves per step (fcvtl/fcvtl2, exact for
// every finite half)
procedure HalfRowsF32Neon(aSrc: PWord; aStride, aRows, aDim: PtrInt;
  aDst: PSingle); assembler; nostackframe;
asm
  // x0 = aSrc, x1 = aStride (bytes), x2 = aRows, x3 = aDim, x4 = aDst
  cbz x2, .Ldonewiden
  cbz x3, .Ldonewiden
.Lrowwiden:
  mov x6, x0
  mov x8, x3
.Ldimwiden:
  .long 0x4cdfa4c0 // ld1 {v0.8h, v1.8h}, [x6], #32
  .long 0x0e217802 // fcvtl v2.4s, v0.4h
  .long 0x4e217803 // fcvtl2 v3.4s, v0.8h
  .long 0x0e217824 // fcvtl v4.4s, v1.4h
  .long 0x4e217825 // fcvtl2 v5.4s, v1.8h
  .long 0x4c9f2882 // st1 {v2.4s, v3.4s, v4.4s, v5.4s}, [x4], #64
  subs x8, x8, #16
  b.ne .Ldimwiden
  add x0, x0, x1
  subs x2, x2, #1
  b.ne .Lrowwiden
.Ldonewiden:
end;

/// TInferF32HalfRow on NEON: per 8 singles the range check on the bits first
// (|x| below 65520; NaN and infinity above) - a block out of range stops
// before fcvtn, as on AVX2, whatever the FPCR traps say; then fcvtn/fcvtn2
// (round to nearest even under the default FPCR)
function F32HalfRowNeon(aSrc: PSingle; aCount: PtrInt; aDst: PWord): PtrInt;
  assembler; nostackframe;
asm
  // x0 = aSrc, x1 = aCount (a multiple of 8), x2 = aDst; v31 = the mask of
  // the sign, v30 = the bits of 65520
  .long 0x6f04641f // mvni v31.4s, #0x80, lsl #24
  .long 0x529e0009 // mov w9, #0xf000
  .long 0x72a8efe9 // movk w9, #0x477f, lsl #16
  .long 0x4e040d3e // dup v30.4s, w9
  lsr x1, x1, #3
  cbz x1, .Lokaynarrow
.Lblknarrow:
  .long 0x4cdfa800 // ld1 {v0.4s, v1.4s}, [x0], #32
  .long 0x4e3f1c02 // and v2.16b, v0.16b, v31.16b
  .long 0x4e3f1c23 // and v3.16b, v1.16b, v31.16b
  .long 0x6ebe3c42 // cmhs v2.4s, v2.4s, v30.4s
  .long 0x6ebe3c63 // cmhs v3.4s, v3.4s, v30.4s
  .long 0x4ea31c42 // orr v2.16b, v2.16b, v3.16b
  .long 0x6eb0a842 // umaxv s2, v2.4s
  .long 0x1e26004a // fmov w10, s2
  cbnz w10, .Lbadnarrow
  .long 0x0e216804 // fcvtn v4.4h, v0.4s
  .long 0x4e216824 // fcvtn2 v4.8h, v1.4s
  .long 0x4c9f7444 // st1 {v4.8h}, [x2], #16
  subs x1, x1, #1
  b.ne .Lblknarrow
.Lokaynarrow:
  mov x0, #0
  b .Ldonenarrow
.Lbadnarrow:
  mov x0, #1
.Ldonenarrow:
end;

{$endif FPC}
{$endif CPUAARCH64}

{$ifdef CPUX64}
{$ifdef ASMX64AVX1}

{$define INFERAVX2}

type
  /// the one argument of every x86_64 kernel: its parameters, then room to keep
  // the registers the ABI wants back - so the assembler body is the same for
  // the Windows and the System V calling convention, and for FPC and Delphi
  TInferAvx2Args = packed record
    /// the parameters, offsets 0 .. 56
    A: array[0..7] of PtrInt;
    /// rbx rsi rdi r12 r13 r14 r15, offsets 64 .. 112
    G: array[0..7] of PtrInt;
    /// xmm6 .. xmm15 (Win64 only), offsets 128 .. 272
    X: array[0..9] of THash128;
  end;

// the F16C conversions are written as bytes: FPC 3.2 does not know them
// - no frame the Win64 unwinder knows: an FP exception raised inside a kernel
// would leave the caller's rbx/rsi/rdi/r12/r13 and xmm6..15 clobbered. The
// inputs are finite by contract - activations are checked by the quantizer,
// a +Inf activation scale is refused before any kernel runs (LinearQuantizeRow)

/// Q8DotF32x4x2Avx2 body: A = w, xA, xB, aBlocks, aDxA, aDxB, aStride, aOut
// - per block and pair (weight row k, activation row): |w| times x with the sign
// of w (vpsignb), u8 x s8 pairs (vpmaddubsw), int16 pairs (vpmaddwd): eight
// exact int32 lanes, converted to float and multiply-added by dw * dx (FMA);
// the lanes are added only at the end, as ggml's AVX2 path does
// - needs activations within -127 .. 127 (the quantizer never writes -128):
// x = -128 under a negative weight would overflow vpsignb
procedure Q8DotF32x4x2Avx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        mov     qword ptr [r11 + 64], rbx
        mov     qword ptr [r11 + 72], rsi
        mov     qword ptr [r11 + 80], rdi
        mov     qword ptr [r11 + 88], r12
        mov     qword ptr [r11 + 96], r13
        {$ifdef ABIWINX64}
        vmovups oword ptr [r11 + 128], xmm6
        vmovups oword ptr [r11 + 144], xmm7
        vmovups oword ptr [r11 + 160], xmm8
        vmovups oword ptr [r11 + 176], xmm9
        vmovups oword ptr [r11 + 192], xmm10
        vmovups oword ptr [r11 + 208], xmm11
        vmovups oword ptr [r11 + 224], xmm12
        vmovups oword ptr [r11 + 240], xmm13
        vmovups oword ptr [r11 + 256], xmm14
        vmovups oword ptr [r11 + 272], xmm15
        {$endif ABIWINX64}
        // r8 = w row 0, r10 = w row 1, r9 = aStride: rows 2 and 3 are
        // [r8 + r9 * 2] and [r10 + r9 * 2]; rsi = xA, rdi = xB,
        // r12 = aDxA, r13 = aDxB, rcx = aBlocks
        mov     r8, qword ptr [r11]
        mov     rsi, qword ptr [r11 + 8]
        mov     rdi, qword ptr [r11 + 16]
        mov     rcx, qword ptr [r11 + 24]
        mov     r12, qword ptr [r11 + 32]
        mov     r13, qword ptr [r11 + 40]
        mov     r9, qword ptr [r11 + 48]
        lea     r10, [r8 + r9]
        mov     eax, 00010001H
        vmovd   xmm7, eax
        vpbroadcastd ymm7, xmm7          // sixteen int16 ones
        vxorps  ymm8, ymm8, ymm8          // row A, weight rows 0 .. 3
        vxorps  ymm9, ymm9, ymm9
        vxorps  ymm10, ymm10, ymm10
        vxorps  ymm11, ymm11, ymm11
        vxorps  ymm12, ymm12, ymm12       // row B, weight rows 0 .. 3
        vxorps  ymm13, ymm13, ymm13
        vxorps  ymm14, ymm14, ymm14
        vxorps  ymm15, ymm15, ymm15
        test    rcx, rcx
        jz      @done
@block: vmovdqu ymm0, yword ptr [rsi + 2]
        vmovdqu ymm1, yword ptr [rdi + 2]
        // weight row 0
        vmovdqu ymm2, yword ptr [r8 + 2]
        vpsignb ymm3, ymm2, ymm2
        vpsignb ymm4, ymm0, ymm2
        vpmaddubsw ymm4, ymm3, ymm4
        vpmaddwd ymm4, ymm4, ymm7
        vcvtdq2ps ymm4, ymm4
        vpsignb ymm5, ymm1, ymm2
        vpmaddubsw ymm5, ymm3, ymm5
        vpmaddwd ymm5, ymm5, ymm7
        vcvtdq2ps ymm5, ymm5
        movzx   eax, word ptr [r8]
        vmovd   xmm6, eax
        db      0C4H, 0E2H, 79H, 13H, 0F6H // vcvtph2ps xmm6, xmm6 (F16C)
        vmulss  xmm2, xmm6, dword ptr [r12]
        vbroadcastss ymm2, xmm2
        vfmadd231ps ymm8, ymm4, ymm2
        vmulss  xmm2, xmm6, dword ptr [r13]
        vbroadcastss ymm2, xmm2
        vfmadd231ps ymm12, ymm5, ymm2
        // weight row 1
        vmovdqu ymm2, yword ptr [r10 + 2]
        vpsignb ymm3, ymm2, ymm2
        vpsignb ymm4, ymm0, ymm2
        vpmaddubsw ymm4, ymm3, ymm4
        vpmaddwd ymm4, ymm4, ymm7
        vcvtdq2ps ymm4, ymm4
        vpsignb ymm5, ymm1, ymm2
        vpmaddubsw ymm5, ymm3, ymm5
        vpmaddwd ymm5, ymm5, ymm7
        vcvtdq2ps ymm5, ymm5
        movzx   eax, word ptr [r10]
        vmovd   xmm6, eax
        db      0C4H, 0E2H, 79H, 13H, 0F6H // vcvtph2ps xmm6, xmm6 (F16C)
        vmulss  xmm2, xmm6, dword ptr [r12]
        vbroadcastss ymm2, xmm2
        vfmadd231ps ymm9, ymm4, ymm2
        vmulss  xmm2, xmm6, dword ptr [r13]
        vbroadcastss ymm2, xmm2
        vfmadd231ps ymm13, ymm5, ymm2
        // weight row 2
        vmovdqu ymm2, yword ptr [r8 + r9 * 2 + 2]
        vpsignb ymm3, ymm2, ymm2
        vpsignb ymm4, ymm0, ymm2
        vpmaddubsw ymm4, ymm3, ymm4
        vpmaddwd ymm4, ymm4, ymm7
        vcvtdq2ps ymm4, ymm4
        vpsignb ymm5, ymm1, ymm2
        vpmaddubsw ymm5, ymm3, ymm5
        vpmaddwd ymm5, ymm5, ymm7
        vcvtdq2ps ymm5, ymm5
        movzx   eax, word ptr [r8 + r9 * 2]
        vmovd   xmm6, eax
        db      0C4H, 0E2H, 79H, 13H, 0F6H // vcvtph2ps xmm6, xmm6 (F16C)
        vmulss  xmm2, xmm6, dword ptr [r12]
        vbroadcastss ymm2, xmm2
        vfmadd231ps ymm10, ymm4, ymm2
        vmulss  xmm2, xmm6, dword ptr [r13]
        vbroadcastss ymm2, xmm2
        vfmadd231ps ymm14, ymm5, ymm2
        // weight row 3
        vmovdqu ymm2, yword ptr [r10 + r9 * 2 + 2]
        vpsignb ymm3, ymm2, ymm2
        vpsignb ymm4, ymm0, ymm2
        vpmaddubsw ymm4, ymm3, ymm4
        vpmaddwd ymm4, ymm4, ymm7
        vcvtdq2ps ymm4, ymm4
        vpsignb ymm5, ymm1, ymm2
        vpmaddubsw ymm5, ymm3, ymm5
        vpmaddwd ymm5, ymm5, ymm7
        vcvtdq2ps ymm5, ymm5
        movzx   eax, word ptr [r10 + r9 * 2]
        vmovd   xmm6, eax
        db      0C4H, 0E2H, 79H, 13H, 0F6H // vcvtph2ps xmm6, xmm6 (F16C)
        vmulss  xmm2, xmm6, dword ptr [r12]
        vbroadcastss ymm2, xmm2
        vfmadd231ps ymm11, ymm4, ymm2
        vmulss  xmm2, xmm6, dword ptr [r13]
        vbroadcastss ymm2, xmm2
        vfmadd231ps ymm15, ymm5, ymm2
        add     r8, 34
        add     r10, 34
        add     rsi, 34
        add     rdi, 34
        add     r12, 4
        add     r13, 4
        sub     rcx, 1
        jnz     @block
        // the eight lanes of the four rows into [row 0, row 1, row 2, row 3]
@done:  vhaddps ymm8, ymm8, ymm9
        vhaddps ymm10, ymm10, ymm11
        vhaddps ymm8, ymm8, ymm10
        vextractf128 xmm9, ymm8, 1
        vaddps  xmm8, xmm8, xmm9
        vhaddps ymm12, ymm12, ymm13
        vhaddps ymm14, ymm14, ymm15
        vhaddps ymm12, ymm12, ymm14
        vextractf128 xmm13, ymm12, 1
        vaddps  xmm12, xmm12, xmm13
        mov     rax, qword ptr [r11 + 56]
        vmovups oword ptr [rax], xmm8
        vmovups oword ptr [rax + 16], xmm12
        vzeroupper
        {$ifdef ABIWINX64}
        movups  xmm6, oword ptr [r11 + 128]
        movups  xmm7, oword ptr [r11 + 144]
        movups  xmm8, oword ptr [r11 + 160]
        movups  xmm9, oword ptr [r11 + 176]
        movups  xmm10, oword ptr [r11 + 192]
        movups  xmm11, oword ptr [r11 + 208]
        movups  xmm12, oword ptr [r11 + 224]
        movups  xmm13, oword ptr [r11 + 240]
        movups  xmm14, oword ptr [r11 + 256]
        movups  xmm15, oword ptr [r11 + 272]
        {$endif ABIWINX64}
        mov     rbx, qword ptr [r11 + 64]
        mov     rsi, qword ptr [r11 + 72]
        mov     rdi, qword ptr [r11 + 80]
        mov     r12, qword ptr [r11 + 88]
        mov     r13, qword ptr [r11 + 96]
end;

procedure Q8DotF32x4x2Avx2(w, xA, xB: PInferBlockQ8_0; aBlocks: PtrInt;
  aDxA, aDxB: PSingleArray; aStride: PtrInt; aOut: PSingleArray);
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(w);
  args.A[1] := PtrInt(xA);
  args.A[2] := PtrInt(xB);
  args.A[3] := aBlocks;
  args.A[4] := PtrInt(aDxA);
  args.A[5] := PtrInt(aDxB);
  args.A[6] := aStride;
  args.A[7] := PtrInt(aOut);
  Q8DotF32x4x2Avx2Asm(args);
end;

/// Q8BlockDots4Avx2 body: A = w, x, aBlocks, aSums, aStride
// - exact int32 sums for any int8 input, -128 included: the bytes are sign
// extended to int16 (vpmovsxbw) and multiplied pairwise (vpmaddwd)
procedure Q8BlockDots4Avx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        mov     qword ptr [r11 + 72], rsi
        mov     qword ptr [r11 + 80], rdi
        {$ifdef ABIWINX64}
        vmovups oword ptr [r11 + 128], xmm6
        vmovups oword ptr [r11 + 144], xmm7
        vmovups oword ptr [r11 + 160], xmm8
        vmovups oword ptr [r11 + 176], xmm9
        vmovups oword ptr [r11 + 192], xmm10
        vmovups oword ptr [r11 + 208], xmm11
        {$endif ABIWINX64}
        // r8 = w row 0, r10 = w row 1, r9 = aStride, rsi = x, rcx = aBlocks,
        // rdi = aSums
        mov     r8, qword ptr [r11]
        mov     rsi, qword ptr [r11 + 8]
        mov     rcx, qword ptr [r11 + 16]
        mov     rdi, qword ptr [r11 + 24]
        mov     r9, qword ptr [r11 + 32]
        lea     r10, [r8 + r9]
        test    rcx, rcx
        jz      @done
@block: vpmovsxbw ymm2, oword ptr [rsi + 2]
        vpmovsxbw ymm3, oword ptr [rsi + 18]
        vpmovsxbw ymm4, oword ptr [r8 + 2]
        vpmaddwd ymm4, ymm4, ymm2
        vpmovsxbw ymm5, oword ptr [r8 + 18]
        vpmaddwd ymm5, ymm5, ymm3
        vpaddd  ymm4, ymm4, ymm5
        vpmovsxbw ymm6, oword ptr [r10 + 2]
        vpmaddwd ymm6, ymm6, ymm2
        vpmovsxbw ymm7, oword ptr [r10 + 18]
        vpmaddwd ymm7, ymm7, ymm3
        vpaddd  ymm6, ymm6, ymm7
        vpmovsxbw ymm8, oword ptr [r8 + r9 * 2 + 2]
        vpmaddwd ymm8, ymm8, ymm2
        vpmovsxbw ymm9, oword ptr [r8 + r9 * 2 + 18]
        vpmaddwd ymm9, ymm9, ymm3
        vpaddd  ymm8, ymm8, ymm9
        vpmovsxbw ymm10, oword ptr [r10 + r9 * 2 + 2]
        vpmaddwd ymm10, ymm10, ymm2
        vpmovsxbw ymm11, oword ptr [r10 + r9 * 2 + 18]
        vpmaddwd ymm11, ymm11, ymm3
        vpaddd  ymm10, ymm10, ymm11
        vphaddd ymm4, ymm4, ymm6
        vphaddd ymm8, ymm8, ymm10
        vphaddd ymm4, ymm4, ymm8
        vextracti128 xmm5, ymm4, 1
        vpaddd  xmm4, xmm4, xmm5
        vmovdqu oword ptr [rdi], xmm4
        add     r8, 34
        add     r10, 34
        add     rsi, 34
        add     rdi, 16
        sub     rcx, 1
        jnz     @block
@done:  vzeroupper
        {$ifdef ABIWINX64}
        movups  xmm6, oword ptr [r11 + 128]
        movups  xmm7, oword ptr [r11 + 144]
        movups  xmm8, oword ptr [r11 + 160]
        movups  xmm9, oword ptr [r11 + 176]
        movups  xmm10, oword ptr [r11 + 192]
        movups  xmm11, oword ptr [r11 + 208]
        {$endif ABIWINX64}
        mov     rsi, qword ptr [r11 + 72]
        mov     rdi, qword ptr [r11 + 80]
end;

procedure Q8BlockDots4Avx2(w, x: PInferBlockQ8_0; aBlocks: PtrInt;
  aSums: PIntegerArray; aStride: PtrInt);
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(w);
  args.A[1] := PtrInt(x);
  args.A[2] := aBlocks;
  args.A[3] := PtrInt(aSums);
  args.A[4] := aStride;
  Q8BlockDots4Avx2Asm(args);
end;

/// Mxfp4UnpackAvx2 body: A = aSrc, aBlocks, aDst, aHalf, aValues - per block
// the FP16 scale from the table, the low and the high nibbles through the
// 16-byte table (vpshufb) as 32 int8; only volatile registers
procedure Mxfp4UnpackAvx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        mov     r8, qword ptr [r11]
        mov     rcx, qword ptr [r11 + 8]
        mov     r10, qword ptr [r11 + 16]
        mov     r9, qword ptr [r11 + 24]
        mov     rdx, qword ptr [r11 + 32]
        test    rcx, rcx
        jz      @done
        vmovdqu xmm5, oword ptr [rdx]    // the 16 values
        mov     eax, 0F0F0F0FH
        vmovd   xmm4, eax
        vpshufd xmm4, xmm4, 0            // the nibble mask
@block: movzx   eax, byte ptr [r8]
        movzx   eax, word ptr [r9 + rax * 2]
        mov     word ptr [r10], ax
        vmovdqu xmm0, oword ptr [r8 + 1]
        vpand   xmm1, xmm0, xmm4
        vpsrlw  xmm2, xmm0, 4
        vpand   xmm2, xmm2, xmm4
        vpshufb xmm1, xmm5, xmm1
        vpshufb xmm2, xmm5, xmm2
        vmovdqu oword ptr [r10 + 2], xmm1
        vmovdqu oword ptr [r10 + 18], xmm2
        add     r8, 17
        add     r10, 34
        sub     rcx, 1
        jnz     @block
@done:
end;

procedure Mxfp4UnpackAvx2(aSrc: pointer; aBlocks: PtrInt; aDst, aHalf,
  aValues: pointer);
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(aSrc);
  args.A[1] := aBlocks;
  args.A[2] := PtrInt(aDst);
  args.A[3] := PtrInt(aHalf);
  args.A[4] := PtrInt(aValues);
  Mxfp4UnpackAvx2Asm(args);
end;

/// Q5UnpackAvx2 body: A = aSrc, aBlocks, aDst - per block the scale copied,
// the low and the high nibbles of qs as one 32-byte row, the fifth bits of
// qh spread to the 32 lanes (vpshufb: qh byte j shr 3 to lane j), tested
// against the bits 1 .. 128 (vpcmpeqb) and masked to 16, minus 16 (backlog
// B16); only volatile registers
procedure Q5UnpackAvx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        mov     r8, qword ptr [r11]
        mov     rcx, qword ptr [r11 + 8]
        mov     r10, qword ptr [r11 + 16]
        test    rcx, rcx
        jz      @done
        mov     eax, 0F0F0F0FH
        vmovd   xmm2, eax
        vpbroadcastd ymm2, xmm2          // the nibble mask
        mov     eax, 10101010H
        vmovd   xmm3, eax
        vpbroadcastd ymm3, xmm3          // 16 per byte
        mov     rax, 8040201008040201H
        vmovq   xmm4, rax
        vpbroadcastq ymm4, xmm4          // the bits 1 .. 128 per byte
        mov     rax, 0101010101010101H
        vmovq   xmm5, rax
        vpslldq xmm5, xmm5, 8            // byte 0 x 8, byte 1 x 8
        mov     eax, 02020202H
        vmovd   xmm1, eax
        vpbroadcastd ymm1, xmm1
        vperm2i128 ymm1, ymm1, ymm1, 08H // 0 in the low lane, 2 in the high
        vinserti128 ymm5, ymm5, xmm5, 1
        vpaddb  ymm5, ymm5, ymm1         // high lane: byte 2 x 8, byte 3 x 8
@block: movzx   eax, word ptr [r8]
        mov     word ptr [r10], ax
        vmovdqu xmm1, oword ptr [r8 + 6]
        vpsrlw  xmm0, xmm1, 4
        vinserti128 ymm1, ymm1, xmm0, 1
        vpand   ymm1, ymm1, ymm2         // low nibbles, then the high ones
        vpbroadcastd ymm0, dword ptr [r8 + 2]
        vpshufb ymm0, ymm0, ymm5         // qh byte j shr 3 in lane j
        vpand   ymm0, ymm0, ymm4
        vpcmpeqb ymm0, ymm0, ymm4        // bit j set: 0FFH
        vpand   ymm0, ymm0, ymm3
        vpor    ymm1, ymm1, ymm0
        vpsubb  ymm1, ymm1, ymm3         // q - 16
        vmovdqu yword ptr [r10 + 2], ymm1
        add     r8, 22
        add     r10, 34
        sub     rcx, 1
        jnz     @block
@done:  vzeroupper
end;

procedure Q5UnpackAvx2(aSrc: pointer; aBlocks: PtrInt; aDst: pointer);
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(aSrc);
  args.A[1] := aBlocks;
  args.A[2] := PtrInt(aDst);
  Q5UnpackAvx2Asm(args);
end;

/// Q51UnpackAvx2 body: as Q5UnpackAvx2 for 24-byte Q5_1 blocks (d, m, qh, qs),
// without the offset (q stays 0..31) and with m left out (the caller adds
// m * sum(x) per block)
procedure Q51UnpackAvx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        mov     r8, qword ptr [r11]
        mov     rcx, qword ptr [r11 + 8]
        mov     r10, qword ptr [r11 + 16]
        test    rcx, rcx
        jz      @done
        mov     eax, 0F0F0F0FH
        vmovd   xmm2, eax
        vpbroadcastd ymm2, xmm2          // the nibble mask
        mov     eax, 10101010H
        vmovd   xmm3, eax
        vpbroadcastd ymm3, xmm3          // 16 per byte
        mov     rax, 8040201008040201H
        vmovq   xmm4, rax
        vpbroadcastq ymm4, xmm4          // the bits 1 .. 128 per byte
        mov     rax, 0101010101010101H
        vmovq   xmm5, rax
        vpslldq xmm5, xmm5, 8            // byte 0 x 8, byte 1 x 8
        mov     eax, 02020202H
        vmovd   xmm1, eax
        vpbroadcastd ymm1, xmm1
        vperm2i128 ymm1, ymm1, ymm1, 08H // 0 in the low lane, 2 in the high
        vinserti128 ymm5, ymm5, xmm5, 1
        vpaddb  ymm5, ymm5, ymm1         // high lane: byte 2 x 8, byte 3 x 8
@block: movzx   eax, word ptr [r8]
        mov     word ptr [r10], ax
        vmovdqu xmm1, oword ptr [r8 + 8]
        vpsrlw  xmm0, xmm1, 4
        vinserti128 ymm1, ymm1, xmm0, 1
        vpand   ymm1, ymm1, ymm2         // low nibbles, then the high ones
        vpbroadcastd ymm0, dword ptr [r8 + 4]
        vpshufb ymm0, ymm0, ymm5         // qh byte j shr 3 in lane j
        vpand   ymm0, ymm0, ymm4
        vpcmpeqb ymm0, ymm0, ymm4        // bit j set: 0FFH
        vpand   ymm0, ymm0, ymm3
        vpor    ymm1, ymm1, ymm0
        vmovdqu yword ptr [r10 + 2], ymm1
        add     r8, 24
        add     r10, 34
        sub     rcx, 1
        jnz     @block
@done:  vzeroupper
end;

procedure Q51UnpackAvx2(aSrc: pointer; aBlocks: PtrInt; aDst: pointer);
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(aSrc);
  args.A[1] := aBlocks;
  args.A[2] := PtrInt(aDst);
  Q51UnpackAvx2Asm(args);
end;

/// Q8BlockDotsAvx2 body: A = w, x, aBlocks, aSums - exact, as the 4-row one
procedure Q8BlockDotsAvx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        mov     r8, qword ptr [r11]
        mov     r9, qword ptr [r11 + 8]
        mov     rcx, qword ptr [r11 + 16]
        mov     r10, qword ptr [r11 + 24]
        test    rcx, rcx
        jz      @done
@block: vpmovsxbw ymm2, oword ptr [r9 + 2]
        vpmovsxbw ymm3, oword ptr [r9 + 18]
        vpmovsxbw ymm4, oword ptr [r8 + 2]
        vpmaddwd ymm4, ymm4, ymm2
        vpmovsxbw ymm5, oword ptr [r8 + 18]
        vpmaddwd ymm5, ymm5, ymm3
        vpaddd  ymm4, ymm4, ymm5
        vextracti128 xmm5, ymm4, 1
        vpaddd  xmm4, xmm4, xmm5
        vphaddd xmm4, xmm4, xmm4
        vphaddd xmm4, xmm4, xmm4
        vmovd   dword ptr [r10], xmm4
        add     r8, 34
        add     r9, 34
        add     r10, 4
        sub     rcx, 1
        jnz     @block
@done:  vzeroupper
end;

procedure Q8BlockDotsAvx2(w, x: PInferBlockQ8_0; aBlocks: PtrInt;
  aSums: PIntegerArray);
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(w);
  args.A[1] := PtrInt(x);
  args.A[2] := aBlocks;
  args.A[3] := PtrInt(aSums);
  Q8BlockDotsAvx2Asm(args);
end;

/// DotsF32Avx2 body: A = q, k, aStride, aKeys, aDim, aOut
// - per key two accumulators of eight float lanes (FMA), summed at the end
procedure DotsF32Avx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        mov     qword ptr [r11 + 64], rbx
        mov     qword ptr [r11 + 72], rsi
        mov     qword ptr [r11 + 80], rdi
        // r8 = q, r9 = k, r10 = aStride, rcx = aKeys, rdx = aDim, rax = aOut
        mov     r8, qword ptr [r11]
        mov     r9, qword ptr [r11 + 8]
        mov     r10, qword ptr [r11 + 16]
        mov     rcx, qword ptr [r11 + 24]
        mov     rdx, qword ptr [r11 + 32]
        mov     rax, qword ptr [r11 + 40]
        test    rcx, rcx
        jz      @done
        test    rdx, rdx
        jz      @done
@key:   mov     rsi, r9
        mov     rdi, r8
        mov     rbx, rdx
        vxorps  ymm0, ymm0, ymm0
        vxorps  ymm1, ymm1, ymm1
@dim:   vmovups ymm2, yword ptr [rdi]
        vmovups ymm3, yword ptr [rdi + 32]
        vfmadd231ps ymm0, ymm2, yword ptr [rsi]
        vfmadd231ps ymm1, ymm3, yword ptr [rsi + 32]
        add     rdi, 64
        add     rsi, 64
        sub     rbx, 16
        jnz     @dim
        vaddps  ymm0, ymm0, ymm1
        vextractf128 xmm1, ymm0, 1
        vaddps  xmm0, xmm0, xmm1
        vhaddps xmm0, xmm0, xmm0
        vhaddps xmm0, xmm0, xmm0
        vmovss  dword ptr [rax], xmm0
        add     rax, 4
        add     r9, r10
        sub     rcx, 1
        jnz     @key
@done:  vzeroupper
        mov     rbx, qword ptr [r11 + 64]
        mov     rsi, qword ptr [r11 + 72]
        mov     rdi, qword ptr [r11 + 80]
end;

procedure DotsF32Avx2(a, b: PSingle; aStride, aCount, aDim: PtrInt;
  aOut: PSingleArray);
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(a);
  args.A[1] := PtrInt(b);
  args.A[2] := aStride;
  args.A[3] := aCount;
  args.A[4] := aDim;
  args.A[5] := PtrInt(aOut);
  DotsF32Avx2Asm(args);
end;

/// AxpyRowsF32Avx2 body: A = p, v, aStride, aKeys, aDim, y
procedure AxpyRowsF32Avx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        mov     qword ptr [r11 + 64], rbx
        mov     qword ptr [r11 + 72], rsi
        mov     qword ptr [r11 + 80], rdi
        // r8 = p, r9 = v, r10 = aStride, rcx = aKeys, rdx = aDim, rax = y
        mov     r8, qword ptr [r11]
        mov     r9, qword ptr [r11 + 8]
        mov     r10, qword ptr [r11 + 16]
        mov     rcx, qword ptr [r11 + 24]
        mov     rdx, qword ptr [r11 + 32]
        mov     rax, qword ptr [r11 + 40]
        test    rcx, rcx
        jz      @done
        test    rdx, rdx
        jz      @done
@key:   vbroadcastss ymm3, dword ptr [r8]
        add     r8, 4
        mov     rsi, r9
        mov     rdi, rax
        mov     rbx, rdx
@dim:   vmovups ymm4, yword ptr [rdi]
        vmovups ymm5, yword ptr [rdi + 32]
        vfmadd231ps ymm4, ymm3, yword ptr [rsi]
        vfmadd231ps ymm5, ymm3, yword ptr [rsi + 32]
        vmovups yword ptr [rdi], ymm4
        vmovups yword ptr [rdi + 32], ymm5
        add     rdi, 64
        add     rsi, 64
        sub     rbx, 16
        jnz     @dim
        add     r9, r10
        sub     rcx, 1
        jnz     @key
@done:  vzeroupper
        mov     rbx, qword ptr [r11 + 64]
        mov     rsi, qword ptr [r11 + 72]
        mov     rdi, qword ptr [r11 + 80]
end;

procedure AxpyRowsF32Avx2(p, v: PSingle; aStride, aKeys, aDim: PtrInt;
  y: PSingleArray);
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(p);
  args.A[1] := PtrInt(v);
  args.A[2] := aStride;
  args.A[3] := aKeys;
  args.A[4] := aDim;
  args.A[5] := PtrInt(y);
  AxpyRowsF32Avx2Asm(args);
end;

/// DeltaRowsF32Avx2 body: A = s, k, q, v, aRows, aDim, aCoef, aOut; G[7] is
// the scratch of delta
procedure DeltaRowsF32Avx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        mov     qword ptr [r11 + 64], rbx
        mov     qword ptr [r11 + 72], rsi
        mov     qword ptr [r11 + 80], rdi
        // r8 = the row, r9 = v, r10 = aOut, rcx = aRows, rdx = aDim,
        // ymm4 = the decay in every lane
        mov     r8, qword ptr [r11]
        mov     r9, qword ptr [r11 + 24]
        mov     rcx, qword ptr [r11 + 32]
        mov     rdx, qword ptr [r11 + 40]
        mov     r10, qword ptr [r11 + 56]
        test    rcx, rcx
        jz      @done
        test    rdx, rdx
        jz      @done
        mov     rax, qword ptr [r11 + 48]
        vbroadcastss ymm4, dword ptr [rax]
@row:   mov     rax, r8
        mov     rsi, qword ptr [r11 + 8]
        mov     rbx, rdx
        vxorps  ymm0, ymm0, ymm0
        vxorps  ymm1, ymm1, ymm1
        // r := r * decay, kept; ymm0/1 += r * k
@decay: vmulps  ymm2, ymm4, yword ptr [rax]
        vmulps  ymm3, ymm4, yword ptr [rax + 32]
        vmovups yword ptr [rax], ymm2
        vmovups yword ptr [rax + 32], ymm3
        vfmadd231ps ymm0, ymm2, yword ptr [rsi]
        vfmadd231ps ymm1, ymm3, yword ptr [rsi + 32]
        add     rax, 64
        add     rsi, 64
        sub     rbx, 16
        jnz     @decay
        vaddps  ymm0, ymm0, ymm1
        vextractf128 xmm1, ymm0, 1
        vaddps  xmm0, xmm0, xmm1
        vhaddps xmm0, xmm0, xmm0
        vhaddps xmm0, xmm0, xmm0
        // delta := (v[j] - r . k) * beta in every lane of ymm5
        vmovss  xmm1, dword ptr [r9]
        vsubss  xmm1, xmm1, xmm0
        mov     rax, qword ptr [r11 + 48]
        vmulss  xmm1, xmm1, dword ptr [rax + 4]
        vmovss  dword ptr [r11 + 120], xmm1
        vbroadcastss ymm5, dword ptr [r11 + 120]
        add     r9, 4
        mov     rax, r8
        mov     rsi, qword ptr [r11 + 8]
        mov     rdi, qword ptr [r11 + 16]
        mov     rbx, rdx
        vxorps  ymm0, ymm0, ymm0
        vxorps  ymm1, ymm1, ymm1
        // r := r + delta * k, kept; ymm0/1 += r * q
@upd:   vmovups ymm2, yword ptr [rax]
        vmovups ymm3, yword ptr [rax + 32]
        vfmadd231ps ymm2, ymm5, yword ptr [rsi]
        vfmadd231ps ymm3, ymm5, yword ptr [rsi + 32]
        vmovups yword ptr [rax], ymm2
        vmovups yword ptr [rax + 32], ymm3
        vfmadd231ps ymm0, ymm2, yword ptr [rdi]
        vfmadd231ps ymm1, ymm3, yword ptr [rdi + 32]
        add     rax, 64
        add     rsi, 64
        add     rdi, 64
        sub     rbx, 16
        jnz     @upd
        vaddps  ymm0, ymm0, ymm1
        vextractf128 xmm1, ymm0, 1
        vaddps  xmm0, xmm0, xmm1
        vhaddps xmm0, xmm0, xmm0
        vhaddps xmm0, xmm0, xmm0
        vmovss  dword ptr [r10], xmm0
        add     r10, 4
        mov     r8, rax // the next row follows this one
        sub     rcx, 1
        jnz     @row
@done:  vzeroupper
        mov     rbx, qword ptr [r11 + 64]
        mov     rsi, qword ptr [r11 + 72]
        mov     rdi, qword ptr [r11 + 80]
end;

procedure DeltaRowsF32Avx2(s, k, q, v: PSingle; aRows, aDim: PtrInt;
  aCoef, aOut: PSingleArray);
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(s);
  args.A[1] := PtrInt(k);
  args.A[2] := PtrInt(q);
  args.A[3] := PtrInt(v);
  args.A[4] := aRows;
  args.A[5] := aDim;
  args.A[6] := PtrInt(aCoef);
  args.A[7] := PtrInt(aOut);
  DeltaRowsF32Avx2Asm(args);
end;

/// Q8QuantizeRowAvx2 body: A = x, aBlocks, y; A[3] receives the status
// - the same bytes as InferQuantizeRowQ8_0Pascal: d = max|x| / 127 in single,
// kept as FP16 rounded to nearest even (vcvtps2ph), +Inf written as bits from
// 65520 on (the conversion would raise the overflow FPC and Delphi unmask);
// q = x * (1 / d) rounded to nearest even (vroundps, not the MXCSR mode),
// all q = 0 when d <= 2^-128; a block with a NaN or an infinity stops the row
procedure Q8QuantizeRowAvx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        {$ifdef ABIWINX64}
        vmovups oword ptr [r11 + 128], xmm6
        vmovups oword ptr [r11 + 144], xmm7
        vmovups oword ptr [r11 + 160], xmm8
        vmovups oword ptr [r11 + 176], xmm9
        vmovups oword ptr [r11 + 192], xmm10
        vmovups oword ptr [r11 + 208], xmm11
        vmovups oword ptr [r11 + 224], xmm12
        vmovups oword ptr [r11 + 240], xmm13
        vmovups oword ptr [r11 + 256], xmm14
        vmovups oword ptr [r11 + 272], xmm15
        {$endif ABIWINX64}
        // r8 = x, rcx = blocks left, r9 = y, rdx = aBlocks
        mov     r8, qword ptr [r11]
        mov     rdx, qword ptr [r11 + 8]
        mov     r9, qword ptr [r11 + 16]
        mov     rcx, rdx
        mov     eax, 7FFFFFFFH
        vmovd   xmm15, eax
        vpbroadcastd ymm15, xmm15        // |x| mask
        mov     eax, 7F800000H
        vmovd   xmm14, eax
        vpbroadcastd ymm14, xmm14        // exponent mask: NaN and infinity
        mov     eax, 42FE0000H
        vmovd   xmm13, eax               // 127.0
        mov     eax, 00200000H
        vmovd   xmm12, eax               // 2^-128
        mov     eax, 477FF000H
        vmovd   xmm11, eax               // 65520.0: rounds to +Inf in FP16
        mov     eax, 3F800000H
        vmovd   xmm10, eax               // 1.0
        mov     rax, 0703060205010400H
        vmovq   xmm9, rax
        vpmovzxbd ymm9, xmm9             // dwords 0 4 1 5 2 6 3 7: undo the
                                         // lane order of the two packs
        test    rcx, rcx
        jz      @ok
@block: vmovups ymm0, yword ptr [r8]
        vmovups ymm1, yword ptr [r8 + 32]
        vmovups ymm2, yword ptr [r8 + 64]
        vmovups ymm3, yword ptr [r8 + 96]
        vandps  ymm4, ymm0, ymm14
        vpcmpeqd ymm4, ymm4, ymm14
        vandps  ymm5, ymm1, ymm14
        vpcmpeqd ymm5, ymm5, ymm14
        vpor    ymm4, ymm4, ymm5
        vandps  ymm5, ymm2, ymm14
        vpcmpeqd ymm5, ymm5, ymm14
        vpor    ymm4, ymm4, ymm5
        vandps  ymm5, ymm3, ymm14
        vpcmpeqd ymm5, ymm5, ymm14
        vpor    ymm4, ymm4, ymm5
        vptest  ymm4, ymm4
        jnz     @bad
        vandps  ymm4, ymm0, ymm15
        vandps  ymm5, ymm1, ymm15
        vmaxps  ymm4, ymm4, ymm5
        vandps  ymm5, ymm2, ymm15
        vandps  ymm6, ymm3, ymm15
        vmaxps  ymm5, ymm5, ymm6
        vmaxps  ymm4, ymm4, ymm5
        vextractf128 xmm5, ymm4, 1
        vmaxps  xmm4, xmm4, xmm5
        vmovhlps xmm5, xmm4, xmm4
        vmaxps  xmm4, xmm4, xmm5
        vmovshdup xmm5, xmm4
        vmaxss  xmm4, xmm4, xmm5
        vdivss  xmm4, xmm4, xmm13        // d = amax / 127
        // d in every lane: vcvtps2ph converts four, and the upper lanes still
        // hold partial maxima - one beyond 65504 would raise the overflow
        vbroadcastss xmm4, xmm4
        vucomiss xmm4, xmm11
        jae     @hinf
        db      0C4H, 0E3H, 79H, 1DH, 0E5H, 00H // vcvtps2ph xmm5, xmm4, 0 (F16C)
        vmovd   eax, xmm5
        mov     word ptr [r9], ax
        jmp     @hdone
@hinf:  mov     word ptr [r9], 7C00H
@hdone: vucomiss xmm4, xmm12
        jbe     @zero
        vdivss  xmm5, xmm10, xmm4        // 1 / d
        vbroadcastss ymm5, xmm5
        vmulps  ymm0, ymm0, ymm5
        vmulps  ymm1, ymm1, ymm5
        vmulps  ymm2, ymm2, ymm5
        vmulps  ymm3, ymm3, ymm5
        // nearest, ties to even, whatever rounding mode MXCSR holds (imm 8:
        // nearest, precision exception suppressed), then an exact truncation
        vroundps ymm0, ymm0, 8
        vroundps ymm1, ymm1, 8
        vroundps ymm2, ymm2, 8
        vroundps ymm3, ymm3, 8
        vcvttps2dq ymm0, ymm0
        vcvttps2dq ymm1, ymm1
        vcvttps2dq ymm2, ymm2
        vcvttps2dq ymm3, ymm3
        vpackssdw ymm0, ymm0, ymm1
        vpackssdw ymm2, ymm2, ymm3
        vpacksswb ymm0, ymm0, ymm2
        vpermd  ymm0, ymm9, ymm0
        vmovdqu yword ptr [r9 + 2], ymm0
        jmp     @next
@zero:  vpxor   ymm0, ymm0, ymm0
        vmovdqu yword ptr [r9 + 2], ymm0
@next:  add     r8, 128
        add     r9, 34
        sub     rcx, 1
        jnz     @block
@ok:    xor     eax, eax
        jmp     @ret
@bad:   mov     rax, rdx
        sub     rax, rcx
        add     rax, 1
@ret:   mov     qword ptr [r11 + 24], rax
        vzeroupper
        {$ifdef ABIWINX64}
        movups  xmm6, oword ptr [r11 + 128]
        movups  xmm7, oword ptr [r11 + 144]
        movups  xmm8, oword ptr [r11 + 160]
        movups  xmm9, oword ptr [r11 + 176]
        movups  xmm10, oword ptr [r11 + 192]
        movups  xmm11, oword ptr [r11 + 208]
        movups  xmm12, oword ptr [r11 + 224]
        movups  xmm13, oword ptr [r11 + 240]
        movups  xmm14, oword ptr [r11 + 256]
        movups  xmm15, oword ptr [r11 + 272]
        {$endif ABIWINX64}
end;

function Q8QuantizeRowAvx2(x: PSingle; aBlocks: PtrInt;
  y: PInferBlockQ8_0): PtrInt;
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(x);
  args.A[1] := aBlocks;
  args.A[2] := PtrInt(y);
  Q8QuantizeRowAvx2Asm(args);
  result := args.A[3];
end;

/// Q4KUnpackAvx2 body: A = w, aBlocks, y - the integer parts only; ymm0..ymm4
procedure Q4KUnpackAvx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        mov     r8, qword ptr [r11]
        mov     rcx, qword ptr [r11 + 8]
        mov     r9, qword ptr [r11 + 16]
        mov     eax, 0F0F0F0FH
        vmovd   xmm4, eax
        vpbroadcastd ymm4, xmm4          // the low nibble mask
        test    rcx, rcx
        jz      @done
@block: mov     eax, dword ptr [r8 + 4]
        mov     edx, eax
        and     eax, 3F3F3F3FH
        vmovd   xmm0, eax                // scales 0..3
        shr     edx, 6
        and     edx, 03030303H
        shl     edx, 4
        mov     eax, dword ptr [r8 + 12]
        and     eax, 0F0F0F0FH
        or      eax, edx
        vpinsrd xmm0, xmm0, eax, 1       // scales 4..7
        mov     eax, dword ptr [r8 + 8]
        mov     edx, eax
        and     eax, 3F3F3F3FH
        vmovd   xmm1, eax                // mins 0..3
        shr     edx, 6
        and     edx, 03030303H
        shl     edx, 4
        mov     eax, dword ptr [r8 + 12]
        shr     eax, 4
        and     eax, 0F0F0F0FH
        or      eax, edx
        vpinsrd xmm1, xmm1, eax, 1       // mins 4..7
        vpmovzxbw xmm1, xmm1
        vpunpcklwd xmm2, xmm1, xmm1
        vpunpckhwd xmm1, xmm1, xmm1
        vmovdqu oword ptr [r9 + 512], xmm2      // m0 m0 m1 m1 ..
        vmovdqu oword ptr [r9 + 528], xmm1
        vpmovzxbw xmm0, xmm0
        vpunpcklwd xmm2, xmm0, xmm0
        vpunpckhwd xmm3, xmm0, xmm0
        vpshufd xmm0, xmm2, 0
        vmovdqu oword ptr [r9 + 256], xmm0
        vmovdqu oword ptr [r9 + 272], xmm0
        vpshufd xmm0, xmm2, 55H
        vmovdqu oword ptr [r9 + 288], xmm0
        vmovdqu oword ptr [r9 + 304], xmm0
        vpshufd xmm0, xmm2, 0AAH
        vmovdqu oword ptr [r9 + 320], xmm0
        vmovdqu oword ptr [r9 + 336], xmm0
        vpshufd xmm0, xmm2, 0FFH
        vmovdqu oword ptr [r9 + 352], xmm0
        vmovdqu oword ptr [r9 + 368], xmm0
        vpshufd xmm0, xmm3, 0
        vmovdqu oword ptr [r9 + 384], xmm0
        vmovdqu oword ptr [r9 + 400], xmm0
        vpshufd xmm0, xmm3, 55H
        vmovdqu oword ptr [r9 + 416], xmm0
        vmovdqu oword ptr [r9 + 432], xmm0
        vpshufd xmm0, xmm3, 0AAH
        vmovdqu oword ptr [r9 + 448], xmm0
        vmovdqu oword ptr [r9 + 464], xmm0
        vpshufd xmm0, xmm3, 0FFH
        vmovdqu oword ptr [r9 + 480], xmm0
        vmovdqu oword ptr [r9 + 496], xmm0
        vmovdqu ymm0, yword ptr [r8 + 16]
        vpand   ymm1, ymm0, ymm4
        vpsrlw  ymm0, ymm0, 4
        vpand   ymm0, ymm0, ymm4
        vmovdqu yword ptr [r9 + 0], ymm1
        vmovdqu yword ptr [r9 + 32], ymm0
        vmovdqu ymm0, yword ptr [r8 + 48]
        vpand   ymm1, ymm0, ymm4
        vpsrlw  ymm0, ymm0, 4
        vpand   ymm0, ymm0, ymm4
        vmovdqu yword ptr [r9 + 64], ymm1
        vmovdqu yword ptr [r9 + 96], ymm0
        vmovdqu ymm0, yword ptr [r8 + 80]
        vpand   ymm1, ymm0, ymm4
        vpsrlw  ymm0, ymm0, 4
        vpand   ymm0, ymm0, ymm4
        vmovdqu yword ptr [r9 + 128], ymm1
        vmovdqu yword ptr [r9 + 160], ymm0
        vmovdqu ymm0, yword ptr [r8 + 112]
        vpand   ymm1, ymm0, ymm4
        vpsrlw  ymm0, ymm0, 4
        vpand   ymm0, ymm0, ymm4
        vmovdqu yword ptr [r9 + 192], ymm1
        vmovdqu yword ptr [r9 + 224], ymm0
        add     r8, 144
        add     r9, 576
        sub     rcx, 1
        jnz     @block
@done:  vzeroupper
end;

/// Q6KUnpackAvx2 body: A = w, aBlocks, y - the integer parts only; ymm0..ymm4
procedure Q6KUnpackAvx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        mov     r8, qword ptr [r11]
        mov     rcx, qword ptr [r11 + 8]
        mov     r9, qword ptr [r11 + 16]
        mov     eax, 03030303H
        vmovd   xmm3, eax
        vpbroadcastd ymm3, xmm3          // the 2-bit mask
        mov     eax, 0F0F0F0FH
        vmovd   xmm4, eax
        vpbroadcastd ymm4, xmm4          // the low nibble mask
        test    rcx, rcx
        jz      @done
@block:
        vmovd   xmm0, dword ptr [r8 + 192]
        vpinsrd xmm0, xmm0, dword ptr [r8 + 196], 1
        vpmovsxbw xmm0, xmm0
        vpsllw  xmm1, xmm0, 5
        vmovdqu oword ptr [r9 + 512], xmm1    // 32 * scale
        vpunpcklwd xmm1, xmm0, xmm0
        vpunpckhwd xmm2, xmm0, xmm0
        vpshufd xmm0, xmm1, 0
        vmovdqu oword ptr [r9 + 256], xmm0
        vpshufd xmm0, xmm1, 55H
        vmovdqu oword ptr [r9 + 272], xmm0
        vpshufd xmm0, xmm1, 0AAH
        vmovdqu oword ptr [r9 + 288], xmm0
        vpshufd xmm0, xmm1, 0FFH
        vmovdqu oword ptr [r9 + 304], xmm0
        vpshufd xmm0, xmm2, 0
        vmovdqu oword ptr [r9 + 320], xmm0
        vpshufd xmm0, xmm2, 55H
        vmovdqu oword ptr [r9 + 336], xmm0
        vpshufd xmm0, xmm2, 0AAH
        vmovdqu oword ptr [r9 + 352], xmm0
        vpshufd xmm0, xmm2, 0FFH
        vmovdqu oword ptr [r9 + 368], xmm0
        vmovd   xmm0, dword ptr [r8 + 200]
        vpinsrd xmm0, xmm0, dword ptr [r8 + 204], 1
        vpmovsxbw xmm0, xmm0
        vpsllw  xmm1, xmm0, 5
        vmovdqu oword ptr [r9 + 528], xmm1    // 32 * scale
        vpunpcklwd xmm1, xmm0, xmm0
        vpunpckhwd xmm2, xmm0, xmm0
        vpshufd xmm0, xmm1, 0
        vmovdqu oword ptr [r9 + 384], xmm0
        vpshufd xmm0, xmm1, 55H
        vmovdqu oword ptr [r9 + 400], xmm0
        vpshufd xmm0, xmm1, 0AAH
        vmovdqu oword ptr [r9 + 416], xmm0
        vpshufd xmm0, xmm1, 0FFH
        vmovdqu oword ptr [r9 + 432], xmm0
        vpshufd xmm0, xmm2, 0
        vmovdqu oword ptr [r9 + 448], xmm0
        vpshufd xmm0, xmm2, 55H
        vmovdqu oword ptr [r9 + 464], xmm0
        vpshufd xmm0, xmm2, 0AAH
        vmovdqu oword ptr [r9 + 480], xmm0
        vpshufd xmm0, xmm2, 0FFH
        vmovdqu oword ptr [r9 + 496], xmm0
        // positions 0..31
        vmovdqu ymm0, yword ptr [r8 + 0]
        vpand   ymm0, ymm0, ymm4
        vmovdqu ymm1, yword ptr [r8 + 128]
        vpand   ymm1, ymm1, ymm3
        vpsllw  ymm1, ymm1, 4
        vpor    ymm0, ymm0, ymm1
        vmovdqu yword ptr [r9 + 0], ymm0
        // positions 32..63
        vmovdqu ymm0, yword ptr [r8 + 32]
        vpand   ymm0, ymm0, ymm4
        vmovdqu ymm1, yword ptr [r8 + 128]
        vpsrlw  ymm1, ymm1, 2
        vpand   ymm1, ymm1, ymm3
        vpsllw  ymm1, ymm1, 4
        vpor    ymm0, ymm0, ymm1
        vmovdqu yword ptr [r9 + 32], ymm0
        // positions 64..95
        vmovdqu ymm0, yword ptr [r8 + 0]
        vpsrlw  ymm0, ymm0, 4
        vpand   ymm0, ymm0, ymm4
        vmovdqu ymm1, yword ptr [r8 + 128]
        vpsrlw  ymm1, ymm1, 4
        vpand   ymm1, ymm1, ymm3
        vpsllw  ymm1, ymm1, 4
        vpor    ymm0, ymm0, ymm1
        vmovdqu yword ptr [r9 + 64], ymm0
        // positions 96..127
        vmovdqu ymm0, yword ptr [r8 + 32]
        vpsrlw  ymm0, ymm0, 4
        vpand   ymm0, ymm0, ymm4
        vmovdqu ymm1, yword ptr [r8 + 128]
        vpsrlw  ymm1, ymm1, 6
        vpand   ymm1, ymm1, ymm3
        vpsllw  ymm1, ymm1, 4
        vpor    ymm0, ymm0, ymm1
        vmovdqu yword ptr [r9 + 96], ymm0
        // positions 128..159
        vmovdqu ymm0, yword ptr [r8 + 64]
        vpand   ymm0, ymm0, ymm4
        vmovdqu ymm1, yword ptr [r8 + 160]
        vpand   ymm1, ymm1, ymm3
        vpsllw  ymm1, ymm1, 4
        vpor    ymm0, ymm0, ymm1
        vmovdqu yword ptr [r9 + 128], ymm0
        // positions 160..191
        vmovdqu ymm0, yword ptr [r8 + 96]
        vpand   ymm0, ymm0, ymm4
        vmovdqu ymm1, yword ptr [r8 + 160]
        vpsrlw  ymm1, ymm1, 2
        vpand   ymm1, ymm1, ymm3
        vpsllw  ymm1, ymm1, 4
        vpor    ymm0, ymm0, ymm1
        vmovdqu yword ptr [r9 + 160], ymm0
        // positions 192..223
        vmovdqu ymm0, yword ptr [r8 + 64]
        vpsrlw  ymm0, ymm0, 4
        vpand   ymm0, ymm0, ymm4
        vmovdqu ymm1, yword ptr [r8 + 160]
        vpsrlw  ymm1, ymm1, 4
        vpand   ymm1, ymm1, ymm3
        vpsllw  ymm1, ymm1, 4
        vpor    ymm0, ymm0, ymm1
        vmovdqu yword ptr [r9 + 192], ymm0
        // positions 224..255
        vmovdqu ymm0, yword ptr [r8 + 96]
        vpsrlw  ymm0, ymm0, 4
        vpand   ymm0, ymm0, ymm4
        vmovdqu ymm1, yword ptr [r8 + 160]
        vpsrlw  ymm1, ymm1, 6
        vpand   ymm1, ymm1, ymm3
        vpsllw  ymm1, ymm1, 4
        vpor    ymm0, ymm0, ymm1
        vmovdqu yword ptr [r9 + 224], ymm0
        add     r8, 210
        add     r9, 576
        sub     rcx, 1
        jnz     @block
@done:  vzeroupper
end;

procedure KUnpackAvx2(w: pointer; aType: TInferDType; aBlocks: PtrInt;
  y: PInferBlockKUnpacked);
var
  args: TInferAvx2Args;
  b: PtrInt;
begin
  args.A[0] := PtrInt(w);
  args.A[1] := aBlocks;
  args.A[2] := PtrInt(y);
  if aType = idtQ4_K then
    Q4KUnpackAvx2Asm(args)
  else
    Q6KUnpackAvx2Asm(args);
  for b := 0 to aBlocks - 1 do
  begin
    if aType = idtQ4_K then
    begin
      y^.d := INFER_HALF[PInferBlockQ4_K(w)^.d];
      y^.dmin := INFER_HALF[PInferBlockQ4_K(w)^.dmin];
      y^.fold[0] := 0;
      y^.fold[1] := 0;
      inc(PInferBlockQ4_K(w));
    end
    else
    begin
      y^.d := INFER_HALF[PInferBlockQ6_K(w)^.d];
      y^.dmin := 0;
      y^.fold[0] := -1;
      y^.fold[1] := -1;
      inc(PInferBlockQ6_K(w));
    end;
    inc(y);
  end;
end;

/// KDotX4Avx2 body: A = w, x, aBlocks, aAcc, aXStride
// - one unpacked weight row against the four activation rows x + i * aXStride:
// the exact int32 sums of every block, then the arithmetic of the reference on
// the four rows at once, in doubles and without FMA - the bits of four single
// rows; ymm0..ymm7
procedure KDotX4Avx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        vmovups oword ptr [r11 + 128], xmm6
        vmovups oword ptr [r11 + 144], xmm7
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        // r8 = w, r9 rdx r10 rax = the four rows, rcx = aBlocks
        mov     r8, qword ptr [r11]
        mov     r9, qword ptr [r11 + 8]
        mov     rax, qword ptr [r11 + 32]
        lea     rdx, [r9 + rax]
        lea     r10, [r9 + rax * 2]
        add     rax, r10
        mov     rcx, qword ptr [r11 + 24]
        vmovupd ymm7, yword ptr [rcx]
        mov     rcx, qword ptr [r11 + 16]
        test    rcx, rcx
        jz      @done
@block: vpxor   ymm0, ymm0, ymm0
        vpxor   ymm1, ymm1, ymm1
        vpxor   ymm2, ymm2, ymm2
        vpxor   ymm3, ymm3, ymm3
        // positions 0..31
        vmovdqu ymm4, yword ptr [r8 + 0]
        vmovdqu ymm5, yword ptr [r8 + 256]
        vpmaddubsw ymm6, ymm4, yword ptr [r9 + 4]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm0, ymm0, ymm6
        vpmaddubsw ymm6, ymm4, yword ptr [rdx + 4]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpmaddubsw ymm6, ymm4, yword ptr [r10 + 4]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpmaddubsw ymm6, ymm4, yword ptr [rax + 4]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm3, ymm3, ymm6
        // positions 32..63
        vmovdqu ymm4, yword ptr [r8 + 32]
        vmovdqu ymm5, yword ptr [r8 + 288]
        vpmaddubsw ymm6, ymm4, yword ptr [r9 + 36]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm0, ymm0, ymm6
        vpmaddubsw ymm6, ymm4, yword ptr [rdx + 36]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpmaddubsw ymm6, ymm4, yword ptr [r10 + 36]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpmaddubsw ymm6, ymm4, yword ptr [rax + 36]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm3, ymm3, ymm6
        // positions 64..95
        vmovdqu ymm4, yword ptr [r8 + 64]
        vmovdqu ymm5, yword ptr [r8 + 320]
        vpmaddubsw ymm6, ymm4, yword ptr [r9 + 68]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm0, ymm0, ymm6
        vpmaddubsw ymm6, ymm4, yword ptr [rdx + 68]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpmaddubsw ymm6, ymm4, yword ptr [r10 + 68]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpmaddubsw ymm6, ymm4, yword ptr [rax + 68]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm3, ymm3, ymm6
        // positions 96..127
        vmovdqu ymm4, yword ptr [r8 + 96]
        vmovdqu ymm5, yword ptr [r8 + 352]
        vpmaddubsw ymm6, ymm4, yword ptr [r9 + 100]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm0, ymm0, ymm6
        vpmaddubsw ymm6, ymm4, yword ptr [rdx + 100]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpmaddubsw ymm6, ymm4, yword ptr [r10 + 100]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpmaddubsw ymm6, ymm4, yword ptr [rax + 100]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm3, ymm3, ymm6
        // positions 128..159
        vmovdqu ymm4, yword ptr [r8 + 128]
        vmovdqu ymm5, yword ptr [r8 + 384]
        vpmaddubsw ymm6, ymm4, yword ptr [r9 + 132]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm0, ymm0, ymm6
        vpmaddubsw ymm6, ymm4, yword ptr [rdx + 132]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpmaddubsw ymm6, ymm4, yword ptr [r10 + 132]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpmaddubsw ymm6, ymm4, yword ptr [rax + 132]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm3, ymm3, ymm6
        // positions 160..191
        vmovdqu ymm4, yword ptr [r8 + 160]
        vmovdqu ymm5, yword ptr [r8 + 416]
        vpmaddubsw ymm6, ymm4, yword ptr [r9 + 164]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm0, ymm0, ymm6
        vpmaddubsw ymm6, ymm4, yword ptr [rdx + 164]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpmaddubsw ymm6, ymm4, yword ptr [r10 + 164]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpmaddubsw ymm6, ymm4, yword ptr [rax + 164]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm3, ymm3, ymm6
        // positions 192..223
        vmovdqu ymm4, yword ptr [r8 + 192]
        vmovdqu ymm5, yword ptr [r8 + 448]
        vpmaddubsw ymm6, ymm4, yword ptr [r9 + 196]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm0, ymm0, ymm6
        vpmaddubsw ymm6, ymm4, yword ptr [rdx + 196]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpmaddubsw ymm6, ymm4, yword ptr [r10 + 196]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpmaddubsw ymm6, ymm4, yword ptr [rax + 196]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm3, ymm3, ymm6
        // positions 224..255
        vmovdqu ymm4, yword ptr [r8 + 224]
        vmovdqu ymm5, yword ptr [r8 + 480]
        vpmaddubsw ymm6, ymm4, yword ptr [r9 + 228]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm0, ymm0, ymm6
        vpmaddubsw ymm6, ymm4, yword ptr [rdx + 228]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpmaddubsw ymm6, ymm4, yword ptr [r10 + 228]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpmaddubsw ymm6, ymm4, yword ptr [rax + 228]
        vpmaddwd ymm6, ymm6, ymm5
        vpaddd  ymm3, ymm3, ymm6
        // the eight lanes of the four rows into [row 0, row 1, row 2, row 3]
        vphaddd ymm0, ymm0, ymm1
        vphaddd ymm2, ymm2, ymm3
        vphaddd ymm0, ymm0, ymm2
        vextracti128 xmm1, ymm0, 1
        vpaddd  xmm0, xmm0, xmm1
        // the same for the minimums times the activation group sums
        vmovdqu ymm5, yword ptr [r8 + 512]
        vpmaddwd ymm1, ymm5, yword ptr [r9 + 260]
        vpmaddwd ymm2, ymm5, yword ptr [rdx + 260]
        vpmaddwd ymm3, ymm5, yword ptr [r10 + 260]
        vpmaddwd ymm4, ymm5, yword ptr [rax + 260]
        vphaddd ymm1, ymm1, ymm2
        vphaddd ymm3, ymm3, ymm4
        vphaddd ymm1, ymm1, ymm3
        vextracti128 xmm2, ymm1, 1
        vpaddd  xmm1, xmm1, xmm2
        vpand   xmm2, xmm1, oword ptr [r8 + 560]
        vpsubd  xmm0, xmm0, xmm2         // Q6_K: part of the integer sum
        vcvtdq2pd ymm0, xmm0
        vcvtdq2pd ymm1, xmm1
        vmovss  xmm3, dword ptr [r9]
        vinsertps xmm3, xmm3, dword ptr [rdx], 10H
        vinsertps xmm3, xmm3, dword ptr [r10], 20H
        vinsertps xmm3, xmm3, dword ptr [rax], 30H
        vcvtps2pd ymm3, xmm3             // dx
        vmovupd xmm4, oword ptr [r8 + 544]      // d, dmin
        vunpckhpd xmm5, xmm4, xmm4
        vbroadcastsd ymm4, xmm4
        vbroadcastsd ymm5, xmm5
        vmulpd  ymm4, ymm4, ymm3
        vmulpd  ymm5, ymm5, ymm3
        vmulpd  ymm0, ymm0, ymm4
        vmulpd  ymm1, ymm1, ymm5
        vaddpd  ymm7, ymm7, ymm0
        vsubpd  ymm7, ymm7, ymm1
        add     r8, 576
        add     r9, 292
        add     rdx, 292
        add     r10, 292
        add     rax, 292
        sub     rcx, 1
        jnz     @block
@done:  mov     rcx, qword ptr [r11 + 24]
        vmovupd yword ptr [rcx], ymm7
        vzeroupper
        {$ifdef ABIWINX64}
        movups  xmm6, oword ptr [r11 + 128]
        movups  xmm7, oword ptr [r11 + 144]
        {$endif ABIWINX64}
end;

procedure KDotX4Avx2(w: PInferBlockKUnpacked; x: pointer; aBlocks: PtrInt;
  aAcc: PDoubleArray; aXStride: PtrInt);
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(w);
  args.A[1] := PtrInt(x);
  args.A[2] := aBlocks;
  args.A[3] := PtrInt(aAcc);
  args.A[4] := aXStride;
  KDotX4Avx2Asm(args);
end;

/// KGroupRowAvx2 and KGroupUnpackAvx2 body: A = aFrom, aTo, aBlocks, aFromStep,
// aToStep
// - the 256 quants of every block, from 16 groups of 16 to the order of
// TInferBlockKGroup; ymm0..ymm7
procedure KTransposeAvx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        vmovups oword ptr [r11 + 128], xmm6
        vmovups oword ptr [r11 + 144], xmm7
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        mov     r8, qword ptr [r11]
        mov     r9, qword ptr [r11 + 8]
        mov     rcx, qword ptr [r11 + 16]
        mov     rax, qword ptr [r11 + 24]
        mov     rdx, qword ptr [r11 + 32]
        test    rcx, rcx
        jz      @done
@block: vmovdqu ymm0, yword ptr [r8 + 0]      // groups 0 1
        vmovdqu ymm1, yword ptr [r8 + 32]     // 2 3
        vmovdqu ymm2, yword ptr [r8 + 64]     // 4 5
        vmovdqu ymm3, yword ptr [r8 + 96]     // 6 7
        vperm2i128 ymm4, ymm0, ymm2, 20H // 0 4
        vperm2i128 ymm5, ymm0, ymm2, 31H // 1 5
        vperm2i128 ymm6, ymm1, ymm3, 20H // 2 6
        vperm2i128 ymm7, ymm1, ymm3, 31H // 3 7
        vpunpckldq ymm0, ymm4, ymm5
        vpunpckhdq ymm1, ymm4, ymm5
        vpunpckldq ymm2, ymm6, ymm7
        vpunpckhdq ymm3, ymm6, ymm7
        vpunpcklqdq ymm4, ymm0, ymm2
        vpunpckhqdq ymm5, ymm0, ymm2
        vpunpcklqdq ymm6, ymm1, ymm3
        vpunpckhqdq ymm7, ymm1, ymm3
        vmovdqu yword ptr [r9 + 0], ymm4
        vmovdqu yword ptr [r9 + 32], ymm5
        vmovdqu yword ptr [r9 + 64], ymm6
        vmovdqu yword ptr [r9 + 96], ymm7
        vmovdqu ymm0, yword ptr [r8 + 128]      // groups 8 9
        vmovdqu ymm1, yword ptr [r8 + 160]     // 10 11
        vmovdqu ymm2, yword ptr [r8 + 192]     // 12 13
        vmovdqu ymm3, yword ptr [r8 + 224]     // 14 15
        vperm2i128 ymm4, ymm0, ymm2, 20H // 8 12
        vperm2i128 ymm5, ymm0, ymm2, 31H // 9 13
        vperm2i128 ymm6, ymm1, ymm3, 20H // 10 14
        vperm2i128 ymm7, ymm1, ymm3, 31H // 11 15
        vpunpckldq ymm0, ymm4, ymm5
        vpunpckhdq ymm1, ymm4, ymm5
        vpunpckldq ymm2, ymm6, ymm7
        vpunpckhdq ymm3, ymm6, ymm7
        vpunpcklqdq ymm4, ymm0, ymm2
        vpunpckhqdq ymm5, ymm0, ymm2
        vpunpcklqdq ymm6, ymm1, ymm3
        vpunpckhqdq ymm7, ymm1, ymm3
        vmovdqu yword ptr [r9 + 128], ymm4
        vmovdqu yword ptr [r9 + 160], ymm5
        vmovdqu yword ptr [r9 + 192], ymm6
        vmovdqu yword ptr [r9 + 224], ymm7
        add     r8, rax
        add     r9, rdx
        sub     rcx, 1
        jnz     @block
@done:
        vzeroupper
        {$ifdef ABIWINX64}
        movups  xmm6, oword ptr [r11 + 128]
        movups  xmm7, oword ptr [r11 + 144]
        {$endif ABIWINX64}
end;

procedure KTransposeAvx2(aFrom, aTo: pointer; aBlocks, aFromStep, aToStep: PtrInt);
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(aFrom);
  args.A[1] := PtrInt(aTo);
  args.A[2] := aBlocks;
  args.A[3] := aFromStep;
  args.A[4] := aToStep;
  KTransposeAvx2Asm(args);
end;

/// TInferKGroupRow
procedure KGroupRowAvx2(x: PInferBlockQ8_K; aBlocks: PtrInt; y: PInferBlockXGroup);
var
  b: PtrInt;
begin
  KTransposeAvx2(@x^.qs, y, aBlocks, SizeOf(x^), SizeOf(y^));
  for b := 1 to aBlocks do
  begin
    PHash256(@y^.bsums)^ := PHash256(@x^.bsums)^;
    y^.d := x^.d;
    inc(x);
    inc(y);
  end;
end;

/// TInferKGroupUnpack, over the common form of KUnpackAvx2
procedure KGroupUnpackAvx2(w: pointer; aType: TInferDType; aBlocks: PtrInt;
  y: PInferBlockKGroup);
const
  // the groups as vpackssdw leaves their sums
  PACKED_GROUP: array[0..15] of byte = (
    0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15);
var
  u: TInferBlockKUnpacked;
  b, i, s: PtrInt;
begin
  for b := 1 to aBlocks do
  begin
    KUnpackAvx2(w, aType, 1, @u);
    KTransposeAvx2(@u.qs, y, 1, 0, 0);
    for i := 0 to 15 do
    begin
      y^.scales[i] := u.scales[PACKED_GROUP[i], 0];
      s := u.scales[i, 0];
      if aType = idtQ4_K then
        s := s * $10001; // both halves of a pair of int16 sums (s is 0..63)
      y^.wide[i] := s;
    end;
    PHash256(@y^.mins)^ := PHash256(@u.mins)^;
    y^.d := u.d;
    y^.dmin := u.dmin;
    y^.fold[0] := u.fold[0];
    y^.fold[1] := u.fold[1];
    inc(PByte(w), INFER_DTYPE_SIZE[aType]);
    inc(y);
  end;
end;

/// Q4KGroupX4Vnni body: A = w, x, aBlocks, aAcc, aXStride
// - one grouped weight row against the four activation rows x + i * aXStride:
// the exact int32 sums of every block, then the arithmetic of the reference as
// in KDotX4Avx2; ymm0..ymm10
procedure Q4KGroupX4VnniAsm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        vmovups oword ptr [r11 + 128], xmm6
        vmovups oword ptr [r11 + 144], xmm7
        vmovups oword ptr [r11 + 160], xmm8
        vmovups oword ptr [r11 + 176], xmm9
        vmovups oword ptr [r11 + 192], xmm10
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        // r8 = w, r9 rdx r10 rax = the four rows, rcx = aBlocks
        mov     r8, qword ptr [r11]
        mov     r9, qword ptr [r11 + 8]
        mov     rax, qword ptr [r11 + 32]
        lea     rdx, [r9 + rax]
        lea     r10, [r9 + rax * 2]
        add     rax, r10
        mov     rcx, qword ptr [r11 + 24]
        vmovupd ymm10, yword ptr [rcx]
        mov     rcx, qword ptr [r11 + 16]
        test    rcx, rcx
        jz      @done
@block: vpxor   ymm0, ymm0, ymm0
        vpxor   ymm1, ymm1, ymm1
        vpxor   ymm2, ymm2, ymm2
        vpxor   ymm3, ymm3, ymm3
        vpxor   ymm4, ymm4, ymm4
        vpxor   ymm5, ymm5, ymm5
        vpxor   ymm6, ymm6, ymm6
        vpxor   ymm7, ymm7, ymm7
        // quants 0..3 of every group: 0..7 in ymm0..3, 8..15 in ymm4..7
        vmovdqu ymm8, yword ptr [r8 + 0]
        vmovdqu ymm9, yword ptr [r8 + 128]
        // vpdpbusd ymm0, ymm8, yword ptr [r9 + 0]
        db      0C4H, 0C2H, 3DH, 50H, 81H, 00H, 00H, 00H, 00H
        // vpdpbusd ymm1, ymm8, yword ptr [rdx + 0]
        db      0C4H, 0E2H, 3DH, 50H, 8AH, 00H, 00H, 00H, 00H
        // vpdpbusd ymm2, ymm8, yword ptr [r10 + 0]
        db      0C4H, 0C2H, 3DH, 50H, 92H, 00H, 00H, 00H, 00H
        // vpdpbusd ymm3, ymm8, yword ptr [rax + 0]
        db      0C4H, 0E2H, 3DH, 50H, 98H, 00H, 00H, 00H, 00H
        // vpdpbusd ymm4, ymm9, yword ptr [r9 + 128]
        db      0C4H, 0C2H, 35H, 50H, 0A1H, 80H, 00H, 00H, 00H
        // vpdpbusd ymm5, ymm9, yword ptr [rdx + 128]
        db      0C4H, 0E2H, 35H, 50H, 0AAH, 80H, 00H, 00H, 00H
        // vpdpbusd ymm6, ymm9, yword ptr [r10 + 128]
        db      0C4H, 0C2H, 35H, 50H, 0B2H, 80H, 00H, 00H, 00H
        // vpdpbusd ymm7, ymm9, yword ptr [rax + 128]
        db      0C4H, 0E2H, 35H, 50H, 0B8H, 80H, 00H, 00H, 00H
        // quants 4..7 of every group: 0..7 in ymm0..3, 8..15 in ymm4..7
        vmovdqu ymm8, yword ptr [r8 + 32]
        vmovdqu ymm9, yword ptr [r8 + 160]
        // vpdpbusd ymm0, ymm8, yword ptr [r9 + 32]
        db      0C4H, 0C2H, 3DH, 50H, 81H, 20H, 00H, 00H, 00H
        // vpdpbusd ymm1, ymm8, yword ptr [rdx + 32]
        db      0C4H, 0E2H, 3DH, 50H, 8AH, 20H, 00H, 00H, 00H
        // vpdpbusd ymm2, ymm8, yword ptr [r10 + 32]
        db      0C4H, 0C2H, 3DH, 50H, 92H, 20H, 00H, 00H, 00H
        // vpdpbusd ymm3, ymm8, yword ptr [rax + 32]
        db      0C4H, 0E2H, 3DH, 50H, 98H, 20H, 00H, 00H, 00H
        // vpdpbusd ymm4, ymm9, yword ptr [r9 + 160]
        db      0C4H, 0C2H, 35H, 50H, 0A1H, 0A0H, 00H, 00H, 00H
        // vpdpbusd ymm5, ymm9, yword ptr [rdx + 160]
        db      0C4H, 0E2H, 35H, 50H, 0AAH, 0A0H, 00H, 00H, 00H
        // vpdpbusd ymm6, ymm9, yword ptr [r10 + 160]
        db      0C4H, 0C2H, 35H, 50H, 0B2H, 0A0H, 00H, 00H, 00H
        // vpdpbusd ymm7, ymm9, yword ptr [rax + 160]
        db      0C4H, 0E2H, 35H, 50H, 0B8H, 0A0H, 00H, 00H, 00H
        // quants 8..11 of every group: 0..7 in ymm0..3, 8..15 in ymm4..7
        vmovdqu ymm8, yword ptr [r8 + 64]
        vmovdqu ymm9, yword ptr [r8 + 192]
        // vpdpbusd ymm0, ymm8, yword ptr [r9 + 64]
        db      0C4H, 0C2H, 3DH, 50H, 81H, 40H, 00H, 00H, 00H
        // vpdpbusd ymm1, ymm8, yword ptr [rdx + 64]
        db      0C4H, 0E2H, 3DH, 50H, 8AH, 40H, 00H, 00H, 00H
        // vpdpbusd ymm2, ymm8, yword ptr [r10 + 64]
        db      0C4H, 0C2H, 3DH, 50H, 92H, 40H, 00H, 00H, 00H
        // vpdpbusd ymm3, ymm8, yword ptr [rax + 64]
        db      0C4H, 0E2H, 3DH, 50H, 98H, 40H, 00H, 00H, 00H
        // vpdpbusd ymm4, ymm9, yword ptr [r9 + 192]
        db      0C4H, 0C2H, 35H, 50H, 0A1H, 0C0H, 00H, 00H, 00H
        // vpdpbusd ymm5, ymm9, yword ptr [rdx + 192]
        db      0C4H, 0E2H, 35H, 50H, 0AAH, 0C0H, 00H, 00H, 00H
        // vpdpbusd ymm6, ymm9, yword ptr [r10 + 192]
        db      0C4H, 0C2H, 35H, 50H, 0B2H, 0C0H, 00H, 00H, 00H
        // vpdpbusd ymm7, ymm9, yword ptr [rax + 192]
        db      0C4H, 0E2H, 35H, 50H, 0B8H, 0C0H, 00H, 00H, 00H
        // quants 12..15 of every group: 0..7 in ymm0..3, 8..15 in ymm4..7
        vmovdqu ymm8, yword ptr [r8 + 96]
        vmovdqu ymm9, yword ptr [r8 + 224]
        // vpdpbusd ymm0, ymm8, yword ptr [r9 + 96]
        db      0C4H, 0C2H, 3DH, 50H, 81H, 60H, 00H, 00H, 00H
        // vpdpbusd ymm1, ymm8, yword ptr [rdx + 96]
        db      0C4H, 0E2H, 3DH, 50H, 8AH, 60H, 00H, 00H, 00H
        // vpdpbusd ymm2, ymm8, yword ptr [r10 + 96]
        db      0C4H, 0C2H, 3DH, 50H, 92H, 60H, 00H, 00H, 00H
        // vpdpbusd ymm3, ymm8, yword ptr [rax + 96]
        db      0C4H, 0E2H, 3DH, 50H, 98H, 60H, 00H, 00H, 00H
        // vpdpbusd ymm4, ymm9, yword ptr [r9 + 224]
        db      0C4H, 0C2H, 35H, 50H, 0A1H, 0E0H, 00H, 00H, 00H
        // vpdpbusd ymm5, ymm9, yword ptr [rdx + 224]
        db      0C4H, 0E2H, 35H, 50H, 0AAH, 0E0H, 00H, 00H, 00H
        // vpdpbusd ymm6, ymm9, yword ptr [r10 + 224]
        db      0C4H, 0C2H, 35H, 50H, 0B2H, 0E0H, 00H, 00H, 00H
        // vpdpbusd ymm7, ymm9, yword ptr [rax + 224]
        db      0C4H, 0E2H, 35H, 50H, 0B8H, 0E0H, 00H, 00H, 00H
        // the group sums fit in int16 (16 * 15 * 127): one multiplication for all
        vpackssdw ymm0, ymm0, ymm4
        vpackssdw ymm1, ymm1, ymm5
        vpackssdw ymm2, ymm2, ymm6
        vpackssdw ymm3, ymm3, ymm7
        vmovdqu ymm8, yword ptr [r8 + 256]
        vpmaddwd ymm0, ymm0, ymm8
        vpmaddwd ymm1, ymm1, ymm8
        vpmaddwd ymm2, ymm2, ymm8
        vpmaddwd ymm3, ymm3, ymm8
        // the eight lanes of the four rows into [row 0, row 1, row 2, row 3]
        vphaddd ymm0, ymm0, ymm1
        vphaddd ymm2, ymm2, ymm3
        vphaddd ymm0, ymm0, ymm2
        vextracti128 xmm1, ymm0, 1
        vpaddd  xmm0, xmm0, xmm1
        // the same for the minimums times the activation group sums
        vmovdqu ymm5, yword ptr [r8 + 352]
        vpmaddwd ymm1, ymm5, yword ptr [r9 + 256]
        vpmaddwd ymm2, ymm5, yword ptr [rdx + 256]
        vpmaddwd ymm3, ymm5, yword ptr [r10 + 256]
        vpmaddwd ymm4, ymm5, yword ptr [rax + 256]
        vphaddd ymm1, ymm1, ymm2
        vphaddd ymm3, ymm3, ymm4
        vphaddd ymm1, ymm1, ymm3
        vextracti128 xmm2, ymm1, 1
        vpaddd  xmm1, xmm1, xmm2
        vpand   xmm2, xmm1, oword ptr [r8 + 400]
        vpsubd  xmm0, xmm0, xmm2         // Q6_K: part of the integer sum
        vcvtdq2pd ymm0, xmm0
        vcvtdq2pd ymm1, xmm1
        vmovss  xmm3, dword ptr [r9 + 288]
        vinsertps xmm3, xmm3, dword ptr [rdx + 288], 10H
        vinsertps xmm3, xmm3, dword ptr [r10 + 288], 20H
        vinsertps xmm3, xmm3, dword ptr [rax + 288], 30H
        vcvtps2pd ymm3, xmm3             // dx
        vmovupd xmm4, oword ptr [r8 + 384]      // d, dmin
        vunpckhpd xmm5, xmm4, xmm4
        vbroadcastsd ymm4, xmm4
        vbroadcastsd ymm5, xmm5
        vmulpd  ymm4, ymm4, ymm3
        vmulpd  ymm5, ymm5, ymm3
        vmulpd  ymm0, ymm0, ymm4
        vmulpd  ymm1, ymm1, ymm5
        vaddpd  ymm10, ymm10, ymm0
        vsubpd  ymm10, ymm10, ymm1
        add     r8, 416
        add     r9, 320
        add     rdx, 320
        add     r10, 320
        add     rax, 320
        sub     rcx, 1
        jnz     @block
@done:  mov     rcx, qword ptr [r11 + 24]
        vmovupd yword ptr [rcx], ymm10
        vzeroupper
        {$ifdef ABIWINX64}
        movups  xmm6, oword ptr [r11 + 128]
        movups  xmm7, oword ptr [r11 + 144]
        movups  xmm8, oword ptr [r11 + 160]
        movups  xmm9, oword ptr [r11 + 176]
        movups  xmm10, oword ptr [r11 + 192]
        {$endif ABIWINX64}
end;

procedure Q4KGroupX4Vnni(w: PInferBlockKGroup; x: PInferBlockXGroup; aBlocks: PtrInt;
  aAcc: PDoubleArray; aXStride: PtrInt);
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(w);
  args.A[1] := PtrInt(x);
  args.A[2] := aBlocks;
  args.A[3] := PtrInt(aAcc);
  args.A[4] := aXStride;
  Q4KGroupX4VnniAsm(args);
end;

/// Q6KGroupX4Vnni body, as Q4KGroupX4VnniAsm: the group sums need int32
procedure Q6KGroupX4VnniAsm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        vmovups oword ptr [r11 + 128], xmm6
        vmovups oword ptr [r11 + 144], xmm7
        vmovups oword ptr [r11 + 160], xmm8
        vmovups oword ptr [r11 + 176], xmm9
        vmovups oword ptr [r11 + 192], xmm10
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        // r8 = w, r9 rdx r10 rax = the four rows, rcx = aBlocks
        mov     r8, qword ptr [r11]
        mov     r9, qword ptr [r11 + 8]
        mov     rax, qword ptr [r11 + 32]
        lea     rdx, [r9 + rax]
        lea     r10, [r9 + rax * 2]
        add     rax, r10
        mov     rcx, qword ptr [r11 + 24]
        vmovupd ymm10, yword ptr [rcx]
        mov     rcx, qword ptr [r11 + 16]
        test    rcx, rcx
        jz      @done
@block: vpxor   ymm0, ymm0, ymm0
        vpxor   ymm1, ymm1, ymm1
        vpxor   ymm2, ymm2, ymm2
        vpxor   ymm3, ymm3, ymm3
        vpxor   ymm4, ymm4, ymm4
        vpxor   ymm5, ymm5, ymm5
        vpxor   ymm6, ymm6, ymm6
        vpxor   ymm7, ymm7, ymm7
        // quants 0..3 of every group: 0..7 in ymm0..3, 8..15 in ymm4..7
        vmovdqu ymm8, yword ptr [r8 + 0]
        vmovdqu ymm9, yword ptr [r8 + 128]
        // vpdpbusd ymm0, ymm8, yword ptr [r9 + 0]
        db      0C4H, 0C2H, 3DH, 50H, 81H, 00H, 00H, 00H, 00H
        // vpdpbusd ymm1, ymm8, yword ptr [rdx + 0]
        db      0C4H, 0E2H, 3DH, 50H, 8AH, 00H, 00H, 00H, 00H
        // vpdpbusd ymm2, ymm8, yword ptr [r10 + 0]
        db      0C4H, 0C2H, 3DH, 50H, 92H, 00H, 00H, 00H, 00H
        // vpdpbusd ymm3, ymm8, yword ptr [rax + 0]
        db      0C4H, 0E2H, 3DH, 50H, 98H, 00H, 00H, 00H, 00H
        // vpdpbusd ymm4, ymm9, yword ptr [r9 + 128]
        db      0C4H, 0C2H, 35H, 50H, 0A1H, 80H, 00H, 00H, 00H
        // vpdpbusd ymm5, ymm9, yword ptr [rdx + 128]
        db      0C4H, 0E2H, 35H, 50H, 0AAH, 80H, 00H, 00H, 00H
        // vpdpbusd ymm6, ymm9, yword ptr [r10 + 128]
        db      0C4H, 0C2H, 35H, 50H, 0B2H, 80H, 00H, 00H, 00H
        // vpdpbusd ymm7, ymm9, yword ptr [rax + 128]
        db      0C4H, 0E2H, 35H, 50H, 0B8H, 80H, 00H, 00H, 00H
        // quants 4..7 of every group: 0..7 in ymm0..3, 8..15 in ymm4..7
        vmovdqu ymm8, yword ptr [r8 + 32]
        vmovdqu ymm9, yword ptr [r8 + 160]
        // vpdpbusd ymm0, ymm8, yword ptr [r9 + 32]
        db      0C4H, 0C2H, 3DH, 50H, 81H, 20H, 00H, 00H, 00H
        // vpdpbusd ymm1, ymm8, yword ptr [rdx + 32]
        db      0C4H, 0E2H, 3DH, 50H, 8AH, 20H, 00H, 00H, 00H
        // vpdpbusd ymm2, ymm8, yword ptr [r10 + 32]
        db      0C4H, 0C2H, 3DH, 50H, 92H, 20H, 00H, 00H, 00H
        // vpdpbusd ymm3, ymm8, yword ptr [rax + 32]
        db      0C4H, 0E2H, 3DH, 50H, 98H, 20H, 00H, 00H, 00H
        // vpdpbusd ymm4, ymm9, yword ptr [r9 + 160]
        db      0C4H, 0C2H, 35H, 50H, 0A1H, 0A0H, 00H, 00H, 00H
        // vpdpbusd ymm5, ymm9, yword ptr [rdx + 160]
        db      0C4H, 0E2H, 35H, 50H, 0AAH, 0A0H, 00H, 00H, 00H
        // vpdpbusd ymm6, ymm9, yword ptr [r10 + 160]
        db      0C4H, 0C2H, 35H, 50H, 0B2H, 0A0H, 00H, 00H, 00H
        // vpdpbusd ymm7, ymm9, yword ptr [rax + 160]
        db      0C4H, 0E2H, 35H, 50H, 0B8H, 0A0H, 00H, 00H, 00H
        // quants 8..11 of every group: 0..7 in ymm0..3, 8..15 in ymm4..7
        vmovdqu ymm8, yword ptr [r8 + 64]
        vmovdqu ymm9, yword ptr [r8 + 192]
        // vpdpbusd ymm0, ymm8, yword ptr [r9 + 64]
        db      0C4H, 0C2H, 3DH, 50H, 81H, 40H, 00H, 00H, 00H
        // vpdpbusd ymm1, ymm8, yword ptr [rdx + 64]
        db      0C4H, 0E2H, 3DH, 50H, 8AH, 40H, 00H, 00H, 00H
        // vpdpbusd ymm2, ymm8, yword ptr [r10 + 64]
        db      0C4H, 0C2H, 3DH, 50H, 92H, 40H, 00H, 00H, 00H
        // vpdpbusd ymm3, ymm8, yword ptr [rax + 64]
        db      0C4H, 0E2H, 3DH, 50H, 98H, 40H, 00H, 00H, 00H
        // vpdpbusd ymm4, ymm9, yword ptr [r9 + 192]
        db      0C4H, 0C2H, 35H, 50H, 0A1H, 0C0H, 00H, 00H, 00H
        // vpdpbusd ymm5, ymm9, yword ptr [rdx + 192]
        db      0C4H, 0E2H, 35H, 50H, 0AAH, 0C0H, 00H, 00H, 00H
        // vpdpbusd ymm6, ymm9, yword ptr [r10 + 192]
        db      0C4H, 0C2H, 35H, 50H, 0B2H, 0C0H, 00H, 00H, 00H
        // vpdpbusd ymm7, ymm9, yword ptr [rax + 192]
        db      0C4H, 0E2H, 35H, 50H, 0B8H, 0C0H, 00H, 00H, 00H
        // quants 12..15 of every group: 0..7 in ymm0..3, 8..15 in ymm4..7
        vmovdqu ymm8, yword ptr [r8 + 96]
        vmovdqu ymm9, yword ptr [r8 + 224]
        // vpdpbusd ymm0, ymm8, yword ptr [r9 + 96]
        db      0C4H, 0C2H, 3DH, 50H, 81H, 60H, 00H, 00H, 00H
        // vpdpbusd ymm1, ymm8, yword ptr [rdx + 96]
        db      0C4H, 0E2H, 3DH, 50H, 8AH, 60H, 00H, 00H, 00H
        // vpdpbusd ymm2, ymm8, yword ptr [r10 + 96]
        db      0C4H, 0C2H, 3DH, 50H, 92H, 60H, 00H, 00H, 00H
        // vpdpbusd ymm3, ymm8, yword ptr [rax + 96]
        db      0C4H, 0E2H, 3DH, 50H, 98H, 60H, 00H, 00H, 00H
        // vpdpbusd ymm4, ymm9, yword ptr [r9 + 224]
        db      0C4H, 0C2H, 35H, 50H, 0A1H, 0E0H, 00H, 00H, 00H
        // vpdpbusd ymm5, ymm9, yword ptr [rdx + 224]
        db      0C4H, 0E2H, 35H, 50H, 0AAH, 0E0H, 00H, 00H, 00H
        // vpdpbusd ymm6, ymm9, yword ptr [r10 + 224]
        db      0C4H, 0C2H, 35H, 50H, 0B2H, 0E0H, 00H, 00H, 00H
        // vpdpbusd ymm7, ymm9, yword ptr [rax + 224]
        db      0C4H, 0E2H, 35H, 50H, 0B8H, 0E0H, 00H, 00H, 00H
        vmovdqu ymm8, yword ptr [r8 + 288]
        vmovdqu ymm9, yword ptr [r8 + 320]
        vpmulld ymm0, ymm0, ymm8
        vpmulld ymm4, ymm4, ymm9
        vpaddd  ymm0, ymm0, ymm4
        vpmulld ymm1, ymm1, ymm8
        vpmulld ymm5, ymm5, ymm9
        vpaddd  ymm1, ymm1, ymm5
        vpmulld ymm2, ymm2, ymm8
        vpmulld ymm6, ymm6, ymm9
        vpaddd  ymm2, ymm2, ymm6
        vpmulld ymm3, ymm3, ymm8
        vpmulld ymm7, ymm7, ymm9
        vpaddd  ymm3, ymm3, ymm7
        // the eight lanes of the four rows into [row 0, row 1, row 2, row 3]
        vphaddd ymm0, ymm0, ymm1
        vphaddd ymm2, ymm2, ymm3
        vphaddd ymm0, ymm0, ymm2
        vextracti128 xmm1, ymm0, 1
        vpaddd  xmm0, xmm0, xmm1
        // the same for the minimums times the activation group sums
        vmovdqu ymm5, yword ptr [r8 + 352]
        vpmaddwd ymm1, ymm5, yword ptr [r9 + 256]
        vpmaddwd ymm2, ymm5, yword ptr [rdx + 256]
        vpmaddwd ymm3, ymm5, yword ptr [r10 + 256]
        vpmaddwd ymm4, ymm5, yword ptr [rax + 256]
        vphaddd ymm1, ymm1, ymm2
        vphaddd ymm3, ymm3, ymm4
        vphaddd ymm1, ymm1, ymm3
        vextracti128 xmm2, ymm1, 1
        vpaddd  xmm1, xmm1, xmm2
        vpand   xmm2, xmm1, oword ptr [r8 + 400]
        vpsubd  xmm0, xmm0, xmm2         // Q6_K: part of the integer sum
        vcvtdq2pd ymm0, xmm0
        vcvtdq2pd ymm1, xmm1
        vmovss  xmm3, dword ptr [r9 + 288]
        vinsertps xmm3, xmm3, dword ptr [rdx + 288], 10H
        vinsertps xmm3, xmm3, dword ptr [r10 + 288], 20H
        vinsertps xmm3, xmm3, dword ptr [rax + 288], 30H
        vcvtps2pd ymm3, xmm3             // dx
        vmovupd xmm4, oword ptr [r8 + 384]      // d, dmin
        vunpckhpd xmm5, xmm4, xmm4
        vbroadcastsd ymm4, xmm4
        vbroadcastsd ymm5, xmm5
        vmulpd  ymm4, ymm4, ymm3
        vmulpd  ymm5, ymm5, ymm3
        vmulpd  ymm0, ymm0, ymm4
        vmulpd  ymm1, ymm1, ymm5
        vaddpd  ymm10, ymm10, ymm0
        vsubpd  ymm10, ymm10, ymm1
        add     r8, 416
        add     r9, 320
        add     rdx, 320
        add     r10, 320
        add     rax, 320
        sub     rcx, 1
        jnz     @block
@done:  mov     rcx, qword ptr [r11 + 24]
        vmovupd yword ptr [rcx], ymm10
        vzeroupper
        {$ifdef ABIWINX64}
        movups  xmm6, oword ptr [r11 + 128]
        movups  xmm7, oword ptr [r11 + 144]
        movups  xmm8, oword ptr [r11 + 160]
        movups  xmm9, oword ptr [r11 + 176]
        movups  xmm10, oword ptr [r11 + 192]
        {$endif ABIWINX64}
end;

procedure Q6KGroupX4Vnni(w: PInferBlockKGroup; x: PInferBlockXGroup; aBlocks: PtrInt;
  aAcc: PDoubleArray; aXStride: PtrInt);
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(w);
  args.A[1] := PtrInt(x);
  args.A[2] := aBlocks;
  args.A[3] := PtrInt(aAcc);
  args.A[4] := aXStride;
  Q6KGroupX4VnniAsm(args);
end;

/// Q4KGroupX4Avx2 body, as Q4KGroupX4VnniAsm without AVX-VNNI: the sums of the
// products stay in int16 (8 of them, at most 15240) until the scales
procedure Q4KGroupX4Avx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        vmovups oword ptr [r11 + 128], xmm6
        vmovups oword ptr [r11 + 144], xmm7
        vmovups oword ptr [r11 + 160], xmm8
        vmovups oword ptr [r11 + 176], xmm9
        vmovups oword ptr [r11 + 192], xmm10
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        // r8 = w, r9 rdx r10 rax = the four rows, rcx = aBlocks
        mov     r8, qword ptr [r11]
        mov     r9, qword ptr [r11 + 8]
        mov     rax, qword ptr [r11 + 32]
        lea     rdx, [r9 + rax]
        lea     r10, [r9 + rax * 2]
        add     rax, r10
        mov     rcx, qword ptr [r11 + 24]
        vmovupd ymm10, yword ptr [rcx]
        mov     rcx, qword ptr [r11 + 16]
        test    rcx, rcx
        jz      @done
@block:
        // groups 0..7: the int16 sums of the products in ymm0..ymm3
        vmovdqu ymm8, yword ptr [r8 + 0]
        vpmaddubsw ymm0, ymm8, yword ptr [r9 + 0]
        vpmaddubsw ymm1, ymm8, yword ptr [rdx + 0]
        vpmaddubsw ymm2, ymm8, yword ptr [r10 + 0]
        vpmaddubsw ymm3, ymm8, yword ptr [rax + 0]
        vmovdqu ymm8, yword ptr [r8 + 32]
        vpmaddubsw ymm9, ymm8, yword ptr [r9 + 32]
        vpaddw  ymm0, ymm0, ymm9
        vpmaddubsw ymm9, ymm8, yword ptr [rdx + 32]
        vpaddw  ymm1, ymm1, ymm9
        vpmaddubsw ymm9, ymm8, yword ptr [r10 + 32]
        vpaddw  ymm2, ymm2, ymm9
        vpmaddubsw ymm9, ymm8, yword ptr [rax + 32]
        vpaddw  ymm3, ymm3, ymm9
        vmovdqu ymm8, yword ptr [r8 + 64]
        vpmaddubsw ymm9, ymm8, yword ptr [r9 + 64]
        vpaddw  ymm0, ymm0, ymm9
        vpmaddubsw ymm9, ymm8, yword ptr [rdx + 64]
        vpaddw  ymm1, ymm1, ymm9
        vpmaddubsw ymm9, ymm8, yword ptr [r10 + 64]
        vpaddw  ymm2, ymm2, ymm9
        vpmaddubsw ymm9, ymm8, yword ptr [rax + 64]
        vpaddw  ymm3, ymm3, ymm9
        vmovdqu ymm8, yword ptr [r8 + 96]
        vpmaddubsw ymm9, ymm8, yword ptr [r9 + 96]
        vpaddw  ymm0, ymm0, ymm9
        vpmaddubsw ymm9, ymm8, yword ptr [rdx + 96]
        vpaddw  ymm1, ymm1, ymm9
        vpmaddubsw ymm9, ymm8, yword ptr [r10 + 96]
        vpaddw  ymm2, ymm2, ymm9
        vpmaddubsw ymm9, ymm8, yword ptr [rax + 96]
        vpaddw  ymm3, ymm3, ymm9
        // groups 8..15: the int16 sums of the products in ymm4..ymm7
        vmovdqu ymm8, yword ptr [r8 + 128]
        vpmaddubsw ymm4, ymm8, yword ptr [r9 + 128]
        vpmaddubsw ymm5, ymm8, yword ptr [rdx + 128]
        vpmaddubsw ymm6, ymm8, yword ptr [r10 + 128]
        vpmaddubsw ymm7, ymm8, yword ptr [rax + 128]
        vmovdqu ymm8, yword ptr [r8 + 160]
        vpmaddubsw ymm9, ymm8, yword ptr [r9 + 160]
        vpaddw  ymm4, ymm4, ymm9
        vpmaddubsw ymm9, ymm8, yword ptr [rdx + 160]
        vpaddw  ymm5, ymm5, ymm9
        vpmaddubsw ymm9, ymm8, yword ptr [r10 + 160]
        vpaddw  ymm6, ymm6, ymm9
        vpmaddubsw ymm9, ymm8, yword ptr [rax + 160]
        vpaddw  ymm7, ymm7, ymm9
        vmovdqu ymm8, yword ptr [r8 + 192]
        vpmaddubsw ymm9, ymm8, yword ptr [r9 + 192]
        vpaddw  ymm4, ymm4, ymm9
        vpmaddubsw ymm9, ymm8, yword ptr [rdx + 192]
        vpaddw  ymm5, ymm5, ymm9
        vpmaddubsw ymm9, ymm8, yword ptr [r10 + 192]
        vpaddw  ymm6, ymm6, ymm9
        vpmaddubsw ymm9, ymm8, yword ptr [rax + 192]
        vpaddw  ymm7, ymm7, ymm9
        vmovdqu ymm8, yword ptr [r8 + 224]
        vpmaddubsw ymm9, ymm8, yword ptr [r9 + 224]
        vpaddw  ymm4, ymm4, ymm9
        vpmaddubsw ymm9, ymm8, yword ptr [rdx + 224]
        vpaddw  ymm5, ymm5, ymm9
        vpmaddubsw ymm9, ymm8, yword ptr [r10 + 224]
        vpaddw  ymm6, ymm6, ymm9
        vpmaddubsw ymm9, ymm8, yword ptr [rax + 224]
        vpaddw  ymm7, ymm7, ymm9
        vmovdqu ymm8, yword ptr [r8 + 288]
        vmovdqu ymm9, yword ptr [r8 + 320]
        vpmaddwd ymm0, ymm0, ymm8
        vpmaddwd ymm4, ymm4, ymm9
        vpaddd  ymm0, ymm0, ymm4
        vpmaddwd ymm1, ymm1, ymm8
        vpmaddwd ymm5, ymm5, ymm9
        vpaddd  ymm1, ymm1, ymm5
        vpmaddwd ymm2, ymm2, ymm8
        vpmaddwd ymm6, ymm6, ymm9
        vpaddd  ymm2, ymm2, ymm6
        vpmaddwd ymm3, ymm3, ymm8
        vpmaddwd ymm7, ymm7, ymm9
        vpaddd  ymm3, ymm3, ymm7
        // the eight lanes of the four rows into [row 0, row 1, row 2, row 3]
        vphaddd ymm0, ymm0, ymm1
        vphaddd ymm2, ymm2, ymm3
        vphaddd ymm0, ymm0, ymm2
        vextracti128 xmm1, ymm0, 1
        vpaddd  xmm0, xmm0, xmm1
        // the same for the minimums times the activation group sums
        vmovdqu ymm5, yword ptr [r8 + 352]
        vpmaddwd ymm1, ymm5, yword ptr [r9 + 256]
        vpmaddwd ymm2, ymm5, yword ptr [rdx + 256]
        vpmaddwd ymm3, ymm5, yword ptr [r10 + 256]
        vpmaddwd ymm4, ymm5, yword ptr [rax + 256]
        vphaddd ymm1, ymm1, ymm2
        vphaddd ymm3, ymm3, ymm4
        vphaddd ymm1, ymm1, ymm3
        vextracti128 xmm2, ymm1, 1
        vpaddd  xmm1, xmm1, xmm2
        vpand   xmm2, xmm1, oword ptr [r8 + 400]
        vpsubd  xmm0, xmm0, xmm2         // Q6_K: part of the integer sum
        vcvtdq2pd ymm0, xmm0
        vcvtdq2pd ymm1, xmm1
        vmovss  xmm3, dword ptr [r9 + 288]
        vinsertps xmm3, xmm3, dword ptr [rdx + 288], 10H
        vinsertps xmm3, xmm3, dword ptr [r10 + 288], 20H
        vinsertps xmm3, xmm3, dword ptr [rax + 288], 30H
        vcvtps2pd ymm3, xmm3             // dx
        vmovupd xmm4, oword ptr [r8 + 384]      // d, dmin
        vunpckhpd xmm5, xmm4, xmm4
        vbroadcastsd ymm4, xmm4
        vbroadcastsd ymm5, xmm5
        vmulpd  ymm4, ymm4, ymm3
        vmulpd  ymm5, ymm5, ymm3
        vmulpd  ymm0, ymm0, ymm4
        vmulpd  ymm1, ymm1, ymm5
        vaddpd  ymm10, ymm10, ymm0
        vsubpd  ymm10, ymm10, ymm1
        add     r8, 416
        add     r9, 320
        add     rdx, 320
        add     r10, 320
        add     rax, 320
        sub     rcx, 1
        jnz     @block
@done:  mov     rcx, qword ptr [r11 + 24]
        vmovupd yword ptr [rcx], ymm10
        vzeroupper
        {$ifdef ABIWINX64}
        movups  xmm6, oword ptr [r11 + 128]
        movups  xmm7, oword ptr [r11 + 144]
        movups  xmm8, oword ptr [r11 + 160]
        movups  xmm9, oword ptr [r11 + 176]
        movups  xmm10, oword ptr [r11 + 192]
        {$endif ABIWINX64}
end;

procedure Q4KGroupX4Avx2(w: PInferBlockKGroup; x: PInferBlockXGroup; aBlocks: PtrInt;
  aAcc: PDoubleArray; aXStride: PtrInt);
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(w);
  args.A[1] := PtrInt(x);
  args.A[2] := aBlocks;
  args.A[3] := PtrInt(aAcc);
  args.A[4] := aXStride;
  Q4KGroupX4Avx2Asm(args);
end;

/// RowSquares4Avx2 body: A = x, aStride, aCols, aSums
// - four rows side by side, each adding up its squares in its own order;
// ymm0..ymm6
procedure RowSquares4Avx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        vmovups oword ptr [r11 + 128], xmm6
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        mov     r8, qword ptr [r11]
        mov     rax, qword ptr [r11 + 8]
        mov     rcx, qword ptr [r11 + 16]
        lea     r9, [r8 + rax]
        lea     r10, [r8 + rax * 2]
        add     rax, r10
        vxorpd  ymm6, ymm6, ymm6
        shr     rcx, 2
        jz      @done
@four:  vmovups xmm0, oword ptr [r8]
        vmovups xmm1, oword ptr [r9]
        vmovups xmm2, oword ptr [r10]
        vmovups xmm3, oword ptr [rax]
        // four columns of four rows
        vunpcklps xmm4, xmm0, xmm1
        vunpckhps xmm0, xmm0, xmm1
        vunpcklps xmm5, xmm2, xmm3
        vunpckhps xmm2, xmm2, xmm3
        vmovlhps xmm1, xmm4, xmm5
        vmovhlps xmm3, xmm5, xmm4
        vcvtps2pd ymm1, xmm1
        vmulpd  ymm1, ymm1, ymm1
        vaddpd  ymm6, ymm6, ymm1
        vcvtps2pd ymm3, xmm3
        vmulpd  ymm3, ymm3, ymm3
        vaddpd  ymm6, ymm6, ymm3
        vmovlhps xmm1, xmm0, xmm2
        vmovhlps xmm3, xmm2, xmm0
        vcvtps2pd ymm1, xmm1
        vmulpd  ymm1, ymm1, ymm1
        vaddpd  ymm6, ymm6, ymm1
        vcvtps2pd ymm3, xmm3
        vmulpd  ymm3, ymm3, ymm3
        vaddpd  ymm6, ymm6, ymm3
        add     r8, 16
        add     r9, 16
        add     r10, 16
        add     rax, 16
        sub     rcx, 1
        jnz     @four
@done:  mov     rcx, qword ptr [r11 + 24]
        vmovupd yword ptr [rcx], ymm6
        vzeroupper
        {$ifdef ABIWINX64}
        movups  xmm6, oword ptr [r11 + 128]
        {$endif ABIWINX64}
end;

procedure RowSquares4Avx2(x: PSingle; aStride, aCols: PtrInt; aSums: PDoubleArray);
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(x);
  args.A[1] := aStride;
  args.A[2] := aCols;
  args.A[3] := PtrInt(aSums);
  RowSquares4Avx2Asm(args);
end;

/// ScaleRowAvx2 body: A = x, aFactor, w, aCount, y; ymm0..ymm3
procedure ScaleRowAvx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        mov     r8, qword ptr [r11]
        mov     rax, qword ptr [r11 + 8]
        mov     rax, qword ptr [rax]
        vmovq   xmm3, rax
        vbroadcastsd ymm3, xmm3
        mov     r9, qword ptr [r11 + 16]
        mov     rcx, qword ptr [r11 + 24]
        mov     rdx, qword ptr [r11 + 32]
        shr     rcx, 3
        jz      @done
@eight: vmovups xmm0, oword ptr [r8]
        vmovups xmm1, oword ptr [r8 + 16]
        vcvtps2pd ymm0, xmm0
        vcvtps2pd ymm1, xmm1
        vmulpd  ymm0, ymm0, ymm3
        vmulpd  ymm1, ymm1, ymm3
        // vcvtpd2ps xmm0, ymm0 - as bytes: the compilers name it differently
        db      0C5H, 0FDH, 5AH, 0C0H
        // vcvtpd2ps xmm1, ymm1
        db      0C5H, 0FDH, 5AH, 0C9H
        vinsertf128 ymm0, ymm0, xmm1, 1
        vmulps  ymm0, ymm0, yword ptr [r9]
        vmovups yword ptr [rdx], ymm0
        add     r8, 32
        add     r9, 32
        add     rdx, 32
        sub     rcx, 1
        jnz     @eight
@done:
        vzeroupper
end;

procedure ScaleRowAvx2(x: PSingle; const aFactor: double; w: PSingle;
  aCount: PtrInt; y: PSingle);
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(x);
  args.A[1] := PtrInt(@aFactor);
  args.A[2] := PtrInt(w);
  args.A[3] := aCount;
  args.A[4] := PtrInt(y);
  ScaleRowAvx2Asm(args);
end;

/// Q8KQuantizeRowAvx2 body: A = x, aBlocks, y; A[3] receives the status
// - per block of 256: m = the first value of the largest magnitude, q = x *
// (-127 / m) to nearest even, d = 1 / (-127 / m), the sums of 16 q each; a
// block too small for -127 / m becomes all zero; one with a NaN or an infinity
// stops the row
// - the magnitudes are compared as integers: the order of finite singles, and
// NaN and infinity above all of them
procedure Q8KQuantizeRowAvx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        vmovups oword ptr [r11 + 128], xmm6
        vmovups oword ptr [r11 + 144], xmm7
        vmovups oword ptr [r11 + 160], xmm8
        vmovups oword ptr [r11 + 176], xmm9
        vmovups oword ptr [r11 + 192], xmm10
        vmovups oword ptr [r11 + 208], xmm11
        vmovups oword ptr [r11 + 224], xmm12
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        // r8 = x, rcx = blocks left, r9 = y
        mov     r8, qword ptr [r11]
        mov     rcx, qword ptr [r11 + 8]
        mov     r9, qword ptr [r11 + 16]
        mov     eax, 7FFFFFFFH
        vmovd   xmm12, eax
        vpbroadcastd ymm12, xmm12        // |x| mask
        mov     eax, 0C2FE0000H
        vmovd   xmm11, eax               // -127.0
        mov     eax, 3F800000H
        vmovd   xmm10, eax               // 1.0
        mov     rax, 0703060205010400H
        vmovq   xmm9, rax
        vpmovzxbd ymm9, xmm9             // undo the lane order of the two packs
        mov     eax, 01010101H
        vmovd   xmm8, eax
        vpbroadcastd ymm8, xmm8          // 1 as bytes
        mov     eax, 00010001H
        vmovd   xmm7, eax
        vpbroadcastd ymm7, xmm7          // 1 as int16
        test    rcx, rcx
        jz      @ok
@block: vpxor   ymm2, ymm2, ymm2
        vpxor   ymm3, ymm3, ymm3
        vpxor   ymm4, ymm4, ymm4
        vpxor   ymm5, ymm5, ymm5
        mov     r10, r8
        mov     edx, 8
@max:   vpand   ymm0, ymm12, yword ptr [r10]
        vpand   ymm1, ymm12, yword ptr [r10 + 32]
        vpmaxsd ymm2, ymm2, ymm0
        vpmaxsd ymm3, ymm3, ymm1
        vpand   ymm0, ymm12, yword ptr [r10 + 64]
        vpand   ymm1, ymm12, yword ptr [r10 + 96]
        vpmaxsd ymm4, ymm4, ymm0
        vpmaxsd ymm5, ymm5, ymm1
        add     r10, 128
        sub     edx, 1
        jnz     @max
        vpmaxsd ymm2, ymm2, ymm3
        vpmaxsd ymm4, ymm4, ymm5
        vpmaxsd ymm2, ymm2, ymm4
        vextracti128 xmm3, ymm2, 1
        vpmaxsd xmm2, xmm2, xmm3
        vpshufd xmm3, xmm2, 4EH
        vpmaxsd xmm2, xmm2, xmm3
        vpshufd xmm3, xmm2, 0B1H
        vpmaxsd xmm2, xmm2, xmm3
        vmovd   eax, xmm2
        cmp     eax, 7F800000H
        jae     @bad
        cmp     eax, 02FE0001H           // below, -127 / m is no single
        jb      @zero
        // the first value of that magnitude: its sign decides the scale
        vpbroadcastd ymm2, xmm2
        mov     r10, r8
@find:  vpand   ymm0, ymm12, yword ptr [r10]
        vpcmpeqd ymm0, ymm0, ymm2
        vmovmskps eax, ymm0
        add     r10, 32
        test    eax, eax
        jz      @find
        bsf     eax, eax
        vmovss  xmm0, dword ptr [r10 + rax * 4 - 32]
        vdivss  xmm6, xmm11, xmm0        // -127 / m
        vdivss  xmm0, xmm10, xmm6
        vmovss  dword ptr [r9], xmm0     // d
        vbroadcastss ymm6, xmm6
        mov     r10, r9
        mov     edx, 8
@conv:  vmulps  ymm0, ymm6, yword ptr [r8]
        vmulps  ymm1, ymm6, yword ptr [r8 + 32]
        vmulps  ymm2, ymm6, yword ptr [r8 + 64]
        vmulps  ymm3, ymm6, yword ptr [r8 + 96]
        // nearest, ties to even, whatever rounding mode MXCSR holds
        vroundps ymm0, ymm0, 8
        vroundps ymm1, ymm1, 8
        vroundps ymm2, ymm2, 8
        vroundps ymm3, ymm3, 8
        vcvttps2dq ymm0, ymm0
        vcvttps2dq ymm1, ymm1
        vcvttps2dq ymm2, ymm2
        vcvttps2dq ymm3, ymm3
        vpackssdw ymm0, ymm0, ymm1
        vpackssdw ymm2, ymm2, ymm3
        vpacksswb ymm0, ymm0, ymm2
        vpermd  ymm0, ymm9, ymm0
        vmovdqu yword ptr [r10 + 4], ymm0
        add     r8, 128
        add     r10, 32
        sub     edx, 1
        jnz     @conv
        // the sums of 16: 8 of them per 128 bytes
        mov     r10, r9
        lea     rax, [r9 + 260]
        mov     edx, 2
@sums:  vpmaddubsw ymm0, ymm8, yword ptr [r10 + 4]
        vpmaddubsw ymm1, ymm8, yword ptr [r10 + 36]
        vpmaddubsw ymm2, ymm8, yword ptr [r10 + 68]
        vpmaddubsw ymm3, ymm8, yword ptr [r10 + 100]
        vphaddw ymm0, ymm0, ymm1
        vphaddw ymm2, ymm2, ymm3
        vphaddw ymm0, ymm0, ymm2
        vpmaddwd ymm0, ymm0, ymm7        // lanes: sums 0 2 4 6, sums 1 3 5 7
        vextracti128 xmm1, ymm0, 1
        vpunpckldq xmm2, xmm0, xmm1
        vpunpckhdq xmm3, xmm0, xmm1
        vpackssdw xmm2, xmm2, xmm3
        vmovdqu oword ptr [rax], xmm2
        add     r10, 128
        add     rax, 16
        sub     edx, 1
        jnz     @sums
@next:  add     r9, 292
        sub     rcx, 1
        jnz     @block
@ok:    xor     eax, eax
        jmp     @ret
@zero:  vpxor   ymm0, ymm0, ymm0
        mov     r10, r9
        mov     edx, 9
@clear: vmovdqu yword ptr [r10], ymm0
        add     r10, 32
        sub     edx, 1
        jnz     @clear
        vmovd   dword ptr [r10], xmm0    // 9 * 32 + 4 = 292
        add     r8, 1024
        jmp     @next
@bad:   mov     rax, qword ptr [r11 + 8]
        sub     rax, rcx
        add     rax, 1
@ret:   mov     qword ptr [r11 + 24], rax
        vzeroupper
        {$ifdef ABIWINX64}
        movups  xmm6, oword ptr [r11 + 128]
        movups  xmm7, oword ptr [r11 + 144]
        movups  xmm8, oword ptr [r11 + 160]
        movups  xmm9, oword ptr [r11 + 176]
        movups  xmm10, oword ptr [r11 + 192]
        movups  xmm11, oword ptr [r11 + 208]
        movups  xmm12, oword ptr [r11 + 224]
        {$endif ABIWINX64}
end;

function Q8KQuantizeRowAvx2(x: PSingle; aBlocks: PtrInt;
  y: PInferBlockQ8_K): PtrInt;
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(x);
  args.A[1] := aBlocks;
  args.A[2] := PtrInt(y);
  Q8KQuantizeRowAvx2Asm(args);
  result := args.A[3];
end;

/// Q4KSumsAvx2 body: A = w, x, aBlocks, aOut
// - per block: isum = sum over the 8 sub-blocks of scale * (nibbles . x), msum =
// sum of min * (the two activation block sums of the sub-block), both exact
// int32 (u8 x s8 pairs, then int16 pairs times the scale); the 6-bit scales
// and mins are unpacked with ggml's masks into the X area of aArgs
// - ymm0..ymm5 only
procedure Q4KSumsAvx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        mov     r8, qword ptr [r11]
        mov     r9, qword ptr [r11 + 8]
        mov     rcx, qword ptr [r11 + 16]
        mov     r10, qword ptr [r11 + 24]
        mov     eax, 0F0F0F0FH
        vmovd   xmm4, eax
        vpbroadcastd ymm4, xmm4          // the low nibble mask
        test    rcx, rcx
        jz      @done
@block: mov     eax, dword ptr [r8 + 4]
        and     eax, 3F3F3F3FH
        mov     dword ptr [r11 + 128], eax      // scales 0..3
        mov     eax, dword ptr [r8 + 4]
        shr     eax, 6
        and     eax, 03030303H
        shl     eax, 4
        mov     edx, dword ptr [r8 + 12]
        and     edx, 0F0F0F0FH
        or      eax, edx
        mov     dword ptr [r11 + 132], eax      // scales 4..7
        mov     eax, dword ptr [r8 + 8]
        and     eax, 3F3F3F3FH
        mov     dword ptr [r11 + 136], eax      // mins 0..3
        mov     eax, dword ptr [r8 + 8]
        shr     eax, 6
        and     eax, 03030303H
        shl     eax, 4
        mov     edx, dword ptr [r8 + 12]
        shr     edx, 4
        and     edx, 0F0F0F0FH
        or      eax, edx
        mov     dword ptr [r11 + 140], eax      // mins 4..7
        vpxor   ymm5, ymm5, ymm5
        vmovdqu ymm0, yword ptr [r8 + 16]
        vpand   ymm1, ymm0, ymm4
        vpsrlw  ymm2, ymm0, 4
        vpand   ymm2, ymm2, ymm4
        vpmaddubsw ymm1, ymm1, yword ptr [r9 + 4]
        vpmaddubsw ymm2, ymm2, yword ptr [r9 + 36]
        movzx   eax, byte ptr [r11 + 128]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm3, eax
        vpbroadcastd ymm3, xmm3
        vpmaddwd ymm1, ymm1, ymm3
        vpaddd  ymm5, ymm5, ymm1
        movzx   eax, byte ptr [r11 + 129]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm3, eax
        vpbroadcastd ymm3, xmm3
        vpmaddwd ymm2, ymm2, ymm3
        vpaddd  ymm5, ymm5, ymm2
        vmovdqu ymm0, yword ptr [r8 + 48]
        vpand   ymm1, ymm0, ymm4
        vpsrlw  ymm2, ymm0, 4
        vpand   ymm2, ymm2, ymm4
        vpmaddubsw ymm1, ymm1, yword ptr [r9 + 68]
        vpmaddubsw ymm2, ymm2, yword ptr [r9 + 100]
        movzx   eax, byte ptr [r11 + 130]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm3, eax
        vpbroadcastd ymm3, xmm3
        vpmaddwd ymm1, ymm1, ymm3
        vpaddd  ymm5, ymm5, ymm1
        movzx   eax, byte ptr [r11 + 131]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm3, eax
        vpbroadcastd ymm3, xmm3
        vpmaddwd ymm2, ymm2, ymm3
        vpaddd  ymm5, ymm5, ymm2
        vmovdqu ymm0, yword ptr [r8 + 80]
        vpand   ymm1, ymm0, ymm4
        vpsrlw  ymm2, ymm0, 4
        vpand   ymm2, ymm2, ymm4
        vpmaddubsw ymm1, ymm1, yword ptr [r9 + 132]
        vpmaddubsw ymm2, ymm2, yword ptr [r9 + 164]
        movzx   eax, byte ptr [r11 + 132]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm3, eax
        vpbroadcastd ymm3, xmm3
        vpmaddwd ymm1, ymm1, ymm3
        vpaddd  ymm5, ymm5, ymm1
        movzx   eax, byte ptr [r11 + 133]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm3, eax
        vpbroadcastd ymm3, xmm3
        vpmaddwd ymm2, ymm2, ymm3
        vpaddd  ymm5, ymm5, ymm2
        vmovdqu ymm0, yword ptr [r8 + 112]
        vpand   ymm1, ymm0, ymm4
        vpsrlw  ymm2, ymm0, 4
        vpand   ymm2, ymm2, ymm4
        vpmaddubsw ymm1, ymm1, yword ptr [r9 + 196]
        vpmaddubsw ymm2, ymm2, yword ptr [r9 + 228]
        movzx   eax, byte ptr [r11 + 134]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm3, eax
        vpbroadcastd ymm3, xmm3
        vpmaddwd ymm1, ymm1, ymm3
        vpaddd  ymm5, ymm5, ymm1
        movzx   eax, byte ptr [r11 + 135]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm3, eax
        vpbroadcastd ymm3, xmm3
        vpmaddwd ymm2, ymm2, ymm3
        vpaddd  ymm5, ymm5, ymm2
        vextracti128 xmm1, ymm5, 1
        vpaddd  xmm5, xmm5, xmm1
        vphaddd xmm5, xmm5, xmm5
        vphaddd xmm5, xmm5, xmm5
        vmovd   dword ptr [r10], xmm5
        // two loads as the two stores above: one of 8 bytes over both waits
        // until they have left the store buffer (8.4 instead of 5.5 ns per
        // block on a P core of an i9-14900K)
        vmovd   xmm1, dword ptr [r11 + 136]
        vpinsrd xmm1, xmm1, dword ptr [r11 + 140], 1
        vpmovzxbw xmm1, xmm1                    // the mins as int16
        vpunpcklwd xmm2, xmm1, xmm1
        vpunpckhwd xmm1, xmm1, xmm1
        vinserti128 ymm2, ymm2, xmm1, 1         // m0 m0 m1 m1 .. m7 m7
        vpmaddwd ymm2, ymm2, yword ptr [r9 + 260]
        vextracti128 xmm1, ymm2, 1
        vpaddd  xmm2, xmm2, xmm1
        vphaddd xmm2, xmm2, xmm2
        vphaddd xmm2, xmm2, xmm2
        vmovd   dword ptr [r10 + 4], xmm2
        add     r10, 8
        add     r8, 144
        add     r9, 292
        sub     rcx, 1
        jnz     @block
@done:  vzeroupper
end;

/// Q6KSumsAvx2 body: A = w, x, aBlocks, aOut
// - per block: isum = sum over the 16 groups of scale * (q - 32) . x, exact
// int32: the unsigned 6-bit q (u8) times x (s8) in pairs, int16 pairs times
// the group scale, minus 32 times the scales . activation block sums; then 0
// - unrolled, every offset constant; ymm0..ymm5 only
procedure Q6KSumsAvx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        mov     r8, qword ptr [r11]
        mov     r9, qword ptr [r11 + 8]
        mov     rcx, qword ptr [r11 + 16]
        mov     r10, qword ptr [r11 + 24]
        mov     eax, 03030303H
        vmovd   xmm3, eax
        vpbroadcastd ymm3, xmm3          // the 2-bit mask
        mov     eax, 0F0F0F0FH
        vmovd   xmm4, eax
        vpbroadcastd ymm4, xmm4          // the low nibble mask
        test    rcx, rcx
        jz      @done
@block: vpxor   ymm5, ymm5, ymm5
        // positions 0..31
        vpand   ymm2, ymm4, yword ptr [r8 + 0]
        vpand   ymm0, ymm3, yword ptr [r8 + 128]
        vpsllw  ymm0, ymm0, 4
        vpor    ymm2, ymm2, ymm0
        vpmaddubsw ymm2, ymm2, yword ptr [r9 + 4]
        movsx   eax, byte ptr [r8 + 192]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm1, eax
        vpbroadcastd ymm1, xmm1
        movsx   eax, byte ptr [r8 + 193]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm0, eax
        vpbroadcastd ymm0, xmm0
        vinserti128 ymm1, ymm1, xmm0, 1
        vpmaddwd ymm2, ymm2, ymm1
        vpaddd  ymm5, ymm5, ymm2
        // positions 32..63
        vpand   ymm2, ymm4, yword ptr [r8 + 32]
        vmovdqu ymm0, yword ptr [r8 + 128]
        vpsrlw  ymm0, ymm0, 2
        vpand   ymm0, ymm0, ymm3
        vpsllw  ymm0, ymm0, 4
        vpor    ymm2, ymm2, ymm0
        vpmaddubsw ymm2, ymm2, yword ptr [r9 + 36]
        movsx   eax, byte ptr [r8 + 194]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm1, eax
        vpbroadcastd ymm1, xmm1
        movsx   eax, byte ptr [r8 + 195]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm0, eax
        vpbroadcastd ymm0, xmm0
        vinserti128 ymm1, ymm1, xmm0, 1
        vpmaddwd ymm2, ymm2, ymm1
        vpaddd  ymm5, ymm5, ymm2
        // positions 64..95
        vmovdqu ymm2, yword ptr [r8 + 0]
        vpsrlw  ymm2, ymm2, 4
        vpand   ymm2, ymm2, ymm4
        vmovdqu ymm0, yword ptr [r8 + 128]
        vpsrlw  ymm0, ymm0, 4
        vpand   ymm0, ymm0, ymm3
        vpsllw  ymm0, ymm0, 4
        vpor    ymm2, ymm2, ymm0
        vpmaddubsw ymm2, ymm2, yword ptr [r9 + 68]
        movsx   eax, byte ptr [r8 + 196]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm1, eax
        vpbroadcastd ymm1, xmm1
        movsx   eax, byte ptr [r8 + 197]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm0, eax
        vpbroadcastd ymm0, xmm0
        vinserti128 ymm1, ymm1, xmm0, 1
        vpmaddwd ymm2, ymm2, ymm1
        vpaddd  ymm5, ymm5, ymm2
        // positions 96..127
        vmovdqu ymm2, yword ptr [r8 + 32]
        vpsrlw  ymm2, ymm2, 4
        vpand   ymm2, ymm2, ymm4
        vmovdqu ymm0, yword ptr [r8 + 128]
        vpsrlw  ymm0, ymm0, 6
        vpand   ymm0, ymm0, ymm3
        vpsllw  ymm0, ymm0, 4
        vpor    ymm2, ymm2, ymm0
        vpmaddubsw ymm2, ymm2, yword ptr [r9 + 100]
        movsx   eax, byte ptr [r8 + 198]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm1, eax
        vpbroadcastd ymm1, xmm1
        movsx   eax, byte ptr [r8 + 199]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm0, eax
        vpbroadcastd ymm0, xmm0
        vinserti128 ymm1, ymm1, xmm0, 1
        vpmaddwd ymm2, ymm2, ymm1
        vpaddd  ymm5, ymm5, ymm2
        // positions 128..159
        vpand   ymm2, ymm4, yword ptr [r8 + 64]
        vpand   ymm0, ymm3, yword ptr [r8 + 160]
        vpsllw  ymm0, ymm0, 4
        vpor    ymm2, ymm2, ymm0
        vpmaddubsw ymm2, ymm2, yword ptr [r9 + 132]
        movsx   eax, byte ptr [r8 + 200]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm1, eax
        vpbroadcastd ymm1, xmm1
        movsx   eax, byte ptr [r8 + 201]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm0, eax
        vpbroadcastd ymm0, xmm0
        vinserti128 ymm1, ymm1, xmm0, 1
        vpmaddwd ymm2, ymm2, ymm1
        vpaddd  ymm5, ymm5, ymm2
        // positions 160..191
        vpand   ymm2, ymm4, yword ptr [r8 + 96]
        vmovdqu ymm0, yword ptr [r8 + 160]
        vpsrlw  ymm0, ymm0, 2
        vpand   ymm0, ymm0, ymm3
        vpsllw  ymm0, ymm0, 4
        vpor    ymm2, ymm2, ymm0
        vpmaddubsw ymm2, ymm2, yword ptr [r9 + 164]
        movsx   eax, byte ptr [r8 + 202]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm1, eax
        vpbroadcastd ymm1, xmm1
        movsx   eax, byte ptr [r8 + 203]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm0, eax
        vpbroadcastd ymm0, xmm0
        vinserti128 ymm1, ymm1, xmm0, 1
        vpmaddwd ymm2, ymm2, ymm1
        vpaddd  ymm5, ymm5, ymm2
        // positions 192..223
        vmovdqu ymm2, yword ptr [r8 + 64]
        vpsrlw  ymm2, ymm2, 4
        vpand   ymm2, ymm2, ymm4
        vmovdqu ymm0, yword ptr [r8 + 160]
        vpsrlw  ymm0, ymm0, 4
        vpand   ymm0, ymm0, ymm3
        vpsllw  ymm0, ymm0, 4
        vpor    ymm2, ymm2, ymm0
        vpmaddubsw ymm2, ymm2, yword ptr [r9 + 196]
        movsx   eax, byte ptr [r8 + 204]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm1, eax
        vpbroadcastd ymm1, xmm1
        movsx   eax, byte ptr [r8 + 205]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm0, eax
        vpbroadcastd ymm0, xmm0
        vinserti128 ymm1, ymm1, xmm0, 1
        vpmaddwd ymm2, ymm2, ymm1
        vpaddd  ymm5, ymm5, ymm2
        // positions 224..255
        vmovdqu ymm2, yword ptr [r8 + 96]
        vpsrlw  ymm2, ymm2, 4
        vpand   ymm2, ymm2, ymm4
        vmovdqu ymm0, yword ptr [r8 + 160]
        vpsrlw  ymm0, ymm0, 6
        vpand   ymm0, ymm0, ymm3
        vpsllw  ymm0, ymm0, 4
        vpor    ymm2, ymm2, ymm0
        vpmaddubsw ymm2, ymm2, yword ptr [r9 + 228]
        movsx   eax, byte ptr [r8 + 206]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm1, eax
        vpbroadcastd ymm1, xmm1
        movsx   eax, byte ptr [r8 + 207]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm0, eax
        vpbroadcastd ymm0, xmm0
        vinserti128 ymm1, ymm1, xmm0, 1
        vpmaddwd ymm2, ymm2, ymm1
        vpaddd  ymm5, ymm5, ymm2
        // minus 32 * sum of scale * activation block sum
        vpmovsxbw ymm1, oword ptr [r8 + 192]
        vpmaddwd ymm1, ymm1, yword ptr [r9 + 260]
        vpslld  ymm1, ymm1, 5
        vpsubd  ymm5, ymm5, ymm1
        vextracti128 xmm1, ymm5, 1
        vpaddd  xmm5, xmm5, xmm1
        vphaddd xmm5, xmm5, xmm5
        vphaddd xmm5, xmm5, xmm5
        vmovd   dword ptr [r10], xmm5
        mov     dword ptr [r10 + 4], 0
        add     r10, 8
        add     r8, 210
        add     r9, 292
        sub     rcx, 1
        jnz     @block
@done:  vzeroupper
end;

procedure Q4KSumsAvx2(w, x: pointer; aBlocks: PtrInt; aSums: PIntegerArray);
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(w);
  args.A[1] := PtrInt(x);
  args.A[2] := aBlocks;
  args.A[3] := PtrInt(aSums);
  Q4KSumsAvx2Asm(args);
end;

procedure Q6KSumsAvx2(w, x: pointer; aBlocks: PtrInt; aSums: PIntegerArray);
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(w);
  args.A[1] := PtrInt(x);
  args.A[2] := aBlocks;
  args.A[3] := PtrInt(aSums);
  Q6KSumsAvx2Asm(args);
end;

/// Q4KSums2Avx2 body: A = w, x, aBlocks, aOut, aXStride
// - Q4KSumsAvx2Asm for the two activation rows x and x + aXStride: the
// nibbles and each sub-block scale broadcast once, multiplied against both;
// out per block isumA, msumA, isumB, msumB (exact int32)
// - the scales and mins unpacked into A[5] and A[6] (the X area keeps
// xmm6 and xmm7 on Win64); the out pointer advances in A[3]
// - ymm0..ymm7
procedure Q4KSums2Avx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        vmovups oword ptr [r11 + 128], xmm6
        vmovups oword ptr [r11 + 144], xmm7
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        mov     r8, qword ptr [r11]
        mov     r9, qword ptr [r11 + 8]
        mov     rcx, qword ptr [r11 + 16]
        mov     eax, 0F0F0F0FH
        vmovd   xmm4, eax
        vpbroadcastd ymm4, xmm4          // the low nibble mask
        test    rcx, rcx
        jz      @done
@block: mov     eax, dword ptr [r8 + 4]
        and     eax, 3F3F3F3FH
        mov     dword ptr [r11 + 40], eax       // scales 0..3
        mov     eax, dword ptr [r8 + 4]
        shr     eax, 6
        and     eax, 03030303H
        shl     eax, 4
        mov     edx, dword ptr [r8 + 12]
        and     edx, 0F0F0F0FH
        or      eax, edx
        mov     dword ptr [r11 + 44], eax       // scales 4..7
        mov     eax, dword ptr [r8 + 8]
        and     eax, 3F3F3F3FH
        mov     dword ptr [r11 + 48], eax       // mins 0..3
        mov     eax, dword ptr [r8 + 8]
        shr     eax, 6
        and     eax, 03030303H
        shl     eax, 4
        mov     edx, dword ptr [r8 + 12]
        shr     edx, 4
        and     edx, 0F0F0F0FH
        or      eax, edx
        mov     dword ptr [r11 + 52], eax       // mins 4..7
        mov     rdx, r9
        add     rdx, qword ptr [r11 + 32]       // row B
        vpxor   ymm5, ymm5, ymm5
        vpxor   ymm6, ymm6, ymm6
        vmovdqu ymm0, yword ptr [r8 + 16]
        vpand   ymm1, ymm0, ymm4
        vpsrlw  ymm2, ymm0, 4
        vpand   ymm2, ymm2, ymm4
        movzx   eax, byte ptr [r11 + 40]
        imul    eax, eax, 00010001H
        vmovd   xmm3, eax
        vpbroadcastd ymm3, xmm3
        vpmaddubsw ymm0, ymm1, yword ptr [r9 + 4]
        vpmaddwd ymm0, ymm0, ymm3
        vpaddd  ymm5, ymm5, ymm0
        vpmaddubsw ymm7, ymm1, yword ptr [rdx + 4]
        vpmaddwd ymm7, ymm7, ymm3
        vpaddd  ymm6, ymm6, ymm7
        movzx   eax, byte ptr [r11 + 41]
        imul    eax, eax, 00010001H
        vmovd   xmm3, eax
        vpbroadcastd ymm3, xmm3
        vpmaddubsw ymm0, ymm2, yword ptr [r9 + 36]
        vpmaddwd ymm0, ymm0, ymm3
        vpaddd  ymm5, ymm5, ymm0
        vpmaddubsw ymm7, ymm2, yword ptr [rdx + 36]
        vpmaddwd ymm7, ymm7, ymm3
        vpaddd  ymm6, ymm6, ymm7
        vmovdqu ymm0, yword ptr [r8 + 48]
        vpand   ymm1, ymm0, ymm4
        vpsrlw  ymm2, ymm0, 4
        vpand   ymm2, ymm2, ymm4
        movzx   eax, byte ptr [r11 + 42]
        imul    eax, eax, 00010001H
        vmovd   xmm3, eax
        vpbroadcastd ymm3, xmm3
        vpmaddubsw ymm0, ymm1, yword ptr [r9 + 68]
        vpmaddwd ymm0, ymm0, ymm3
        vpaddd  ymm5, ymm5, ymm0
        vpmaddubsw ymm7, ymm1, yword ptr [rdx + 68]
        vpmaddwd ymm7, ymm7, ymm3
        vpaddd  ymm6, ymm6, ymm7
        movzx   eax, byte ptr [r11 + 43]
        imul    eax, eax, 00010001H
        vmovd   xmm3, eax
        vpbroadcastd ymm3, xmm3
        vpmaddubsw ymm0, ymm2, yword ptr [r9 + 100]
        vpmaddwd ymm0, ymm0, ymm3
        vpaddd  ymm5, ymm5, ymm0
        vpmaddubsw ymm7, ymm2, yword ptr [rdx + 100]
        vpmaddwd ymm7, ymm7, ymm3
        vpaddd  ymm6, ymm6, ymm7
        vmovdqu ymm0, yword ptr [r8 + 80]
        vpand   ymm1, ymm0, ymm4
        vpsrlw  ymm2, ymm0, 4
        vpand   ymm2, ymm2, ymm4
        movzx   eax, byte ptr [r11 + 44]
        imul    eax, eax, 00010001H
        vmovd   xmm3, eax
        vpbroadcastd ymm3, xmm3
        vpmaddubsw ymm0, ymm1, yword ptr [r9 + 132]
        vpmaddwd ymm0, ymm0, ymm3
        vpaddd  ymm5, ymm5, ymm0
        vpmaddubsw ymm7, ymm1, yword ptr [rdx + 132]
        vpmaddwd ymm7, ymm7, ymm3
        vpaddd  ymm6, ymm6, ymm7
        movzx   eax, byte ptr [r11 + 45]
        imul    eax, eax, 00010001H
        vmovd   xmm3, eax
        vpbroadcastd ymm3, xmm3
        vpmaddubsw ymm0, ymm2, yword ptr [r9 + 164]
        vpmaddwd ymm0, ymm0, ymm3
        vpaddd  ymm5, ymm5, ymm0
        vpmaddubsw ymm7, ymm2, yword ptr [rdx + 164]
        vpmaddwd ymm7, ymm7, ymm3
        vpaddd  ymm6, ymm6, ymm7
        vmovdqu ymm0, yword ptr [r8 + 112]
        vpand   ymm1, ymm0, ymm4
        vpsrlw  ymm2, ymm0, 4
        vpand   ymm2, ymm2, ymm4
        movzx   eax, byte ptr [r11 + 46]
        imul    eax, eax, 00010001H
        vmovd   xmm3, eax
        vpbroadcastd ymm3, xmm3
        vpmaddubsw ymm0, ymm1, yword ptr [r9 + 196]
        vpmaddwd ymm0, ymm0, ymm3
        vpaddd  ymm5, ymm5, ymm0
        vpmaddubsw ymm7, ymm1, yword ptr [rdx + 196]
        vpmaddwd ymm7, ymm7, ymm3
        vpaddd  ymm6, ymm6, ymm7
        movzx   eax, byte ptr [r11 + 47]
        imul    eax, eax, 00010001H
        vmovd   xmm3, eax
        vpbroadcastd ymm3, xmm3
        vpmaddubsw ymm0, ymm2, yword ptr [r9 + 228]
        vpmaddwd ymm0, ymm0, ymm3
        vpaddd  ymm5, ymm5, ymm0
        vpmaddubsw ymm7, ymm2, yword ptr [rdx + 228]
        vpmaddwd ymm7, ymm7, ymm3
        vpaddd  ymm6, ymm6, ymm7
        // two loads as the two stores above (see Q4KSumsAvx2Asm)
        vmovd   xmm1, dword ptr [r11 + 48]
        vpinsrd xmm1, xmm1, dword ptr [r11 + 52], 1
        vpmovzxbw xmm1, xmm1                    // the mins as int16
        vpunpcklwd xmm2, xmm1, xmm1
        vpunpckhwd xmm1, xmm1, xmm1
        vinserti128 ymm2, ymm2, xmm1, 1         // m0 m0 m1 m1 .. m7 m7
        vpmaddwd ymm0, ymm2, yword ptr [r9 + 260]
        vpmaddwd ymm1, ymm2, yword ptr [rdx + 260]
        // per 128-bit lane: [isumA, msumA, isumB, msumB] partial, then both lanes
        vphaddd ymm5, ymm5, ymm0
        vphaddd ymm6, ymm6, ymm1
        vphaddd ymm5, ymm5, ymm6
        vextracti128 xmm0, ymm5, 1
        vpaddd  xmm5, xmm5, xmm0
        mov     rax, qword ptr [r11 + 24]
        vmovdqu oword ptr [rax], xmm5
        add     rax, 16
        mov     qword ptr [r11 + 24], rax
        add     r8, 144
        add     r9, 292
        sub     rcx, 1
        jnz     @block
@done:  {$ifdef ABIWINX64}
        vmovups xmm6, oword ptr [r11 + 128]
        vmovups xmm7, oword ptr [r11 + 144]
        {$endif ABIWINX64}
        vzeroupper
end;

/// Q6KSums2Avx2 body: A = w, x, aBlocks, aOut, aXStride
// - Q6KSumsAvx2Asm for the two activation rows x and x + aXStride: the
// 6-bit values and the group scales built once, multiplied against both;
// out per block isumA, 0, isumB, 0 (exact int32)
// - the X area keeps xmm6 and xmm7 on Win64; the out pointer advances in
// A[3]; ymm0..ymm7
procedure Q6KSums2Avx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        vmovups oword ptr [r11 + 128], xmm6
        vmovups oword ptr [r11 + 144], xmm7
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        mov     r8, qword ptr [r11]
        mov     r9, qword ptr [r11 + 8]
        mov     rcx, qword ptr [r11 + 16]
        mov     eax, 03030303H
        vmovd   xmm3, eax
        vpbroadcastd ymm3, xmm3          // the 2-bit mask
        mov     eax, 0F0F0F0FH
        vmovd   xmm4, eax
        vpbroadcastd ymm4, xmm4          // the low nibble mask
        test    rcx, rcx
        jz      @done
@block: mov     rdx, r9
        add     rdx, qword ptr [r11 + 32]       // row B
        vpxor   ymm5, ymm5, ymm5
        vpxor   ymm6, ymm6, ymm6
        // positions 0..31
        vpand   ymm2, ymm4, yword ptr [r8 + 0]
        vpand   ymm0, ymm3, yword ptr [r8 + 128]
        vpsllw  ymm0, ymm0, 4
        vpor    ymm2, ymm2, ymm0
        movsx   eax, byte ptr [r8 + 192]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm1, eax
        vpbroadcastd ymm1, xmm1
        movsx   eax, byte ptr [r8 + 193]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm0, eax
        vpbroadcastd ymm0, xmm0
        vinserti128 ymm1, ymm1, xmm0, 1
        vpmaddubsw ymm0, ymm2, yword ptr [r9 + 4]
        vpmaddwd ymm0, ymm0, ymm1
        vpaddd  ymm5, ymm5, ymm0
        vpmaddubsw ymm7, ymm2, yword ptr [rdx + 4]
        vpmaddwd ymm7, ymm7, ymm1
        vpaddd  ymm6, ymm6, ymm7
        // positions 32..63
        vpand   ymm2, ymm4, yword ptr [r8 + 32]
        vmovdqu ymm0, yword ptr [r8 + 128]
        vpsrlw  ymm0, ymm0, 2
        vpand   ymm0, ymm0, ymm3
        vpsllw  ymm0, ymm0, 4
        vpor    ymm2, ymm2, ymm0
        movsx   eax, byte ptr [r8 + 194]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm1, eax
        vpbroadcastd ymm1, xmm1
        movsx   eax, byte ptr [r8 + 195]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm0, eax
        vpbroadcastd ymm0, xmm0
        vinserti128 ymm1, ymm1, xmm0, 1
        vpmaddubsw ymm0, ymm2, yword ptr [r9 + 36]
        vpmaddwd ymm0, ymm0, ymm1
        vpaddd  ymm5, ymm5, ymm0
        vpmaddubsw ymm7, ymm2, yword ptr [rdx + 36]
        vpmaddwd ymm7, ymm7, ymm1
        vpaddd  ymm6, ymm6, ymm7
        // positions 64..95
        vmovdqu ymm2, yword ptr [r8 + 0]
        vpsrlw  ymm2, ymm2, 4
        vpand   ymm2, ymm2, ymm4
        vmovdqu ymm0, yword ptr [r8 + 128]
        vpsrlw  ymm0, ymm0, 4
        vpand   ymm0, ymm0, ymm3
        vpsllw  ymm0, ymm0, 4
        vpor    ymm2, ymm2, ymm0
        movsx   eax, byte ptr [r8 + 196]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm1, eax
        vpbroadcastd ymm1, xmm1
        movsx   eax, byte ptr [r8 + 197]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm0, eax
        vpbroadcastd ymm0, xmm0
        vinserti128 ymm1, ymm1, xmm0, 1
        vpmaddubsw ymm0, ymm2, yword ptr [r9 + 68]
        vpmaddwd ymm0, ymm0, ymm1
        vpaddd  ymm5, ymm5, ymm0
        vpmaddubsw ymm7, ymm2, yword ptr [rdx + 68]
        vpmaddwd ymm7, ymm7, ymm1
        vpaddd  ymm6, ymm6, ymm7
        // positions 96..127
        vmovdqu ymm2, yword ptr [r8 + 32]
        vpsrlw  ymm2, ymm2, 4
        vpand   ymm2, ymm2, ymm4
        vmovdqu ymm0, yword ptr [r8 + 128]
        vpsrlw  ymm0, ymm0, 6
        vpand   ymm0, ymm0, ymm3
        vpsllw  ymm0, ymm0, 4
        vpor    ymm2, ymm2, ymm0
        movsx   eax, byte ptr [r8 + 198]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm1, eax
        vpbroadcastd ymm1, xmm1
        movsx   eax, byte ptr [r8 + 199]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm0, eax
        vpbroadcastd ymm0, xmm0
        vinserti128 ymm1, ymm1, xmm0, 1
        vpmaddubsw ymm0, ymm2, yword ptr [r9 + 100]
        vpmaddwd ymm0, ymm0, ymm1
        vpaddd  ymm5, ymm5, ymm0
        vpmaddubsw ymm7, ymm2, yword ptr [rdx + 100]
        vpmaddwd ymm7, ymm7, ymm1
        vpaddd  ymm6, ymm6, ymm7
        // positions 128..159
        vpand   ymm2, ymm4, yword ptr [r8 + 64]
        vpand   ymm0, ymm3, yword ptr [r8 + 160]
        vpsllw  ymm0, ymm0, 4
        vpor    ymm2, ymm2, ymm0
        movsx   eax, byte ptr [r8 + 200]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm1, eax
        vpbroadcastd ymm1, xmm1
        movsx   eax, byte ptr [r8 + 201]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm0, eax
        vpbroadcastd ymm0, xmm0
        vinserti128 ymm1, ymm1, xmm0, 1
        vpmaddubsw ymm0, ymm2, yword ptr [r9 + 132]
        vpmaddwd ymm0, ymm0, ymm1
        vpaddd  ymm5, ymm5, ymm0
        vpmaddubsw ymm7, ymm2, yword ptr [rdx + 132]
        vpmaddwd ymm7, ymm7, ymm1
        vpaddd  ymm6, ymm6, ymm7
        // positions 160..191
        vpand   ymm2, ymm4, yword ptr [r8 + 96]
        vmovdqu ymm0, yword ptr [r8 + 160]
        vpsrlw  ymm0, ymm0, 2
        vpand   ymm0, ymm0, ymm3
        vpsllw  ymm0, ymm0, 4
        vpor    ymm2, ymm2, ymm0
        movsx   eax, byte ptr [r8 + 202]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm1, eax
        vpbroadcastd ymm1, xmm1
        movsx   eax, byte ptr [r8 + 203]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm0, eax
        vpbroadcastd ymm0, xmm0
        vinserti128 ymm1, ymm1, xmm0, 1
        vpmaddubsw ymm0, ymm2, yword ptr [r9 + 164]
        vpmaddwd ymm0, ymm0, ymm1
        vpaddd  ymm5, ymm5, ymm0
        vpmaddubsw ymm7, ymm2, yword ptr [rdx + 164]
        vpmaddwd ymm7, ymm7, ymm1
        vpaddd  ymm6, ymm6, ymm7
        // positions 192..223
        vmovdqu ymm2, yword ptr [r8 + 64]
        vpsrlw  ymm2, ymm2, 4
        vpand   ymm2, ymm2, ymm4
        vmovdqu ymm0, yword ptr [r8 + 160]
        vpsrlw  ymm0, ymm0, 4
        vpand   ymm0, ymm0, ymm3
        vpsllw  ymm0, ymm0, 4
        vpor    ymm2, ymm2, ymm0
        movsx   eax, byte ptr [r8 + 204]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm1, eax
        vpbroadcastd ymm1, xmm1
        movsx   eax, byte ptr [r8 + 205]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm0, eax
        vpbroadcastd ymm0, xmm0
        vinserti128 ymm1, ymm1, xmm0, 1
        vpmaddubsw ymm0, ymm2, yword ptr [r9 + 196]
        vpmaddwd ymm0, ymm0, ymm1
        vpaddd  ymm5, ymm5, ymm0
        vpmaddubsw ymm7, ymm2, yword ptr [rdx + 196]
        vpmaddwd ymm7, ymm7, ymm1
        vpaddd  ymm6, ymm6, ymm7
        // positions 224..255
        vmovdqu ymm2, yword ptr [r8 + 96]
        vpsrlw  ymm2, ymm2, 4
        vpand   ymm2, ymm2, ymm4
        vmovdqu ymm0, yword ptr [r8 + 160]
        vpsrlw  ymm0, ymm0, 6
        vpand   ymm0, ymm0, ymm3
        vpsllw  ymm0, ymm0, 4
        vpor    ymm2, ymm2, ymm0
        movsx   eax, byte ptr [r8 + 206]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm1, eax
        vpbroadcastd ymm1, xmm1
        movsx   eax, byte ptr [r8 + 207]
        and     eax, 0FFFFH
        imul    eax, eax, 00010001H
        vmovd   xmm0, eax
        vpbroadcastd ymm0, xmm0
        vinserti128 ymm1, ymm1, xmm0, 1
        vpmaddubsw ymm0, ymm2, yword ptr [r9 + 228]
        vpmaddwd ymm0, ymm0, ymm1
        vpaddd  ymm5, ymm5, ymm0
        vpmaddubsw ymm7, ymm2, yword ptr [rdx + 228]
        vpmaddwd ymm7, ymm7, ymm1
        vpaddd  ymm6, ymm6, ymm7
        // minus 32 * sum of scale * activation block sum, per row
        vpmovsxbw ymm1, oword ptr [r8 + 192]
        vpmaddwd ymm0, ymm1, yword ptr [r9 + 260]
        vpslld  ymm0, ymm0, 5
        vpsubd  ymm5, ymm5, ymm0
        vpmaddwd ymm7, ymm1, yword ptr [rdx + 260]
        vpslld  ymm7, ymm7, 5
        vpsubd  ymm6, ymm6, ymm7
        // [isumA, isumB] then interleaved with zeros
        vphaddd ymm5, ymm5, ymm6
        vextracti128 xmm0, ymm5, 1
        vpaddd  xmm5, xmm5, xmm0
        vphaddd xmm5, xmm5, xmm5
        vpxor   xmm0, xmm0, xmm0
        vpunpckldq xmm5, xmm5, xmm0
        mov     rax, qword ptr [r11 + 24]
        vmovdqu oword ptr [rax], xmm5
        add     rax, 16
        mov     qword ptr [r11 + 24], rax
        add     r8, 210
        add     r9, 292
        sub     rcx, 1
        jnz     @block
@done:  {$ifdef ABIWINX64}
        vmovups xmm6, oword ptr [r11 + 128]
        vmovups xmm7, oword ptr [r11 + 144]
        {$endif ABIWINX64}
        vzeroupper
end;

procedure Q4KSums2Avx2(w, x: pointer; aBlocks: PtrInt; aOut: PIntegerArray;
  aXStride: PtrInt);
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(w);
  args.A[1] := PtrInt(x);
  args.A[2] := aBlocks;
  args.A[3] := PtrInt(aOut);
  args.A[4] := aXStride;
  Q4KSums2Avx2Asm(args);
end;

procedure Q6KSums2Avx2(w, x: pointer; aBlocks: PtrInt; aOut: PIntegerArray;
  aXStride: PtrInt);
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(w);
  args.A[1] := PtrInt(x);
  args.A[2] := aBlocks;
  args.A[3] := PtrInt(aOut);
  args.A[4] := aXStride;
  Q6KSums2Avx2Asm(args);
end;

/// DotsF32x4Avx2 body: A = aPtr, k, aStride, aKeys, aDim - four queries against
// the same keys, per query the accumulators, FMA order and reduction of
// DotsF32Avx2Asm (two ymm, q times k), so every score has its bits; each key
// chunk is loaded once for all four
procedure DotsF32x4Avx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        mov     qword ptr [r11 + 64], rbx
        mov     qword ptr [r11 + 72], rsi
        mov     qword ptr [r11 + 80], rdi
        mov     qword ptr [r11 + 88], r12
        mov     qword ptr [r11 + 96], r13
        mov     qword ptr [r11 + 104], r14
        mov     qword ptr [r11 + 112], r15
        {$ifdef ABIWINX64}
        vmovups oword ptr [r11 + 128], xmm6
        vmovups oword ptr [r11 + 144], xmm7
        vmovups oword ptr [r11 + 160], xmm8
        vmovups oword ptr [r11 + 176], xmm9
        vmovups oword ptr [r11 + 192], xmm10
        vmovups oword ptr [r11 + 208], xmm11
        {$endif ABIWINX64}
        // rax = aPtr, r9 = k, r10 = aStride, rcx = aKeys, rdx = aDim in bytes,
        // r12 .. r15 = the queries, rsi = the key index, rbx = the byte offset
        mov     rax, qword ptr [r11]
        mov     r9, qword ptr [r11 + 8]
        mov     r10, qword ptr [r11 + 16]
        mov     rcx, qword ptr [r11 + 24]
        mov     rdx, qword ptr [r11 + 32]
        shl     rdx, 2
        mov     r12, qword ptr [rax]
        mov     r13, qword ptr [rax + 8]
        mov     r14, qword ptr [rax + 16]
        mov     r15, qword ptr [rax + 24]
        xor     rsi, rsi
        test    rcx, rcx
        jz      @done
        test    rdx, rdx
        jz      @done
@key:   vxorps  ymm0, ymm0, ymm0
        vxorps  ymm1, ymm1, ymm1
        vxorps  ymm2, ymm2, ymm2
        vxorps  ymm3, ymm3, ymm3
        vxorps  ymm4, ymm4, ymm4
        vxorps  ymm5, ymm5, ymm5
        vxorps  ymm6, ymm6, ymm6
        vxorps  ymm7, ymm7, ymm7
        xor     rbx, rbx
@dim:   vmovups ymm8, yword ptr [r9 + rbx]
        vmovups ymm9, yword ptr [r9 + rbx + 32]
        vmovups ymm10, yword ptr [r12 + rbx]
        vmovups ymm11, yword ptr [r12 + rbx + 32]
        vfmadd231ps ymm0, ymm10, ymm8
        vfmadd231ps ymm1, ymm11, ymm9
        vmovups ymm10, yword ptr [r13 + rbx]
        vmovups ymm11, yword ptr [r13 + rbx + 32]
        vfmadd231ps ymm2, ymm10, ymm8
        vfmadd231ps ymm3, ymm11, ymm9
        vmovups ymm10, yword ptr [r14 + rbx]
        vmovups ymm11, yword ptr [r14 + rbx + 32]
        vfmadd231ps ymm4, ymm10, ymm8
        vfmadd231ps ymm5, ymm11, ymm9
        vmovups ymm10, yword ptr [r15 + rbx]
        vmovups ymm11, yword ptr [r15 + rbx + 32]
        vfmadd231ps ymm6, ymm10, ymm8
        vfmadd231ps ymm7, ymm11, ymm9
        add     rbx, 64
        cmp     rbx, rdx
        jne     @dim
        // per score the sums of DotsF32Avx2Asm, the last two steps for the four
        // together
        vaddps  ymm0, ymm0, ymm1
        vextractf128 xmm1, ymm0, 1
        vaddps  xmm0, xmm0, xmm1
        vaddps  ymm2, ymm2, ymm3
        vextractf128 xmm3, ymm2, 1
        vaddps  xmm2, xmm2, xmm3
        vaddps  ymm4, ymm4, ymm5
        vextractf128 xmm5, ymm4, 1
        vaddps  xmm4, xmm4, xmm5
        vaddps  ymm6, ymm6, ymm7
        vextractf128 xmm7, ymm6, 1
        vaddps  xmm6, xmm6, xmm7
        vhaddps xmm0, xmm0, xmm2
        vhaddps xmm4, xmm4, xmm6
        vhaddps xmm0, xmm0, xmm4
        mov     rdi, qword ptr [rax + 32]
        vmovss  dword ptr [rdi + rsi * 4], xmm0
        mov     rdi, qword ptr [rax + 40]
        vextractps dword ptr [rdi + rsi * 4], xmm0, 1
        mov     rdi, qword ptr [rax + 48]
        vextractps dword ptr [rdi + rsi * 4], xmm0, 2
        mov     rdi, qword ptr [rax + 56]
        vextractps dword ptr [rdi + rsi * 4], xmm0, 3
        add     r9, r10
        add     rsi, 1
        cmp     rsi, rcx
        jne     @key
@done:  vzeroupper
        {$ifdef ABIWINX64}
        movups  xmm6, oword ptr [r11 + 128]
        movups  xmm7, oword ptr [r11 + 144]
        movups  xmm8, oword ptr [r11 + 160]
        movups  xmm9, oword ptr [r11 + 176]
        movups  xmm10, oword ptr [r11 + 192]
        movups  xmm11, oword ptr [r11 + 208]
        {$endif ABIWINX64}
        mov     rbx, qword ptr [r11 + 64]
        mov     rsi, qword ptr [r11 + 72]
        mov     rdi, qword ptr [r11 + 80]
        mov     r12, qword ptr [r11 + 88]
        mov     r13, qword ptr [r11 + 96]
        mov     r14, qword ptr [r11 + 104]
        mov     r15, qword ptr [r11 + 112]
end;

procedure DotsF32x4Avx2(aPtr: PInferRowsF32x4; k: PSingle; aStride, aKeys,
  aDim: PtrInt);
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(aPtr);
  args.A[1] := PtrInt(k);
  args.A[2] := aStride;
  args.A[3] := aKeys;
  args.A[4] := aDim;
  DotsF32x4Avx2Asm(args);
end;

/// AxpyRowsF32x4Avx2 body: A = aPtr, v, aStride, aKeys, aDim - four outputs
// over the same value rows, 16 values at a time: the chunk of every output in
// two ymm over all the keys (per lane the FMAs of AxpyRowsF32Avx2Asm in key
// order, p times v: the same bits), each value chunk loaded once for the four
procedure AxpyRowsF32x4Avx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        mov     qword ptr [r11 + 64], rbx
        mov     qword ptr [r11 + 72], rsi
        mov     qword ptr [r11 + 80], rdi
        mov     qword ptr [r11 + 88], r12
        mov     qword ptr [r11 + 96], r13
        mov     qword ptr [r11 + 104], r14
        mov     qword ptr [r11 + 112], r15
        {$ifdef ABIWINX64}
        vmovups oword ptr [r11 + 128], xmm6
        vmovups oword ptr [r11 + 144], xmm7
        vmovups oword ptr [r11 + 160], xmm8
        vmovups oword ptr [r11 + 176], xmm9
        vmovups oword ptr [r11 + 192], xmm10
        vmovups oword ptr [r11 + 208], xmm11
        {$endif ABIWINX64}
        // rax = aPtr, r9 = v, r10 = aStride, rcx = aKeys, rdx = aDim in bytes,
        // r12 .. r15 = the weights, rbx = the chunk offset, r8 = the value
        // chunk of the current key, rsi = the key index
        mov     rax, qword ptr [r11]
        mov     r9, qword ptr [r11 + 8]
        mov     r10, qword ptr [r11 + 16]
        mov     rcx, qword ptr [r11 + 24]
        mov     rdx, qword ptr [r11 + 32]
        shl     rdx, 2
        mov     r12, qword ptr [rax]
        mov     r13, qword ptr [rax + 8]
        mov     r14, qword ptr [rax + 16]
        mov     r15, qword ptr [rax + 24]
        xor     rbx, rbx
        test    rdx, rdx
        jz      @done
@chunk: mov     rdi, qword ptr [rax + 32]
        vmovups ymm0, yword ptr [rdi + rbx]
        vmovups ymm1, yword ptr [rdi + rbx + 32]
        mov     rdi, qword ptr [rax + 40]
        vmovups ymm2, yword ptr [rdi + rbx]
        vmovups ymm3, yword ptr [rdi + rbx + 32]
        mov     rdi, qword ptr [rax + 48]
        vmovups ymm4, yword ptr [rdi + rbx]
        vmovups ymm5, yword ptr [rdi + rbx + 32]
        mov     rdi, qword ptr [rax + 56]
        vmovups ymm6, yword ptr [rdi + rbx]
        vmovups ymm7, yword ptr [rdi + rbx + 32]
        lea     r8, [r9 + rbx]
        xor     rsi, rsi
        test    rcx, rcx
        jz      @store
@key:   vmovups ymm8, yword ptr [r8]
        vmovups ymm9, yword ptr [r8 + 32]
        vbroadcastss ymm10, dword ptr [r12 + rsi * 4]
        vfmadd231ps ymm0, ymm10, ymm8
        vfmadd231ps ymm1, ymm10, ymm9
        vbroadcastss ymm11, dword ptr [r13 + rsi * 4]
        vfmadd231ps ymm2, ymm11, ymm8
        vfmadd231ps ymm3, ymm11, ymm9
        vbroadcastss ymm10, dword ptr [r14 + rsi * 4]
        vfmadd231ps ymm4, ymm10, ymm8
        vfmadd231ps ymm5, ymm10, ymm9
        vbroadcastss ymm11, dword ptr [r15 + rsi * 4]
        vfmadd231ps ymm6, ymm11, ymm8
        vfmadd231ps ymm7, ymm11, ymm9
        add     r8, r10
        add     rsi, 1
        cmp     rsi, rcx
        jne     @key
@store: mov     rdi, qword ptr [rax + 32]
        vmovups yword ptr [rdi + rbx], ymm0
        vmovups yword ptr [rdi + rbx + 32], ymm1
        mov     rdi, qword ptr [rax + 40]
        vmovups yword ptr [rdi + rbx], ymm2
        vmovups yword ptr [rdi + rbx + 32], ymm3
        mov     rdi, qword ptr [rax + 48]
        vmovups yword ptr [rdi + rbx], ymm4
        vmovups yword ptr [rdi + rbx + 32], ymm5
        mov     rdi, qword ptr [rax + 56]
        vmovups yword ptr [rdi + rbx], ymm6
        vmovups yword ptr [rdi + rbx + 32], ymm7
        add     rbx, 64
        cmp     rbx, rdx
        jne     @chunk
@done:  vzeroupper
        {$ifdef ABIWINX64}
        movups  xmm6, oword ptr [r11 + 128]
        movups  xmm7, oword ptr [r11 + 144]
        movups  xmm8, oword ptr [r11 + 160]
        movups  xmm9, oword ptr [r11 + 176]
        movups  xmm10, oword ptr [r11 + 192]
        movups  xmm11, oword ptr [r11 + 208]
        {$endif ABIWINX64}
        mov     rbx, qword ptr [r11 + 64]
        mov     rsi, qword ptr [r11 + 72]
        mov     rdi, qword ptr [r11 + 80]
        mov     r12, qword ptr [r11 + 88]
        mov     r13, qword ptr [r11 + 96]
        mov     r14, qword ptr [r11 + 104]
        mov     r15, qword ptr [r11 + 112]
end;

procedure AxpyRowsF32x4Avx2(aPtr: PInferRowsF32x4; v: PSingle; aStride, aKeys,
  aDim: PtrInt);
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(aPtr);
  args.A[1] := PtrInt(v);
  args.A[2] := aStride;
  args.A[3] := aKeys;
  args.A[4] := aDim;
  AxpyRowsF32x4Avx2Asm(args);
end;

/// ScaleF32Avx2 body: A = x, aFactor, aCount; ymm0..ymm4
procedure ScaleF32Avx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        mov     r8, qword ptr [r11]
        mov     rax, qword ptr [r11 + 8]
        mov     rax, qword ptr [rax]
        vmovq   xmm4, rax
        vbroadcastsd ymm4, xmm4
        mov     rcx, qword ptr [r11 + 16]
        shr     rcx, 3
        jz      @done
@eight: vcvtps2pd ymm0, oword ptr [r8]
        vcvtps2pd ymm1, oword ptr [r8 + 16]
        vmulpd  ymm0, ymm0, ymm4
        vmulpd  ymm1, ymm1, ymm4
        // vcvtpd2ps xmm0, ymm0 and xmm1, ymm1 as bytes: the compilers name it
        // differently
        db      0C5H, 0FDH, 5AH, 0C0H
        db      0C5H, 0FDH, 5AH, 0C9H
        vmovups oword ptr [r8], xmm0
        vmovups oword ptr [r8 + 16], xmm1
        add     r8, 32
        sub     rcx, 1
        jnz     @eight
@done:  vzeroupper
end;

procedure ScaleF32Avx2(x: PSingle; const aFactor: double; aCount: PtrInt);
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(x);
  args.A[1] := PtrInt(@aFactor);
  args.A[2] := aCount;
  ScaleF32Avx2Asm(args);
end;

/// ScaleMaxF32Avx2 body: A = x, aFactor, aCount, aMax; ymm0..ymm5
// - the compare is an ordered quiet one (predicate 30 = GT_OQ): VMAXPS would
// signal Invalid on a quiet NaN
procedure ScaleMaxF32Avx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        mov     r8, qword ptr [r11]
        mov     rax, qword ptr [r11 + 8]
        mov     rax, qword ptr [rax]
        vmovq   xmm4, rax
        vbroadcastsd ymm4, xmm4
        mov     rcx, qword ptr [r11 + 16]
        mov     r9, qword ptr [r11 + 24]
        vmovups ymm5, yword ptr [r9]
        shr     rcx, 3
        jz      @done
@eight: vcvtps2pd ymm0, oword ptr [r8]
        vcvtps2pd ymm1, oword ptr [r8 + 16]
        vmulpd  ymm0, ymm0, ymm4
        vmulpd  ymm1, ymm1, ymm4
        // vcvtpd2ps xmm0, ymm0 and xmm1, ymm1
        db      0C5H, 0FDH, 5AH, 0C0H
        db      0C5H, 0FDH, 5AH, 0C9H
        vinsertf128 ymm0, ymm0, xmm1, 1
        vmovups yword ptr [r8], ymm0
        vcmpps  ymm2, ymm0, ymm5, 30
        vblendvps ymm5, ymm5, ymm0, ymm2
        add     r8, 32
        sub     rcx, 1
        jnz     @eight
@done:  vmovups yword ptr [r9], ymm5
        vzeroupper
end;

procedure ScaleMaxF32Avx2(x: PSingle; const aFactor: double; aCount: PtrInt;
  aMax: PSingleArray);
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(x);
  args.A[1] := PtrInt(@aFactor);
  args.A[2] := aCount;
  args.A[3] := PtrInt(aMax);
  ScaleMaxF32Avx2Asm(args);
end;

/// AddF32Avx2 body: A = y, p, aCount
procedure AddF32Avx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        mov     r8, qword ptr [r11]
        mov     r9, qword ptr [r11 + 8]
        mov     rcx, qword ptr [r11 + 16]
        shr     rcx, 4
        jz      @done
@lanes: vmovups ymm0, yword ptr [r8]
        vmovups ymm1, yword ptr [r8 + 32]
        vaddps  ymm0, ymm0, yword ptr [r9]
        vaddps  ymm1, ymm1, yword ptr [r9 + 32]
        vmovups yword ptr [r8], ymm0
        vmovups yword ptr [r8 + 32], ymm1
        add     r8, 64
        add     r9, 64
        sub     rcx, 1
        jnz     @lanes
@done:  vzeroupper
end;

procedure AddF32Avx2(y, p: PSingle; aCount: PtrInt);
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(y);
  args.A[1] := PtrInt(p);
  args.A[2] := aCount;
  AddF32Avx2Asm(args);
end;

// the vector exponential of the fast backend (backlog B21 / B22 2b), ported from
// ggml_v_expf of llama.cpp f5e6915c28f10330885fcb9243a93ae98d3115ab
// (ggml/src/ggml-cpu/vec.h, MIT, "adapted from arm limited optimized routine"),
// for inputs x <= 0 or NaN, see ExpSumF32Neon: below -87 exactly 0, no branch
// for |n| > 126; the lanes are selected by ordered-quiet compares (predicates
// 29 = GE_OQ, 3 = UNORD_Q) and AND/ANDNOT/OR - VMINPS/VMAXPS would signal
// Invalid on a quiet NaN, which the MXCSR of FPC and Delphi does not mask
// - in the kernels below ymm1 = x in and the result out, ymm2 .. ymm8 scratch,
// r10 = INFER_EXP_CONST (eight copies per constant, 32 bytes apart):
// 0 r, 32 log2e, 64 ln2hi, 96 ln2lo, 128 .. 256 the polynomial, 288 1.0,
// 320 -87.0, 352 the sign bit

/// ExpSumF32Avx2 body: A = x, y, aCount (a multiple of 8), aSub, aConst, aSum
procedure ExpSumF32Avx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        vmovups oword ptr [r11 + 128], xmm6
        vmovups oword ptr [r11 + 144], xmm7
        vmovups oword ptr [r11 + 160], xmm8
        vmovups oword ptr [r11 + 176], xmm9
        vmovups oword ptr [r11 + 192], xmm10
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        mov     r8, qword ptr [r11]
        mov     r9, qword ptr [r11 + 8]
        mov     rcx, qword ptr [r11 + 16]
        mov     rax, qword ptr [r11 + 24]
        mov     r10, qword ptr [r11 + 32]
        mov     rdx, qword ptr [r11 + 40]
        vbroadcastss ymm0, dword ptr [rax]
        vxorpd  ymm9, ymm9, ymm9
        vxorpd  ymm10, ymm10, ymm10
        test    rcx, rcx
        jz      @sum
@loop:  vmovups ymm1, yword ptr [r8]
        vsubps  ymm1, ymm1, ymm0
        vcmpps  ymm2, ymm1, yword ptr [r10 + 320], 29 // x >= -87
        vcmpps  ymm3, ymm1, ymm1, 3                   // NaN
        vandps  ymm4, ymm2, ymm1
        vandnps ymm5, ymm2, yword ptr [r10 + 320]
        vorps   ymm4, ymm4, ymm5                      // x or -87
        vmovups ymm5, yword ptr [r10]
        vfmadd231ps ymm5, ymm4, yword ptr [r10 + 32]  // z
        vsubps  ymm6, ymm5, yword ptr [r10]           // n
        vfnmadd231ps ymm4, ymm6, yword ptr [r10 + 64] // b
        vfnmadd231ps ymm4, ymm6, yword ptr [r10 + 96]
        vpslld  ymm5, ymm5, 23
        vpaddd  ymm5, ymm5, yword ptr [r10 + 288]     // k
        vmulps  ymm6, ymm4, ymm4                      // u
        vmovups ymm7, yword ptr [r10 + 128]
        vfmadd213ps ymm7, ymm4, yword ptr [r10 + 160]
        vmovups ymm8, yword ptr [r10 + 192]
        vfmadd213ps ymm8, ymm4, yword ptr [r10 + 224]
        vfmadd213ps ymm7, ymm6, ymm8
        vmulps  ymm8, ymm4, yword ptr [r10 + 256]
        vfmadd213ps ymm7, ymm6, ymm8                  // j
        vfmadd213ps ymm7, ymm5, ymm5                  // k + j k
        vandps  ymm7, ymm7, ymm2
        vandps  ymm3, ymm3, ymm1
        vorps   ymm1, ymm7, ymm3
        vmovups yword ptr [r9], ymm1
        vcvtps2pd ymm2, xmm1
        vaddpd  ymm9, ymm9, ymm2
        vextractf128 xmm2, ymm1, 1
        vcvtps2pd ymm2, xmm2
        vaddpd  ymm10, ymm10, ymm2
        add     r8, 32
        add     r9, 32
        sub     rcx, 8
        jnz     @loop
@sum:   vaddpd  ymm9, ymm9, ymm10
        vextractf128 xmm10, ymm9, 1
        vaddpd  xmm9, xmm9, xmm10
        vhaddpd xmm9, xmm9, xmm9
        vmovsd  qword ptr [rdx], xmm9
        vzeroupper
        {$ifdef ABIWINX64}
        movups  xmm6, oword ptr [r11 + 128]
        movups  xmm7, oword ptr [r11 + 144]
        movups  xmm8, oword ptr [r11 + 160]
        movups  xmm9, oword ptr [r11 + 176]
        movups  xmm10, oword ptr [r11 + 192]
        {$endif ABIWINX64}
end;

procedure ExpSumF32Avx2(x, y: PSingle; aCount: PtrInt; aSub: PSingle;
  aConst: pointer; aSum: PDouble);
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(x);
  args.A[1] := PtrInt(y);
  args.A[2] := aCount;
  args.A[3] := PtrInt(aSub);
  args.A[4] := PtrInt(aConst);
  args.A[5] := PtrInt(aSum);
  ExpSumF32Avx2Asm(args);
end;

/// SiluMulF32Avx2 body: A = gate, up, aCount (a multiple of 8), aParams
// (unused), aConst - silu(g) * up with the sigmoid from e = exp(-|g|):
// 1 / (1 + e) for g >= 0, else e / (1 + e)
procedure SiluMulF32Avx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        vmovups oword ptr [r11 + 128], xmm6
        vmovups oword ptr [r11 + 144], xmm7
        vmovups oword ptr [r11 + 160], xmm8
        vmovups oword ptr [r11 + 176], xmm9
        vmovups oword ptr [r11 + 192], xmm10
        vmovups oword ptr [r11 + 208], xmm11
        vmovups oword ptr [r11 + 224], xmm12
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        mov     r8, qword ptr [r11]
        mov     r9, qword ptr [r11 + 8]
        mov     rcx, qword ptr [r11 + 16]
        mov     r10, qword ptr [r11 + 32]
        vxorps  ymm12, ymm12, ymm12
        test    rcx, rcx
        jz      @done
@loop:  vmovups ymm11, yword ptr [r8]
        vorps   ymm1, ymm11, yword ptr [r10 + 352]    // -|g|
        vcmpps  ymm2, ymm1, yword ptr [r10 + 320], 29
        vcmpps  ymm3, ymm1, ymm1, 3
        vandps  ymm4, ymm2, ymm1
        vandnps ymm5, ymm2, yword ptr [r10 + 320]
        vorps   ymm4, ymm4, ymm5
        vmovups ymm5, yword ptr [r10]
        vfmadd231ps ymm5, ymm4, yword ptr [r10 + 32]
        vsubps  ymm6, ymm5, yword ptr [r10]
        vfnmadd231ps ymm4, ymm6, yword ptr [r10 + 64]
        vfnmadd231ps ymm4, ymm6, yword ptr [r10 + 96]
        vpslld  ymm5, ymm5, 23
        vpaddd  ymm5, ymm5, yword ptr [r10 + 288]
        vmulps  ymm6, ymm4, ymm4
        vmovups ymm7, yword ptr [r10 + 128]
        vfmadd213ps ymm7, ymm4, yword ptr [r10 + 160]
        vmovups ymm8, yword ptr [r10 + 192]
        vfmadd213ps ymm8, ymm4, yword ptr [r10 + 224]
        vfmadd213ps ymm7, ymm6, ymm8
        vmulps  ymm8, ymm4, yword ptr [r10 + 256]
        vfmadd213ps ymm7, ymm6, ymm8
        vfmadd213ps ymm7, ymm5, ymm5
        vandps  ymm7, ymm7, ymm2
        vandps  ymm3, ymm3, ymm1
        vorps   ymm1, ymm7, ymm3                      // e
        vaddps  ymm2, ymm1, yword ptr [r10 + 288]     // 1 + e
        vcmpps  ymm3, ymm11, ymm12, 29                // g >= 0
        vandps  ymm4, ymm3, yword ptr [r10 + 288]
        vandnps ymm5, ymm3, ymm1
        vorps   ymm4, ymm4, ymm5                      // 1 or e
        vdivps  ymm1, ymm4, ymm2                      // sigmoid
        vmulps  ymm1, ymm11, ymm1                     // silu
        vmulps  ymm1, ymm1, yword ptr [r9]
        vmovups yword ptr [r8], ymm1
        add     r8, 32
        add     r9, 32
        sub     rcx, 8
        jnz     @loop
@done:  vzeroupper
        {$ifdef ABIWINX64}
        movups  xmm6, oword ptr [r11 + 128]
        movups  xmm7, oword ptr [r11 + 144]
        movups  xmm8, oword ptr [r11 + 160]
        movups  xmm9, oword ptr [r11 + 176]
        movups  xmm10, oword ptr [r11 + 192]
        movups  xmm11, oword ptr [r11 + 208]
        movups  xmm12, oword ptr [r11 + 224]
        {$endif ABIWINX64}
end;

procedure SiluMulF32Avx2(gate, up: PSingle; aCount: PtrInt; aParams: PSingle;
  aConst: pointer);
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(gate);
  args.A[1] := PtrInt(up);
  args.A[2] := aCount;
  args.A[3] := PtrInt(aParams);
  args.A[4] := PtrInt(aConst);
  SiluMulF32Avx2Asm(args);
end;

/// SwiGluClampF32Avx2 body: A = gate, up, aCount (a multiple of 8), aParams
// ([alpha, limit]), aConst - the steps of TInferCpuBackend.SwiGlu with a limit;
// the clamps by GT_OQ (30) / LT_OQ (17) compares: a NaN stays a NaN
procedure SwiGluClampF32Avx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        vmovups oword ptr [r11 + 128], xmm6
        vmovups oword ptr [r11 + 144], xmm7
        vmovups oword ptr [r11 + 160], xmm8
        vmovups oword ptr [r11 + 176], xmm9
        vmovups oword ptr [r11 + 192], xmm10
        vmovups oword ptr [r11 + 208], xmm11
        vmovups oword ptr [r11 + 224], xmm12
        vmovups oword ptr [r11 + 240], xmm13
        vmovups oword ptr [r11 + 256], xmm14
        vmovups oword ptr [r11 + 272], xmm15
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        mov     r8, qword ptr [r11]
        mov     r9, qword ptr [r11 + 8]
        mov     rcx, qword ptr [r11 + 16]
        mov     rax, qword ptr [r11 + 24]
        mov     r10, qword ptr [r11 + 32]
        vbroadcastss ymm13, dword ptr [rax]           // alpha
        vbroadcastss ymm14, dword ptr [rax + 4]       // limit
        vxorps  ymm15, ymm14, yword ptr [r10 + 352]   // -limit
        vxorps  ymm12, ymm12, ymm12
        test    rcx, rcx
        jz      @done
@loop:  vmovups ymm9, yword ptr [r8]
        vcmpps  ymm1, ymm9, ymm14, 30                 // g > limit
        vandps  ymm2, ymm1, ymm14
        vandnps ymm9, ymm1, ymm9
        vorps   ymm9, ymm9, ymm2                      // g
        vmovups ymm10, yword ptr [r9]
        vcmpps  ymm1, ymm10, ymm14, 30                // u > limit
        vandps  ymm2, ymm1, ymm14
        vandnps ymm10, ymm1, ymm10
        vorps   ymm10, ymm10, ymm2
        vcmpps  ymm1, ymm10, ymm15, 17                // u < -limit
        vandps  ymm2, ymm1, ymm15
        vandnps ymm10, ymm1, ymm10
        vorps   ymm10, ymm10, ymm2
        vaddps  ymm10, ymm10, yword ptr [r10 + 288]   // u + 1
        vmulps  ymm11, ymm9, ymm13                    // b = g alpha
        vorps   ymm1, ymm11, yword ptr [r10 + 352]    // -|b|
        vcmpps  ymm2, ymm1, yword ptr [r10 + 320], 29
        vcmpps  ymm3, ymm1, ymm1, 3
        vandps  ymm4, ymm2, ymm1
        vandnps ymm5, ymm2, yword ptr [r10 + 320]
        vorps   ymm4, ymm4, ymm5
        vmovups ymm5, yword ptr [r10]
        vfmadd231ps ymm5, ymm4, yword ptr [r10 + 32]
        vsubps  ymm6, ymm5, yword ptr [r10]
        vfnmadd231ps ymm4, ymm6, yword ptr [r10 + 64]
        vfnmadd231ps ymm4, ymm6, yword ptr [r10 + 96]
        vpslld  ymm5, ymm5, 23
        vpaddd  ymm5, ymm5, yword ptr [r10 + 288]
        vmulps  ymm6, ymm4, ymm4
        vmovups ymm7, yword ptr [r10 + 128]
        vfmadd213ps ymm7, ymm4, yword ptr [r10 + 160]
        vmovups ymm8, yword ptr [r10 + 192]
        vfmadd213ps ymm8, ymm4, yword ptr [r10 + 224]
        vfmadd213ps ymm7, ymm6, ymm8
        vmulps  ymm8, ymm4, yword ptr [r10 + 256]
        vfmadd213ps ymm7, ymm6, ymm8
        vfmadd213ps ymm7, ymm5, ymm5
        vandps  ymm7, ymm7, ymm2
        vandps  ymm3, ymm3, ymm1
        vorps   ymm1, ymm7, ymm3                      // e
        vaddps  ymm2, ymm1, yword ptr [r10 + 288]
        vcmpps  ymm3, ymm11, ymm12, 29                // b >= 0
        vandps  ymm4, ymm3, yword ptr [r10 + 288]
        vandnps ymm5, ymm3, ymm1
        vorps   ymm4, ymm4, ymm5
        vdivps  ymm1, ymm4, ymm2                      // sigmoid(b)
        vmulps  ymm1, ymm9, ymm1                      // g * sigmoid
        vmulps  ymm1, ymm10, ymm1                     // (u + 1) * ...
        vmovups yword ptr [r8], ymm1
        add     r8, 32
        add     r9, 32
        sub     rcx, 8
        jnz     @loop
@done:  vzeroupper
        {$ifdef ABIWINX64}
        movups  xmm6, oword ptr [r11 + 128]
        movups  xmm7, oword ptr [r11 + 144]
        movups  xmm8, oword ptr [r11 + 160]
        movups  xmm9, oword ptr [r11 + 176]
        movups  xmm10, oword ptr [r11 + 192]
        movups  xmm11, oword ptr [r11 + 208]
        movups  xmm12, oword ptr [r11 + 224]
        movups  xmm13, oword ptr [r11 + 240]
        movups  xmm14, oword ptr [r11 + 256]
        movups  xmm15, oword ptr [r11 + 272]
        {$endif ABIWINX64}
end;

procedure SwiGluClampF32Avx2(gate, up: PSingle; aCount: PtrInt; aParams: PSingle;
  aConst: pointer);
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(gate);
  args.A[1] := PtrInt(up);
  args.A[2] := aCount;
  args.A[3] := PtrInt(aParams);
  args.A[4] := PtrInt(aConst);
  SwiGluClampF32Avx2Asm(args);
end;

/// HalfRowsF32Avx2 body: A = aSrc, aStride, aRows, aDim, aDst - 16 halves per
// step (vcvtph2ps, exact for every finite half); volatile registers only
procedure HalfRowsF32Avx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        // r8 = aSrc, r9 = aStride, rcx = aRows, rdx = aDim, rax = aDst
        mov     r8, qword ptr [r11]
        mov     r9, qword ptr [r11 + 8]
        mov     rcx, qword ptr [r11 + 16]
        mov     rdx, qword ptr [r11 + 24]
        mov     rax, qword ptr [r11 + 32]
        test    rcx, rcx
        jz      @done
        test    rdx, rdx
        jz      @done
@row:   mov     r10, r8
        mov     r11, rdx
@dim:   vmovdqu xmm0, oword ptr [r10]
        vmovdqu xmm1, oword ptr [r10 + 16]
        db      0C4H, 0E2H, 7DH, 13H, 0C0H // vcvtph2ps ymm0, xmm0 (F16C)
        db      0C4H, 0E2H, 7DH, 13H, 0C9H // vcvtph2ps ymm1, xmm1 (F16C)
        vmovups yword ptr [rax], ymm0
        vmovups yword ptr [rax + 32], ymm1
        add     r10, 32
        add     rax, 64
        sub     r11, 16
        jnz     @dim
        add     r8, r9
        sub     rcx, 1
        jnz     @row
@done:  vzeroupper
end;

procedure HalfRowsF32Avx2(aSrc: PWord; aStride, aRows, aDim: PtrInt;
  aDst: PSingle);
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(aSrc);
  args.A[1] := aStride;
  args.A[2] := aRows;
  args.A[3] := aDim;
  args.A[4] := PtrInt(aDst);
  HalfRowsF32Avx2Asm(args);
end;

/// F32HalfRowAvx2 body: A = aSrc, aCount (a multiple of 8), aDst, the result -
// per 8 singles the range check on the bits first (|x| below 65520, NaN and
// infinity above): a block out of range stops before vcvtps2ph, whose
// overflow exception is not masked under Delphi; then vcvtps2ph with
// immediate 0 (round to nearest even, whatever MXCSR says)
procedure F32HalfRowAvx2Asm(var aArgs: TInferAvx2Args);
  {$ifdef FPC} nostackframe; assembler; asm {$else} asm .noframe {$endif}
        {$ifdef ABIWINX64}
        mov     r11, rcx
        {$else}
        mov     r11, rdi
        {$endif ABIWINX64}
        // r8 = aSrc, rcx = the blocks of 8, r9 = aDst; ymm4 = the mask of the
        // sign, ymm5 = the bits of 65520 - 1
        mov     r8, qword ptr [r11]
        mov     rcx, qword ptr [r11 + 8]
        mov     r9, qword ptr [r11 + 16]
        mov     eax, 7FFFFFFFH
        vmovd   xmm4, eax
        vpbroadcastd ymm4, xmm4
        mov     eax, 477FEFFFH
        vmovd   xmm5, eax
        vpbroadcastd ymm5, xmm5
        xor     eax, eax
        shr     rcx, 3
        jz      @done
@blk:   vmovups ymm0, yword ptr [r8]
        vpand   ymm1, ymm0, ymm4
        vpcmpgtd ymm1, ymm1, ymm5
        vptest  ymm1, ymm1
        jnz     @bad
        db      0C4H, 0E3H, 7DH, 1DH, 0C2H, 00H // vcvtps2ph xmm2, ymm0, 0 (F16C)
        vmovdqu oword ptr [r9], xmm2
        add     r8, 32
        add     r9, 16
        sub     rcx, 1
        jnz     @blk
        jmp     @done
@bad:   mov     eax, 1
@done:  mov     qword ptr [r11 + 24], rax
        vzeroupper
end;

function F32HalfRowAvx2(aSrc: PSingle; aCount: PtrInt; aDst: PWord): PtrInt;
var
  args: TInferAvx2Args;
begin
  args.A[0] := PtrInt(aSrc);
  args.A[1] := aCount;
  args.A[2] := PtrInt(aDst);
  args.A[3] := 0;
  F32HalfRowAvx2Asm(args);
  result := args.A[3];
end;

{$endif ASMX64AVX1}
{$endif CPUX64}

{$ifdef CPUAARCH64}
{$ifdef FPC}

{$ifdef OSWINDOWS}
// mORMot asks Windows for AES and CRC32 only (TestCpuFeatures), not for SDOT
function IsProcessorFeaturePresent(ProcessorFeature: cardinal): LongBool;
  stdcall; external 'kernel32';

const
  PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE = 43;
  PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE = 66;
{$endif OSWINDOWS}

/// true if this CPU has SDOT (ARMv8.2 dot product)
// - mORMot fills the aarch64 CpuFeatures on Linux only (auxiliary vector in
// mormot.core.base, /proc/cpuinfo fallback in mormot.core.os): on macOS and
// iOS the set stays empty, so ask the kernel there (every Apple Silicon has
// SDOT, the sysctl exists since macOS 12; without it the Pascal kernels stay)
function HasArmDotProd: boolean;
{$ifdef OSDARWIN}
var
  v: integer;
  len: PtrUInt;
{$endif OSDARWIN}
begin
  result := arm64ASIMDDP in CpuFeatures;
  {$ifdef OSDARWIN}
  if result then
    exit;
  v := 0;
  len := SizeOf(v);
  result := (FPsysctlbyname('hw.optional.arm.FEAT_DotProd', @v, @len, nil, 0) = 0) and
            (len = SizeOf(v)) and
            (v <> 0);
  {$endif OSDARWIN}
  {$ifdef OSWINDOWS}
  if not result then
    result := IsProcessorFeaturePresent(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE);
  {$endif OSWINDOWS}
end;

/// true if this CPU has SMMLA (FEAT_I8MM), asked as HasArmDotProd does
function HasArmI8mm: boolean;
{$ifdef OSDARWIN}
var
  v: integer;
  len: PtrUInt;
{$endif OSDARWIN}
begin
  result := arm64I8MM in CpuFeatures;
  {$ifdef OSDARWIN}
  if result then
    exit;
  v := 0;
  len := SizeOf(v);
  result := (FPsysctlbyname('hw.optional.arm.FEAT_I8MM', @v, @len, nil, 0) = 0) and
            (len = SizeOf(v)) and
            (v <> 0);
  {$endif OSDARWIN}
  {$ifdef OSWINDOWS}
  if not result then
    result := IsProcessorFeaturePresent(PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE);
  {$endif OSWINDOWS}
end;

{$endif FPC}
{$endif CPUAARCH64}

type
  /// the vector exponential kernels: aCount a multiple of VecLanes, aConst =
  // INFER_EXP_CONST; aParams = [alpha, limit] for the clamped SwiGLU
  TInferExpSumF32 = procedure(x, y: PSingle; aCount: PtrInt; aSub: PSingle;
    aConst: pointer; aSum: PDouble);
  TInferSwiGluF32 = procedure(gate, up: PSingle; aCount: PtrInt; aParams: PSingle;
    aConst: pointer);

const
  /// the constants of ggml_v_expf as bits (no hex floats in Pascal): r = 1.5 *
  // 2^23, log2(e), ln(2) high and low, the five polynomial coefficients, then
  // 1.0, -87.0 and the sign bit
  INFER_EXP_BITS: array[0..11] of cardinal = (
    $4b400000, $3fb8aa3b, $3f317200, $35bfbe8e, $3c072010, $3d2b9f17,
    $3e2aaf33, $3efffedb, $3f7ffff6, $3f800000, $c2ae0000, $80000000);

var
  ExpSumKernel: TInferExpSumF32;
  ScaleKernel: TInferScaleF32;
  ScaleMaxKernel: TInferScaleMaxF32;
  AddKernel: TInferAddF32;
  SiluMulKernel: TInferSwiGluF32;
  SwiGluClampKernel: TInferSwiGluF32;
  /// float lanes of these kernels: 4 (NEON) or 8 (AVX2)
  VecLanes: PtrInt;
  /// every constant of INFER_EXP_BITS eight times, 32 bytes apart
  INFER_EXP_CONST: array[0..12 * 8 - 1] of cardinal;

procedure InferHalfRowsToF32Pascal(aSrc: pointer; aStride, aRows, aDim: PtrInt;
  aDst: PSingleArray);
var
  r, i: PtrInt;
  src: PWordArray;
  dst: PCardinalArray;
begin
  if (aRows <= 0) or (aDim <= 0) then
    exit; // also Low(PtrInt): no limit - 1 wrapping around
  dst := pointer(aDst);
  for r := 0 to aRows - 1 do
  begin
    src := pointer(PAnsiChar(aSrc) + r * aStride);
    for i := 0 to aDim - 1 do
      dst^[i] := PCardinalArray(@INFER_HALF)^[src^[i]];
    dst := @dst^[aDim];
  end;
end;

procedure InferHalfRowsToF32(aSrc: pointer; aStride, aRows, aDim: PtrInt;
  aDst: PSingleArray);
begin
  if (aRows <= 0) or (aDim <= 0) then
    exit;
  if Assigned(InferHalfRowsF32) and (aDim and 15 = 0) then
    InferHalfRowsF32(aSrc, aStride, aRows, aDim, pointer(aDst))
  else
    InferHalfRowsToF32Pascal(aSrc, aStride, aRows, aDim, aDst);
end;

function InferF32ToHalfRowPascal(aSrc: PSingleArray; aCount: PtrInt;
  aDst: PWordArray): PtrInt;
var
  i: PtrInt;
begin
  result := 0;
  if aCount <= 0 then
    exit; // also Low(PtrInt): no limit - 1 wrapping around
  // the range on the bits: no FPU sees a NaN, 65520 and beyond round to Inf
  for i := 0 to aCount - 1 do
    if PCardinalArray(aSrc)^[i] and $7fffffff >= $477ff000 then
    begin
      result := i + 1;
      exit;
    end
    else
      aDst^[i] := InferSingleToHalf(aSrc^[i]);
  result := 0;
end;

function InferF32ToHalfRow(aSrc: PSingleArray; aCount: PtrInt;
  aDst: PWordArray): PtrInt;
var
  n: PtrInt;
begin
  result := 0;
  if aCount <= 0 then
    exit;
  n := 0;
  if Assigned(InferF32HalfRow) then
  begin
    n := aCount and not PtrInt(7);
    if (n > 0) and (InferF32HalfRow(pointer(aSrc), n, pointer(aDst)) <> 0) then
      n := 0; // a single out of range: the Pascal loop finds the first one
  end;
  result := InferF32ToHalfRowPascal(@aSrc^[n], aCount - n, @aDst^[n]);
  if result <> 0 then
    inc(result, n);
end;

function InferHasVecExp: boolean;
begin
  result := Assigned(ExpSumKernel);
end;

function InferScaleMaxF32Pascal(x: PSingleArray; const aFactor: double;
  aCount: PtrInt): single;
var
  i: PtrInt;
begin
  x^[0] := x^[0] * aFactor;
  result := x^[0]; // the stored value: x[i] - result <= 0 for every i
  for i := 1 to aCount - 1 do
  begin
    x^[i] := x^[i] * aFactor;
    if x^[i] > result then
      result := x^[i];
  end;
end;

function InferScaleMaxF32(x: PSingleArray; const aFactor: double;
  aCount: PtrInt): single;
var
  i, n: PtrInt;
  m: array[0..7] of single;
begin
  n := aCount and not 7;
  if (n = 0) or not Assigned(ScaleMaxKernel) then
  begin
    result := InferScaleMaxF32Pascal(x, aFactor, aCount);
    exit;
  end;
  result := x^[0] * aFactor;
  for i := 0 to 7 do
    m[i] := result;
  ScaleMaxKernel(pointer(x), aFactor, n, @m);
  for i := 0 to 7 do
    if m[i] > result then
      result := m[i];
  for i := n to aCount - 1 do
  begin
    x^[i] := x^[i] * aFactor;
    if x^[i] > result then
      result := x^[i];
  end;
end;

procedure InferScaleF32(x: PSingleArray; const aFactor: double; aCount: PtrInt);
var
  i, n: PtrInt;
begin
  n := 0;
  if Assigned(ScaleKernel) then
  begin
    n := aCount and not 7;
    ScaleKernel(pointer(x), aFactor, n);
  end;
  for i := n to aCount - 1 do
    x^[i] := x^[i] * aFactor;
end;

procedure InferAddF32(y, p: PSingleArray; aCount: PtrInt);
var
  i, n: PtrInt;
begin
  n := 0;
  if Assigned(AddKernel) then
  begin
    n := aCount and not 15;
    AddKernel(pointer(y), pointer(p), n);
  end;
  for i := n to aCount - 1 do
    y^[i] := y^[i] + p^[i];
end;

function InferExpSumF32(x, y: PSingle; aCount: PtrInt; aSub: single): double;
var
  n, i: PtrInt;
  sum: double;
  tail: array[0..7] of single;
begin
  result := 0;
  if aCount <= 0 then
    exit;
  n := aCount and -VecLanes;
  if n > 0 then
  begin
    ExpSumKernel(x, y, n, @aSub, @INFER_EXP_CONST, @sum);
    result := sum;
  end;
  dec(aCount, n);
  if aCount <= 0 then
    exit;
  // the rest through the same kernel on a padded copy: the padding repeats a
  // real value (no exception of its own), neither stored nor summed
  for i := 0 to VecLanes - 1 do
    tail[i] := PSingleArray(x)^[n];
  MoveFast(PSingleArray(x)^[n], tail, aCount * SizeOf(single));
  ExpSumKernel(@tail, @tail, VecLanes, @aSub, @INFER_EXP_CONST, @sum);
  MoveFast(tail, PSingleArray(y)^[n], aCount * SizeOf(single));
  for i := 0 to aCount - 1 do
    result := result + tail[i];
end;

procedure InferSwiGluF32(gate, up: PSingle; aCount: PtrInt; aAlpha, aLimit: single);
var
  n, i: PtrInt;
  kernel: TInferSwiGluF32;
  params: array[0..1] of single;
  g, u: array[0..7] of single;
begin
  if aCount <= 0 then
    exit;
  params[0] := aAlpha;
  params[1] := aLimit;
  if aLimit > 0 then
    kernel := SwiGluClampKernel
  else
    kernel := SiluMulKernel;
  n := aCount and -VecLanes;
  if n > 0 then
    kernel(gate, up, n, @params, @INFER_EXP_CONST);
  dec(aCount, n);
  if aCount <= 0 then
    exit;
  for i := 0 to high(g) do
  begin
    g[i] := 0; // silu(0) = 0, no flag raised by the padding
    u[i] := 0;
  end;
  MoveFast(PSingleArray(gate)^[n], g, aCount * SizeOf(single));
  MoveFast(PSingleArray(up)^[n], u, aCount * SizeOf(single));
  kernel(@g, @u, VecLanes, @params, @INFER_EXP_CONST);
  MoveFast(g, PSingleArray(gate)^[n], aCount * SizeOf(single));
end;

procedure InitKernels;
var
  h: cardinal;
begin
  // as bits: the table holds NaN patterns too, which must not pass the x87 FPU
  for h := 0 to high(word) do
    PCardinal(@INFER_HALF[h])^ := InferHalfToSingleBits(h);
  for h := 0 to high(INFER_EXP_CONST) do
    INFER_EXP_CONST[h] := INFER_EXP_BITS[h shr 3];
  InferQ8BlockDots := InferQ8BlockDotsPascal;
  InferQ8BlockDots4 := InferQ8BlockDots4Pascal;
  InferQ4KSums := InferQ4KSumsPascal;
  InferQ6KSums := InferQ6KSumsPascal;
  InferQ8KernelName := 'pascal';
  {$ifdef CPUAARCH64}
  {$ifdef FPC}
  // plain NEON (every aarch64 CPU): the float attention kernels
  InferDotsF32 := TInferDotsF32(@DotsF32Neon);
  InferAxpyRowsF32 := TInferDotsF32(@AxpyRowsF32Neon);
  InferDotsF32x4 := TInferRowsF32x4Kernel(@DotsF32x4Neon);
  InferAxpyRowsF32x4 := TInferRowsF32x4Kernel(@AxpyRowsF32x4Neon);
  InferDeltaRowsF32 := TInferDeltaRowsF32(@DeltaRowsF32Neon);
  InferHalfRowsF32 := TInferHalfRows(@HalfRowsF32Neon);
  InferF32HalfRow := TInferF32HalfRow(@F32HalfRowNeon);
  InferQ8QuantizeRow := TInferQ8QuantizeRow(@Q8QuantizeRowNeon);
  InferQ8KQuantizeRow := TInferQ8KQuantizeRow(@Q8KQuantizeRowNeon);
  InferQ4Unpack := TInferQ4Unpack(@Q4UnpackNeon);
  InferQ5Unpack := TInferQ4Unpack(@Q5UnpackNeon);
  InferQ51Unpack := TInferQ4Unpack(@Q51UnpackNeon);
  InferMxfp4Unpack := TInferMxfp4Unpack(@Mxfp4UnpackNeon);
  ExpSumKernel := TInferExpSumF32(@ExpSumF32Neon);
  SiluMulKernel := TInferSwiGluF32(@SiluMulF32Neon);
  SwiGluClampKernel := TInferSwiGluF32(@SwiGluClampF32Neon);
  VecLanes := 4;
  if HasArmDotProd then
  begin
    // an assembler routine: one calling convention on aarch64 whatever the
    // procedure type says
    InferQ8BlockDots := TInferQ8BlockDots(@Q8BlockDotsNeonDot);
    InferQ8BlockDots4 := TInferQ8BlockDots4(@Q8BlockDots4NeonDot);
    InferQ8Linear4 := TInferQ8Linear4(@Q8Linear4NeonDot);
    InferQ8Linear4x2 := TInferQ8Linear4(@Q8Linear4x2NeonDot);
    InferQ8DotF32x4x2 := TInferQ8DotF32x4x2(@Q8DotF32x4x2NeonDot);
    InferQ4KSums := TInferKSums(@Q4KSumsNeonDot);
    InferQ4KSums2 := TInferKSums2(@Q4KSums2NeonDot);
    InferQ6KSums := TInferKSums(@Q6KSumsNeonDot);
    InferQ6KSums2 := TInferKSums2(@Q6KSums2NeonDot);
    InferQ4KDotRows4 := Q4KDotRows4Neon;
    InferQ6KDotRows4 := Q6KDotRows4Neon;
    InferQ8KernelName := 'neon-dotprod';
  end;
  if HasArmI8mm then
  begin
    InferKPanelUnpack := KPanelUnpackNeon;
    InferKPanel4x4 := TInferKPanel4x4(@KPanel4x4NeonMm);
  end;
  {$endif FPC}
  {$endif CPUAARCH64}
  {$ifdef INFERAVX2}
  // AVX2 with FMA and F16C (Haswell, Zen and later; cfAVX2 and cfFMA are
  // cleared when the OS does not save the YMM registers)
  if (cfAVX2 in CpuFeatures) and (cfFMA in CpuFeatures) and
     (cfF16C in CpuFeatures) then
  begin
    InferDotsF32 := DotsF32Avx2;
    InferAxpyRowsF32 := AxpyRowsF32Avx2;
    InferDotsF32x4 := DotsF32x4Avx2;
    InferAxpyRowsF32x4 := AxpyRowsF32x4Avx2;
    InferDeltaRowsF32 := DeltaRowsF32Avx2;
    InferHalfRowsF32 := HalfRowsF32Avx2;
    InferF32HalfRow := F32HalfRowAvx2;
    InferQ8QuantizeRow := Q8QuantizeRowAvx2;
    InferQ8KQuantizeRow := Q8KQuantizeRowAvx2;
    InferQ8BlockDots := Q8BlockDotsAvx2;
    InferQ8BlockDots4 := Q8BlockDots4Avx2;
    InferQ8DotF32x4x2 := Q8DotF32x4x2Avx2;
    InferQ4KSums := Q4KSumsAvx2;
    InferQ6KSums := Q6KSumsAvx2;
    InferQ4KSums2 := Q4KSums2Avx2;
    InferKUnpack := KUnpackAvx2;
    InferKDotX4 := KDotX4Avx2;
    InferKGroupUnpack := KGroupUnpackAvx2;
    InferKGroupRow := KGroupRowAvx2;
    InferRowSquares4 := RowSquares4Avx2;
    InferScaleRow := ScaleRowAvx2;
    InferQ4KGroupX4NoVnni := Q4KGroupX4Avx2;
    InferQ4KGroupX4 := Q4KGroupX4Avx2;
    if cfAVXVNNI in CpuFeatures then
    begin
      InferQ4KGroupX4 := Q4KGroupX4Vnni;
      InferQ6KGroupX4 := Q6KGroupX4Vnni;
    end;
    InferQ6KSums2 := Q6KSums2Avx2;
    InferMxfp4Unpack := Mxfp4UnpackAvx2;
    InferQ5Unpack := Q5UnpackAvx2;
    InferQ51Unpack := Q51UnpackAvx2;
    ExpSumKernel := ExpSumF32Avx2;
    ScaleKernel := ScaleF32Avx2;
    ScaleMaxKernel := ScaleMaxF32Avx2;
    AddKernel := AddF32Avx2;
    SiluMulKernel := SiluMulF32Avx2;
    SwiGluClampKernel := SwiGluClampF32Avx2;
    VecLanes := 8;
    InferQ8KernelName := 'avx2';
  end;
  {$endif INFERAVX2}
end;

initialization
  InitKernels;

end.
