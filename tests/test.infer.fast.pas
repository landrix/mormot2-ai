/// tests for the fast CPU backend of the native inference engine (phase 1c)
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - two contracts of TInferCpuFastBackend against the scalar reference:
//   * Exact = true: the very bits of TInferCpuBackend - work split by output
//     feature, head or element range, never inside one sum; the SIMD kernels
//     return exact integer block sums and scale them in the reference's order
//   * Exact = false (default): float arithmetic where the CPU has a kernel (Q8_0
//     Linear in float lanes like ggml, float attention, a GELU table), checked
//     against the reference within stated tolerances; the activation quantizer
//     and the integer block sums stay exact in both modes
// - one arithmetic per backend whatever the load: a caller that finds the pool
//   busy computes on its own thread with the same kernels, bit for bit
// - the thread pool: every item runs exactly once, also under a burst of tiny
//   jobs, an exception reaches the caller, two callers at once both get the
//   right result
unit test.infer.fast;

interface

{$I mormot.defines.inc}

uses
  classes,
  sysutils,
  math, // GetExceptionMask, SetExceptionMask
  mormot.core.base,
  mormot.core.os,
  mormot.core.unicode,
  mormot.core.text,
  mormot.core.test,
  mormot.ai.infer.tensor,
  mormot.ai.infer.backend,
  mormot.ai.infer.backend.cpu,
  mormot.ai.infer.kernels,
  mormot.ai.infer.threads,
  mormot.ai.infer.model.xlmr,
  mormot.ai.infer.pipeline.embed,
  mormot.ai.llm.types,
  mormot.ai.embeddings,
  mormot.ai.embed.native,
  test.infer.ref,
  test.infer.gguf;

type
  /// phase 1c: the fast backend against the reference, bit for bit
  TTestInferFast = class(TSynTestCase)
  protected
    fRef: TInferCpuBackend;
    fFast, fExact: TInferCpuFastBackend;
    fHits: TIntegerDynArray;
    fFail: integer;
    fWorkerOf: TIntegerDynArray;
    fThreadOf: TPtrUIntDynArray;
    fPeers: integer;
    procedure Setup; override;
    procedure CleanUp; override;
    procedure CountHit(aItem: integer);
    procedure FailOne(aItem: integer);
    procedure MarkWorker(aItem, aWorker: integer);
    procedure WaitForPeer(aItem, aWorker: integer);
  published
    /// every kernel of this CPU against the plain Pascal loop
    procedure KernelsMatchPascal;
    /// the K-quant activation quantizer of this CPU: the bytes of the Pascal
    // one (signs, ties, the zero threshold), NaN and infinity refused
    procedure QuantizerKMatchesPascal;
    /// exact mode: Linear F32 and Q8_0, odd shapes included: the same bytes
    procedure LinearIsBitIdentical;
    /// exact mode: Attention (with a mask), GELU and LayerNorm (both modes):
    // the same bytes as the reference
    procedure ElementwiseOpsAreBitIdentical;
    /// Q4_0 Linear: exact on all cores = the reference bit for bit (partial
    // tiles, rows beyond the stack buffer), the float path within tolerance
    procedure LinearQ4MatchesReference;
    /// Q5_0 Linear: the unpacking against its definition, exact = the
    // reference bit for bit, the float path within tolerance
    procedure LinearQ5MatchesReference;
    /// Q5_1 Linear: the unpacking and dequantization against their definition,
    // the reference against the dequantized weights, exact = the reference bit
    // for bit, the float path within tolerance
    procedure LinearQ51MatchesReference;
    /// MXFP4 Linear: the unpacking against its definition (every byte, every
    // exponent), exact = the reference bit for bit, the float path within
    // tolerance
    procedure LinearMxfp4MatchesReference;
    /// Q4_K and Q6_K Linear: on all cores, exact or not, = the reference bit
    // for bit, and near F32 of the dequantized rows
    procedure LinearKMatchesReference;
    /// one token row, its tiles in a few items per thread: every output computed,
    // with the bits of the reference, for thread counts and output counts that
    // do not divide each other
    procedure LinearOneRowSplits;
    /// the kernel for four activation rows: the doubles of the reference
    procedure KernelKX4MatchesReference;
    /// InferQ4KGroupX4 / InferQ6KGroupX4: the bits of InferDotQ4K / InferDotQ6K,
    // also with large quants and scales
    procedure KernelKGroupsMatchReference;
    /// InferQ4KDotRows4 / InferQ6KDotRows4 and InferKPanel4x4 (ARM): the bits of
    // InferDotQ4K / InferDotQ6K for up to 35 blocks, in one call and in two that
    // add to the same accumulators
    procedure KernelKRowsMatchReference;
    /// default mode: Linear, Attention and GELU within their tolerances
    procedure FastModeWithinTolerance;
    /// the decoder operations (phase 3): CausalAttention exact = the reference
    // bit for bit, float within a tolerance; F32 Linear in float lanes
    procedure DecoderOpsMatchReference;
    /// the float CausalAttention of 1 .. 4 rows over many keys (the decode
    // path: four passes over key tiles) gives the bits of the same rows
    // inside a longer chunk (one item per head and row block) - grouped-query
    // 1 .. 16, head sizes 32 .. 512, windows with NaN before them, rows with
    // and without a window and with other tile counts in one call, sinks
    procedure DecodeAttentionMatchesChunk;
    /// the tiled prefill path of CausalAttention: bit-identical to the rows
    // one after the other (TiledAttention off)
    procedure PrefillAttentionMatchesRows;
    /// the passes over a row of scores and the sum of the values (AVX2): the bits
    // of the plain loops, every tail, nothing written behind the row, NaN
    procedure ScoreRowKernels;
    /// RmsNorm, SwiGlu and Rope: every mode bit-identical to the reference
    // (rows or slices over the pool), the reference against the definition;
    // with a vector exponential the fast SwiGlu within tolerance
    procedure DecoderNormAndSwiGlu;
    /// GeluTanhGlu and the masked softmax of the encoder attention (backlog
    // B21): exact = the reference bit for bit; with a vector exponential the
    // fast backend within tolerance of the definition - the tails of the
    // GELU (large |g| with a large up, NaN), masked columns and a row
    // without a kept column exactly 0
    procedure GeluGluAndMaskedSoftmax;
    /// the vector exponential (InferExpSumF32, InferSwiGluF32): ulps against
    // System.Exp over [-87, 0], the flush below -87, NaN and +-Inf, every tail
    // length, nothing written past the end; SwiGLU without overflow; the
    // softmax maximum shared by the scores and the sink
    procedure VecExpKernels;
    /// InferDotsF32x4 / InferAxpyRowsF32x4: the bits of four single calls, for
    // head dims 16 .. 512, 0 .. 300 keys, row strides with and without padding,
    // queries and outputs at irregular places; nothing written outside
    procedure RowsF32x4MatchSingle;
    /// the half conversions of the F16 KV cache (backlog B22 2c): every finite
    // half widened exactly, rows of any dim and stride, nothing written
    // behind; narrowing = InferSingleToHalf (ties to even, subnormals) and the
    // first single without a finite half found wherever it is
    procedure HalfConversions;
    /// CausalAttentionF16 = CausalAttention over the singles the halves stand
    // for, bit for bit, on every path (decode, tiled prefill, rows, exact, the
    // reference, a backend without a pool) and taking the same path; the
    // unseen rows of a window never widened
    procedure CausalAttentionF16MatchesF32;
    /// the gated delta rule (Qwen3.5): exact on all cores = the reference bit
    // for bit (output and state), the reference against the definition, the
    // float kernel within tolerance - shared key heads, rows wider than their
    // heads, one value head, a key dim without whole lanes
    procedure DeltaRuleMatchesReference;
    /// the thread pool: exactly once, bursts, exceptions
    procedure ThreadPoolRunsEveryItemOnce;
    /// RunWorkers: every item once, its index in 0..Workers, one index one
    // thread (the caller 0), and exceptions as with Run
    procedure ThreadPoolWorkerIndex;
    /// two threads embedding at once through one fast backend
    procedure ConcurrentCallersAreCorrect;
    /// tiny GGUF and, if present, BGE-M3 Q8: exact mode equal to the reference,
    // default mode within tolerance
    procedure ForwardIsBitIdentical;
    /// the IEmbedder adapter: shared per name, Embed = EmbedBatch, long text refused
    procedure NativeEmbedderAdapter;
  end;


/// deterministic pseudo-random values in [-aScale, aScale)
procedure Fill(var aValues: TSingleDynArray; aCount: PtrInt; aSeed: cardinal;
  aScale: single);
/// Q8_0 weights [aOut, aIn] with random scales and every int8 value
function RandomQ8(aOut, aIn: PtrInt; aSeed: cardinal): RawByteString;
/// random Q4_0 rows: every nibble, finite scales of both signs
function RandomQ4(aOut, aIn: PtrInt; aSeed: cardinal): RawByteString;
/// Q5_0 weights [aOut, aIn] with random scales, nibbles and fifth bits
function RandomQ5(aOut, aIn: PtrInt; aSeed: cardinal): RawByteString;
/// Q5_1 weights [aOut, aIn] with random scales, minimums of both signs,
// nibbles and fifth bits
function RandomQ51(aOut, aIn: PtrInt; aSeed: cardinal): RawByteString;
/// MXFP4 weights [aOut, aIn] with random nibbles and exponents in 110..140
function RandomMxfp4(aOut, aIn: PtrInt; aSeed: cardinal): RawByteString;
/// random K-quant rows (Q4_K, Q6_K): every bit pattern, finite scales
function RandomK(aType: TInferDType; aOut, aIn: PtrInt; aSeed: cardinal): RawByteString;
/// true when both float arrays hold the same bits
function SameBits(a, b: PSingleArray; aCount: PtrInt): boolean;
/// max |a - b| relative to max |b| - a scale-free error of a whole output
function RelError(a, b: PSingleArray; aCount: PtrInt): double;

implementation

/// deterministic pseudo-random values in [-aScale, aScale)
procedure Fill(var aValues: TSingleDynArray; aCount: PtrInt; aSeed: cardinal;
  aScale: single);
var
  i: PtrInt;
begin
  SetLength(aValues, aCount);
  for i := 0 to aCount - 1 do
  begin
    aSeed := aSeed * 1103515245 + 12345;
    aValues[i] := ((aSeed shr 8) / 16777216 * 2 - 1) * aScale;
  end;
end;

/// Q8_0 weights [aOut, aIn] with random scales and every int8 value
function RandomQ8(aOut, aIn: PtrInt; aSeed: cardinal): RawByteString;
var
  b, j: PtrInt;
  blk: PInferBlockQ8_0;
begin
  SetLength(result, aOut * (aIn div 32) * SizeOf(TInferBlockQ8_0));
  blk := pointer(result);
  for b := 0 to aOut * (aIn div 32) - 1 do
  begin
    aSeed := aSeed * 1103515245 + 12345;
    blk^.d := InferSingleToHalf(((aSeed shr 8) and 1023) / 65536 + 1e-4);
    for j := 0 to 31 do
    begin
      aSeed := aSeed * 1103515245 + 12345;
      blk^.qs[j] := shortint(aSeed shr 24); // -128 .. 127
    end;
    inc(blk);
  end;
end;

/// random Q4_0 rows: every nibble, scales of both signs
function RandomQ4(aOut, aIn: PtrInt; aSeed: cardinal): RawByteString;
var
  b, j: PtrInt;
  blk: PInferBlockQ4_0;
begin
  SetLength(result, aOut * (aIn div 32) * SizeOf(TInferBlockQ4_0));
  blk := pointer(result);
  for b := 0 to aOut * (aIn div 32) - 1 do
  begin
    aSeed := aSeed * 1103515245 + 12345;
    blk^.d := InferSingleToHalf((integer((aSeed shr 8) and 1023) - 512) / 16384 + 1e-4);
    for j := 0 to 15 do
    begin
      aSeed := aSeed * 1103515245 + 12345;
      blk^.qs[j] := aSeed shr 24;
    end;
    inc(blk);
  end;
end;

/// 2^n in double, exact for -1022..1023
function Pow2(n: integer): double;
var
  i: integer;
begin
  result := 1;
  for i := 1 to abs(n) do
    result := result * 2;
  if n < 0 then
    result := 1 / result;
end;

/// MXFP4 weights [aOut, aIn] with random nibbles and exponents in 110..140
function RandomMxfp4(aOut, aIn: PtrInt; aSeed: cardinal): RawByteString;
var
  b, j: PtrInt;
  blk: PInferBlockMxfp4;
begin
  SetLength(result, aOut * (aIn div 32) * SizeOf(TInferBlockMxfp4));
  blk := pointer(result);
  for b := 0 to aOut * (aIn div 32) - 1 do
  begin
    aSeed := aSeed * 1103515245 + 12345;
    blk^.e := 110 + (aSeed shr 16) mod 31;
    for j := 0 to 15 do
    begin
      aSeed := aSeed * 1103515245 + 12345;
      blk^.qs[j] := aSeed shr 24;
    end;
    inc(blk);
  end;
end;

function RandomQ5(aOut, aIn: PtrInt; aSeed: cardinal): RawByteString;
var
  b, j: PtrInt;
  blk: PInferBlockQ5_0;
begin
  SetLength(result, aOut * (aIn div 32) * SizeOf(TInferBlockQ5_0));
  blk := pointer(result);
  for b := 0 to aOut * (aIn div 32) - 1 do
  begin
    aSeed := aSeed * 1103515245 + 12345;
    blk^.d := InferSingleToHalf((integer((aSeed shr 8) and 1023) - 512) / 16384 + 1e-4);
    for j := 0 to 3 do
    begin
      aSeed := aSeed * 1103515245 + 12345;
      blk^.qh[j] := aSeed shr 24;
    end;
    for j := 0 to 15 do
    begin
      aSeed := aSeed * 1103515245 + 12345;
      blk^.qs[j] := aSeed shr 24;
    end;
    inc(blk);
  end;
end;

function RandomQ51(aOut, aIn: PtrInt; aSeed: cardinal): RawByteString;
var
  b, j: PtrInt;
  blk: PInferBlockQ5_1;
begin
  SetLength(result, aOut * (aIn div 32) * SizeOf(TInferBlockQ5_1));
  blk := pointer(result);
  for b := 0 to aOut * (aIn div 32) - 1 do
  begin
    aSeed := aSeed * 1103515245 + 12345;
    blk^.d := InferSingleToHalf(integer((aSeed shr 8) and 1023) / 32768 + 1e-4);
    aSeed := aSeed * 1103515245 + 12345;
    blk^.m := InferSingleToHalf((integer((aSeed shr 8) and 1023) - 512) / 1024);
    for j := 0 to 3 do
    begin
      aSeed := aSeed * 1103515245 + 12345;
      blk^.qh[j] := aSeed shr 24;
    end;
    for j := 0 to 15 do
    begin
      aSeed := aSeed * 1103515245 + 12345;
      blk^.qs[j] := aSeed shr 24;
    end;
    inc(blk);
  end;
end;

function SameBits(a, b: PSingleArray; aCount: PtrInt): boolean;
begin
  result := CompareMem(a, b, aCount * SizeOf(single));
end;


{ TTestInferFast }

procedure TTestInferFast.Setup;
begin
  fRef := TInferCpuBackend.Create;
  fFast := TInferCpuFastBackend.Create(4); // a pool even on a 1-core runner
  fExact := TInferCpuFastBackend.Create(4);
  fExact.Exact := true;
end;

procedure TTestInferFast.CleanUp;
begin
  FreeAndNil(fExact); // re-entrant, as mORMot requires
  FreeAndNil(fFast);
  FreeAndNil(fRef);
end;

function DotD(a, b: PSingleArray; n: PtrInt): double;
var
  i: PtrInt;
  v: double;
begin
  result := 0;
  for i := 0 to n - 1 do
  begin
    v := a^[i];
    result := result + v * b^[i];
  end;
end;

function SumAbs(a, b: PSingleArray; n: PtrInt): double;
var
  i: PtrInt;
  v: double;
begin
  result := 0;
  for i := 0 to n - 1 do
  begin
    v := a^[i];
    result := result + Abs(v * b^[i]);
  end;
end;

/// sum over j of p[j] * v[j * n + d]
function AxpyD(p, v: PSingleArray; n, aKeys, d: PtrInt): double;
var
  j: PtrInt;
  a: double;
begin
  result := 0;
  for j := 0 to aKeys - 1 do
  begin
    a := p^[j];
    result := result + a * v^[j * n + d];
  end;
end;

/// max |a - b| relative to max |b| - a scale-free error of a whole output
function RelError(a, b: PSingleArray; aCount: PtrInt): double;
var
  i: PtrInt;
  m, e: double;
begin
  m := 0;
  e := 0;
  for i := 0 to aCount - 1 do
  begin
    // a NaN or an infinity on either side is an error, not a comparison that
    // happens to be false
    if (PCardinal(@a^[i])^ and $7f800000 = $7f800000) or
       (PCardinal(@b^[i])^ and $7f800000 = $7f800000) then
    begin
      result := 1e30;
      exit;
    end;
    if Abs(b^[i]) > m then
      m := Abs(b^[i]);
    if Abs(a^[i] - b^[i]) > e then
      e := Abs(a^[i] - b^[i]);
  end;
  if m = 0 then
    result := e
  else
    result := e / m;
end;

procedure TTestInferFast.KernelsMatchPascal;
var
  xs, d1, d2, g: TSingleDynArray;
  q1, q2: RawByteString;
  r, j, n: PtrInt;
  w, x: RawByteString;
  nb, b, k: PtrInt;
  s1, s2: TIntegerDynArray;
  dx, acc, accRef, magn: TDoubleDynArray;
  dxs, out8: TSingleDynArray;
  wb: PInferBlockQ8_0;
  a8: double;
begin
  AddConsole(Utf8ToString('Q8_0 kernel: ' + InferQ8KernelName));
  // the activation quantizer of this CPU against the Pascal loop: same bytes,
  // ties, a zero block, subnormal scales, large values included
  for r := 0 to 8 do
  begin
    Fill(xs, 32 * 9, 900 + r, 10);
    case r of
      1:
        for j := 0 to 31 do
          xs[j] := 0;
      2:
        for j := 32 to 63 do
          xs[j] := xs[j] * 1e-38;
      3:
        for j := 0 to high(xs) do
          xs[j] := xs[j] * 1e30;
      4:
        begin
          xs[0] := 127;
          for j := 1 to 31 do
            xs[j] := j - 15.5; // halves: ties to even
        end;
      5:
        begin
          for j := 64 to 95 do
            xs[j] := xs[j] * 1e-41;
          // a scale just above 2^-128: 1 / d close to the largest single
          for j := 96 to 127 do
            xs[j] := xs[j] * 5e-37;
        end;
      6:
        // a valid scale (787) from values beyond the largest half: no
        // intermediate of the quantizer may overflow on the way
        for j := 0 to 63 do
          xs[j] := 100000 - j * 1000;
      7, 8:
        begin
          // the zero threshold itself: amax = 127 * 2^-128 gives d = 2^-128
          // exactly (all q = 0); four ulps more give d = 2^-128 + 2^-149, the
          // first scale above it (one ulp still rounds back to 2^-128)
          for j := 32 to 63 do
            xs[j] := xs[j] * 1e-40;
          PCardinal(@xs[32])^ := $02FE0000 + 4 * cardinal(r - 7);
        end;
    end;
    SetLength(q1, 9 * SizeOf(TInferBlockQ8_0));
    SetLength(q2, 9 * SizeOf(TInferBlockQ8_0));
    InferQuantizeRowQ8_0(pointer(xs), length(xs), pointer(q1));
    InferQuantizeRowQ8_0Pascal(pointer(xs), length(xs), pointer(q2));
    CheckUtf8(q1 = q2, 'quantizer = Pascal, row %', [r]);
    if r >= 7 then
      // block 1 starts with its largest value: q = 0 at the threshold, 127 above
      CheckEqual(PInferBlockQ8_0Array(pointer(q1))^[1].qs[0], 127 * (r - 7),
        'quantizer at the zero threshold');
  end;
  if Assigned(InferQ8QuantizeRow) then
  begin
    // a NaN in block 3 of 9: status 1 + 3, blocks 0..2 written as by Pascal,
    // nothing written for block 3 or after it
    Fill(xs, 32 * 9, 950, 10);
    InferQuantizeRowQ8_0Pascal(pointer(xs), 3 * 32, pointer(q2));
    PCardinal(@xs[3 * 32 + 17])^ := $7fc00000;
    q1 := '';
    SetLength(q1, 9 * SizeOf(TInferBlockQ8_0));
    FillCharFast(pointer(q1)^, length(q1), $AA);
    j := InferQ8QuantizeRow(pointer(xs), 9, pointer(q1));
    CheckEqual(j, 4, 'quantizer status of a NaN in block 3');
    CheckUtf8(CompareMem(pointer(q1), pointer(q2), 3 * SizeOf(TInferBlockQ8_0)),
      'quantizer: the blocks before the bad one', []);
    for j := 3 * SizeOf(TInferBlockQ8_0) to length(q1) - 1 do
      if q1[j + 1] <> #$AA then
      begin
        CheckUtf8(false, 'quantizer wrote byte % after the bad block', [j]);
        break;
      end;
  end;
  // the float attention kernels against double sums
  if Assigned(InferDotsF32) then
  begin
    // rows of n values, n + 16 apart (as heads inside a wider row)
    n := 64;
    Fill(xs, (n + 16) * 7, 31, 2);
    Fill(d1, n, 32, 2);
    SetLength(d2, 8);
    d2[7] := 12345;
    InferDotsF32(pointer(d1), pointer(xs), (n + 16) * SizeOf(single), 7, n,
      pointer(d2));
    for j := 0 to 6 do
      CheckUtf8(Abs(d2[j] - DotD(pointer(d1), @xs[j * (n + 16)], n)) <=
        1e-5 * SumAbs(pointer(d1), @xs[j * (n + 16)], n), 'float dot %', [j]);
    CheckUtf8(d2[7] = 12345, 'float dot: nothing beyond the keys', []);
    d2[0] := 12345;
    InferDotsF32(pointer(d1), pointer(xs), (n + 16) * SizeOf(single), 0, n,
      pointer(d2));
    CheckUtf8(d2[0] = 12345, 'float dot: no key, nothing written', []);
    SetLength(d2, n + 1);
    FillCharFast(pointer(d2)^, n * SizeOf(single), 0);
    d2[n] := 12345;
    InferAxpyRowsF32(pointer(d1), pointer(xs), (n + 16) * SizeOf(single), 7, n,
      pointer(d2));
    for j := 0 to n - 1 do
      CheckUtf8(Abs(d2[j] - AxpyD(pointer(d1), pointer(xs), n + 16, 7, j)) <= 1e-4,
        'float axpy %', [j]);
    CheckUtf8(d2[n] = 12345, 'float axpy: nothing beyond the row', []);
    g := copy(d2);
    InferAxpyRowsF32(pointer(d1), pointer(xs), (n + 16) * SizeOf(single), 0, n,
      pointer(d2));
    CheckUtf8(SameBits(pointer(g), pointer(d2), n + 1),
      'float axpy: no key, nothing written', []);
  end;
  for nb := 0 to 9 do
  begin
    w := RandomQ8(4, nb * 32, 7 + nb);
    x := RandomQ8(1, nb * 32, 99 + nb);
    SetLength(s1, nb * 4 + 1);
    SetLength(s2, nb * 4 + 1);
    InferQ8BlockDots(pointer(w), pointer(x), nb, pointer(s1));
    InferQ8BlockDotsPascal(pointer(w), pointer(x), nb, pointer(s2));
    CheckUtf8(CompareMem(pointer(s1), pointer(s2), nb * 4), '1-row kernel, % blocks', [nb]);
    InferQ8BlockDots4(pointer(w), pointer(x), nb, pointer(s1),
      nb * SizeOf(TInferBlockQ8_0));
    InferQ8BlockDots4Pascal(pointer(w), pointer(x), nb, pointer(s2),
      nb * SizeOf(TInferBlockQ8_0));
    CheckUtf8(CompareMem(pointer(s1), pointer(s2), nb * 16), '4-row kernel, % blocks', [nb]);
    SetLength(dx, nb + 1);
    for b := 0 to nb - 1 do
      dx[b] := InferHalfToSingle(PInferBlockQ8_0Array(pointer(x))^[b].d);
    if Assigned(InferQ8Linear4) then
    begin
      // the fused kernel against the reference arithmetic, row by row
      SetLength(acc, 4);
      SetLength(accRef, 4);
      for k := 0 to 3 do
      begin
        acc[k] := k - 1.5; // a bias
        accRef[k] := acc[k];
        for b := 0 to nb - 1 do
        begin
          wb := @PInferBlockQ8_0Array(pointer(w))^[k * nb + b];
          accRef[k] := accRef[k] + s2[b * 4 + k] * (InferHalfToSingle(wb^.d) * dx[b]);
        end;
      end;
      InferQ8Linear4(pointer(w), pointer(x), nb, pointer(dx),
        nb * SizeOf(TInferBlockQ8_0), pointer(acc));
      CheckUtf8(CompareMem(pointer(acc), pointer(accRef), 4 * SizeOf(double)),
        'fused kernel = reference arithmetic, % blocks', [nb]);
    end;
    if not Assigned(InferQ8DotF32x4x2) then
      continue;
    // the float kernel: two different activation rows, within float rounding
    // of the exact double sums (no bias); activations as the quantizer writes
    // them, -127 .. 127 (the AVX2 kernel relies on it)
    x := RandomQ8(2, nb * 32, 199 + nb);
    for b := 0 to nb * 2 - 1 do
      for j := 0 to 31 do
        if PInferBlockQ8_0Array(pointer(x))^[b].qs[j] = -128 then
          PInferBlockQ8_0Array(pointer(x))^[b].qs[j] := -127;
    SetLength(dxs, nb * 2 + 1);
    for b := 0 to nb * 2 - 1 do
      dxs[b] := InferHalfToSingle(PInferBlockQ8_0Array(pointer(x))^[b].d);
    SetLength(out8, 8);
    InferQ8DotF32x4x2(pointer(w), pointer(x),
      @PInferBlockQ8_0Array(pointer(x))^[nb], nb, pointer(dxs), @dxs[nb],
      nb * SizeOf(TInferBlockQ8_0), pointer(out8));
    SetLength(accRef, 8);
    SetLength(magn, 8);
    for r := 0 to 1 do
    begin
      InferQ8BlockDots4Pascal(pointer(w), @PInferBlockQ8_0Array(pointer(x))^[r * nb],
        nb, pointer(s2), nb * SizeOf(TInferBlockQ8_0));
      for k := 0 to 3 do
      begin
        accRef[r * 4 + k] := 0;
        magn[r * 4 + k] := 0;
        for b := 0 to nb - 1 do
        begin
          wb := @PInferBlockQ8_0Array(pointer(w))^[k * nb + b];
          a8 := s2[b * 4 + k] * (InferHalfToSingle(wb^.d) * dxs[r * nb + b]);
          accRef[r * 4 + k] := accRef[r * 4 + k] + a8;
          magn[r * 4 + k] := magn[r * 4 + k] + Abs(a8);
        end;
      end;
    end;
    for k := 0 to 7 do
      CheckUtf8(Abs(out8[k] - accRef[k]) <= 1e-5 * (magn[k] + 1),
        'float kernel output %, % blocks: % <> %', [k, nb, out8[k], accRef[k]]);
  end;
end;

procedure TTestInferFast.QuantizerKMatchesPascal;
const
  NB = 5;
  BAD: array[0..2] of cardinal = ($7fc00000, $7f800000, $ff800000);
  // the last magnitude with a zero block, and its neighbours
  THRESHOLD = $02FE0000;
var
  c, j, n: PtrInt;
  xs: TSingleDynArray;
  q1, q2: RawByteString;
  blk: PInferBlockQ8_KArray;
  msg: string;
begin
  if InferQ8KernelName <> 'pascal' then
    Check(Assigned(InferQ8KQuantizeRow), 'this CPU has a K quantizer');
  for c := 0 to 60 do
  begin
    Fill(xs, NB * 256, 1700 + c, 10);
    case c of
      0:
        for j := 256 to 511 do
          xs[j] := 0;
      1:
        for j := 0 to high(xs) do
          xs[j] := xs[j] * 1e-39; // denormals: zero blocks
      2:
        for j := 0 to high(xs) do
          xs[j] := xs[j] * 3e37;
      3, 4:
        // -127 / m = -1 or 1: halves, ties to even
        for j := 0 to high(xs) do
          if j and 255 = 200 then
            xs[j] := 127 - 254 * (c - 3)
          else
            xs[j] := (j and 127) - 63.5;
      5..44:
        // the largest magnitude twice, of both signs: the first one decides;
        // over every lane and several vectors
        for j := 0 to NB - 1 do
        begin
          n := (c - 5) * 5 + j;
          xs[j * 256 + n] := 20 - 40 * (c and 1);
          xs[j * 256 + n + 1 + j * 11] := -xs[j * 256 + n];
        end;
      45..51:
        // block 1 around the zero threshold
        for j := 256 to 511 do
          if j = 300 then
            PCardinal(@xs[j])^ := THRESHOLD + cardinal(c - 48)
          else
            xs[j] := 0;
    end;
    // one block more than asked for: it must stay untouched
    SetLength(q1, (NB + 1) * SizeOf(TInferBlockQ8_K));
    FillCharFast(pointer(q1)^, length(q1), $AA);
    SetLength(q2, length(q1));
    FillCharFast(pointer(q2)^, length(q2), $AA);
    InferQuantizeRowQ8_K(pointer(xs), length(xs), pointer(q1));
    InferQuantizeRowQ8_KPascal(pointer(xs), length(xs), pointer(q2));
    CheckUtf8(q1 = q2, 'K quantizer = Pascal, case %', [c]);
    if Assigned(InferQ8KQuantizeRow) then
    begin
      // the kernel itself: InferQuantizeRowQ8_K hides a row it refuses
      FillCharFast(pointer(q1)^, length(q1), $AA);
      n := InferQ8KQuantizeRow(pointer(xs), NB, pointer(q1));
      CheckEqual(n, 0, 'K quantizer kernel status');
      CheckUtf8(q1 = q2, 'K quantizer kernel = Pascal, case %', [c]);
    end;
    blk := pointer(q1);
    if (c >= 5) and (c <= 44) then
      CheckEqual(blk^[0].qs[(c - 5) * 5], -127, 'the first largest gives -127')
    else if (c >= 45) and (c <= 51) then
      CheckEqual(blk^[1].qs[44], -127 * ord(c > 48), 'K quantizer: zero threshold');
  end;
  for c := 0 to high(BAD) do
  begin
    Fill(xs, NB * 256, 1800, 10);
    PCardinal(@xs[3 * 256 + 17 + c * 100])^ := BAD[c];
    if Assigned(InferQ8KQuantizeRow) then
    begin
      // bad in block 3: status 1 + 3, nothing written for it or after it
      InferQuantizeRowQ8_KPascal(pointer(xs), 3 * 256, pointer(q2));
      FillCharFast(pointer(q1)^, length(q1), $AA);
      n := InferQ8KQuantizeRow(pointer(xs), NB, pointer(q1));
      CheckEqual(n, 4, 'K quantizer status');
      CheckUtf8(CompareMem(pointer(q1), pointer(q2), 3 * SizeOf(TInferBlockQ8_K)),
        'K quantizer: the blocks before the bad one', []);
      for j := 3 * SizeOf(TInferBlockQ8_K) to length(q1) - 1 do
        if q1[j + 1] <> #$AA then
        begin
          CheckUtf8(false, 'K quantizer wrote byte % after the bad block', [j]);
          break;
        end;
    end;
    msg := '';
    try
      InferQuantizeRowQ8_K(pointer(xs), length(xs), pointer(q1));
    except
      on E: EInferError do
        msg := E.Message;
    end;
    CheckUtf8(Pos(IntToStr(3 * 256 + 17 + c * 100), msg) > 0,
      'K quantizer names the position: %', [msg]);
  end;
end;

procedure TTestInferFast.LinearIsBitIdentical;
const
  SHAPES: array[0..5, 0..2] of integer = (
    (1, 32, 1), (3, 64, 5), (7, 96, 17), (37, 256, 33), (64, 1024, 100),
    (5, 4096, 64));
var
  i: PtrInt;
  x, wf, bias, y1, y2: TSingleDynArray;
  wq: RawByteString;
  rows, nin, nout: integer;
begin
  for i := 0 to high(SHAPES) do
  begin
    rows := SHAPES[i, 0];
    nin := SHAPES[i, 1];
    nout := SHAPES[i, 2];
    Fill(x, rows * nin, 11 + i, 3);
    Fill(wf, nout * nin, 23 + i, 0.5);
    Fill(bias, nout, 31 + i, 1);
    wq := RandomQ8(nout, nin, 41 + i);
    SetLength(y1, rows * nout);
    SetLength(y2, rows * nout);
    fRef.Linear(pointer(x), rows, nin, InferWeight(pointer(wf), idtF32), nout,
      pointer(bias), pointer(y1));
    fExact.Linear(pointer(x), rows, nin, InferWeight(pointer(wf), idtF32), nout,
      pointer(bias), pointer(y2));
    CheckUtf8(SameBits(pointer(y1), pointer(y2), rows * nout), 'F32 % x % x %',
      [rows, nin, nout]);
    fRef.Linear(pointer(x), rows, nin, InferWeight(pointer(wq), idtQ8_0), nout,
      pointer(bias), pointer(y1));
    fExact.Linear(pointer(x), rows, nin, InferWeight(pointer(wq), idtQ8_0), nout,
      pointer(bias), pointer(y2));
    CheckUtf8(SameBits(pointer(y1), pointer(y2), rows * nout), 'Q8_0 % x % x %',
      [rows, nin, nout]);
    // without bias, too
    fRef.Linear(pointer(x), rows, nin, InferWeight(pointer(wq), idtQ8_0), nout,
      nil, pointer(y1));
    fExact.Linear(pointer(x), rows, nin, InferWeight(pointer(wq), idtQ8_0), nout,
      nil, pointer(y2));
    CheckUtf8(SameBits(pointer(y1), pointer(y2), rows * nout), 'Q8_0 no bias % x % x %',
      [rows, nin, nout]);
  end;
end;

/// random K-quant rows: every bit pattern of the quants and scales, finite
// half-float scales of both signs
function RandomK(aType: TInferDType; aOut, aIn: PtrInt; aSeed: cardinal): RawByteString;
var
  i, b, nb, size: PtrInt;
  p: PByteArray;
begin
  size := INFER_DTYPE_SIZE[aType];
  nb := aOut * (aIn div 256);
  SetLength(result, nb * size);
  p := pointer(result);
  for i := 0 to nb * size - 1 do
  begin
    aSeed := aSeed * 1103515245 + 12345;
    p^[i] := aSeed shr 24;
  end;
  for b := 0 to nb - 1 do
  begin
    aSeed := aSeed * 1103515245 + 12345;
    if aType = idtQ4_K then
    begin
      PInferBlockQ4_K(@p^[b * size])^.d :=
        InferSingleToHalf(((aSeed shr 8) and 1023) / 65536 + 1e-4);
      PInferBlockQ4_K(@p^[b * size])^.dmin :=
        InferSingleToHalf(((aSeed shr 18) and 1023) / 131072);
    end
    else
      PInferBlockQ6_K(@p^[b * size])^.d :=
        InferSingleToHalf((integer((aSeed shr 8) and 1023) - 512) / 65536 + 1e-4);
  end;
end;

procedure TTestInferFast.KernelKX4MatchesReference;
const
  TYPES: array[0..1] of TInferDType = (idtQ4_K, idtQ6_K);
var
  t, nb, r: PtrInt;
  x: TSingleDynArray;
  xk: array of TInferBlockQ8_K;
  u: array of TInferBlockKUnpacked;
  wq: RawByteString;
  acc: array[0..3] of double;
  ref: double;
begin
  if not Assigned(InferKDotX4) then
  begin
    Check(InferQ8KernelName <> 'avx2', 'AVX2 has a four-row K kernel');
    exit;
  end;
  for t := 0 to high(TYPES) do
    for nb := 1 to 9 do
    begin
      Fill(x, 4 * nb * 256, 1900 + nb, 3);
      SetLength(xk, 4 * nb);
      InferQuantizeRowQ8_K(pointer(x), length(x), pointer(xk));
      wq := RandomK(TYPES[t], 1, nb * 256, 1950 + nb + 20 * t);
      SetLength(u, nb);
      InferKUnpack(pointer(wq), TYPES[t], nb, pointer(u));
      for r := 0 to 3 do
        acc[r] := 0;
      InferKDotX4(pointer(u), pointer(xk), nb, @acc, nb * SizeOf(TInferBlockQ8_K));
      for r := 0 to 3 do
      begin
        if TYPES[t] = idtQ4_K then
          ref := InferDotQ4K(pointer(wq), @xk[r * nb], nb)
        else
          ref := InferDotQ6K(pointer(wq), @xk[r * nb], nb);
        CheckUtf8(PInt64(@acc[r])^ = PInt64(@ref)^, '% x4, % blocks, row %: % <> %',
          [INFER_DTYPE_NAME[TYPES[t]], nb, r, acc[r], ref]);
      end;
    end;
end;

procedure TTestInferFast.KernelKGroupsMatchReference;
const
  TYPES: array[0..1] of TInferDType = (idtQ4_K, idtQ6_K);
var
  t, nb, r, full: PtrInt;
  x: TSingleDynArray;
  xk: array of TInferBlockQ8_K;
  xg: array of TInferBlockXGroup;
  u: array of TInferBlockKGroup;
  wq: RawByteString;
  kernel: TInferKGroupX4;
  acc: array[0..3] of double;
  ref: double;
begin
  CheckEqual(ord(Assigned(InferQ4KGroupX4)), ord(InferQ8KernelName = 'avx2'),
    'every AVX2 CPU has the Q4_K group kernel');
  {$ifdef CPUX64}
  CheckEqual(ord(Assigned(InferQ6KGroupX4)), ord((InferQ8KernelName = 'avx2') and
    (cfAVXVNNI in CpuFeatures)), 'Q6_K group kernel with AVX-VNNI');
  {$endif CPUX64}
  AddConsole('K group kernels: Q4_K %, Q6_K %', [BOOL_STR[Assigned(InferQ4KGroupX4)],
    BOOL_STR[Assigned(InferQ6KGroupX4)]]);
  for t := 0 to high(TYPES) do
  begin
    if TYPES[t] = idtQ4_K then
      kernel := InferQ4KGroupX4
    else
      kernel := InferQ6KGroupX4;
    if not Assigned(kernel) then
      continue;
    for full := 0 to 1 do // 1: large quants and group scales, all of one sign
      for nb := 1 to 9 do
      begin
        Fill(x, 4 * nb * 256, 2100 + nb, 3);
        if full = 1 then
          for r := 0 to high(x) do
            x[r] := 3; // every activation quant -127
        SetLength(xk, 4 * nb);
        InferQuantizeRowQ8_K(pointer(x), length(x), pointer(xk));
        SetLength(xg, 4 * nb);
        InferKGroupRow(pointer(xk), 4 * nb, pointer(xg));
        wq := RandomK(TYPES[t], 1, nb * 256, 2150 + nb + 20 * t);
        if full = 1 then
          for r := 0 to nb - 1 do
            if TYPES[t] = idtQ4_K then // all but d and dmin, or but d
              FillCharFast(PByteArray(wq)^[r * INFER_DTYPE_SIZE[idtQ4_K] + 4],
                INFER_DTYPE_SIZE[idtQ4_K] - 4, 255)
            else
              FillCharFast(PByteArray(wq)^[r * INFER_DTYPE_SIZE[idtQ6_K]],
                INFER_DTYPE_SIZE[idtQ6_K] - 2, 127);
        SetLength(u, nb);
        InferKGroupUnpack(pointer(wq), TYPES[t], nb, pointer(u));
        for r := 0 to 3 do
          acc[r] := 0;
        kernel(pointer(u), pointer(xg), nb, @acc, nb * SizeOf(TInferBlockXGroup));
        for r := 0 to 3 do
        begin
          if TYPES[t] = idtQ4_K then
            ref := InferDotQ4K(pointer(wq), @xk[r * nb], nb)
          else
            ref := InferDotQ6K(pointer(wq), @xk[r * nb], nb);
          CheckUtf8(PInt64(@acc[r])^ = PInt64(@ref)^, '% group x4, % blocks, row %: % <> %',
            [INFER_DTYPE_NAME[TYPES[t]], nb, r, acc[r], ref]);
        end;
      end;
  end;
end;

procedure TTestInferFast.KernelKRowsMatchReference;
const
  TYPES: array[0..1] of TInferDType = (idtQ4_K, idtQ6_K);
  COUNTS: array[0..6] of integer = (1, 2, 3, 15, 16, 17, 35);
var
  t, c, nb, n1, r, k, size, stride: PtrInt;
  x: TSingleDynArray;
  xk, xp: array of TInferBlockQ8_K;
  u: array of TInferBlockKPanel;
  wq, w: RawByteString;
  acc: array[0..3] of double;
  acc16: array[0..15] of double;
  ref: array[0..15] of double; // activation row, weight row
  k4: TInferKDotRows4;
begin
  if InferQ8KernelName = 'neon-dotprod' then
    Check(Assigned(InferQ4KDotRows4) and Assigned(InferQ6KDotRows4),
      'SDOT has a four-output K kernel');
  CheckEqual(ord(Assigned(InferKPanel4x4)), ord(Assigned(InferKPanelUnpack)));
  AddConsole('four-output K kernel: %, K panels: %',
    [BOOL_STR[Assigned(InferQ4KDotRows4)], BOOL_STR[Assigned(InferKPanel4x4)]]);
  for t := 0 to high(TYPES) do
    for c := 0 to high(COUNTS) do
    begin
      nb := COUNTS[c];
      size := INFER_DTYPE_SIZE[TYPES[t]];
      if TYPES[t] = idtQ4_K then
        k4 := InferQ4KDotRows4
      else
        k4 := InferQ6KDotRows4;
      Fill(x, 4 * nb * 256, 2100 + nb, 3);
      SetLength(xk, 4 * nb);
      InferQuantizeRowQ8_K(pointer(x), length(x), pointer(xk));
      wq := RandomK(TYPES[t], 4, nb * 256, 2150 + nb + 40 * t);
      for r := 0 to 3 do
        for k := 0 to 3 do
          if TYPES[t] = idtQ4_K then
            ref[r * 4 + k] := InferDotQ4K(@PByteArray(wq)^[k * nb * size], @xk[r * nb], nb)
          else
            ref[r * 4 + k] := InferDotQ6K(@PByteArray(wq)^[k * nb * size], @xk[r * nb], nb);
      if Assigned(k4) then
      begin
        // the rows apart: nothing but aWStride may lead from one to the next
        stride := nb * size + 6;
        SetLength(w, 4 * stride);
        FillCharFast(pointer(w)^, length(w), 255);
        for k := 0 to 3 do
          MoveFast(PByteArray(wq)^[k * nb * size], PByteArray(w)^[k * stride], nb * size);
        for r := 0 to 3 do
        begin
          FillCharFast(acc, SizeOf(acc), 0);
          n1 := nb shr 1 * (r and 1); // odd rows in two calls
          k4(pointer(w), @xk[r * nb], n1, stride, @acc);
          k4(@PByteArray(w)^[n1 * size], @xk[r * nb + n1], nb - n1, stride, @acc);
          for k := 0 to 3 do
            CheckUtf8(PInt64(@acc[k])^ = PInt64(@ref[r * 4 + k])^,
              '% rows4, % blocks, row % output %: % <> %',
              [INFER_DTYPE_NAME[TYPES[t]], nb, r, k, acc[k], ref[r * 4 + k]]);
        end;
      end;
      if Assigned(InferKPanel4x4) then
      begin
        xp := copy(xk);
        InferKPanelPair(@xp[0], @xp[nb], nb);
        InferKPanelPair(@xp[2 * nb], @xp[3 * nb], nb);
        SetLength(u, nb);
        FillCharFast(pointer(u)^, nb * SizeOf(u[0]), 255); // all of it unpacked
        for k := 0 to 3 do
          InferKPanelUnpack(@PByteArray(wq)^[k * nb * size], TYPES[t], nb, k, pointer(u));
        FillCharFast(acc16, SizeOf(acc16), 0);
        n1 := nb shr 1;
        InferKPanel4x4(pointer(u), pointer(xp), n1, @acc16,
          nb * SizeOf(TInferBlockQ8_K), ord(TYPES[t] = idtQ6_K));
        InferKPanel4x4(@u[n1], @xp[n1], nb - n1, @acc16,
          nb * SizeOf(TInferBlockQ8_K), ord(TYPES[t] = idtQ6_K));
        for r := 0 to 15 do
          CheckUtf8(PInt64(@acc16[r])^ = PInt64(@ref[r])^,
            '% panel, % blocks, row % output %: % <> %',
            [INFER_DTYPE_NAME[TYPES[t]], nb, r shr 2, r and 3, acc16[r], ref[r]]);
      end;
    end;
end;

procedure TTestInferFast.LinearKMatchesReference;
const
  // rows, in, out: partial tiles, several super-blocks
  // 513 blocks of 256: beyond the 512 the dot product takes at a time, in two
  // rows (the two-row kernel crosses that limit too)
  // 20 and 33 blocks: beyond the 16 unpacked at a time, 71 and 130 rows beyond
  // the 64 of one pass, with rows left over from the four-row kernel - at 2
  // blocks the row unpacked for the first pass serves the second too
  // 517 rows: beyond the 512 of one pass of LinearKGroups; the last two stay
  // below the threshold of the pool, with buffers of their own
  SHAPES: array[0..11, 0..2] of integer = (
    (1, 256, 1), (3, 512, 17), (37, 1024, 33), (5, 3072, 20), (64, 256, 40),
    (2, 513 * 256, 2), (71, 20 * 256, 3), (130, 33 * 256, 2),
    (71, 512, 3), (517, 5 * 256, 18), (5, 256, 3), (6, 5 * 256, 4));
var
  i, k, v, r, o, rows, nin, nout, nb: PtrInt;
  mine, pascal: TIntegerDynArray;
  xk, xk2: array of TInferBlockQ8_K;
  x, x2, bias, y1, y2, y3, wf: TSingleDynArray;
  wq: RawByteString;
  kind: TInferDType;
  cmp: TInferCompare;
  k2: TInferKSums2;
  g4, g6: TInferKGroupX4;
begin
  for k := 0 to 1 do
  begin
    if k = 0 then
      kind := idtQ4_K
    else
      kind := idtQ6_K;
    for i := 0 to high(SHAPES) do
    begin
      rows := SHAPES[i, 0];
      nin := SHAPES[i, 1];
      nout := SHAPES[i, 2];
      Fill(x, rows * nin, 311 + i, 3);
      Fill(bias, nout, 331 + i, 1);
      wq := RandomK(kind, nout, nin, 341 + i + 100 * k);
      SetLength(y1, rows * nout);
      SetLength(y2, rows * nout);
      SetLength(y3, rows * nout);
      fRef.Linear(pointer(x), rows, nin, InferWeight(pointer(wq), kind), nout,
        pointer(bias), pointer(y1));
      fExact.Linear(pointer(x), rows, nin, InferWeight(pointer(wq), kind), nout,
        pointer(bias), pointer(y2));
      CheckUtf8(SameBits(pointer(y1), pointer(y2), rows * nout), '% exact % x % x %',
        [INFER_DTYPE_NAME[kind], rows, nin, nout]);
      fFast.Linear(pointer(x), rows, nin, InferWeight(pointer(wq), kind), nout,
        pointer(bias), pointer(y3));
      // the fast backend computes K-quants in the exact arithmetic too
      CheckUtf8(SameBits(pointer(y3), pointer(y1), rows * nout),
        '% fast % x % x %', [INFER_DTYPE_NAME[kind], rows, nin, nout]);
      // the same as on a CPU without AVX-VNNI (v = 0) and without any group
      // kernel (v = 1)
      g4 := InferQ4KGroupX4;
      g6 := InferQ6KGroupX4;
      if Assigned(g4) then
      try
        InferQ6KGroupX4 := nil;
        InferQ4KGroupX4 := InferQ4KGroupX4NoVnni;
        for v := 0 to 1 do
        begin
          FillCharFast(pointer(y3)^, rows * nout * SizeOf(single), 0);
          fFast.Linear(pointer(x), rows, nin, InferWeight(pointer(wq), kind), nout,
            pointer(bias), pointer(y3));
          CheckUtf8(SameBits(pointer(y3), pointer(y1), rows * nout),
            '% without group kernels (%) % x % x %',
            [INFER_DTYPE_NAME[kind], v, rows, nin, nout]);
          InferQ4KGroupX4 := nil;
        end;
      finally
        InferQ4KGroupX4 := g4;
        InferQ6KGroupX4 := g6;
      end;
      // the kernel of this CPU (NEON, AVX2) gives the ints of the Pascal one
      nb := nin div 256;
      SetLength(xk, nb);
      InferQuantizeRowQ8_K(pointer(x), nin, pointer(xk));
      SetLength(mine, nb * 2);
      SetLength(pascal, nb * 2);
      if kind = idtQ4_K then
      begin
        InferQ4KSums(pointer(wq), pointer(xk), nb, pointer(mine));
        InferQ4KSumsPascal(pointer(wq), pointer(xk), nb, pointer(pascal));
      end
      else
      begin
        InferQ6KSums(pointer(wq), pointer(xk), nb, pointer(mine));
        InferQ6KSumsPascal(pointer(wq), pointer(xk), nb, pointer(pascal));
      end;
      CheckUtf8(CompareMem(pointer(mine), pointer(pascal), nb * 2 * SizeOf(integer)),
        '% kernel (%) = Pascal, % blocks', [INFER_DTYPE_NAME[kind],
        InferQ8KernelName, nb]);
      if kind = idtQ4_K then
        k2 := InferQ4KSums2
      else
        k2 := InferQ6KSums2;
      if Assigned(k2) then
      begin
        // the fused kernel for two activation rows = the Pascal one
        SetLength(xk2, nb * 2);
        InferQuantizeRowQ8_K(pointer(x), nin, pointer(xk2));
        Fill(x2, nin, 351 + i, 3);
        InferQuantizeRowQ8_K(pointer(x2), nin, @xk2[nb]);
        SetLength(mine, nb * 4);
        SetLength(pascal, nb * 4);
        k2(pointer(wq), pointer(xk2), nb, pointer(mine), nb * SizeOf(TInferBlockQ8_K));
        if kind = idtQ4_K then
          InferQ4KSums2Pascal(pointer(wq), pointer(xk2), nb, pointer(pascal),
            nb * SizeOf(TInferBlockQ8_K))
        else
          InferQ6KSums2Pascal(pointer(wq), pointer(xk2), nb, pointer(pascal),
            nb * SizeOf(TInferBlockQ8_K));
        CheckUtf8(CompareMem(pointer(mine), pointer(pascal), nb * 4 * SizeOf(integer)),
          '% two-row kernel (%) = Pascal, % blocks', [INFER_DTYPE_NAME[kind],
          InferQ8KernelName, nb]);
      end;
      // independent of the block sums: F32 on the dequantized weights, apart
      // only by the rounding of the activations to Q8_K
      SetLength(wf, nout * nin);
      for o := 0 to nout - 1 do
        InferRowToF32(pointer(wq), kind, o, nin, @wf[o * nin]);
      fRef.Linear(pointer(x), rows, nin, InferWeight(pointer(wf), idtF32), nout,
        pointer(bias), pointer(y3));
      // (random weights: outputs in the thousands, so a direction, not a bound)
      cmp := InferCompare(pointer(y1), pointer(y3), rows * nout, 0.05, 0.02);
      CheckUtf8(cmp.Cosine > 0.9999,
        '% against F32 of its dequantized weights, % x % x %: %',
        [INFER_DTYPE_NAME[kind], rows, nin, nout, InferCompareText(cmp)]);
    end;
  end;
  r := 0; // shapes with a partial block are refused
  try
    fFast.Linear(pointer(x), 1, 300, InferWeight(pointer(wq), idtQ6_K), 1, nil,
      pointer(y1));
  except
    on EInferError do
      r := 1;
  end;
  Check(r = 1, 'K-quants need whole blocks of 256');
end;

procedure TTestInferFast.LinearOneRowSplits;
const
  THREADS: array[0..3] of integer = (2, 3, 7, 24);
  // 64 x 1024 is the smallest one on the pool
  OUTS: array[0..6] of integer = (64, 65, 100, 384, 1000, 1024, 1041);
  INS = 1024;
var
  t, o, k: PtrInt;
  x, y1, y2: TSingleDynArray;
  wq: RawByteString;
  w: TInferWeight;
  be: TInferCpuFastBackend;
begin
  Fill(x, INS, 2301, 3);
  for t := 0 to high(THREADS) do
  begin
    be := TInferCpuFastBackend.Create(THREADS[t]);
    try
      be.Exact := true;
      for o := 0 to high(OUTS) do
        for k := 0 to 1 do
        begin
          if k = 0 then
          begin
            wq := RandomK(idtQ4_K, OUTS[o], INS, 2311 + o);
            w := InferWeight(pointer(wq), idtQ4_K);
          end
          else
          begin
            wq := RandomQ8(OUTS[o], INS, 2321 + o);
            w := InferWeight(pointer(wq), idtQ8_0);
          end;
          SetLength(y1, OUTS[o]);
          Fill(y2, OUTS[o] + 1, 2331, 1); // what was there must go
          y2[OUTS[o]] := 12345;
          fRef.Linear(pointer(x), 1, INS, w, OUTS[o], nil, pointer(y1));
          be.Linear(pointer(x), 1, INS, w, OUTS[o], nil, pointer(y2));
          CheckUtf8(SameBits(pointer(y1), pointer(y2), OUTS[o]),
            '% one row x % on % threads',
            [INFER_DTYPE_NAME[w.DType], OUTS[o], THREADS[t]]);
          CheckUtf8(y2[OUTS[o]] = 12345, 'nothing behind the % outputs', [OUTS[o]]);
        end;
    finally
      be.Free;
    end;
  end;
end;

procedure TTestInferFast.LinearQ4MatchesReference;
const
  // rows, in, out: partial tiles, and 4352 inputs = 136 blocks per row, beyond
  // the tile buffer on the stack
  SHAPES: array[0..5, 0..2] of integer = (
    (1, 32, 1), (3, 96, 17), (37, 256, 33), (64, 1024, 100), (5, 3072, 48),
    (2, 4352, 20));
var
  i, j, rows, nin, nout: PtrInt;
  x, bias, y1, y2, y3: TSingleDynArray;
  wq: RawByteString;
  e: double;
  q4: array[0..15] of TInferBlockQ4_0;
  q8, q8b: array[0..15] of TInferBlockQ8_0;
  ok: boolean;
begin
  // the unpacking every Q4_0 path shares, against its definition: all 256 bytes
  for i := 0 to 15 do
  begin
    q4[i].d := i * 7 + 1;
    for j := 0 to 15 do
      q4[i].qs[j] := i * 16 + j;
  end;
  InferQ4ToQ8(@q4, 16, @q8);
  ok := true;
  for i := 0 to 15 do
  begin
    if q8[i].d <> q4[i].d then
      ok := false;
    for j := 0 to 15 do
      if (q8[i].qs[j] <> (q4[i].qs[j] and 15) - 8) or
         (q8[i].qs[j + 16] <> (q4[i].qs[j] shr 4) - 8) then
        ok := false;
  end;
  Check(ok, 'InferQ4ToQ8 = q - 8 for all 256 bytes');
  if Assigned(InferQ4Unpack) then
  begin
    FillCharFast(q8, SizeOf(q8), 0);
    InferQ4Unpack(@q4, 16, @q8);
    InferQ4ToQ8(@q4, 16, @q8b);
    Check(CompareMem(@q8, @q8b, SizeOf(q8)), 'Q4_0 unpack kernel = Pascal');
  end;
  for i := 0 to high(SHAPES) do
  begin
    rows := SHAPES[i, 0];
    nin := SHAPES[i, 1];
    nout := SHAPES[i, 2];
    Fill(x, rows * nin, 211 + i, 3);
    Fill(bias, nout, 231 + i, 1);
    wq := RandomQ4(nout, nin, 241 + i);
    SetLength(y1, rows * nout);
    SetLength(y2, rows * nout);
    SetLength(y3, rows * nout);
    fRef.Linear(pointer(x), rows, nin, InferWeight(pointer(wq), idtQ4_0), nout,
      pointer(bias), pointer(y1));
    fExact.Linear(pointer(x), rows, nin, InferWeight(pointer(wq), idtQ4_0), nout,
      pointer(bias), pointer(y2));
    CheckUtf8(SameBits(pointer(y1), pointer(y2), rows * nout), 'Q4_0 exact % x % x %',
      [rows, nin, nout]);
    fFast.Linear(pointer(x), rows, nin, InferWeight(pointer(wq), idtQ4_0), nout,
      nil, pointer(y3));
    fRef.Linear(pointer(x), rows, nin, InferWeight(pointer(wq), idtQ4_0), nout,
      nil, pointer(y1));
    e := RelError(pointer(y3), pointer(y1), rows * nout);
    CheckUtf8(e <= 2e-6, 'Q4_0 float % x % x %: relative error %', [rows, nin, nout, e]);
  end;
end;

procedure TTestInferFast.LinearQ5MatchesReference;
const
  // rows, in, out: partial tiles, 896 inputs (Qwen2.5-0.5B: no multiple of
  // 256), and 4352 inputs = 136 blocks per row, beyond the tile buffer on the
  // stack
  SHAPES: array[0..5, 0..2] of integer = (
    (1, 32, 1), (3, 96, 17), (37, 896, 33), (64, 1024, 100), (1, 896, 70),
    (2, 4352, 20));
var
  i, j, k, rows, nin, nout: PtrInt;
  x, bias, y1, y2, y3, row: TSingleDynArray;
  wq: RawByteString;
  e: double;
  q5: array[0..15] of TInferBlockQ5_0;
  q8, q8b: array[0..15] of TInferBlockQ8_0;
  qh: cardinal;
  ok: boolean;
begin
  // the unpacking against the definition of a Q5_0 value: every byte value
  // in the nibbles, every fifth bit set and clear
  for i := 0 to 15 do
  begin
    q5[i].d := i * 7 + 1;
    for j := 0 to 15 do
      q5[i].qs[j] := i * 16 + j;
    qh := cardinal(i) * 2654435761 xor $A5A5A5A5;
    if i = 0 then
      qh := 0
    else if i = 1 then
      qh := $FFFFFFFF;
    for j := 0 to 3 do
      q5[i].qh[j] := (qh shr (j * 8)) and 255;
  end;
  InferQ5ToQ8(@q5, 16, @q8);
  ok := true;
  SetLength(row, 32);
  for i := 0 to 15 do
  begin
    if q8[i].d <> q5[i].d then
      ok := false;
    qh := q5[i].qh[0] or (cardinal(q5[i].qh[1]) shl 8) or
      (cardinal(q5[i].qh[2]) shl 16) or (cardinal(q5[i].qh[3]) shl 24);
    for k := 0 to 31 do
    begin
      if k < 16 then
        j := q5[i].qs[k] and 15
      else
        j := q5[i].qs[k - 16] shr 4;
      j := j + PtrInt((qh shr k) and 1) * 16 - 16;
      if q8[i].qs[k] <> j then
        ok := false;
    end;
    // and the dequantization: d * (q - 16) per value
    InferRowToF32(@q5, idtQ5_0, i, 32, pointer(row));
    for k := 0 to 31 do
      if row[k] <> InferHalfToSingle(q5[i].d) * q8[i].qs[k] then
        ok := false;
  end;
  Check(ok, 'InferQ5ToQ8 and InferRowToF32 = d * (q - 16) for all values');
  // the unpacking kernel of this CPU (backlog B16) gives the same bytes
  if Assigned(InferQ5Unpack) then
  begin
    FillCharFast(q8b, SizeOf(q8b), 0);
    InferQ5Unpack(@q5, 16, @q8b);
    Check(CompareMem(@q8, @q8b, SizeOf(q8)), 'Q5_0 unpack kernel = Pascal');
  end;
  for i := 0 to high(SHAPES) do
  begin
    rows := SHAPES[i, 0];
    nin := SHAPES[i, 1];
    nout := SHAPES[i, 2];
    Fill(x, rows * nin, 311 + i, 3);
    Fill(bias, nout, 331 + i, 1);
    wq := RandomQ5(nout, nin, 341 + i);
    SetLength(y1, rows * nout);
    SetLength(y2, rows * nout);
    SetLength(y3, rows * nout);
    fRef.Linear(pointer(x), rows, nin, InferWeight(pointer(wq), idtQ5_0), nout,
      pointer(bias), pointer(y1));
    fExact.Linear(pointer(x), rows, nin, InferWeight(pointer(wq), idtQ5_0), nout,
      pointer(bias), pointer(y2));
    CheckUtf8(SameBits(pointer(y1), pointer(y2), rows * nout), 'Q5_0 exact % x % x %',
      [rows, nin, nout]);
    fFast.Linear(pointer(x), rows, nin, InferWeight(pointer(wq), idtQ5_0), nout,
      nil, pointer(y3));
    fRef.Linear(pointer(x), rows, nin, InferWeight(pointer(wq), idtQ5_0), nout,
      nil, pointer(y1));
    e := RelError(pointer(y3), pointer(y1), rows * nout);
    CheckUtf8(e <= 2e-6, 'Q5_0 float % x % x %: relative error %', [rows, nin, nout, e]);
  end;
end;

procedure TTestInferFast.LinearQ51MatchesReference;
const
  // rows, in, out: as LinearQ5MatchesReference (partial tiles, 896 inputs,
  // 136 blocks per row beyond the tile buffer on the stack)
  SHAPES: array[0..5, 0..2] of integer = (
    (1, 32, 1), (3, 96, 17), (37, 896, 33), (64, 1024, 100), (1, 896, 70),
    (2, 4352, 20));
var
  i, j, k, b, r, o, rows, nin, nout: PtrInt;
  x, bias, y1, y2, y3, row, wf: TSingleDynArray;
  xq: array of TInferBlockQ8_0;
  wq: RawByteString;
  e, acc, worst: double;
  q51: array[0..15] of TInferBlockQ5_1;
  q8, q8b: array[0..15] of TInferBlockQ8_0;
  qh: cardinal;
  want: single;
  ok: boolean;
begin
  // the unpacking against the definition of a Q5_1 value: every byte value
  // in the nibbles, every fifth bit set and clear
  for i := 0 to 15 do
  begin
    q51[i].d := i * 7 + 1;
    q51[i].m := $3c00 + i * 37; // 1 and above
    if i and 1 <> 0 then
      q51[i].m := q51[i].m or $8000; // and below -1
    for j := 0 to 15 do
      q51[i].qs[j] := i * 16 + j;
    qh := cardinal(i) * 2654435761 xor $A5A5A5A5;
    if i = 0 then
      qh := 0
    else if i = 1 then
      qh := $FFFFFFFF;
    for j := 0 to 3 do
      q51[i].qh[j] := (qh shr (j * 8)) and 255;
  end;
  InferQ51ToQ8(@q51, 16, @q8);
  ok := true;
  SetLength(row, 32);
  for i := 0 to 15 do
  begin
    if q8[i].d <> q51[i].d then
      ok := false;
    qh := q51[i].qh[0] or (cardinal(q51[i].qh[1]) shl 8) or
      (cardinal(q51[i].qh[2]) shl 16) or (cardinal(q51[i].qh[3]) shl 24);
    for k := 0 to 31 do
    begin
      if k < 16 then
        j := q51[i].qs[k] and 15
      else
        j := q51[i].qs[k - 16] shr 4;
      j := j + PtrInt((qh shr k) and 1) * 16;
      if q8[i].qs[k] <> j then
        ok := false;
    end;
    // and the dequantization: d * q + m per value, rounded once to single
    InferRowToF32(@q51, idtQ5_1, i, 32, pointer(row));
    for k := 0 to 31 do
    begin
      want := InferHalfToSingle(q51[i].d) * q8[i].qs[k] + InferHalfToSingle(q51[i].m);
      if row[k] <> want then
        ok := false;
    end;
  end;
  Check(ok, 'InferQ51ToQ8 and InferRowToF32 = d * q + m for all values');
  // the unpacking kernel of this CPU (backlog B16) gives the same bytes
  if Assigned(InferQ51Unpack) then
  begin
    FillCharFast(q8b, SizeOf(q8b), 0);
    InferQ51Unpack(@q51, 16, @q8b);
    Check(CompareMem(@q8, @q8b, SizeOf(q8)), 'Q5_1 unpack kernel = Pascal');
  end;
  for i := 0 to high(SHAPES) do
  begin
    rows := SHAPES[i, 0];
    nin := SHAPES[i, 1];
    nout := SHAPES[i, 2];
    Fill(x, rows * nin, 511 + i, 3);
    Fill(bias, nout, 531 + i, 1);
    wq := RandomQ51(nout, nin, 541 + i);
    SetLength(y1, rows * nout);
    SetLength(y2, rows * nout);
    SetLength(y3, rows * nout);
    fRef.Linear(pointer(x), rows, nin, InferWeight(pointer(wq), idtQ5_1), nout,
      pointer(bias), pointer(y1));
    fExact.Linear(pointer(x), rows, nin, InferWeight(pointer(wq), idtQ5_1), nout,
      pointer(bias), pointer(y2));
    CheckUtf8(SameBits(pointer(y1), pointer(y2), rows * nout), 'Q5_1 exact % x % x %',
      [rows, nin, nout]);
    // the reference against the dequantized weights times the Q8_0
    // activations: the same sum in another order (a wrong m term would not be)
    SetLength(wf, nout * nin);
    for o := 0 to nout - 1 do
      InferRowToF32(pointer(wq), idtQ5_1, o, nin, @wf[o * nin]);
    SetLength(xq, nin shr 5);
    worst := 0;
    for r := 0 to rows - 1 do
    begin
      InferQuantizeRowQ8_0(@x[r * nin], nin, pointer(xq));
      for o := 0 to nout - 1 do
      begin
        acc := bias[o];
        for b := 0 to (nin shr 5) - 1 do
          for k := 0 to 31 do
            acc := acc + wf[o * nin + b * 32 + k] *
              (InferHalfToSingle(xq[b].d) * xq[b].qs[k]);
        e := abs(acc - y1[r * nout + o]) / (abs(acc) + 1);
        if e > worst then
          worst := e;
      end;
    end;
    CheckUtf8(worst <= 1e-5, 'Q5_1 reference % x % x % against the dequantized ' +
      'weights: %', [rows, nin, nout, worst]);
    fFast.Linear(pointer(x), rows, nin, InferWeight(pointer(wq), idtQ5_1), nout,
      nil, pointer(y3));
    fRef.Linear(pointer(x), rows, nin, InferWeight(pointer(wq), idtQ5_1), nout,
      nil, pointer(y1));
    e := RelError(pointer(y3), pointer(y1), rows * nout);
    CheckUtf8(e <= 2e-6, 'Q5_1 float % x % x %: relative error %', [rows, nin, nout, e]);
  end;
end;

procedure TTestInferFast.LinearMxfp4MatchesReference;
const
  // rows, in, out: partial tiles, 2880 inputs (gpt-oss-20b: 90 blocks, no
  // multiple of 256), 4352 inputs = 136 blocks, beyond the tile buffer on the
  // stack
  SHAPES: array[0..5, 0..2] of integer = (
    (1, 32, 1), (3, 96, 17), (37, 2880, 33), (64, 1024, 100), (1, 2880, 70),
    (2, 4352, 20));
  VALUES: array[0..15] of single = (
    0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6);
var
  i, j, k, e, rows, nin, nout: PtrInt;
  x, bias, y1, y2, y3, row: TSingleDynArray;
  wq: RawByteString;
  err, scale, want: double;
  mx: array[0..15] of TInferBlockMxfp4;
  q8, q8b: array[0..15] of TInferBlockQ8_0;
  half: array[byte] of word;
  ok, okRow, okKernel: boolean;
begin
  // the FP16 scale of each exponent as InferMxfp4ToQ8 writes it: the table a
  // kernel takes
  for e := 0 to 255 do
  begin
    mx[0].e := e;
    InferMxfp4ToQ8(@mx, 1, @q8);
    half[e] := q8[0].d;
  end;
  okKernel := true;
  // the unpacking against the definition of an MXFP4 value: every byte value
  // in the nibbles, every exponent - FP16 scale 2^(e - 128) in the exact
  // range, 0 outside it; the dequantization 2^(e - 127) times the E2M1 value
  ok := true;
  okRow := true;
  SetLength(row, 32);
  for e := 0 to 255 do
  begin
    for i := 0 to 15 do
    begin
      mx[i].e := e;
      for j := 0 to 15 do
        mx[i].qs[j] := i * 16 + j;
    end;
    InferMxfp4ToQ8(@mx, 16, @q8);
    if Assigned(InferMxfp4Unpack) then
    begin
      FillCharFast(q8b, SizeOf(q8b), 0);
      InferMxfp4Unpack(@mx, 16, @q8b, @half, @INFER_MXFP4_VALUES);
      if not CompareMem(@q8, @q8b, SizeOf(q8)) then
        okKernel := false;
    end;
    scale := Pow2(e - 128);
    for i := 0 to 15 do
    begin
      // FP16 holds 2^-24..2^15 exactly: e = 104..143 (not the constants
      // themselves, or a wrong constant would pass)
      if (e >= 104) and (e <= 143) then
      begin
        if InferHalfToSingle(q8[i].d) <> scale then
          ok := false;
      end
      else if q8[i].d <> 0 then
        ok := false;
      for k := 0 to 31 do
      begin
        if k < 16 then
          j := mx[i].qs[k] and 15
        else
          j := mx[i].qs[k - 16] shr 4;
        if q8[i].qs[k] <> 2 * VALUES[j] then
          ok := false;
      end;
      InferRowToF32(@mx, idtMXFP4, i, 32, pointer(row));
      for k := 0 to 31 do
      begin
        if k < 16 then
          j := mx[i].qs[k] and 15
        else
          j := mx[i].qs[k - 16] shr 4;
        // ggml: e 0 and 1 are 2^-128 and 2^-127, 255 is 2^127 (no NaN);
        // from 2^128 on an infinity of the sign of the value
        want := 2 * scale * VALUES[j];
        if Abs(want) >= Pow2(128) then
        begin
          if (PCardinal(@row[k])^ and $7fffffff <> $7f800000) or
             ((PCardinal(@row[k])^ shr 31 = 1) <> (want < 0)) then
            okRow := false;
        end
        else if row[k] <> want then
          okRow := false;
      end;
    end;
  end;
  Check(ok, 'InferMxfp4ToQ8: the doubled E2M1 values, 2^(e - 128) in the range');
  Check(okRow, 'InferRowToF32 = 2^(e - 127) * E2M1 for every exponent');
  Check(okKernel, 'MXFP4 unpack kernel = Pascal for every byte and exponent');
  for i := 0 to high(SHAPES) do
  begin
    rows := SHAPES[i, 0];
    nin := SHAPES[i, 1];
    nout := SHAPES[i, 2];
    Fill(x, rows * nin, 411 + i, 3);
    Fill(bias, nout, 431 + i, 1);
    wq := RandomMxfp4(nout, nin, 441 + i);
    SetLength(y1, rows * nout);
    SetLength(y2, rows * nout);
    SetLength(y3, rows * nout);
    fRef.Linear(pointer(x), rows, nin, InferWeight(pointer(wq), idtMXFP4), nout,
      pointer(bias), pointer(y1));
    fExact.Linear(pointer(x), rows, nin, InferWeight(pointer(wq), idtMXFP4), nout,
      pointer(bias), pointer(y2));
    CheckUtf8(SameBits(pointer(y1), pointer(y2), rows * nout), 'MXFP4 exact % x % x %',
      [rows, nin, nout]);
    fFast.Linear(pointer(x), rows, nin, InferWeight(pointer(wq), idtMXFP4), nout,
      nil, pointer(y3));
    fRef.Linear(pointer(x), rows, nin, InferWeight(pointer(wq), idtMXFP4), nout,
      nil, pointer(y1));
    err := RelError(pointer(y3), pointer(y1), rows * nout);
    CheckUtf8(err <= 2e-6, 'MXFP4 float % x % x %: relative error %',
      [rows, nin, nout, err]);
  end;
end;

procedure TTestInferFast.ElementwiseOpsAreBitIdentical;
var
  q, k, v, y1, y2, s, g1, g2: TSingleDynArray;
  keep: TIntegerDynArray;
  seq, heads, hd, i: PtrInt;
begin
  for seq := 1 to 40 do
    if seq in [1, 2, 15, 16, 17, 40] then
    begin
      heads := 4;
      hd := 8;
      Fill(q, seq * heads * hd, seq, 2);
      Fill(k, seq * heads * hd, seq + 100, 2);
      Fill(v, seq * heads * hd, seq + 200, 2);
      SetLength(keep, seq);
      for i := 0 to seq - 1 do
        keep[i] := ord((i = 0) or (i mod 5 <> 3)); // a few masked keys
      SetLength(s, seq * seq);
      SetLength(y1, seq * heads * hd);
      SetLength(y2, seq * heads * hd);
      fRef.Attention(pointer(q), pointer(k), pointer(v), seq, heads, hd,
        pointer(keep), pointer(s), pointer(y1));
      fExact.Attention(pointer(q), pointer(k), pointer(v), seq, heads, hd,
        pointer(keep), pointer(s), pointer(y2));
      CheckUtf8(SameBits(pointer(y1), pointer(y2), seq * heads * hd),
        'attention, % tokens', [seq]);
    end;
  for i := 0 to 2 do
  begin
    Fill(g1, 5000 + i * 7000, 77 + i, 12); // beyond and below the split size
    g2 := copy(g1);
    fRef.Gelu(pointer(g1), length(g1));
    fExact.Gelu(pointer(g2), length(g2));
    CheckUtf8(SameBits(pointer(g1), pointer(g2), length(g1)), 'gelu of %',
      [length(g1)]);
  end;
  // LayerNorm: rows split over the pool, every row in the reference
  // arithmetic - in both modes; below, at and above the parallel threshold,
  // into another buffer and in place
  for i := 0 to 4 do
  begin
    seq := 1 + i * 16; // 1, 17, 33, 49, 65 rows
    Fill(g1, seq * 1024, 300 + i, 4);
    Fill(q, 1024, 400 + i, 1);
    Fill(k, 1024, 500 + i, 1);
    SetLength(y1, length(g1));
    SetLength(y2, length(g1));
    fRef.LayerNorm(pointer(g1), seq, 1024, pointer(q), pointer(k), 1e-5,
      pointer(y1));
    fFast.LayerNorm(pointer(g1), seq, 1024, pointer(q), pointer(k), 1e-5,
      pointer(y2));
    CheckUtf8(SameBits(pointer(y1), pointer(y2), length(y1)),
      'layernorm, % rows', [seq]);
    g2 := copy(g1);
    fExact.LayerNorm(pointer(g2), seq, 1024, pointer(q), pointer(k), 1e-5,
      pointer(g2));
    CheckUtf8(SameBits(pointer(y1), pointer(g2), length(y1)),
      'layernorm in place, % rows', [seq]);
  end;
end;

procedure TTestInferFast.FastModeWithinTolerance;
const
  SHAPES: array[0..4, 0..2] of integer = (
    (1, 32, 4), (3, 64, 5), (37, 256, 33), (64, 1024, 100), (5, 4096, 64));
var
  i, j, rows, nin, nout, seq, heads, hd: PtrInt;
  x, bias, y1, y2, q, k, v, s, g1, g2: TSingleDynArray;
  keep: TIntegerDynArray;
  wq: RawByteString;
  e, worst: double;
  refused: boolean;
begin
  // Q8_0 Linear: float lanes against the double reference - a few float ulps
  // of the largest output
  worst := 0;
  for i := 0 to high(SHAPES) do
  begin
    rows := SHAPES[i, 0];
    nin := SHAPES[i, 1];
    nout := SHAPES[i, 2];
    Fill(x, rows * nin, 111 + i, 3);
    Fill(bias, nout, 131 + i, 1);
    wq := RandomQ8(nout, nin, 141 + i);
    SetLength(y1, rows * nout);
    SetLength(y2, rows * nout);
    fRef.Linear(pointer(x), rows, nin, InferWeight(pointer(wq), idtQ8_0), nout,
      pointer(bias), pointer(y1));
    fFast.Linear(pointer(x), rows, nin, InferWeight(pointer(wq), idtQ8_0), nout,
      pointer(bias), pointer(y2));
    e := RelError(pointer(y2), pointer(y1), rows * nout);
    if e > worst then
      worst := e;
    CheckUtf8(e <= 2e-6, 'Q8_0 % x % x %: relative error %', [rows, nin, nout, e]);
  end;
  AddConsole(FormatString('fast Q8_0 Linear: worst relative error %', [worst]));
  // attention: float scores and sums
  heads := 4;
  hd := 64;
  for seq := 1 to 40 do
    if seq in [1, 3, 17, 40] then
    begin
      Fill(q, seq * heads * hd, seq + 300, 1);
      Fill(k, seq * heads * hd, seq + 400, 1);
      Fill(v, seq * heads * hd, seq + 500, 2);
      SetLength(keep, seq);
      for j := 0 to seq - 1 do
        keep[j] := ord((j = 0) or (j mod 5 <> 3));
      SetLength(s, seq * seq);
      SetLength(y1, seq * heads * hd);
      SetLength(y2, seq * heads * hd);
      fRef.Attention(pointer(q), pointer(k), pointer(v), seq, heads, hd,
        pointer(keep), pointer(s), pointer(y1));
      fFast.Attention(pointer(q), pointer(k), pointer(v), seq, heads, hd,
        pointer(keep), pointer(s), pointer(y2));
      e := RelError(pointer(y2), pointer(y1), seq * heads * hd);
      CheckUtf8(e <= 1e-5, 'attention % tokens: relative error %', [seq, e]);
    end;
  // GELU table: absolute error far below the single precision of the result
  Fill(g1, 20000, 77, 12);
  g2 := copy(g1);
  fRef.Gelu(pointer(g1), length(g1));
  fFast.Gelu(pointer(g2), length(g2));
  // table error (< 1e-9) plus at most one single rounding step of the result
  worst := 0;
  for j := 0 to high(g1) do
  begin
    // a NaN or an infinity is a failure, not a comparison that happens to be false
    if (PCardinal(@g1[j])^ and $7f800000 = $7f800000) or
       (PCardinal(@g2[j])^ and $7f800000 = $7f800000) then
    begin
      worst := 1e30;
      break;
    end;
    e := Abs(g2[j] - g1[j]) - 1.2e-7 * Abs(g1[j]);
    if e > worst then
      worst := e;
  end;
  CheckUtf8(worst <= 1e-9, 'gelu table: error % beyond one single ulp', [worst]);
  // an activation block whose FP16 scale is +Inf (|x| >= 127 * 65520) is
  // refused before any kernel runs - on this thread and on the pool
  for i := 0 to 1 do
  begin
    rows := 1 + i * 63;
    nin := 1024;
    nout := 100;
    Fill(x, rows * nin, 171 + i, 3);
    x[(rows - 1) * nin + 40] := 1e7;
    wq := RandomQ8(nout, nin, 181 + i);
    SetLength(y2, rows * nout);
    refused := false;
    try
      fFast.Linear(pointer(x), rows, nin, InferWeight(pointer(wq), idtQ8_0), nout,
        nil, pointer(y2));
    except
      on E: EInferError do
        refused := true;
    end;
    CheckUtf8(refused, 'Linear refuses an activation scale of +Inf, % rows', [rows]);
  end;
end;

procedure TTestInferFast.CountHit(aItem: integer);
begin
  InterlockedIncrement(fHits[aItem]);
end;

procedure TTestInferFast.FailOne(aItem: integer);
begin
  if aItem = 13 then
    EInferError.RaiseUtf8('item %', [aItem]);
  InterlockedIncrement(fHits[aItem]);
end;

procedure TTestInferFast.MarkWorker(aItem, aWorker: integer);
begin
  if aItem = fFail then
    EInferError.RaiseUtf8('item %', [aItem]);
  fWorkerOf[aItem] := aWorker;
  fThreadOf[aItem] := PtrUInt(GetCurrentThreadId);
  InterlockedIncrement(fHits[aItem]);
end;

/// causal grouped-query attention as defined, straight from the formula: an
// independent check of the reference branch the exact path shares
procedure NaiveCausal(const q, keys, values: TSingleDynArray; aRows, aHeads,
  aDim, aPast, aKvHeads: PtrInt; var y: TSingleDynArray; aWindow: PtrInt = 0;
  aSinks: PSingleArray = nil);
var
  r, h, g, j, t, total, first: PtrInt;
  w: TDoubleDynArray;
  m, sum, acc, a: double;
begin
  SetLength(y, aRows * aHeads * aDim);
  for r := 0 to aRows - 1 do
    for h := 0 to aHeads - 1 do
    begin
      g := h * aKvHeads div aHeads; // heads per KV head, in order
      total := aPast + r + 1;
      first := 0; // a sliding window: key j when total - aWindow <= j
      if (aWindow > 0) and (total > aWindow) then
        first := total - aWindow;
      SetLength(w, total);
      m := -1e300;
      for j := first to total - 1 do
      begin
        acc := 0;
        for t := 0 to aDim - 1 do
        begin
          a := q[(r * aHeads + h) * aDim + t]; // widened before the product
          acc := acc + a * keys[(j * aKvHeads + g) * aDim + t];
        end;
        w[j] := acc / Sqrt(aDim);
        if w[j] > m then
          m := w[j];
      end;
      // a sink: one more logit in the softmax, without a value
      if (aSinks <> nil) and (aSinks^[h] > m) then
        m := aSinks^[h];
      sum := 0;
      for j := first to total - 1 do
      begin
        w[j] := Exp(w[j] - m);
        sum := sum + w[j];
      end;
      if aSinks <> nil then
        sum := sum + Exp(aSinks^[h] - m);
      for t := 0 to aDim - 1 do
      begin
        acc := 0;
        for j := first to total - 1 do
          acc := acc + w[j] * values[(j * aKvHeads + g) * aDim + t];
        y[(r * aHeads + h) * aDim + t] := acc / sum;
      end;
    end;
end;

procedure TTestInferFast.DecodeAttentionMatchesChunk;
const
  // past keys of the chunk, heads, KV heads, head size, window, sinks
  // - 251 + 5: the last chunk row sees 256 keys, exactly the decode minimum;
  // 383 and 1000 cross tiles of 128 at odd places; 252 + 5: the decode rows
  // see 254 .. 257 keys, two tiles and three (after a case with more, whose
  // partial sums stay in the unused slots); 297 + 5 with a window of 300: the
  // first rows see every key, the last ones a window
  CASES: array[0..9, 0..5] of integer = (
    (300, 16, 8, 128, 0, 0), (1000, 8, 1, 64, 0, 1), (251, 4, 4, 32, 0, 0),
    (383, 32, 2, 128, 0, 0), (600, 4, 1, 512, 0, 0), (700, 8, 2, 128, 300, 1),
    (511, 2, 1, 272, 0, 0), (900, 4, 2, 64, 257, 0), (252, 4, 2, 64, 0, 0),
    (297, 8, 2, 128, 300, 0));
  CHUNK = 5; // more rows than the decode path takes
var
  i, rows, past, heads, kvh, d, win, total, unseen, n, qw: PtrInt;
  runs: Int64;
  q, keys, values, sinks, yc, yd: TSingleDynArray;
  ps: PSingleArray;
begin
  if not Assigned(InferDotsF32) then
    exit; // no float kernel: both paths are the reference
  for i := 0 to high(CASES) do
  begin
    past := CASES[i, 0];
    heads := CASES[i, 1];
    kvh := CASES[i, 2];
    d := CASES[i, 3];
    win := CASES[i, 4];
    qw := heads * d;
    total := past + CHUNK;
    Fill(q, CHUNK * qw, 3000 + i, 2);
    Fill(keys, total * kvh * d, 3100 + i, 2);
    Fill(values, total * kvh * d, 3200 + i, 2);
    ps := nil;
    if CASES[i, 5] <> 0 then
    begin
      Fill(sinks, heads, 3300 + i, 3);
      ps := pointer(sinks);
    end;
    if win > 0 then
    begin
      // the keys no row sees: NaN (a sliding cache has dropped them)
      unseen := (past + 1 - win) * kvh * d;
      for n := 0 to unseen - 1 do
      begin
        PCardinal(@keys[n])^ := $7fc00000;
        PCardinal(@values[n])^ := $7fc00000;
      end;
    end;
    SetLength(yc, CHUNK * qw);
    runs := fFast.DecodeRuns;
    // the chunk rows one after the other: an oracle independent of the tiled
    // prefill path (PrefillAttentionMatchesRows checks that one)
    fFast.TiledAttention := false;
    try
      fFast.CausalAttention(pointer(q), CHUNK, heads, d, pointer(keys),
        pointer(values), past, kvh, pointer(yc), win, ps);
    finally
      fFast.TiledAttention := true;
    end;
    CheckUtf8(fFast.DecodeRuns = runs, 'the chunk takes the row path, case %', [i]);
    for rows := 1 to CHUNK - 1 do
    begin
      // the last rows of the chunk alone, their keys from the same cache
      SetLength(yd, rows * qw);
      runs := fFast.DecodeRuns;
      fFast.CausalAttention(@q[(CHUNK - rows) * qw], rows, heads, d,
        pointer(keys), pointer(values), total - rows, kvh, pointer(yd), win, ps);
      CheckUtf8(SameBits(pointer(yd), @yc[(CHUNK - rows) * qw], rows * qw),
        'decode path = chunk rows, case %, % rows', [i, rows]);
      // the path under test ran (a busy pool falls back to the chunk rows)
      CheckUtf8(fFast.DecodeRuns = runs + 1, 'decode path taken, case %, % rows',
        [i, rows]);
    end;
  end;
end;

procedure TTestInferFast.PrefillAttentionMatchesRows;
const
  // past keys, rows, heads, KV heads, head size, window, sinks, tiled
  // - 250 + 17: the blocks are cut from the last row, row 0 alone sees 251
  // keys; 0 + 300: the first rows see fewer keys than a tile; 6 over 2 KV
  // heads: subgroups of 2 and 1 heads; windows of 300 and 257 shift the tiles
  // of the rows of a block; 255 + 16: one block, exactly PREFILL_ROWS; the last
  // two cases stay on the row path (216 keys on the last row, 15 rows); then
  // the key limit exactly: 255 and 256 keys on the last row, and a window of
  // 255 over many keys (the limit counts the keys a row sees)
  CASES: array[0..16, 0..7] of integer = (
    (250, 17, 4, 2, 64, 0, 0, 1), (0, 300, 16, 8, 128, 0, 0, 1),
    (300, 40, 6, 2, 64, 0, 1, 1), (700, 37, 8, 2, 128, 300, 1, 1),
    (500, 20, 8, 1, 64, 257, 0, 1), (300, 16, 2, 1, 272, 0, 0, 1),
    (0, 270, 32, 2, 32, 0, 0, 1), (1000, 50, 16, 16, 128, 0, 0, 1),
    (255, 16, 4, 2, 64, 0, 0, 1), (600, 33, 4, 1, 512, 0, 1, 1),
    (200, 16, 4, 2, 64, 0, 0, 0), (500, 15, 4, 2, 64, 0, 0, 0),
    (239, 16, 4, 2, 64, 0, 0, 0), (240, 16, 4, 2, 64, 0, 0, 1),
    (1000, 16, 4, 2, 64, 255, 0, 0),
    // 2f: a window starting inside the block (rows' first keys differ, groups
    // of four with their own score offsets), 16 heads over 2 KV heads
    (290, 40, 8, 2, 64, 300, 0, 1), (600, 48, 16, 2, 128, 333, 1, 1));
var
  i, rows, past, heads, kvh, d, win, total, unseen, n, qw: PtrInt;
  runs: Int64;
  q, keys, values, sinks, yr, yt: TSingleDynArray;
  ps: PSingleArray;
begin
  if not Assigned(InferDotsF32) then
    exit; // no float kernel: both paths are the reference
  for i := 0 to high(CASES) do
  begin
    past := CASES[i, 0];
    rows := CASES[i, 1];
    heads := CASES[i, 2];
    kvh := CASES[i, 3];
    d := CASES[i, 4];
    win := CASES[i, 5];
    qw := heads * d;
    total := past + rows;
    Fill(q, rows * qw, 4000 + i, 2);
    Fill(keys, total * kvh * d, 4100 + i, 2);
    Fill(values, total * kvh * d, 4200 + i, 2);
    ps := nil;
    if CASES[i, 6] <> 0 then
    begin
      Fill(sinks, heads, 4300 + i, 3);
      ps := pointer(sinks);
    end;
    if (win > 0) and (past + 1 > win) then
    begin
      // the keys no row sees: NaN (a sliding cache has dropped them)
      unseen := (past + 1 - win) * kvh * d;
      for n := 0 to unseen - 1 do
      begin
        PCardinal(@keys[n])^ := $7fc00000;
        PCardinal(@values[n])^ := $7fc00000;
      end;
    end;
    SetLength(yr, rows * qw);
    SetLength(yt, rows * qw);
    runs := fFast.PrefillRuns;
    fFast.TiledAttention := false;
    try
      fFast.CausalAttention(pointer(q), rows, heads, d, pointer(keys),
        pointer(values), past, kvh, pointer(yr), win, ps);
    finally
      fFast.TiledAttention := true;
    end;
    CheckUtf8(fFast.PrefillRuns = runs, 'switched off, case %', [i]);
    fFast.CausalAttention(pointer(q), rows, heads, d, pointer(keys),
      pointer(values), past, kvh, pointer(yt), win, ps);
    // the path under test ran (a busy pool falls back to the rows)
    CheckUtf8(fFast.PrefillRuns = runs + CASES[i, 7], 'tiled path taken = %, case %',
      [CASES[i, 7], i]);
    CheckUtf8(SameBits(pointer(yt), pointer(yr), rows * qw),
      'tiled prefill = rows, case %', [i]);
  end;
end;

procedure TTestInferFast.DecoderOpsMatchReference;
const
  // past tokens, new rows, heads, KV heads, head size
  // - 4094 + 2 keys: the scores just fit the stack of CausalRows, 4099 + 2 do
  // not (its heap fallback), head size 272 has its sums on the heap
  CASES: array[0..10, 0..4] of integer = (
    (0, 1, 16, 8, 128), (0, 20, 16, 8, 128), (50, 1, 16, 8, 128),
    (50, 20, 16, 8, 128), (3, 7, 4, 1, 32), (0, 9, 2, 2, 8), (130, 3, 8, 8, 64),
    (5, 16, 4, 2, 32), // 16 rows: exactly two blocks of 8
    (4094, 2, 2, 1, 32), (4099, 2, 2, 1, 32), (2, 3, 2, 1, 272));
  // rows, in, out: in 1000 has no whole lanes of 16 - the exact loop
  SHAPES: array[0..4, 0..2] of integer = (
    (1, 1024, 300), (7, 1024, 37), (3, 1000, 20), (64, 2048, 48), (2, 64, 16));
var
  i, total, rows, qn, kvn, nin, nout, win, unseen: PtrInt;
  q, keys, values, y1, y2, y3, x, w, bias, sinks: TSingleDynArray;
  cmp: TInferCompare;
  refused: boolean;
begin
  for i := 0 to high(CASES) do
  begin
    rows := CASES[i, 1];
    total := CASES[i, 0] + rows;
    qn := rows * CASES[i, 2] * CASES[i, 4];
    kvn := total * CASES[i, 3] * CASES[i, 4];
    Fill(q, qn, 300 + i, 2);
    Fill(keys, kvn, 400 + i, 2);
    Fill(values, kvn, 500 + i, 2);
    SetLength(y1, qn);
    SetLength(y2, qn);
    SetLength(y3, qn);
    fRef.CausalAttention(pointer(q), rows, CASES[i, 2], CASES[i, 4], pointer(keys),
      pointer(values), CASES[i, 0], CASES[i, 3], pointer(y1));
    fExact.CausalAttention(pointer(q), rows, CASES[i, 2], CASES[i, 4], pointer(keys),
      pointer(values), CASES[i, 0], CASES[i, 3], pointer(y2));
    fFast.CausalAttention(pointer(q), rows, CASES[i, 2], CASES[i, 4], pointer(keys),
      pointer(values), CASES[i, 0], CASES[i, 3], pointer(y3));
    CheckUtf8(SameBits(pointer(y1), pointer(y2), qn),
      'causal attention exact, case %', [i]);
    // the reference itself against the definition, written out here
    NaiveCausal(q, keys, values, rows, CASES[i, 2], CASES[i, 4], CASES[i, 0],
      CASES[i, 3], y2);
    cmp := InferCompare(pointer(y1), pointer(y2), qn, 1e-6, 1e-5);
    CheckUtf8(InferCompareOk(cmp), 'causal attention by definition, case %: %',
      [i, InferCompareText(cmp)]);
    cmp := InferCompare(pointer(y3), pointer(y1), qn, 1e-5, 1e-4);
    CheckUtf8(InferCompareOk(cmp), 'causal attention float, case %: %',
      [i, InferCompareText(cmp)]);
    // with one key the output is that value on every path
    if (total > 1) and (CASES[i, 4] and 15 = 0) and Assigned(InferDotsF32) then
      Check(not SameBits(pointer(y1), pointer(y3), qn),
        'the float path computes otherwise (a test that tests something)');
  end;
  // the first row of a fresh sequence sees one key: its output is that value
  Fill(q, 128, 1, 2);
  Fill(keys, 128, 2, 2);
  Fill(values, 128, 3, 2);
  SetLength(y1, 128);
  fFast.CausalAttention(pointer(q), 1, 1, 128, pointer(keys), pointer(values), 0, 1,
    pointer(y1));
  cmp := InferCompare(pointer(y1), pointer(values), 128, 1e-6, 1e-6);
  CheckUtf8(InferCompareOk(cmp), 'one key: the value itself: %', [InferCompareText(cmp)]);
  refused := false;
  try
    fFast.CausalAttention(pointer(q), 1, 3, 32, pointer(keys), pointer(values), 0, 2,
      pointer(y1));
  except
    on EInferError do
      refused := true;
  end;
  Check(refused, 'heads no multiple of the KV heads');
  // a sliding window: row r sees the last w keys up to itself; the keys no
  // row sees may be anything (a sliding cache has dropped them) - NaN here
  for i := 0 to high(CASES) do
  begin
    rows := CASES[i, 1];
    total := CASES[i, 0] + rows;
    win := 1 + (i * 7) mod 13;
    qn := rows * CASES[i, 2] * CASES[i, 4];
    kvn := total * CASES[i, 3] * CASES[i, 4];
    Fill(q, qn, 600 + i, 2);
    Fill(keys, kvn, 700 + i, 2);
    Fill(values, kvn, 800 + i, 2);
    unseen := (CASES[i, 0] + 1 - win) * CASES[i, 3] * CASES[i, 4];
    for nin := 0 to unseen - 1 do
    begin
      PCardinal(@keys[nin])^ := $7fc00000;
      PCardinal(@values[nin])^ := $7fc00000;
    end;
    SetLength(y1, qn);
    SetLength(y2, qn);
    SetLength(y3, qn);
    fRef.CausalAttention(pointer(q), rows, CASES[i, 2], CASES[i, 4], pointer(keys),
      pointer(values), CASES[i, 0], CASES[i, 3], pointer(y1), win);
    fExact.CausalAttention(pointer(q), rows, CASES[i, 2], CASES[i, 4], pointer(keys),
      pointer(values), CASES[i, 0], CASES[i, 3], pointer(y2), win);
    fFast.CausalAttention(pointer(q), rows, CASES[i, 2], CASES[i, 4], pointer(keys),
      pointer(values), CASES[i, 0], CASES[i, 3], pointer(y3), win);
    CheckUtf8(SameBits(pointer(y1), pointer(y2), qn),
      'windowed attention exact, case %, window %', [i, win]);
    NaiveCausal(q, keys, values, rows, CASES[i, 2], CASES[i, 4], CASES[i, 0],
      CASES[i, 3], y2, win);
    cmp := InferCompare(pointer(y1), pointer(y2), qn, 1e-6, 1e-5);
    CheckUtf8(InferCompareOk(cmp), 'windowed attention by definition, case %, ' +
      'window %: %', [i, win, InferCompareText(cmp)]);
    cmp := InferCompare(pointer(y3), pointer(y1), qn, 1e-5, 1e-4);
    CheckUtf8(InferCompareOk(cmp), 'windowed attention float, case %, window %: %',
      [i, win, InferCompareText(cmp)]);
  end;
  // attention sinks (gpt-oss), with and without a window: a logit per head in
  // every softmax - the same arithmetic on every path
  for i := 0 to high(CASES) do
  begin
    rows := CASES[i, 1];
    total := CASES[i, 0] + rows;
    win := (i and 1) * (2 + i);
    qn := rows * CASES[i, 2] * CASES[i, 4];
    kvn := total * CASES[i, 3] * CASES[i, 4];
    Fill(q, qn, 1600 + i, 2);
    Fill(keys, kvn, 1700 + i, 2);
    Fill(values, kvn, 1800 + i, 2);
    Fill(sinks, CASES[i, 2], 1900 + i, 3);
    SetLength(y1, qn);
    SetLength(y2, qn);
    SetLength(y3, qn);
    fRef.CausalAttention(pointer(q), rows, CASES[i, 2], CASES[i, 4], pointer(keys),
      pointer(values), CASES[i, 0], CASES[i, 3], pointer(y1), win, pointer(sinks));
    fExact.CausalAttention(pointer(q), rows, CASES[i, 2], CASES[i, 4], pointer(keys),
      pointer(values), CASES[i, 0], CASES[i, 3], pointer(y2), win, pointer(sinks));
    fFast.CausalAttention(pointer(q), rows, CASES[i, 2], CASES[i, 4], pointer(keys),
      pointer(values), CASES[i, 0], CASES[i, 3], pointer(y3), win, pointer(sinks));
    CheckUtf8(SameBits(pointer(y1), pointer(y2), qn),
      'attention with sinks exact, case %', [i]);
    NaiveCausal(q, keys, values, rows, CASES[i, 2], CASES[i, 4], CASES[i, 0],
      CASES[i, 3], y2, win, pointer(sinks));
    cmp := InferCompare(pointer(y1), pointer(y2), qn, 1e-6, 1e-5);
    CheckUtf8(InferCompareOk(cmp), 'attention with sinks by definition, case %: %',
      [i, InferCompareText(cmp)]);
    cmp := InferCompare(pointer(y3), pointer(y1), qn, 1e-5, 1e-4);
    CheckUtf8(InferCompareOk(cmp), 'attention with sinks float, case %: %',
      [i, InferCompareText(cmp)]);
    // the sinks count: without them, other outputs
    fRef.CausalAttention(pointer(q), rows, CASES[i, 2], CASES[i, 4], pointer(keys),
      pointer(values), CASES[i, 0], CASES[i, 3], pointer(y2), win);
    Check(not SameBits(pointer(y1), pointer(y2), qn), 'the sinks change the output');
  end;
  // a sink far below every score takes nothing: the bits of no sink
  rows := CASES[3, 1];
  total := CASES[3, 0] + rows;
  qn := rows * CASES[3, 2] * CASES[3, 4];
  kvn := total * CASES[3, 3] * CASES[3, 4];
  Fill(q, qn, 1990, 2);
  Fill(keys, kvn, 1991, 2);
  Fill(values, kvn, 1992, 2);
  SetLength(sinks, CASES[3, 2]);
  for i := 0 to high(sinks) do
    sinks[i] := -1e30;
  SetLength(y1, qn);
  SetLength(y2, qn);
  fFast.CausalAttention(pointer(q), rows, CASES[3, 2], CASES[3, 4], pointer(keys),
    pointer(values), CASES[3, 0], CASES[3, 3], pointer(y1));
  fFast.CausalAttention(pointer(q), rows, CASES[3, 2], CASES[3, 4], pointer(keys),
    pointer(values), CASES[3, 0], CASES[3, 3], pointer(y2), 0, pointer(sinks));
  Check(SameBits(pointer(y1), pointer(y2), qn), 'a sink of -1e30 takes nothing');
  // a sink far above every score takes everything: the output vanishes
  for i := 0 to high(sinks) do
    sinks[i] := 80;
  fRef.CausalAttention(pointer(q), rows, CASES[3, 2], CASES[3, 4], pointer(keys),
    pointer(values), CASES[3, 0], CASES[3, 3], pointer(y2), 0, pointer(sinks));
  SetLength(y3, qn);
  FillCharFast(y3[0], qn * SizeOf(single), 0);
  cmp := InferCompare(pointer(y2), pointer(y3), qn, 1e-20, 0);
  CheckUtf8(InferCompareOk(cmp), 'a sink of 80 takes all: %', [InferCompareText(cmp)]);
  // a window of every key is no window: the same bits on both paths
  rows := CASES[3, 1];
  total := CASES[3, 0] + rows;
  qn := rows * CASES[3, 2] * CASES[3, 4];
  kvn := total * CASES[3, 3] * CASES[3, 4];
  Fill(q, qn, 900, 2);
  Fill(keys, kvn, 901, 2);
  Fill(values, kvn, 902, 2);
  SetLength(y1, qn);
  SetLength(y2, qn);
  fRef.CausalAttention(pointer(q), rows, CASES[3, 2], CASES[3, 4], pointer(keys),
    pointer(values), CASES[3, 0], CASES[3, 3], pointer(y1));
  fRef.CausalAttention(pointer(q), rows, CASES[3, 2], CASES[3, 4], pointer(keys),
    pointer(values), CASES[3, 0], CASES[3, 3], pointer(y2), total);
  Check(SameBits(pointer(y1), pointer(y2), qn), 'a window of every key, reference');
  fFast.CausalAttention(pointer(q), rows, CASES[3, 2], CASES[3, 4], pointer(keys),
    pointer(values), CASES[3, 0], CASES[3, 3], pointer(y1));
  fFast.CausalAttention(pointer(q), rows, CASES[3, 2], CASES[3, 4], pointer(keys),
    pointer(values), CASES[3, 0], CASES[3, 3], pointer(y2), total);
  Check(SameBits(pointer(y1), pointer(y2), qn), 'a window of every key, float');
  refused := false;
  try
    fFast.CausalAttention(pointer(q), 1, 2, 32, pointer(keys), pointer(values), 0, 1,
      pointer(y1), -1);
  except
    on EInferError do
      refused := true;
  end;
  Check(refused, 'a negative window');
  // F32 Linear: float lanes (whole lanes of 16) or the exact loop
  for i := 0 to high(SHAPES) do
  begin
    rows := SHAPES[i, 0];
    nin := SHAPES[i, 1];
    nout := SHAPES[i, 2];
    Fill(x, rows * nin, 600 + i, 3);
    Fill(w, nout * nin, 700 + i, 0.1);
    Fill(bias, nout, 800 + i, 1);
    if i = high(SHAPES) then
      bias := nil; // the float path without a bias
    SetLength(y1, rows * nout);
    SetLength(y3, rows * nout);
    fRef.Linear(pointer(x), rows, nin, InferWeight(pointer(w), idtF32), nout,
      pointer(bias), pointer(y1));
    fFast.Linear(pointer(x), rows, nin, InferWeight(pointer(w), idtF32), nout,
      pointer(bias), pointer(y3));
    if nin and 15 <> 0 then
      CheckUtf8(SameBits(pointer(y1), pointer(y3), rows * nout),
        'F32 % x % x %: no whole lanes, the exact loop', [rows, nin, nout])
    else
    begin
      cmp := InferCompare(pointer(y3), pointer(y1), rows * nout, 1e-4, 1e-4);
      CheckUtf8(InferCompareOk(cmp), 'F32 % x % x % float: %',
        [rows, nin, nout, InferCompareText(cmp)]);
    end;
  end;
  // no input at all: the bias, whatever the output held before
  Fill(bias, 3, 900, 1);
  Fill(y3, 3, 901, 5);
  fFast.Linear(nil, 1, 0, InferWeight(nil, idtF32), 3, pointer(bias), pointer(y3));
  Check(SameBits(pointer(y3), pointer(bias), 3), 'F32 Linear without inputs = bias');
end;

procedure TTestInferFast.DecoderNormAndSwiGlu;
const
  // rows, cols: below, at and above the parallel thresholds; 128 = a head;
  // 1003: columns left over from the lanes
  NORMS: array[0..7, 0..1] of integer = (
    (1, 1024), (7, 1024), (8, 1024), (9, 1024), (200, 1024), (16, 128),
    (3200, 128), (9, 1003));
  // 3000: in parallel, with a partial last slice
  GLUS: array[0..6] of integer = (1, 1000, 2047, 2048, 3000, 3072, 200 * 3072);
  ROPES: array[0..4] of integer = (1, 7, 8, 9, 200);
var
  i, r, c, k, j, rows, cols, n: PtrInt;
  x, w, y1, y2, y3, u, g1, g2, g3, want: TSingleDynArray;
  sum, a: double;
  silu, gc, uc, alpha: single;
  cmp: TInferCompare;
  sums: array[0..3] of double;
begin
  // the sums of the squares in double: rounded to single the order of the
  // columns would not show
  CheckEqual(ord(Assigned(InferRowSquares4)), ord(InferQ8KernelName = 'avx2'),
    'every AVX2 CPU has the RmsNorm kernels');
  if Assigned(InferRowSquares4) then
  begin
    Fill(x, 4 * 1004, 890, 4);
    InferRowSquares4(pointer(x), 1004 * SizeOf(single), 1004, @sums);
    for r := 0 to 3 do
    begin
      sum := 0;
      for c := 0 to 1003 do
      begin
        a := x[r * 1004 + c];
        sum := sum + a * a;
      end;
      Check(PInt64(@sum)^ = PInt64(@sums[r])^, 'squares of four rows');
    end;
  end;
  for i := 0 to high(NORMS) do
  begin
    rows := NORMS[i, 0];
    cols := NORMS[i, 1];
    n := rows * cols;
    Fill(x, n, 900 + i, 4);
    Fill(w, cols, 950 + i, 1);
    SetLength(y1, n);
    SetLength(y2, n);
    fRef.RmsNorm(pointer(x), rows, cols, pointer(w), 1e-6, pointer(y1));
    fFast.RmsNorm(pointer(x), rows, cols, pointer(w), 1e-6, pointer(y2));
    CheckUtf8(SameBits(pointer(y1), pointer(y2), n), 'rmsnorm, % x %', [rows, cols]);
    y3 := copy(x);
    fExact.RmsNorm(pointer(y3), rows, cols, pointer(w), 1e-6, pointer(y3));
    CheckUtf8(SameBits(pointer(y1), pointer(y3), n), 'rmsnorm in place, % x %',
      [rows, cols]);
    // the reference against the definition
    SetLength(want, n);
    for r := 0 to rows - 1 do
    begin
      sum := 0;
      for c := 0 to cols - 1 do
        sum := sum + Sqr(x[r * cols + c]);
      for c := 0 to cols - 1 do
        want[r * cols + c] := x[r * cols + c] / Sqrt(sum / cols + 1e-6) * w[c];
    end;
    cmp := InferCompare(pointer(y1), pointer(want), n, 1e-6, 1e-6);
    CheckUtf8(InferCompareOk(cmp), 'rmsnorm by definition, % x %: %',
      [rows, cols, InferCompareText(cmp)]);
  end;
  for i := 0 to high(GLUS) do
  begin
    n := GLUS[i];
    Fill(g1, n, 1000 + i, 8);
    Fill(u, n, 1100 + i, 2);
    g2 := copy(g1);
    g3 := copy(g1);
    SetLength(want, n);
    SetLength(y3, n);
    for r := 0 to n - 1 do
    begin
      a := g1[r];
      want[r] := a / (1 + Exp(-a)) * u[r];
      silu := a / (1 + Exp(-a)); // float32 steps: silu rounded, then the product
      y3[r] := silu * u[r];
    end;
    fRef.SwiGlu(pointer(g1), pointer(u), n);
    fFast.SwiGlu(pointer(g2), pointer(u), n);
    fExact.SwiGlu(pointer(g3), pointer(u), n);
    CheckUtf8(SameBits(pointer(g1), pointer(g3), n), 'exact swiglu of %', [n]);
    if InferHasVecExp then
    begin
      // the fast backend: the sigmoid in float lanes (InferSwiGluF32)
      cmp := InferCompare(pointer(g2), pointer(want), n, 1e-6, 1e-6);
      CheckUtf8(InferCompareOk(cmp), 'fast swiglu of %: %', [n, InferCompareText(cmp)]);
    end
    else
      CheckUtf8(SameBits(pointer(g1), pointer(g2), n), 'swiglu of %', [n]);
    CheckUtf8(SameBits(pointer(g1), pointer(y3), n), 'swiglu in float32 steps, %',
      [n]);
    cmp := InferCompare(pointer(g1), pointer(want), n, 1e-6, 1e-6);
    CheckUtf8(InferCompareOk(cmp), 'swiglu by definition, %: %',
      [n, InferCompareText(cmp)]);
  end;
  // the clamped SwiGLU of gpt-oss (limit 7, alpha 1.702): gate above and up
  // on both sides clamped - values of 8 reach the limit often
  alpha := 1.702;
  for i := 0 to high(GLUS) do
  begin
    n := GLUS[i];
    Fill(g1, n, 1300 + i, 8);
    Fill(u, n, 1400 + i, 8);
    g2 := copy(g1);
    g3 := copy(g1);
    SetLength(want, n);
    SetLength(y3, n);
    k := 0;
    for r := 0 to n - 1 do
    begin
      gc := g1[r];
      if gc > 7 then
        gc := 7;
      uc := u[r];
      if uc > 7 then
        uc := 7;
      if uc < -7 then
        uc := -7;
      if (gc <> g1[r]) or (uc <> u[r]) then
        inc(k);
      want[r] := (uc + 1) * gc / (1 + Exp(-1.702 * gc));
      // float32 steps: alpha * g, the sigmoid, g * it, u + 1, the product
      silu := gc * alpha;
      silu := 1 / (1 + Exp(-silu));
      silu := gc * silu;
      uc := uc + 1;
      y3[r] := uc * silu;
    end;
    fRef.SwiGlu(pointer(g1), pointer(u), n, 1.702, 7);
    fFast.SwiGlu(pointer(g2), pointer(u), n, 1.702, 7);
    fExact.SwiGlu(pointer(g3), pointer(u), n, 1.702, 7);
    CheckUtf8(SameBits(pointer(g1), pointer(g3), n), 'exact clamped swiglu of %',
      [n]);
    if InferHasVecExp then
    begin
      cmp := InferCompare(pointer(g2), pointer(want), n, 1e-5, 1e-6);
      CheckUtf8(InferCompareOk(cmp), 'fast clamped swiglu of %: %',
        [n, InferCompareText(cmp)]);
    end
    else
      CheckUtf8(SameBits(pointer(g1), pointer(g2), n), 'clamped swiglu of %', [n]);
    CheckUtf8(SameBits(pointer(g1), pointer(y3), n),
      'clamped swiglu in float32 steps, %', [n]);
    cmp := InferCompare(pointer(g1), pointer(want), n, 1e-5, 1e-6);
    CheckUtf8(InferCompareOk(cmp), 'clamped swiglu by definition, %: %',
      [n, InferCompareText(cmp)]);
    CheckUtf8((n < 100) or (k > n div 10), 'clamped swiglu of %: % clamped', [n, k]);
  end;
  // Rope: rows below, at and above the parallel threshold; 16 heads of 128
  for i := 0 to high(ROPES) do
  begin
    rows := ROPES[i];
    n := rows * 16 * 128;
    Fill(x, n, 1200 + i, 3);
    SetLength(w, rows * 64);
    SetLength(u, rows * 64);
    for r := 0 to rows - 1 do
      for c := 0 to 63 do
      begin
        a := (7 + r) / Exp(c / 64 * Ln(1000000)); // position / theta^(2c/d)
        w[r * 64 + c] := Cos(a);
        u[r * 64 + c] := Sin(a);
      end;
    y1 := copy(x);
    y2 := copy(x);
    y3 := copy(x);
    fRef.Rope(pointer(y1), rows, 16, 128, pointer(w), pointer(u));
    fFast.Rope(pointer(y2), rows, 16, 128, pointer(w), pointer(u));
    fExact.Rope(pointer(y3), rows, 16, 128, pointer(w), pointer(u));
    CheckUtf8(SameBits(pointer(y1), pointer(y2), n) and
      SameBits(pointer(y1), pointer(y3), n), 'rope, % rows', [rows]);
    // rotate_half by definition: [x1, x2] -> [x1 c - x2 s, x2 c + x1 s]
    SetLength(want, n);
    for r := 0 to rows - 1 do
      for c := 0 to 15 do
        for k := 0 to 63 do
        begin
          j := (r * 16 + c) * 128 + k;
          want[j] := x[j] * w[r * 64 + k] - x[j + 64] * u[r * 64 + k];
          want[j + 64] := x[j + 64] * w[r * 64 + k] + x[j] * u[r * 64 + k];
        end;
    cmp := InferCompare(pointer(y1), pointer(want), n, 1e-6, 1e-6);
    CheckUtf8(InferCompareOk(cmp), 'rope by definition, % rows: %',
      [rows, InferCompareText(cmp)]);
  end;
end;

/// the gated delta rule as written: S [key dim, value dim] per value head in
// double - S := decay S; delta := beta (v - S^T k); S += k delta^T; y := S^T q
procedure NaiveDeltaRule(const aQkv: TSingleDynArray; aRows, aStride, aKeyHeads,
  aValueHeads, aKeyDim, aValueDim: PtrInt; aTiled: boolean;
  const aBeta, aDecay: TSingleDynArray; var aState, aY: TSingleDynArray);
var
  h, t, i, j, kq, kd: PtrInt;
  s, dl: TDoubleDynArray;
  acc: double;
  row: PSingleArray;
begin
  SetLength(s, aKeyDim * aValueDim);
  SetLength(dl, aValueDim);
  kd := aKeyHeads * aKeyDim;
  for h := 0 to aValueHeads - 1 do
  begin
    // the state layout: row j of the head is column j of S
    for i := 0 to aKeyDim - 1 do
      for j := 0 to aValueDim - 1 do
        s[i * aValueDim + j] := aState[(h * aValueDim + j) * aKeyDim + i];
    // neighbouring value heads share a key head, or llama.cpp's tiled order
    if aTiled then
      kq := (h mod aKeyHeads) * aKeyDim
    else
      kq := (h div (aValueHeads div aKeyHeads)) * aKeyDim;
    for t := 0 to aRows - 1 do
    begin
      row := @aQkv[t * aStride];
      for i := 0 to aKeyDim * aValueDim - 1 do
        s[i] := s[i] * aDecay[t * aValueHeads + h];
      for j := 0 to aValueDim - 1 do
      begin
        acc := 0;
        for i := 0 to aKeyDim - 1 do
          acc := acc + s[i * aValueDim + j] * row^[kd + kq + i];
        dl[j] := (row^[2 * kd + h * aValueDim + j] - acc) * aBeta[t * aValueHeads + h];
      end;
      for i := 0 to aKeyDim - 1 do
        for j := 0 to aValueDim - 1 do
          s[i * aValueDim + j] := s[i * aValueDim + j] + row^[kd + kq + i] * dl[j];
      for j := 0 to aValueDim - 1 do
      begin
        acc := 0;
        for i := 0 to aKeyDim - 1 do
          acc := acc + s[i * aValueDim + j] * row^[kq + i];
        aY[(t * aValueHeads + h) * aValueDim + j] := acc;
      end;
    end;
    for i := 0 to aKeyDim - 1 do
      for j := 0 to aValueDim - 1 do
        aState[(h * aValueDim + j) * aKeyDim + i] := s[i * aValueDim + j];
  end;
end;

function SingleBits(const aValue: single): cardinal;
begin
  result := PCardinal(@aValue)^;
end;

function IsNanBits(const aValue: single): boolean;
begin
  result := (SingleBits(aValue) and $7fffffff) > $7f800000;
end;

type
  /// the FPU state around a block that must not trap: the mask of the RTL,
  // and under FPC on x86_64 the x87 control word and the whole MXCSR, since
  // SetExceptionMask sets both units from one mask there and leaves the
  // sticky flags of the MXCSR
  TFpuMaskAll = record
    Mask: TFPUExceptionMask;
    {$ifdef FPC}{$ifdef CPUX64}
    Cw: word;
    Mxcsr: dword;
    {$endif}{$endif}
  end;

/// mask every FPU exception in both units (the RTL Exp runs on the x87 on
// Linux x86_64 under FPC, SetFpuFlags masks only the SSE unit there);
// read the mask first, as SetExceptionMask returns the new one on some RTLs
procedure FpuMaskAll(out aSaved: TFpuMaskAll);
begin
  aSaved.Mask := GetExceptionMask;
  {$ifdef FPC}{$ifdef CPUX64}
  aSaved.Cw := Get8087CW;
  aSaved.Mxcsr := GetMXCSR;
  {$endif}{$endif}
  SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow,
    exUnderflow, exPrecision]);
end;

procedure FpuRestore(const aSaved: TFpuMaskAll);
begin
  SetExceptionMask(aSaved.Mask);
  {$ifdef FPC}{$ifdef CPUX64}
  Set8087CW(aSaved.Cw);
  SetMXCSR(aSaved.Mxcsr and not $3f); // without the sticky flags
  {$endif}{$endif}
end;

procedure TTestInferFast.ScoreRowKernels;
var
  n, i, k: PtrInt;
  factor, a: double;
  m1, m2: single;
  x, y1, y2, p: TSingleDynArray;
  fpu: TFpuMaskAll;
begin
  // 1 .. 40: all tails; 512, 1001: several vectors
  for k := 1 to 42 do
  begin
    n := k;
    if k = 41 then
      n := 512
    else if k = 42 then
      n := 1001;
    Fill(x, n + 8, 7000 + k, 40);
    // never a single: rounding it first would change the results
    factor := 1 / Sqrt(65 + 2 * k);
    if k and 1 <> 0 then
      for i := 0 to n - 1 do
        x[i] := -Abs(x[i]) - 1; // no positive score: a maximum from 0 is wrong
    // the largest one in changing lanes
    if k and 3 = 0 then
      x[(k * 5) div 8] := 90;
    y1 := copy(x);
    y2 := copy(x);
    // written out: the yardstick itself
    for i := 0 to n - 1 do
    begin
      a := x[i];
      y1[i] := a * factor;
    end;
    m1 := y1[0];
    for i := 1 to n - 1 do
      if y1[i] > m1 then
        m1 := y1[i];
    m2 := InferScaleMaxF32(pointer(y2), factor, n);
    CheckUtf8(SameBits(@m1, @m2, 1), 'maximum of % scores: % %', [n, m1, m2]);
    CheckUtf8(SameBits(pointer(y1), pointer(y2), n + 8), '% scaled scores', [n]);
    y2 := copy(x);
    m2 := InferScaleMaxF32Pascal(pointer(y2), factor, n);
    CheckUtf8(SameBits(@m1, @m2, 1) and SameBits(pointer(y1), pointer(y2), n + 8),
      'Pascal, % scores', [n]);
    y2 := copy(x);
    InferScaleF32(pointer(y2), factor, n);
    CheckUtf8(SameBits(pointer(y1), pointer(y2), n + 8), '% scores scaled only', [n]);
    Fill(p, n, 7100 + k, 3);
    y1 := copy(x);
    y2 := copy(x);
    for i := 0 to n - 1 do
      y1[i] := y1[i] + p[i];
    InferAddF32(pointer(y2), pointer(p), n);
    CheckUtf8(SameBits(pointer(y1), pointer(y2), n + 8), '% added', [n]);
  end;
  // a NaN is the maximum as the first score only - in a lane and in the tail
  FpuMaskAll(fpu);
  try
    for k := 0 to 2 do
    begin
      Fill(x, 19, 7200 + k, 5);
      PCardinal(@x[k * 9])^ := $7fc00000; // 0, 9, 18
      y1 := copy(x);
      y2 := copy(x);
      m1 := InferScaleMaxF32Pascal(pointer(y1), 0.1, 19);
      m2 := InferScaleMaxF32(pointer(y2), 0.1, 19);
      CheckUtf8(SameBits(@m1, @m2, 1) and
        (IsNanBits(m1) = (k = 0)),
        'maximum with a NaN at %', [k * 9]);
      CheckUtf8(SameBits(pointer(y1), pointer(y2), 19), 'scaled, a NaN at %', [k * 9]);
    end;
  finally
    FpuRestore(fpu);
  end;
end;

procedure TTestInferFast.GeluGluAndMaskedSoftmax;
const
  GLUS: array[0..5] of integer = (1, 255, 257, 2047, 3000, 200 * 3072);
  SEQS: array[0..4] of integer = (1, 2, 9, 40, 300);
  // the tails: saturation, the flush of the exponential, overflow of g^3;
  // -7.12 and -7.05: exp(2t) just below and just above 2^-53, where the
  // reference rounds 1 + tanh(t) to 0 and where it does not
  EDGE: array[0..14] of single = (-1e20, -1e5, -40, -10, -8, -7.12, -7.05, -5,
    -0.001, 0, 1e-30, 3, 10, 1e5, 1e20);
var
  i, j, r, n, seq, heads, hd: PtrInt;
  g1, g2, g3, u, want, q, k, v, s, y1, y2: TSingleDynArray;
  keep: TIntegerDynArray;
  a, t: double;
  b: single;
  cmp: TInferCompare;
  ok: boolean;
  fpu: TFpuMaskAll;
  before: TFPUExceptionMask;
begin
  for i := 0 to high(GLUS) do
  begin
    n := GLUS[i];
    Fill(g1, n, 1500 + i, 8);
    Fill(u, n, 1600 + i, 2);
    if n > 100 then
      for j := 0 to high(EDGE) do
      begin
        g1[j * 7] := EDGE[j];
        // a large up shows any error of the small gelu of a negative g
        if EDGE[j] < 0 then
          u[j * 7] := 1e30;
      end;
    g2 := copy(g1);
    g3 := copy(g1);
    SetLength(want, n);
    for r := 0 to n - 1 do
    begin
      // 0.5 a (1 + tanh t) as gelu_tanh in double, rounded to a single (the
      // arithmetic of the reference): 1 + tanh t is exactly 0 once tanh t
      // rounds to -1
      a := g1[r];
      t := 0.7978845608028654 * (a + 0.044715 * a * a * a);
      if t > 20 then
        t := 1
      else if t < -20 then
        t := -1
      else
        t := 1 - 2 / (Exp(2 * t) + 1);
      b := 0.5 * a * (1 + t);
      want[r] := b * u[r];
    end;
    fRef.GeluTanhGlu(pointer(g1), pointer(u), n);
    fFast.GeluTanhGlu(pointer(g2), pointer(u), n);
    fExact.GeluTanhGlu(pointer(g3), pointer(u), n);
    CheckUtf8(SameBits(pointer(g1), pointer(g3), n), 'exact gelu glu of %', [n]);
    cmp := InferCompare(pointer(g1), pointer(want), n, 1e-6, 1e-6);
    CheckUtf8(InferCompareOk(cmp), 'gelu glu by definition, %: %',
      [n, InferCompareText(cmp)]);
    if InferHasVecExp then
    begin
      cmp := InferCompare(pointer(g2), pointer(want), n, 1e-6, 1e-6);
      CheckUtf8(InferCompareOk(cmp), 'fast gelu glu of %: %',
        [n, InferCompareText(cmp)]);
    end
    else
      CheckUtf8(SameBits(pointer(g1), pointer(g2), n), 'gelu glu of %', [n]);
  end;
  // NaN stays NaN on every path - 513 elements: on this thread (below two
  // items of the pool), the last in a partial chunk; with the FPU exceptions
  // masked: unmasked, as on the workers of some platforms, an invalid
  // operation may raise instead (backlog B28) - in both units: the NaN takes
  // the path of the reference, whose RTL Exp uses the x87 on Linux x86_64
  // under FPC, so
  // masking only the SSE unit (SetFpuFlags) is not enough there
  SetLength(g1, 513);
  SetLength(u, 513);
  for j := 0 to high(g1) do
  begin
    g1[j] := j / 50 - 5;
    u[j] := 1;
  end;
  PCardinal(@g1[5])^ := $7fc00000;
  PCardinal(@g1[512])^ := $7fc00000;
  g2 := copy(g1);
  g3 := copy(g1);
  before := GetExceptionMask;
  FpuMaskAll(fpu);
  try
    fFast.GeluTanhGlu(pointer(g2), pointer(u), length(g2));
    fRef.GeluTanhGlu(pointer(g3), pointer(u), length(g3));
  finally
    FpuRestore(fpu);
  end;
  Check(IsNanBits(g2[5]) and IsNanBits(g2[512]), 'fast gelu glu keeps NaN');
  Check(IsNanBits(g3[5]) and IsNanBits(g3[512]), 'gelu glu keeps NaN');
  Check(not IsNanBits(g2[6]) and not IsNanBits(g2[511]),
    'fast gelu glu: NaN only where it was');
  // the whole negative side amplified: up = 1e8 shows the relative error of
  // the small gelu where t is far below 0 (about 2 |t| ulp before the
  // correction of the rounded exponent), around the switch to the
  // reference at t = -9 too
  SetLength(g1, 2001);
  SetLength(u, 2001);
  SetLength(want, 2001);
  for j := 0 to high(g1) do
  begin
    g1[j] := -6 + j * 0.003; // t from about -12.5 to 0
    u[j] := 1e8;
  end;
  g1[0] := -4.884; // t about -8.05
  g2 := copy(g1);
  fRef.GeluTanhGlu(pointer(g1), pointer(u), length(g1));
  fFast.GeluTanhGlu(pointer(g2), pointer(u), length(g2));
  cmp := InferCompare(pointer(g2), pointer(g1), length(g1), 1e-6, 1e-6);
  CheckUtf8(InferCompareOk(cmp), 'fast gelu glu amplified: %',
    [InferCompareText(cmp)]);
  // a NaN score in a kept column: the row is NaN, a masked column still 0
  // (the reference; the fast attention rows normalize the same way) - with
  // the FPU exceptions masked, as above
  FpuMaskAll(fpu);
  try
    SetLength(s, 300);
    SetLength(keep, 300);
    for j := 0 to high(s) do
    begin
      s[j] := j / 100;
      keep[j] := ord(j mod 3 <> 0);
    end;
    PCardinal(@s[7])^ := $7fc00000;
    y1 := copy(s);
    fRef.SoftmaxMasked(pointer(y1), 1, length(y1), pointer(keep));
    y2 := copy(s);
    fFast.SoftmaxMasked(pointer(y2), 1, length(y2), pointer(keep));
    ok := true;
    for j := 0 to high(s) do
      if keep[j] = 0 then
        ok := ok and (PCardinal(@y1[j])^ = 0) and (PCardinal(@y2[j])^ = 0)
      else
        ok := ok and IsNanBits(y1[j]) and IsNanBits(y2[j]);
    Check(ok, 'a NaN score: masked columns stay 0, kept ones NaN');
    // the float lanes themselves (the fast attention reaches them only through
    // its own scratch): a NaN in a kept column leaves the masked ones 0, a NaN
    // in a masked column is never read
    if InferHasVecExp then
    begin
      y2 := copy(s);
      SoftmaxMaskedF32(pointer(y2), length(y2), pointer(keep));
      ok := true;
      for j := 0 to high(s) do
        if keep[j] = 0 then
          ok := ok and (PCardinal(@y2[j])^ = 0)
        else
          ok := ok and IsNanBits(y2[j]);
      Check(ok, 'float lanes, a NaN kept score: masked columns stay 0, ' +
        'kept ones NaN');
      y1 := copy(s);
      y1[7] := 0.07; // 7 is kept: finite again
      PCardinal(@y1[9])^ := $7fc00000; // 9 is masked
      y2 := copy(y1);
      fRef.SoftmaxMasked(pointer(y1), 1, length(y1), pointer(keep));
      SoftmaxMaskedF32(pointer(y2), length(y2), pointer(keep));
      ok := true;
      for j := 0 to high(s) do
        if keep[j] = 0 then
          ok := ok and (PCardinal(@y2[j])^ = 0)
        else
          ok := ok and not IsNanBits(y2[j]) and
            (Abs(y2[j] - y1[j]) <= 1e-5 * y1[j] + 1e-12);
      Check(ok, 'float lanes, a NaN masked score: never read');
    end;
  finally
    FpuRestore(fpu);
  end;
  Check(GetExceptionMask = before, 'the FPU mask of the caller restored');
  // the masked softmax of the encoder attention: kept runs, holes, a padded
  // tail, a single kept key and none - the rows the fast attention computes
  heads := 2;
  hd := 64;
  for i := 0 to high(SEQS) do
    for r := 0 to 4 do
      begin
        seq := SEQS[i];
        Fill(q, seq * heads * hd, seq + 700 + r, 1);
        Fill(k, seq * heads * hd, seq + 800 + r, 1);
        Fill(v, seq * heads * hd, seq + 900 + r, 2);
        SetLength(keep, seq);
        for j := 0 to seq - 1 do
          case r of
            0: keep[j] := 1;
            1: keep[j] := ord(j mod 5 <> 3); // holes
            2: keep[j] := ord(j < (seq + 1) div 2); // a padded tail
            3: keep[j] := ord(j = seq - 1); // one key, the last
          else
            keep[j] := 0; // none: every output 0
          end;
        SetLength(s, seq * seq);
        SetLength(y1, seq * heads * hd);
        SetLength(y2, seq * heads * hd);
        fRef.Attention(pointer(q), pointer(k), pointer(v), seq, heads, hd,
          pointer(keep), pointer(s), pointer(y1));
        fFast.Attention(pointer(q), pointer(k), pointer(v), seq, heads, hd,
          pointer(keep), pointer(s), pointer(y2));
        cmp := InferCompare(pointer(y2), pointer(y1), length(y1), 1e-5, 1e-6);
        CheckUtf8(InferCompareOk(cmp), 'masked attention %/%: %',
          [seq, r, InferCompareText(cmp)]);
        if r = 4 then
        begin
          ok := true;
          for j := 0 to high(y2) do
            if PCardinal(@y2[j])^ <> 0 then
              ok := false;
          CheckUtf8(ok, 'no kept key: all 0, %', [seq]);
        end;
      end;
end;

procedure TTestInferFast.VecExpKernels;
const
  SWEEP = 200001;
  NAN_BITS: cardinal = $7fc00000;
  NINF_BITS: cardinal = $ff800000;
  PINF_BITS: cardinal = $7f800000;
var
  i, j, f, n, ulp, worst: PtrInt;
  x, y, z, g, u, want: TSingleDynArray;
  sum, ref, a: double;
  e, nan, ninf, pinf, m: single;
  q, k, v, out1, sink: TSingleDynArray;
  ok: boolean;
begin
  if not InferHasVecExp then
  begin
    AddConsole('no vector exponential on this CPU: System.Exp everywhere');
    exit;
  end;
  nan := PSingle(@NAN_BITS)^;
  ninf := PSingle(@NINF_BITS)^;
  pinf := PSingle(@PINF_BITS)^;
  // the sweep over [-87, 0]: ulps against System.Exp rounded to single, and
  // the double sum
  SetLength(x, SWEEP);
  SetLength(y, SWEEP);
  for i := 0 to SWEEP - 1 do
    x[i] := -87 * (i / (SWEEP - 1));
  sum := InferExpSumF32(pointer(x), pointer(y), SWEEP, 0);
  worst := 0;
  ref := 0;
  for i := 0 to SWEEP - 1 do
  begin
    a := x[i];
    a := Exp(a);
    ref := ref + a;
    e := a;
    ulp := Abs(PtrInt(SingleBits(y[i])) - PtrInt(SingleBits(e)));
    if ulp > worst then
      worst := ulp;
  end;
  CheckUtf8(worst <= 3, 'exp over [-87, 0]: % ulp', [worst]);
  CheckUtf8(Abs(sum - ref) <= 1e-6 * ref, 'exp sum % against %', [sum, ref]);
  AddConsole(FormatString('vector exp: at most % ulp over [-87, 0]', [worst]));
  // the subtracted maximum: x - aSub, scores above and below it
  Fill(x, 1000, 77, 20);
  m := x[0];
  for i := 1 to 999 do
    if x[i] > m then
      m := x[i];
  SetLength(y, 1000);
  sum := InferExpSumF32(pointer(x), pointer(y), 1000, m);
  ref := 0;
  ok := true;
  for i := 0 to 999 do
  begin
    e := x[i] - m; // the kernel subtracts in single
    a := e;
    a := Exp(a);
    ref := ref + a;
    if Abs(y[i] - a) > 3e-7 * a then
      ok := false;
  end;
  CheckUtf8(ok and (Abs(sum - ref) <= 1e-6 * ref), 'exp of x - max: sum % / %',
    [sum, ref]);
  // the edges: exact 1 at 0 and -0, exactly 0 below -87 and at -Inf, NaN stays
  // NaN, mixed in one vector with ordinary lanes
  x := nil;
  SetLength(x, 16);
  x[0] := 0;
  PCardinal(@x[1])^ := $80000000; // -0
  x[2] := -86.9;
  x[3] := -87.01;
  x[4] := -89;
  x[5] := -103.97;
  x[6] := -104;
  x[7] := -1e30;
  x[8] := ninf;
  x[9] := nan;
  x[10] := -1;
  x[11] := -0.5;
  x[12] := -10;
  x[13] := -88;
  x[14] := -87;
  x[15] := -2;
  SetLength(y, 16);
  InferExpSumF32(pointer(x), pointer(y), 9, 0); // NaN not in the sum
  InferExpSumF32(@x[9], @y[9], 7, 0);
  CheckUtf8((y[0] = 1) and (y[1] = 1), 'exp(0) = %, exp(-0) = %', [y[0], y[1]]);
  Check(y[2] > 0, 'exp(-86.9) > 0');
  for i := 3 to 8 do
    CheckUtf8(SingleBits(y[i]) = 0, 'exp(%) flushed to +0: %', [x[i], y[i]]);
  CheckUtf8(SingleBits(y[13]) = 0, 'exp(-88) flushed to +0: %', [y[13]]);
  Check(IsNanBits(y[9]), 'exp(NaN) is NaN');
  CheckUtf8(Abs(y[14] - Exp(-87.0)) <= 3e-7 * Exp(-87.0), 'exp(-87) = %', [y[14]]);
  for i := 10 to 12 do
  begin
    a := x[i];
    CheckUtf8(Abs(y[i] - Exp(a)) <= 3e-7 * Exp(a), 'exp(%) next to NaN: %',
      [x[i], y[i]]);
  end;
  // every tail length, in place and apart: the same bits as one long call,
  // nothing written past aCount
  Fill(x, 64, 91, 30);
  for i := 0 to 63 do
    x[i] := -Abs(x[i]);
  SetLength(z, 64);
  InferExpSumF32(pointer(x), pointer(z), 64, 0);
  for n := 0 to 17 do
  begin
    SetLength(y, n + 8);
    for i := 0 to n + 7 do
      y[i] := 12345;
    sum := InferExpSumF32(pointer(x), pointer(y), n, 0);
    ref := 0;
    ok := true;
    for i := 0 to n - 1 do
    begin
      ref := ref + y[i];
      if SingleBits(y[i]) <> SingleBits(z[i]) then
        ok := false;
    end;
    for i := n to n + 7 do
      if y[i] <> 12345 then
        ok := false;
    CheckUtf8(ok and (Abs(sum - ref) <= 1e-12 * (ref + 1)), 'exp tail of %', [n]);
    g := copy(x, 0, n + 8);
    for i := n to n + 7 do
      g[i] := 12345;
    InferExpSumF32(pointer(g), pointer(g), n, 0);
    ok := true;
    for i := 0 to n - 1 do
      if SingleBits(g[i]) <> SingleBits(z[i]) then
        ok := false;
    for i := n to n + 7 do
      if g[i] <> 12345 then
        ok := false;
    CheckUtf8(ok, 'exp in place, tail of %', [n]);
  end;
  // SwiGLU: a sweep against the double definition, then the edges; the tails
  // through the padded call
  n := 16001;
  SetLength(g, n);
  SetLength(u, n);
  SetLength(want, n);
  for i := 0 to n - 1 do
  begin
    g[i] := -80 + 160 * (i / (n - 1));
    u[i] := 1 + (i and 7) * 0.25;
    a := g[i];
    want[i] := a / (1 + Exp(-a)) * u[i];
  end;
  InferSwiGluF32(pointer(g), pointer(u), n, 0, 0);
  CheckUtf8(InferCompareOk(InferCompare(pointer(g), pointer(want), n, 1e-40, 1e-6)),
    'vector swiglu over [-80, 80]: %',
    [InferCompareText(InferCompare(pointer(g), pointer(want), n, 1e-40, 1e-6))]);
  // every tail length: the same bits as one long call, nothing written past
  // aCount, both forms
  for f := 0 to 1 do
  begin
    Fill(x, 64, 93 + f, 9);
    Fill(u, 64, 95 + f, 9);
    z := copy(x);
    InferSwiGluF32(pointer(z), pointer(u), 64, 1.702, 7 * f);
    for n := 0 to 17 do
    begin
      g := copy(x, 0, n + 8);
      for i := n to n + 7 do
        g[i] := 12345;
      InferSwiGluF32(pointer(g), pointer(u), n, 1.702, 7 * f);
      ok := true;
      for i := 0 to n - 1 do
        if SingleBits(g[i]) <> SingleBits(z[i]) then
          ok := false;
      for i := n to n + 7 do
        if g[i] <> 12345 then
          ok := false;
      CheckUtf8(ok, 'swiglu tail of %, limit %', [n, 7 * f]);
    end;
  end;
  // the fast backend takes the vector path: its bits are the kernel's - in
  // slices over the pool (5000) and on the caller (1001, the branch of a busy
  // pool too)
  for f := 0 to 1 do
  begin
    n := 1001 + f * 3999;
    Fill(x, n, 97, 8);
    Fill(u, n, 98, 2);
    g := copy(x);
    z := copy(x);
    fFast.SwiGlu(pointer(g), pointer(u), n);
    InferSwiGluF32(pointer(z), pointer(u), n, 0, 0);
    CheckUtf8(SameBits(pointer(g), pointer(z), n), 'fast swiglu = InferSwiGluF32, %',
      [n]);
    g := copy(x);
    z := copy(x);
    fFast.SwiGlu(pointer(g), pointer(u), n, 1.702, 7);
    InferSwiGluF32(pointer(z), pointer(u), n, 1.702, 7);
    CheckUtf8(SameBits(pointer(g), pointer(z), n),
      'fast clamped swiglu = InferSwiGluF32, %', [n]);
  end;
  SetLength(g, 8);
  SetLength(u, 8);
  g[0] := -86;     u[0] := 3e38; // the sigmoid from exp(-86), no overflow
  g[1] := -100;    u[1] := 1;    // silu flushed to 0 below -87 (documented)
  g[2] := nan;     u[2] := 1;
  g[3] := 1;       u[3] := nan;
  g[4] := pinf;    u[4] := 1;
  g[5] := 0;       u[5] := 5;
  PCardinal(@g[6])^ := $80000000; u[6] := 5; // -0
  g[7] := 3;       u[7] := 2;
  InferSwiGluF32(pointer(g), pointer(u), 8, 0, 0);
  a := -86;
  a := a / (1 + Exp(86)) * 3e38;
  CheckUtf8(Abs(g[0] - a) <= 1e-5 * Abs(a), 'swiglu(-86, 3e38) = % (%)', [g[0], a]);
  CheckUtf8((g[1] = 0) and IsNanBits(g[2]) and IsNanBits(g[3]),
    'swiglu flush / NaN: %, %, %', [g[1], g[2], g[3]]);
  CheckUtf8((SingleBits(g[4]) = PINF_BITS) and (g[5] = 0) and (g[6] = 0),
    'swiglu +Inf / 0: %, %, %', [g[4], g[5], g[6]]);
  a := 3;
  a := a / (1 + Exp(-a)) * 2;
  CheckUtf8(Abs(g[7] - a) <= 1e-6 * a, 'swiglu(3, 2) = %', [g[7]]);
  // the clamped form: NaN in gate or up stays NaN, the clamps, the tail
  SetLength(g, 5);
  SetLength(u, 5);
  g[0] := nan;  u[0] := 1;
  g[1] := 1;    u[1] := nan;
  g[2] := 20;   u[2] := -20; // both clamped: (-7 + 1) * 7 * sigmoid(11.914)
  g[3] := -20;  u[3] := 20;  // (7 + 1) * -20 * sigmoid(-34.04)
  g[4] := 0.5;  u[4] := 0.25;
  InferSwiGluF32(pointer(g), pointer(u), 5, 1.702, 7);
  Check(IsNanBits(g[0]) and IsNanBits(g[1]), 'clamped swiglu keeps NaN');
  for i := 2 to 4 do
  begin
    case i of
      2:
        begin
          e := 7;
          a := -7;
        end;
      3:
        begin
          e := -20;
          a := 7;
        end;
    else
      begin
        e := 0.5;
        a := 0.25;
      end;
    end;
    ref := (a + 1) * e / (1 + Exp(-1.702 * e));
    CheckUtf8(Abs(g[i] - ref) <= 1e-6 * Abs(ref), 'clamped swiglu %: % (%)',
      [i, g[i], ref]);
  end;
  // the softmax maximum: one key and a sink, both 2^30 once scaled (the score
  // rounded to single), the key's weight exactly 1/2 on the fast path
  SetLength(q, 16);
  SetLength(k, 16);
  SetLength(v, 16);
  SetLength(out1, 16);
  SetLength(sink, 1);
  for j := 0 to 15 do
  begin
    q[j] := 0;
    k[j] := 0;
    v[j] := j + 1;
  end;
  q[0] := 32768;
  k[0] := 32768;
  sink[0] := 1073741824; // 2^30
  fFast.CausalAttention(pointer(q), 1, 1, 16, pointer(k), pointer(v), 0, 1,
    pointer(out1), 0, pointer(sink), 1 + 1 / 33554432); // scale 1 + 2^-25
  ok := true;
  for j := 0 to 15 do
    if out1[j] <> (j + 1) * 0.5 then
      ok := false;
  CheckUtf8(ok, 'softmax max of score and sink: % (want 0.5)', [out1[0]]);
end;

procedure TTestInferFast.RowsF32x4MatchSingle;
const
  DIMS: array[0..4] of integer = (16, 32, 128, 272, 512);
  KEYS: array[0..4] of integer = (0, 1, 7, 128, 300);
var
  di, ki, pad, i, d, n, stride, qoff: PtrInt;
  kv, qs, out1, out2, ys1, ys2: TSingleDynArray;
  rows: TInferRowsF32x4;
  ok: boolean;
begin
  // the four-query kernels come with the single ones, on the same CPUs
  Check(Assigned(InferDotsF32x4) = Assigned(InferDotsF32), 'dots x4 dispatched');
  Check(Assigned(InferAxpyRowsF32x4) = Assigned(InferAxpyRowsF32), 'axpy x4 dispatched');
  if not Assigned(InferDotsF32x4) or not Assigned(InferAxpyRowsF32x4) then
  begin
    AddConsole('no four-query attention kernels on this CPU');
    exit;
  end;
  for di := 0 to high(DIMS) do
    for ki := 0 to high(KEYS) do
      for pad := 0 to 1 do
      begin
        d := DIMS[di];
        n := KEYS[ki];
        stride := d + pad * 1008; // 1024 singles = 4 KB rows (Qwen3: 8 KV heads of 128)
        Fill(kv, (n + 1) * stride, 3000 + di * 10 + ki, 2);
        // the four queries at irregular offsets (as rows and heads of a block)
        Fill(qs, 4 * d + 3 * 48, 3100 + di * 10 + ki, 2);
        SetLength(out1, 4 * (n + 8));
        SetLength(out2, 4 * (n + 8));
        for i := 0 to high(out2) do
        begin
          out1[i] := 777;
          out2[i] := 777;
        end;
        for i := 0 to 3 do
        begin
          qoff := i * (d + 48);
          InferDotsF32(@qs[qoff], pointer(kv), stride * SizeOf(single), n, d,
            @out1[i * (n + 8) + i]);
          rows.Src[i] := @qs[qoff];
          rows.Dst[i] := @out2[i * (n + 8) + i];
        end;
        InferDotsF32x4(@rows, pointer(kv), stride * SizeOf(single), n, d);
        CheckUtf8(SameBits(pointer(out1), pointer(out2), length(out1)),
          'dots x4: dim %, % keys, stride %', [d, n, stride]);
        // the weighted values: outputs start from non-zero values (a
        // continuation), each at its own place
        Fill(ys1, 4 * (d + 32), 3200 + di * 10 + ki, 1);
        ys2 := copy(ys1);
        Fill(out1, 4 * (n + 3), 3300 + di * 10 + ki, 1);
        for i := 0 to 3 do
        begin
          InferAxpyRowsF32(@out1[i * (n + 3)], pointer(kv), stride * SizeOf(single),
            n, d, @ys1[i * (d + 32) + 16]);
          rows.Src[i] := @out1[i * (n + 3)];
          rows.Dst[i] := @ys2[i * (d + 32) + 16];
        end;
        InferAxpyRowsF32x4(@rows, pointer(kv), stride * SizeOf(single), n, d);
        ok := SameBits(pointer(ys1), pointer(ys2), length(ys1));
        CheckUtf8(ok, 'axpy x4: dim %, % keys, stride %', [d, n, stride]);
      end;
end;

procedure TTestInferFast.HalfConversions;
const
  DIMS: array[0..6] of integer = (1, 7, 16, 48, 272, 1024, 33);
  // singles with no finite half: +-65520, +-Inf, quiet and signaling NaN,
  // 1e30, 65520 + 1 ulp
  BAD: array[0..7] of cardinal = ($477ff000, $c77ff000, $7f800000, $ff800000,
    $7fc00000, $7f800001, $7149f2ca, $477ff001);
  LENS: array[0..6] of integer = (1, 7, 8, 9, 16, 33, 100);
var
  h, i, n, k, dim, pad, r, rows, len, pos, got: PtrInt;
  src: TWordDynArray;
  dst, ref, f: TSingleDynArray;
  hw, hp: TWordDynArray;
  ok: boolean;
  bits: cardinal;
begin
  // widening: every finite half (sign, exponent 0 .. 30, mantissa), one row of
  // 63488 halves - the kernel where there is one, the bits of the table
  SetLength(src, 63488);
  n := 0;
  for h := 0 to $ffff do
    if h and $7c00 <> $7c00 then
    begin
      src[n] := h;
      inc(n);
    end;
  CheckEqual(n, 63488, 'finite halves');
  SetLength(dst, n);
  InferHalfRowsToF32(pointer(src), n * 2, 1, n, pointer(dst));
  ok := true;
  for i := 0 to n - 1 do
    if PCardinal(@dst[i])^ <> InferHalfToSingleBits(src[i]) then
      ok := false;
  Check(ok, 'every finite half widened exactly');
  // rows of every dim, the source rows padded, nothing written behind
  for k := 0 to high(DIMS) do
    for pad := 0 to 1 do
    begin
      dim := DIMS[k];
      rows := 5;
      SetLength(hw, rows * (dim + pad * 3));
      for i := 0 to high(hw) do
        hw[i] := src[(i * 7919 + k) mod n];
      SetLength(dst, rows * dim + 8);
      SetLength(ref, rows * dim + 8);
      for i := 0 to high(dst) do
      begin
        dst[i] := 777;
        ref[i] := 777;
      end;
      InferHalfRowsToF32(pointer(hw), (dim + pad * 3) * 2, rows, dim, pointer(dst));
      InferHalfRowsToF32Pascal(pointer(hw), (dim + pad * 3) * 2, rows, dim,
        pointer(ref));
      CheckUtf8(SameBits(pointer(dst), pointer(ref), rows * dim + 8),
        'widened rows of %, pad %', [dim, pad]);
      ok := true;
      for r := 0 to rows - 1 do
        for i := 0 to dim - 1 do
          if PCardinal(@ref[r * dim + i])^ <>
             InferHalfToSingleBits(hw[r * (dim + pad * 3) + i]) then
            ok := false;
      CheckUtf8(ok and (ref[rows * dim] = 777), 'Pascal rows of %, pad %', [dim, pad]);
    end;
  // narrowing: every finite half back to itself, the midpoints between
  // neighbours (ties to even) and one ulp on either side, tiny singles
  SetLength(f, n * 4);
  for i := 0 to n - 1 do
  begin
    bits := InferHalfToSingleBits(src[i]);
    PCardinal(@f[i * 4])^ := bits;
    if src[i] and $7fff <> $7bff then
    begin
      // the midpoint of src[i] and the next half away from 0 (exact in
      // single), one ulp below and above it
      f[i * 4 + 1] := (INFER_HALF[src[i]] + INFER_HALF[src[i] + 1]) / 2;
      PCardinal(@f[i * 4 + 2])^ := PCardinal(@f[i * 4 + 1])^ + 1;
      PCardinal(@f[i * 4 + 3])^ := PCardinal(@f[i * 4 + 1])^ - 1;
    end
    else
    begin
      PCardinal(@f[i * 4 + 1])^ := cardinal(i * 7919) and $3fffffff; // < 2
      PCardinal(@f[i * 4 + 2])^ := $00000001; // the smallest subnormal single
      PCardinal(@f[i * 4 + 3])^ := $80400000;
    end;
  end;
  n := length(f);
  SetLength(hw, n + 8);
  SetLength(hp, n + 8);
  for i := 0 to high(hw) do
  begin
    hw[i] := 12345;
    hp[i] := 12345;
  end;
  // whole and at odd offsets and lengths: the kernel and the tail
  for k := 0 to 3 do
  begin
    pos := k * 3;
    len := n - pos - k * 5;
    got := InferF32ToHalfRow(@f[pos], len, @hw[pos]);
    CheckEqual(got, 0, 'every single in range');
    ok := true;
    for i := pos to pos + len - 1 do
      if hw[i] <> InferSingleToHalf(f[i]) then
        ok := false;
    CheckUtf8(ok, 'narrowed = InferSingleToHalf, from % for %', [pos, len]);
    CheckEqual(hw[n], 12345, 'nothing written behind');
  end;
  got := InferF32ToHalfRowPascal(pointer(f), n, pointer(hp));
  CheckEqual(got, 0, 'Pascal: every single in range');
  Check(CompareMem(pointer(hw), pointer(hp), n * 2), 'Pascal = InferF32ToHalfRow');
  // out of range: 1 + the index of the first one, wherever it is
  SetLength(f, 128);
  SetLength(hw, 128);
  for k := 0 to high(BAD) do
    for i := 0 to high(LENS) do
      for pos := 0 to LENS[i] - 1 do
      begin
        for h := 0 to LENS[i] - 1 do
          f[h] := 1.5;
        PCardinal(@f[pos])^ := BAD[k];
        if pos + 1 < LENS[i] then
          PCardinal(@f[pos + 1])^ := $7f800000; // a later one does not count
        got := InferF32ToHalfRow(pointer(f), LENS[i], pointer(hw));
        if not CheckUtf8(got = pos + 1, 'bad % at % of %: got %',
             [k, pos, LENS[i], got]) then
          exit;
      end;
  // the largest singles that still have a half, in a block of 16 (the
  // kernel) and in the tail
  for i := 0 to 16 do
    case i mod 3 of
      0: PCardinal(@f[i])^ := $477fefff;
      1: PCardinal(@f[i])^ := $c77fefff;
    else
      f[i] := 65504;
    end;
  if Assigned(InferF32HalfRow) then
    CheckEqual(InferF32HalfRow(pointer(f), 16, pointer(hw)), 0,
      'below 65520: the kernel itself');
  CheckEqual(InferF32ToHalfRow(pointer(f), 17, pointer(hw)), 0, 'below 65520');
  ok := true;
  for i := 0 to 16 do
    if hw[i] <> InferSingleToHalf(f[i]) then
      ok := false;
  Check(ok and (hw[0] = $7bff) and (hw[1] = $fbff) and (hw[16] = $fbff),
    'rounded to 65504');
end;

/// keys and values as halves, and the singles they stand for: the unseen
// rows (a sliding window has dropped them) hold a signaling NaN half - a path
// widening them would raise on x86_64 or give NaN outputs
procedure HalfCache(const aValues: TSingleDynArray; aUnseen: PtrInt;
  out aHalf: TWordDynArray; out aWide: TSingleDynArray);
var
  i: PtrInt;
begin
  SetLength(aHalf, length(aValues));
  if InferF32ToHalfRowPascal(pointer(aValues), length(aValues), pointer(aHalf)) <> 0 then
    raise Exception.Create('HalfCache: out of range');
  for i := 0 to aUnseen - 1 do
    aHalf[i] := $7c01;
  SetLength(aWide, length(aValues));
  InferHalfRowsToF32Pascal(pointer(aHalf), length(aHalf) * 2, 1, length(aHalf),
    pointer(aWide));
end;

procedure TTestInferFast.CausalAttentionF16MatchesF32;
const
  // past keys, rows, heads, KV heads, head size, window, sinks, scale (0 or
  // tenths) - the decode cases (1 .. 4 rows over 256 keys and more, windows,
  // one KV head, head sizes 32 .. 1024), prefill cases (tiles, windows inside
  // a block, 16 heads over 2), the row path with more keys than the stack
  // (6 rows over 5000), head sizes without float lanes (8, 40), a head larger
  // than the stack chunk (4112: widened one row at a time from the heap, on
  // the decode and on the row path)
  CASES: array[0..21, 0..7] of integer = (
    (300, 1, 16, 8, 128, 0, 0, 0), (1000, 2, 8, 1, 64, 0, 1, 0),
    (251, 4, 4, 4, 32, 0, 0, 0), (383, 3, 32, 2, 128, 0, 0, 7),
    (600, 1, 4, 1, 512, 0, 0, 0), (700, 4, 8, 2, 128, 300, 1, 0),
    (511, 1, 2, 1, 272, 0, 0, 0), (300, 2, 2, 1, 1024, 0, 0, 0),
    (250, 17, 4, 2, 64, 0, 0, 0), (0, 300, 16, 8, 128, 0, 0, 0),
    (300, 40, 6, 2, 64, 0, 1, 0), (700, 37, 8, 2, 128, 300, 1, 0),
    (500, 20, 8, 1, 64, 257, 0, 12), (600, 33, 4, 1, 512, 0, 1, 0),
    (290, 40, 8, 2, 64, 300, 0, 0), (600, 48, 16, 2, 128, 333, 1, 0),
    (5000, 6, 4, 2, 64, 0, 0, 0), (900, 9, 4, 2, 64, 257, 0, 0),
    (20, 3, 2, 1, 8, 0, 0, 0), (300, 20, 4, 2, 40, 100, 1, 0),
    (300, 1, 2, 1, 4112, 0, 0, 0), (3, 2, 2, 1, 4112, 0, 0, 0));
var
  i, b, rows, past, heads, kvh, d, win, total, unseen, qw: PtrInt;
  runs, pre, r32, p32: Int64;
  q, keys, values, sinks, kw, vw, y16, y32, yr: TSingleDynArray;
  kh, vh: TWordDynArray;
  ps: PSingleArray;
  scale: double;
  backend: TInferCpuFastBackend;
  alone: TInferCpuFastBackend;
begin
  CheckUtf8(fFast.Supports(ioCausalAttention, idtF16) and
    not fExact.Supports(ioCausalAttention, idtF16) and
    not fRef.Supports(ioCausalAttention, idtF16),
    'halves announced unless exact', []);
  alone := TInferCpuFastBackend.Create(1);
  try
    for i := 0 to high(CASES) do
    begin
      past := CASES[i, 0];
      rows := CASES[i, 1];
      heads := CASES[i, 2];
      kvh := CASES[i, 3];
      d := CASES[i, 4];
      win := CASES[i, 5];
      scale := CASES[i, 7] / 10;
      qw := heads * d;
      total := past + rows;
      Fill(q, rows * qw, 5000 + i, 2);
      Fill(keys, total * kvh * d, 5100 + i, 2);
      Fill(values, total * kvh * d, 5200 + i, 2);
      ps := nil;
      if CASES[i, 6] <> 0 then
      begin
        Fill(sinks, heads, 5300 + i, 3);
        ps := pointer(sinks);
      end;
      unseen := 0;
      if (win > 0) and (past + 1 > win) then
        unseen := (past + 1 - win) * kvh * d;
      HalfCache(keys, unseen, kh, kw);
      HalfCache(values, unseen, vh, vw);
      SetLength(y16, rows * qw);
      SetLength(y32, rows * qw);
      SetLength(yr, rows * qw);
      // the reference over halves = over the singles they stand for
      fRef.CausalAttention(pointer(q), rows, heads, d, pointer(kw), pointer(vw),
        past, kvh, pointer(y32), win, ps, scale);
      fRef.CausalAttentionF16(pointer(q), rows, heads, d, pointer(kh), pointer(vh),
        past, kvh, pointer(yr), win, ps, scale);
      CheckUtf8(SameBits(pointer(yr), pointer(y32), rows * qw),
        'reference halves = singles, case %', [i]);
      for b := 0 to 3 do
      begin
        case b of
          0, 1:
            backend := fFast;
          2:
            backend := fExact;
        else
          backend := alone;
        end;
        fFast.TiledAttention := b <> 1;
        try
          runs := backend.DecodeRuns;
          pre := backend.PrefillRuns;
          backend.CausalAttention(pointer(q), rows, heads, d, pointer(kw),
            pointer(vw), past, kvh, pointer(y32), win, ps, scale);
          r32 := backend.DecodeRuns - runs;
          p32 := backend.PrefillRuns - pre;
          runs := backend.DecodeRuns;
          pre := backend.PrefillRuns;
          backend.CausalAttentionF16(pointer(q), rows, heads, d, pointer(kh),
            pointer(vh), past, kvh, pointer(y16), win, ps, scale);
          // the halves take the path of the singles (decode, prefill, rows)
          CheckUtf8((backend.DecodeRuns - runs = r32) and
            (backend.PrefillRuns - pre = p32), 'backend %: the same path, case %',
            [b, i]);
        finally
          fFast.TiledAttention := true;
        end;
        CheckUtf8(SameBits(pointer(y16), pointer(y32), rows * qw),
          'backend %: halves = singles, case %', [b, i]);
        if b = 2 then
          CheckUtf8(SameBits(pointer(y16), pointer(yr), rows * qw),
            'exact halves = reference halves, case %', [i]);
      end;
    end;
  finally
    alone.Free;
  end;
end;

procedure TTestInferFast.DeltaRuleMatchesReference;
const
  // rows, key heads, value heads, key dim, value dim, tiled (1: llama.cpp's
  // order of the value heads) - every row 5 values wider than its heads
  CASES: array[0..8, 0..5] of integer = (
    (1, 2, 2, 16, 16, 0), (9, 2, 4, 32, 16, 0), (5, 1, 3, 48, 8, 0),
    (20, 2, 2, 128, 128, 0), (4, 1, 1, 16, 8, 0), (3, 2, 2, 8, 4, 0),
    (40, 1, 2, 64, 32, 0), (9, 2, 4, 32, 16, 1), (6, 3, 9, 16, 8, 1));
var
  c, rows, kh, vh, dk, dv, group, stride, ns, ny, t, j, i: PtrInt;
  qkv, beta, decay, st0, st1, st2, st3, st4, y1, y2, y3, y4: TSingleDynArray;
  coef: array[0..1] of single;
  cmp: TInferCompare;
  a: double;
  differs: boolean;
begin
  differs := false;
  for c := 0 to high(CASES) do
  begin
    rows := CASES[c, 0];
    kh := CASES[c, 1];
    vh := CASES[c, 2];
    dk := CASES[c, 3];
    dv := CASES[c, 4];
    if CASES[c, 5] <> 0 then
      group := 1
    else
      group := vh div kh;
    stride := 2 * kh * dk + vh * dv + 5;
    Fill(qkv, rows * stride, 700 + c, 1);
    // Q and K L2-normed per head as the model feeds them: S stays bounded
    for t := 0 to rows - 1 do
      for j := 0 to 2 * kh - 1 do
      begin
        a := 0;
        for i := 0 to dk - 1 do
          a := a + Sqr(qkv[t * stride + j * dk + i]);
        a := 1 / Sqrt(a + 1e-6);
        for i := 0 to dk - 1 do
          qkv[t * stride + j * dk + i] := qkv[t * stride + j * dk + i] * a;
      end;
    // beta in 0..1, the decay in 0.5..1
    Fill(beta, rows * vh, 800 + c, 1);
    Fill(decay, rows * vh, 900 + c, 1);
    for i := 0 to rows * vh - 1 do
    begin
      beta[i] := Abs(beta[i]);
      decay[i] := 0.75 + 0.25 * decay[i];
    end;
    // a state from earlier tokens
    ns := vh * dv * dk;
    Fill(st0, ns, 1000 + c, 0.5);
    st1 := copy(st0);
    st2 := copy(st0);
    st3 := copy(st0);
    st4 := copy(st0);
    ny := rows * vh * dv;
    SetLength(y1, ny);
    SetLength(y2, ny);
    SetLength(y3, ny);
    SetLength(y4, ny);
    fRef.DeltaRule(pointer(qkv), rows, stride, kh, vh, dk, dv, group, pointer(beta),
      pointer(decay), pointer(st1), pointer(y1));
    fExact.DeltaRule(pointer(qkv), rows, stride, kh, vh, dk, dv, group, pointer(beta),
      pointer(decay), pointer(st2), pointer(y2));
    fFast.DeltaRule(pointer(qkv), rows, stride, kh, vh, dk, dv, group, pointer(beta),
      pointer(decay), pointer(st3), pointer(y3));
    NaiveDeltaRule(qkv, rows, stride, kh, vh, dk, dv, CASES[c, 5] <> 0, beta, decay,
      st4, y4);
    CheckUtf8(SameBits(pointer(y1), pointer(y2), ny) and
      SameBits(pointer(st1), pointer(st2), ns), 'delta rule exact, case %', [c]);
    cmp := InferCompare(pointer(y1), pointer(y4), ny, 1e-5, 1e-5);
    CheckUtf8(InferCompareOk(cmp), 'delta rule by definition, case %: %',
      [c, InferCompareText(cmp)]);
    cmp := InferCompare(pointer(st1), pointer(st4), ns, 1e-5, 1e-5);
    CheckUtf8(InferCompareOk(cmp), 'delta rule state by definition, case %: %',
      [c, InferCompareText(cmp)]);
    cmp := InferCompare(pointer(y3), pointer(y1), ny, 1e-5, 1e-4);
    CheckUtf8(InferCompareOk(cmp), 'delta rule float, case %: %',
      [c, InferCompareText(cmp)]);
    cmp := InferCompare(pointer(st3), pointer(st1), ns, 1e-5, 1e-4);
    CheckUtf8(InferCompareOk(cmp), 'delta rule float state, case %: %',
      [c, InferCompareText(cmp)]);
    if dk and 15 <> 0 then
      // no whole lanes: the fast backend computes as the reference
      CheckUtf8(SameBits(pointer(y1), pointer(y3), ny) and
        SameBits(pointer(st1), pointer(st3), ns), 'delta rule, key dim %', [dk])
    else if not SameBits(pointer(y1), pointer(y3), ny) then
      differs := true;
  end;
  if not Assigned(InferDeltaRowsF32) then
    exit;
  Check(differs, 'the float path computes otherwise (a test that tests something)');
  // the kernel writes its rows and outputs, nothing beyond them
  Fill(qkv, 3 * 16, 1100, 1);
  Fill(st1, 3 * 16 + 1, 1101, 1);
  st2 := copy(st1);
  SetLength(y1, 3);
  y1[2] := 12345;
  coef[0] := 0.9;
  coef[1] := 0.5;
  InferDeltaRowsF32(@st1[0], @qkv[0], @qkv[16], @qkv[32], 2, 16, @coef,
    pointer(y1));
  Check((y1[2] = 12345) and (st1[2 * 16] = st2[2 * 16]) and
    (st1[3 * 16] = st2[3 * 16]), 'delta kernel: nothing beyond its rows');
  InferDeltaRowsF32(@st1[0], @qkv[0], @qkv[16], @qkv[32], 0, 16, @coef,
    @y1[2]);
  Check(y1[2] = 12345, 'delta kernel: no row, nothing written');
end;

procedure TTestInferFast.ThreadPoolRunsEveryItemOnce;
var
  pool: TInferThreadPool;
  run, n, i, bad: integer;
  raised: boolean;
begin
  pool := TInferThreadPool.Create(5);
  try
    bad := 0;
    // a burst of jobs of every size: tickets of one job never leak into the next
    for run := 1 to 3000 do
    begin
      n := 1 + (run * 7919) mod 97;
      SetLength(fHits, n);
      FillCharFast(pointer(fHits)^, n * SizeOf(integer), 0);
      pool.Run(CountHit, n);
      for i := 0 to n - 1 do
        if fHits[i] <> 1 then
          inc(bad);
    end;
    CheckEqual(bad, 0, 'every item exactly once over 3000 jobs');
    // sizes 8, 2, 8, 1 in turn: a late worker holding an older snapshot must
    // never mix one job's Count with another's Base (seqlock, not Count twice)
    bad := 0;
    for run := 1 to 20000 do
    begin
      case run and 3 of
        0, 2:
          n := 8;
        1:
          n := 2;
      else
        n := 1;
      end;
      SetLength(fHits, n);
      FillCharFast(pointer(fHits)^, n * SizeOf(integer), 0);
      pool.Run(CountHit, n);
      for i := 0 to n - 1 do
        if fHits[i] <> 1 then
          inc(bad);
    end;
    CheckEqual(bad, 0, 'every item exactly once over 20000 jobs of 8, 2, 8, 1');
    // the ticket counter restarts before it wraps: jobs across the restart
    pool.Ticket := $40000000 - 100;
    bad := 0;
    for run := 1 to 200 do
    begin
      n := 1 + run mod 9;
      SetLength(fHits, n);
      FillCharFast(pointer(fHits)^, n * SizeOf(integer), 0);
      pool.Run(CountHit, n);
      for i := 0 to n - 1 do
        if fHits[i] <> 1 then
          inc(bad);
    end;
    CheckEqual(bad, 0, 'every item exactly once across the ticket restart');
    CheckUtf8(cardinal(pool.Ticket) < $40000000, 'ticket counter restarted');
    // an exception in one item reaches the caller; the others still ran
    SetLength(fHits, 50);
    FillCharFast(pointer(fHits)^, 50 * SizeOf(integer), 0);
    raised := false;
    try
      pool.Run(FailOne, 50);
    except
      on E: EInferError do
        raised := PosEx('item 13', StringToUtf8(E.Message)) > 0;
    end;
    CheckUtf8(raised, 'the item exception reaches Run');
    bad := 0;
    for i := 0 to 49 do
      if (i <> 13) and (fHits[i] <> 1) then
        inc(bad);
    CheckEqual(bad, 0, 'the other items ran once');
    // the pool is usable after an exception
    SetLength(fHits, 20);
    FillCharFast(pointer(fHits)^, 20 * SizeOf(integer), 0);
    pool.Run(CountHit, 20);
    bad := 0;
    for i := 0 to 19 do
      if fHits[i] <> 1 then
        inc(bad);
    CheckEqual(bad, 0, 'next job after an exception');
  finally
    pool.Free;
  end;
end;

procedure TTestInferFast.WaitForPeer(aItem, aWorker: integer);
var
  stop: Int64;
begin
  // every item waits (up to 5 s) until a second item has started - on
  // another thread, since this one waits: the pool's threads must take part,
  // whatever the scheduler
  MarkWorker(aItem, aWorker);
  InterlockedIncrement(fPeers);
  stop := GetTickCount64 + 5000;
  while (fPeers < 2) and (GetTickCount64 < stop) do
    SwitchToThread;
end;

procedure TTestInferFast.ThreadPoolWorkerIndex;
var
  pool: TInferThreadPool;
  owner: array[0..5] of PtrUInt; // the thread of each index, over all runs
  run, n, i, j, bad, outside: integer;
  raised, other: boolean;
begin
  fFail := -1;
  pool := TInferThreadPool.Create(5);
  try
    FillCharFast(owner, SizeOf(owner), 0);
    owner[0] := PtrUInt(GetCurrentThreadId);
    bad := 0;
    outside := 0;
    for run := 1 to 3000 do
    begin
      n := 1 + (run * 7919) mod 97;
      SetLength(fHits, n);
      SetLength(fWorkerOf, n);
      SetLength(fThreadOf, n);
      FillCharFast(pointer(fHits)^, n * SizeOf(integer), 0);
      pool.RunWorkers(MarkWorker, n);
      for i := 0 to n - 1 do
        if fHits[i] <> 1 then
          inc(bad)
        else if (fWorkerOf[i] < 0) or (fWorkerOf[i] > pool.Workers) then
          inc(outside)
        else if owner[fWorkerOf[i]] = 0 then
          owner[fWorkerOf[i]] := fThreadOf[i]
        else if owner[fWorkerOf[i]] <> fThreadOf[i] then
          inc(outside);
    end;
    CheckEqual(bad, 0, 'every item exactly once');
    CheckEqual(outside, 0, 'index in 0..Workers, the same thread for an index');
    for i := 0 to high(owner) do
      if owner[i] <> 0 then
      begin
        for j := 0 to i - 1 do
          if owner[j] = owner[i] then
            inc(bad);
      end;
    CheckEqual(bad, 0, 'one thread, one index');
    // the workers take part: an item waits until another thread took one
    SetLength(fHits, 8);
    SetLength(fWorkerOf, 8);
    SetLength(fThreadOf, 8);
    FillCharFast(pointer(fHits)^, 8 * SizeOf(integer), 0);
    fPeers := 0;
    pool.RunWorkers(WaitForPeer, 8);
    other := false;
    for i := 1 to 7 do
      if fThreadOf[i] <> fThreadOf[0] then
        other := true;
    Check(other, 'a pool thread ran an item');
    // an exception in one item reaches the caller; the others still ran
    SetLength(fHits, 50);
    SetLength(fWorkerOf, 50);
    SetLength(fThreadOf, 50);
    FillCharFast(pointer(fHits)^, 50 * SizeOf(integer), 0);
    fFail := 13;
    raised := false;
    try
      pool.RunWorkers(MarkWorker, 50);
    except
      on E: EInferError do
        raised := PosEx('item 13', StringToUtf8(E.Message)) > 0;
    end;
    fFail := -1;
    CheckUtf8(raised, 'the item exception reaches RunWorkers');
    bad := 0;
    for i := 0 to 49 do
      if (i <> 13) and (fHits[i] <> 1) then
        inc(bad);
    CheckEqual(bad, 0, 'the other items ran once');
    // Run after RunWorkers: the plain job again, not the one with an index
    SetLength(fHits, 20);
    FillCharFast(pointer(fHits)^, 20 * SizeOf(integer), 0);
    FillCharFast(pointer(fWorkerOf)^, 20 * SizeOf(integer), $ff);
    pool.Run(CountHit, 20);
    bad := 0;
    for i := 0 to 19 do
      if (fHits[i] <> 1) or (fWorkerOf[i] <> -1) then
        inc(bad);
    CheckEqual(bad, 0, 'Run after RunWorkers');
  finally
    pool.Free;
  end;
  // no worker thread: every item on the caller, index 0
  pool := TInferThreadPool.Create(0);
  try
    SetLength(fHits, 10);
    SetLength(fWorkerOf, 10);
    SetLength(fThreadOf, 10);
    FillCharFast(pointer(fHits)^, 10 * SizeOf(integer), 0);
    FillCharFast(pointer(fWorkerOf)^, 10 * SizeOf(integer), $ff);
    pool.RunWorkers(MarkWorker, 10);
    bad := 0;
    for i := 0 to 9 do
      if (fHits[i] <> 1) or (fWorkerOf[i] <> 0) then
        inc(bad);
    CheckEqual(bad, 0, 'without workers: index 0, every item once');
  finally
    pool.Free;
  end;
end;

type
  /// computes one Q8_0 Linear in a loop through a shared backend
  TLinearCaller = class(TThread)
  protected
    fBackend: TInferBackend;
    fX, fBias: TSingleDynArray;
    fW: RawByteString;
    fRows, fIn, fOut: integer;
    procedure Execute; override;
  public
    Result: TSingleDynArray;
    Mismatch: boolean;
    Done: integer;
    Expected: TSingleDynArray;
  end;

procedure TLinearCaller.Execute;
var
  i: integer;
begin
  SetLength(Result, fRows * fOut);
  for i := 1 to 30 do
  begin
    fBackend.Linear(pointer(fX), fRows, fIn, InferWeight(pointer(fW), idtQ8_0),
      fOut, pointer(fBias), pointer(Result));
    if not SameBits(pointer(Result), pointer(Expected), fRows * fOut) then
      Mismatch := true;
    inc(Done);
  end;
end;

type
  /// computes one Attention in a loop through a shared backend
  TAttentionCaller = class(TThread)
  protected
    fBackend: TInferBackend;
    fQ, fK, fV, fS: TSingleDynArray;
    fKeep: TIntegerDynArray;
    fSeq, fHeads, fDim: integer;
    procedure Execute; override;
  public
    Result: TSingleDynArray;
    Mismatch: boolean;
    Done: integer;
    Expected: TSingleDynArray;
  end;

procedure TAttentionCaller.Execute;
var
  i: integer;
begin
  SetLength(Result, fSeq * fHeads * fDim);
  SetLength(fS, fSeq * fSeq);
  for i := 1 to 40 do
  begin
    fBackend.Attention(pointer(fQ), pointer(fK), pointer(fV), fSeq, fHeads, fDim,
      pointer(fKeep), pointer(fS), pointer(Result));
    if not SameBits(pointer(Result), pointer(Expected), length(Result)) then
      Mismatch := true;
    inc(Done);
  end;
end;

type
  /// computes one CausalAttentionF16 in a loop through a shared backend
  TCausalF16Caller = class(TThread)
  protected
    fBackend: TInferBackend;
    fQ: TSingleDynArray;
    fK, fV: TWordDynArray;
    fRows, fPast, fHeads, fKvHeads, fDim: integer;
    procedure Execute; override;
  public
    Result: TSingleDynArray;
    Mismatch: boolean;
    Done: integer;
    Expected: TSingleDynArray;
  end;

procedure TCausalF16Caller.Execute;
var
  i: integer;
begin
  SetLength(Result, fRows * fHeads * fDim);
  for i := 1 to 30 do
  begin
    fBackend.CausalAttentionF16(pointer(fQ), fRows, fHeads, fDim, pointer(fK),
      pointer(fV), fPast, fKvHeads, pointer(Result));
    if not SameBits(pointer(Result), pointer(Expected), length(Result)) then
      Mismatch := true;
    inc(Done);
  end;
end;

procedure TTestInferFast.ConcurrentCallersAreCorrect;
var
  c: array[0..1] of TLinearCaller;
  a: array[0..1] of TAttentionCaller;
  f: array[0..1] of TCausalF16Caller;
  i, j: PtrInt;
  sc, wide: TSingleDynArray;
  alone: TInferCpuFastBackend;
begin
  // the expected bits: the fast arithmetic on one thread - a caller finding the
  // pool busy must compute exactly that, not fall back to another arithmetic
  alone := TInferCpuFastBackend.Create(1);
  try
  for i := 0 to 1 do
  begin
    c[i] := TLinearCaller.Create(true);
    c[i].fBackend := fFast;
    c[i].fRows := 9 + i;
    c[i].fIn := 256;
    c[i].fOut := 96 + i * 32;
    Fill(c[i].fX, c[i].fRows * c[i].fIn, 500 + i, 2);
    Fill(c[i].fBias, c[i].fOut, 600 + i, 1);
    c[i].fW := RandomQ8(c[i].fOut, c[i].fIn, 700 + i);
    SetLength(c[i].Expected, c[i].fRows * c[i].fOut);
    alone.Linear(pointer(c[i].fX), c[i].fRows, c[i].fIn,
      InferWeight(pointer(c[i].fW), idtQ8_0), c[i].fOut, pointer(c[i].fBias),
      pointer(c[i].Expected));
  end;
  finally
    alone.Free;
  end;
  try
    for i := 0 to 1 do
      {$ifdef HASTTHREADSTART} c[i].Start; {$else} c[i].Resume; {$endif}
    for i := 0 to 1 do
      c[i].WaitFor;
    for i := 0 to 1 do
      CheckUtf8(not c[i].Mismatch and (c[i].Done = 30) and (c[i].FatalException = nil),
        'caller % always right (pool or own thread), every round done', [i]);
  finally
    for i := 0 to 1 do
      c[i].Free;
  end;
  // exact mode under concurrency: whoever gets the pool, both callers compute
  // the reference bits (a serial caller keeps the backend's arithmetic)
  for i := 0 to 1 do
  begin
    a[i] := TAttentionCaller.Create(true);
    a[i].fBackend := fExact;
    a[i].fSeq := 20 + i * 5;
    a[i].fHeads := 4;
    a[i].fDim := 64;
    Fill(a[i].fQ, a[i].fSeq * 256, 800 + i, 1);
    Fill(a[i].fK, a[i].fSeq * 256, 810 + i, 1);
    Fill(a[i].fV, a[i].fSeq * 256, 820 + i, 2);
    SetLength(a[i].fKeep, a[i].fSeq);
    for j := 0 to a[i].fSeq - 1 do
      a[i].fKeep[j] := 1;
    SetLength(a[i].Expected, a[i].fSeq * 256);
    SetLength(sc, a[i].fSeq * a[i].fSeq);
    fRef.Attention(pointer(a[i].fQ), pointer(a[i].fK), pointer(a[i].fV), a[i].fSeq,
      4, 64, pointer(a[i].fKeep), pointer(sc), pointer(a[i].Expected));
  end;
  try
    for i := 0 to 1 do
      {$ifdef HASTTHREADSTART} a[i].Start; {$else} a[i].Resume; {$endif}
    for i := 0 to 1 do
      a[i].WaitFor;
    for i := 0 to 1 do
      CheckUtf8(not a[i].Mismatch and (a[i].Done = 40) and (a[i].FatalException = nil),
        'exact attention caller % = reference, every round done', [i]);
  finally
    for i := 0 to 1 do
      a[i].Free;
  end;
  // halves under concurrency: a decode call and a prefill call share the
  // backend - whoever finds the pool busy computes the same bits on its own
  // thread (CausalRows with the chunks on its stack, no shared buffer)
  alone := TInferCpuFastBackend.Create(1);
  try
    for i := 0 to 1 do
    begin
      f[i] := TCausalF16Caller.Create(true);
      f[i].fBackend := fFast;
      f[i].fRows := 1 + i * 39;
      f[i].fPast := 3000 - i * 2400;
      f[i].fHeads := 8;
      f[i].fKvHeads := 2;
      f[i].fDim := 64;
      Fill(f[i].fQ, f[i].fRows * 512, 900 + i, 2);
      Fill(sc, (f[i].fPast + f[i].fRows) * 128, 910 + i, 2);
      HalfCache(sc, 0, f[i].fK, wide);
      Fill(sc, (f[i].fPast + f[i].fRows) * 128, 920 + i, 2);
      HalfCache(sc, 0, f[i].fV, wide);
      SetLength(f[i].Expected, f[i].fRows * 512);
      alone.CausalAttentionF16(pointer(f[i].fQ), f[i].fRows, 8, 64,
        pointer(f[i].fK), pointer(f[i].fV), f[i].fPast, 2, pointer(f[i].Expected));
    end;
  finally
    alone.Free;
  end;
  try
    for i := 0 to 1 do
      {$ifdef HASTTHREADSTART} f[i].Start; {$else} f[i].Resume; {$endif}
    for i := 0 to 1 do
      f[i].WaitFor;
    for i := 0 to 1 do
      CheckUtf8(not f[i].Mismatch and (f[i].Done = 30) and (f[i].FatalException = nil),
        'half attention caller % = one thread, every round done', [i]);
  finally
    for i := 0 to 1 do
      f[i].Free;
  end;
end;

procedure TTestInferFast.ForwardIsBitIdentical;
var
  dir, gguf: TFileName;
  m1, m2, m3: TXlmrModel;
  c1, c2, c3: TXlmrContext;
  ids: array[0..63] of integer;
  i: PtrInt;
  e1, e2, e3: TInferEmbedder;
  v1, v2, v3: TSingleDynArray;
  cmp: TInferCompare;
  e: double;
const
  TEXT = 'Kupferrohr 15 mm in Wand verlegen, inkl. Befestigung';
begin
  dir := FindInferRefDir('tiny-gguf');
  if CheckFailed(dir <> '', 'tiny-gguf found') then
    exit;
  m1 := TXlmrModel.CreateFromGguf(dir + 'model.gguf', fRef);
  m2 := TXlmrModel.CreateFromGguf(dir + 'model.gguf', fExact);
  m3 := TXlmrModel.CreateFromGguf(dir + 'model.gguf', fFast);
  c1 := TXlmrContext.Create;
  c2 := TXlmrContext.Create;
  c3 := TXlmrContext.Create;
  try
    for i := 0 to 35 do
      ids[i] := 4 + (i * 37) mod 59;
    ids[0] := 0;
    ids[35] := 2;
    m1.Forward(c1, @ids, 1, 36);
    m2.Forward(c2, @ids, 1, 36);
    m3.Forward(c3, @ids, 1, 36);
    CheckUtf8(SameBits(pointer(c1.Hidden), pointer(c2.Hidden), c1.HiddenCount),
      'tiny GGUF, 36 tokens, exact mode');
    e := RelError(pointer(c3.Hidden), pointer(c1.Hidden), c1.HiddenCount);
    CheckUtf8(e <= 1e-3, 'tiny GGUF, fast mode: relative error %', [e]);
  finally
    c3.Free;
    c2.Free;
    c1.Free;
    m3.Free;
    m2.Free;
    m1.Free;
  end;
  gguf := FindBgeM3Gguf;
  if gguf = '' then
  begin
    AddConsole('SKIP BGE-M3 Q8 against the reference: no vendor/models/bge-m3-q8_0.gguf');
    exit;
  end;
  // one embedder at a time: three mappings of the 634 MB file would not fit
  // the address space of a 32-bit process
  e1 := TInferEmbedder.CreateFromGguf(gguf, fRef);
  try
    v1 := e1.Embed([TEXT]);
  finally
    e1.Free;
  end;
  e2 := TInferEmbedder.CreateFromGguf(gguf, fExact);
  try
    v2 := e2.Embed([TEXT]);
  finally
    e2.Free;
  end;
  e3 := TInferEmbedder.CreateFromGguf(gguf, fFast);
  try
    v3 := e3.Embed([TEXT]);
    CheckUtf8(SameBits(pointer(v1), pointer(v2), length(v1)),
      'BGE-M3 Q8 vector, exact mode = reference');
    cmp := InferCompare(pointer(v3), pointer(v1), length(v1), 1, 1);
    // float lanes against double: the activation quantization amplifies the
    // rounding differences (measured 0.99981); the gate against the FP32
    // vectors is the corpus test in test.infer.gguf
    CheckUtf8(cmp.Cosine >= 0.9995, 'BGE-M3 Q8 vector, fast mode: cosine %',
      [cmp.Cosine]);
  finally
    e3.Free;
  end;
end;

procedure TTestInferFast.NativeEmbedderAdapter;
var
  dir: TFileName;
  a, b: IEmbedder;
  v: TLlmEmbedding;
  vs: TLlmEmbeddingDynArray;
  texts: TRawUtf8DynArray;
  long: RawUtf8;
  i: PtrInt;
  refused: boolean;
begin
  dir := FindInferRefDir('tiny-gguf');
  if CheckFailed(dir <> '', 'tiny-gguf found') then
    exit;
  a := SharedNativeEmbedder(StringToUtf8(dir + 'model.gguf'), 'tiny-test', 2);
  b := SharedNativeEmbedder('ignored once cached', 'tiny-test');
  CheckUtf8(a = b, 'one instance per model name');
  CheckEqual(a.Model, 'tiny-test', 'model name');
  v := a.Embed('the abc');
  CheckEqual(length(v), 32, 'tiny dimension');
  SetLength(texts, 3);
  texts[0] := 'abc';
  texts[1] := 'the abc';
  texts[2] := 'in the end';
  vs := a.EmbedBatch(texts);
  CheckEqual(length(vs), 3, 'one vector per text');
  CheckUtf8(CompareMem(pointer(vs[1]), pointer(v), 32 * SizeOf(single)),
    'EmbedBatch = Embed');
  long := '';
  for i := 1 to 40 do
    long := long + 'the ';
  refused := false;
  try
    a.Embed(long);
  except
    on EInferError do
      refused := true;
  end;
  CheckUtf8(refused, 'too many tokens refused, never cut');
end;

end.
