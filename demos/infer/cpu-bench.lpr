// LandrixAI - what this computer allows the CPU backend (backlog B34, step 1)
// - memory bandwidth over arrays far larger than the caches, on the threads of
//   the backend: "read" runs the float row kernel over the memory (as a decode
//   step reads its weights), "triad" is a[i] := b[i] + s * c[i] in doubles,
//   counted as 24 bytes per element (the transfer that brings a line of a into
//   the cache before it is written is not counted)
// - read bandwidth / bytes of the weights read per token = an estimate of the
//   ceiling of the decode, to compare with the tokens/s of llm-bench (the read
//   test computes too, so it is no strict bound)
// - GFLOP/s (2 * rows * inputs * outputs) of TInferBackend.Linear with F32 and
//   Q8_0 weights in the shapes of a prefill - for Q8_0 those of the same product
//   in floats, as its kernels multiply integers -, beside cblas_sgemm of a BLAS
//   library when one is given; the F32 results of both are compared, so that a
//   wrong call cannot pass for a fast one
//
//   usage: cpu-bench [threads=0 (default of the backend)] [BLAS library | -]
//                    [BLAS threads=0 (as the library starts)] [MiB per array=512]
//   e.g.   cpu-bench 0 libopenblas.dll
//          cpu-bench 0 /System/Library/Frameworks/Accelerate.framework/Accelerate
program cpu.bench;

{$I mormot.defines.inc}

{$ifdef OSWINDOWS}
  {$apptype console}
{$endif OSWINDOWS}

uses
  {$I mormot.uses.inc}
  sysutils,
  mormot.core.base,
  mormot.core.os,
  mormot.core.unicode,
  mormot.core.text,
  mormot.ai.infer.tensor,
  mormot.ai.infer.backend,
  mormot.ai.infer.backend.cpu,
  mormot.ai.infer.kernels;

const
  /// timed runs of each measurement: the median and the best are reported
  RUNS = 7;
  /// singles per row of the read test: 4 KB
  READ_DIM = 1024;
  /// rows of READ_DIM singles, or 512 doubles, per work item: 1 MiB
  ITEM_ROWS = 256;
  ROWS = 512;
  SHAPES: array[0..3, 0..1] of integer = ( // inputs, outputs
    (1024, 1024), (1024, 3072), (3072, 1024), (4096, 4096));
  // the constants of cblas.h
  CBLAS_ROW_MAJOR = 101;
  CBLAS_NO_TRANS = 111;
  CBLAS_TRANS = 112;

type
  TCblasSgemm = procedure(order, transA, transB, m, n, k: integer; alpha: single;
    a: pointer; lda: integer; b: pointer; ldb: integer; beta: single; c: pointer;
    ldc: integer); cdecl;
  TBlasSetThreads = procedure(aThreads: integer); cdecl;

  TTimes = array[0..RUNS - 1] of Int64;

  /// the jobs of the memory test: one item is 1 MiB of each array
  TMemoryTest = class
  public
    A, B, C: TDoubleDynArray;
    Sum: array of double; // one per item: the reads cannot be left out
    procedure Fill(aItem: integer);
    procedure Read(aItem: integer);
    procedure Triad(aItem: integer);
  end;

procedure TMemoryTest.Fill(aItem: integer);
var
  i, first: PtrInt;
begin
  first := PtrInt(aItem) * ITEM_ROWS * (READ_DIM shr 1);
  for i := first to first + ITEM_ROWS * (READ_DIM shr 1) - 1 do
  begin
    A[i] := 0;
    B[i] := 1;
    C[i] := 2;
  end;
end;

procedure TMemoryTest.Read(aItem: integer);
var
  q: array[0..READ_DIM - 1] of single;
  dots: array[0..ITEM_ROWS - 1] of single;
  i: PtrInt;
  s: double;
begin
  for i := 0 to READ_DIM - 1 do
    q[i] := 0.5;
  InferDotsF32(@q, @B[PtrInt(aItem) * ITEM_ROWS * (READ_DIM shr 1)],
    READ_DIM * SizeOf(single), ITEM_ROWS, READ_DIM, @dots);
  s := 0;
  for i := 0 to ITEM_ROWS - 1 do
    s := s + dots[i];
  Sum[aItem] := s;
end;

procedure TMemoryTest.Triad(aItem: integer);
var
  x, y, z: PDoubleArray;
  i, first: PtrInt;
begin
  first := PtrInt(aItem) * ITEM_ROWS * (READ_DIM shr 1);
  x := @A[first];
  y := @B[first];
  z := @C[first];
  for i := 0 to ITEM_ROWS * (READ_DIM shr 1) - 1 do
    x^[i] := y^[i] + 3.0 * z^[i];
end;

/// sorts the times: [0] is the best, [RUNS div 2] the median
procedure Sort(var aTimes: TTimes);
var
  i, j: integer;
  t: Int64;
begin
  for i := 1 to RUNS - 1 do
    for j := i downto 1 do
      if aTimes[j] < aTimes[j - 1] then
      begin
        t := aTimes[j];
        aTimes[j] := aTimes[j - 1];
        aTimes[j - 1] := t;
      end;
  if aTimes[0] <= 0 then
    raise Exception.Create('a run took no measurable time');
end;

procedure Memory(aBackend: TInferBackend; aMegaBytes: integer);
var
  m: TMemoryTest;
  times: TTimes;
  t0, t1, count: Int64;
  i, r: integer;
begin
  m := TMemoryTest.Create;
  try
    count := Int64(aMegaBytes) shl 17; // doubles per array
    SetLength(m.A, count);
    SetLength(m.B, count);
    SetLength(m.C, count);
    SetLength(m.Sum, aMegaBytes);
    aBackend.RunItems(m.Fill, aMegaBytes);
    if Assigned(InferDotsF32) then
    begin
      for r := 0 to RUNS - 1 do
      begin
        QueryPerformanceMicroSeconds(t0);
        aBackend.RunItems(m.Read, aMegaBytes);
        QueryPerformanceMicroSeconds(t1);
        times[r] := t1 - t0;
      end;
      for i := 1 to aMegaBytes - 1 do
        if m.Sum[i] <> m.Sum[0] then // the same values in every item
          raise Exception.CreateFmt('read: item %d differs', [i]);
      Sort(times);
      ConsoleWrite('memory read: % GB/s (best %)',
        [count * 8 / 1000 / times[RUNS shr 1], count * 8 / 1000 / times[0]]);
    end
    else
      ConsoleWrite('memory read: no float row kernel on this CPU');
    for r := 0 to RUNS - 1 do
    begin
      QueryPerformanceMicroSeconds(t0);
      aBackend.RunItems(m.Triad, aMegaBytes);
      QueryPerformanceMicroSeconds(t1);
      times[r] := t1 - t0;
    end;
    for i := 0 to aMegaBytes - 1 do
      if m.A[Int64(i) shl 17] <> 7 then
        raise Exception.CreateFmt('triad: item %d is wrong', [i]);
    Sort(times);
    ConsoleWrite('memory triad: % GB/s (best %)',
      [count * 24 / 1000 / times[RUNS shr 1], count * 24 / 1000 / times[0]]);
  finally
    m.Free;
  end;
end;

/// GFLOP/s of the median and of the best run
function Flops(aIn, aOut: PtrInt; var aTimes: TTimes): RawUtf8;
var
  ops: double;
begin
  Sort(aTimes);
  ops := 2.0 * ROWS * aIn * aOut / 1000;
  FormatUtf8('% GFLOP/s (best %)',
    [ops / aTimes[RUNS shr 1], ops / aTimes[0]], result);
end;

procedure Products(aBackend: TInferBackend; aIn, aOut: PtrInt;
  aSgemm: TCblasSgemm);
var
  x, w, y, z: TSingleDynArray;
  q: array of TInferBlockQ8_0;
  weight: TInferWeight;
  times: TTimes;
  t0, t1: Int64;
  i, r: PtrInt;
  diff, max: double;
begin
  SetLength(x, ROWS * aIn);
  SetLength(w, aIn * aOut);
  SetLength(y, ROWS * aOut);
  RandSeed := 34;
  for i := 0 to high(x) do
    x[i] := Random - 0.5;
  for i := 0 to high(w) do
    w[i] := Random - 0.5;
  weight.Data := pointer(w);
  weight.DType := idtF32;
  aBackend.Linear(pointer(x), ROWS, aIn, weight, aOut, nil, pointer(y));
  for r := 0 to RUNS - 1 do
  begin
    QueryPerformanceMicroSeconds(t0);
    aBackend.Linear(pointer(x), ROWS, aIn, weight, aOut, nil, pointer(y));
    QueryPerformanceMicroSeconds(t1);
    times[r] := t1 - t0;
  end;
  ConsoleWrite('% rows, % inputs, % outputs:', [ROWS, aIn, aOut]);
  ConsoleWrite('  F32    %', [Flops(aIn, aOut, times)]);
  if Assigned(aSgemm) then
  begin
    SetLength(z, ROWS * aOut);
    for r := -1 to RUNS - 1 do // the first one warms up
    begin
      QueryPerformanceMicroSeconds(t0);
      aSgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_TRANS, ROWS, aOut, aIn, 1,
        pointer(x), aIn, pointer(w), aIn, 0, pointer(z), aOut);
      QueryPerformanceMicroSeconds(t1);
      if r >= 0 then
        times[r] := t1 - t0;
    end;
    diff := 0;
    max := 0;
    for i := 0 to high(y) do
    begin
      if Abs(y[i] - z[i]) > diff then
        diff := Abs(y[i] - z[i]);
      if Abs(y[i]) > max then
        max := Abs(y[i]);
    end;
    ConsoleWrite('  sgemm  %, largest difference % of %',
      [Flops(aIn, aOut, times), diff, max]);
    if not (diff <= max * 1e-4) then
      raise Exception.Create('sgemm and Linear disagree');
  end;
  SetLength(q, (aIn shr 5) * aOut);
  InferQuantizeRowQ8_0(pointer(w), length(w), pointer(q));
  weight.Data := pointer(q);
  weight.DType := idtQ8_0;
  aBackend.Linear(pointer(x), ROWS, aIn, weight, aOut, nil, pointer(y));
  for r := 0 to RUNS - 1 do
  begin
    QueryPerformanceMicroSeconds(t0);
    aBackend.Linear(pointer(x), ROWS, aIn, weight, aOut, nil, pointer(y));
    QueryPerformanceMicroSeconds(t1);
    times[r] := t1 - t0;
  end;
  ConsoleWrite('  Q8_0   %', [Flops(aIn, aOut, times)]);
end;

/// a procedure of the BLAS library, nil if it has none of that name
function BlasProc(aLib: TLibHandle; const aName: RawUtf8): pointer;
begin
  result := LibraryResolve(aLib, pointer(aName));
end;

var
  backend: TInferCpuFastBackend;
  lib: TLibHandle;
  sgemm: TCblasSgemm;
  setThreads: TBlasSetThreads;
  name: TFileName;
  s, blasThreads, megaBytes: integer;
begin
  name := '';
  if (ParamCount >= 2) and (ParamStr(2) <> '-') then
    name := ParamStr(2);
  blasThreads := StrToIntDef(ParamStr(3), 0);
  megaBytes := StrToIntDef(ParamStr(4), 512);
  if megaBytes < 1 then
    megaBytes := 1;
  lib := 0;
  sgemm := nil;
  backend := TInferCpuFastBackend.Create(StrToIntDef(ParamStr(1), 0));
  try
    ConsoleWrite('backend: % threads of % logical CPUs, Q8_0 kernel %',
      [backend.Threads, SystemInfo.dwNumberOfProcessors, InferQ8KernelName]);
    if name <> '' then
    begin
      lib := LibraryOpen(name);
      if lib = 0 then
        raise Exception.CreateFmt('cannot load %s', [name]);
      sgemm := TCblasSgemm(BlasProc(lib, 'cblas_sgemm'));
      if not Assigned(sgemm) then
        raise Exception.CreateFmt('no cblas_sgemm in %s', [name]);
      setThreads := TBlasSetThreads(BlasProc(lib, 'openblas_set_num_threads'));
      if (blasThreads > 0) and Assigned(setThreads) then
        setThreads(blasThreads)
      else if blasThreads > 0 then
        ConsoleWrite('BLAS threads: the library has no call to set them');
    end;
    Memory(backend, megaBytes);
    for s := low(SHAPES) to high(SHAPES) do
      Products(backend, SHAPES[s, 0], SHAPES[s, 1], sgemm);
  finally
    backend.Free;
    if lib <> 0 then
      LibraryClose(lib);
  end;
end.
