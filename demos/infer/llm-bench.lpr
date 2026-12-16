// LandrixAI - speed of the native Qwen3 decoder (phase 3 of
// docs/native-inference.md)
// - feeds a prompt of a given length in one pass (prefill), then generates
//   tokens one by one through the KV cache (decode), greedy, and reports
//   tokens/s of both, the share of the matrix products (backend Linear) and
//   the peak memory
//
//   usage: llm-bench [model folder | file.gguf] [prompt tokens=200] [new tokens=32]
//                    [threads=0 (default) | ref | exact | vulkan | cuda]
//                    [q8 (default) | q4 | f32]
//   - ref: the scalar reference backend; exact: TInferCpuFastBackend with
//     Exact = true; vulkan: the whole forward pass on the Vulkan device
//     (TQwen3Vulkan, phase 4d); cuda: the same on the CUDA device (TQwen3Cuda,
//     backlog B3); otherwise TInferCpuFastBackend in its float mode
//   - LAI_KV_F32=1: vulkan and cuda keep the KV cache in floats instead of
//     half floats (TQwen3Vulkan.KvF16, TQwen3Cuda.KvF16)
//   - LAI_KV_F16=1: the CPU keeps the KV cache in half floats instead of
//     floats (TDecoderModel.KvF16; not with ref or exact)
//   - LAI_ATTN_ROWS=1: the CPU attention without the tiled prefill path
//     (TInferCpuFastBackend.TiledAttention false), for A/B measurements
//   - LAI_SPLIT_KEYS, LAI_SPLIT_GROUPS (vulkan, cuda): SplitKeys and
//     SplitGroups of the device; LAI_DECODE_ATTN=0/1 (vulkan, cuda):
//     UseDecodeAttention; LAI_DECODE_GROUPS, LAI_DECODE_KEYS (vulkan):
//     DecodeGroups and DecodeKeys - for
//     tuning; the device decode prints a hash of the greedy tokens (after 16
//     steps / all), to see that two settings decode alike
//   - LAI_ROUTE_HOST=1: a model with experts chooses them on the host in
//     every decode step too (RouteOnDevice false), for comparison
//   - the KV cache is laid out for prompt + new tokens from the start
//     (TDecoderContext.Reserve): the decode never stops to grow it
//   - LAI_VULKAN_COOPMAT=0: the Vulkan device without its matrix units
//     (TInferVulkan.CoopMat, backlog B31)
//   - LAI_COOPMAT=0 (vulkan): the device with its matrix units, but the
//     products not on them (TInferVulkanBackend.UseCoopMat); with
//     LAI_FLASH_CM=0 too, nothing runs on them
//   - LAI_CHUNK_ROWS=<n> (vulkan, cuda): token rows per chunk of the prefill
//     at most (Qwen3VulkanChunkRows, Qwen3CudaChunkRows; default 1024)
//   - LAI_FLASH_CM=0 (vulkan): the prefill attention without the matrix units
//     (TQwen3Vulkan.UseFlashCm)
//   - LAI_FLASH_CM_SPLIT_KEYS, LAI_FLASH_CM_SPLIT_GROUPS (vulkan): its key
//     ranges (TQwen3Vulkan.FlashCmSplitKeys, FlashCmSplitGroups)
//   - LAI_CM_SPLIT_GROUPS, LAI_CM_SPLIT_MIN_K (vulkan): split-K of the
//     products on the matrix units (TInferVulkanBackend.CmSplitGroups,
//     CmSplitMinK; groups 0: no split)
//   - LAI_CM_HALF=0 (vulkan): those products without their activations
//     converted to half floats once per input (UseCmHalf)
//   - LAI_FUSE_HALF=0 (vulkan): those half floats converted by tohalf.comp,
//     not written by the kernels that make the activations
//     (TQwen3Vulkan.FuseHalfInputs)
//   - LAI_FOLD_SUMS=0 (vulkan): the partial sums of the split O and down
//     projections summed by splitsum.comp, not by addnorm.comp
//     (TQwen3Vulkan.FoldSplitSums)
//   - LAI_MMA=0 (cuda): the prefill products without the tensor cores
//     (gemm8 instead of gemmmma, TInferCudaBackend.UseMma);
//     LAI_MMA_SPLIT_BLOCKS, LAI_MMA_SPLIT_MIN_K: their split-K
//     (TInferCudaBackend.MmaSplitBlocks, MmaSplitMinK; blocks 0: no split);
//     LAI_MMA_HALF=0: every product converts its activations itself
//     (TInferCudaBackend.UseMmaHalf); LAI_MMA_SIDE=0: the products on one
//     input one after another (TInferCudaBackend.UseMmaSide)
//   - LAI_MMA_ATTENTION=0 (cuda): the prefill attention through attention16
//     instead of attnmma on the tensor cores (TQwen3Cuda.UseMmaAttention);
//     LAI_MMA_SPLIT_KEYS, LAI_MMA_SPLIT_GROUPS: its key ranges
//     (TQwen3Cuda.MmaSplitKeys, MmaSplitGroups)
//   - LAI_VULKAN_PROFILE=1 (vulkan), LAI_CUDA_PROFILE=1 (cuda): the GPU time
//     per kernel of the timed prefill and decode (TInferVulkan.Profile,
//     TInferCuda.Profile); LAI_CUDA_GRAPHS=0 (cuda): the decode steps
//     without graphs (TQwen3Cuda.UseGraphs), so that their kernels show
//     one by one instead of as 'graph'
//   - LAI_TELEMETRY=1: CPU and board readings during the timed prefill and
//     decode (mormot.ai.telemetry, every LAI_TELEMETRY_MS = 100 ms), with
//     the tokens per joule of the board running the model (cuda, vulkan: the
//     board at the device's PCI address) where its energy counter allows
//   e.g.   llm-bench vendor/models/qwen3-0.6b 200 32
program llm.bench;

{$I mormot.defines.inc}

{$ifdef OSWINDOWS}
  {$apptype console}
{$endif OSWINDOWS}

uses
  {$I mormot.uses.inc}
  {$ifdef OSWINDOWS}
  windows,
  {$endif OSWINDOWS}
  sysutils,
  mormot.core.base,
  mormot.core.os,
  mormot.core.unicode,
  mormot.core.text,
  mormot.core.perf,
  mormot.ai.infer.tensor,
  mormot.ai.infer.backend,
  mormot.ai.infer.threads,
  mormot.ai.infer.backend.cpu,
  mormot.ai.infer.kernels,
  mormot.ai.infer.tokenizer,
  mormot.ai.infer.tokenizer.bpe,
  mormot.ai.infer.decoder,
  mormot.ai.infer.model.qwen3,
  mormot.ai.infer.model.gptoss, // registers gpt-oss (NewDecoderModel)
  mormot.ai.infer.model.gemma4, // registers Gemma 4
  mormot.ai.infer.model.qwen35, // registers Qwen3.5 and Qwen3.8
  mormot.ai.infer.vulkan,
  mormot.ai.infer.backend.vulkan,
  mormot.ai.infer.model.qwen3.vulkan,
  mormot.ai.infer.cuda,
  mormot.ai.infer.backend.cuda,
  mormot.ai.infer.model.qwen3.cuda,
  mormot.ai.infer.sampler,
  mormot.ai.llm.native, // the tokenizer class of a model family
  mormot.ai.telemetry;

type
  /// forwards to an inner backend and sums the time of Linear and Add
  TTimedBackend = class(TInferBackend)
  protected
    fInner: TInferBackend;
  public
    LinearUs, AddUs, AttnUs, NormUs, GluUs, RopeUs: Int64;
    LinearCalls: Int64;
    constructor Create(aInner: TInferBackend);
    function Supports(aOp: TInferOp; aWeights: TInferDType): boolean; override;
    procedure Linear(x: PSingleArray; aRows, aIn: PtrInt; const w: TInferWeight;
      aOut: PtrInt; bias: PSingleArray; y: PSingleArray); override;
    procedure Add(x, y: PSingleArray; aCount: PtrInt); override;
    procedure LayerNorm(x: PSingleArray; aRows, aCols: PtrInt;
      gamma, beta: PSingleArray; aEps: double; y: PSingleArray); override;
    procedure Gelu(x: PSingleArray; aCount: PtrInt); override;
    procedure SoftmaxMasked(x: PSingleArray; aRows, aCols: PtrInt;
      aKeep: PIntegerArray); override;
    procedure Attention(q, k, v: PSingleArray; aSeq, aHeads, aHeadDim: PtrInt;
      aKeep: PIntegerArray; aScratch, y: PSingleArray); override;
    procedure L2Normalize(x: PSingleArray; aCount: PtrInt); override;
    procedure CausalAttention(q: PSingleArray; aRows, aHeads, aHeadDim: PtrInt;
      keys, values: PSingleArray; aPast, aKvHeads: PtrInt; y: PSingleArray;
      aWindow: PtrInt = 0; aSinks: PSingleArray = nil;
      aScale: double = 0); override;
    procedure CausalAttentionF16(q: PSingleArray; aRows, aHeads, aHeadDim: PtrInt;
      keys, values: PWordArray; aPast, aKvHeads: PtrInt; y: PSingleArray;
      aWindow: PtrInt = 0; aSinks: PSingleArray = nil;
      aScale: double = 0); override;
    procedure RmsNorm(x: PSingleArray; aRows, aCols: PtrInt; w: PSingleArray;
      aEps: double; y: PSingleArray); override;
    procedure SwiGlu(gate, up: PSingleArray; aCount: PtrInt;
      aAlpha: single = 1; aLimit: single = 0); override;
    procedure GeluTanhGlu(gate, up: PSingleArray; aCount: PtrInt); override;
    procedure RunItems(const aJob: TOnInferItem; aCount: integer); override;
    procedure Rope(x: PSingleArray; aRows, aHeads, aHeadDim: PtrInt;
      aCos, aSin: PSingleArray; aRotDim: PtrInt = 0); override;
    procedure DeltaRule(qkv: PSingleArray; aRows, aStride, aKeyHeads,
      aValueHeads, aKeyDim, aValueDim, aGroup: PtrInt; beta, decay, state,
      y: PSingleArray); override;
    procedure Reset;
  end;

constructor TTimedBackend.Create(aInner: TInferBackend);
begin
  inherited Create;
  fInner := aInner;
end;

/// an integer from the environment, aDefault when it is not set
function EnvInt(const aName: string; aDefault: integer): integer;
begin
  result := StrToIntDef(GetEnvironmentVariable(aName), aDefault);
end;

function TTimedBackend.Supports(aOp: TInferOp; aWeights: TInferDType): boolean;
begin
  result := fInner.Supports(aOp, aWeights);
end;

procedure TTimedBackend.Linear(x: PSingleArray; aRows, aIn: PtrInt;
  const w: TInferWeight; aOut: PtrInt; bias: PSingleArray; y: PSingleArray);
var
  t0, t1: Int64;
begin
  QueryPerformanceMicroSeconds(t0);
  fInner.Linear(x, aRows, aIn, w, aOut, bias, y);
  QueryPerformanceMicroSeconds(t1);
  inc(LinearUs, t1 - t0);
  inc(LinearCalls);
end;

procedure TTimedBackend.Add(x, y: PSingleArray; aCount: PtrInt);
var
  t0, t1: Int64;
begin
  QueryPerformanceMicroSeconds(t0);
  fInner.Add(x, y, aCount);
  QueryPerformanceMicroSeconds(t1);
  inc(AddUs, t1 - t0);
end;

procedure TTimedBackend.LayerNorm(x: PSingleArray; aRows, aCols: PtrInt;
  gamma, beta: PSingleArray; aEps: double; y: PSingleArray);
begin
  fInner.LayerNorm(x, aRows, aCols, gamma, beta, aEps, y);
end;

procedure TTimedBackend.Gelu(x: PSingleArray; aCount: PtrInt);
begin
  fInner.Gelu(x, aCount);
end;

procedure TTimedBackend.SoftmaxMasked(x: PSingleArray; aRows, aCols: PtrInt;
  aKeep: PIntegerArray);
begin
  fInner.SoftmaxMasked(x, aRows, aCols, aKeep);
end;

procedure TTimedBackend.Attention(q, k, v: PSingleArray; aSeq, aHeads,
  aHeadDim: PtrInt; aKeep: PIntegerArray; aScratch, y: PSingleArray);
begin
  fInner.Attention(q, k, v, aSeq, aHeads, aHeadDim, aKeep, aScratch, y);
end;

procedure TTimedBackend.L2Normalize(x: PSingleArray; aCount: PtrInt);
begin
  fInner.L2Normalize(x, aCount);
end;

procedure TTimedBackend.CausalAttention(q: PSingleArray; aRows, aHeads,
  aHeadDim: PtrInt; keys, values: PSingleArray; aPast, aKvHeads: PtrInt;
  y: PSingleArray; aWindow: PtrInt; aSinks: PSingleArray; aScale: double);
var
  t0, t1: Int64;
begin
  QueryPerformanceMicroSeconds(t0);
  fInner.CausalAttention(q, aRows, aHeads, aHeadDim, keys, values, aPast, aKvHeads, y,
    aWindow, aSinks, aScale);
  QueryPerformanceMicroSeconds(t1);
  inc(AttnUs, t1 - t0);
end;

procedure TTimedBackend.CausalAttentionF16(q: PSingleArray; aRows, aHeads,
  aHeadDim: PtrInt; keys, values: PWordArray; aPast, aKvHeads: PtrInt;
  y: PSingleArray; aWindow: PtrInt; aSinks: PSingleArray; aScale: double);
var
  t0, t1: Int64;
begin
  QueryPerformanceMicroSeconds(t0);
  fInner.CausalAttentionF16(q, aRows, aHeads, aHeadDim, keys, values, aPast,
    aKvHeads, y, aWindow, aSinks, aScale);
  QueryPerformanceMicroSeconds(t1);
  inc(AttnUs, t1 - t0);
end;

procedure TTimedBackend.RmsNorm(x: PSingleArray; aRows, aCols: PtrInt;
  w: PSingleArray; aEps: double; y: PSingleArray);
var
  t0, t1: Int64;
begin
  QueryPerformanceMicroSeconds(t0);
  fInner.RmsNorm(x, aRows, aCols, w, aEps, y);
  QueryPerformanceMicroSeconds(t1);
  inc(NormUs, t1 - t0);
end;

procedure TTimedBackend.SwiGlu(gate, up: PSingleArray; aCount: PtrInt;
  aAlpha, aLimit: single);
var
  t0, t1: Int64;
begin
  QueryPerformanceMicroSeconds(t0);
  fInner.SwiGlu(gate, up, aCount, aAlpha, aLimit);
  QueryPerformanceMicroSeconds(t1);
  inc(GluUs, t1 - t0);
end;

procedure TTimedBackend.GeluTanhGlu(gate, up: PSingleArray; aCount: PtrInt);
var
  t0, t1: Int64;
begin
  QueryPerformanceMicroSeconds(t0);
  fInner.GeluTanhGlu(gate, up, aCount);
  QueryPerformanceMicroSeconds(t1);
  inc(GluUs, t1 - t0);
end;

procedure TTimedBackend.RunItems(const aJob: TOnInferItem; aCount: integer);
begin
  fInner.RunItems(aJob, aCount); // the load on the threads of the inner one
end;

procedure TTimedBackend.Rope(x: PSingleArray; aRows, aHeads, aHeadDim: PtrInt;
  aCos, aSin: PSingleArray; aRotDim: PtrInt);
var
  t0, t1: Int64;
begin
  QueryPerformanceMicroSeconds(t0);
  fInner.Rope(x, aRows, aHeads, aHeadDim, aCos, aSin, aRotDim);
  QueryPerformanceMicroSeconds(t1);
  inc(RopeUs, t1 - t0);
end;

procedure TTimedBackend.DeltaRule(qkv: PSingleArray; aRows, aStride, aKeyHeads,
  aValueHeads, aKeyDim, aValueDim, aGroup: PtrInt; beta, decay, state,
  y: PSingleArray);
begin
  fInner.DeltaRule(qkv, aRows, aStride, aKeyHeads, aValueHeads, aKeyDim,
    aValueDim, aGroup, beta, decay, state, y);
end;

procedure TTimedBackend.Reset;
begin
  LinearUs := 0;
  AddUs := 0;
  AttnUs := 0;
  NormUs := 0;
  GluUs := 0;
  RopeUs := 0;
  LinearCalls := 0;
end;

{$ifdef OSDARWIN}
/// the libc call: struct rusage starts with two timevals (16 bytes each on a
// 64-bit Darwin), then ru_maxrss in bytes
function getrusage(aWho: integer; aUsage: pointer): integer; cdecl;
  external 'c' name 'getrusage';
{$endif OSDARWIN}

/// peak resident memory in MB, -1 if unknown
function PeakRssMB: integer;
{$ifdef OSDARWIN}
var
  usage: array[0..17] of Int64; // struct rusage: 144 bytes
{$endif OSDARWIN}
{$ifdef OSLINUX}
var
  s: RawUtf8;
  p: PUtf8Char;
{$endif OSLINUX}
{$ifdef OSWINDOWS}
var
  info: TMemoryInfo;
{$endif OSWINDOWS}
begin
  result := -1;
  {$ifdef OSDARWIN}
  if getrusage(0 {RUSAGE_SELF}, @usage) = 0 then
    result := usage[4] shr 20;
  {$endif OSDARWIN}
  {$ifdef OSLINUX}
  s := StringFromFileNoSize('/proc/self/status');
  p := StrPosI('VMHWM:', pointer(s));
  if p <> nil then
    result := GetCardinal(PUtf8Char(GotoNextNotSpace(p + 6))) div 1024;
  {$endif OSLINUX}
  {$ifdef OSWINDOWS}
  if GetMemoryInfo(info, true) then
    result := info.allocreserved shr 20;
  {$endif OSWINDOWS}
end;

{$ifdef OSWINDOWS}
/// opt out of Windows power throttling (EcoQoS): a process without a visible
// window - e.g. started over SSH or as a service - is otherwise slowed down
// after a while, which spoils any long measurement
procedure NoPowerThrottling;
type
  TPowerThrottling = record
    Version, ControlMask, StateMask: cardinal;
  end;
var
  setInfo: function(aProcess: THandle; aClass: integer; aInfo: pointer;
    aSize: cardinal): LongBool; stdcall;
  state: TPowerThrottling;
begin
  setInfo := GetProcAddress(GetModuleHandle('kernel32.dll'), 'SetProcessInformation');
  if not Assigned(setInfo) then
    exit;
  state.Version := 1;            // PROCESS_POWER_THROTTLING_CURRENT_VERSION
  state.ControlMask := 1;        // PROCESS_POWER_THROTTLING_EXECUTION_SPEED
  state.StateMask := 0;          // ... switched off
  if setInfo(GetCurrentProcess, 4 {ProcessPowerThrottling}, @state,
       SizeOf(state)) then
    ConsoleWrite('power throttling: off');
end;
{$endif OSWINDOWS}

/// the recorder of LAI_TELEMETRY=1, nil without
function NewRecorder: TTelemetryRecorder;
begin
  result := nil;
  if GetEnvironmentVariable('LAI_TELEMETRY') <> '1' then
    exit;
  result := TTelemetryRecorder.Create(TTelemetry.Create, true,
    EnvInt('LAI_TELEMETRY_MS', 100));
  try
    if result.Reader.Capability <> '' then
      ConsoleWrite('telemetry: %', [result.Reader.Capability]);
    if result.CalibrateEnergy then
      ConsoleWrite('telemetry: energy counter step % us (the largest measured step of the boards; each phase uses the step of its board)',
        [result.EnergyStepUs])
    else if result.Reader.Gpus <> nil then
      ConsoleWrite('telemetry: no energy counter step measured');
  except
    // the caller has no reference yet: stop the thread here
    FreeAndNil(result);
    raise;
  end;
end;

/// the board of aRec at the device's PCI address, -1 (and why) if none
function ModelBoard(aRec: TTelemetryRecorder; const aPciBusId: RawUtf8): integer;
var
  why: RawUtf8;
  boards: TTelemetryGpuDynArray;
begin
  result := -1;
  if aRec = nil then
    exit;
  if aPciBusId = '' then
  begin
    ConsoleWrite('telemetry: the device reports no PCI address - no tokens/J');
    exit;
  end;
  boards := aRec.Reader.Gpus;
  result := FindGpuByPci(boards, aPciBusId, why);
  if result < 0 then
    ConsoleWrite('telemetry: % - no tokens/J', [why])
  else // the reader's board number; result is the slot in its arrays
    ConsoleWrite('telemetry: the model runs on board % (% at %)',
      [boards[result].Index, boards[result].Name, aPciBusId]);
end;

function Pct(aPart, aTotal: Int64): double;
begin
  if aTotal <= 0 then
    result := 0
  else
    result := aPart * 100 / aTotal;
end;

/// the bytes of the KV cache rows allocated in aCtx (keys and values)
function KvBytes(aModel: TDecoderModel; aCtx: TDecoderContext): Int64;
var
  l: PtrInt;
  elem: integer;
begin
  result := 0;
  elem := SizeOf(single);
  if aCtx.KvF16 then
    elem := SizeOf(word);
  for l := 0 to aModel.Config.Layers - 1 do
    inc(result, Int64(aCtx.CachedRows(l)) * aModel.Config.Spec[l].KvHeads *
      aModel.Config.Spec[l].HeadDim * 2 * elem);
end;

const
  /// a German paragraph, repeated until the prompt is long enough
  PROMPT_TEXT = 'Beim Verlegen eines Kupferrohrs in der Wand wird zuerst der ' +
    'Verlauf angezeichnet, dann wird ein Schlitz gefraest, das Rohr gebogen, ' +
    'eingesetzt, befestigt und vor dem Verputzen auf Dichtheit geprueft. ';

var
  folder: TFileName;
  promptLen, newTokens, threads, i, n: PtrInt;
  inner: TInferBackend;
  timed: TTimedBackend;
  tok: TInferTokenizer;
  family: TNativeFamily;
  tokClass: TInferTokenizerClass;
  model: TDecoderModel;
  ctx: TQwen3Context;
  text: RawUtf8;
  ids, all: TIntegerDynArray;
  gpu: TInferVulkanBackend;
  cu: TInferCudaBackend;
  backend: TInferBackend;
  dev: TQwen3Device;
  dctx: TQwen3Context;
  logits: TSingleDynArray;
  id: integer;
  hash16, hashAll: cardinal; // the greedy tokens of the first 16 / all steps
  t0, t1, prefillUs, decodeUs: Int64;
  mode: RawUtf8;
  weights: TInferDType;
  rec: TTelemetryRecorder;
  board: integer;
  prefillPhase, decodePhase: TTelemetryPhase;
begin
  folder := 'vendor/models/qwen3-0.6b';
  if ParamCount >= 1 then
    folder := ParamStr(1);
  promptLen := 200;
  if ParamCount >= 2 then
    promptLen := StrToIntDef(ParamStr(2), 200);
  newTokens := 32;
  if ParamCount >= 3 then
    newTokens := StrToIntDef(ParamStr(3), 32);
  if (promptLen < 1) or (newTokens < 1) then
  begin
    ConsoleWrite('prompt tokens and new tokens: at least 1 each');
    ExitCode := 1;
    exit;
  end;
  mode := '';
  if ParamCount >= 4 then
    mode := StringToUtf8(ParamStr(4));
  if mode = 'ref' then
    inner := TInferCpuBackend.Create
  else
  begin
    threads := 0;
    if mode <> 'exact' then
      threads := Utf8ToInteger(mode, 0);
    inner := TInferCpuFastBackend.Create(threads);
    TInferCpuFastBackend(inner).Exact := mode = 'exact';
    TInferCpuFastBackend(inner).TiledAttention :=
      GetEnvironmentVariable('LAI_ATTN_ROWS') <> '1';
  end;
  weights := idtQ8_0;
  if (ParamCount >= 5) and (ParamStr(5) = 'q4') then
    weights := idtQ4_0;
  if (ParamCount >= 5) and (ParamStr(5) = 'f32') then
    weights := idtF32;
  {$ifdef OSWINDOWS}
  NoPowerThrottling;
  {$endif OSWINDOWS}
  timed := TTimedBackend.Create(inner);
  tok := nil;
  model := nil;
  rec := nil;
  board := -1;
  try
    if inner is TInferCpuFastBackend then
      ConsoleWrite('backend: fast, % threads, Q8_0 kernel %, exact %, ' +
        'tiled attention %', [TInferCpuFastBackend(inner).Threads,
         InferQ8KernelName, TInferCpuFastBackend(inner).Exact,
         TInferCpuFastBackend(inner).TiledAttention])
    else
      ConsoleWrite('backend: scalar reference');
    QueryPerformanceMicroSeconds(t0);
    // the tokenizer of the family as the client takes it (Gemma 4: its own
    // pipeline), TBpeTokenizer for a model class without one
    if SameText(ExtractFileExt(folder), '.gguf') then
    begin
      // one llama.cpp file: its own weight types and tokenizer, the family
      // its architecture names
      model := NewDecoderModelFromGguf(folder, timed);
      tokClass := TBpeTokenizer;
      if NativeFamily(TDecoderModelClass(model.ClassType), family) then
        tokClass := family.Tokenizer;
      tok := tokClass.CreateFromGguf(model.Gguf);
    end
    else
    begin
      model := NewDecoderModel(folder, timed, weights);
      tokClass := TBpeTokenizer;
      if NativeFamily(TDecoderModelClass(model.ClassType), family) then
        tokClass := family.Tokenizer;
      tok := tokClass.Create(IncludeTrailingPathDelimiter(folder) +
        'tokenizer.json');
    end;
    QueryPerformanceMicroSeconds(t1);
    ConsoleWrite('loaded in % ms: % layers, hidden %, vocab %, weights %, peak % MB',
      [(t1 - t0) div 1000, model.Config.Layers, model.Config.Hidden,
       model.Config.VocabSize, INFER_DTYPE_NAME[model.Weights], PeakRssMB]);
    // a prompt of exactly promptLen ids
    text := '';
    repeat
      text := text + PROMPT_TEXT;
      all := tok.Encode(text);
    until length(all) >= promptLen;
    ids := copy(all, 0, promptLen);
    SetLength(logits, model.Config.VocabSize);
    // before any warm-up: the energy step is measured on an idle board
    rec := NewRecorder;
    if (mode = 'vulkan') or (mode = 'cuda') then
    begin
      gpu := nil;
      cu := nil;
      backend := nil;
      dev := nil;
      dctx := nil;
      try
        QueryPerformanceMicroSeconds(t0);
        if mode = 'vulkan' then
        begin
          gpu := TInferVulkanBackend.Create;
          backend := gpu;
          if GetEnvironmentVariable('LAI_COOPMAT') = '0' then
            gpu.UseCoopMat := false;
          gpu.CmSplitGroups := EnvInt('LAI_CM_SPLIT_GROUPS', gpu.CmSplitGroups);
          gpu.CmSplitMinK := EnvInt('LAI_CM_SPLIT_MIN_K', gpu.CmSplitMinK);
          if GetEnvironmentVariable('LAI_CM_HALF') = '0' then
            gpu.UseCmHalf := false;
          Qwen3VulkanChunkRows := EnvInt('LAI_CHUNK_ROWS', Qwen3VulkanChunkRows);
          dev := TQwen3Vulkan.Create(model, gpu);
          TQwen3Vulkan(dev).KvF16 := GetEnvironmentVariable('LAI_KV_F32') <> '1';
          TQwen3Vulkan(dev).RouteOnDevice := GetEnvironmentVariable('LAI_ROUTE_HOST') <> '1';
          if GetEnvironmentVariable('LAI_FLASH_CM') = '0' then
            TQwen3Vulkan(dev).UseFlashCm := false;
          if GetEnvironmentVariable('LAI_FUSE_HALF') = '0' then
            TQwen3Vulkan(dev).FuseHalfInputs := false;
          if GetEnvironmentVariable('LAI_FOLD_SUMS') = '0' then
            TQwen3Vulkan(dev).FoldSplitSums := false;
          TQwen3Vulkan(dev).FlashCmSplitKeys := EnvInt('LAI_FLASH_CM_SPLIT_KEYS', TQwen3Vulkan(dev).FlashCmSplitKeys);
          TQwen3Vulkan(dev).FlashCmSplitGroups := EnvInt('LAI_FLASH_CM_SPLIT_GROUPS', TQwen3Vulkan(dev).FlashCmSplitGroups);
          TQwen3Vulkan(dev).SplitKeys := EnvInt('LAI_SPLIT_KEYS', TQwen3Vulkan(dev).SplitKeys);
          TQwen3Vulkan(dev).SplitGroups := EnvInt('LAI_SPLIT_GROUPS', TQwen3Vulkan(dev).SplitGroups);
          TQwen3Vulkan(dev).DecodeGroups := EnvInt('LAI_DECODE_GROUPS', TQwen3Vulkan(dev).DecodeGroups);
          if GetEnvironmentVariable('LAI_DECODE_ATTN') <> '' then
            TQwen3Vulkan(dev).UseDecodeAttention := GetEnvironmentVariable('LAI_DECODE_ATTN') = '1';
          TQwen3Vulkan(dev).DecodeKeys := EnvInt('LAI_DECODE_KEYS', TQwen3Vulkan(dev).DecodeKeys);
          ConsoleWrite('attention: split keys %, split groups %, attndec.comp % ' +
            '(% groups, from % keys)', [TQwen3Vulkan(dev).SplitKeys,
            TQwen3Vulkan(dev).SplitGroups, TQwen3Vulkan(dev).UseDecodeAttention,
            TQwen3Vulkan(dev).DecodeGroups, TQwen3Vulkan(dev).DecodeKeys]);
          ConsoleWrite('flashcm.comp available: %, enabled: % (split keys %, split groups %)',
            [TQwen3Vulkan(dev).HasFlashCm, TQwen3Vulkan(dev).UseFlashCm,
             TQwen3Vulkan(dev).FlashCmSplitKeys, TQwen3Vulkan(dev).FlashCmSplitGroups]);
          ConsoleWrite('KV cache in half floats: %, experts chosen on the device: %',
            [TQwen3Vulkan(dev).KvF16, TQwen3Vulkan(dev).RouteOnDevice and
             TQwen3Vulkan(dev).DeviceRoutable]);
        end
        else
        begin
          cu := TInferCudaBackend.Create;
          cu.UseMma := GetEnvironmentVariable('LAI_MMA') <> '0';
          cu.UseMmaHalf := GetEnvironmentVariable('LAI_MMA_HALF') <> '0';
          cu.UseMmaSide := GetEnvironmentVariable('LAI_MMA_SIDE') <> '0';
          cu.MmaSplitBlocks := EnvInt('LAI_MMA_SPLIT_BLOCKS', cu.MmaSplitBlocks);
          cu.MmaSplitMinK := EnvInt('LAI_MMA_SPLIT_MIN_K', cu.MmaSplitMinK);
          backend := cu;
          Qwen3CudaChunkRows := EnvInt('LAI_CHUNK_ROWS', Qwen3CudaChunkRows);
          dev := TQwen3Cuda.Create(model, cu);
          TQwen3Cuda(dev).KvF16 := GetEnvironmentVariable('LAI_KV_F32') <> '1';
          TQwen3Cuda(dev).RouteOnDevice := GetEnvironmentVariable('LAI_ROUTE_HOST') <> '1';
          TQwen3Cuda(dev).SplitKeys := EnvInt('LAI_SPLIT_KEYS', TQwen3Cuda(dev).SplitKeys);
          TQwen3Cuda(dev).UseGraphs := GetEnvironmentVariable('LAI_CUDA_GRAPHS') <> '0';
          TQwen3Cuda(dev).SplitGroups := EnvInt('LAI_SPLIT_GROUPS', TQwen3Cuda(dev).SplitGroups);
          TQwen3Cuda(dev).UseMmaAttention := GetEnvironmentVariable('LAI_MMA_ATTENTION') <> '0';
          TQwen3Cuda(dev).MmaSplitKeys := EnvInt('LAI_MMA_SPLIT_KEYS', TQwen3Cuda(dev).MmaSplitKeys);
          TQwen3Cuda(dev).MmaSplitGroups := EnvInt('LAI_MMA_SPLIT_GROUPS',
            TQwen3Cuda(dev).MmaSplitGroups);
          if GetEnvironmentVariable('LAI_DECODE_ATTN') <> '' then
            TQwen3Cuda(dev).UseDecodeAttention := GetEnvironmentVariable('LAI_DECODE_ATTN') = '1';
          ConsoleWrite('attention: split keys %, split groups %, attndec %, ' +
            'attnmma % (split keys %, split groups %)',
            [TQwen3Cuda(dev).SplitKeys, TQwen3Cuda(dev).SplitGroups,
             TQwen3Cuda(dev).UseDecodeAttention, TQwen3Cuda(dev).UseMmaAttention,
             TQwen3Cuda(dev).MmaSplitKeys, TQwen3Cuda(dev).MmaSplitGroups]);
          ConsoleWrite('KV cache in half floats: %, experts chosen on the device: %',
            [TQwen3Cuda(dev).KvF16, TQwen3Cuda(dev).RouteOnDevice and
             TQwen3Cuda(dev).DeviceRoutable]);
        end;
        QueryPerformanceMicroSeconds(t1);
        if gpu <> nil then
        begin
          ConsoleWrite('vulkan: % (type %), weights uploaded in % ms, peak % MB',
            [gpu.Vulkan.DeviceName, gpu.Vulkan.DeviceType, (t1 - t0) div 1000,
             PeakRssMB]);
          ConsoleWrite('vulkan matrix units (f16 x f16 -> f32): %, % products ' +
            'listed, subgroups of % (% on the units), products may use them: %',
            [gpu.Vulkan.CoopMat, length(gpu.Vulkan.CoopMatShapes),
             gpu.Vulkan.SubgroupSize, gpu.Vulkan.CoopSubgroupSize, gpu.UseCoopMat]);
        end
        else
          ConsoleWrite('cuda: % (compute %.%), weights uploaded in % ms, peak % MB',
            [cu.Cuda.DeviceName, cu.Cuda.ComputeMajor, cu.Cuda.ComputeMinor,
             (t1 - t0) div 1000, PeakRssMB]);
        if gpu <> nil then
          board := ModelBoard(rec, gpu.Vulkan.PciBusId)
        else
          board := ModelBoard(rec, cu.Cuda.PciBusId);
        dctx := dev.NewDeviceContext;
        // the cache laid out for the whole run: decoding never grows it
        dctx.Reserve := promptLen + newTokens;
        if gpu <> nil then
          gpu.Vulkan.Profile := GetEnvironmentVariable('LAI_VULKAN_PROFILE') = '1'
        else if cu <> nil then
          cu.Cuda.Profile := GetEnvironmentVariable('LAI_CUDA_PROFILE') = '1';
        // warm-up: pipelines, buffers sized for the prompt
        dev.Forward(dctx, pointer(ids), length(ids), pointer(logits));
        dctx.Reset;
        if gpu <> nil then
          gpu.Vulkan.ProfileReset
        else if cu <> nil then
          cu.Cuda.ProfileReset;
        if rec <> nil then
          rec.BeginPhase;
        QueryPerformanceMicroSeconds(t0);
        dev.Forward(dctx, pointer(ids), length(ids), pointer(logits));
        QueryPerformanceMicroSeconds(t1);
        if rec <> nil then
          prefillPhase := rec.EndPhase(t0, t1);
        prefillUs := t1 - t0;
        ConsoleWrite('prefill: % tokens in % ms = % tokens/s',
          [promptLen, prefillUs div 1000, promptLen * 1000000 / prefillUs]);
        if (gpu <> nil) and gpu.Vulkan.Profile then
        begin
          ConsoleWrite('  %', [gpu.Vulkan.ProfileText]);
          gpu.Vulkan.ProfileReset;
        end
        else if (cu <> nil) and cu.Cuda.Profile then
        begin
          ConsoleWrite('  %', [cu.Cuda.ProfileText]);
          cu.Cuda.ProfileReset;
        end;
        n := 0;
        hashAll := 0;
        hash16 := 0;
        if rec <> nil then
          rec.BeginPhase;
        QueryPerformanceMicroSeconds(t0);
        for i := 1 to newTokens do
        begin
          id := InferArgMax(pointer(logits), model.Config.VocabSize);
          hashAll := hashAll * 31 + cardinal(id);
          if i = 16 then
            hash16 := hashAll;
          dev.Forward(dctx, @id, 1, pointer(logits));
          inc(n);
        end;
        QueryPerformanceMicroSeconds(t1);
        if rec <> nil then
          decodePhase := rec.EndPhase(t0, t1);
        if newTokens < 16 then
          hash16 := hashAll;
        decodeUs := t1 - t0;
        ConsoleWrite('decode: % tokens in % ms = % tokens/s (% ms/token)',
          [n, decodeUs div 1000, n * 1000000 / decodeUs, decodeUs / 1000 / n]);
        if (gpu <> nil) and gpu.Vulkan.Profile then
          ConsoleWrite('  %', [gpu.Vulkan.ProfileText])
        else if (cu <> nil) and cu.Cuda.Profile then
          ConsoleWrite('  %', [cu.Cuda.ProfileText]);
        ConsoleWrite('context: % tokens, peak % MB, tokens hash % / %',
          [dctx.Length, PeakRssMB, hash16, hashAll]);
        if rec <> nil then
        begin
          ConsoleWrite('telemetry of the prefill:' + #10 +
            TelemetryPhaseText(prefillPhase, board, promptLen));
          ConsoleWrite('telemetry of the decode:' + #10 +
            TelemetryPhaseText(decodePhase, board, n));
        end;
      finally
        dctx.Free;
        dev.Free;
        backend.Free;
      end;
      exit;
    end;
    model.KvF16 := GetEnvironmentVariable('LAI_KV_F16') = '1';
    // warm-up: the pages of the mapped weights and the worker threads, with a
    // short prompt in a context of its own
    ctx := model.NewContext;
    try
      model.Forward(ctx, pointer(ids), MinPtrInt(length(ids), 64), pointer(logits));
    finally
      ctx.Free;
    end;
    ctx := model.NewContext;
    try
      ctx.Reserve := promptLen + newTokens;
      timed.Reset;
      if rec <> nil then
        rec.BeginPhase;
      QueryPerformanceMicroSeconds(t0);
      model.Forward(ctx, pointer(ids), length(ids), pointer(logits));
      QueryPerformanceMicroSeconds(t1);
      if rec <> nil then
        prefillPhase := rec.EndPhase(t0, t1);
      prefillUs := t1 - t0;
      ConsoleWrite('prefill: % tokens in % ms = % tokens/s; linear % pct, ' +
        'add % pct, attention % pct, rmsnorm % pct, swiglu % pct, rope % pct, ' +
        'rest % pct',
        [promptLen, prefillUs div 1000, promptLen * 1000000 / prefillUs,
         Pct(timed.LinearUs, prefillUs), Pct(timed.AddUs, prefillUs),
         Pct(timed.AttnUs, prefillUs), Pct(timed.NormUs, prefillUs),
         Pct(timed.GluUs, prefillUs), Pct(timed.RopeUs, prefillUs),
         Pct(prefillUs - timed.LinearUs - timed.AddUs - timed.AttnUs -
         timed.NormUs - timed.GluUs - timed.RopeUs, prefillUs)]);
      ConsoleWrite('KV cache in half floats: %, % MB allocated',
        [ctx.KvF16, KvBytes(model, ctx) shr 20]);
      timed.Reset;
      n := 0;
      if rec <> nil then
        rec.BeginPhase;
      QueryPerformanceMicroSeconds(t0);
      for i := 1 to newTokens do
      begin
        id := InferArgMax(pointer(logits), model.Config.VocabSize);
        model.Forward(ctx, @id, 1, pointer(logits));
        inc(n);
      end;
      QueryPerformanceMicroSeconds(t1);
      if rec <> nil then
        decodePhase := rec.EndPhase(t0, t1);
      decodeUs := t1 - t0;
      ConsoleWrite('decode: % tokens in % ms = % tokens/s (% ms/token); ' +
        'linear % pct, add % pct, attention % pct, rmsnorm % pct, swiglu % pct, ' +
        'rope % pct, rest % pct',
        [n, decodeUs div 1000, n * 1000000 / decodeUs, decodeUs / 1000 / n,
         Pct(timed.LinearUs, decodeUs), Pct(timed.AddUs, decodeUs),
         Pct(timed.AttnUs, decodeUs), Pct(timed.NormUs, decodeUs),
         Pct(timed.GluUs, decodeUs), Pct(timed.RopeUs, decodeUs),
         Pct(decodeUs - timed.LinearUs - timed.AddUs - timed.AttnUs -
         timed.NormUs - timed.GluUs - timed.RopeUs, decodeUs)]);
      ConsoleWrite('context: % tokens, peak % MB', [ctx.Length, PeakRssMB]);
      if rec <> nil then
      begin
        // the model runs on the CPU: the boards are listed, no tokens/J
        ConsoleWrite('telemetry of the prefill:' + #10 +
          TelemetryPhaseText(prefillPhase, -1, promptLen));
        ConsoleWrite('telemetry of the decode:' + #10 +
          TelemetryPhaseText(decodePhase, -1, n));
      end;
    finally
      ctx.Free;
    end;
  finally
    rec.Free;
    model.Free;
    tok.Free;
    timed.Free;
    inner.Free;
  end;
end.
