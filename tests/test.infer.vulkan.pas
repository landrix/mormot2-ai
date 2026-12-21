/// tests for the Vulkan compute layer of the native inference engine (phase 4a)
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - run wherever a Vulkan loader and a device exist: under WSL lavapipe (a CPU
//   implementation, mesa-vulkan-drivers), on Windows the GPU driver; elsewhere
//   they SKIP, and LAI_REQUIRE_VULKAN=1 turns that SKIP into a failure
unit test.infer.vulkan;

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
  mormot.ai.infer.tensor,
  mormot.ai.infer.loader.safetensors,
  mormot.ai.infer.backend,
  mormot.ai.infer.backend.cpu,
  mormot.ai.infer.vulkan,
  mormot.ai.infer.backend.vulkan,
  mormot.ai.infer.decoder,
  mormot.ai.infer.model.qwen3,
  mormot.ai.infer.model.gptoss,
  mormot.ai.infer.model.qwen35,
  mormot.ai.infer.model.gemma4,
  mormot.ai.infer.model.qwen3.vulkan,
  mormot.ai.llm.types,
  mormot.ai.llm,
  mormot.ai.llm.native,
  test.infer.ref,
  test.infer.qwen3,
  test.infer.fast,
  test.infer.bpe,
  test.infer.qwen35chat,
  test.infer.gemma4,
  mormot.ai.infer.sampler;

type
  /// phase 4a: loader, device, buffers and a compute pipeline
  TTestInferVulkan = class(TSynTestCase)
  protected
    fVk: TInferVulkan;
    /// Qwen3VulkanChunkRows as before Setup (the tests run with 256)
    fChunkRows: PtrInt;
    procedure Setup; override;
    procedure CleanUp; override;
    /// false (and SKIP or a failure) without a device
    function HasDevice: boolean;
    /// LinearSplitK: several split products in one batch
    procedure CheckSharedScratch(gpu: TInferVulkanBackend; ref: TInferCpuBackend);
    /// AttentionRangesMatchCpu for the tiny model in tests/data/infer-ref/aName
    // (any family of NewDecoderModel; aSub: a model in a subfolder of it), then
    // a branch back to 3 tokens
    procedure CheckAttentionRanges(const aName: RawUtf8; const aSub: TFileName = '');
  published
    /// y = a + b on the device: the bits of the CPU sum (an IEEE add is
    // correctly rounded on both), over a count no multiple of the work group,
    // twice with the same pipeline and other buffers
    procedure AddMatchesCpu;
    /// misuse is refused before anything reaches the driver
    procedure RefusesMisuse;
    /// device memory: what goes up comes down, at an offset, also in pieces
    procedure UploadDownload;
    /// the matrix units (backlog B31 P0): where TInferVulkan.CoopMat, one
    // 16 x 16 product of coopmat16.comp equals the CPU's exactly (values whose
    // halves and sums are exact); LAI_REQUIRE_COOPMAT=1 fails without them
    procedure CoopMatProduct;
    /// BatchDispatchAt: a part of a buffer bound at an offset (a multiple of
    // MinStorageAlignment) - the shader sees it from index 0, the bytes before
    // and after stay as they were; misaligned offsets, ranges beyond the
    // buffer and arrays of the wrong length are refused
    procedure BindsAtOffset;
    /// a batch with Profile on reports its GPU time (where the queue has
    // timestamps); the tick period is read from the device limits at the
    // offset of this bitness
    procedure ProfilesBatches;
    /// phase 4b: TInferVulkanBackend.Linear for F32, Q8_0, Q4_K and Q6_K
    // weights against the reference's F32 product of the dequantized weights
    // (a tolerance: another summation order), with and without bias, more
    // than 65535 outputs, the weight cache, and the CPU for other types; one
    // row through linear8.comp and matvec8.comp (one and two features per 32
    // invocations, backlog B20)
    procedure LinearMatchesReference;
    /// backlog B11: RecordLinear of a matrix larger than one binding
    // (MaxLinearBytes) in parts of 10 features - 10, 10, 10 and 7 - for F32,
    // Q8_0 and Q6_K, one row (matvec8.comp), 3 (linear8.comp) and 20
    // (gemm8.comp), against the reference; without a buffer for the parts
    // it raises
    procedure LinearInParts;
    /// backlog B31 P2: split-K of gemm8.comp on the matrix units - products
    // of few work groups in ranges of their inputs, summed by splitsum.comp:
    // ranges of whole and of partial tiles, uneven ranges, ranges across the
    // blocks of Q4_K, with a bias and without, against the reference and
    // against the same product without split-K; a matrix in parts is never
    // split (its dispatches are counted by the callers)
    procedure LinearSplitK;
    /// backlog B31 P2: the activations of the products on the matrix units
    // converted once to half floats (UseCmHalf, tohalf.comp) - the same sums
    // as from tiles converted by each product, with an input above
    // CmHalfMaxBytes too, with split-K and without; in one batch two products
    // share a conversion, a new input right after products without a barrier
    // is converted again (after a barrier: they may still read the old one),
    // and so is an input after a copy into it; two split products share one
    // conversion
    procedure LinearHalfActivations;
    /// phases 4c/4d: the tiny Qwen3 forward on the device against the CPU
    // reference - every row of a prompt longer than one chunk, decoding, a
    // reused prefix; F32 from safetensors (relative error), Q8_0 from GGUF
    // (cosine: the CPU quantizes the activations, the device does not)
    procedure TinyQwen3MatchesCpu;
    /// the tiny Qwen3 with the attention keys in one range per row (several
    // tiles of 128 keys, the online softmax rescaled) and in ranges of one
    // key (many ranges merged), against the CPU - also with a head dimension
    // of 256 (tiny-qwen3-hd256: the second accumulator of attention.comp);
    // with a KV cache of floats and of half floats (KvF16, a looser
    // tolerance), the cache grown once with tokens in it; decoding also
    // through attndec.comp (UseDecodeAttention) where the device runs it
    procedure AttentionRangesMatchCpu;
    /// Qwen3-0.6B (Q4_K_M and Q8_0 GGUF) on the device against the fast CPU
    // backend, teacher-forced: the CPU's greedy tokens fed to both, logits
    // compared at every step - skipped on a CPU implementation (lavapipe:
    // minutes), and without the model files; Q8_0 with its 165 MB head in
    // parts of at most 48 MB (MaxLinearBytes), as a GPU binding 128 MB needs;
    // Q4_K_M decoding through attndec.comp where the device runs it
    procedure Qwen3GgufMatchesCpu;
    /// TNativeLlmClient on the device (Device := TQwen3Vulkan): the greedy
    // answer of Qwen3-0.6B Q8_0 as without it, the next turn from the prompt
    // cache on the device, back to the backend with Device := nil - skipped
    // as Qwen3GgufMatchesCpu
    procedure NativeClientOnDevice;
    /// phase D slice D3: the tiny Qwen3-MoE on the device against the CPU - a
    // prompt longer than one chunk, decoding, ClearWeights; F32 (each expert a
    // buffer of its own), the Q8_0 GGUF (the experts of a layer one buffer,
    // each bound at its offset), Q8_0 quantized at load, a half-float cache
    procedure TinyMoeMatchesCpu;
    /// Qwen3-30B-A3B Q4_K_M on the device against the fast CPU backend,
    // teacher-forced as Qwen3GgufMatchesCpu - only where the model was put
    // (vendor/models/qwen3-30b-a3b-q4_k_m.gguf, 17 GB), not on a CPU
    // implementation, not in a 32-bit process
    procedure Qwen3MoeGgufMatchesCpu;
    /// D1b: the tiny Qwen2 (bias on Q, K, V, no head norm) on the device
    // against the CPU - safetensors and the Q8_0 GGUF, a prompt of two chunks,
    // decoding, the float and the half-float cache
    procedure TinyQwen2MatchesCpu;
    /// RecordLinearIds (linear8.comp -DIDS) against the reference Linear of
    // the expert each slot names: F32, Q8_0, Q5_0, Q4_K, ids repeated, x per
    // slot and shared
    procedure LinearIdsMatchesReference;
    /// Qwen2.5-0.5B-Instruct (Q8_0 and Q4_K_M GGUF) on the device against the
    // fast CPU backend, teacher-forced - skipped without the model
    procedure Qwen25GgufMatchesCpu;
    /// B14: embedding rows in place of ids on the device - the bits of the
    // ids, mixed with ids over chunks, no id in the cache there
    procedure EmbeddingRowsOnDevice;
    /// B14: the talker and the code predictor of Qwen3-TTS fed with rows on
    // the device against PyTorch (logits) - skipped without the model
    // - D5e: the normed last row of the talker, and the predictor as a stack
    // without a head, step by step, its 15 heads applied to the normed rows
    procedure Qwen3TtsOnDevice;
    /// D5e: the normed last row of ForwardEmbeds (aNormed) on the device - with
    // the last logits, with every row's, without logits, single steps, over
    // two chunks, and from a stack without a head - against the CPU
    procedure NormedRowOnDevice;
    /// B18: a stack with several heads on the device - tiny-qwen3/stack with
    // its head and the negation of it: head 0 against the CPU, head 1 the
    // negation of head 0, picked per call on one context, also through
    // TDecoderModel.ForwardEmbeds; an unknown head refused before the cache
    // changes
    procedure StackHeadsOnDevice;
    /// B14: ForgetWeights - new weights at the address of forgotten ones are
    // served, other ranges kept; a freed model forgets its weights
    procedure ForgetWeightsServesNew;
    /// D4b: sliding windows and layers without rotary positions (tiny Qwen3
    // with a window, tiny SmolLM3 with both) as AttentionRangesMatchCpu - every
    // attention shader, both cache formats, the window wrapping many times -
    // and a branch back behind the window
    procedure SlidingWindowMatchesCpu;
    /// D5d2: gpt-oss (sinks, the output, router and expert biases, the
    // clamped SwiGLU, MXFP4 experts) against the CPU: F32 with the experts
    // chosen on the host, the Q8_0 GGUF and the MXFP4 checkpoint chosen on the
    // device (against the host's choice), a half-float cache, the narrow
    // model; then CheckAttentionRanges for the sinks in every attention shader
    procedure GptOssMatchesCpu;
    /// D5d2: gpt-oss-20b on the device: the checkpoint against the
    // transformers reference of TTestInferQwen3 (logits, greedy tokens), then
    // the GGUF through TNativeLlmClient - reasoning and the answer, a tool
    // call, the answer with its result
    procedure GptOss20bOnDevice;
    /// D7g: Qwen3.8-27B from ggml-org/Qwen3.8-27B-GGUF (Q4_K_M, Q8_0) on the
    // device against the transformers reference (the logits of the last
    // position, greedy) - only where the files were put
    procedure Qwen38OnDevice;
    /// D3c: route.comp against the host's choice (TDecoderModel.Route
    // written out, as in TTestInferCuda): random logits and ties, with and
    // without renorming
    procedure RouteMatchesHost;
    /// D7e2: deltarule.comp against TInferCpuBackend.DeltaRule - key dims 16,
    // 48, 128 and 256 (the models' 16 leave half of a column's 32 invocations
    // idle), two value heads per key head
    procedure DeltaRuleMatchesCpu;
    /// D7e2: tiny Qwen3.5 on the device against the CPU - F32 with a cache of
    // floats and of half floats, Q8_0, the Qwen3_5ForCausalLM layout; a
    // prompt over two chunks, decode steps; restore points on the device: a
    // branch the bits of a fresh pass there
    procedure Qwen35MatchesCpu;
    /// D7e2: Qwen3.5-0.8B on the device against transformers (the reference
    // of TTestInferQwen35: last logits, greedy), then through
    // TNativeLlmClient: an answer, a tool call, the next turn from a restore
    // point as without the cache - skipped on a CPU implementation
    procedure Qwen35OnDevice;
    /// D6e2: the shaders of Gemma 4 against the CPU - qkrope.comp with heads
    // of 512, the value norm and K=V, attention.comp of heads of 512
    // (SPV_ATTENTION512) and with a scale of its own, both with a cache of
    // floats and of half floats; geglu.comp and scale.comp
    procedure Gemma4OpsMatchCpu;
    /// B20: rmsnorm.comp and addnorm.comp in every build the device can run
    // (work groups of 128, 512, 1024) against the CPU - rows of a decode step
    // and of a prefill, widths that are no multiple of the group
    procedure RowNormsMatchCpu;
    /// B31 P2 step 6: addnorm.comp (every group size), swiglu.comp (plain and
    // clamped) and attnmerge.comp (heads of 128 and 512, with and without
    // sinks) built -DXHALF against their plain builds - the same floats bit for
    // bit, and the half floats those of tohalf.comp from them
    procedure HalfWritingKernelsMatchPlain;
    /// D6e2: tiny Gemma 4 on the device against the CPU - the model with
    // experts beside the dense block in F32 (a cache of floats and of half
    // floats), Q8_0 at load, the dense model, the tiny GGUF files (routed on
    // the device where the device binds their slices); a prompt over two
    // chunks, decode steps with and without the route read back, a branch
    // behind the window; heads of 44 (15 pairs rotating)
    procedure Gemma4MatchesCpu;
    /// slice 8b: Gemma 4 E2B / E4B (tiny-gemma4 ple, ple32, ple-k, their GGUF
    // files): the per-layer inputs and the layers sharing the cache of an
    // earlier one against the CPU - prompt over two chunks, decode steps,
    // a branch behind the window; a bad table row refused before the first
    // chunk, ForwardEmbeds refused
    procedure Gemma4PerLayerMatchesCpu;
    /// slice 8c2: the shared tail of Gemma 4 E2B / E4B (tiny-gemma4 ple, ple32,
    // ple-k) for the last row alone - against every row's logits on the
    // device and the CPU, over chunks across the window, a chunk for the
    // cache alone (the tail not run), decode steps after (the same bits)
    procedure Gemma4SharedTail;
    /// slice 8c2: the normed last row (aNormed) through the shared tail -
    // tiny-gemma4 without per-layer inputs, two shared layers, embedding rows
    // over chunks: against all rows, without the head, and the CPU
    procedure Gemma4SharedTailEmbeds;
    /// D6e2: Gemma 4 12B and 26B-A4B (Q8_0 GGUF) on the device against
    // transformers (the references of D6b), the 12B through TNativeLlmClient
    // on the device
    procedure Gemma4OnDevice;
  end;


implementation

type
  /// access to the scratch of a device context
  TQwen3VkContextAccess = class(TQwen3VkContext);
  /// access to the partial sums of split-K
  TInferVulkanBackendAccess = class(TInferVulkanBackend);

procedure TTestInferVulkan.Setup;
begin
  // chunks of 256 rows: the prompts of 300 and 400 tokens cover the borders
  // of chunks (TinyQwen3MatchesCpu compares one chunk of 1024 rows)
  fChunkRows := Qwen3VulkanChunkRows;
  Qwen3VulkanChunkRows := 256;
  if TInferVulkan.Available then
  begin
    fVk := TInferVulkan.Create;
    AddConsole('Vulkan device: % (type %, vendor %)',
      [fVk.DeviceName, fVk.DeviceType, IntToHex(fVk.VendorId, 4)]);
  end;
end;

procedure TTestInferVulkan.CleanUp;
begin
  Qwen3VulkanChunkRows := fChunkRows;
  FreeAndNil(fVk);
end;

function TTestInferVulkan.HasDevice: boolean;
begin
  result := fVk <> nil;
  if result then
    exit;
  CheckUtf8(GetEnvironmentVariable('LAI_REQUIRE_VULKAN') <> '1',
    'LAI_REQUIRE_VULKAN=1 but no Vulkan device (%)', [VULKAN_LIBRARY]);
  AddConsole('SKIP Vulkan: no loader or no device (%)', [VULKAN_LIBRARY]);
end;

procedure TTestInferVulkan.AddMatchesCpu;
const
  COUNTS: array[0..1] of cardinal = (1000003, 17);
var
  pipe: TInferVkPipeline;
  a, b, y: TInferVkBuffer;
  i, k, n, bad: PtrInt;
  count: cardinal; // the push constant: a GLSL uint
  pa, pb, py: PSingleArray;
  sum: single;
begin
  if not HasDevice then
    exit;
  pipe := TInferVkPipeline.Create(fVk, @SPV_ADD, length(SPV_ADD), 3, 4);
  try
    for k := 0 to high(COUNTS) do
    begin
      n := COUNTS[k];
      a := nil;
      b := nil;
      y := nil;
      try
        a := TInferVkBuffer.Create(fVk, n * 4);
        b := TInferVkBuffer.Create(fVk, n * 4);
        y := TInferVkBuffer.Create(fVk, (n + 1) * 4);
        pa := a.Mapped;
        pb := b.Mapped;
        py := y.Mapped;
        for i := 0 to n - 1 do
        begin
          pa^[i] := (Random32 and $ffffff) / 4096 - 2048;
          pb^[i] := (Random32 and $ffffff) / 65536 - 128;
        end;
        // one sentinel behind the count: the shader must leave it alone
        PCardinal(@py^[n])^ := $deadbeef;
        count := n;
        fVk.Run(pipe, [a, b, y], @count, (n + 127) div 128); // local_size_x = 128
        bad := 0;
        for i := 0 to n - 1 do
        begin
          sum := pa^[i] + pb^[i];
          if PCardinal(@py^[i])^ <> PCardinal(@sum)^ then
            inc(bad);
        end;
        CheckUtf8(bad = 0, '% of % sums differ from the CPU', [bad, n]);
        Check(PCardinal(@py^[n])^ = $deadbeef, 'beyond the count');
      finally
        y.Free;
        b.Free;
        a.Free;
      end;
    end;
  finally
    pipe.Free;
  end;
end;

procedure TTestInferVulkan.RefusesMisuse;
var
  pipe: TInferVkPipeline;
  a: TInferVkBuffer;
  n: cardinal;
  raised: boolean;
begin
  if not HasDevice then
    exit;
  raised := false;
  try
    TInferVkPipeline.Create(fVk, @SPV_ADD, length(SPV_ADD), 3, 6).Free;
  except
    on EInferVulkan do
      raised := true;
  end;
  Check(raised, 'push size no multiple of 4');
  pipe := TInferVkPipeline.Create(fVk, @SPV_ADD, length(SPV_ADD), 3, 4);
  a := nil;
  try
    a := TInferVkBuffer.Create(fVk, 16);
    n := 4;
    raised := false;
    try
      fVk.Run(pipe, [a, a], @n, 1);
    except
      on EInferVulkan do
        raised := true;
    end;
    Check(raised, 'two buffers for a pipeline of three');
    Check(fVk.MaxInvocations >= 128, 'maxComputeWorkGroupInvocations');
    Check(fVk.MaxStorageRange >= 1 shl 27, 'maxStorageBufferRange');
  finally
    a.Free;
    pipe.Free;
  end;
end;

procedure TTestInferVulkan.CoopMatProduct;
const
  ONE = 'M16 N16 K16 f16 f16 f32 f32 subgroup';
var
  a, b, c: TSingleDynArray;
  ba, bb, bc: TInferVkBuffer;
  pipe: TInferVkPipeline;
  i, j, k, bad: PtrInt;
  sum: double;
begin
  CheckUtf8((fVk <> nil) or (GetEnvironmentVariable('LAI_REQUIRE_COOPMAT') <> '1'),
    'LAI_REQUIRE_COOPMAT=1 but no Vulkan device (%)', [VULKAN_LIBRARY]);
  if not HasDevice then
    exit;
  AddConsole('% matrix units: CoopMat %, % products listed', [fVk.DeviceName,
    fVk.CoopMat, length(fVk.CoopMatShapes)]);
  CheckUtf8(fVk.CoopMat or (GetEnvironmentVariable('LAI_REQUIRE_COOPMAT') <> '1'),
    'LAI_REQUIRE_COOPMAT=1 but % has no f16 x f16 -> f32 matrix units',
    [fVk.DeviceName]);
  if not fVk.CoopMat then
    exit;
  // the products the driver lists, as a whole line each
  AddConsole('%', [fVk.CoopMatText]);
  CheckUtf8(PosEx(#10 + ONE + #10, #10 + fVk.CoopMatText + #10) > 0,
    'the product CoopMat needs is listed: %', [fVk.CoopMatText]);
  // the width of the pipelines on the matrix units: 32 also where the default
  // width differs and the device lets a pipeline require 32 (AMD: 64)
  AddConsole('subgroups of % (pipelines on the matrix units: %, at most % per work group)',
    [fVk.SubgroupSize, fVk.CoopSubgroupSize, fVk.CoopMaxSubgroups]);
  if fVk.CoopSubgroupSize <> 32 then
  begin
    // coopmat16.comp is one work group of 32 invocations; a required run must
    // not pass without the product
    CheckUtf8(GetEnvironmentVariable('LAI_REQUIRE_COOPMAT') <> '1',
      'LAI_REQUIRE_COOPMAT=1 but subgroups of % on the matrix units (coopmat16.comp needs 32)',
      [fVk.CoopSubgroupSize]);
    AddConsole('SKIP coopmat16.comp: subgroups of % on the matrix units',
      [fVk.CoopSubgroupSize]);
    exit;
  end;
  if CheckFailed(fVk.CoopMaxSubgroups >= 1, 'one subgroup per work group') then
    exit;
  // small integers: every partial sum stays within 627, exact even where the
  // matrix units sum in halves; periods of 31 and 29 (prime to 16): swapped
  // rows and columns or a wrong row stride (checked for all strides 1..32 of
  // A and B) change the result, and no sum is zero - c is uploaded as zeros,
  // so a missed store fails too
  SetLength(a, 256);
  SetLength(b, 256);
  SetLength(c, 256);
  for i := 0 to 255 do
  begin
    a[i] := ((i * 7) mod 31) - 15;
    b[i] := (((i * 5) mod 29) div 2) - 7;
  end;
  pipe := TInferVkPipeline.Create(fVk, @SPV_COOPMAT16, length(SPV_COOPMAT16), 3, 0,
    {fullsubgroups=}true);
  ba := nil;
  bb := nil;
  bc := nil;
  try
    ba := TInferVkBuffer.Create(fVk, 256 * 4, true);
    bb := TInferVkBuffer.Create(fVk, 256 * 4, true);
    bc := TInferVkBuffer.Create(fVk, 256 * 4, true);
    fVk.Upload(ba, 0, pointer(a), 256 * 4);
    fVk.Upload(bb, 0, pointer(b), 256 * 4);
    fVk.Upload(bc, 0, pointer(c), 256 * 4);
    fVk.Run(pipe, [ba, bb, bc], nil, 1);
    fVk.Download(bc, 0, pointer(c), 256 * 4);
  finally
    bc.Free;
    bb.Free;
    ba.Free;
    pipe.Free;
  end;
  bad := 0;
  for i := 0 to 15 do
    for j := 0 to 15 do
    begin
      sum := 0;
      for k := 0 to 15 do
        sum := sum + a[i * 16 + k] * b[k * 16 + j];
      if c[i * 16 + j] <> sum then
        inc(bad);
    end;
  CheckUtf8(bad = 0, 'coopmat16: % of 256 products differ from the CPU', [bad]);
end;

procedure TTestInferVulkan.UploadDownload;
var
  buf: TInferVkBuffer;
  src, dst: TSingleDynArray;
  n: PtrInt;
begin
  if not HasDevice then
    exit;
  n := 300000;
  Fill(src, n, 77, 100);
  SetLength(dst, n);
  buf := TInferVkBuffer.Create(fVk, n * 4 + 64, true);
  try
    fVk.Upload(buf, 64, pointer(src), n * 4);
    fVk.Download(buf, 64, pointer(dst), n * 4);
    Check(SameBits(pointer(src), pointer(dst), n), 'round trip');
    // a part, read back from the middle
    FillCharFast(pointer(dst)^, n * 4, 0);
    fVk.Download(buf, 64 + 4000, pointer(dst), 4000);
    Check(SameBits(@src[1000], pointer(dst), 1000), 'part');
  finally
    buf.Free;
  end;
end;

procedure TTestInferVulkan.BindsAtOffset;
const
  N = 1000;
var
  pipe: TInferVkPipeline;
  a, b, y: TInferVkBuffer;
  ha, hb, hy: TSingleDynArray;
  al, off: Int64;
  count: cardinal;
  i, bad: PtrInt;
  raised: boolean;

  function Refused(const aOffsets, aRanges: array of Int64; aCount: integer): boolean;
  begin
    result := false;
    fVk.BatchBegin;
    try
      if aCount = 3 then
        fVk.BatchDispatchAt(pipe, [a, b, y], aOffsets, aRanges, @count, 1)
      else
        fVk.BatchDispatchAt(pipe, [a, b], aOffsets, aRanges, @count, 1);
    except
      on EInferVulkan do
        result := true;
    end;
    fVk.BatchAbort;
  end;

begin
  if not HasDevice then
    exit;
  al := fVk.MinStorageAlignment;
  // Vulkan: a power of two, at most 256
  CheckUtf8((al >= 1) and (al <= 256) and (al and (al - 1) = 0),
    'minStorageBufferOffsetAlignment %', [al]);
  off := 2 * al;
  if off < 16 then
    off := 16; // a few floats before the part, whatever the alignment
  // a: junk, then the N inputs at off; y: zeros, the N outputs at off, more
  // zeros behind
  SetLength(ha, off div 4 + N);
  SetLength(hb, N);
  SetLength(hy, off div 4 + N + 8);
  for i := 0 to high(ha) do
    ha[i] := 1000 + i;
  for i := 0 to N - 1 do
    hb[i] := i * 0.5;
  pipe := TInferVkPipeline.Create(fVk, @SPV_ADD, length(SPV_ADD), 3, 4);
  a := nil;
  b := nil;
  y := nil;
  try
    a := TInferVkBuffer.Create(fVk, length(ha) * 4, true);
    b := TInferVkBuffer.Create(fVk, N * 4, true);
    y := TInferVkBuffer.Create(fVk, length(hy) * 4, true);
    fVk.Upload(a, 0, pointer(ha), length(ha) * 4);
    fVk.Upload(b, 0, pointer(hb), N * 4);
    fVk.Upload(y, 0, pointer(hy), length(hy) * 4);
    count := N;
    fVk.BatchBegin;
    try
      fVk.BatchDispatchAt(pipe, [a, b, y], [off, 0, off], [N * 4, 0, N * 4], @count,
        (N + 127) div 128);
    except
      fVk.BatchAbort;
      raise;
    end;
    fVk.BatchSubmit;
    fVk.Download(y, 0, pointer(hy), length(hy) * 4);
    bad := 0;
    for i := 0 to N - 1 do
      if hy[off div 4 + i] <> ha[off div 4 + i] + hb[i] then
        inc(bad);
    CheckUtf8(bad = 0, '% of % sums wrong at offset %', [bad, N, off]);
    bad := 0;
    for i := 0 to off div 4 - 1 do
      if hy[i] <> 0 then
        inc(bad);
    for i := off div 4 + N to high(hy) do
      if hy[i] <> 0 then
        inc(bad);
    CheckUtf8(bad = 0, '% floats outside the bound part written', [bad]);
    // refused before anything is recorded
    Check(Refused([$7FFFFFFFFFFFFF00, 0, 0], [512, 0, 0], 3),
      'an offset whose sum with the range overflows');
    if al > 1 then
      Check(Refused([al div 2, 0, 0], [N * 4, 0, 0], 3), 'a misaligned offset');
    Check(Refused([off, 0, 0], [a.Size - off + 4, 0, 0], 3), 'a range beyond the buffer');
    Check(Refused([-al, 0, 0], [N * 4, 0, 0], 3), 'a negative offset');
    Check(Refused([off, 0], [N * 4, 0], 2), 'two buffers for a pipeline of three');
    Check(Refused([off, 0], [N * 4, 0, 0], 3), 'two offsets for three buffers');
  finally
    y.Free;
    b.Free;
    a.Free;
    pipe.Free;
  end;
end;

procedure TTestInferVulkan.ProfilesBatches;
var
  pipe: TInferVkPipeline;
  a: TInferVkBuffer;
  n: cardinal;
  text: RawUtf8;
begin
  if not HasDevice then
    exit;
  if not fVk.HasTimestamps then
  begin
    AddConsole('SKIP Vulkan profiling: no timestamps on % ', [fVk.DeviceName]);
    exit;
  end;
  pipe := TInferVkPipeline.Create(fVk, @SPV_ADD, length(SPV_ADD), 3, 4);
  a := TInferVkBuffer.Create(fVk, 4 * 65536, true);
  try
    pipe.Name := 'add';
    n := 65536;
    fVk.Profile := true;
    fVk.ProfileReset;
    fVk.BatchBegin;
    fVk.BatchDispatch(pipe, [a, a, a], @n, 512);
    fVk.BatchDispatch(pipe, [a, a, a], @n, 512);
    fVk.BatchSubmit;
    text := fVk.ProfileText;
    if fVk.HasTimestamps then
      CheckUtf8(PosEx('add ', text) > 0, 'profile: %', [text])
    else
    begin
      // MoltenVK on Apple GPUs: one timestamp value for the whole batch -
      // accepted only from a portability implementation
      CheckUtf8(fVk.Portability, 'one timestamp for a whole batch on %',
        [fVk.DeviceName]);
      AddConsole('SKIP Vulkan profiling: % stamps a batch, not a dispatch',
        [fVk.DeviceName]);
    end;
  finally
    fVk.Profile := false;
    a.Free;
    pipe.Free;
  end;
end;

procedure TTestInferVulkan.LinearMatchesReference;
const
  // rows, in, out: one row, partial work, many rows, odd outputs, more
  // outputs than one dispatch dimension holds, and several gemm8.comp tiles
  // of rows and features; the last four not for the K-quants: whole blocks
  // of 32 but no multiple of 256 (Qwen2.5's 896), an odd number of blocks
  // (rows not 4-aligned for Q8_0, Q5_0 and Q4_0); one row of ten K-quant blocks
  // (matvec8.comp: more units than invocations, an odd output count); 130
  // rows of 132 features without a bias: whole tiles of the matrix units
  // stored straight from them (rows 16-byte aligned), the rest through
  // shared memory (backlog B31; 70 x 130 has no aligned rows)
  SHAPES: array[0..11, 0..2] of integer = (
    (1, 256, 1), (3, 512, 17), (37, 1024, 33), (5, 3072, 20), (1, 256, 70001),
    (70, 512, 130), (1, 32, 3), (3, 96, 17), (1, 896, 65), (20, 896, 33),
    (1, 2560, 37), (130, 256, 132));
  TYPES: array[0..7] of TInferDType = (idtF32, idtQ8_0, idtQ4_K, idtQ6_K,
    idtQ5_0, idtMXFP4, idtQ4_0, idtQ5_1);
var
  gpu: TInferVulkanBackend;
  ref: TInferCpuBackend;
  s, t, i, o, rows, nin, nout: PtrInt;
  kind: TInferDType;
  x, bias, wf, wd, y1, y2, y3: TSingleDynArray;
  wq: RawByteString;
  data: pointer;
  b: PSingleArray;
  e: double;
  calls: Int64;
  matvec, gemm, coop: boolean;
  pairs, last: PtrInt;
  tol, worst: double;
  units: Int64;
begin
  if not HasDevice then
    exit;
  gpu := TInferVulkanBackend.Create;
  ref := TInferCpuBackend.Create;
  try
    // round 7: gemm8.comp on the matrix units (backlog B31), where the device
    // has them - half-float inputs, so 2e-3 for its weights (COOPMAT_TYPES)
    coop := gpu.UseCoopMat;
    last := 6 + ord(coop);
    worst := 0;
    AddConsole('Vulkan matrix units for gemm8.comp: %', [coop]);
    // both builds of linear8.comp where the device has subgroups
    if gpu.SubgroupLinear then
      AddConsole('Vulkan subgroups: % invocations', [gpu.Vulkan.SubgroupSize])
    else
      AddConsole('Vulkan subgroups: none usable (shared-memory linear8 only)');
    // and matvec8.comp for one row of the block types but MXFP4, gemm8.comp or
    // linear8.comp for many rows
    // (one and two features per 32 invocations); last the plain linear.comp
    // for every type (PlainLinear)
    matvec := gpu.UseMatvec;
    gemm := gpu.UseGemm;
    pairs := gpu.MatvecPairsFrom;
    for s := ord(not gpu.SubgroupLinear) * 3 to last do
    begin
      gpu.UseCoopMat := s = 7;
      gpu.PlainLinear := s = 6;
      gpu.UseSubgroups := s < 3;
      gpu.UseMatvec := s mod 3 <> 0;
      gpu.UseGemm := (s mod 3 = 0) or (s = 7);
      if s mod 3 = 2 then
        gpu.MatvecPairsFrom := 0
      else
        gpu.MatvecPairsFrom := MaxInt;
      for t := 0 to high(TYPES) do
      begin
        kind := TYPES[t];
        for i := 0 to high(SHAPES) do
        begin
          if (i in [6..9]) and (kind in [idtQ4_K, idtQ6_K]) then
            continue;
          rows := SHAPES[i, 0];
          nin := SHAPES[i, 1];
          nout := SHAPES[i, 2];
          Fill(x, rows * nin, 11 + i, 3);
          Fill(bias, nout, 21 + i, 1);
          b := nil;
          if not odd(i) then
            b := pointer(bias);
          case kind of
            idtF32:
              begin
                Fill(wf, nout * nin, 31 + i, 0.1);
                data := pointer(wf);
              end;
            idtQ8_0:
              begin
                wq := RandomQ8(nout, nin, 41 + i);
                data := pointer(wq);
              end;
            idtQ5_0:
              begin
                wq := RandomQ5(nout, nin, 141 + i);
                data := pointer(wq);
              end;
            idtQ4_0:
              begin
                // 18 bytes per block: every row of an odd number of blocks
                // starts 2-aligned only
                wq := RandomQ4(nout, nin, 341 + i);
                data := pointer(wq);
              end;
            idtQ5_1:
              begin
                wq := RandomQ51(nout, nin, 441 + i);
                data := pointer(wq);
              end;
            idtMXFP4:
              begin
                // 17 bytes per block: rows of an odd number of blocks are
                // not 4-aligned
                wq := RandomMxfp4(nout, nin, 241 + i);
                data := pointer(wq);
              end;
          else
            begin
              wq := RandomK(kind, nout, nin, 51 + i + 10 * t);
              data := pointer(wq);
            end;
          end;
          SetLength(wd, nout * nin);
          for o := 0 to nout - 1 do
            InferRowToF32(data, kind, o, nin, @wd[o * nin]);
          SetLength(y1, rows * nout);
          SetLength(y2, rows * nout);
          ref.Linear(pointer(x), rows, nin, InferWeight(pointer(wd), idtF32), nout,
            b, pointer(y1));
          // the cache knows a matrix by address, type and size: a new array
          // of a former size may get a former address (130 x 256 x 132 and
          // 37 x 1024 x 33 are as large in F32)
          gpu.ClearWeights;
          calls := gpu.GpuLinears;
          units := gpu.CoopMatLinears;
          gpu.Linear(pointer(x), rows, nin, InferWeight(data, kind), nout, b,
            pointer(y2));
          CheckUtf8(gpu.GpuLinears = calls + 1, '% on the device', [INFER_DTYPE_NAME[kind]]);
          e := RelError(pointer(y2), pointer(y1), rows * nout);
          tol := 1e-5;
          if (s = 7) and (rows >= 16) and (kind in [idtQ8_0, idtQ4_0, idtQ5_0,
             idtQ5_1, idtQ4_K, idtQ6_K]) then
          begin
            // these on the matrix units, nothing else
            CheckUtf8(gpu.CoopMatLinears > units, '% % x % x % on the matrix units',
              [INFER_DTYPE_NAME[kind], rows, nin, nout]);
            tol := 2e-3;
            if e > worst then
              worst := e;
          end
          else
            CheckUtf8(gpu.CoopMatLinears = units, '% % x % x % (kernels %) not on ' +
              'the matrix units', [INFER_DTYPE_NAME[kind], rows, nin, nout, s]);
          CheckUtf8(e <= tol, '% % x % x % (kernels %): relative error %',
            [INFER_DTYPE_NAME[kind], rows, nin, nout, s, e]);
          // again, from the weight cache: the same bits
          SetLength(y3, rows * nout);
          gpu.Linear(pointer(x), rows, nin, InferWeight(data, kind), nout, b,
            pointer(y3));
          CheckUtf8(SameBits(pointer(y2), pointer(y3), rows * nout),
            '% cached weights', [INFER_DTYPE_NAME[kind]]);
        end;
      end;
    end;
    gpu.UseSubgroups := gpu.SubgroupLinear;
    gpu.PlainLinear := false;
    gpu.UseMatvec := matvec;
    gpu.UseGemm := gemm;
    if coop then
      AddConsole('matrix units: largest relative error %', [worst]);
    gpu.UseCoopMat := false; // the MXFP4 edges below: gemm8.comp
    gpu.MatvecPairsFrom := pairs;
    // MXFP4 with the exponents 0 and 1: the scale is subnormal (Vulkan may
    // flush it), the weights 4 * 2^-128 and 2 * 2^-127 are not - times
    // inputs of 2^126, every row sums exactly to 32 (one row: linear8, 16
    // rows: gemm8)
    wq := RandomMxfp4(2, 32, 5);
    PInferBlockMxfp4Array(wq)^[0].e := 0;
    FillCharFast(PInferBlockMxfp4Array(wq)^[0].qs, 16, $44);
    PInferBlockMxfp4Array(wq)^[1].e := 1;
    FillCharFast(PInferBlockMxfp4Array(wq)^[1].qs, 16, $22);
    for s := 0 to 1 do
    begin
      rows := 1 + s * 15;
      SetLength(x, rows * 32);
      for o := 0 to rows * 32 - 1 do
        PCardinal(@x[o])^ := cardinal(253) shl 23; // 2^126
      SetLength(y2, rows * 2);
      calls := gpu.GpuLinears;
      gpu.ClearWeights;
      gpu.Linear(pointer(x), rows, 32, InferWeight(pointer(wq), idtMXFP4), 2, nil,
        pointer(y2));
      Check(gpu.GpuLinears = calls + 1, 'MXFP4 edge exponents on the device');
      for o := 0 to rows * 2 - 1 do
        CheckUtf8(y2[o] = 32, 'MXFP4 subnormal scale, % rows: % at %', [rows, y2[o], o]);
    end;
    // F32 with inputs no multiple of 8: linear.comp instead of linear8.comp
    Fill(x, 3 * 36, 61, 2);
    Fill(wf, 5 * 36, 62, 0.5);
    SetLength(y1, 3 * 5);
    SetLength(y2, 3 * 5);
    ref.Linear(pointer(x), 3, 36, InferWeight(pointer(wf), idtF32), 5, nil, pointer(y1));
    calls := gpu.GpuLinears;
    gpu.Linear(pointer(x), 3, 36, InferWeight(pointer(wf), idtF32), 5, nil, pointer(y2));
    Check(gpu.GpuLinears = calls + 1, 'F32 x 36 on the device');
    e := RelError(pointer(y2), pointer(y1), 3 * 5);
    CheckUtf8(e <= 1e-5, 'F32 3 x 36 x 5: relative error %', [e]);
  finally
    ref.Free;
    gpu.Free;
  end;
end;

procedure TTestInferVulkan.LinearInParts;
const
  NIN = 256;
  NOUT = 37;
  PART = 10;
  ROW_COUNTS: array[0..2] of integer = (1, 3, 20);
  TYPES: array[0..2] of TInferDType = (idtF32, idtQ8_0, idtQ6_K);
var
  gpu: TInferVulkanBackend;
  ref: TInferCpuBackend;
  vk: TInferVulkan;
  t, r, o, rows: PtrInt;
  kind: TInferDType;
  rowBytes: Int64;
  x, wf, wd, y1, y2: TSingleDynArray;
  wq: RawByteString;
  data: pointer;
  xb, yb, tb: TInferVkBuffer;
  e: double;
  raised: boolean;
begin
  if not HasDevice then
    exit;
  gpu := TInferVulkanBackend.Create;
  ref := TInferCpuBackend.Create;
  try
    vk := gpu.Vulkan;
    gpu.UseMatvec := true; // one row of Q8_0 / Q6_K: matvec8.comp
    gpu.UseCoopMat := false; // 20 rows: gemm8.comp, exact to 1e-5
    for t := 0 to high(TYPES) do
    begin
      kind := TYPES[t];
      case kind of
        idtF32:
          begin
            Fill(wf, NOUT * NIN, 71, 0.1);
            data := pointer(wf);
          end;
        idtQ8_0:
          begin
            wq := RandomQ8(NOUT, NIN, 72);
            data := pointer(wq);
          end;
      else
        begin
          wq := RandomK(kind, NOUT, NIN, 73);
          data := pointer(wq);
        end;
      end;
      SetLength(wd, NOUT * NIN);
      for o := 0 to NOUT - 1 do
        InferRowToF32(data, kind, o, NIN, @wd[o * NIN]);
      rowBytes := Int64(NIN div INFER_DTYPE_BLOCK[kind]) * INFER_DTYPE_SIZE[kind];
      // a limit no multiple of a row: it rounds down to PART rows
      gpu.MaxLinearBytes := PART * rowBytes + 2;
      CheckUtf8(gpu.LinearPart(kind, NIN, NOUT) = PART, '% parts of %',
        [INFER_DTYPE_NAME[kind], gpu.LinearPart(kind, NIN, NOUT)]);
      for r := 0 to high(ROW_COUNTS) do
      begin
        rows := ROW_COUNTS[r];
        Fill(x, rows * NIN, 74 + r, 2);
        SetLength(y1, rows * NOUT);
        SetLength(y2, rows * NOUT);
        ref.Linear(pointer(x), rows, NIN, InferWeight(pointer(wd), idtF32), NOUT,
          nil, pointer(y1));
        xb := nil;
        yb := nil;
        tb := nil;
        gpu.GpuLock;
        try
          gpu.UploadLinear(InferWeight(data, kind), NIN, NOUT);
          xb := TInferVkBuffer.Create(vk, rows * NIN * 4, true);
          yb := TInferVkBuffer.Create(vk, rows * NOUT * 4, true);
          tb := TInferVkBuffer.Create(vk, rows * PART * 4, true);
          vk.Upload(xb, 0, pointer(x), rows * NIN * 4);
          vk.BatchBegin;
          try
            gpu.RecordLinear(xb, rows, NIN, InferWeight(data, kind), NOUT, yb,
              true, tb);
          except
            vk.BatchAbort;
            raise;
          end;
          vk.BatchSubmit;
          vk.Download(yb, 0, pointer(y2), rows * NOUT * 4);
          // no buffer for the parts: refused while recording
          raised := false;
          vk.BatchBegin;
          try
            gpu.RecordLinear(xb, rows, NIN, InferWeight(data, kind), NOUT, yb);
          except
            on EInferVulkan do
              raised := true;
          end;
          vk.BatchAbort;
          Check(raised, 'parts need a buffer');
        finally
          tb.Free;
          yb.Free;
          xb.Free;
          gpu.GpuUnLock;
        end;
        e := RelError(pointer(y2), pointer(y1), rows * NOUT);
        CheckUtf8(e <= 1e-5, '% % rows in parts: relative error %',
          [INFER_DTYPE_NAME[kind], rows, e]);
      end;
    end;
  finally
    ref.Free;
    gpu.Free;
  end;
end;

procedure TTestInferVulkan.CheckSharedScratch(gpu: TInferVulkanBackend;
  ref: TInferCpuBackend);
const
  ROWS: array[0..1] of integer = (128, 130);
  NIN: array[0..1] of integer = (1024, 800);
  NOUT: array[0..1] of integer = (64, 70);
var
  vk: TInferVulkan;
  j, o: PtrInt;
  x, y1, y2, wd, bias: array[0..1] of TSingleDynArray;
  y3: TSingleDynArray;
  wq: array[0..1] of RawByteString;
  xb, yb: array[0..1] of TInferVkBuffer;
  yb3: TInferVkBuffer;
  splits: Int64;
  e: double;
  half: boolean;
begin
  vk := gpu.Vulkan;
  gpu.CmSplitMinK := 64;
  // without the activations in half floats: their conversion would bring a
  // barrier of its own between the products on x[1] and x[0] (Codex review)
  half := gpu.UseCmHalf;
  gpu.UseCmHalf := false;
  for j := 0 to 1 do
  begin
    Fill(x[j], ROWS[j] * NIN[j], 131 + j, 3);
    Fill(bias[j], NOUT[j], 133 + j, 1);
    wq[j] := RandomQ8(NOUT[j], NIN[j], 135 + j);
    SetLength(wd[j], NOUT[j] * NIN[j]);
    for o := 0 to NOUT[j] - 1 do
      InferRowToF32(pointer(wq[j]), idtQ8_0, o, NIN[j], @wd[j][o * NIN[j]]);
    SetLength(y1[j], ROWS[j] * NOUT[j]);
    SetLength(y2[j], ROWS[j] * NOUT[j]);
    ref.Linear(pointer(x[j]), ROWS[j], NIN[j], InferWeight(pointer(wd[j]), idtF32),
      NOUT[j], pointer(bias[j]), pointer(y1[j]));
  end;
  SetLength(y3, ROWS[0] * NOUT[0]);
  FillCharFast(xb, SizeOf(xb), 0);
  FillCharFast(yb, SizeOf(yb), 0);
  yb3 := nil;
  // before the lock: ClearWeights takes it too (not reentrant)
  gpu.ClearWeights;
  gpu.GpuLock;
  try
    for j := 0 to 1 do
    begin
      gpu.UploadLinear(InferWeight(pointer(wq[j]), idtQ8_0), NIN[j], NOUT[j]);
      gpu.DeviceWeight(pointer(bias[j]), idtF32, Int64(NOUT[j]) * 4);
      xb[j] := TInferVkBuffer.Create(vk, ROWS[j] * NIN[j] * 4, true);
      yb[j] := TInferVkBuffer.Create(vk, ROWS[j] * NOUT[j] * 4, true);
      vk.Upload(xb[j], 0, pointer(x[j]), ROWS[j] * NIN[j] * 4);
    end;
    yb3 := TInferVkBuffer.Create(vk, ROWS[0] * NOUT[0] * 4, true);
    splits := gpu.CmSplitLinears;
    vk.BatchBegin;
    try
      gpu.RecordLinear(xb[0], ROWS[0], NIN[0], InferWeight(pointer(wq[0]), idtQ8_0),
        NOUT[0], yb[0], false, nil, pointer(bias[0]));
      vk.BatchFlush;
      gpu.RecordLinear(xb[1], ROWS[1], NIN[1], InferWeight(pointer(wq[1]), idtQ8_0),
        NOUT[1], yb[1], false, nil, pointer(bias[1]));
      gpu.RecordLinear(xb[0], ROWS[0], NIN[0], InferWeight(pointer(wq[0]), idtQ8_0),
        NOUT[0], yb3, true, nil, pointer(bias[0]));
    except
      vk.BatchAbort;
      raise;
    end;
    vk.BatchSubmit;
    for j := 0 to 1 do
      vk.Download(yb[j], 0, pointer(y2[j]), ROWS[j] * NOUT[j] * 4);
    vk.Download(yb3, 0, pointer(y3), ROWS[0] * NOUT[0] * 4);
  finally
    gpu.UseCmHalf := half;
    yb3.Free;
    for j := 0 to 1 do
    begin
      yb[j].Free;
      xb[j].Free;
    end;
    gpu.GpuUnLock;
  end;
  CheckUtf8(gpu.CmSplitLinears = splits + 3, 'three products in input ranges (%)',
    [gpu.CmSplitLinears - splits]);
  for j := 0 to 1 do
  begin
    e := RelError(pointer(y2[j]), pointer(y1[j]), ROWS[j] * NOUT[j]);
    CheckUtf8(e <= 2e-3, 'shared scratch, product %: relative error %', [j, e]);
  end;
  e := RelError(pointer(y3), pointer(y1[0]), ROWS[0] * NOUT[0]);
  CheckUtf8(e <= 2e-3, 'shared scratch, product 0 again: relative error %', [e]);
end;

procedure TTestInferVulkan.LinearSplitK;
const
  // rows, inputs, outputs, CmSplitMinK: one whole tile in 4 ranges of 256;
  // partial tiles of rows and outputs in 3 ranges of 352, 352 and 320 (across
  // the 256 inputs of a Q4_K block); 7 ranges of 128, the last of 32 (Q8_0
  // only: 800 inputs are no row of a K-quant); 20 rows in 8 ranges of 64
  SHAPES: array[0..3, 0..3] of integer = ((128, 1024, 64, 256),
    (130, 1024, 70, 288), (130, 800, 70, 96), (20, 512, 33, 64));
  TYPES: array[0..2] of TInferDType = (idtQ8_0, idtQ4_K, idtQ6_K);
var
  gpu: TInferVulkanBackend;
  ref: TInferCpuBackend;
  vk: TInferVulkan;
  t, i, o, rows, nin, nout, part: PtrInt;
  kind: TInferDType;
  x, bias, wd, y1, y2, y3, y4, pp: TSingleDynArray;
  wq: RawByteString;
  b: PSingleArray;
  xb, yb, tb, pb: TInferVkBuffer;
  splits, units, conv, folds, own: Int64;
  groups, ns, k: integer;
  e, e0: double;
  sum: single;

  // RecordLinear in a batch of its own, its result into y (aTemp: the buffer
  // of the parts)
  procedure Run(var y: TSingleDynArray; aTemp: TInferVkBuffer);
  begin
    SetLength(y, rows * nout);
    vk.BatchBegin;
    try
      gpu.RecordLinear(xb, rows, nin, InferWeight(pointer(wq), kind), nout, yb,
        true, aTemp, b);
    except
      vk.BatchAbort;
      raise;
    end;
    vk.BatchSubmit;
    vk.Download(yb, 0, pointer(y), rows * nout * 4);
  end;

begin
  if not HasDevice then
    exit;
  gpu := TInferVulkanBackend.Create;
  ref := TInferCpuBackend.Create;
  try
    if not gpu.UseCoopMat then
    begin
      AddConsole('SKIP split-K: no matrix units on %', [gpu.Vulkan.DeviceName]);
      exit;
    end;
    CheckUtf8(gpu.CmSplitGroups > 0, 'split-K on by default (%)',
      [gpu.CmSplitGroups]);
    vk := gpu.Vulkan;
    groups := gpu.CmSplitGroups;
    for t := 0 to high(TYPES) do
    begin
      kind := TYPES[t];
      for i := 0 to high(SHAPES) do
      begin
        rows := SHAPES[i, 0];
        nin := SHAPES[i, 1];
        nout := SHAPES[i, 2];
        if nin mod INFER_DTYPE_BLOCK[kind] <> 0 then
          continue;
        Fill(x, rows * nin, 81 + i, 3);
        Fill(bias, nout, 91 + i, 1);
        b := nil;
        if not odd(i) then
          b := pointer(bias);
        if kind = idtQ8_0 then
          wq := RandomQ8(nout, nin, 101 + i)
        else
          wq := RandomK(kind, nout, nin, 111 + i + 10 * t);
        SetLength(wd, nout * nin);
        for o := 0 to nout - 1 do
          InferRowToF32(pointer(wq), kind, o, nin, @wd[o * nin]);
        SetLength(y1, rows * nout);
        ref.Linear(pointer(x), rows, nin, InferWeight(pointer(wd), idtF32), nout,
          b, pointer(y1));
        xb := nil;
        yb := nil;
        // before the lock: ClearWeights takes it too (not reentrant)
        gpu.ClearWeights;
        gpu.GpuLock;
        try
          gpu.UploadLinear(InferWeight(pointer(wq), kind), nin, nout);
          // a batch cannot upload: the bias beforehand (Codex review)
          if b <> nil then
            gpu.DeviceWeight(b, idtF32, Int64(nout) * 4);
          xb := TInferVkBuffer.Create(vk, rows * nin * 4, true);
          yb := TInferVkBuffer.Create(vk, rows * nout * 4, true);
          vk.Upload(xb, 0, pointer(x), rows * nin * 4);
          // in ranges of at least CmSplitMinK inputs (the last may be shorter)
          gpu.CmSplitMinK := SHAPES[i, 3];
          splits := gpu.CmSplitLinears;
          units := gpu.CoopMatLinears;
          Run(y2, nil);
          CheckUtf8((gpu.CmSplitLinears = splits + 1) and
            (gpu.CoopMatLinears = units + 1), '% % x % x % in input ranges',
            [INFER_DTYPE_NAME[kind], rows, nin, nout]);
          // the same without split-K: one dispatch, the same sum but for its
          // order
          gpu.CmSplitGroups := 0;
          try
            Run(y3, nil);
          finally
            gpu.CmSplitGroups := groups;
          end;
          CheckUtf8((gpu.CmSplitLinears = splits + 1) and
            (gpu.CoopMatLinears = units + 2), '% % x % x % without split-K',
            [INFER_DTYPE_NAME[kind], rows, nin, nout]);
          // side by side with products of the whole budget (CmSideGroups):
          // no input ranges, the same as without split-K bit for bit
          own := gpu.CmGroups(kind, nin, rows, nout);
          CheckUtf8((own > 0) and (own < groups), '% % x % x %: % work groups',
            [INFER_DTYPE_NAME[kind], rows, nin, nout, own]);
          gpu.CmSideGroups := groups;
          try
            Run(y4, nil);
          finally
            gpu.CmSideGroups := 0;
          end;
          CheckUtf8((gpu.CmSplitLinears = splits + 1) and
            CompareMem(pointer(y4), pointer(y3), rows * nout * 4),
            '% % x % x % side by side: no input ranges',
            [INFER_DTYPE_NAME[kind], rows, nin, nout]);
          // side by side with fewer: split on its own work groups, as before
          gpu.CmSideGroups := groups - 1;
          try
            Run(y4, nil);
          finally
            gpu.CmSideGroups := 0;
          end;
          CheckUtf8((gpu.CmSplitLinears = splits + 2) and
            CompareMem(pointer(y4), pointer(y2), rows * nout * 4),
            '% % x % x % side by side below the budget: split as alone',
            [INFER_DTYPE_NAME[kind], rows, nin, nout]);
          // RecordLinearParts (no bias): the partial sums left in the scratch,
          // summed here in their order - y2 (splitsum.comp) bit for bit
          if b = nil then
          begin
            folds := gpu.CmSplitFolds;
            vk.BatchBegin;
            try
              pb := gpu.RecordLinearParts(xb, rows, nin,
                InferWeight(pointer(wq), kind), nout, yb, ns);
            except
              vk.BatchAbort;
              raise;
            end;
            vk.BatchSubmit;
            CheckUtf8((ns > 1) and (pb <> yb) and (gpu.CmSplitFolds = folds + 1),
              '% % x % x %: % partial sums left', [INFER_DTYPE_NAME[kind], rows,
              nin, nout, ns]);
            if ns > 1 then
            begin
              SetLength(pp, ns * rows * nout);
              vk.Download(pb, 0, pointer(pp), ns * rows * nout * 4);
              SetLength(y4, rows * nout);
              for o := 0 to rows * nout - 1 do
              begin
                sum := pp[o];
                for k := 1 to ns - 1 do
                  sum := sum + pp[k * rows * nout + o];
                y4[o] := sum;
              end;
              CheckUtf8(CompareMem(pointer(y4), pointer(y2), rows * nout * 4),
                '% % x % x %: the partial sums summed as splitsum.comp',
                [INFER_DTYPE_NAME[kind], rows, nin, nout]);
            end;
          end;
        finally
          yb.Free;
          xb.Free;
          gpu.GpuUnLock;
        end;
        e := RelError(pointer(y2), pointer(y1), rows * nout);
        e0 := RelError(pointer(y3), pointer(y1), rows * nout);
        AddConsole('split-K % % x % x %: relative error % (without %)',
          [INFER_DTYPE_NAME[kind], rows, nin, nout, e, e0]);
        CheckUtf8(e <= 2e-3, '% % x % x % in input ranges: relative error %',
          [INFER_DTYPE_NAME[kind], rows, nin, nout, e]);
        CheckUtf8(RelError(pointer(y2), pointer(y3), rows * nout) <= 1e-4,
          '% % x % x %: input ranges against one dispatch',
          [INFER_DTYPE_NAME[kind], rows, nin, nout]);
      end;
    end;
    // several split products in one batch share the scratch of the partial
    // sums: A (no barrier asked for), a new command buffer, B (no barrier
    // asked for), A again in the same command buffer as B - in 16 ranges of 64
    // and 9 ranges of 96 (the last of 32); B to A again relies on the barrier
    // RecordProduct puts after splitsum.comp alone (a new command buffer
    // starts with one anyway); each against the reference
    CheckSharedScratch(gpu, ref);
    // a matrix in parts of 32 features (32, 32, 6): on the matrix units, but
    // never in input ranges
    kind := idtQ8_0;
    rows := 130;
    nin := 1024;
    nout := 70;
    part := 32;
    b := nil;
    Fill(x, rows * nin, 121, 3);
    wq := RandomQ8(nout, nin, 122);
    SetLength(wd, nout * nin);
    for o := 0 to nout - 1 do
      InferRowToF32(pointer(wq), kind, o, nin, @wd[o * nin]);
    SetLength(y1, rows * nout);
    ref.Linear(pointer(x), rows, nin, InferWeight(pointer(wd), idtF32), nout, nil,
      pointer(y1));
    gpu.MaxLinearBytes := part * (nin div 32) * 34;
    CheckUtf8(gpu.LinearPart(kind, nin, nout) = part, 'parts of %',
      [gpu.LinearPart(kind, nin, nout)]);
    gpu.CmSplitMinK := 32;
    xb := nil;
    yb := nil;
    tb := nil;
    // before the lock: ClearWeights takes it too (not reentrant)
    gpu.ClearWeights;
    gpu.GpuLock;
    try
      gpu.UploadLinear(InferWeight(pointer(wq), kind), nin, nout);
      xb := TInferVkBuffer.Create(vk, rows * nin * 4, true);
      yb := TInferVkBuffer.Create(vk, rows * nout * 4, true);
      tb := TInferVkBuffer.Create(vk, rows * part * 4, true);
      vk.Upload(xb, 0, pointer(x), rows * nin * 4);
      splits := gpu.CmSplitLinears;
      units := gpu.CoopMatLinears;
      conv := gpu.CmHalfConversions;
      Run(y2, tb);
      CheckUtf8((gpu.CmSplitLinears = splits) and (gpu.CoopMatLinears = units + 3),
        'parts on the matrix units, not in input ranges (% split, % on the units)',
        [gpu.CmSplitLinears - splits, gpu.CoopMatLinears - units]);
      // the copies of the parts write y: the parts share one conversion
      CheckUtf8(gpu.CmHalfConversions = conv + 1, 'parts: % conversions',
        [gpu.CmHalfConversions - conv]);
    finally
      tb.Free;
      yb.Free;
      xb.Free;
      gpu.GpuUnLock;
    end;
    e := RelError(pointer(y2), pointer(y1), rows * nout);
    CheckUtf8(e <= 2e-3, 'parts on the matrix units: relative error %', [e]);
  finally
    ref.Free;
    gpu.Free;
  end;
end;

procedure TTestInferVulkan.LinearHalfActivations;
const
  // rows, inputs, outputs: a whole tile, partial tiles of rows and outputs
  // (both in input ranges by default), a few rows
  SHAPES: array[0..2, 0..2] of integer = ((128, 1024, 64), (130, 1024, 70),
    (20, 512, 33));
  TYPES: array[0..2] of TInferDType = (idtQ8_0, idtQ4_K, idtQ6_K);
  // the batch of shared and new inputs: A wide enough to still run when the
  // next input is converted, B narrow
  BR = 512;
  BIN = 1024;
  BA = 1024;
  BB = 64;
var
  gpu: TInferVulkanBackend;
  ref: TInferCpuBackend;
  vk: TInferVulkan;
  t, i, o, j, sp, rows, nin, nout: PtrInt;
  kind: TInferDType;
  x, wd, y1, y2, y3: TSingleDynArray;
  x0, x1, wa, wb, ra0, ra1, rb0, rb1: TSingleDynArray;
  ya, ys: array[0..1] of TSingleDynArray;
  yb: array[0..2] of TSingleDynArray;
  wq, qa, qb: RawByteString;
  xb, ybuf, cb: TInferVkBuffer;
  xs: array[0..1] of TInferVkBuffer;
  yab: array[0..1] of TInferVkBuffer;
  ybb: array[0..2] of TInferVkBuffer;
  conv, units, most, splits: Int64;
  groups: integer;
  e: double;

  // RecordLinear in a batch of its own, its result into y - the output first
  // NaN, so that a value not written fails the comparisons (Codex review)
  // - the partial sums of split-K NaN too, once they exist (made by the first
  // split product, which is checked against the reference): a product that
  // misses some would else find those of the run before (Codex review)
  procedure Run(var y: TSingleDynArray);
  var
    k: PtrInt;
    part: TInferVkBuffer;
    nan: TSingleDynArray;
    bytes: Int64;
  begin
    SetLength(y, rows * nout);
    for k := 0 to rows * nout - 1 do
      PCardinal(@y[k])^ := $7fc00000;
    vk.Upload(ybuf, 0, pointer(y), rows * nout * 4);
    part := TInferVulkanBackendAccess(gpu).fCmPart;
    if part <> nil then
    begin
      // the ranges of these shapes: at most their largest nin (1024) / the
      // inputs per step of the kernel (GEMM_CM_K, 32) - grows with SHAPES
      bytes := Int64(rows) * nout * 4 * 32;
      if bytes > part.Size then
        bytes := part.Size;
      SetLength(nan, bytes shr 2);
      for k := 0 to high(nan) do
        PCardinal(@nan[k])^ := $7fc00000;
      vk.Upload(part, 0, pointer(nan), bytes);
    end;
    vk.BatchBegin;
    try
      gpu.RecordLinear(xb, rows, nin, InferWeight(pointer(wq), kind), nout, ybuf);
    except
      vk.BatchAbort;
      raise;
    end;
    vk.BatchSubmit;
    vk.Download(ybuf, 0, pointer(y), rows * nout * 4);
  end;

  procedure Reference(const aX, aW: TSingleDynArray; aRows, aIn, aOut: PtrInt;
    var aY: TSingleDynArray);
  begin
    SetLength(aY, aRows * aOut);
    ref.Linear(pointer(aX), aRows, aIn, InferWeight(pointer(aW), idtF32), aOut, nil,
      pointer(aY));
  end;

begin
  if not HasDevice then
    exit;
  gpu := TInferVulkanBackend.Create;
  ref := TInferCpuBackend.Create;
  try
    if not gpu.UseCoopMat then
    begin
      AddConsole('SKIP half-float activations: no matrix units on %',
        [gpu.Vulkan.DeviceName]);
      exit;
    end;
    CheckUtf8(gpu.UseCmHalf, 'activations in half floats by default', []);
    vk := gpu.Vulkan;
    groups := gpu.CmSplitGroups;
    // each product: converted once, the same sums as from its tiles converted
    // by the product itself, and with an input above CmHalfMaxBytes
    for t := 0 to high(TYPES) do
    begin
      kind := TYPES[t];
      for i := 0 to high(SHAPES) do
      begin
        rows := SHAPES[i, 0];
        nin := SHAPES[i, 1];
        nout := SHAPES[i, 2];
        if nin mod INFER_DTYPE_BLOCK[kind] <> 0 then
          continue;
        Fill(x, rows * nin, 141 + i, 3);
        if kind = idtQ8_0 then
          wq := RandomQ8(nout, nin, 151 + i)
        else
          wq := RandomK(kind, nout, nin, 161 + i + 10 * t);
        SetLength(wd, nout * nin);
        for o := 0 to nout - 1 do
          InferRowToF32(pointer(wq), kind, o, nin, @wd[o * nin]);
        Reference(x, wd, rows, nin, nout, y1);
        xb := nil;
        ybuf := nil;
        // before the lock: ClearWeights takes it too (not reentrant)
        gpu.ClearWeights;
        gpu.GpuLock;
        try
          gpu.UploadLinear(InferWeight(pointer(wq), kind), nin, nout);
          xb := TInferVkBuffer.Create(vk, rows * nin * 4, true);
          ybuf := TInferVkBuffer.Create(vk, rows * nout * 4, true);
          vk.Upload(xb, 0, pointer(x), rows * nin * 4);
          // with split-K (the default for these shapes) and without: missing
          // writes of the products would otherwise hide behind partial sums
          // of the run before (Codex review)
          for sp := 0 to 1 do
          begin
            if sp = 1 then
              gpu.CmSplitGroups := 0;
            conv := gpu.CmHalfConversions;
            units := gpu.CoopMatLinears;
            splits := gpu.CmSplitLinears;
            Run(y2);
            CheckUtf8((gpu.CmHalfConversions = conv + 1) and
              (gpu.CoopMatLinears = units + 1), '% % x % x %: one conversion',
              [INFER_DTYPE_NAME[kind], rows, nin, nout]);
            e := RelError(pointer(y2), pointer(y1), rows * nout);
            CheckUtf8(e <= 2e-3, '% % x % x % on half floats (split-K %): ' +
              'relative error %', [INFER_DTYPE_NAME[kind], rows, nin, nout, sp = 0, e]);
            gpu.UseCmHalf := false;
            try
              Run(y3);
            finally
              gpu.UseCmHalf := true;
            end;
            CheckUtf8(CompareMem(pointer(y2), pointer(y3), rows * nout * 4),
              '% % x % x %: the same sums without UseCmHalf',
              [INFER_DTYPE_NAME[kind], rows, nin, nout]);
            // one byte less than the input in half floats: no conversion
            most := gpu.CmHalfMaxBytes;
            gpu.CmHalfMaxBytes := Int64(rows) * nin * 2 - 1;
            try
              Run(y3);
            finally
              gpu.CmHalfMaxBytes := most;
            end;
            CheckUtf8((gpu.CmHalfConversions = conv + 1) and
              (gpu.CoopMatLinears = units + 3), '% % x % x %: above CmHalfMaxBytes',
              [INFER_DTYPE_NAME[kind], rows, nin, nout]);
            // three products in input ranges, then none
            CheckUtf8(gpu.CmSplitLinears = splits + 3 * (1 - sp),
              '% % x % x %: % in input ranges (split-K %)', [INFER_DTYPE_NAME[kind],
              rows, nin, nout, gpu.CmSplitLinears - splits, sp = 0]);
            CheckUtf8(CompareMem(pointer(y2), pointer(y3), rows * nout * 4),
              '% % x % x %: the same sums above CmHalfMaxBytes',
              [INFER_DTYPE_NAME[kind], rows, nin, nout]);
          end;
        finally
          gpu.CmSplitGroups := groups;
          ybuf.Free;
          xb.Free;
          gpu.GpuUnLock;
        end;
      end;
    end;
    // one batch without split-K (no barriers of its own): A and B on x0 without
    // a barrier share one conversion; A on x1 right after them converts again
    // (BatchBarrier first: both may still read the half floats); B on x0
    // converts again (another input was converted), and once more after a copy
    // of x1 into x0 (an operation in between, which changed x0); then, with
    // split-K, B twice on x1 without a barrier asked for: one conversion
    Fill(x0, BR * BIN, 171, 3);
    Fill(x1, BR * BIN, 172, 3);
    qa := RandomQ8(BA, BIN, 173);
    qb := RandomQ8(BB, BIN, 174);
    SetLength(wa, BA * BIN);
    for o := 0 to BA - 1 do
      InferRowToF32(pointer(qa), idtQ8_0, o, BIN, @wa[o * BIN]);
    SetLength(wb, BB * BIN);
    for o := 0 to BB - 1 do
      InferRowToF32(pointer(qb), idtQ8_0, o, BIN, @wb[o * BIN]);
    Reference(x0, wa, BR, BIN, BA, ra0);
    Reference(x1, wa, BR, BIN, BA, ra1);
    Reference(x0, wb, BR, BIN, BB, rb0);
    Reference(x1, wb, BR, BIN, BB, rb1);
    FillCharFast(xs, SizeOf(xs), 0);
    FillCharFast(yab, SizeOf(yab), 0);
    FillCharFast(ybb, SizeOf(ybb), 0);
    cb := nil;
    groups := gpu.CmSplitGroups;
    // before the lock: ClearWeights takes it too (not reentrant)
    gpu.ClearWeights;
    gpu.GpuLock;
    try
      gpu.UploadLinear(InferWeight(pointer(qa), idtQ8_0), BIN, BA);
      gpu.UploadLinear(InferWeight(pointer(qb), idtQ8_0), BIN, BB);
      for j := 0 to 1 do
      begin
        xs[j] := TInferVkBuffer.Create(vk, BR * BIN * 4, true);
        yab[j] := TInferVkBuffer.Create(vk, BR * BA * 4, true);
      end;
      for j := 0 to 2 do
        ybb[j] := TInferVkBuffer.Create(vk, BR * BB * 4, true);
      cb := TInferVkBuffer.Create(vk, BR * BB * 4, true);
      vk.Upload(xs[0], 0, pointer(x0), BR * BIN * 4);
      vk.Upload(xs[1], 0, pointer(x1), BR * BIN * 4);
      conv := gpu.CmHalfConversions;
      gpu.CmSplitGroups := 0;
      vk.BatchBegin;
      try
        gpu.RecordLinear(xs[0], BR, BIN, InferWeight(pointer(qa), idtQ8_0), BA,
          yab[0], false);
        gpu.RecordLinear(xs[0], BR, BIN, InferWeight(pointer(qb), idtQ8_0), BB,
          ybb[0], false);
        CheckUtf8(gpu.CmHalfConversions = conv + 1, 'A and B share x0 (%)',
          [gpu.CmHalfConversions - conv]);
        gpu.RecordLinear(xs[1], BR, BIN, InferWeight(pointer(qa), idtQ8_0), BA,
          yab[1], false);
        gpu.RecordLinear(xs[0], BR, BIN, InferWeight(pointer(qb), idtQ8_0), BB,
          ybb[1]);
        CheckUtf8(gpu.CmHalfConversions = conv + 3, 'x1, then x0 again (%)',
          [gpu.CmHalfConversions - conv]);
        vk.BatchCopy(xs[1], 0, xs[0], 0, BR * BIN * 4);
        gpu.RecordLinear(xs[0], BR, BIN, InferWeight(pointer(qb), idtQ8_0), BB,
          ybb[2]);
        CheckUtf8(gpu.CmHalfConversions = conv + 4, 'x0 after a copy (%)',
          [gpu.CmHalfConversions - conv]);
      except
        vk.BatchAbort;
        raise;
      end;
      vk.BatchSubmit;
      gpu.CmSplitGroups := groups;
      for j := 0 to 1 do
      begin
        SetLength(ya[j], BR * BA);
        vk.Download(yab[j], 0, pointer(ya[j]), BR * BA * 4);
      end;
      for j := 0 to 2 do
      begin
        SetLength(yb[j], BR * BB);
        vk.Download(ybb[j], 0, pointer(yb[j]), BR * BB * 4);
      end;
      conv := gpu.CmHalfConversions;
      splits := gpu.CmSplitLinears;
      vk.BatchBegin;
      try
        gpu.RecordLinear(xs[1], BR, BIN, InferWeight(pointer(qb), idtQ8_0), BB,
          ybb[0], false);
        gpu.RecordLinear(xs[1], BR, BIN, InferWeight(pointer(qb), idtQ8_0), BB,
          cb, false);
      except
        vk.BatchAbort;
        raise;
      end;
      vk.BatchSubmit;
      CheckUtf8((gpu.CmHalfConversions = conv + 1) and
        (gpu.CmSplitLinears = splits + 2), 'split-K: % conversions, % split',
        [gpu.CmHalfConversions - conv, gpu.CmSplitLinears - splits]);
      SetLength(ys[0], BR * BB);
      SetLength(ys[1], BR * BB);
      vk.Download(ybb[0], 0, pointer(ys[0]), BR * BB * 4);
      vk.Download(cb, 0, pointer(ys[1]), BR * BB * 4);
    finally
      gpu.CmSplitGroups := groups;
      cb.Free;
      for j := 0 to 2 do
        ybb[j].Free;
      for j := 0 to 1 do
      begin
        yab[j].Free;
        xs[j].Free;
      end;
      gpu.GpuUnLock;
    end;
    e := RelError(pointer(ya[0]), pointer(ra0), BR * BA);
    CheckUtf8(e <= 2e-3, 'A on x0: relative error %', [e]);
    e := RelError(pointer(ya[1]), pointer(ra1), BR * BA);
    CheckUtf8(e <= 2e-3, 'A on x1: relative error %', [e]);
    e := RelError(pointer(yb[0]), pointer(rb0), BR * BB);
    CheckUtf8(e <= 2e-3, 'B on x0: relative error %', [e]);
    CheckUtf8(CompareMem(pointer(yb[1]), pointer(yb[0]), BR * BB * 4),
      'B on x0 again: the same sums', []);
    e := RelError(pointer(yb[2]), pointer(rb1), BR * BB);
    CheckUtf8(e <= 2e-3, 'B on x0 after the copy of x1: relative error %', [e]);
    for j := 0 to 1 do
    begin
      e := RelError(pointer(ys[j]), pointer(rb1), BR * BB);
      CheckUtf8(e <= 2e-3, 'split-K, B % on x1: relative error %', [j, e]);
    end;
  finally
    ref.Free;
    gpu.Free;
  end;
end;

procedure TTestInferVulkan.TinyQwen3MatchesCpu;
const
  PROMPT = 300; // more than one chunk of the device forward pass (256)
  /// one chunk against two: in floats, on the matrix units
  TOL1: array[boolean] of double = (1e-5, 2e-3);
var
  dir: TFileName;
  gpu: TInferVulkanBackend;
  ref: TInferCpuBackend;
  model: TQwen3Model;
  vk: TQwen3Vulkan;
  c1: TQwen3Context;
  c2: TQwen3VkContext;
  ids: TIntegerDynArray;
  l1, l2: TSingleDynArray;
  i, k, v: PtrInt;
  seed: cardinal;
  e: double;
  cmp: TInferCompare;
  id: integer;
  out1, out2: TIntegerDynArray;
  c3: TQwen3VkContext;
  l3: TSingleDynArray;
  chunk: PtrInt;
begin
  if not HasDevice then
    exit;
  dir := FindInferRefDir('tiny-qwen3');
  if CheckFailed(dir <> '', 'tiny-qwen3 found') then
    exit;
  SetLength(ids, PROMPT);
  seed := 7;
  for i := 0 to PROMPT - 1 do
  begin
    seed := seed * 1103515245 + 12345;
    ids[i] := 3 + (seed shr 16) mod 93;
  end;
  for k := 0 to 1 do
  begin
    gpu := TInferVulkanBackend.Create;
    ref := TInferCpuBackend.Create;
    model := nil;
    vk := nil;
    c1 := nil;
    c2 := nil;
    try
      if k = 0 then
        model := TQwen3Model.Create(dir, ref)
      else
        model := TQwen3Model.CreateFromGguf(IncludeTrailingPathDelimiter(FindInferRefDir('tiny-qwen3-gguf')) +
          'q8_0.gguf', ref);
      v := model.Config.VocabSize;
      vk := TQwen3Vulkan.Create(model, gpu);
      vk.KvF16 := false; // the float cache: F32 within 1e-4
      c1 := model.NewContext;
      c2 := vk.NewContext;
      // the prompt: every row's logits
      SetLength(l1, PROMPT * v);
      SetLength(l2, PROMPT * v);
      model.Forward(c1, pointer(ids), PROMPT, pointer(l1), true);
      vk.Forward(c2, pointer(ids), PROMPT, pointer(l2), true);
      Check(c2.Length = PROMPT, 'context length');
      // the same prompt in one chunk of 1024 rows (Qwen3VulkanChunkRows; the
      // tests run with 256): every row as in two chunks
      SetLength(l3, PROMPT * v);
      chunk := Qwen3VulkanChunkRows;
      Qwen3VulkanChunkRows := 1024;
      c3 := vk.NewContext;
      try
        vk.Forward(c3, pointer(ids), PROMPT, pointer(l3), true);
      finally
        Qwen3VulkanChunkRows := chunk;
        c3.Free;
      end;
      e := RelError(pointer(l3), pointer(l2), PROMPT * v);
      AddConsole('one chunk of % rows against two: relative error %', [PROMPT, e]);
      // in floats the rows differ by rounding (measured 6.7e-7 from row 14 on:
      // the attention cuts the keys of a row into as many ranges as the rows
      // of its chunk leave room for, SplitGroups); on the matrix units (Q8_0)
      // that may tip the rounding of an activation to half floats, a step of
      // 2^-11: measured 4.8e-4 (LinearMatchesReference: 2e-3)
      CheckUtf8(e <= TOL1[(k = 1) and gpu.UseCoopMat], 'one chunk of % rows as ' +
        'two: relative error %', [PROMPT, e]);
      if k = 0 then
      begin
        e := RelError(pointer(l2), pointer(l1), PROMPT * v);
        CheckUtf8(e <= 1e-4, 'F32 prompt logits: relative error %', [e]);
      end
      else
      begin
        cmp := InferCompare(pointer(l2), pointer(l1), PROMPT * v, 0.05, 0.02);
        CheckUtf8(cmp.Cosine >= 0.999, 'Q8_0 prompt logits: %',
          [InferCompareText(cmp)]);
      end;
      // decoding, one token at a time
      for i := 0 to 4 do
      begin
        id := ids[i];
        model.Forward(c1, @id, 1, pointer(l1));
        vk.Forward(c2, @id, 1, pointer(l2));
        if k = 0 then
        begin
          e := RelError(pointer(l2), pointer(l1), v);
          CheckUtf8(e <= 1e-4, 'F32 decode step %: relative error %', [i, e]);
        end
        else
        begin
          cmp := InferCompare(pointer(l2), pointer(l1), v, 0.05, 0.02);
          CheckUtf8(cmp.Cosine >= 0.999, 'Q8_0 decode step %: %',
            [i, InferCompareText(cmp)]);
        end;
      end;
      // a reused prefix: the cache cut back, then other tokens
      Check(vk.Reuse(c2, pointer(ids), 100) = 99, 'reuse');
      c1.Truncate(99);
      model.Forward(c1, @ids[150], 20, pointer(l1));
      vk.Forward(c2, @ids[150], 20, pointer(l2));
      cmp := InferCompare(pointer(l2), pointer(l1), v, 0.05, 0.02);
      CheckUtf8(cmp.Cosine >= 0.999, 'after reuse: %', [InferCompareText(cmp)]);
      // the backend forgot its weights: the next forward uploads them again
      gpu.ClearWeights;
      id := ids[200];
      model.Forward(c1, @id, 1, pointer(l1));
      vk.Forward(c2, @id, 1, pointer(l2));
      cmp := InferCompare(pointer(l2), pointer(l1), v, 0.05, 0.02);
      CheckUtf8(cmp.Cosine >= 0.999, 'after ClearWeights: %', [InferCompareText(cmp)]);
      // greedy: every returned token is cached, as on the CPU
      c1.Reset;
      c2.Reset;
      out1 := model.Greedy(c1, copy(ids, 0, 10), 6, []);
      out2 := vk.Greedy(c2, copy(ids, 0, 10), 6, []);
      Check((length(out2) = 6) and (c2.Length = 10 + 6), 'greedy cached its tokens');
      Check((length(out1) = 6) and (c1.Length = c2.Length), 'greedy lengths');
      // the size of a new device cache: DECODER_MIN_CACHE, or Reserve where
      // larger - decoding within it never grows the cache
      FreeAndNil(c2);
      c2 := vk.NewContext;
      vk.Forward(c2, pointer(ids), 1, pointer(l2));
      CheckEqual(c2.Capacity, DECODER_MIN_CACHE, 'a new device cache');
      FreeAndNil(c2);
      c2 := vk.NewContext;
      c2.Reserve := 400;
      vk.Forward(c2, pointer(ids), 1, pointer(l2));
      CheckEqual(c2.Capacity, 400, 'a reserved device cache');
      vk.Forward(c2, @ids[1], PROMPT - 1, pointer(l2));
      CheckEqual(c2.Capacity, 400, 'no growth within the reserve');
    finally
      c2.Free;
      c1.Free;
      vk.Free;
      model.Free;
      ref.Free;
      gpu.Free;
    end;
  end;
end;

procedure TTestInferVulkan.AttentionRangesMatchCpu;
begin
  CheckAttentionRanges('tiny-qwen3');
  CheckAttentionRanges('tiny-qwen3-hd256');
end;

procedure TTestInferVulkan.CheckAttentionRanges(const aName: RawUtf8;
  const aSub: TFileName);
const
  PROMPT = 400; // two chunks; a row sees up to 400 keys: 4 tiles
  FIRST = 10;   // a first forward: the cache grows with them in it
  /// the relative error of the logits: a cache of floats, of half floats
  // (measured on an Adreno X1-85: at most 1.1e-3, the rounding of 11 bits)
  TOL: array[boolean] of double = (1e-4, 4e-3);
var
  dir: TFileName;
  gpu: TInferVulkanBackend;
  ref: TInferCpuBackend;
  model: TDecoderModel;
  vk: TQwen3Vulkan;
  c1, c3: TQwen3Context;
  c2: TQwen3VkContext;
  ids: TIntegerDynArray;
  l1, l2, d1, d2, b1, b2: TSingleDynArray;
  i, k, v: PtrInt;
  seed: cardinal;
  e: double;
  id: integer;
  flash, flashCm, f16: boolean;
  runs, cmRuns, cmSplitRuns, cmWant: Int64;
  cmKeys, full: PtrInt;
begin
  if not HasDevice then
    exit;
  dir := FindInferRefDir(aName);
  if CheckFailed(dir <> '', Utf8ToString(aName + ' found')) then
    exit;
  if aSub <> '' then
    dir := IncludeTrailingPathDelimiter(dir + aSub);
  SetLength(ids, PROMPT);
  seed := 11;
  for i := 0 to PROMPT - 1 do
  begin
    seed := seed * 1103515245 + 12345;
    ids[i] := 3 + (seed shr 16) mod 93;
  end;
  gpu := TInferVulkanBackend.Create;
  ref := TInferCpuBackend.Create;
  model := nil;
  vk := nil;
  c1 := nil;
  c2 := nil;
  c3 := nil;
  try
    model := NewDecoderModel(dir, ref);
    v := model.Config.VocabSize;
    vk := TQwen3Vulkan.Create(model, gpu);
    c1 := model.NewContext;
    c1.FullCache := true; // every row kept: Truncate(PROMPT) after decoding
    c2 := vk.NewContext;
    SetLength(l1, PROMPT * v);
    SetLength(l2, PROMPT * v);
    SetLength(d1, v);
    SetLength(d2, v);
    model.Forward(c1, pointer(ids), PROMPT, pointer(l1), true);
    flash := vk.UseFlash;
    flashCm := vk.UseFlashCm;
    cmKeys := vk.FlashCmSplitKeys;
    // where the device has matrix units with subgroups of 32 and work groups
    // of 4 of them (FLASH_CM_NSG; the products of the backend need 8, so this
    // does not depend on UseCoopMat), flashcm.comp is there and on by default
    // for heads up to 128 values without a scale of their own (and the 31,232
    // bytes of shared memory it takes) - checked before the loop below
    // switches it
    if gpu.Vulkan.CoopMat and (gpu.Vulkan.CoopSubgroupSize = 32) and
       (gpu.Vulkan.CoopMaxSubgroups >= 4) and
       (gpu.Vulkan.SubgroupStages and VK_SHADER_STAGE_COMPUTE_BIT <> 0) and
       (gpu.Vulkan.SubgroupOperations and VK_SUBGROUP_FEATURE_BASIC_BIT <> 0) and
       (gpu.Vulkan.MaxSharedMemory >= 31232) and // FLASH_CM_SHARED
       (model.Config.HeadDim <= 128) and (model.Config.AttentionScale = 0) then
      CheckUtf8(vk.HasFlashCm and flashCm, '% flashcm.comp there and on', [aName]);
    // the layers flashcm.comp may take: attention without a sliding window
    full := 0;
    for i := 0 to high(model.Config.Spec) do
      if (model.Config.Spec[i].Mixer = dmAttention) and
         (model.Config.Spec[i].Window = 0) then
        inc(full);
    for f16 := false to true do
    begin
      vk.KvF16 := f16;
      // the prompt through flashcm.comp (a cache of half floats on matrix
      // units) or flash.comp (k 0, 1), attention.comp (k 2, 3), flash.comp
      // alone (k 4, 5: flashcm.comp takes precedence where it runs) - each
      // where the device runs it; a Reset context takes the cache format of
      // KvF16
      for k := 0 to 5 do
      begin
        vk.SplitKeys := k and 1; // 0: one range per row, 1: a range per key
        vk.FlashCmSplitKeys := k and 1;
        vk.UseFlash := vk.HasFlash and ((k < 2) or (k >= 4));
        vk.UseFlashCm := vk.HasFlashCm and (k < 2);
        cmRuns := vk.FlashCmRuns;
        cmSplitRuns := vk.FlashCmSplitRuns;
        c2.Reset;
        if k = 0 then
        begin
          // a new cache (DECODER_MIN_CACHE: c2 is new, or its cache dropped for the
          // other format), grown to the prompt with FIRST in it
          vk.Forward(c2, pointer(ids), FIRST, pointer(l2), true);
          vk.Forward(c2, @ids[FIRST], PROMPT - FIRST, @l2[FIRST * v], true);
        end
        else
          vk.Forward(c2, pointer(ids), PROMPT, pointer(l2), true);
        Check(c2.KvF16 = f16, 'the cache format of KvF16');
        // flashcm.comp took the prompt exactly where it may: a cache of half
        // floats, UseFlashCm (HasFlashCm: heads up to 128 values),
        // heads of a multiple of 16 values, layers without a window - once
        // each in both chunks of up to 256 rows (the 10 rows of k = 0 are
        // fewer than FLASH_ROWS)
        cmWant := 0;
        if f16 and vk.UseFlashCm and (model.Config.HeadDim and 15 = 0) then
          cmWant := 2 * full;
        CheckUtf8(vk.FlashCmRuns - cmRuns = cmWant,
          '% KvF16=% SplitKeys=% flashcm.comp ran % times, not %',
          [aName, f16, k and 1, vk.FlashCmRuns - cmRuns, cmWant]);
        // with more than one key range exactly where it was asked for them
        // (one per key: as many as the budget of work groups allows)
        CheckUtf8(vk.FlashCmSplitRuns - cmSplitRuns = cmWant * (k and 1),
          '% KvF16=% SplitKeys=% flashcm.comp ran % times with ranges',
          [aName, f16, k and 1, vk.FlashCmSplitRuns - cmSplitRuns]);
        e := RelError(pointer(l2), pointer(l1), PROMPT * v);
        CheckUtf8(e <= TOL[f16],
          '% KvF16=% SplitKeys=% UseFlash=% UseFlashCm=% prompt: relative error %',
          [aName, f16, k and 1, vk.UseFlash, vk.UseFlashCm, e]);
      end;
      vk.UseFlash := flash;
      vk.UseFlashCm := flashCm;
      vk.FlashCmSplitKeys := cmKeys;
      // decoding past the prompt, one range and many ranges in turn; steps 2
      // and 3 through attndec.comp where the device runs it
      vk.DecodeKeys := 0;
      for i := 0 to 3 do
      begin
        vk.SplitKeys := i and 1;
        vk.UseDecodeAttention := vk.HasDecodeAttention and (i >= 2);
        id := ids[i];
        runs := vk.DecodeRuns;
        model.Forward(c1, @id, 1, pointer(d1));
        vk.Forward(c2, @id, 1, pointer(d2));
        // attndec.comp ran where it is on - for a GQA group of up to 2 on any
        // device that has it (NVIDIA: the FAST build for those only)
        if not vk.UseDecodeAttention then
          CheckUtf8(vk.DecodeRuns = runs, '% attndec off in decode step %', [aName, i])
        else if model.Config.Heads div model.Config.KvHeads <= 2 then
          CheckUtf8(vk.DecodeRuns > runs, '% attndec ran in decode step %', [aName, i])
        else if fVk.VendorId = $10DE then
          // NVIDIA: the FAST build holds 2 queries, a larger group keeps
          // attention.comp
          CheckUtf8(vk.DecodeRuns = runs, '% % attndec not for a group of % (step %)',
            [aName, aSub, model.Config.Heads div model.Config.KvHeads, i]);
        e := RelError(pointer(d2), pointer(d1), v);
        CheckUtf8(e <= TOL[f16],
          '% KvF16=% SplitKeys=% attndec=% decode step %: relative error %',
          [aName, f16, i and 1, vk.UseDecodeAttention, i, e]);
      end;
      c1.Truncate(PROMPT);
      // back to 3 tokens (behind any window) and 20 others from there: the
      // device cache keeps every row, so it may go back anywhere
      c2.Truncate(3);
      SetLength(b1, 20 * v);
      SetLength(b2, 20 * v);
      vk.Forward(c2, @ids[100], 20, pointer(b2), true);
      FreeAndNil(c3);
      c3 := model.NewContext;
      model.Forward(c3, pointer(ids), 3, nil);
      model.Forward(c3, @ids[100], 20, pointer(b1), true);
      e := RelError(pointer(b2), pointer(b1), 20 * v);
      CheckUtf8(e <= TOL[f16], '% KvF16=% branch at 3: relative error %',
        [aName, f16, e]);
    end;
  finally
    c3.Free;
    c2.Free;
    c1.Free;
    vk.Free;
    model.Free;
    ref.Free;
    gpu.Free;
  end;
end;

procedure TTestInferVulkan.Qwen3GgufMatchesCpu;
const
  FILES: array[0..2] of TFileName = ('qwen3-0.6b-q4_k_m.gguf', 'qwen3-0.6b-q8_0.gguf',
    'qwen3-0.6b-q5_1.gguf');
  // "Wie verlege ich ein Kupferrohr?" - any ids do; these are ordinary words
  PROMPT: array[0..11] of integer = (
    151644, 872, 198, 54, 645, 2739, 273, 10109, 12153, 3105, 63084, 30);
  STEPS = 16;
var
  dir, gguf: TFileName;
  f, i, v, agree: PtrInt;
  gpu: TInferVulkanBackend;
  cpu: TInferCpuFastBackend;
  model: TQwen3Model;
  vk: TQwen3Vulkan;
  c1: TQwen3Context;
  c2: TQwen3VkContext;
  l1, l2: TSingleDynArray;
  cmp: TInferCompare;
  worst, cf: double;
  id: integer;
  seq: TIntegerDynArray;
  units, cmRuns: Int64;
  lf: array[0..3] of TSingleDynArray;
  conv, fills, merged, folds: array[0..3] of Int64;
  mode: integer;
  keys: integer;
  fused, folded: boolean;
  long: TIntegerDynArray;
  chunk: PtrInt;
  splits: Int64;

  procedure HalfScratchRefused(aGpu: TInferVulkanBackend; aModel: TQwen3Model);
  const
    ROWS = 64;
  var
    bx, by, h: TInferVkBuffer;
    hidden, ffn: PtrInt;
    most: Int64;
    raised, batching: boolean;
  begin
    hidden := aModel.Config.Hidden;
    ffn := aModel.FfnWidth(0);
    most := aGpu.MaxLinearBytes;
    bx := nil;
    by := nil;
    batching := false;
    try
      bx := TInferVkBuffer.Create(aGpu.Vulkan, ROWS * hidden * 4, true);
      by := TInferVkBuffer.Create(aGpu.Vulkan, ROWS * ffn * 4, true);
      aGpu.Vulkan.BatchBegin;
      batching := true;
      h := aGpu.HalfInputOf(bx, ROWS, hidden, aModel.Layers[0].Gate.DType);
      if CheckFailed(h <> nil, 'HalfInputOf gives the scratch') then
        exit;
      raised := false;
      try
        aGpu.HalfInputWritten(by, ROWS, hidden);
      except
        on E: EInferVulkan do
          raised := Pos('another or no buffer', E.Message) > 0;
      end;
      Check(raised, 'HalfInputWritten for another buffer than reserved');
      raised := false;
      try
        aGpu.RecordLinear(bx, ROWS, hidden, aModel.Layers[0].Gate, ffn, h);
      except
        on E: EInferVulkan do
          raised := Pos('half input scratch', E.Message) > 0;
      end;
      Check(raised, 'a product into the half input scratch');
      // a matrix in parts (of at most 4 KiB) writes y by row copies from aTemp
      aGpu.MaxLinearBytes := 4096;
      raised := false;
      try
        aGpu.RecordLinear(bx, ROWS, hidden, aModel.Layers[0].Gate, ffn, h, true, by);
      except
        // not another error (the parts are not uploaded: no upload in a batch)
        on E: EInferVulkan do
          raised := Pos('half input scratch', E.Message) > 0;
      end;
      Check(raised, 'a matrix in parts into the half input scratch');
    finally
      aGpu.MaxLinearBytes := most;
      if batching then
        aGpu.Vulkan.BatchAbort;
      by.Free;
      bx.Free;
    end;
  end;

  // Q, K and V of different weight types (Codex review of B31 P2 step 7):
  // every K matrix as the floats of its Q8_0 blocks - on the device, but not
  // on the matrix units - so the three share no split budget
  // (TQwen3Vulkan.SideGroups gives -1) and each splits on its own work groups;
  // one chunk of 1024 rows: Q, K and V (256 + 128 + 128 work groups) fill the
  // budget together, only O and down split (2 per layer); with K as floats V
  // splits too (3) - the budget shared regardless, K counting nothing, V
  // would not (Q and V 384 work groups)
  procedure MixedSideGroups;
  var
    l, b, i, n: PtrInt;
    ly: ^TQwen3Layer;
    keep: array of TInferWeight;
    k32: array of TSingleDynArray;
    q: PInferBlockQ8_0Array;
    d: single;
    ids: TIntegerDynArray;
    ref, mixed: TSingleDynArray;
    s: array[0..1] of Int64;
    rows: PtrInt;
    m: integer;
    cm: TInferCompare;
  begin
    // every K read as Q8_0 blocks below: a file may type its tensors apart
    for l := 0 to model.Config.Layers - 1 do
      if model.Layers[l].K.DType <> idtQ8_0 then
      begin
        AddConsole('SKIP % mixed Q, K and V: K of layer % is not Q8_0',
          [FILES[f], l]);
        exit;
      end;
    SetLength(ids, 1024);
    for i := 0 to high(ids) do
      ids[i] := seq[i mod length(seq)];
    SetLength(ref, v);
    SetLength(mixed, v);
    SetLength(keep, model.Config.Layers);
    SetLength(k32, model.Config.Layers);
    rows := Qwen3VulkanChunkRows;
    Qwen3VulkanChunkRows := 1024;
    try
      for m := 0 to 1 do
      begin
        if m = 1 then
        begin
          for l := 0 to model.Config.Layers - 1 do
          begin
            ly := @model.Layers[l];
            n := model.Config.Spec[l].KvHeads * model.Config.Spec[l].HeadDim *
              model.Config.Hidden;
            SetLength(k32[l], n);
            q := ly^.K.Data;
            // d * qs: a half float times a byte, exact in a single
            for b := 0 to n div 32 - 1 do
            begin
              d := InferHalfToSingle(q^[b].d);
              for i := 0 to 31 do
                k32[l][b * 32 + i] := d * q^[b].qs[i];
            end;
            keep[l] := ly^.K;
            ly^.K.Data := pointer(k32[l]);
            ly^.K.DType := idtF32;
          end;
          gpu.ClearWeights; // up again with the next forward
        end;
        FreeAndNil(c2);
        c2 := vk.NewContext;
        s[m] := gpu.CmSplitLinears;
        if m = 0 then
          vk.Forward(c2, pointer(ids), length(ids), pointer(ref))
        else
          vk.Forward(c2, pointer(ids), length(ids), pointer(mixed));
        s[m] := gpu.CmSplitLinears - s[m];
      end;
    finally
      Qwen3VulkanChunkRows := rows;
      for l := 0 to high(keep) do
        if keep[l].Data <> nil then
        begin
          ly := @model.Layers[l];
          ly^.K := keep[l];
        end;
      gpu.ClearWeights;
    end;
    CheckUtf8(s[0] = 2 * model.Config.Layers, '% 1024 rows: % products in ' +
      'input ranges', [FILES[f], s[0]]);
    CheckUtf8(s[1] = 3 * model.Config.Layers, '% 1024 rows, K as floats: % ' +
      'products in input ranges', [FILES[f], s[1]]);
    cm := InferCompare(pointer(mixed), pointer(ref), v, 0.05, 0.02);
    CheckUtf8((cm.NonFinite = 0) and (cm.Cosine >= 0.99), '% K as floats: %',
      [FILES[f], InferCompareText(cm)]);
  end;

begin
  if not HasDevice then
    exit;
  if fVk.DeviceType = VK_PHYSICAL_DEVICE_TYPE_CPU then
  begin
    AddConsole('SKIP Qwen3-0.6B on the device: % is a CPU implementation',
      [fVk.DeviceName]);
    exit;
  end;
  {$ifdef CPU32}
  AddConsole('SKIP Qwen3-0.6B on the device: a 32-bit process');
  exit;
  {$endif CPU32}
  dir := FindQwen3Folder('model.safetensors');
  for f := 0 to high(FILES) do
  begin
    gguf := '';
    if dir <> '' then
      gguf := ExpandFileName(IncludeTrailingPathDelimiter(dir) + '..' + PathDelim +
        FILES[f]);
    if (gguf = '') or not FileExists(gguf) then
    begin
      CheckUtf8(GetEnvironmentVariable('LAI_REQUIRE_MODEL') <> '1',
        'LAI_REQUIRE_MODEL=1 but no vendor/models/%', [FILES[f]]);
      AddConsole('SKIP Qwen3-0.6B on the device: no vendor/models/%', [FILES[f]]);
      continue;
    end;
    gpu := TInferVulkanBackend.Create;
    cpu := TInferCpuFastBackend.Create;
    model := nil;
    vk := nil;
    c1 := nil;
    c2 := nil;
    try
      model := TQwen3Model.CreateFromGguf(gguf, cpu);
      v := model.Config.VocabSize;
      // Q8_0: the head (165 MB) in parts on every device, the layer matrices
      // (3.3 MB at most) whole
      if f = 1 then
        gpu.MaxLinearBytes := 48 shl 20;
      vk := TQwen3Vulkan.Create(model, gpu);
      // Q4_K_M: the attention of every decoded token through attndec.comp,
      // where the device runs it
      if f = 0 then
      begin
        vk.UseDecodeAttention := vk.HasDecodeAttention;
        vk.DecodeKeys := 0;
      end;
      c1 := model.NewContext;
      c2 := vk.NewContext;
      SetLength(l1, v);
      SetLength(l2, v);
      model.Forward(c1, @PROMPT[0], length(PROMPT), pointer(l1));
      vk.Forward(c2, @PROMPT[0], length(PROMPT), pointer(l2));
      worst := 1;
      agree := 0;
      for i := 0 to STEPS - 1 do
      begin
        cmp := InferCompare(pointer(l2), pointer(l1), v, 0.05, 0.02);
        if cmp.Cosine < worst then
          worst := cmp.Cosine;
        id := InferArgMax(pointer(l1), v);
        if InferArgMax(pointer(l2), v) = id then
          inc(agree);
        // the CPU's token to both: the comparison stays on one path
        model.Forward(c1, @id, 1, pointer(l1));
        vk.Forward(c2, @id, 1, pointer(l2));
      end;
      AddConsole('% on %: lowest logits cosine %, argmax agrees % of %, ' +
        'head in parts of % rows, attndec %', [FILES[f], fVk.DeviceName, worst,
        agree, STEPS, gpu.LinearPart(model.Head.DType, model.Config.Hidden, v),
        vk.UseDecodeAttention]);
      CheckUtf8(worst >= 0.99, '% logits cosine %', [FILES[f], worst]);
      CheckUtf8(agree >= STEPS - 2, '% argmax agrees % of %', [FILES[f], agree, STEPS]);
      if gpu.UseCoopMat then
      begin
        // backlog B31: a prompt of 160 rows - the prompt repeated - through
        // gemm8.comp on the matrix units (12 rows stay below GEMM_ROWS; a
        // whole tile of 128 rows, then a partial one) and its attention
        // through flashcm.comp where the device runs it, the last row against
        // the CPU, and the same without the units (neither)
        SetLength(seq, 160);
        for i := 0 to high(seq) do
          seq[i] := PROMPT[i mod length(PROMPT)];
        FreeAndNil(c1);
        FreeAndNil(c2);
        c1 := model.NewContext;
        model.Forward(c1, pointer(seq), length(seq), pointer(l1));
        c2 := vk.NewContext;
        units := gpu.CoopMatLinears;
        cmRuns := vk.FlashCmRuns;
        vk.Forward(c2, pointer(seq), length(seq), pointer(l2));
        CheckUtf8(gpu.CoopMatLinears > units, '% prompt on the matrix units',
          [FILES[f]]);
        CheckUtf8((vk.FlashCmRuns > cmRuns) = vk.HasFlashCm,
          '% prompt attention through flashcm.comp', [FILES[f]]);
        cmp := InferCompare(pointer(l2), pointer(l1), v, 0.05, 0.02);
        gpu.UseCoopMat := false;
        vk.UseFlashCm := false;
        try
          FreeAndNil(c2);
          c2 := vk.NewContext;
          cmRuns := vk.FlashCmRuns;
          vk.Forward(c2, pointer(seq), length(seq), pointer(l2));
          CheckUtf8(vk.FlashCmRuns = cmRuns, '% prompt without flashcm.comp',
            [FILES[f]]);
        finally
          gpu.UseCoopMat := true;
          vk.UseFlashCm := vk.HasFlashCm;
        end;
        cf := InferCompare(pointer(l2), pointer(l1), v, 0.05, 0.02).Cosine;
        AddConsole('% prompt of 160 on the matrix units: logits cosine % (without %)',
          [FILES[f], cmp.Cosine, cf]);
        CheckUtf8((cmp.NonFinite = 0) and (cmp.Cosine >= 0.99),
          '% on the matrix units: %', [FILES[f], InferCompareText(cmp)]);
        // B31 P2: the norms, SwiGLU and the merge of the key ranges write the
        // inputs of the products in half floats too (FuseHalfInputs) - the
        // same logits bit for bit as with tohalf.comp, every input written so
        // used by the products instead of one conversion (mode 1); mode 2 the
        // same kernels, their half floats unused (UseHalfInputsWritten false):
        // the products convert the float output of those kernels, which must
        // be the same too; key ranges of 64 keys, so that attnmerge.comp makes
        // the input of the O projection; mode 3 as mode 1 with the partial
        // sums of the O and down projections summed by splitsum.comp instead
        // of addnorm.comp (FoldSplitSums false) - the same logits too
        keys := vk.FlashCmSplitKeys;
        fused := vk.FuseHalfInputs;
        folded := vk.FoldSplitSums;
        vk.FlashCmSplitKeys := 64;
        try
          for mode := 0 to 3 do
          begin
            vk.FuseHalfInputs := mode > 0;
            gpu.UseHalfInputsWritten := mode <> 2;
            vk.FoldSplitSums := mode <> 3;
            FreeAndNil(c2);
            c2 := vk.NewContext;
            SetLength(lf[mode], v);
            FillCharFast(pointer(lf[mode])^, v * 4, $ff); // NaN until written
            conv[mode] := gpu.CmHalfConversions;
            fills[mode] := gpu.CmHalfFills;
            merged[mode] := vk.FlashCmSplitRuns;
            folds[mode] := gpu.CmSplitFolds;
            vk.Forward(c2, pointer(seq), length(seq), pointer(lf[mode]));
            conv[mode] := gpu.CmHalfConversions - conv[mode];
            fills[mode] := gpu.CmHalfFills - fills[mode];
            merged[mode] := vk.FlashCmSplitRuns - merged[mode];
            folds[mode] := gpu.CmSplitFolds - folds[mode];
          end;
        finally
          vk.FuseHalfInputs := fused;
          vk.FoldSplitSums := folded;
          gpu.UseHalfInputsWritten := true;
          vk.FlashCmSplitKeys := keys;
        end;
        AddConsole('% prompt of 160: % conversions to half floats, % with the ' +
          'inputs written in half floats (% inputs, % merged layers)',
          [FILES[f], conv[0], conv[1], fills[1], merged[1]]);
        CheckUtf8(CompareMem(pointer(lf[0]), pointer(lf[1]), v * 4),
          '% the same logits with the inputs in half floats', [FILES[f]]);
        CheckUtf8(CompareMem(pointer(lf[0]), pointer(lf[2]), v * 4),
          '% the same logits from the float output of those kernels', [FILES[f]]);
        // the O projection of each layer, the down projection of all but
        // the last, where split over their inputs
        AddConsole('% prompt of 160: % partial sums summed by addnorm.comp',
          [FILES[f], folds[1]]);
        CheckUtf8(CompareMem(pointer(lf[1]), pointer(lf[3]), v * 4),
          '% the same logits with the partial sums summed by splitsum.comp',
          [FILES[f]]);
        // with split-K (none where its scratch could not be made): the O
        // projections of all layers, the down projections of all but the
        // last; FoldSplitSums and FuseHalfInputs are at their defaults here
        if gpu.CmSplitGroups > 0 then
          CheckUtf8(folds[1] = 2 * model.Config.Layers - 1, '% % partial sums ' +
            'folded', [FILES[f], folds[1]]);
        CheckUtf8(folds[3] = 0, '% % partial sums folded without FoldSplitSums',
          [FILES[f], folds[3]]);
        // one chunk of 512 rows (Qwen3-0.6B): Q, K and V (128 + 64 + 64 work
        // groups) fill the split budget side by side (CmSideGroups), so only the O and
        // down projections (64 each) run in input ranges, all but the last
        // down folded - with the budget per product, Q, K and V would split
        // too (5 per layer)
        if gpu.CmSplitGroups > 0 then
        begin
          SetLength(long, 512);
          for i := 0 to high(long) do
            long[i] := seq[i mod length(seq)];
          chunk := Qwen3VulkanChunkRows;
          Qwen3VulkanChunkRows := 512;
          try
            FreeAndNil(c2);
            c2 := vk.NewContext;
            splits := gpu.CmSplitLinears;
            folds[0] := gpu.CmSplitFolds;
            vk.Forward(c2, pointer(long), length(long), pointer(lf[0]));
            splits := gpu.CmSplitLinears - splits;
            folds[0] := gpu.CmSplitFolds - folds[0];
          finally
            Qwen3VulkanChunkRows := chunk;
          end;
          CheckUtf8((splits = 2 * model.Config.Layers) and
            (folds[0] = 2 * model.Config.Layers - 1), '% 512 rows: % products ' +
            'in input ranges, % folded', [FILES[f], splits, folds[0]]);
        end;
        if not gpu.UseCmHalf then
          // no device memory for the scratch: the products convert their
          // tiles, nothing to count
          AddConsole('% no half floats once per input: no scratch', [FILES[f]])
        else
        begin
          CheckUtf8((fills[0] = 0) and (fills[2] = 0) and (fills[1] > 0) and
            (conv[1] + fills[1] = conv[0]) and (conv[2] = conv[0]),
            '% conversions % -> % (% unused), inputs written % (% unused)',
            [FILES[f], conv[0], conv[1], conv[2], fills[1], fills[2]]);
          // flashcm.comp in ranges: the O projection's input from
          // attnmerge.comp (every layer, as its input is in half floats then
          // too)
          if vk.HasFlashCm then
            CheckUtf8((merged[1] = merged[0]) and (merged[1] > 0) and
              (conv[1] = 1), '% merged % layers, % conversions left (the ' +
              'first norm)', [FILES[f], merged[1], conv[1]]);
          // the scratch only as the half floats of the x it was reserved for
          // (Codex review): a registration for another buffer and a product
          // writing the scratch raise
          HalfScratchRefused(gpu, model);
        end;
        // last: it changes the weights of the model
        if (gpu.CmSplitGroups > 0) and (model.Layers[0].K.DType = idtQ8_0) then
          MixedSideGroups; // which checks the K of every layer
      end;
    finally
      c2.Free;
      c1.Free;
      vk.Free;
      model.Free;
      cpu.Free;
      gpu.Free;
    end;
  end;
end;

procedure TTestInferVulkan.NativeClientOnDevice;
var
  dir, gguf: TFileName;
  gpu: TInferVulkanBackend;
  client: TNativeLlmClient;
  llm: ILlmClient;
  msgs: TLlmMessageDynArray;
  first, req: TLlmChatRequest;
  r1, r2, r3: TLlmChatResponse;
  hits, calls: Int64;
  ctx: TQwen3Context;
begin
  if not HasDevice then
    exit;
  if fVk.DeviceType = VK_PHYSICAL_DEVICE_TYPE_CPU then
  begin
    AddConsole('SKIP the native client on the device: % is a CPU implementation',
      [fVk.DeviceName]);
    exit;
  end;
  {$ifdef CPU32}
  AddConsole('SKIP the native client on the device: a 32-bit process');
  exit;
  {$endif CPU32}
  dir := FindQwen3Folder('model.safetensors');
  gguf := '';
  if dir <> '' then
    gguf := ExpandFileName(IncludeTrailingPathDelimiter(dir) + '..' + PathDelim +
      'qwen3-0.6b-q8_0.gguf');
  if (gguf = '') or not FileExists(gguf) then
  begin
    Check(GetEnvironmentVariable('LAI_REQUIRE_MODEL') <> '1',
      'LAI_REQUIRE_MODEL=1 but no vendor/models/qwen3-0.6b-q8_0.gguf');
    AddConsole('SKIP the native client on the device: no vendor/models/' +
      'qwen3-0.6b-q8_0.gguf');
    exit;
  end;
  gpu := TInferVulkanBackend.Create;
  try
    client := TNativeLlmClient.CreateFromGguf(gguf, '', gpu);
    llm := client; // the interface frees the client, and with it its Device
    client.EnableThinking := false;
    client.MaxTokens := 24;
    SetLength(msgs, 1);
    msgs[0] := LlmMessage(lrUser, 'Name three colors.');
    first := LlmChatRequest('', msgs);
    // on the backend (the model's own forward pass: TInferVulkanBackend.Linear
    // per matrix), then on the device (one batch per chunk, no Linear call)
    calls := gpu.GpuLinears;
    r1 := llm.ChatComplete(first);
    Check(gpu.GpuLinears > calls, 'the backend computed the first answer');
    client.Device := TQwen3Vulkan.Create(client.Model, gpu);
    // the float cache: the same words as the backend over a whole answer (the
    // half floats of KvF16 may flip a close greedy choice; Qwen3GgufMatchesCpu
    // checks them)
    TQwen3Vulkan(client.Device).KvF16 := false;
    Check(client.Model.Device = client.Device, 'the model computes on the device');
    ctx := client.Model.NewContext;
    try
      Check((ctx is TQwen3VkContext) and (ctx.Device = client.Device),
        'a new context is on the device');
    finally
      ctx.Free;
    end;
    calls := gpu.GpuLinears;
    r2 := llm.ChatComplete(first);
    Check(gpu.GpuLinears = calls, 'the device computed the answer, not the backend');
    Check(r2.Content <> '', 'an answer on the device');
    CheckUtf8(r2.Content = r1.Content, 'the device "%" as the backend "%"',
      [r2.Content, r1.Content]);
    // the next turn starts with the cached prompt: computed from there
    hits := client.Cache.Hits;
    SetLength(msgs, 3);
    msgs[1] := LlmMessage(lrAssistant, r2.Content);
    msgs[2] := LlmMessage(lrUser, 'One more, please.');
    req := LlmChatRequest('', msgs);
    r3 := llm.ChatComplete(req);
    Check(r3.Content <> '', 'the next turn on the device');
    Check(client.Cache.Hits = hits + 1, 'the next turn reused the device cache');
    AddConsole('native client on %: "%" / "%"', [fVk.DeviceName, r2.Content,
      r3.Content]);
    // back on the backend: the device and its contexts go
    client.Device := nil;
    Check(client.Model.Device = nil, 'no device any more');
    r1 := llm.ChatComplete(first);
    CheckUtf8(r1.Content = r2.Content, 'the backend again: "%"', [r1.Content]);
    llm := nil; // before the backend it computes with
  finally
    llm := nil;
    gpu.Free;
  end;
end;

procedure TTestInferVulkan.TinyMoeMatchesCpu;
const
  PROMPT = 300; // more than one chunk of the device forward pass (256)
  /// the router of the tiny model is sharp (as in TTestInferQwen3): the
  // rounding of a half-float cache comes out of three layers at up to 4.6e-3
  // on CUDA (measured 2026-10-17), where the dense tiny-qwen3 stays within 4e-3
  TOL: array[boolean] of double = (1e-4, 6e-3);
var
  dir: TFileName;
  gpu: TInferVulkanBackend;
  ref: TInferCpuBackend;
  model: TDecoderModel;
  vk: TQwen3Vulkan;
  c1: TQwen3Context;
  c2, c3: TQwen3VkContext;
  ids: TIntegerDynArray;
  l1, l2, l3: TSingleDynArray;
  i, k, v: PtrInt;
  seed: cardinal;
  e: double;
  cmp: TInferCompare;
  id: integer;
begin
  if not HasDevice then
    exit;
  dir := FindInferRefDir('tiny-qwen3moe');
  if CheckFailed(dir <> '', 'tiny-qwen3moe found') then
    exit;
  SetLength(ids, PROMPT);
  seed := 11;
  for i := 0 to PROMPT - 1 do
  begin
    seed := seed * 1103515245 + 12345;
    ids[i] := 3 + (seed shr 16) mod 93;
  end;
  // 0: F32 (each expert a buffer of its own), 1: the Q8_0 GGUF (the experts
  // of a layer one buffer, every expert bound at its offset: 4352 bytes, a
  // multiple of every alignment Vulkan allows), 2: Q8_0 quantized at load
  // (each expert its own buffer), 3: F32 with the cache in half floats
  for k := 0 to 3 do
  begin
    gpu := TInferVulkanBackend.Create;
    ref := TInferCpuBackend.Create;
    model := nil;
    vk := nil;
    c1 := nil;
    c2 := nil;
    c3 := nil;
    try
      case k of
        1:
          model := NewDecoderModelFromGguf(MakePath([dir, 'gguf', 'q8_0.gguf']), ref);
        2:
          model := TQwen3MoeModel.Create(dir, ref, idtQ8_0);
      else
        model := TQwen3MoeModel.Create(dir, ref);
      end;
      Check(model is TQwen3MoeModel, 'a Qwen3-MoE model');
      v := model.Config.VocabSize;
      SetLength(l3, v);
      vk := TQwen3Vulkan.Create(model, gpu);
      vk.KvF16 := k = 3;
      // the Q8_0 GGUF in batches of 40 dispatches at most: a layer's experts
      // then span several batches, as for a model of hundreds of experts
      if k = 1 then
        gpu.Vulkan.BatchMaxSets := 40;
      // the GGUF experts of a layer: one buffer, each bound at its offset;
      // from safetensors or quantized at load: a buffer per expert
      if k = 1 then
        CheckUtf8(vk.ExpertBuffers(0) = 1, 'GGUF experts in % buffers', [vk.ExpertBuffers(0)])
      else
        CheckUtf8(vk.ExpertBuffers(0) = model.Config.Experts,
          'experts (%) in % buffers', [k, vk.ExpertBuffers(0)]);
      Check(vk.ExpertBuffers(1) = 0, 'layer 1 is dense');
      c1 := model.NewContext;
      c2 := vk.NewContext;
      SetLength(l1, PROMPT * v);
      SetLength(l2, PROMPT * v);
      model.Forward(c1, pointer(ids), PROMPT, pointer(l1), true);
      vk.Forward(c2, pointer(ids), PROMPT, pointer(l2), true);
      Check(c2.Length = PROMPT, 'context length');
      if k in [0, 3] then
      begin
        e := RelError(pointer(l2), pointer(l1), PROMPT * v);
        CheckUtf8(e <= TOL[vk.KvF16], 'MoE F32 prompt logits (KvF16 %): relative error %',
          [vk.KvF16, e]);
      end
      else
      begin
        // Q8_0: the CPU also quantizes the activations, the device not (as
        // TinyQwen3MatchesCpu; the router passes the difference on)
        cmp := InferCompare(pointer(l2), pointer(l1), PROMPT * v, 0.5, 0.5);
        CheckUtf8((cmp.NonFinite = 0) and (cmp.Cosine >= 0.998),
          'MoE Q8_0 (%) prompt logits: %', [k, InferCompareText(cmp)]);
      end;
      // the GGUF has the experts of a layer in one buffer: a decode step
      // chooses them on the device, the others on the host
      CheckUtf8(vk.DeviceRoutable = (k = 1), 'case %: routable on the device', [k]);
      if k = 1 then
      begin
        // the same steps with the choice on the host: the weights come from
        // float instead of double, the rest is the same arithmetic
        c3 := vk.NewContext;
        vk.RouteOnDevice := false;
        vk.Forward(c3, pointer(ids), PROMPT, nil);
        vk.CheckRoute := true;
      end;
      // decoding: one token, two experts of it in a layer
      for i := 0 to 4 do
      begin
        id := ids[i];
        vk.SplitKeys := (i and 1) * 64;
        model.Forward(c1, @id, 1, pointer(l1));
        if k = 1 then
        begin
          vk.RouteOnDevice := false;
          vk.Forward(c3, @id, 1, pointer(l3));
          vk.RouteOnDevice := true;
        end;
        vk.Forward(c2, @id, 1, pointer(l2));
        if k = 1 then
        begin
          e := RelError(pointer(l2), pointer(l3), v);
          CheckUtf8(e <= 1e-5, 'MoE decode step %: the choice on the device against ' +
            'the host: relative error %', [i, e]);
        end;
        if k in [0, 3] then
        begin
          e := RelError(pointer(l2), pointer(l1), v);
          CheckUtf8(e <= TOL[vk.KvF16], 'MoE F32 decode step % (KvF16 %): relative error %',
            [i, vk.KvF16, e]);
        end
        else
        begin
          cmp := InferCompare(pointer(l2), pointer(l1), v, 0.05, 0.02);
          CheckUtf8((cmp.NonFinite = 0) and (cmp.Cosine >= 0.999),
            'MoE Q8_0 (%) decode step %: %', [k, i, InferCompareText(cmp)]);
        end;
      end;
      if k = 1 then
      begin
        // CheckRoute: every step of every layer with experts compared
        CheckUtf8((vk.RouteChecks = 5 * 2) and (vk.RouteMismatches = 0) and
          (vk.RouteMaxDiff <= 1e-6), 'the device routed % rows, % otherwise, weights ' +
          'within %', [vk.RouteChecks, vk.RouteMismatches, vk.RouteMaxDiff]);
        vk.CheckRoute := false;
        // without CheckRoute a token is one batch: against the host's choice
        for i := 5 to 9 do
        begin
          id := ids[i];
          model.Forward(c1, @id, 1, pointer(l1));
          vk.RouteOnDevice := false;
          vk.Forward(c3, @id, 1, pointer(l3));
          vk.RouteOnDevice := true;
          vk.Forward(c2, @id, 1, pointer(l2));
          e := RelError(pointer(l2), pointer(l3), v);
          CheckUtf8(e <= 1e-5, 'MoE decode step % in one batch against the host''s ' +
            'choice: relative error %', [i, e]);
        end;
      end;
      // the backend forgot its weights: the experts go up again
      gpu.ClearWeights;
      id := ids[200];
      model.Forward(c1, @id, 1, pointer(l1));
      vk.Forward(c2, @id, 1, pointer(l2));
      cmp := InferCompare(pointer(l2), pointer(l1), v, 0.05, 0.02);
      CheckUtf8((cmp.NonFinite = 0) and (cmp.Cosine >= 0.999), 'MoE after ClearWeights: %',
        [InferCompareText(cmp)]);
    finally
      c3.Free;
      c2.Free;
      c1.Free;
      vk.Free;
      model.Free;
      ref.Free;
      gpu.Free;
    end;
  end;
end;

procedure TTestInferVulkan.Qwen3MoeGgufMatchesCpu;
const
  // "Wie verlege ich ein Kupferrohr?" as for Qwen3-0.6B: the same tokenizer
  PROMPT: array[0..11] of integer = (
    151644, 872, 198, 54, 645, 2739, 273, 10109, 12153, 3105, 63084, 30);
  STEPS = 16;
  /// the largest router gap at which the device may choose other experts
  // than the CPU: a near tie of the 8th and 9th of 128 experts - measured on
  // 2026-10-19 (RTX 5090, CUDA and Vulkan, FPC): 162 of 1344 routes chosen
  // otherwise, at a gap of 0.052 at most (Delphi 13 the same since its CPU
  // computes as FPC, backlog B13); a routing error gives gaps of whole units
  ROUTE_GAP = 0.1;
var
  dir, gguf: TFileName;
  i, v, agree: PtrInt;
  tape: TDecoderRouteTape;
  gpu: TInferVulkanBackend;
  cpu: TInferCpuFastBackend;
  model: TDecoderModel;
  vk: TQwen3Vulkan;
  c1: TQwen3Context;
  c2: TQwen3VkContext;
  l1, l2: TSingleDynArray;
  cmp: TInferCompare;
  worst: double;
  id, alt, ties: integer;
  timer: TPrecisionTimer;
begin
  if not HasDevice then
    exit;
  if fVk.DeviceType = VK_PHYSICAL_DEVICE_TYPE_CPU then
  begin
    AddConsole('SKIP Qwen3-30B-A3B on the device: % is a CPU implementation',
      [fVk.DeviceName]);
    exit;
  end;
  {$ifdef CPU32}
  AddConsole('SKIP Qwen3-30B-A3B on the device: a 32-bit process');
  exit;
  {$endif CPU32}
  // a large model of its own: only where it was put (not LAI_REQUIRE_MODEL)
  dir := FindQwen3Folder('model.safetensors');
  gguf := '';
  if dir <> '' then
    gguf := ExpandFileName(IncludeTrailingPathDelimiter(dir) + '..' + PathDelim +
      'qwen3-30b-a3b-q4_k_m.gguf');
  if (gguf = '') or not FileExists(gguf) then
  begin
    AddConsole('SKIP Qwen3-30B-A3B on the device: no vendor/models/qwen3-30b-a3b-q4_k_m.gguf');
    exit;
  end;
  gpu := TInferVulkanBackend.Create;
  cpu := TInferCpuFastBackend.Create;
  model := nil;
  vk := nil;
  c1 := nil;
  c2 := nil;
  tape := nil;
  try
    model := NewDecoderModelFromGguf(gguf, cpu);
    v := model.Config.VocabSize;
    timer.Start;
    vk := TQwen3Vulkan.Create(model, gpu);
    AddConsole('Qwen3-30B-A3B uploaded in %', [timer.Stop]);
    c1 := model.NewContext;
    c2 := vk.NewContext;
    SetLength(l1, v);
    SetLength(l2, v);
    // the CPU's expert choice handed to the device (TDecoderRouteTape): the
    // logits then differ by arithmetic only; the device's own choice is
    // compared - it may differ at a near tie of the router, never by more
    tape := TDecoderRouteTape.Create;
    model.RouteTape := tape;
    tape.Mode := drmRecord;
    model.Forward(c1, @PROMPT[0], length(PROMPT), pointer(l1));
    tape.Mode := drmReplay;
    vk.Forward(c2, @PROMPT[0], length(PROMPT), pointer(l2));
    worst := 1;
    agree := 0;
    ties := 0;
    for i := 0 to STEPS - 1 do
    begin
      cmp := InferCompare(pointer(l2), pointer(l1), v, 0.05, 0.02);
      if cmp.Cosine < worst then
        worst := cmp.Cosine;
      // InferCompare leaves a NaN or an infinity out of the cosine
      if cmp.NonFinite <> 0 then
        worst := -1;
      id := InferArgMax(pointer(l1), v);
      alt := InferArgMax(pointer(l2), v);
      if alt = id then
        inc(agree)
      else if (l1[id] - l1[alt] < 0.1) and (l2[alt] - l2[id] < 0.5) then
        inc(ties); // a near tie on the CPU, the GPU's lead within its noise
      // the CPU's token to both: the comparison stays on one path
      tape.Mode := drmRecord;
      model.Forward(c1, @id, 1, pointer(l1));
      tape.Mode := drmReplay;
      vk.Forward(c2, @id, 1, pointer(l2));
    end;
    AddConsole('Qwen3-30B-A3B on %: lowest logits cosine %, argmax agrees % of %; ' +
      'the device chose otherwise % of % times, largest router gap %',
      [fVk.DeviceName, worst, agree, STEPS, tape.Differs, tape.Routes, tape.DiffersGap]);
    CheckUtf8(tape.Pending = 0, '% routes not replayed', [tape.Pending]);
    CheckUtf8(worst >= 0.99, 'Qwen3-30B-A3B logits cosine %', [worst]);
    // with the routing given, every step agrees but for a near tie: the GPU's
    // token within 0.1 of the CPU's best on the CPU and its lead on the GPU
    // under 0.5 (the CPU-GPU noise is ~0.2), at most two; the CPU's
    // token feeds both, so a tie decides the rest of the text (2026-11-23:
    // 19.0370 against 19.0325 at step 1 after the vector exponential)
    CheckUtf8((agree + ties = STEPS) and (ties <= 2),
      'Qwen3-30B-A3B argmax agrees % of %, % near ties', [agree, STEPS, ties]);
    // a near tie is rare: 12 pct of the routes - the router logits of the
    // wrong row give 47 pct, at small gaps each
    CheckUtf8(tape.Differs * 4 <= tape.Routes, 'Qwen3-30B-A3B: the device chose ' +
      'otherwise % of % times', [tape.Differs, tape.Routes]);
    CheckUtf8(tape.DiffersGap <= ROUTE_GAP, 'Qwen3-30B-A3B: the device chose ' +
      'otherwise at a router gap of %', [tape.DiffersGap]);
    // without the tape a decode step chooses on the device (D3c): route.comp
    // against TDecoderModel.Route on the same router logits
    model.RouteTape := nil;
    Check(vk.DeviceRoutable, 'Qwen3-30B-A3B routable on the device');
    vk.CheckRoute := true;
    for i := 0 to 7 do
    begin
      id := InferArgMax(pointer(l2), v);
      vk.Forward(c2, @id, 1, pointer(l2));
    end;
    vk.CheckRoute := false;
    AddConsole('Qwen3-30B-A3B routed on the device: % rows, % chosen otherwise ' +
      'than the host, weights within %', [vk.RouteChecks, vk.RouteMismatches,
      vk.RouteMaxDiff]);
    CheckUtf8((vk.RouteChecks = 8 * model.Config.Layers) and (vk.RouteMismatches = 0) and
      (vk.RouteMaxDiff <= 1e-6), 'Qwen3-30B-A3B route shader: % rows, % otherwise, %',
      [vk.RouteChecks, vk.RouteMismatches, vk.RouteMaxDiff]);
  finally
    if model <> nil then
      model.RouteTape := nil;
    tape.Free;
    c2.Free;
    c1.Free;
    vk.Free;
    model.Free;
    cpu.Free;
    gpu.Free;
  end;
end;

procedure TTestInferVulkan.TinyQwen2MatchesCpu;
const
  PROMPT = 300; // more than one chunk of the device forward pass (256)
  /// float cache as for tiny-qwen3; a half-float cache as AttentionRangesMatchCpu
  TOL: array[boolean] of double = (1e-4, 4e-3);
var
  dir: TFileName;
  gpu: TInferVulkanBackend;
  ref: TInferCpuBackend;
  model: TDecoderModel;
  vk: TQwen3Vulkan;
  c1: TQwen3Context;
  c2: TQwen3VkContext;
  ids: TIntegerDynArray;
  l1, l2: TSingleDynArray;
  i, k, v: PtrInt;
  seed: cardinal;
  e: double;
  cmp: TInferCompare;
  id: integer;
begin
  if not HasDevice then
    exit;
  dir := FindInferRefDir('tiny-qwen2');
  if CheckFailed(dir <> '', 'tiny-qwen2 found') then
    exit;
  SetLength(ids, PROMPT);
  seed := 13;
  for i := 0 to PROMPT - 1 do
  begin
    seed := seed * 1103515245 + 12345;
    ids[i] := 3 + (seed shr 16) mod 93;
  end;
  // 0: F32 with a float cache, 1: F32 with a half-float cache, 2: Q8_0 GGUF
  for k := 0 to 2 do
  begin
    gpu := TInferVulkanBackend.Create;
    ref := TInferCpuBackend.Create;
    model := nil;
    vk := nil;
    c1 := nil;
    c2 := nil;
    try
      if k = 2 then
        model := NewDecoderModelFromGguf(MakePath([dir, 'gguf', 'q8_0.gguf']), ref)
      else
        model := NewDecoderModel(dir, ref);
      Check(model is TQwen2Model, 'a Qwen2 model');
      v := model.Config.VocabSize;
      vk := TQwen3Vulkan.Create(model, gpu);
      vk.KvF16 := k = 1;
      c1 := model.NewContext;
      c2 := vk.NewContext;
      SetLength(l1, PROMPT * v);
      SetLength(l2, PROMPT * v);
      model.Forward(c1, pointer(ids), PROMPT, pointer(l1), true);
      vk.Forward(c2, pointer(ids), PROMPT, pointer(l2), true);
      if k < 2 then
      begin
        e := RelError(pointer(l2), pointer(l1), PROMPT * v);
        CheckUtf8(e <= TOL[k = 1], 'Qwen2 F32 prompt logits (KvF16 %): relative error %',
          [k = 1, e]);
      end
      else
      begin
        // Q8_0: the CPU also quantizes the activations, the device not
        cmp := InferCompare(pointer(l2), pointer(l1), PROMPT * v, 0.5, 0.5);
        CheckUtf8((cmp.NonFinite = 0) and (cmp.Cosine >= 0.999),
          'Qwen2 Q8_0 prompt logits: %', [InferCompareText(cmp)]);
      end;
      for i := 0 to 3 do
      begin
        id := ids[i];
        model.Forward(c1, @id, 1, pointer(l1));
        vk.Forward(c2, @id, 1, pointer(l2));
        if k < 2 then
        begin
          e := RelError(pointer(l2), pointer(l1), v);
          CheckUtf8(e <= TOL[k = 1], 'Qwen2 F32 decode step % (KvF16 %): relative ' +
            'error %', [i, k = 1, e]);
        end
        else
        begin
          cmp := InferCompare(pointer(l2), pointer(l1), v, 0.05, 0.02);
          CheckUtf8((cmp.NonFinite = 0) and (cmp.Cosine >= 0.999),
            'Qwen2 Q8_0 decode step %: %', [i, InferCompareText(cmp)]);
        end;
      end;
    finally
      c2.Free;
      c1.Free;
      vk.Free;
      model.Free;
      ref.Free;
      gpu.Free;
    end;
  end;
end;

procedure TTestInferVulkan.LinearIdsMatchesReference;
const
  EXPERTS = 5;
  SLOTS = 4;
  NOUT = 33;
  IDS: array[0..SLOTS - 1] of integer = (3, 0, 4, 3);
  // type, inputs: the K-quant at 256, the others also at 896
  KINDS: array[0..10] of TInferDType = (
    idtF32, idtQ8_0, idtQ5_0, idtQ4_K, idtQ8_0, idtQ5_0, idtF32, idtQ4_0,
    idtQ4_0, idtQ5_1, idtQ5_1);
  INPUTS: array[0..10] of integer = (256, 256, 256, 256, 896, 896, 896, 256,
    896, 256, 896);
var
  gpu: TInferVulkanBackend;
  ref: TInferCpuBackend;
  vk: TInferVulkan;
  c, s, o, nin, xr, sg: PtrInt;
  kind: TInferDType;
  perSlot: boolean;
  x, wf, wd, y1, y2: TSingleDynArray;
  wq: RawByteString;
  data: pointer;
  stride: Int64;
  wb, xb, yb, ib: TInferVkBuffer;
  e: double;
begin
  if not HasDevice then
    exit;
  gpu := TInferVulkanBackend.Create;
  ref := TInferCpuBackend.Create;
  try
    vk := gpu.Vulkan;
    // both builds where the device has subgroups
    for sg := ord(not gpu.SubgroupLinear) to 1 do
    for c := 0 to high(KINDS) do
      for perSlot := false to true do
      begin
        gpu.UseSubgroups := sg = 0;
        kind := KINDS[c];
        nin := INPUTS[c];
        case kind of
          idtF32:
            begin
              Fill(wf, EXPERTS * NOUT * nin, 81 + c, 0.1);
              data := pointer(wf);
            end;
          idtQ8_0:
            begin
              wq := RandomQ8(EXPERTS * NOUT, nin, 82 + c);
              data := pointer(wq);
            end;
          idtQ5_0:
            begin
              wq := RandomQ5(EXPERTS * NOUT, nin, 83 + c);
              data := pointer(wq);
            end;
          idtQ4_0:
            begin
              wq := RandomQ4(EXPERTS * NOUT, nin, 85 + c);
              data := pointer(wq);
            end;
          idtQ5_1:
            begin
              wq := RandomQ51(EXPERTS * NOUT, nin, 86 + c);
              data := pointer(wq);
            end;
        else
          begin
            wq := RandomK(kind, EXPERTS * NOUT, nin, 84 + c);
            data := pointer(wq);
          end;
        end;
        stride := Int64(NOUT) * (nin div INFER_DTYPE_BLOCK[kind]) *
          INFER_DTYPE_SIZE[kind];
        SetLength(wd, EXPERTS * NOUT * nin);
        for o := 0 to EXPERTS * NOUT - 1 do
          InferRowToF32(data, kind, o, nin, @wd[o * nin]);
        Fill(x, SLOTS * nin, 85 + c, 2);
        // the reference: slot s through expert IDS[s], x row s or row 0
        SetLength(y1, SLOTS * NOUT);
        SetLength(y2, SLOTS * NOUT);
        for s := 0 to SLOTS - 1 do
        begin
          xr := 0;
          if perSlot then
            xr := s;
          ref.Linear(@x[xr * nin], 1, nin, InferWeight(@wd[IDS[s] * NOUT * nin],
            idtF32), NOUT, nil, @y1[s * NOUT]);
        end;
        xb := nil;
        yb := nil;
        ib := nil;
        gpu.GpuLock;
        try
          wb := gpu.DeviceWeight(data, kind, stride * EXPERTS);
          CheckUtf8(gpu.GpuLinearIds(kind, nin, wb), '% x % by ids',
            [INFER_DTYPE_NAME[kind], nin]);
          xb := TInferVkBuffer.Create(vk, SLOTS * nin * 4, true);
          yb := TInferVkBuffer.Create(vk, SLOTS * NOUT * 4, true);
          ib := TInferVkBuffer.Create(vk, SLOTS * 4, true);
          vk.Upload(xb, 0, pointer(x), SLOTS * nin * 4);
          vk.Upload(ib, 0, @IDS, SLOTS * 4);
          vk.BatchBegin;
          try
            gpu.RecordLinearIds(xb, nin, kind, wb, stride, NOUT, ib, SLOTS,
              perSlot, yb);
          except
            vk.BatchAbort;
            raise;
          end;
          vk.BatchSubmit;
          vk.Download(yb, 0, pointer(y2), SLOTS * NOUT * 4);
        finally
          ib.Free;
          yb.Free;
          xb.Free;
          gpu.GpuUnLock;
        end;
        e := RelError(pointer(y2), pointer(y1), SLOTS * NOUT);
        CheckUtf8(e <= 1e-5, '% x % by ids (x per slot %, subgroups %): ' +
          'relative error %', [INFER_DTYPE_NAME[kind], nin, perSlot, sg = 0, e]);
      end;
    gpu.UseSubgroups := gpu.SubgroupLinear;
  finally
    ref.Free;
    gpu.Free;
  end;
end;

procedure TTestInferVulkan.Qwen25GgufMatchesCpu;
const
  STEPS = 16;
  /// a step where the two choose another token: the margin between both
  // tokens on either side at most this (in logits of 12 to 18) - Q4_K_M on
  // the Adreno X1-85 chose otherwise in 4 of 16 steps since the vectorised
  // exp of the CPU (B22 2b), margins 0.018 to 0.073 there and 0.041 to 0.222
  // on the device (backlog B25)
  TIE = 0.3;
  /// the steps that must agree: Q8_0 as before, Q4_K_M 12 (4 near ties
  // measured on the Adreno)
  MINAGREE: array[0..1] of PtrInt = (14, 12);
  FILES: array[0..1] of TFileName = (
    'qwen2.5-0.5b-instruct-q8_0.gguf', 'qwen2.5-0.5b-instruct-q4_k_m.gguf');
  KINDS: array[0..1] of RawUtf8 = ('Q8_0', 'Q4_K_M');
var
  gguf: TFileName;
  i, v, agree, ties, g, f: PtrInt;
  gpu: TInferVulkanBackend;
  cpu: TInferCpuFastBackend;
  model: TDecoderModel;
  vk: TQwen3Vulkan;
  c1: TQwen3Context;
  c2: TQwen3VkContext;
  l1, l2: TSingleDynArray;
  cmp: TInferCompare;
  worst: double;
  id: integer;
  prompt: TIntegerDynArray;
  ref: TInferRefSet;
  refdir: TFileName;
  p: PIntegerArray;
  n: PtrInt;
begin
  if not HasDevice then
    exit;
  if fVk.DeviceType = VK_PHYSICAL_DEVICE_TYPE_CPU then
  begin
    AddConsole('SKIP Qwen2.5 on the device: % is a CPU implementation', [fVk.DeviceName]);
    exit;
  end;
  {$ifdef CPU32}
  AddConsole('SKIP Qwen2.5 on the device: a 32-bit process');
  exit;
  {$endif CPU32}
  refdir := FindInferRefDir('qwen25');
  if CheckFailed(refdir <> '', 'qwen25 reference found') then
    exit;
  // the chat_de prompt of the reference (43 tokens through the template)
  ref := TInferRefSet.CreateFromFolder(refdir);
  try
    p := ref.I32('chat_de.ids', n);
    SetLength(prompt, n);
    MoveFast(p^, prompt[0], n * SizeOf(integer));
  finally
    ref.Free;
  end;
  for f := 0 to high(FILES) do
  begin
    // Q4_K_M: Q5_0 for most matrices (hidden 896), Q4_K, Q6_K and Q8_0
    gguf := FindVendorModel(FILES[f]);
    if gguf = '' then
    begin
      CheckUtf8(GetEnvironmentVariable('LAI_REQUIRE_MODEL') <> '1',
        'LAI_REQUIRE_MODEL=1 but no vendor/models/%', [FILES[f]]);
      AddConsole('SKIP Qwen2.5 on the device: no vendor/models/%', [FILES[f]]);
      continue;
    end;
    gpu := TInferVulkanBackend.Create;
    cpu := TInferCpuFastBackend.Create;
    model := nil;
    vk := nil;
    c1 := nil;
    c2 := nil;
    try
      model := NewDecoderModelFromGguf(gguf, cpu);
      Check(model is TQwen2Model, 'a Qwen2 model');
      v := model.Config.VocabSize;
      vk := TQwen3Vulkan.Create(model, gpu);
      c1 := model.NewContext;
      c2 := vk.NewContext;
      SetLength(l1, v);
      SetLength(l2, v);
      model.Forward(c1, pointer(prompt), length(prompt), pointer(l1));
      vk.Forward(c2, pointer(prompt), length(prompt), pointer(l2));
      worst := 1;
      agree := 0;
      ties := 0;
      for i := 0 to STEPS - 1 do
      begin
        cmp := InferCompare(pointer(l2), pointer(l1), v, 0.05, 0.02);
        if cmp.Cosine < worst then
          worst := cmp.Cosine;
        // InferCompare leaves a NaN or an infinity out of the cosine
        if cmp.NonFinite <> 0 then
          worst := -1;
        id := InferArgMax(pointer(l1), v);
        g := InferArgMax(pointer(l2), v);
        if g = id then
          inc(agree)
        else if (l1[id] - l1[g] <= TIE) and (l2[g] - l2[id] <= TIE) then
          inc(ties);
        // the CPU's token to both: the comparison stays on one path
        model.Forward(c1, @id, 1, pointer(l1));
        vk.Forward(c2, @id, 1, pointer(l2));
      end;
      AddConsole('Qwen2.5-0.5B % on %: lowest logits cosine %, argmax agrees % of %, ' +
        '% near ties', [KINDS[f], fVk.DeviceName, worst, agree, STEPS, ties]);
      CheckUtf8(worst >= 0.99, 'Qwen2.5 % logits cosine %', [KINDS[f], worst]);
      // every other choice a near tie, and most of them the same
      CheckUtf8((agree + ties = STEPS) and (agree >= MINAGREE[f]),
        'Qwen2.5 % argmax agrees % of %, % near ties', [KINDS[f], agree, STEPS, ties]);
    finally
      c2.Free;
      c1.Free;
      vk.Free;
      model.Free;
      cpu.Free;
      gpu.Free;
    end;
  end;
end;



procedure TTestInferVulkan.SlidingWindowMatchesCpu;
begin
  CheckAttentionRanges('tiny-qwen3-sliding'); // a window of 5 on layer 1
  CheckAttentionRanges('tiny-smollm3');       // windows of 6 and NoPE layers
  // 16 query heads on one KV head: a flash.comp prefill groups 16 heads, the
  // window layer must fall back to attention.comp's 8 (make_reference_d4b.py)
  CheckAttentionRanges('tiny-qwen3-sliding', 'g16');
  // 8 on 2: a GQA group of 4, which attndec.comp -DFAST does not take (B22 2e)
  CheckAttentionRanges('tiny-qwen3-sliding', 'g4');
end;


procedure TTestInferVulkan.RouteMatchesHost;
const
  // experts, chosen, renormed, scaled per expert (Gemma 4)
  CASES: array[0..4, 0..3] of integer = ((128, 8, 1, 0), (128, 8, 0, 0), (8, 2, 1, 0),
    (64, 4, 1, 0), (128, 8, 1, 1));
  ROWS = 24;
type
  TRoutePush = record
    Experts, K, Norm, HasScale: cardinal;
  end;
var
  pipe: TInferVkPipeline;
  bl, bi, bw, bs: TInferVkBuffer;
  logits, w, ww, sc: TSingleDynArray;
  ids, wids: TIntegerDynArray;
  c, r, j, ne, k, bad: PtrInt;
  seed: cardinal;
  push: TRoutePush;
  worst: double;
begin
  if not HasDevice then
    exit;
  pipe := TInferVkPipeline.Create(fVk, @SPV_ROUTE, length(SPV_ROUTE), 4,
    SizeOf(TRoutePush));
  bl := nil;
  bi := nil;
  bw := nil;
  bs := nil;
  try
    bl := TInferVkBuffer.Create(fVk, 128 * 4, true);
    bi := TInferVkBuffer.Create(fVk, 64 * 4, true);
    bw := TInferVkBuffer.Create(fVk, 64 * 4, true);
    bs := TInferVkBuffer.Create(fVk, 128 * 4, true);
    SetLength(sc, 128);
    for j := 0 to 127 do
      sc[j] := 0.5 + (j mod 7) * 0.25;
    fVk.Upload(bs, 0, pointer(sc), 128 * 4);
    SetLength(logits, 128);
    SetLength(ids, 64);
    SetLength(w, 64);
    SetLength(wids, 64);
    SetLength(ww, 64);
    seed := 7;
    for c := 0 to high(CASES) do
    begin
      ne := CASES[c, 0];
      k := CASES[c, 1];
      bad := 0;
      worst := 0;
      for r := 0 to ROWS - 1 do
      begin
        for j := 0 to ne - 1 do
        begin
          seed := seed * 1103515245 + 12345;
          logits[j] := ((seed shr 9) and 4095) / 256 - 8;
        end;
        case r mod 4 of
          1: // the k-th and the (k+1)-th equal: the lower id wins
            for j := 0 to ne - 1 do
              logits[j] := (j mod 5) * 0.5;
          2: // every logit the same
            for j := 0 to ne - 1 do
              logits[j] := 1.25;
          3: // large and very negative values
            begin
              logits[0] := 80;
              logits[ne - 1] := -80;
            end;
        end;
        RouteRef(pointer(logits), ne, k, CASES[c, 2] <> 0, pointer(ids), pointer(w));
        // the scale of each chosen expert after the renorm (TDecoderModel.Route)
        if CASES[c, 3] <> 0 then
          for j := 0 to k - 1 do
            w[j] := w[j] * sc[ids[j]];
        fVk.Upload(bl, 0, pointer(logits), ne * 4);
        push.Experts := ne;
        push.K := k;
        push.Norm := CASES[c, 2];
        push.HasScale := CASES[c, 3];
        fVk.Run(pipe, [bl, bi, bw, bs], @push, 1);
        fVk.Download(bi, 0, pointer(wids), k * 4);
        fVk.Download(bw, 0, pointer(ww), k * 4);
        for j := 0 to k - 1 do
        begin
          if wids[j] <> ids[j] then
            inc(bad);
          // a NaN would pass a plain maximum: counted as a failure
          if not (Abs(ww[j] - w[j]) <= 1) then
            worst := 1e30
          else if Abs(ww[j] - w[j]) > worst then
            worst := Abs(ww[j] - w[j]);
        end;
      end;
      // the same experts; the weights in float on the device, in double here
      CheckUtf8((bad = 0) and (worst <= 1e-6), 'route % of % (renormed %, scaled %): ' +
        '% ids otherwise, weights within %', [k, ne, CASES[c, 2], CASES[c, 3], bad,
        worst]);
    end;
  finally
    bs.Free;
    bw.Free;
    bi.Free;
    bl.Free;
    pipe.Free;
  end;
end;


procedure TTestInferVulkan.EmbeddingRowsOnDevice;
var
  dir: TFileName;
  ref: TInferRefSet;
  gpu: TInferVulkanBackend;
  cpu: TInferCpuBackend;
  model: TQwen3Model;
  dev: TQwen3Vulkan;
  c1, c2: TQwen3Context;
  ids: PIntegerArray;
  n, h, vocab, cut1, cut2, i: PtrInt;
  rows, all, mine: TSingleDynArray;
  long: TIntegerDynArray;
  seed: cardinal;
begin
  if not HasDevice then
    exit;
  dir := FindInferRefDir('tiny-qwen3');
  if CheckFailed(dir <> '', 'tiny-qwen3 found') then
    exit;
  ref := TInferRefSet.CreateFromFolder(dir);
  gpu := TInferVulkanBackend.Create;
  cpu := TInferCpuBackend.Create;
  model := nil;
  dev := nil;
  c1 := nil;
  c2 := nil;
  try
    model := TQwen3Model.Create(dir, cpu);
    dev := TQwen3Vulkan.Create(model, gpu);
    ids := ref.I32('case2.ids', n);
    h := model.Config.Hidden;
    vocab := model.Config.VocabSize;
    SetLength(all, n * vocab);
    SetLength(mine, n * vocab);
    SetLength(rows, n * h);
    model.Embed(ids, n, pointer(rows));
    c1 := dev.NewContext;
    c2 := dev.NewContext;
    // on one device the rows of Embed give the bits of their ids - also
    // through TDecoderModel.ForwardEmbeds, which hands the context over
    dev.Forward(c1, ids, n, pointer(all), true);
    model.ForwardEmbeds(c2, pointer(rows), n, pointer(mine), true);
    Check(CompareMem(pointer(all), pointer(mine), n * vocab * SizeOf(single)),
      'rows on the device give the bits of their ids');
    Check((c2.Length = n) and (c2.Id[0] = -1), 'no id where a row was fed');
    // the same chunks with ids, and with rows in the middle
    cut1 := 3;
    cut2 := n - 4;
    c1.Reset;
    c2.Reset;
    dev.Forward(c1, ids, cut1, @all[0], true);
    dev.Forward(c1, @ids^[cut1], cut2 - cut1, @all[cut1 * vocab], true);
    dev.Forward(c1, @ids^[cut2], n - cut2, @all[cut2 * vocab], true);
    dev.Forward(c2, ids, cut1, @mine[0], true);
    dev.ForwardEmbeds(c2, @rows[cut1 * h], cut2 - cut1, @mine[cut1 * vocab], true);
    dev.Forward(c2, @ids^[cut2], n - cut2, @mine[cut2 * vocab], true);
    Check(CompareMem(pointer(all), pointer(mine), n * vocab * SizeOf(single)),
      'ids and rows mixed over chunks');
    CheckEqual(dev.Reuse(c2, ids, n), cut1, 'Reuse stops at the first row');
    // 300 rows in one call: two chunks of the device, the rows of the second
    // taken from the right offset
    SetLength(long, 300);
    seed := 11;
    for i := 0 to high(long) do
    begin
      seed := seed * 1103515245 + 12345;
      long[i] := 3 + (seed shr 16) mod 93;
    end;
    n := length(long);
    SetLength(all, n * vocab);
    SetLength(mine, n * vocab);
    SetLength(rows, n * h);
    model.Embed(pointer(long), n, pointer(rows));
    c1.Reset;
    c2.Reset;
    dev.Forward(c1, pointer(long), n, pointer(all), true);
    dev.ForwardEmbeds(c2, pointer(rows), n, pointer(mine), true);
    Check(CompareMem(pointer(all), pointer(mine), n * vocab * SizeOf(single)),
      '300 rows over two chunks');
  finally
    c2.Free;
    c1.Free;
    dev.Free;
    model.Free;
    cpu.Free;
    gpu.Free;
    ref.Free;
  end;
end;

procedure TTestInferVulkan.NormedRowOnDevice;
var
  dir, sdir: TFileName;
  ref: TInferRefSet;
  gpu: TInferVulkanBackend;
  cpu: TInferCpuBackend;
  model, headless: TQwen3Model;
  dev, devh: TQwen3Vulkan;
  c, ch, cc: TQwen3Context;
  ids: PIntegerArray;
  n, h, vocab, i, step: PtrInt;
  rows, last, all, normed, normed2, want: TSingleDynArray;
  long: TIntegerDynArray;
  seed: cardinal;
  cmp: TInferCompare;
  why: RawUtf8;
begin
  if not HasDevice then
    exit;
  dir := FindInferRefDir('tiny-qwen3');
  if CheckFailed(dir <> '', 'tiny-qwen3 found') then
    exit;
  sdir := dir + 'stack' + PathDelim;
  ref := TInferRefSet.CreateFromFolder(dir);
  gpu := TInferVulkanBackend.Create;
  cpu := TInferCpuBackend.Create;
  model := nil;
  headless := nil;
  dev := nil;
  devh := nil;
  c := nil;
  ch := nil;
  cc := nil;
  try
    model := TQwen3Model.Create(dir, cpu);
    headless := TQwen3Model.CreateStack(sdir, cpu, 'outer_config', 'outer.model.',
      '', '');
    dev := TQwen3Vulkan.Create(model, gpu);
    devh := TQwen3Vulkan.Create(headless, gpu);
    dev.KvF16 := false; // against the CPU: the cache in floats
    devh.KvF16 := false;
    ids := ref.I32('case2.ids', n);
    h := model.Config.Hidden;
    vocab := model.Config.VocabSize;
    SetLength(rows, n * h);
    SetLength(last, vocab);
    SetLength(all, n * vocab);
    SetLength(normed, h);
    SetLength(normed2, h);
    SetLength(want, h);
    model.Embed(ids, n, pointer(rows));
    // the CPU: the normed last row
    cc := model.NewContext;
    model.ForwardEmbeds(cc, pointer(rows), n, nil, false, nil, pointer(want));
    // with the logits of the last row: that row normed alone
    c := dev.NewContext;
    dev.ForwardEmbeds(c, pointer(rows), n, pointer(last), false, pointer(normed));
    cmp := InferCompare(pointer(normed), pointer(want), h, 1e-3, 1e-3);
    CheckUtf8(InferCompareOk(cmp), 'with the last logits: %', [InferCompareText(cmp)]);
    // with the logits of every row: all rows normed, the last one read
    c.Reset;
    dev.ForwardEmbeds(c, pointer(rows), n, pointer(all), true, pointer(normed2));
    cmp := InferCompare(pointer(normed2), pointer(want), h, 1e-3, 1e-3);
    CheckUtf8(InferCompareOk(cmp), 'with every row''s logits: %', [InferCompareText(cmp)]);
    cmp := InferCompare(@all[(n - 1) * vocab], pointer(last), vocab, 1e-3, 1e-3);
    CheckUtf8(InferCompareOk(cmp), 'the logits beside it: %', [InferCompareText(cmp)]);
    // without logits: the bits of the first call
    c.Reset;
    FillCharFast(normed2[0], h * SizeOf(single), 0);
    dev.ForwardEmbeds(c, pointer(rows), n, nil, false, pointer(normed2));
    Check(CompareMem(pointer(normed), pointer(normed2), h * SizeOf(single)),
      'without logits');
    // single rows after it (a decode step, twice the same work)
    for step := 0 to 1 do
    begin
      dev.ForwardEmbeds(c, @rows[step * h], 1, nil, false, pointer(normed2));
      model.ForwardEmbeds(cc, @rows[step * h], 1, nil, false, nil, pointer(want));
      cmp := InferCompare(pointer(normed2), pointer(want), h, 1e-3, 1e-3);
      CheckUtf8(InferCompareOk(cmp), 'single step %: %', [step, InferCompareText(cmp)]);
    end;
    // a stack without a head, through TDecoderModel.ForwardEmbeds
    ch := devh.NewContext;
    FillCharFast(normed2[0], h * SizeOf(single), 0);
    headless.ForwardEmbeds(ch, pointer(rows), n, nil, false, nil, pointer(normed2));
    Check(CompareMem(pointer(normed), pointer(normed2), h * SizeOf(single)),
      'a stack without a head');
    why := '';
    try
      devh.ForwardEmbeds(ch, pointer(rows), 1, pointer(last));
    except
      on E: EInferError do
        why := StringToUtf8(E.Message);
    end;
    CheckUtf8(PosEx('no head', why) > 0, 'logits refused: %', [why]);
    CheckEqual(ch.Length, n, 'the cache unchanged by the refused call');
    // 300 rows over two chunks: the last row of the second
    SetLength(long, 300);
    seed := 13;
    for i := 0 to high(long) do
    begin
      seed := seed * 1103515245 + 12345;
      long[i] := 3 + (seed shr 16) mod 93;
    end;
    n := length(long);
    SetLength(rows, n * h);
    model.Embed(pointer(long), n, pointer(rows));
    c.Reset;
    cc.Reset;
    dev.ForwardEmbeds(c, pointer(rows), n, nil, false, pointer(normed));
    model.ForwardEmbeds(cc, pointer(rows), n, nil, false, nil, pointer(want));
    cmp := InferCompare(pointer(normed), pointer(want), h, 1e-3, 1e-3);
    CheckUtf8(InferCompareOk(cmp), '300 rows over two chunks: %', [InferCompareText(cmp)]);
  finally
    cc.Free;
    ch.Free;
    c.Free;
    devh.Free;
    dev.Free;
    headless.Free;
    model.Free;
    cpu.Free;
    gpu.Free;
    ref.Free;
  end;
end;

procedure TTestInferVulkan.StackHeadsOnDevice;
var
  dir, sdir: TFileName;
  ref: TInferRefSet;
  gpu: TInferVulkanBackend;
  cpu: TInferCpuBackend;
  plain, two: TQwen3Model;
  dev: TQwen3Vulkan;
  c, cc: TQwen3Context;
  ids: PIntegerArray;
  n, h, vocab, i: PtrInt;
  rows, want, neg, l0, l1, all0, all1: TSingleDynArray;
  cmp: TInferCompare;
  why: RawUtf8;
begin
  if not HasDevice then
    exit;
  dir := FindInferRefDir('tiny-qwen3');
  if CheckFailed(dir <> '', 'tiny-qwen3 found') then
    exit;
  sdir := dir + 'stack' + PathDelim;
  ref := TInferRefSet.CreateFromFolder(dir);
  gpu := TInferVulkanBackend.Create;
  cpu := TInferCpuBackend.Create;
  plain := nil;
  two := nil;
  dev := nil;
  c := nil;
  cc := nil;
  try
    plain := TQwen3Model.Create(dir, cpu);
    two := NewStackTwoHeads(sdir, cpu);
    dev := TQwen3Vulkan.Create(two, gpu);
    dev.KvF16 := false; // against the CPU: the cache in floats
    ids := ref.I32('case2.ids', n);
    h := plain.Config.Hidden;
    vocab := plain.Config.VocabSize;
    SetLength(rows, n * h);
    SetLength(want, n * vocab);
    SetLength(neg, vocab);
    SetLength(l0, vocab);
    SetLength(l1, vocab);
    SetLength(all0, n * vocab);
    SetLength(all1, n * vocab);
    plain.Embed(ids, n, pointer(rows));
    cc := plain.NewContext;
    plain.Forward(cc, ids, n, pointer(want), true);
    FreeAndNil(cc);
    for i := 0 to vocab - 1 do
      neg[i] := -want[(n - 1) * vocab + i];
    // per call on one context: the rows but the last through head 0, the
    // last one through head 1
    c := dev.NewContext;
    dev.ForwardEmbeds(c, pointer(rows), n - 1, pointer(l0), false, nil, 0);
    cmp := InferCompare(pointer(l0), @want[(n - 2) * vocab], vocab, 1e-3, 1e-3);
    CheckUtf8(InferCompareOk(cmp), 'head 0 on the device: %', [InferCompareText(cmp)]);
    dev.ForwardEmbeds(c, @rows[(n - 1) * h], 1, pointer(l1), false, nil, 1);
    cmp := InferCompare(pointer(l1), pointer(neg), vocab, 1e-3, 1e-3);
    CheckUtf8(InferCompareOk(cmp), 'head 1 after head 0 on the device: %',
      [InferCompareText(cmp)]);
    // every row of a pass through each head: one the negation of the other
    c.Reset;
    dev.ForwardEmbeds(c, pointer(rows), n, pointer(all0), true, nil, 0);
    c.Reset;
    dev.ForwardEmbeds(c, pointer(rows), n, pointer(all1), true, nil, 1);
    CheckEqual(NegatedMisses(pointer(all0), pointer(all1), n * vocab), 0,
      'head 1 negates head 0 on the device');
    // through TDecoderModel.ForwardEmbeds (a context of the device)
    c.Reset;
    two.ForwardEmbeds(c, pointer(rows), n, pointer(l0), false, nil, nil, 0);
    c.Reset;
    two.ForwardEmbeds(c, pointer(rows), n, pointer(l1), false, nil, nil, 1);
    CheckEqual(NegatedMisses(pointer(l0), pointer(l1), vocab), 0,
      'aHead through the model');
    cmp := InferCompare(pointer(l1), pointer(neg), vocab, 1e-3, 1e-3);
    CheckUtf8(InferCompareOk(cmp), 'head 1 through the model: %', [InferCompareText(cmp)]);
    // an unknown head: refused before the cache changes
    why := '';
    try
      dev.ForwardEmbeds(c, pointer(rows), 1, pointer(l0), false, nil, 2);
    except
      on E: EInferError do
        why := StringToUtf8(E.Message);
    end;
    CheckUtf8(PosEx('no head 2', why) > 0, 'head 2 refused: %', [why]);
    CheckEqual(c.Length, n, 'the cache unchanged by the refused call');
  finally
    cc.Free;
    c.Free;
    dev.Free;
    two.Free;
    plain.Free;
    cpu.Free;
    gpu.Free;
    ref.Free;
  end;
end;

procedure TTestInferVulkan.Qwen3TtsOnDevice;
var
  dir, refdir: TFileName;
  ref: TInferRefSet;
  gpu: TInferVulkanBackend;
  cpu: TInferCpuFastBackend;
  model: TQwen3Model;
  dev: TQwen3Vulkan;
  ctx: TQwen3Context;
  logits, normed, head: TSingleDynArray;
  x: PSingleArray;
  n, m, h, vocab, g, l: PtrInt;
  cmp: TInferCompare;
  st: TSafeTensorsFile;
  t: PInferTensor;
  codes: PIntegerArray;
  model2: TQwen3Model;
  dev2: TQwen3Vulkan;
  ctx2: TQwen3Context;
  cpuHeads: TSingleDynArray;
  timer: TPrecisionTimer;
  usDev, usCpu: Int64;
  f: PtrInt;
begin
  if not HasDevice then
    exit;
  if fVk.DeviceType = VK_PHYSICAL_DEVICE_TYPE_CPU then
  begin
    AddConsole('SKIP Qwen3-TTS on the device: % is a CPU implementation', [fVk.DeviceName]);
    exit;
  end;
  {$ifdef CPU32}
  AddConsole('SKIP Qwen3-TTS on the device: a 32-bit process');
  exit;
  {$endif CPU32}
  dir := TtsFolder;
  if dir = '' then
  begin
    CheckUtf8(GetEnvironmentVariable('LAI_REQUIRE_MODEL') <> '1',
      'LAI_REQUIRE_MODEL=1 but no vendor/models/%', [TTS_MODEL]);
    AddConsole('SKIP Qwen3-TTS on the device: no vendor/models/%', [TTS_MODEL]);
    exit;
  end;
  refdir := FindInferRefDir('qwen3-tts-lm');
  if CheckFailed(refdir <> '', 'qwen3-tts-lm found') then
    exit;
  ref := TInferRefSet.CreateFromFolder(refdir);
  gpu := TInferVulkanBackend.Create;
  cpu := TInferCpuFastBackend.Create;
  model := nil;
  dev := nil;
  ctx := nil;
  st := nil;
  model2 := nil;
  dev2 := nil;
  ctx2 := nil;
  try
    // the talker: the last logits of its 22 rows
    model := NewTtsTalker(dir, cpu);
    dev := TQwen3Vulkan.Create(model, gpu);
    dev.KvF16 := false; // against float32: the cache in floats too
    h := model.Config.Hidden;
    x := ref.F32('talker.embed', m);
    n := m div h;
    SetLength(logits, model.Config.VocabSize);
    SetLength(normed, h);
    ctx := dev.NewContext;
    dev.ForwardEmbeds(ctx, x, n, pointer(logits), false, pointer(normed));
    FreeAndNil(ctx);
    // the normed last row: the input of the code predictor
    cmp := InferCompare(pointer(normed), @ref.F32('talker.norm', m)^[(n - 1) * h], h,
      1e-3, 1e-3);
    CheckUtf8(InferCompareOk(cmp), 'talker normed row on %: %', [fVk.DeviceName, InferCompareText(cmp)]);
    cmp := InferCompare(pointer(logits), ref.F32('talker.logits_last', m), m, 1e-3, 1e-3);
    CheckUtf8(InferCompareOk(cmp), 'talker logits on %: %', [fVk.DeviceName,
      InferCompareText(cmp)]);
    AddConsole(FormatString('Qwen3-TTS talker on %: %', [fVk.DeviceName, InferCompareText(cmp)]));
    FreeAndNil(dev);
    FreeAndNil(model);
    // the code predictor: head 0 on row 1 is the logits of code group 0
    model := NewTtsPredictor(dir, cpu);
    dev := TQwen3Vulkan.Create(model, gpu);
    dev.KvF16 := false;
    vocab := model.Config.VocabSize;
    x := ref.F32('predictor.embed', m);
    n := m div h;
    SetLength(logits, n * vocab);
    ctx := dev.NewContext;
    dev.ForwardEmbeds(ctx, x, n, pointer(logits), true);
    FreeAndNil(ctx);
    cmp := InferCompare(@logits[vocab], ref.F32('predictor.logits', m), vocab, 1e-3, 1e-3);
    CheckUtf8(InferCompareOk(cmp), 'predictor group 0 on %: %', [fVk.DeviceName,
      InferCompareText(cmp)]);
    CheckEqual(InferArgMax(@logits[vocab], vocab), ref.I32('predictor.codes', m)^[1],
      'the code of group 0');
    FreeAndNil(dev);
    FreeAndNil(model);
    // the predictor without a head, as a speech model runs it: two rows, then
    // one per step, head g applied by the caller to the normed row g + 1
    model := TQwen3Model.CreateStack(dir, cpu, 'talker_config.code_predictor_config',
      'talker.code_predictor.model.', '', '');
    dev := TQwen3Vulkan.Create(model, gpu);
    dev.KvF16 := false;
    st := TSafeTensorsFile.Create(dir + 'model.safetensors');
    SetLength(head, vocab * h);
    SetLength(logits, (n - 1) * vocab);
    ctx := dev.NewContext;
    for g := 0 to n - 2 do
    begin
      if g = 0 then
        dev.ForwardEmbeds(ctx, x, 2, nil, false, pointer(normed))
      else
        dev.ForwardEmbeds(ctx, @x^[(g + 1) * h], 1, nil, false, pointer(normed));
      t := st.Tensor(FormatUtf8('talker.code_predictor.lm_head.%.weight', [g]));
      for l := 0 to vocab * h - 1 do // BF16 widened exactly
        PCardinal(@head[l])^ := cardinal(PWordArray(t^.Data)^[l]) shl 16;
      cpu.Linear(pointer(normed), 1, h, InferWeight(pointer(head), idtF32), vocab, nil,
        @logits[g * vocab]);
    end;
    FreeAndNil(ctx);
    cmp := InferCompare(pointer(logits), ref.F32('predictor.logits', m), (n - 1) * vocab,
      1e-3, 1e-3);
    CheckUtf8(InferCompareOk(cmp), 'predictor steps without a head on %: %',
      [fVk.DeviceName, InferCompareText(cmp)]);
    AddConsole(FormatString('Qwen3-TTS predictor steps without a head on %: %',
      [fVk.DeviceName, InferCompareText(cmp)]));
    codes := ref.I32('predictor.codes', m);
    m := 0;
    for g := 0 to n - 2 do
      if InferArgMax(@logits[g * vocab], vocab) = codes^[g + 1] then
        inc(m);
    CheckEqual(m, n - 1, 'the greedy codes of the reference, step by step');
    // B18: the predictor with its 15 heads on the device - head g picked per
    // step (aHead), its product in the pass
    FreeAndNil(dev);
    FreeAndNil(model);
    model := NewTtsPredictorHeads(dir, cpu);
    dev := TQwen3Vulkan.Create(model, gpu);
    dev.KvF16 := false;
    CheckEqual(model.HeadCount, n - 1, 'a head per code group');
    FillCharFast(logits[0], (n - 1) * vocab * SizeOf(single), 0);
    ctx := dev.NewContext;
    for g := 0 to n - 2 do
      if g = 0 then
        dev.ForwardEmbeds(ctx, x, 2, @logits[0], false, nil, 0)
      else
        dev.ForwardEmbeds(ctx, @x^[(g + 1) * h], 1, @logits[g * vocab], false, nil, g);
    cmp := InferCompare(pointer(logits), ref.F32('predictor.logits', m), (n - 1) * vocab,
      1e-3, 1e-3);
    CheckUtf8(InferCompareOk(cmp), 'predictor with its heads on %: %',
      [fVk.DeviceName, InferCompareText(cmp)]);
    AddConsole(FormatString('Qwen3-TTS predictor with its 15 heads on %: %',
      [fVk.DeviceName, InferCompareText(cmp)]));
    m := 0;
    for g := 0 to n - 2 do
      if InferArgMax(@logits[g * vocab], vocab) = codes^[g + 1] then
        inc(m);
    CheckEqual(m, n - 1, 'the greedy codes of the reference, heads on the device');
    // the time of a frame (15 steps): the heads on the device against the
    // heads of the caller on the CPU (the normed row read back, F32 heads)
    model2 := TQwen3Model.CreateStack(dir, cpu, 'talker_config.code_predictor_config',
      'talker.code_predictor.model.', '', '');
    dev2 := TQwen3Vulkan.Create(model2, gpu);
    dev2.KvF16 := false;
    ctx2 := dev2.NewContext;
    SetLength(cpuHeads, (n - 1) * vocab * h);
    for g := 0 to n - 2 do
    begin
      t := st.Tensor(FormatUtf8('talker.code_predictor.lm_head.%.weight', [g]));
      if CheckFailed(t^.DType = idtBF16, 'BF16 heads') then
        exit; // the finally frees everything
      for l := 0 to vocab * h - 1 do
        PCardinal(@cpuHeads[g * vocab * h + l])^ := cardinal(PWordArray(t^.Data)^[l]) shl 16;
    end;
    // frame by frame in turn, the first one of each to warm up
    usDev := 0;
    usCpu := 0;
    for f := 0 to 20 do
    begin
      timer.Start;
      ctx.Reset;
      for g := 0 to n - 2 do
        if g = 0 then
          dev.ForwardEmbeds(ctx, x, 2, @logits[0], false, nil, 0)
        else
          dev.ForwardEmbeds(ctx, @x^[(g + 1) * h], 1, @logits[g * vocab], false, nil, g);
      if f > 0 then
        inc(usDev, timer.StopInMicroSec);
      timer.Start;
      ctx2.Reset;
      for g := 0 to n - 2 do
      begin
        if g = 0 then
          dev2.ForwardEmbeds(ctx2, x, 2, nil, false, pointer(normed))
        else
          dev2.ForwardEmbeds(ctx2, @x^[(g + 1) * h], 1, nil, false, pointer(normed));
        cpu.Linear(pointer(normed), 1, h, InferWeight(@cpuHeads[g * vocab * h], idtF32),
          vocab, nil, @logits[g * vocab]);
      end;
      if f > 0 then
        inc(usCpu, timer.StopInMicroSec);
    end;
    AddConsole(FormatString('Qwen3-TTS predictor frame (15 steps) on %: heads on the ' +
      'device % us, heads on the CPU % us', [fVk.DeviceName, usDev div 20, usCpu div 20]));
  finally
    st.Free;
    ctx2.Free;
    dev2.Free;
    model2.Free;
    ctx.Free;
    dev.Free;
    model.Free;
    cpu.Free;
    gpu.Free;
    ref.Free;
  end;
end;

procedure TTestInferVulkan.ForgetWeightsServesNew;
const
  NIN = 64;
  NOUT = 8;
var
  gpu: TInferVulkanBackend;
  cpu: TInferCpuBackend;
  model: TQwen3Model;
  dev: TQwen3Vulkan;
  ctx: TQwen3Context;
  dir: TFileName;
  x, w, w2, wb, y1, y2, yb, ydev: TSingleDynArray;
  epoch: integer;
  id: integer;
begin
  if not HasDevice then
    exit;
  gpu := TInferVulkanBackend.Create;
  cpu := TInferCpuBackend.Create;
  model := nil;
  dev := nil;
  ctx := nil;
  try
    Fill(x, NIN, 91, 2);
    Fill(w, NOUT * NIN, 92, 0.5);
    Fill(w2, NOUT * NIN, 93, 0.5);
    Fill(wb, NOUT * NIN, 94, 0.5);
    SetLength(yb, NOUT);
    SetLength(y1, NOUT);
    SetLength(y2, NOUT);
    SetLength(ydev, NOUT);
    gpu.Linear(pointer(x), 1, NIN, InferWeight(pointer(w), idtF32), NOUT, nil,
      pointer(ydev));
    // wb cached after w: forgetting w moves it down in the cache
    gpu.Linear(pointer(x), 1, NIN, InferWeight(pointer(wb), idtF32), NOUT, nil,
      pointer(yb));
    // new weights at the same address, of the same type and size: the stale
    // copy (the trap ForgetWeights is for)
    MoveFast(w2[0], w[0], NOUT * NIN * SizeOf(single));
    cpu.Linear(pointer(x), 1, NIN, InferWeight(pointer(w), idtF32), NOUT, nil,
      pointer(y2));
    gpu.Linear(pointer(x), 1, NIN, InferWeight(pointer(w), idtF32), NOUT, nil,
      pointer(y1));
    Check(CompareMem(pointer(y1), pointer(ydev), NOUT * SizeOf(single)),
      'without ForgetWeights the old copy');
    // another range: kept, the epoch stays
    epoch := gpu.WeightEpoch;
    gpu.ForgetWeights(pointer(x), @x[NIN]);
    CheckEqual(gpu.WeightEpoch, epoch, 'nothing forgotten');
    // the range of the weights, a byte of it is enough
    gpu.ForgetWeights(@w[NOUT * NIN - 1], @w[NOUT * NIN]);
    Check(gpu.WeightEpoch <> epoch, 'the epoch moves on');
    gpu.Linear(pointer(x), 1, NIN, InferWeight(pointer(w), idtF32), NOUT, nil,
      pointer(y1));
    CheckUtf8(RelError(pointer(y1), pointer(y2), NOUT) <= 1e-5,
      'the new weights after ForgetWeights: %', [RelError(pointer(y1), pointer(y2), NOUT)]);
    // wb stayed cached: changed in place, still its old copy
    MoveFast(w2[0], wb[0], NOUT * NIN * SizeOf(single));
    gpu.Linear(pointer(x), 1, NIN, InferWeight(pointer(wb), idtF32), NOUT, nil,
      pointer(y1));
    Check(CompareMem(pointer(y1), pointer(yb), NOUT * SizeOf(single)),
      'the other weight kept');
    // a device forgets the weights of its model when freed (the model may
    // compute with another backend)
    dir := FindInferRefDir('tiny-qwen3');
    if CheckFailed(dir <> '', 'tiny-qwen3 found') then
      exit;
    model := TQwen3Model.Create(dir, cpu);
    dev := TQwen3Vulkan.Create(model, gpu);
    ctx := dev.NewContext;
    id := 5;
    dev.Forward(ctx, @id, 1, nil);
    FreeAndNil(ctx);
    epoch := gpu.WeightEpoch;
    FreeAndNil(dev);
    Check(gpu.WeightEpoch <> epoch, 'the device forgot the weights of its model');
    FreeAndNil(model);
    // a model computing with the GPU backend forgets its weights when freed
    model := TQwen3Model.Create(dir, gpu);
    ctx := model.NewContext;
    model.Forward(ctx, @id, 1, nil); // its matrices through gpu.Linear
    FreeAndNil(ctx);
    epoch := gpu.WeightEpoch;
    FreeAndNil(model);
    Check(gpu.WeightEpoch <> epoch, 'the model forgot its weights');
  finally
    ctx.Free;
    dev.Free;
    model.Free;
    cpu.Free;
    gpu.Free;
  end;
end;

procedure TTestInferVulkan.GptOssMatchesCpu;
const
  PROMPT = 300; // more than one chunk of the device forward pass (256)
  /// the relative error of the F32 logits: a cache of floats, of half floats
  // (as TinyMoeMatchesCpu)
  TOL: array[boolean] of double = (1e-4, 6e-3);
var
  dir: TFileName;
  gpu: TInferVulkanBackend;
  ref: TInferCpuBackend;
  model: TDecoderModel;
  dev: TQwen3Vulkan;
  c1: TQwen3Context;
  c2, c3: TQwen3VkContext;
  ids: TIntegerDynArray;
  l1, l2, l3: TSingleDynArray;
  i, k, v: PtrInt;
  seed: cardinal;
  e: double;
  cmp: TInferCompare;
  id: integer;
  routed, quantized: boolean;
begin
  if not HasDevice then
    exit;
  dir := FindInferRefDir('tiny-gpt-oss');
  if CheckFailed(dir <> '', 'tiny-gpt-oss found') then
    exit;
  SetLength(ids, PROMPT);
  seed := 17;
  for i := 0 to PROMPT - 1 do
  begin
    seed := seed * 1103515245 + 12345;
    ids[i] := 3 + (seed shr 16) mod 93;
  end;
  // 0: F32 (each expert a buffer of its own, chosen on the host), 1: the
  // Q8_0 GGUF (MXFP4 experts, those of a layer one buffer: chosen on the
  // device), 2: F32 with the cache in half floats, 3: the narrow model
  // (head_dim 16, 4 experts, 2 per token), 4: the MXFP4 checkpoint (MXFP4
  // experts in one buffer, the other matrices F32), 5: Q8_0 at load (each
  // expert its own buffer) through matvec8.comp, where one row reads the
  // biases of its expert at an offset; 6: the same without subgroups (the
  // shared-memory builds of matvec8.comp and linear8.comp)
  for k := 0 to 6 do
  begin
    gpu := TInferVulkanBackend.Create;
    ref := TInferCpuBackend.Create;
    model := nil;
    dev := nil;
    c1 := nil;
    c2 := nil;
    c3 := nil;
    try
      case k of
        1:
          model := NewDecoderModelFromGguf(MakePath([dir, 'gguf', 'q8_0.gguf']), ref);
        3:
          model := NewDecoderModel(MakePath([dir, 'narrow']), ref);
        4:
          model := NewDecoderModel(MakePath([dir, 'mxfp4']), ref);
        5, 6:
          model := NewDecoderModel(dir, ref, idtQ8_0);
      else
        model := NewDecoderModel(dir, ref);
      end;
      Check(model is TGptOssModel, 'a gpt-oss model');
      Check(model.Extras = [dxSinks, dxOutputBias, dxRouterBias, dxExpertBias,
        dxSwiGluLimit], 'every extra of gpt-oss');
      v := model.Config.VocabSize;
      // MXFP4 experts: the CPU computes them with Q8_0 activations, the
      // device in float - compared by cosine, as Q8_0
      routed := k in [1, 4];
      quantized := k in [1, 4, 5, 6];
      gpu.UseMatvec := k >= 5;
      gpu.UseSubgroups := gpu.SubgroupLinear and (k <> 6);
      dev := TQwen3Vulkan.Create(model, gpu);
      dev.KvF16 := k = 2;
      c1 := model.NewContext;
      c2 := dev.NewContext;
      SetLength(l1, PROMPT * v);
      SetLength(l2, PROMPT * v);
      SetLength(l3, v);
      model.Forward(c1, pointer(ids), PROMPT, pointer(l1), true);
      dev.Forward(c2, pointer(ids), PROMPT, pointer(l2), true);
      if not quantized then
      begin
        e := RelError(pointer(l2), pointer(l1), PROMPT * v);
        CheckUtf8(e <= TOL[dev.KvF16], 'gpt-oss % prompt logits (KvF16 %): ' +
          'relative error %', [k, dev.KvF16, e]);
      end
      else
      begin
        cmp := InferCompare(pointer(l2), pointer(l1), PROMPT * v, 0.5, 0.5);
        CheckUtf8((cmp.NonFinite = 0) and (cmp.Cosine >= 0.998),
          'gpt-oss % prompt logits: %', [k, InferCompareText(cmp)]);
      end;
      CheckUtf8(dev.DeviceRoutable = routed, 'case %: routable on the device', [k]);
      if routed then
      begin
        // the same steps with the choice on the host: the same arithmetic
        c3 := dev.NewContext;
        dev.RouteOnDevice := false;
        dev.Forward(c3, pointer(ids), PROMPT, nil);
        dev.CheckRoute := true;
      end;
      // decoding: one range and ranges of 64 keys (attnmerge.comp adds the sink)
      for i := 0 to 5 do
      begin
        id := ids[i];
        dev.SplitKeys := (i and 1) * 64;
        model.Forward(c1, @id, 1, pointer(l1));
        if routed then
        begin
          dev.RouteOnDevice := false;
          dev.Forward(c3, @id, 1, pointer(l3));
          dev.RouteOnDevice := true;
        end;
        dev.Forward(c2, @id, 1, pointer(l2));
        if routed then
        begin
          e := RelError(pointer(l2), pointer(l3), v);
          CheckUtf8(e <= 1e-6, 'gpt-oss decode step %: the choice on the device ' +
            'against the host: relative error %', [i, e]);
        end;
        if quantized then
        begin
          cmp := InferCompare(pointer(l2), pointer(l1), v, 0.05, 0.02);
          CheckUtf8((cmp.NonFinite = 0) and (cmp.Cosine >= 0.999),
            'gpt-oss % decode step %: %', [k, i, InferCompareText(cmp)]);
        end
        else
        begin
          e := RelError(pointer(l2), pointer(l1), v);
          CheckUtf8(e <= TOL[dev.KvF16], 'gpt-oss % decode step % (KvF16 %): ' +
            'relative error %', [k, i, dev.KvF16, e]);
        end;
      end;
      if routed then
      begin
        CheckUtf8((dev.RouteChecks > 0) and (dev.RouteMismatches = 0) and
          (dev.RouteMaxDiff <= 1e-6),
          'the device routed % rows, % otherwise, weights within %',
          [dev.RouteChecks, dev.RouteMismatches, dev.RouteMaxDiff]);
        dev.CheckRoute := false;
        // more steps, the choice on the device
        for i := 6 to 9 do
        begin
          id := ids[i];
          dev.RouteOnDevice := false;
          dev.Forward(c3, @id, 1, pointer(l3));
          dev.RouteOnDevice := true;
          dev.Forward(c2, @id, 1, pointer(l2));
          e := RelError(pointer(l2), pointer(l3), v);
          CheckUtf8(e <= 1e-6, 'gpt-oss decode step % against the host''s ' +
            'choice: relative error %', [i, e]);
        end;
      end;
    finally
      c3.Free;
      c2.Free;
      c1.Free;
      dev.Free;
      model.Free;
      ref.Free;
      gpu.Free;
    end;
  end;
  // the sinks in every attention shader where the device runs it (flash.comp,
  // attndec.comp), one range and a range per key, both cache formats
  CheckAttentionRanges('tiny-gpt-oss');
  // heads of 16 values: flashcm.comp takes its full layer (the sinks in the
  // shader with one range, through attnmerge.comp with many)
  CheckAttentionRanges('tiny-gpt-oss', 'narrow');
end;

procedure TTestInferVulkan.GptOss20bOnDevice;
var
  dir, refdir, gguf: TFileName;
  gpu: TInferVulkanBackend;
  cpu: TInferCpuFastBackend;
  ref: TInferRefSet;
  model: TDecoderModel;
  dev: TQwen3Vulkan;
  ctx: TQwen3Context;
  client: TNativeLlmClient;
  llm: ILlmClient;
  msgs: TLlmMessageDynArray;
  req: TLlmChatRequest;
  a: TLlmChatResponse;
  ids, want: PIntegerArray;
  margins: PSingleArray;
  prompt, mine: TIntegerDynArray;
  logits: TSingleDynArray;
  cmp: TInferCompare;
  k, n, m, diff: PtrInt;
  margin: double;
  timer: TPrecisionTimer;
  calls: Int64;
begin
  if not HasDevice then
    exit;
  {$ifdef CPU32}
  AddConsole('SKIP gpt-oss-20b on the device: a 32-bit process');
  exit;
  {$endif CPU32}
  dir := FindVendorModel('gpt-oss-20b' + PathDelim + 'model.safetensors.index.json');
  gguf := FindVendorModel('gpt-oss-20b-mxfp4.gguf');
  if (dir = '') or (gguf = '') then
  begin
    Check(GetEnvironmentVariable('LAI_REQUIRE_MODEL') <> '1',
      'LAI_REQUIRE_MODEL=1 but no vendor/models/gpt-oss-20b and ' +
      'gpt-oss-20b-mxfp4.gguf');
    AddConsole('SKIP gpt-oss-20b on the device: no vendor/models/gpt-oss-20b ' +
      'and gpt-oss-20b-mxfp4.gguf');
    exit;
  end;
  refdir := FindInferRefDir('gpt-oss-20b');
  if CheckFailed(refdir <> '', 'gpt-oss-20b reference found') then
    exit;
  gpu := TInferVulkanBackend.Create;
  cpu := TInferCpuFastBackend.Create;
  ref := TInferRefSet.CreateFromFolder(refdir);
  model := nil;
  dev := nil;
  try
    // the checkpoint of the reference (MXFP4 experts, the other matrices F32)
    // against transformers in float32 (TTestInferQwen3.GptOss20b): the
    // logits of the last token and the greedy tokens of its four cases - the
    // device keeps float activations (TTestInferCuda.GptOss20bOnDevice: the
    // limits measured there)
    timer.Start;
    model := NewDecoderModel(ExtractFilePath(dir), cpu);
    dev := TQwen3Vulkan.Create(model, gpu);
    AddConsole(FormatString('gpt-oss-20b loaded and on % in %', [fVk.DeviceName,
      timer.Stop]));
    model.Device := dev;
    SetLength(logits, model.Config.VocabSize);
    for k := 0 to 3 do
    begin
      ids := ref.I32(FormatUtf8('case%.ids', [k]), n);
      SetLength(prompt, n);
      MoveFast(ids^, prompt[0], n * SizeOf(integer));
      ctx := model.NewContext;
      try
        Check(ctx is TQwen3VkContext, 'a context on the device');
        model.Forward(ctx, pointer(prompt), n, pointer(logits));
      finally
        ctx.Free;
      end;
      cmp := InferCompare(pointer(logits), ref.F32(FormatUtf8('case%.logits_last',
        [k]), m), model.Config.VocabSize, 1, 0);
      want := ref.I32(FormatUtf8('case%.greedy', [k]), m);
      margins := ref.F32(FormatUtf8('case%.greedy_margin', [k]), m);
      ctx := model.NewContext;
      try
        mine := model.Greedy(ctx, prompt, m, []);
      finally
        ctx.Free;
      end;
      diff := 0;
      while (diff < m) and (diff < length(mine)) and (mine[diff] = want^[diff]) do
        inc(diff);
      margin := 0;
      if diff < m then
        margin := margins^[diff];
      AddConsole(FormatString('device case %: logits cos % maxabs %, greedy equal ' +
        'for % of % tokens (reference margin there %)', [k, cmp.Cosine,
        cmp.MaxAbs, diff, m, margin]));
      CheckUtf8(cmp.NonFinite = 0, 'device case % logits finite', [k]);
      CheckUtf8(cmp.Cosine >= 0.999, 'device case % logits cosine %', [k, cmp.Cosine]);
      CheckUtf8(cmp.MaxAbs <= 1, 'device case % logits max error %', [k, cmp.MaxAbs]);
      CheckUtf8((diff >= m) or (margin < 1), 'device case % greedy leaves the ' +
        'reference at step % where it was % sure', [k, diff, margin]);
    end;
    model.Device := nil;
    FreeAndNil(dev);
    FreeAndNil(model);
    // the GGUF through TNativeLlmClient on the device: reasoning and the
    // answer, a tool call, the answer with the result of the tool
    timer.Start;
    // on the Vulkan backend: a fallback from the device to the model's own
    // forward pass would count Linear calls there (GpuLinears)
    client := TNativeLlmClient.CreateFromGguf(gguf, '', gpu);
    llm := client; // the interface frees the client, and with it its Device
    client.ReasoningEffort := 'low';
    client.Device := TQwen3Vulkan.Create(client.Model, gpu);
    AddConsole(FormatString('gpt-oss-20b GGUF loaded and on the device in %',
      [timer.Stop]));
    SetLength(msgs, 1);
    msgs[0] := LlmMessage(lrUser, 'What is 17 times 23? Answer with the number.');
    calls := gpu.GpuLinears;
    req := LlmChatRequest('', msgs);
    req.Temperature := 0;
    req.MaxTokens := 400;
    timer.Start;
    a := llm.ChatComplete(req);
    AddConsole(FormatString('17 x 23 on the device in %: reasoning "%" answer ' +
      '"%" (% tokens)', [timer.Stop, copy(a.Reasoning, 1, 120), a.Content,
      a.Usage.CompletionTokens]));
    Check(gpu.GpuLinears = calls, 'the device computed it, not the backend');
    Check(PosEx('391', a.Content) > 0, 'the answer 391');
    Check(a.Reasoning <> '', 'with reasoning');
    SetLength(req.Tools, 1);
    req.Tools[0].Name := 'get_weather';
    req.Tools[0].Description := 'Get the current weather of a city';
    req.Tools[0].ParametersJson := '{"type":"object","properties":{"city":' +
      '{"type":"string"}},"required":["city"]}';
    req.Messages[0] := LlmMessage(lrUser, 'What is the weather in Berlin right now?');
    timer.Start;
    a := llm.ChatComplete(req);
    AddConsole(FormatString('weather on the device in %: % calls, content "%"',
      [timer.Stop, length(a.ToolCalls), a.Content]));
    if not CheckFailed(length(a.ToolCalls) = 1, 'one tool call') then
    begin
      CheckEqual(a.ToolCalls[0].Name, 'get_weather', 'the tool');
      CheckUtf8(PosEx('"city": "Berlin"', a.ToolCalls[0].ArgumentsJson) > 0,
        'the city: %', [a.ToolCalls[0].ArgumentsJson]);
      // the result back, with the reasoning before the call
      SetLength(req.Messages, 3);
      req.Messages[1] := LlmMessage(lrAssistant, a.Content);
      req.Messages[1].ToolCalls := a.ToolCalls;
      req.Messages[1].Reasoning := a.Reasoning;
      req.Messages[2] := LlmMessage(lrTool, '{"temperature_c": 17, "sky": "rain"}');
      req.Messages[2].ToolCallId := a.ToolCalls[0].Id;
      timer.Start;
      a := llm.ChatComplete(req);
      AddConsole(FormatString('answer on the device in %: "%"', [timer.Stop,
        a.Content]));
      Check(PosEx('17', a.Content) > 0, 'with the temperature of the tool');
    end;
  finally
    llm := nil; // the client and its device before the backend they compute with
    if model <> nil then
      model.Device := nil;
    dev.Free;
    model.Free;
    ref.Free;
    cpu.Free;
    gpu.Free;
  end;
end;

type
  TDeltaRuleTestPush = record
    Rows, Stride, KeyHeads, ValueHeads, KeyDim, ValueDim, Group: cardinal;
  end;

procedure TTestInferVulkan.Qwen38OnDevice;
const
  FILES: array[0..1] of RawUtf8 = ('qwen3.8-27b-q4_k_m.gguf', 'qwen3.8-27b-q8_0.gguf');
  // measured 2026-11-11 on the RTX 5090, CUDA and Vulkan alike: Q4_K_M plain
  // text logits cosine >= 0.9975 and max 0.92, the chat case 0.9695 and 4.43
  // (the CPU lands there too: the Q4_K weights of the file); Q8_0 plain text
  // 0.99998 and 0.09, the chat case 0.9993 and 0.64; greedy as the reference
  // where it was sure
  COS: array[0..1] of double = (0.96, 0.998);
  MAXABS: array[0..1] of double = (5.5, 1);
var
  fn, refdir: TFileName;
  gpu: TInferVulkanBackend;
  cpu: TInferCpuFastBackend;
  ref: TInferRefSet;
  model: TDecoderModel;
  dev: TQwen3Vulkan;
  timer: TPrecisionTimer;
  f: PtrInt;
  client: TNativeLlmClient;
  llm: ILlmClient;
  clientDone: boolean;
begin
  clientDone := false;
  if not HasDevice then
    exit;
  {$ifdef CPU32}
  AddConsole('SKIP Qwen3.8-27B on the device: a 32-bit process');
  exit;
  {$endif CPU32}
  refdir := FindInferRefDir('qwen38-27b');
  if CheckFailed(refdir <> '', 'qwen38-27b reference found') then
    exit;
  gpu := TInferVulkanBackend.Create;
  cpu := TInferCpuFastBackend.Create;
  ref := TInferRefSet.CreateFromFolder(refdir);
  model := nil;
  dev := nil;
  try
    // a large model of its own: only where it was put (not LAI_REQUIRE_MODEL)
    for f := 0 to high(FILES) do
    begin
      fn := FindVendorModel(Utf8ToString(FILES[f]));
      if fn = '' then
      begin
        AddConsole(FormatString('SKIP Qwen3.8-27B on the device: no vendor/models/%',
          [FILES[f]]));
        continue;
      end;
      timer.Start;
      model := NewDecoderModelFromGguf(fn, cpu);
      dev := TQwen3Vulkan.Create(model, gpu);
      AddConsole(FormatString('% loaded and on % in %', [FILES[f], fVk.DeviceName,
        timer.Stop]));
      model.Device := dev;
      CheckDeviceCases(self, model, ref, FormatUtf8('Qwen3.8-27B % on the device',
        [FILES[f]]), COS[f], MAXABS[f]);
      model.Device := nil;
      FreeAndNil(dev);
      FreeAndNil(model);
      // D7h: the first file through TNativeLlmClient on the device
      if not clientDone then
      begin
        timer.Start;
        client := TNativeLlmClient.CreateFromGguf(fn, '', gpu);
        llm := client; // the interface frees the client, and with it its Device
        client.Device := TQwen3Vulkan.Create(client.Model, gpu);
        AddConsole(FormatString('% through the client on the device in %',
          [FILES[f], timer.Stop]));
        CheckQwen38Client(self, client, 'Qwen3.8-27B ' + FILES[f]);
        llm := nil;
        clientDone := true;
      end;
    end;
  finally
    llm := nil;
    if model <> nil then
      model.Device := nil;
    dev.Free;
    model.Free;
    ref.Free;
    cpu.Free;
    gpu.Free;
  end;
end;

procedure TTestInferVulkan.DeltaRuleMatchesCpu;
var
  pipe: TInferVkPipeline;
  ref: TInferCpuBackend;

  // a host-visible copy of v (aCount floats when v is empty)
  function Buf(const v: TSingleDynArray; aCount: PtrInt): TInferVkBuffer;
  begin
    result := TInferVkBuffer.Create(fVk, aCount * 4 + 4);
    if v <> nil then
      MoveFast(pointer(v)^, result.Mapped^, aCount * 4);
  end;

  // aGroup: value heads per key head side by side, 1 for llama.cpp's tiled order
  procedure DeltaCase(aRows, aKh, aVh, aDk, aDv, aGroup: PtrInt);
  var
    qkv, beta, decay, state, y: TSingleDynArray;
    b: array[0..4] of TInferVkBuffer;
    push: TDeltaRuleTestPush;
    cd, i: PtrInt;
    e: double;
  begin
    cd := 2 * aKh * aDk + aVh * aDv;
    Fill(qkv, aRows * cd, 61 + aDk, 0.3);
    Fill(beta, aRows * aVh, 62, 0.5);
    Fill(decay, aRows * aVh, 63, 0.5);
    for i := 0 to high(beta) do
    begin
      beta[i] := beta[i] + 0.5; // in (0, 1), as a sigmoid
      decay[i] := decay[i] + 0.5;
    end;
    Fill(state, aVh * aDv * aDk, 64, 0.5);
    SetLength(y, aRows * aVh * aDv);
    FillCharFast(b, SizeOf(b), 0);
    try
      b[0] := Buf(qkv, length(qkv));
      b[1] := Buf(beta, length(beta));
      b[2] := Buf(decay, length(decay));
      b[3] := Buf(state, length(state));
      b[4] := Buf(nil, length(y));
      push.Rows := aRows;
      push.Stride := cd;
      push.KeyHeads := aKh;
      push.ValueHeads := aVh;
      push.KeyDim := aDk;
      push.ValueDim := aDv;
      push.Group := aGroup;
      fVk.Run(pipe, [b[0], b[1], b[2], b[3], b[4]], @push, aVh, (aDv + 3) div 4);
      ref.DeltaRule(pointer(qkv), aRows, cd, aKh, aVh, aDk, aDv, aGroup,
        pointer(beta), pointer(decay), pointer(state), pointer(y));
      e := RelError(b[4].Mapped, pointer(y), length(y));
      CheckUtf8(e <= 2e-5, 'deltarule.comp % rows, % / % heads of % / %, group %: ' +
        'relative error %', [aRows, aKh, aVh, aDk, aDv, aGroup, e]);
      e := RelError(b[3].Mapped, pointer(state), length(state));
      CheckUtf8(e <= 2e-5, 'deltarule.comp state, key dim %: relative error %',
        [aDk, e]);
    finally
      for i := 0 to high(b) do
        b[i].Free;
    end;
  end;

begin
  if not HasDevice then
    exit;
  ref := TInferCpuBackend.Create;
  pipe := TInferVkPipeline.Create(fVk, @SPV_DELTARULE, length(SPV_DELTARULE), 5,
    SizeOf(TDeltaRuleTestPush));
  try
    DeltaCase(5, 2, 4, 16, 8, 2);     // the tiny models
    DeltaCase(7, 2, 4, 128, 128, 2);  // Qwen3.5-0.8B's heads
    DeltaCase(1, 1, 2, 256, 64, 2);   // the widest key, one decode row
    DeltaCase(3, 2, 2, 48, 20, 1);    // no multiple of 32, columns beyond the last
    DeltaCase(4, 2, 6, 128, 16, 1);   // llama.cpp's tiled order (Qwen3.8-27B: 16 / 48)
  finally
    pipe.Free;
    ref.Free;
  end;
end;

procedure TTestInferVulkan.Qwen35MatchesCpu;
const
  PROMPT = 300; // more than one chunk of the device forward pass (256)
  /// the relative error of the F32 logits: a cache of floats, of half floats
  TOL: array[boolean] of double = (1e-4, 6e-3);
var
  dir, tmp: TFileName;
  cfg: TDocVariantData;
  gpu: TInferVulkanBackend;
  ref: TInferCpuFastBackend;
  model: TDecoderModel;
  dev: TQwen3Vulkan;
  c1: TQwen3Context;
  c2, c3, c4: TQwen3VkContext;
  ids, a, b: TIntegerDynArray;
  l1, l2, l3, want: TSingleDynArray;
  i, k, v, m, kept: PtrInt;
  seed: cardinal;
  e: double;
  cmp: TInferCompare;
  id: integer;
  quant: boolean;
  qcos: double;
  units: Int64;
begin
  if not HasDevice then
    exit;
  dir := FindInferRefDir('tiny-qwen35');
  if CheckFailed(dir <> '', 'tiny-qwen35 found') then
    exit;
  // the Qwen3_5ForCausalLM layout with 6 of 32 values of a head rotating:
  // rot / 2 odd, the words of a half-float cache then mix both shares
  tmp := MakePath([GetSystemPath(spTemp), 'lai-d7e-' + Int64ToUtf8(GetTickCount64)],
    true);
  ForceDirectories(tmp);
  try
    CopyFile(MakePath([dir, 'text', 'model.safetensors']), tmp + 'model.safetensors',
      false);
    cfg.InitJsonFromFile(MakePath([dir, 'text', 'config.json']), JSON_FAST_FLOAT);
    cfg.O['rope_parameters']^.AddOrUpdateValue('partial_rotary_factor', 0.1875);
    FileFromString(cfg.ToJson, tmp + 'config.json');
    // 0: F32, 1: F32 with the cache in half floats, 2: Q8_0 at load, 3: the
    // Qwen3_5ForCausalLM layout (an untied head, a convolution of 3), 4: that
    // layout rotating 6 values of a head, the cache in half floats; 5 and 6:
    // that layout from GGUF (D7f: the value heads in llama.cpp's tiled order),
    // the matrices in BF16 (widened to F32) and in Q8_0; 7: DeltaNet layers
    // only, no attention layer at all (backlog point 9)
    for k := 0 to 7 do
    begin
      gpu := TInferVulkanBackend.Create;
      ref := TInferCpuFastBackend.Create;
      model := nil;
      dev := nil;
      c1 := nil;
      c2 := nil;
      c3 := nil;
      c4 := nil;
      try
        case k of
          2:
            model := TQwen35Model.Create(dir, ref, idtQ8_0);
          3:
            model := NewDecoderModel(MakePath([dir, 'text']), ref);
          4:
            model := NewDecoderModel(tmp, ref);
          5:
            model := TQwen35Model.CreateFromGguf(MakePath([dir, 'gguf',
              'text-bf16.gguf']), ref);
          6:
            model := TQwen35Model.CreateFromGguf(MakePath([dir, 'gguf',
              'text-q8_0.gguf']), ref);
          7:
            model := NewDecoderModel(MakePath([dir, 'linear']), ref);
        else
          model := NewDecoderModel(dir, ref);
        end;
        CheckUtf8((dxOutputGate in model.Extras) = (k <> 7), 'case %: an output gate',
          [k]);
        CheckUtf8((k <> 4) or (model.Config.RopeDims = 6), 'case 4 rotates %',
          [model.Config.RopeDims]);
        v := model.Config.VocabSize;
        SetLength(ids, PROMPT);
        seed := 23 + k;
        for i := 0 to PROMPT - 1 do
        begin
          seed := seed * 1103515245 + 12345;
          ids[i] := 3 + PtrInt(seed shr 16) mod (v - 4);
        end;
        // the CPU computes Q8_0 matrices with Q8_0 activations, the device in
        // float: compared by cosine
        CheckUtf8(model.Config.LinTiled = (k in [5, 6]), 'case % tiled', [k]);
        quant := k in [2, 6];
        // the Q8_0 file quantizes ssm_alpha and ssm_beta too, and the CPU
        // computes with Q8_0 activations over 300 tokens of a chaotic model:
        // measured 2026-11-11 (lavapipe) decode cosine 0.985 .. 0.994
        qcos := 0.995;
        if k = 6 then
          qcos := 0.98
        else if gpu.UseCoopMat then
          // the prompt on the matrix units (backlog B31): half-float
          // activations, measured 2026-12-14 down to 0.9949 (RTX 5090)
          qcos := 0.99;
        dev := TQwen3Vulkan.Create(model, gpu);
        dev.KvF16 := k in [1, 4];
        c1 := model.NewContext;
        c2 := dev.NewContext;
        SetLength(l1, PROMPT * v);
        SetLength(l2, PROMPT * v);
        SetLength(l3, v);
        model.Forward(c1, pointer(ids), PROMPT, pointer(l1), true);
        units := gpu.CoopMatLinears;
        dev.Forward(c2, pointer(ids), PROMPT, pointer(l2), true);
        // the bound of 0.99 above holds the prompt on the units: it ran there
        if (k = 2) and gpu.UseCoopMat then
          CheckUtf8(gpu.CoopMatLinears > units, 'Qwen3.5 % prompt on the matrix units',
            [k]);
        if quant then
        begin
          cmp := InferCompare(pointer(l2), pointer(l1), PROMPT * v, 0.5, 0.5);
          AddConsole(FormatString('Qwen3.5 % prompt: %', [k, InferCompareText(cmp)]));
          CheckUtf8((cmp.NonFinite = 0) and (cmp.Cosine >= qcos),
            'Qwen3.5 % prompt logits: %', [k, InferCompareText(cmp)]);
        end
        else
        begin
          e := RelError(pointer(l2), pointer(l1), PROMPT * v);
          CheckUtf8(e <= TOL[dev.KvF16], 'Qwen3.5 % prompt logits (KvF16 %): ' +
            'relative error %', [k, dev.KvF16, e]);
        end;
        // no attention layer: still a word of attention scratch per row
        if k = 7 then
          CheckUtf8((TQwen3VkContextAccess(c2).fRows > 1) and
            (TQwen3VkContextAccess(c2).fDevQ.Size = 4 * TQwen3VkContextAccess(c2).fRows) and
            (TQwen3VkContextAccess(c2).fDevAttn.Size = 4 * TQwen3VkContextAccess(c2).fRows) and
            (TQwen3VkContextAccess(c2).fDevK.Size = 4 * TQwen3VkContextAccess(c2).fRows) and
            (TQwen3VkContextAccess(c2).fDevV.Size = 4 * TQwen3VkContextAccess(c2).fRows),
            'linear: the attention scratch of % rows: % % % % bytes',
            [TQwen3VkContextAccess(c2).fRows, TQwen3VkContextAccess(c2).fDevQ.Size, TQwen3VkContextAccess(c2).fDevAttn.Size,
             TQwen3VkContextAccess(c2).fDevK.Size, TQwen3VkContextAccess(c2).fDevV.Size]);
        // decoding: two contexts of the same prompt, one range and ranges of
        // 64 keys - the same bits
        c3 := dev.NewContext;
        dev.Forward(c3, pointer(ids), PROMPT, nil);
        for i := 0 to 5 do
        begin
          id := ids[i];
          dev.SplitKeys := (i and 1) * 64;
          model.Forward(c1, @id, 1, pointer(l1));
          dev.Forward(c3, @id, 1, pointer(l3));
          dev.Forward(c2, @id, 1, pointer(l2));
          CheckUtf8(CompareMem(pointer(l2), pointer(l3), v * 4),
            'Qwen3.5 % decode step %: two contexts, the same bits', [k, i]);
          if quant then
          begin
            cmp := InferCompare(pointer(l2), pointer(l1), v, 0.5, 0.5);
            CheckUtf8((cmp.NonFinite = 0) and (cmp.Cosine >= qcos),
              'Qwen3.5 % decode step %: %', [k, i, InferCompareText(cmp)]);
          end
          else
          begin
            e := RelError(pointer(l2), pointer(l1), v);
            CheckUtf8(e <= TOL[dev.KvF16], 'Qwen3.5 % decode step % (KvF16 %): ' +
              'relative error %', [k, i, dev.KvF16, e]);
          end;
        end;
        // restore points on the device (through the model: it splits the rows)
        m := v - 1; // the turn start, at 5 and 40
        a := copy(ids, 0, 60);
        for i := 0 to high(a) do
          if a[i] = m then
            a[i] := 3;
        a[5] := m;
        a[40] := m;
        c4 := dev.NewContext;
        c4.CheckpointId := m;
        model.Forward(c4, pointer(a), 60, pointer(l3));
        CheckEqual(c4.Checkpoints, 2, 'two restore points on the device');
        b := copy(a);
        b[45] := 4;
        kept := model.Reuse(c4, pointer(b), 60);
        CheckEqual(kept, 40, 'the branch goes on from 40');
        model.Forward(c4, @b[kept], 60 - kept, pointer(l3));
        FreeAndNil(c3);
        c3 := dev.NewContext;
        c3.CheckpointId := m;
        SetLength(want, v);
        model.Forward(c3, pointer(b), 60, pointer(want));
        CheckUtf8(CompareMem(pointer(l3), pointer(want), v * 4),
          'Qwen3.5 % branch on the device: the bits of a fresh pass', [k]);
        // the first prompt again: it shares 45 tokens with the branch, so on
        // from the restore point at 40 - its logits a fresh pass's
        kept := model.Reuse(c4, pointer(a), 60);
        CheckEqual(kept, 40, 'the first prompt from 40');
        model.Forward(c4, @a[kept], 60 - kept, pointer(l3));
        FreeAndNil(c3);
        c3 := dev.NewContext;
        c3.CheckpointId := m;
        model.Forward(c3, pointer(a), 60, pointer(want));
        CheckUtf8(CompareMem(pointer(l3), pointer(want), v * 4),
          'Qwen3.5 % the first prompt again on the device: the bits of a fresh pass',
          [k]);
      finally
        c4.Free;
        c3.Free;
        c2.Free;
        c1.Free;
        dev.Free;
        model.Free;
        ref.Free;
        gpu.Free;
      end;
    end;
  finally
    DirectoryDeleteAll(tmp);
  end;
end;

procedure TTestInferVulkan.Qwen35OnDevice;
var
  dir, refdir: TFileName;
  gpu: TInferVulkanBackend;
  cpu: TInferCpuFastBackend;
  ref: TInferRefSet;
  model: TDecoderModel;
  dev: TQwen3Vulkan;
  ctx: TQwen3Context;
  client: TNativeLlmClient;
  llm: ILlmClient;
  msgs: TLlmMessageDynArray;
  req: TLlmChatRequest;
  r, r2: TLlmChatResponse;
  ids, want: PIntegerArray;
  margins: PSingleArray;
  prompt, mine: TIntegerDynArray;
  logits: TSingleDynArray;
  cmp: TInferCompare;
  k, n, m, diff: PtrInt;
  margin: double;
  timer: TPrecisionTimer;
  calls, reused: Int64;
begin
  if not HasDevice then
    exit;
  if fVk.DeviceType = VK_PHYSICAL_DEVICE_TYPE_CPU then
  begin
    AddConsole('SKIP Qwen3.5-0.8B on the device: % is a CPU implementation',
      [fVk.DeviceName]);
    exit;
  end;
  {$ifdef CPU32}
  AddConsole('SKIP Qwen3.5-0.8B on the device: a 32-bit process');
  exit;
  {$endif CPU32}
  dir := FindVendorModel('qwen3.5-0.8b' + PathDelim + 'model.safetensors.index.json');
  if dir = '' then
  begin
    Check(GetEnvironmentVariable('LAI_REQUIRE_MODEL') <> '1',
      'LAI_REQUIRE_MODEL=1 but no vendor/models/qwen3.5-0.8b');
    AddConsole('SKIP Qwen3.5-0.8B on the device: no vendor/models/qwen3.5-0.8b');
    exit;
  end;
  dir := ExtractFilePath(dir);
  refdir := FindInferRefDir('qwen35-0.8b');
  if CheckFailed(refdir <> '', 'qwen35-0.8b reference found') then
    exit;
  gpu := TInferVulkanBackend.Create;
  cpu := TInferCpuFastBackend.Create;
  ref := TInferRefSet.CreateFromFolder(refdir);
  model := nil;
  dev := nil;
  try
    // F32 against transformers in float32: the last logits and the greedy
    // tokens of the cases of TTestInferQwen35.Qwen35Real
    timer.Start;
    model := NewDecoderModel(dir, cpu);
    dev := TQwen3Vulkan.Create(model, gpu);
    dev.KvF16 := false; // compared with a reference
    AddConsole(FormatString('Qwen3.5-0.8B loaded and on % in %', [fVk.DeviceName,
      timer.Stop]));
    model.Device := dev;
    SetLength(logits, model.Config.VocabSize);
    for k := 0 to 3 do
    begin
      ids := ref.I32(FormatUtf8('case%.ids', [k]), n);
      SetLength(prompt, n);
      MoveFast(ids^, prompt[0], n * SizeOf(integer));
      ctx := model.NewContext;
      try
        Check(ctx is TQwen3VkContext, 'a context on the device');
        model.Forward(ctx, pointer(prompt), n, pointer(logits));
      finally
        ctx.Free;
      end;
      cmp := InferCompare(pointer(logits), ref.F32(FormatUtf8('case%.logits_last',
        [k]), m), model.Config.VocabSize, 1, 0);
      want := ref.I32(FormatUtf8('case%.greedy', [k]), m);
      margins := ref.F32(FormatUtf8('case%.greedy_margin', [k]), m);
      ctx := model.NewContext;
      try
        mine := model.Greedy(ctx, prompt, m, []);
      finally
        ctx.Free;
      end;
      diff := 0;
      while (diff < m) and (diff < length(mine)) and (mine[diff] = want^[diff]) do
        inc(diff);
      margin := 0;
      if diff < m then
        margin := margins^[diff];
      AddConsole(FormatString('device case %: logits cos % maxabs %, greedy equal ' +
        'for % of % tokens (reference margin there %)', [k, cmp.Cosine,
        cmp.MaxAbs, diff, m, margin]));
      CheckUtf8(cmp.NonFinite = 0, 'device case % logits finite', [k]);
      CheckUtf8(cmp.Cosine >= 0.99999, 'device case % logits cosine %', [k, cmp.Cosine]);
      CheckUtf8(cmp.MaxAbs <= 1e-2, 'device case % logits max error %', [k, cmp.MaxAbs]);
      CheckUtf8((diff >= m) or (margin < 0.1), 'device case % greedy leaves the ' +
        'reference at step % where it was % sure', [k, diff, margin]);
    end;
    model.Device := nil;
    FreeAndNil(dev);
    FreeAndNil(model);
    // the client on the device (Q8_0, the default): an answer, a tool call,
    // the next question of the conversation from a restore point
    timer.Start;
    client := TNativeLlmClient.Create(dir, '', gpu);
    llm := client; // the interface frees the client, and with it its Device
    client.Device := TQwen3Vulkan.Create(client.Model, gpu);
    AddConsole(FormatString('Qwen3.5-0.8B client loaded and on the device in %',
      [timer.Stop]));
    calls := gpu.GpuLinears;
    SetLength(msgs, 1);
    msgs[0] := LlmMessage(lrUser, 'What is the capital of France? Answer with one word.');
    req := LlmChatRequest('', msgs);
    req.Temperature := 0;
    req.MaxTokens := 100;
    timer.Start;
    r := llm.ChatComplete(req);
    AddConsole(FormatString('capital on the device in %: "%"', [timer.Stop, r.Content]));
    Check(gpu.GpuLinears = calls, 'the device computed it, not the backend');
    Check(PosEx('Paris', r.Content) > 0, 'the answer Paris');
    SetLength(req.Messages, 3);
    req.Messages[1] := LlmMessage(lrAssistant, r.Content);
    req.Messages[2] := LlmMessage(lrUser,
      'And the capital of Germany? Answer with one word.');
    reused := client.Cache.ReusedTokens;
    timer.Start;
    r := llm.ChatComplete(req);
    AddConsole(FormatString('next turn on the device in %: "%" (% tokens reused)',
      [timer.Stop, r.Content, client.Cache.ReusedTokens - reused]));
    Check(PosEx('Berlin', r.Content) > 0, 'the answer Berlin');
    Check(client.Cache.ReusedTokens - reused > 10, 'from a restore point');
    client.Cache.Slots := 0;
    r2 := llm.ChatComplete(req);
    CheckEqual(r2.Content, r.Content, 'the same answer computed from the start');
    client.Cache.Slots := NATIVE_LLM_DEFAULT_CACHE_SLOTS;
    // a tool call, typed by the schema
    SetLength(req.Messages, 1);
    req.Messages[0] := LlmMessage(lrUser, 'What is the weather in Berlin right now?');
    SetLength(req.Tools, 1);
    req.Tools[0].Name := 'get_weather';
    req.Tools[0].Description := 'The current weather of a city';
    req.Tools[0].ParametersJson := '{"type":"object","properties":{"city":{"type":' +
      '"string","description":"The city"}},"required":["city"]}';
    timer.Start;
    r := llm.ChatComplete(req);
    AddConsole(FormatString('weather on the device in %: % calls', [timer.Stop,
      length(r.ToolCalls)]));
    if not CheckFailed(length(r.ToolCalls) = 1, 'one tool call') then
      CheckEqual(r.ToolCalls[0].ArgumentsJson, '{"city": "Berlin"}', 'the city');
    llm := nil; // the client and its device before the backend they compute with
  finally
    dev.Free;
    model.Free;
    ref.Free;
    cpu.Free;
    gpu.Free;
  end;
end;


procedure TTestInferVulkan.RowNormsMatchCpu;
type
  // rmsnorm.comp reads the first three, addnorm.comp all four
  TNormPush = record
    Rows, Cols: cardinal;
    Eps: single;
    Splits: cardinal;
  end;
const
  // 3 x 1025: an odd count over several rows and passes of the loops
  ROWS: array[0..3] of PtrInt = (1, 3, 1, 3);
  COLS: array[0..3] of PtrInt = (5120, 1000, 77, 1025);
  // the device widths TQwen3Vulkan chooses by; addnorm.comp runs half as
  // many invocations there, each on two columns
  GROUP_SIZES: array[0..2] of PtrInt = (128, 512, 1024);
  ADD_GROUPS: array[0..2] of PtrInt = (64, 256, 512);
var
  ref: TInferCpuBackend;
  g, k, r, c, i, groups: PtrInt;
  norm, add: TInferVkPipeline;
  x, t, w, y, xc, yc, xs, tp: TSingleDynArray;
  bx, bt, bw, by, bp: TInferVkBuffer;
  sum: single;
  push: TNormPush;
  e: double;

  function Up(const v: TSingleDynArray): TInferVkBuffer;
  begin
    result := TInferVkBuffer.Create(fVk, length(v) * 4, true);
    fVk.Upload(result, 0, pointer(v), length(v) * 4);
  end;

begin
  if not HasDevice then
    exit;
  ref := TInferCpuBackend.Create;
  try
    for g := 0 to high(GROUP_SIZES) do
    begin
      groups := GROUP_SIZES[g];
      if (fVk.MaxInvocations < cardinal(groups)) or
         (fVk.MaxGroupSizeX < cardinal(groups)) then
        continue;
      norm := nil;
      add := nil;
      try
        case g of
          0:
            begin
              norm := TInferVkPipeline.Create(fVk, @SPV_RMSNORM, length(SPV_RMSNORM), 3,
                SizeOf(TNormPush));
              add := TInferVkPipeline.Create(fVk, @SPV_ADDNORM, length(SPV_ADDNORM), 4,
                SizeOf(TNormPush));
            end;
          1:
            begin
              norm := TInferVkPipeline.Create(fVk, @SPV_RMSNORM512,
                length(SPV_RMSNORM512), 3, SizeOf(TNormPush));
              add := TInferVkPipeline.Create(fVk, @SPV_ADDNORM256,
                length(SPV_ADDNORM256), 4, SizeOf(TNormPush));
            end;
        else
          begin
            norm := TInferVkPipeline.Create(fVk, @SPV_RMSNORM1024,
              length(SPV_RMSNORM1024), 3, SizeOf(TNormPush));
            add := TInferVkPipeline.Create(fVk, @SPV_ADDNORM512,
              length(SPV_ADDNORM512), 4, SizeOf(TNormPush));
          end;
        end;
        for k := 0 to high(ROWS) do
        begin
          r := ROWS[k];
          c := COLS[k];
          Fill(x, r * c, 61 + k, 3);
          Fill(t, r * c, 62 + k, 3);
          Fill(w, c, 63 + k, 1);
          push.Rows := r;
          push.Cols := c;
          push.Eps := 1e-6;
          push.Splits := 1;
          bx := Up(x);
          bt := Up(t);
          bw := Up(w);
          by := TInferVkBuffer.Create(fVk, r * c * 4, true);
          try
            // rmsnorm: y = norm(x)
            fVk.Run(norm, [bx, bw, by], @push, r);
            SetLength(yc, r * c);
            fVk.Download(by, 0, pointer(yc), r * c * 4);
            SetLength(y, r * c);
            ref.RmsNorm(pointer(x), r, c, pointer(w), push.Eps, pointer(y));
            e := RelError(pointer(yc), pointer(y), r * c);
            CheckUtf8(e <= 1e-5, 'rmsnorm % x % in groups of %: relative error %',
              [r, c, groups, e]);
            // addnorm: x += t, y = norm(x)
            fVk.Run(add, [bx, bt, bw, by], @push, r);
            SetLength(xc, r * c);
            fVk.Download(bx, 0, pointer(xc), r * c * 4);
            fVk.Download(by, 0, pointer(yc), r * c * 4);
            xs := copy(x);
            for i := 0 to r * c - 1 do
              xs[i] := xs[i] + t[i];
            ref.RmsNorm(pointer(xs), r, c, pointer(w), push.Eps, pointer(y));
            CheckUtf8(CompareMem(pointer(xc), pointer(xs), r * c * 4),
              'addnorm % x % in groups of %: the residual', [r, c, ADD_GROUPS[g]]);
            e := RelError(pointer(yc), pointer(y), r * c);
            CheckUtf8(e <= 1e-5, 'addnorm % x % in groups of %: relative error %',
              [r, c, ADD_GROUPS[g], e]);
            // rmsnorm in place (y = x, as RecordNorm may run it)
            fVk.Run(norm, [bx, bw, bx], @push, r);
            fVk.Download(bx, 0, pointer(xc), r * c * 4);
            e := RelError(pointer(xc), pointer(y), r * c);
            CheckUtf8(e <= 1e-5, 'rmsnorm % x % in place in groups of %: relative error %',
              [r, c, groups, e]);
            // addnorm with t as 3 partial sums of a split product (backlog
            // B31 P2): summed in their order as splitsum.comp, so the residual
            // is that of x + ((p0 + p1) + p2) in floats, bit for bit - a scale
            // of sqrt(3) so that the values fill their mantissas (Fill alone
            // gives multiples of 2^-22, whose sums are exact in any order)
            Fill(tp, 3 * r * c, 64 + k, 1.7320508);
            SetLength(xs, r * c);
            for i := 0 to r * c - 1 do
            begin
              sum := tp[i];
              sum := sum + tp[r * c + i];
              sum := sum + tp[2 * r * c + i];
              xs[i] := x[i];
              xs[i] := xs[i] + sum;
            end;
            fVk.Upload(bx, 0, pointer(x), r * c * 4);
            bp := Up(tp);
            try
              push.Splits := 3;
              fVk.Run(add, [bx, bp, bw, by], @push, r);
              push.Splits := 1;
            finally
              bp.Free;
            end;
            fVk.Download(bx, 0, pointer(xc), r * c * 4);
            fVk.Download(by, 0, pointer(yc), r * c * 4);
            CheckUtf8(CompareMem(pointer(xc), pointer(xs), r * c * 4),
              'addnorm % x % in groups of % over 3 partial sums: the residual',
              [r, c, ADD_GROUPS[g]]);
            ref.RmsNorm(pointer(xs), r, c, pointer(w), push.Eps, pointer(y));
            e := RelError(pointer(yc), pointer(y), r * c);
            CheckUtf8(e <= 1e-5, 'addnorm % x % in groups of % over 3 partial ' +
              'sums: relative error %', [r, c, ADD_GROUPS[g], e]);
          finally
            by.Free;
            bw.Free;
            bt.Free;
            bx.Free;
          end;
        end;
      finally
        add.Free;
        norm.Free;
      end;
    end;
  finally
    ref.Free;
  end;
end;

procedure TTestInferVulkan.HalfWritingKernelsMatchPlain;
type
  TNormPush = record
    Rows, Cols: cardinal;
    Eps: single;
    Splits: cardinal;
  end;
  TSwiGluPush = record
    N: cardinal;
    Alpha, Limit: single;
  end;
  TMergePush = record
    Rows, Heads, HeadDim, Splits, HasSinks: cardinal;
  end;
const
  NROWS: array[0..2] of PtrInt = (3, 1, 2);
  NCOLS: array[0..2] of PtrInt = (1000, 5120, 2048);
  // the device widths, and those of addnorm.comp there (RowNormsMatchCpu)
  GROUP_SIZES: array[0..2] of PtrInt = (128, 512, 1024);
  ADD_GROUPS: array[0..2] of PtrInt = (64, 256, 512);
  MERGE_DIMS: array[0..1] of PtrInt = (128, 512);
  MERGE_ROWS = 3;
  MERGE_HEADS = 4;
  MERGE_SPLITS = 5;
var
  toHalf, plain, xh: TInferVkPipeline;
  g, k, n, i, j, d, stride: PtrInt;
  x, t, w: TSingleDynArray;
  b: array[0..7] of TInferVkBuffer;
  np: TNormPush;
  sp: TSwiGluPush;
  mp: TMergePush;

  function Up(const v: TSingleDynArray): TInferVkBuffer;
  begin
    result := TInferVkBuffer.Create(fVk, length(v) * 4, true);
    try
      fVk.Upload(result, 0, pointer(v), length(v) * 4);
    except
      result.Free;
      raise;
    end;
  end;

  procedure FreeBuffers;
  var
    f: PtrInt;
  begin
    for f := 0 to high(b) do
      FreeAndNil(b[f]);
  end;

  // the aCount floats of aA and aB the same bit for bit; aH (if any) the half
  // floats tohalf.comp makes of aA - where they differ, the first values are
  // written to the console: the float, the half float of tohalf.comp and the
  // kernel's (hex)
  procedure Same(aA, aB, aH: TInferVkBuffer; aCount: PtrInt; const aWhat: RawUtf8);
  var
    fa, fb: TSingleDynArray;
    h1, h2: TCardinalDynArray;
    hc: TInferVkBuffer;
    n8: cardinal;
    v, bad: PtrInt;
  begin
    // tohalf.comp converts 8 values at a time
    CheckUtf8(aCount mod 8 = 0, '%: % values', [aWhat, aCount]);
    SetLength(fa, aCount);
    SetLength(fb, aCount);
    fVk.Download(aA, 0, pointer(fa), aCount * 4);
    fVk.Download(aB, 0, pointer(fb), aCount * 4);
    CheckUtf8(CompareMem(pointer(fa), pointer(fb), aCount * 4), '%: the floats',
      [aWhat]);
    if aH = nil then
      exit;
    hc := TInferVkBuffer.Create(fVk, aCount * 2, true);
    try
      n8 := aCount div 8;
      fVk.Run(toHalf, [aA, hc], @n8, (n8 + 255) div 256);
      SetLength(h1, aCount div 2);
      SetLength(h2, aCount div 2);
      fVk.Download(hc, 0, pointer(h1), aCount * 2);
      fVk.Download(aH, 0, pointer(h2), aCount * 2);
      if not CompareMem(pointer(h1), pointer(h2), aCount * 2) then
      begin
        bad := 0;
        for v := 0 to aCount - 1 do
          if PWordArray(h1)^[v] <> PWordArray(h2)^[v] then
          begin
            if bad < 4 then
              AddConsole('%: value % = % (%): tohalf.comp %, kernel %', [aWhat,
                v, fa[v], IntToHex(PCardinal(@fa[v])^, 8),
                IntToHex(PWordArray(h1)^[v], 4), IntToHex(PWordArray(h2)^[v], 4)]);
            inc(bad);
          end;
        AddConsole('%: % of % half floats differ', [aWhat, bad, aCount]);
      end;
      CheckUtf8(CompareMem(pointer(h1), pointer(h2), aCount * 2),
        '%: the half floats', [aWhat]);
    finally
      hc.Free;
    end;
  end;

begin
  // the -DXHALF builds need shaderFloat16: TQwen3Vulkan makes them with CoopMat;
  // tohalf.comp work groups of 256 (as TInferVulkanBackend checks)
  if not HasDevice or not fVk.CoopMat or (fVk.MaxInvocations < 256) or
     (fVk.MaxGroupSizeX < 256) then
    exit;
  FillChar(b, SizeOf(b), 0);
  plain := nil;
  xh := nil;
  toHalf := TInferVkPipeline.Create(fVk, @SPV_TOHALF, length(SPV_TOHALF), 2, 4);
  try
    // addnorm.comp: x += t, y = norm(x), y in half floats too
    for g := 0 to high(GROUP_SIZES) do
    begin
      if (fVk.MaxInvocations < cardinal(GROUP_SIZES[g])) or
         (fVk.MaxGroupSizeX < cardinal(GROUP_SIZES[g])) then
        continue;
      try
        case g of
          0:
            begin
              plain := TInferVkPipeline.Create(fVk, @SPV_ADDNORM,
                length(SPV_ADDNORM), 4, SizeOf(TNormPush));
              xh := TInferVkPipeline.Create(fVk, @SPV_ADDNORM_XH,
                length(SPV_ADDNORM_XH), 5, SizeOf(TNormPush));
            end;
          1:
            begin
              plain := TInferVkPipeline.Create(fVk, @SPV_ADDNORM256,
                length(SPV_ADDNORM256), 4, SizeOf(TNormPush));
              xh := TInferVkPipeline.Create(fVk, @SPV_ADDNORM256_XH,
                length(SPV_ADDNORM256_XH), 5, SizeOf(TNormPush));
            end;
        else
          begin
            plain := TInferVkPipeline.Create(fVk, @SPV_ADDNORM512,
              length(SPV_ADDNORM512), 4, SizeOf(TNormPush));
            xh := TInferVkPipeline.Create(fVk, @SPV_ADDNORM512_XH,
              length(SPV_ADDNORM512_XH), 5, SizeOf(TNormPush));
          end;
        end;
        for k := 0 to high(NROWS) do
        begin
          n := NROWS[k] * NCOLS[k];
          Fill(x, n, 71 + k, 3);
          Fill(t, n, 72 + k, 3);
          Fill(w, NCOLS[k], 73 + k, 1);
          np.Rows := NROWS[k];
          np.Cols := NCOLS[k];
          np.Eps := 1e-6;
          np.Splits := 1;
          try
            b[0] := Up(x);
            b[1] := Up(x);
            b[2] := Up(t);
            b[3] := Up(w);
            b[4] := TInferVkBuffer.Create(fVk, n * 4, true);
            b[5] := TInferVkBuffer.Create(fVk, n * 4, true);
            b[6] := TInferVkBuffer.Create(fVk, n * 2, true);
            fVk.Run(plain, [b[0], b[2], b[3], b[4]], @np, NROWS[k]);
            fVk.Run(xh, [b[1], b[2], b[3], b[5], b[6]], @np, NROWS[k]);
            Same(b[0], b[1], nil, n, FormatUtf8('addnorm % x % in groups of %: ' +
              'the residual', [NROWS[k], NCOLS[k], ADD_GROUPS[g]]));
            Same(b[4], b[5], b[6], n, FormatUtf8('addnorm % x % in groups of %',
              [NROWS[k], NCOLS[k], ADD_GROUPS[g]]));
          finally
            FreeBuffers;
          end;
        end;
      finally
        FreeAndNil(xh);
        FreeAndNil(plain);
      end;
    end;
    // swiglu.comp, plain and clamped (gpt-oss): two values per invocation
    try
      plain := TInferVkPipeline.Create(fVk, @SPV_SWIGLU, length(SPV_SWIGLU), 2,
        SizeOf(TSwiGluPush));
      xh := TInferVkPipeline.Create(fVk, @SPV_SWIGLU_XH, length(SPV_SWIGLU_XH), 3,
        SizeOf(TSwiGluPush));
      for k := 0 to 1 do
      begin
        n := 3000;
        Fill(x, n, 81 + k, 9);
        Fill(t, n, 82 + k, 9);
        sp.N := n;
        sp.Alpha := 1.702;
        sp.Limit := 7 * k; // 0: plain
        try
          b[0] := Up(x);
          b[1] := Up(x);
          b[2] := Up(t);
          b[3] := TInferVkBuffer.Create(fVk, n * 2, true);
          fVk.Run(plain, [b[0], b[2]], @sp, (n + 127) div 128);
          fVk.Run(xh, [b[1], b[2], b[3]], @sp, (n div 2 + 127) div 128);
          Same(b[0], b[1], b[3], n, FormatUtf8('swiglu % limit %', [n, sp.Limit]));
        finally
          FreeBuffers;
        end;
      end;
    finally
      FreeAndNil(xh);
      FreeAndNil(plain);
    end;
    // attnmerge.comp: the key ranges of rows x heads, with and without sinks
    try
      plain := TInferVkPipeline.Create(fVk, @SPV_ATTNMERGE, length(SPV_ATTNMERGE),
        3, SizeOf(TMergePush));
      xh := TInferVkPipeline.Create(fVk, @SPV_ATTNMERGE_XH,
        length(SPV_ATTNMERGE_XH), 4, SizeOf(TMergePush));
      for k := 0 to 3 do
      begin
        d := MERGE_DIMS[k shr 1];
        stride := d + 2;
        // per range: d weighted values, the maximum, the sum (positive)
        Fill(x, MERGE_HEADS * MERGE_ROWS * MERGE_SPLITS * stride, 91 + k, 3);
        for i := 0 to MERGE_HEADS * MERGE_ROWS * MERGE_SPLITS - 1 do
        begin
          j := i * stride + d + 1;
          x[j] := abs(x[j]) + 0.5;
        end;
        Fill(t, MERGE_HEADS, 92 + k, 1);
        mp.Rows := MERGE_ROWS;
        mp.Heads := MERGE_HEADS;
        mp.HeadDim := d;
        mp.Splits := MERGE_SPLITS;
        mp.HasSinks := k and 1;
        n := MERGE_ROWS * MERGE_HEADS * d;
        try
          b[0] := Up(x);
          b[1] := Up(t);
          b[2] := TInferVkBuffer.Create(fVk, n * 4, true);
          b[3] := TInferVkBuffer.Create(fVk, n * 4, true);
          b[4] := TInferVkBuffer.Create(fVk, n * 2, true);
          fVk.Run(plain, [b[0], b[2], b[1]], @mp, MERGE_HEADS, MERGE_ROWS);
          fVk.Run(xh, [b[0], b[3], b[1], b[4]], @mp, MERGE_HEADS, MERGE_ROWS);
          Same(b[2], b[3], b[4], n, FormatUtf8('attnmerge heads of % sinks %',
            [d, mp.HasSinks]));
        finally
          FreeBuffers;
        end;
      end;
    finally
      FreeAndNil(xh);
      FreeAndNil(plain);
    end;
  finally
    toHalf.Free;
  end;
end;

procedure TTestInferVulkan.Gemma4OpsMatchCpu;
type
  // the push constants of qkrope.comp, attention.comp, attnmerge.comp and
  // scale.comp
  TQkPush = record
    Rows, Heads, KvHeads, HeadDim, Past: cardinal;
    Eps: single;
    Norm, Rope, Rot, VNorm: cardinal;
  end;
  TAttPush = record
    Rows, Heads, HeadDim, KvHeads, Past, Splits, HeadBlock, RowBlock: cardinal;
    Window, HasSinks: cardinal;
    Scale: single;
  end;
  TMergePush = record
    Rows, Heads, HeadDim, Splits, HasSinks: cardinal;
  end;
  TScalePush = record
    N: cardinal;
    S: single;
  end;
  // pleinputs.comp
  TPlePush = record
    Rows, Layers, P: cardinal;
    Eps, PScale, IScale: single;
  end;
var
  ref: TInferCpuBackend;
  pQk, pQk16, pAtt, pAtt16, pAtt512, pAtt512_16, pMerge, pGeGlu, pScale,
    pPle: TInferVkPipeline;
  pDec2, pDec2_16: TInferVkPipeline; // attndec.comp -DFAST (NVIDIA)

  function Up(const v: TSingleDynArray): TInferVkBuffer;
  begin
    result := TInferVkBuffer.Create(fVk, length(v) * 4 + 4, true);
    if v <> nil then
      try
        fVk.Upload(result, 0, pointer(v), length(v) * 4);
      except
        result.Free; // the caller never sees it
        raise;
      end;
  end;

  procedure Near(const a, b: TSingleDynArray; aTol: double; const aWhat: RawUtf8);
  var
    e: double;
  begin
    e := RelError(pointer(a), pointer(b), length(b));
    CheckUtf8(e <= aTol, '%: relative error %', [aWhat, e]);
  end;

  // qkrope of aRows new rows after aPast cached ones, then the attention of
  // those rows over the whole cache, against the CPU - as the CUDA test; aF16:
  // the cache in half floats (its new rows within the rounding of a half
  // float, the attention over the halves as stored)
  // - aDecode (B22 2e): attndec.comp -DFAST for one row (scale 0); aSinks: a
  // sink per head; part[] and the cache rows after the new ones are NaN
  procedure AttentionCase(aRows, aHeads, aKvHeads, aHeadDim, aPast, aHeadBlock,
    aSplits, aRot, aWindow: PtrInt; aVNorm, aKIsV: boolean; aScale: single;
    aF16: boolean; aDecode: boolean = false; aSinks: boolean = false);
  var
    q, k, v, qn, kn, cs, cosv, sinv, keys, values, y, qc, yc, ones, kc,
      vc, sk, nan: TSingleDynArray;
    kh, vh: TWordDynArray;
    bq, bk, bv, bqn, bkn, bcs, bkc, bvc, by, bpart, bsk: TInferVkBuffer;
    qk: TQkPush;
    att: TAttPush;
    mp: TMergePush;
    att0, qk0: TInferVkPipeline;
    half, kvw, cp, r, i, rb, first: PtrInt;
    es: PtrInt;
  begin
    half := aHeadDim shr 1;
    if aRot > 0 then
      half := aRot shr 1;
    kvw := aKvHeads * aHeadDim;
    cp := aPast + aRows + 3;
    Fill(q, aRows * aHeads * aHeadDim, 51, 2);
    Fill(k, aRows * kvw, 52, 2);
    Fill(v, aRows * kvw, 53, 2);
    if aKIsV then
      v := copy(k);
    Fill(qn, aHeadDim, 54, 1);
    Fill(kn, aHeadDim, 55, 1);
    SetLength(cosv, aRows * half);
    SetLength(sinv, aRows * half);
    for r := 0 to aRows - 1 do
      for i := 0 to half - 1 do
      begin
        cosv[r * half + i] := Cos((aPast + r) * (i + 1) * 0.01);
        sinv[r * half + i] := Sin((aPast + r) * (i + 1) * 0.01);
      end;
    cs := copy(cosv);
    SetLength(cs, 2 * aRows * half);
    MoveFast(pointer(sinv)^, cs[aRows * half], aRows * half * 4);
    Fill(keys, cp * kvw, 56, 1);
    Fill(values, cp * kvw, 57, 1);
    // the rows before a window are never read: NaN there would show
    first := 0;
    if aWindow > 0 then
      first := MaxPtrInt(aPast - aWindow + 1, 0);
    for i := 0 to first * kvw - 1 do
    begin
      PCardinal(@keys[i])^ := $7fc00000;
      PCardinal(@values[i])^ := $7fc00000;
    end;
    // the rows after the new ones: NaN - a read past the last key would show
    for i := (aPast + aRows) * kvw to cp * kvw - 1 do
    begin
      PCardinal(@keys[i])^ := $7fc00000;
      PCardinal(@values[i])^ := $7fc00000;
    end;
    es := 4;
    if aF16 then
      es := 2;
    rb := 8 div aHeadBlock;
    att0 := pAtt;
    if aHeadDim > 256 then
    begin
      rb := 4 div aHeadBlock;
      att0 := pAtt512;
    end;
    qk0 := pQk;
    if aF16 then
    begin
      qk0 := pQk16;
      if aHeadDim > 256 then
        att0 := pAtt512_16
      else
        att0 := pAtt16;
    end;
    if aWindow > 0 then
      rb := 1; // a layer with a window: one row per work group
    if aDecode then
      if aF16 then
        att0 := pDec2_16
      else
        att0 := pDec2;
    bq := Up(q);
    bk := Up(k);
    bv := Up(v);
    bqn := Up(qn);
    bkn := Up(kn);
    bcs := Up(cs);
    bkc := TInferVkBuffer.Create(fVk, cp * kvw * es, true);
    bvc := TInferVkBuffer.Create(fVk, cp * kvw * es, true);
    SetLength(y, aRows * aHeads * aHeadDim);
    by := Up(y);
    bpart := TInferVkBuffer.Create(fVk, aHeads * aRows * aSplits * (aHeadDim + 2) * 4 + 4,
      true);
    sk := nil;
    if aSinks then
    begin
      Fill(sk, aHeads, 58, 2);
      sk[0] := 30;
      bsk := Up(sk);
    end
    else
      bsk := Up(cs); // no sinks: any buffer
    try
      // every range written, the empty ones too: NaN left would show
      SetLength(nan, aHeads * aRows * aSplits * (aHeadDim + 2));
      for i := 0 to high(nan) do
        PCardinal(@nan[i])^ := $7fc00000;
      fVk.Upload(bpart, 0, pointer(nan), length(nan) * 4);
      if aF16 then
      begin
        SetLength(kh, cp * kvw);
        SetLength(vh, cp * kvw);
        for i := 0 to cp * kvw - 1 do
        begin
          kh[i] := InferSingleToHalf(keys[i]);
          vh[i] := InferSingleToHalf(values[i]);
        end;
        fVk.Upload(bkc, 0, pointer(kh), cp * kvw * 2);
        fVk.Upload(bvc, 0, pointer(vh), cp * kvw * 2);
      end
      else
      begin
        fVk.Upload(bkc, 0, pointer(keys), cp * kvw * 4);
        fVk.Upload(bvc, 0, pointer(values), cp * kvw * 4);
      end;
      qk.Rows := aRows;
      qk.Heads := aHeads;
      qk.KvHeads := aKvHeads;
      qk.HeadDim := aHeadDim;
      qk.Past := aPast;
      qk.Eps := 1e-6;
      qk.Norm := 1;
      qk.Rope := 1;
      qk.Rot := aRot;
      qk.VNorm := ord(aVNorm);
      if aKIsV then
        fVk.Run(qk0, [bq, bk, bk, bqn, bkn, bcs, bkc, bvc], @qk, aHeads + aKvHeads, aRows)
      else
        fVk.Run(qk0, [bq, bk, bv, bqn, bkn, bcs, bkc, bvc], @qk, aHeads + aKvHeads, aRows);
      att.Rows := aRows;
      att.Heads := aHeads;
      att.HeadDim := aHeadDim;
      att.KvHeads := aKvHeads;
      att.Past := aPast;
      att.Splits := aSplits;
      att.HeadBlock := aHeadBlock;
      att.RowBlock := rb;
      att.Window := aWindow;
      att.HasSinks := ord(aSinks);
      att.Scale := aScale;
      fVk.Run(att0, [bq, bkc, bvc, by, bpart, bsk], @att, aHeads div aHeadBlock,
        (aRows + rb - 1) div rb, aSplits);
      if aSplits > 1 then
      begin
        mp.Rows := aRows;
        mp.Heads := aHeads;
        mp.HeadDim := aHeadDim;
        mp.Splits := aSplits;
        mp.HasSinks := ord(aSinks);
        fVk.Run(pMerge, [bpart, by, bsk], @mp, aHeads, aRows);
      end;
      SetLength(qc, length(q));
      SetLength(yc, length(y));
      fVk.Download(bq, 0, pointer(qc), length(q) * 4);
      fVk.Download(by, 0, pointer(yc), length(y) * 4);
      SetLength(kc, cp * kvw);
      SetLength(vc, cp * kvw);
      if aF16 then
      begin
        fVk.Download(bkc, 0, pointer(kh), cp * kvw * 2);
        fVk.Download(bvc, 0, pointer(vh), cp * kvw * 2);
        for i := 0 to cp * kvw - 1 do
        begin
          kc[i] := InferHalfToSingle(kh[i]);
          vc[i] := InferHalfToSingle(vh[i]);
        end;
      end
      else
      begin
        fVk.Download(bkc, 0, pointer(kc), cp * kvw * 4);
        fVk.Download(bvc, 0, pointer(vc), cp * kvw * 4);
      end;
    finally
      bsk.Free;
      bpart.Free;
      by.Free;
      bvc.Free;
      bkc.Free;
      bcs.Free;
      bkn.Free;
      bqn.Free;
      bv.Free;
      bk.Free;
      bq.Free;
    end;
    // the CPU: the norms (the value norm without weight), rotary positions
    if aVNorm then
    begin
      SetLength(ones, aHeadDim);
      for i := 0 to aHeadDim - 1 do
        ones[i] := 1;
      ref.RmsNorm(pointer(v), aRows * aKvHeads, aHeadDim, pointer(ones), 1e-6,
        pointer(v));
    end;
    ref.RmsNorm(pointer(q), aRows * aHeads, aHeadDim, pointer(qn), 1e-6, pointer(q));
    ref.RmsNorm(pointer(k), aRows * aKvHeads, aHeadDim, pointer(kn), 1e-6, pointer(k));
    ref.Rope(pointer(q), aRows, aHeads, aHeadDim, pointer(cosv), pointer(sinv), aRot);
    ref.Rope(pointer(k), aRows, aKvHeads, aHeadDim, pointer(cosv), pointer(sinv), aRot);
    Near(qc, q, 1e-5, FormatUtf8('qkrope q % heads of % (F16 %)',
      [aHeads, aHeadDim, aF16]));
    Near(copy(kc, aPast * kvw, aRows * kvw), k, 1e-5 + ord(aF16) * 1e-3,
      FormatUtf8('qkrope keys of % after % (F16 %)', [aHeadDim, aPast, aF16]));
    Near(copy(vc, aPast * kvw, aRows * kvw), v, 1e-5 + ord(aF16) * 1e-3,
      FormatUtf8('qkrope values of % after % (vnorm %, K=V %, F16 %)',
      [aHeadDim, aPast, aVNorm, aKIsV, aF16]));
    // the attention over the cache as stored (the NaN rows are not read)
    ref.CausalAttention(pointer(qc), aRows, aHeads, aHeadDim, pointer(kc),
      pointer(vc), aPast, aKvHeads, pointer(y), aWindow, pointer(sk), aScale);
    Near(yc, y, 2e-5, FormatUtf8('attention % rows after %, % heads / % KV heads ' +
      'of %, % per block, % splits, window %, scale %, F16 %, decode %, sinks %',
      [aRows, aPast, aHeads, aKvHeads, aHeadDim, aHeadBlock, aSplits, aWindow, aScale,
      aF16, aDecode, aSinks]));
  end;

  // pleinputs.comp (Gemma 4 E2B / E4B, slice 8b) against the scalar
  // computation
  procedure PleInputs(aRows, aLayers, aP: PtrInt; aScale: single);
  var
    proj, w, tok, got, want: TSingleDynArray;
    bp, bw, bl: TInferVkBuffer;
    push: TPlePush;
    eps, pscale, iscale, a, inv: single;
    s: double;
    t, l, j: PtrInt;
  begin
    Fill(proj, aRows * aLayers * aP, 41 + aP, aScale);
    Fill(w, aP, 42 + aP, 2);
    Fill(tok, aRows * aLayers * aP, 43 + aP, 1);
    eps := 1e-6;
    pscale := 1 / Sqrt(1536);
    iscale := Sqrt(0.5);
    // the CPU's order: times Hidden^-0.5, normed over P, plus the table
    // rows, times 1 / sqrt(2) ([rows, Layers * P] in, [Layers, rows, P] out)
    SetLength(want, length(tok));
    for t := 0 to aRows - 1 do
      for l := 0 to aLayers - 1 do
      begin
        s := 0;
        for j := 0 to aP - 1 do
        begin
          a := proj[(t * aLayers + l) * aP + j] * pscale;
          s := s + a * a;
        end;
        inv := 1 / Sqrt(s / aP + eps);
        for j := 0 to aP - 1 do
        begin
          a := proj[(t * aLayers + l) * aP + j] * pscale;
          want[(l * aRows + t) * aP + j] := (w[j] * (a * inv) +
            tok[(l * aRows + t) * aP + j]) * iscale;
        end;
      end;
    bp := Up(proj);
    bw := Up(w);
    bl := Up(tok);
    try
      push.Rows := aRows;
      push.Layers := aLayers;
      push.P := aP;
      push.Eps := eps;
      push.PScale := pscale;
      push.IScale := iscale;
      fVk.Run(pPle, [bp, bw, bl], @push, aLayers, aRows);
      SetLength(got, length(tok));
      fVk.Download(bl, 0, pointer(got), length(got) * 4);
      Near(got, want, 1e-5, FormatUtf8('pleinputs % rows, % layers, P %, scale %',
        [aRows, aLayers, aP, aScale]));
    finally
      bl.Free;
      bw.Free;
      bp.Free;
    end;
  end;

  // h as the CPU rounds f, a NaN as any NaN
  function SameHalf(h: word; f: single): boolean;
  var
    e: word;
  begin
    e := InferSingleToHalf(f);
    if (e and $7c00 = $7c00) and (e and $3ff <> 0) then
      result := (h and $7c00 = $7c00) and (h and $3ff <> 0)
    else
      result := h = e;
  end;

  // the half floats qkrope.comp stores, bit for bit those of the CPU
  // (InferSingleToHalf: rounded to nearest even) - backlog B25: the Adreno
  // X1-85 rounded toward zero through packHalf2x16
  procedure HalfRounding;
  var
    kk, vv, cs: TSingleDynArray;
    bk, bv, bcs, bkc, bvc: TInferVkBuffer;
    hk, hv: array of word;
    qk: TQkPush;
    i, bad, rne, rtz, differ: PtrInt;
    seed, h, b, n, t: cardinal;
    probe: TInferVkPipeline;
  begin
    // 4096 keys and values: random ones, ties halfway between two halves
    // (normal and subnormal, the lower one even or odd), beyond the largest
    // half, below half the smallest one
    Fill(kk, 4096, 77, 3);
    seed := 5;
    for i := 1024 to 3071 do
    begin
      seed := seed * 1103515245 + 12345;
      h := (seed shr 8) mod $7bff;
      kk[i] := (InferHalfToSingle(word(h)) + InferHalfToSingle(word(h + 1))) / 2;
      if seed and $80000000 <> 0 then
        kk[i] := -kk[i];
    end;
    kk[3072] := 65520; // halfway beyond the largest half: infinity
    kk[3073] := -1e6;
    kk[3074] := 2.9e-8; // below half the smallest subnormal: zero
    kk[3075] := -3e-8; // above it: the smallest subnormal
    kk[3076] := 0;
    // both infinities, a NaN with a payload, minus zero - as bits, on the
    // keys only: the values are multiplied by the value norm factor (1 here),
    // and a driver need not keep a special value through it
    PCardinal(@kk[3077])^ := $7f800000;
    PCardinal(@kk[3078])^ := $ff800000;
    PCardinal(@kk[3079])^ := $ffc12345;
    PCardinal(@kk[3080])^ := $80000000;
    SetLength(vv, 4096);
    for i := 0 to 4095 do
      vv[i] := kk[4095 - i];
    for i := 3077 to 3080 do
      vv[4095 - i] := 1.5;
    SetLength(cs, 64);
    bk := nil;
    bv := nil;
    bcs := nil;
    bkc := nil;
    bvc := nil;
    try
      bk := Up(kk);
      bv := Up(vv);
      bcs := Up(cs);
      bkc := TInferVkBuffer.Create(fVk, 4096 * 2, true);
      bvc := TInferVkBuffer.Create(fVk, 4096 * 2, true);
      // 64 rows of one KV head of 64, stored as they are: no norm, no rotary
      // positions, no value norm, no query head
      qk.Rows := 64;
      qk.Heads := 0;
      qk.KvHeads := 1;
      qk.HeadDim := 64;
      qk.Past := 0;
      qk.Eps := 1e-6;
      qk.Norm := 0;
      qk.Rope := 0;
      qk.Rot := 0;
      qk.VNorm := 0;
      fVk.Run(pQk16, [bk, bk, bv, bcs, bcs, bcs, bkc, bvc], @qk, 1, 64);
      SetLength(hk, 4096);
      SetLength(hv, 4096);
      fVk.Download(bkc, 0, pointer(hk), 4096 * 2);
      fVk.Download(bvc, 0, pointer(hv), 4096 * 2);
      bad := 0;
      for i := 0 to 4095 do
      begin
        if not SameHalf(hk[i], kk[i]) then
          inc(bad);
        if not SameHalf(hv[i], vv[i]) then
          inc(bad);
      end;
      CheckUtf8(bad = 0, 'cache halves rounded as on the CPU: % of 8192 otherwise',
        [bad]);
      // how the driver rounds in packHalf2x16, reported (halfprobe.comp): the
      // Adreno X1-85 truncated (backlog B25)
      probe := TInferVkPipeline.Create(fVk, @SPV_HALFPROBE, length(SPV_HALFPROBE), 2, 4);
      try
        n := 2048;
        fVk.Run(probe, [bk, bkc], @n, (n + 127) div 128);
        fVk.Download(bkc, 0, pointer(hk), 4096 * 2);
      finally
        probe.Free;
      end;
      // over the normal halves where the two roundings differ
      differ := 0;
      rne := 0;
      rtz := 0;
      for i := 0 to 4095 do
      begin
        b := PCardinal(@kk[i])^;
        if (((b shr 23) and $ff) <= 112) or (((b shr 23) and $ff) >= 143) then
          continue;
        // truncated: the low 13 bits of the mantissa dropped
        t := ((b shr 16) and $8000) or ((((b shr 23) and $ff) - 112) shl 10) or
          ((b and $7fffff) shr 13);
        if t = InferSingleToHalf(kk[i]) then
          continue;
        inc(differ);
        if hk[i] = InferSingleToHalf(kk[i]) then
          inc(rne);
        if hk[i] = t then
          inc(rtz);
      end;
      AddConsole('% packHalf2x16: of % values where the roundings differ, % ' +
        'rounded to nearest even, % truncated', [fVk.DeviceName, differ, rne, rtz]);
    finally
      bvc.Free;
      bkc.Free;
      bcs.Free;
      bv.Free;
      bk.Free;
    end;
  end;

  procedure GeGluAndScale(aCount: PtrInt);
  var
    g, u, u2, gc: TSingleDynArray;
    bg, bu: TInferVkBuffer;
    n: array[0..1] of cardinal; // the count, the offset of the up values
    sp: TScalePush;
    i: PtrInt;
  begin
    Fill(g, aCount, 25, 6);
    Fill(u, aCount, 26, 2);
    g[0] := 30; // tanh 1 beyond 20 on the CPU
    g[1] := -30;
    bg := Up(g);
    bu := Up(u);
    try
      n[0] := aCount;
      n[1] := 0;
      fVk.Run(pGeGlu, [bg, bu], @n, (aCount + 127) div 128);
      SetLength(gc, aCount);
      fVk.Download(bg, 0, pointer(gc), aCount * 4);
      ref.GeluTanhGlu(pointer(g), pointer(u), aCount);
      Near(gc, g, 1e-5, FormatUtf8('geglu %', [aCount]));
      sp.N := aCount;
      sp.S := 0.37;
      fVk.Run(pScale, [bg], @sp, (aCount + 127) div 128);
      fVk.Download(bg, 0, pointer(gc), aCount * 4);
      for i := 0 to aCount - 1 do
        g[i] := g[i] * sp.S;
      Near(gc, g, 1e-6, FormatUtf8('scale %', [aCount]));
    finally
      bu.Free;
      bg.Free;
    end;
    // the up values from an offset on (the per-layer inputs of one layer of
    // Gemma 4 E2B / E4B, slice 8b): those before it and after the count
    // never read - they would make the result huge
    Fill(g, aCount, 27, 6);
    SetLength(u2, aCount + 37 + 5);
    for i := 0 to high(u2) do
      u2[i] := 1e30;
    for i := 0 to aCount - 1 do
      u2[37 + i] := u[i];
    // and 3 values beyond the count, which stay as they are
    SetLength(g, aCount + 3);
    g[aCount] := 11;
    g[aCount + 1] := 12;
    g[aCount + 2] := 13;
    bg := Up(g);
    bu := Up(u2);
    try
      n[0] := aCount;
      n[1] := 37;
      fVk.Run(pGeGlu, [bg, bu], @n, (aCount + 127) div 128);
      SetLength(gc, aCount + 3);
      fVk.Download(bg, 0, pointer(gc), (aCount + 3) * 4);
      Check((gc[aCount] = 11) and (gc[aCount + 1] = 12) and (gc[aCount + 2] = 13),
        'geglu from an offset: nothing written beyond the count');
      SetLength(gc, aCount);
      SetLength(g, aCount);
      ref.GeluTanhGlu(pointer(g), pointer(u), aCount);
      Near(gc, g, 1e-5, FormatUtf8('geglu % from offset 37', [aCount]));
    finally
      bu.Free;
      bg.Free;
    end;
  end;

begin
  if not HasDevice then
    exit;
  ref := TInferCpuBackend.Create;
  pQk := TInferVkPipeline.Create(fVk, @SPV_QKROPE, length(SPV_QKROPE), 8,
    SizeOf(TQkPush));
  pQk16 := TInferVkPipeline.Create(fVk, @SPV_QKROPE_F16, length(SPV_QKROPE_F16), 8,
    SizeOf(TQkPush));
  pAtt := TInferVkPipeline.Create(fVk, @SPV_ATTENTION, length(SPV_ATTENTION), 6,
    SizeOf(TAttPush));
  pAtt16 := TInferVkPipeline.Create(fVk, @SPV_ATTENTION_F16, length(SPV_ATTENTION_F16),
    6, SizeOf(TAttPush));
  pAtt512 := TInferVkPipeline.Create(fVk, @SPV_ATTENTION512, length(SPV_ATTENTION512),
    6, SizeOf(TAttPush));
  pAtt512_16 := TInferVkPipeline.Create(fVk, @SPV_ATTENTION512_F16,
    length(SPV_ATTENTION512_F16), 6, SizeOf(TAttPush));
  pMerge := TInferVkPipeline.Create(fVk, @SPV_ATTNMERGE, length(SPV_ATTNMERGE), 3,
    SizeOf(TMergePush));
  pGeGlu := TInferVkPipeline.Create(fVk, @SPV_GEGLU, length(SPV_GEGLU), 2, 8);
  pScale := TInferVkPipeline.Create(fVk, @SPV_SCALE, length(SPV_SCALE), 1,
    SizeOf(TScalePush));
  // attndec.comp -DFAST where TQwen3Vulkan runs it: NVIDIA, subgroups of 32
  // with arithmetic in compute shaders (TInferVulkanBackend.SubgroupLinear)
  pDec2 := nil;
  pDec2_16 := nil;
  if (fVk.VendorId = $10DE) and (fVk.SubgroupSize = 32) and
     (fVk.ApiVersion >= VK_API_VERSION_1_1) and
     (fVk.SubgroupStages and VK_SHADER_STAGE_COMPUTE_BIT <> 0) and
     (fVk.SubgroupOperations and (VK_SUBGROUP_FEATURE_BASIC_BIT or
       VK_SUBGROUP_FEATURE_ARITHMETIC_BIT or VK_SUBGROUP_FEATURE_CLUSTERED_BIT) =
       VK_SUBGROUP_FEATURE_BASIC_BIT or VK_SUBGROUP_FEATURE_ARITHMETIC_BIT or
       VK_SUBGROUP_FEATURE_CLUSTERED_BIT) then
  begin
    pDec2 := TInferVkPipeline.Create(fVk, @SPV_ATTNDEC2, length(SPV_ATTNDEC2), 6,
      SizeOf(TAttPush));
    pDec2_16 := TInferVkPipeline.Create(fVk, @SPV_ATTNDEC2_F16,
      length(SPV_ATTNDEC2_F16), 6, SizeOf(TAttPush));
  end;
  pPle := TInferVkPipeline.Create(fVk, @SPV_PLEINPUTS, length(SPV_PLEINPUTS), 3,
    SizeOf(TPlePush));
  try
    HalfRounding;
    GeGluAndScale(100003);
    // the per-layer inputs of Gemma 4 E2B / E4B (slice 8b): P = 256 as there
    // (every lane takes two values), of 35 layers; a small projection where
    // eps counts; P = 8 as the tiny model
    PleInputs(3, 2, 256, 1e-3);
    PleInputs(5, 35, 256, 2);
    PleInputs(2, 3, 8, 1);
    // heads of 512: 16 of 2 KV heads, K=V and a quarter rotating, as the full
    // layers of the 26B-A4B; one KV head of 4 with the value norm
    AttentionCase(7, 16, 2, 512, 0, 4, 1, 128, 0, true, true, 1, false);
    AttentionCase(1, 16, 2, 512, 300, 4, 5, 128, 0, true, true, 1, false);
    AttentionCase(3, 4, 1, 512, 20, 4, 2, 0, 0, true, false, 1, false);
    AttentionCase(7, 16, 2, 512, 0, 4, 1, 128, 0, true, true, 1, true);
    AttentionCase(1, 16, 2, 512, 300, 4, 5, 128, 0, true, true, 1, true);
    // heads of 512 in blocks of 2 heads times 2 rows; with a window, a
    // prompt and a decoded token in ranges
    AttentionCase(5, 4, 1, 512, 20, 2, 1, 128, 0, true, false, 1, false);
    AttentionCase(5, 16, 2, 512, 40, 4, 1, 128, 16, true, true, 1, true);
    AttentionCase(1, 16, 2, 512, 300, 4, 3, 128, 64, true, true, 1, false);
    // heads of 256 with a window (the sliding layers), the value norm
    AttentionCase(5, 16, 8, 256, 40, 2, 1, 0, 16, true, false, 1, false);
    AttentionCase(1, 16, 8, 256, 300, 2, 4, 0, 64, true, false, 1, true);
    // a head of 384, a scale of its own
    AttentionCase(2, 4, 4, 384, 5, 1, 1, 0, 0, false, false, 0.3, false);
    // the plain heads as before (vnorm 0, scale 0)
    AttentionCase(3, 8, 2, 128, 20, 4, 2, 0, 0, false, false, 0, true);
    // B22 2e: attnmerge.comp over more ranges than its chunk of weights (1024):
    // 2,200 keys in 1,100 ranges of 2, with sinks
    AttentionCase(1, 16, 8, 128, 2199, 2, 1100, 0, 0, false, false, 0, false, false,
      true);
    // attndec.comp -DFAST: one range, five, 256 over 301 keys (105 empty), a
    // head of 64 (lanes 16-31 idle, the row after the last key NaN), GQA 1,
    // a window, sinks (one range, several), the merge in two chunks
    if pDec2 <> nil then
    begin
      AttentionCase(1, 16, 8, 128, 300, 2, 1, 0, 0, false, false, 0, false, true);
      AttentionCase(1, 16, 8, 128, 300, 2, 5, 0, 0, false, false, 0, true, true);
      AttentionCase(1, 16, 8, 128, 300, 2, 256, 0, 0, false, false, 0, true, true);
      AttentionCase(1, 16, 8, 64, 300, 2, 5, 0, 0, false, false, 0, false, true);
      AttentionCase(1, 8, 8, 128, 300, 1, 7, 0, 0, false, false, 0, true, true);
      AttentionCase(1, 16, 8, 128, 300, 2, 5, 0, 64, false, false, 0, true, true,
        true);
      AttentionCase(1, 16, 8, 128, 300, 2, 1, 0, 0, false, false, 0, false, true,
        true);
      AttentionCase(1, 16, 8, 128, 2199, 2, 1100, 0, 0, false, false, 0, true, true,
        true);
    end;
  finally
    pDec2_16.Free;
    pDec2.Free;
    pPle.Free;
    pScale.Free;
    pGeGlu.Free;
    pMerge.Free;
    pAtt512_16.Free;
    pAtt512.Free;
    pAtt16.Free;
    pAtt.Free;
    pQk16.Free;
    pQk.Free;
    ref.Free;
  end;
end;

procedure TTestInferVulkan.Gemma4MatchesCpu;
const
  PROMPT = 300; // more than one chunk of the device forward pass (256)
  /// the relative error of the F32 logits: a cache of floats, of half floats
  // (measured 2026-11-13 on the RTX 5090 up to 9.5e-3: the keys of 16 and 32
  // values in half floats, the softcap of 3 steep around the logits)
  TOL: array[boolean] of double = (1e-4, 1.5e-2);
  /// the logit cosine of Q8_0 against the CPU, which computes with Q8_0
  // activations: a prompt (and a branch) over all its rows, one decode step
  // over the 96 logits of a row - measured 2026-11-13 down to 0.985 and 0.956
  QCOS: array[boolean] of double = (0.975, 0.94);
  NAMES: array[0..12] of RawUtf8 = ('F32', 'F32 KvF16', 'Q8_0 at load', 'dense F32',
    'BF16 GGUF', 'Q8_0 GGUF', 'dense Q8_0 GGUF', 'a head of 44 GGUF',
    'narrow full layers', 'narrow NoRope', 'no sandwich norm', 'experts only',
    'gate/up of 850 bytes GGUF');
var
  dir: TFileName;
  gpu: TInferVulkanBackend;
  ref: TInferCpuFastBackend;
  model: TDecoderModel;
  dev: TQwen3Vulkan;
  c1, c3: TQwen3Context;
  c2, c4: TQwen3VkContext;
  ids: TIntegerDynArray;
  l1, l2, l3: TSingleDynArray;
  i, k, v: PtrInt;
  seed: cardinal;
  e: double;
  cmp: TInferCompare;
  id: integer;
  quant: boolean;
  slice: Int64;
begin
  if not HasDevice then
    exit;
  dir := FindInferRefDir('tiny-gemma4');
  if CheckFailed(dir <> '', 'tiny-gemma4 found') then
    exit;
  // 0, 1: tiny-gemma4 (sliding layers with a window of 5 and heads of 16, full
  // ones with heads of 32, K=V and a quarter rotating, the dense block beside
  // 8 experts, the layer scalars, the softcap) in F32, the cache in floats and
  // in half floats - the experts of a layer one widened tensor, gate and up
  // rows of an expert after each other: routed on the device; 2: Q8_0 at load
  // (each expert its own buffer: routed on the host); 3: the dense model (K
  // and V apart); 4..6: the tiny GGUF files of D6d (the experts one tensor per
  // layer as well); 7: full layers with heads of 44 values, 15 pairs of them
  // rotating; 8: full layers of 16 narrower than the sliding ones of 32 (and
  // than the first rotary set); layouts no published model has (backlog point
  // 9): 9 those full layers without rotary positions, 10 no norm of the
  // attention output, 11 experts alone in every block, 12 gate and up of an
  // expert in Q8_0 no whole number of words (hidden 32, 25 rows: 850 bytes;
  // down in BF16) - one buffer per expert, not one tensor at offsets
  for k := 0 to high(NAMES) do
  begin
    gpu := TInferVulkanBackend.Create;
    ref := TInferCpuFastBackend.Create;
    model := nil;
    dev := nil;
    c1 := nil;
    c2 := nil;
    c3 := nil;
    c4 := nil;
    try
      case k of
        2:
          model := NewDecoderModel(dir, ref, idtQ8_0);
        3:
          model := NewDecoderModel(MakePath([dir, 'dense']), ref);
        4:
          model := NewDecoderModelFromGguf(MakePath([dir, 'gguf', 'bf16.gguf']), ref);
        5:
          model := NewDecoderModelFromGguf(MakePath([dir, 'gguf', 'q8_0.gguf']), ref);
        6:
          model := NewDecoderModelFromGguf(MakePath([dir, 'gguf', 'dense-q8_0.gguf']),
            ref);
        7:
          model := NewDecoderModelFromGguf(MakePath([dir, 'gguf', 'rope44.gguf']),
            ref);
        8:
          model := NewDecoderModel(MakePath([dir, 'narrow']), ref);
        9:
          model := Gemma4VariantModel(MakePath([dir, 'narrow']), ref, gvNoRope);
        10:
          model := Gemma4VariantModel(dir, ref, gvNoSandwich);
        11:
          model := Gemma4VariantModel(dir, ref, gvExpertsOnly);
        12:
          model := NewDecoderModelFromGguf(MakePath([dir, 'gguf', 'gateup-odd.gguf']),
            ref);
      else
        model := NewDecoderModel(dir, ref);
      end;
      CheckUtf8(model.Extras * DECODER_EXTRAS_GEMMA4 = model.Extras,
        '% Gemma 4 extras', [NAMES[k]]);
      CheckUtf8((dxDenseMoe in model.Extras) = (k in [0, 1, 2, 4, 5, 7..10, 12]),
        '% experts beside the dense block', [NAMES[k]]);
      v := model.Config.VocabSize;
      SetLength(ids, PROMPT);
      seed := 31 + k;
      for i := 0 to PROMPT - 1 do
      begin
        seed := seed * 1103515245 + 12345;
        ids[i] := 3 + PtrInt(seed shr 16) mod (v - 4);
      end;
      // the CPU computes Q8_0 matrices with Q8_0 activations, the device in
      // float: compared by cosine
      quant := k in [2, 5, 6, 12];
      dev := TQwen3Vulkan.Create(model, gpu);
      dev.KvF16 := k = 1;
      // the experts chosen on the host in batches of 53 sets: after the router
      // a batch begins, fill0 takes 1 set and each of the 8 experts 6 (room
      // for 10 checked; their inputs not converted to half floats, which
      // would add 2 where the device has matrix units) - the last one ends at
      // 49, 4 sets to spare before the rest of the layer (Codex review: it
      // needs its own NeedRoom; without both room checks after the experts
      // the batch overflows)
      if k = 2 then
      begin
        gpu.Vulkan.BatchMaxSets := 53;
        gpu.UseCmHalf := false;
      end;
      // gate and up one buffer: bound at offsets, so a slice of the experts
      // a multiple of the device's offset alignment (the Q8_0 GGUF: 2176
      // bytes)
      slice := 0;
      if model.Config.Experts > 0 then
        slice := Int64(model.Config.ExpertIntermediate) *
          (model.Config.Hidden div INFER_DTYPE_BLOCK[model.Layers[0].ExpertGate[0].DType]) *
          INFER_DTYPE_SIZE[model.Layers[0].ExpertGate[0].DType];
      CheckUtf8(dev.DeviceRoutable = ((k in [0, 1, 4, 5, 7..11]) and
        (slice mod MaxPtrInt(fVk.MinStorageAlignment, 4) = 0)),
        '% routable on the device: % (slices of %, alignment %)',
        [NAMES[k], dev.DeviceRoutable, slice, fVk.MinStorageAlignment]);
      if k = 12 then
        for i := 0 to model.Config.Layers - 1 do
          CheckUtf8(dev.ExpertBuffers(i) = model.Config.Experts,
            '% layer %: % buffers of gate rows for % experts',
            [NAMES[k], i, dev.ExpertBuffers(i), model.Config.Experts]);
      c1 := model.NewContext;
      c2 := dev.NewContext;
      SetLength(l1, PROMPT * v);
      SetLength(l2, PROMPT * v);
      SetLength(l3, v);
      model.Forward(c1, pointer(ids), PROMPT, pointer(l1), true);
      dev.Forward(c2, pointer(ids), PROMPT, pointer(l2), true);
      if quant then
      begin
        cmp := InferCompare(pointer(l2), pointer(l1), PROMPT * v, 0.5, 0.5);
        AddConsole(FormatString('Gemma 4 % prompt: %', [NAMES[k], InferCompareText(cmp)]));
        CheckUtf8((cmp.NonFinite = 0) and (cmp.Cosine >= QCOS[false]),
          'Gemma 4 % prompt logits: %', [NAMES[k], InferCompareText(cmp)]);
      end
      else
      begin
        e := RelError(pointer(l2), pointer(l1), PROMPT * v);
        CheckUtf8(e <= TOL[dev.KvF16], 'Gemma 4 % prompt logits: relative error %',
          [NAMES[k], e]);
      end;
      // decoding: one batch per token (c2) against the same with the device's
      // choice of the experts read back and compared with the host's in every
      // layer (c4, the same prompt first) - one range and ranges of 64 keys
      c4 := dev.NewContext;
      dev.Forward(c4, pointer(ids), PROMPT, nil);
      dev.CheckRoute := false;
      for i := 0 to 5 do
      begin
        id := ids[i];
        dev.SplitKeys := (i and 1) * 64;
        model.Forward(c1, @id, 1, pointer(l1));
        dev.CheckRoute := true; // submits in every layer with experts
        dev.Forward(c4, @id, 1, pointer(l3));
        dev.CheckRoute := false;
        dev.Forward(c2, @id, 1, pointer(l2));
        CheckUtf8(CompareMem(pointer(l2), pointer(l3), v * 4),
          'Gemma 4 % decode step %: one batch the bits of the checked one',
          [NAMES[k], i]);
        if quant then
        begin
          cmp := InferCompare(pointer(l2), pointer(l1), v, 0.5, 0.5);
          CheckUtf8((cmp.NonFinite = 0) and (cmp.Cosine >= QCOS[true]),
            'Gemma 4 % decode step %: %', [NAMES[k], i, InferCompareText(cmp)]);
        end
        else
        begin
          e := RelError(pointer(l2), pointer(l1), v);
          CheckUtf8(e <= TOL[dev.KvF16], 'Gemma 4 % decode step %: relative error %',
            [NAMES[k], i, e]);
        end;
      end;
      if dev.DeviceRoutable then
        CheckUtf8((dev.RouteChecks > 0) and (dev.RouteMismatches = 0) and
          (dev.RouteMaxDiff <= 1e-6), 'Gemma 4 % route on the device: % of % rows ' +
          'otherwise, weights within %', [NAMES[k], dev.RouteMismatches,
          dev.RouteChecks, dev.RouteMaxDiff]);
      // back to 3 tokens, far behind the window of 5: the device keeps every
      // row, the CPU computes the branch afresh
      c2.Truncate(3);
      SetLength(l1, 20 * v);
      SetLength(l2, 20 * v);
      dev.Forward(c2, @ids[100], 20, pointer(l2), true);
      c3 := model.NewContext;
      model.Forward(c3, pointer(ids), 3, nil);
      model.Forward(c3, @ids[100], 20, pointer(l1), true);
      if quant then
      begin
        cmp := InferCompare(pointer(l2), pointer(l1), 20 * v, 0.5, 0.5);
        CheckUtf8((cmp.NonFinite = 0) and (cmp.Cosine >= QCOS[false]),
          'Gemma 4 % branch at 3: %', [NAMES[k], InferCompareText(cmp)]);
      end
      else
      begin
        e := RelError(pointer(l2), pointer(l1), 20 * v);
        CheckUtf8(e <= TOL[dev.KvF16], 'Gemma 4 % branch at 3: relative error %',
          [NAMES[k], e]);
      end;
    finally
      c4.Free;
      c3.Free;
      c2.Free;
      c1.Free;
      dev.Free;
      model.Free;
      ref.Free;
      gpu.Free;
    end;
  end;
end;

procedure TTestInferVulkan.Gemma4SharedTail;
const
  LEN = 60;
  SUBS: array[0..4] of RawUtf8 = ('ple', 'ple', 'ple32', 'ple-k', 'ple');
  NAMES: array[0..4] of RawUtf8 = ('ple', 'ple KvF16', 'ple32', 'ple-k',
    'ple split keys');
  CHUNKS: array[0..2] of array[0..3] of integer = (
    (100, 100, 100, 100), (3, 9, 1, 20), (13, 2, 13, 2));
  /// the last row through the tail alone against the same row of all rows:
  // other kernels for one row - measured up to 6.4e-7 (Adreno X1-85)
  TAILTOL = 1e-5;
  /// against the CPU (its tail for the last row alone too, a cache of
  // floats): of single rows, a cache of half floats measured up to 0.018
  // (Adreno X1-85; the device without the tail as far off)
  TOL: array[boolean] of double = (1e-4, 3e-2);
var
  dir: TFileName;
  gpu: TInferVulkanBackend;
  ref: TInferCpuFastBackend;
  model: TDecoderModel;
  dev: TQwen3Vulkan;
  ctx: array[0..2] of TQwen3Context;
  cpu: TQwen3Context;
  seq: TIntegerDynArray;
  wide, one, two, cl: TSingleDynArray;
  step: array[0..2] of TSingleDynArray;
  k, c, i, j, p, v, chunk: PtrInt;
  seed: cardinal;
  worst, worstCpu, e: double;
  same, rows: boolean;
  id: integer;
begin
  if not HasDevice then
    exit;
  dir := FindInferRefDir('tiny-gemma4');
  if CheckFailed(dir <> '', 'tiny-gemma4 found') then
    exit;
  for k := 0 to high(SUBS) do
  begin
    gpu := TInferVulkanBackend.Create;
    ref := TInferCpuFastBackend.Create;
    model := nil;
    dev := nil;
    cpu := nil;
    FillCharFast(ctx, SizeOf(ctx), 0);
    try
      model := NewDecoderModel(MakePath([dir, SUBS[k]]), ref);
      dev := TQwen3Vulkan.Create(model, gpu);
      dev.KvF16 := k = 1;
      // more key ranges in the tail than in any layer before it: few groups
      // (the rows of the front share them), short ranges, no decode kernel -
      // fPart sized for the row of the tail, not the rows of the chunk
      if k = 4 then
      begin
        dev.UseDecodeAttention := false;
        dev.SplitKeys := 4;
        dev.SplitGroups := 4;
      end;
      // small batches: the copies of the tail between flushed ones
      if k = 2 then
        gpu.Vulkan.BatchMaxSets := 33;
      v := model.Config.VocabSize;
      SetLength(seq, LEN);
      seed := 71 + k;
      for i := 0 to LEN - 1 do
      begin
        seed := seed * 1103515245 + 12345;
        seq[i] := 3 + PtrInt(seed shr 16) mod (v - 4);
      end;
      SetLength(one, v);
      SetLength(two, v);
      SetLength(cl, v);
      for c := 0 to high(CHUNKS) do
      begin
        // 0: every row's logits (the whole tail), 1: the last row's (the
        // tail for it alone), 2: none but in the last chunk (no tail before)
        for j := 0 to 2 do
        begin
          FreeAndNil(ctx[j]);
          ctx[j] := dev.NewContext;
        end;
        FreeAndNil(cpu);
        cpu := model.NewContext;
        worst := 0;
        worstCpu := 0;
        same := true;
        rows := true;
        p := 0;
        i := 0;
        while p < LEN do
        begin
          chunk := MinPtrInt(CHUNKS[c][i and 3], LEN - p);
          inc(i);
          SetLength(wide, chunk * v);
          dev.Forward(ctx[0], @seq[p], chunk, pointer(wide), true);
          dev.Forward(ctx[1], @seq[p], chunk, pointer(one));
          model.Forward(cpu, @seq[p], chunk, pointer(cl));
          if p + chunk < LEN then
            dev.Forward(ctx[2], @seq[p], chunk, nil)
          else
          begin
            dev.Forward(ctx[2], @seq[p], chunk, pointer(two));
            same := same and CompareMem(pointer(two), pointer(one), v * 4);
          end;
          e := RelError(pointer(one), @wide[(chunk - 1) * v], v);
          if e > worst then
            worst := e;
          e := RelError(pointer(one), pointer(cl), v);
          if e > worstCpu then
            worstCpu := e;
          // a chunk of one row is a decode step: nothing to leave out
          if chunk > 1 then
            rows := rows and (ctx[0].TailRows = chunk) and (ctx[1].TailRows = 1) and
              ((ctx[2].TailRows = 0) = (p + chunk < LEN));
          inc(p, chunk);
        end;
        AddConsole(FormatString('Gemma 4 % chunks of %: tail % CPU %',
          [NAMES[k], CHUNKS[c][0], worst, worstCpu]));
        CheckUtf8(worst <= TAILTOL, 'Gemma 4 % chunks of %: the last row as of ' +
          'every row: relative error %', [NAMES[k], CHUNKS[c][0], worst]);
        CheckUtf8(worstCpu <= TOL[dev.KvF16], 'Gemma 4 % chunks of %: against ' +
          'the CPU: relative error %', [NAMES[k], CHUNKS[c][0], worstCpu]);
        CheckUtf8(same, 'Gemma 4 % chunks of %: the tail skipped before',
          [NAMES[k], CHUNKS[c][0]]);
        CheckUtf8(rows, 'Gemma 4 % chunks of %: the rows of the tail',
          [NAMES[k], CHUNKS[c][0]]);
        // the caches alike: three decode steps on each, the same bits
        for j := 0 to 2 do
          SetLength(step[j], 3 * v);
        for i := 0 to 2 do
        begin
          id := 3 + i * 11;
          for j := 0 to 2 do
            dev.Forward(ctx[j], @id, 1, @step[j][i * v]);
        end;
        CheckUtf8(CompareMem(pointer(step[1]), pointer(step[0]), 3 * v * 4) and
          CompareMem(pointer(step[2]), pointer(step[0]), 3 * v * 4),
          'Gemma 4 % chunks of %: the caches alike', [NAMES[k], CHUNKS[c][0]]);
      end;
    finally
      cpu.Free;
      for j := 0 to 2 do
        ctx[j].Free;
      dev.Free;
      model.Free;
      ref.Free;
      gpu.Free;
    end;
  end;
end;

procedure TTestInferVulkan.Gemma4SharedTailEmbeds;
const
  LEN = 40;
  CHUNKS: array[0..3] of integer = (3, 9, 1, 20);
  /// the last row through the tail alone against the same row of all rows
  // (as Gemma4SharedTail)
  TAILTOL = 1e-5;
  /// against the CPU, a cache of floats (as Gemma4SharedTail)
  TOL = 1e-4;
var
  dir: TFileName;
  gpu: TInferVulkanBackend;
  ref: TInferCpuFastBackend;
  model: TDecoderModel;
  dev: TQwen3Vulkan;
  ctx: array[0..2] of TQwen3Context;
  cpu: TDecoderContext;
  emb, wide, one: TSingleDynArray;
  normed: array[0..3] of TSingleDynArray;
  h, v, i, j, p, chunk: PtrInt;
  worst, worstCpu, e: double;
  same, rows: boolean;
  tape: TDecoderRouteTape;
begin
  if not HasDevice then
    exit;
  dir := TinyGemma4SharedCopy(2);
  if CheckFailed(dir <> '', 'tiny-gemma4 found') then
    exit;
  gpu := nil;
  ref := nil;
  model := nil;
  dev := nil;
  cpu := nil;
  FillCharFast(ctx, SizeOf(ctx), 0);
  try
    gpu := TInferVulkanBackend.Create;
    ref := TInferCpuFastBackend.Create;
    model := NewDecoderModel(dir, ref);
    CheckEqual(model.SharedTail, model.Config.Layers - 2, 'the shared tail');
    CheckEqual(model.Config.PerLayerInput, 0, 'no per-layer inputs');
    dev := TQwen3Vulkan.Create(model, gpu);
    dev.KvF16 := false;
    h := model.Config.Hidden;
    v := model.Config.VocabSize;
    Fill(emb, LEN * h, 97, 1);
    for j := 0 to 2 do
      ctx[j] := dev.NewDeviceContext;
    cpu := model.NewContext;
    for j := 0 to 3 do
      SetLength(normed[j], h);
    SetLength(one, v);
    worst := 0;
    worstCpu := 0;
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
      dev.ForwardEmbeds(ctx[0], @emb[p * h], chunk, pointer(wide), true,
        pointer(normed[0]));
      dev.ForwardEmbeds(ctx[1], @emb[p * h], chunk, pointer(one), false,
        pointer(normed[1]));
      dev.ForwardEmbeds(ctx[2], @emb[p * h], chunk, nil, false, pointer(normed[2]));
      model.ForwardEmbeds(cpu, @emb[p * h], chunk, nil, false, nil,
        pointer(normed[3]));
      same := same and CompareMem(pointer(normed[2]), pointer(normed[1]), h * 4);
      e := RelError(pointer(normed[1]), pointer(normed[0]), h);
      if e > worst then
        worst := e;
      e := RelError(pointer(normed[1]), pointer(normed[3]), h);
      if e > worstCpu then
        worstCpu := e;
      if chunk > 1 then
        rows := rows and (ctx[0].TailRows = chunk) and (ctx[1].TailRows = 1) and
          (ctx[2].TailRows = 1) and (cpu.TailRows = 1);
      inc(p, chunk);
    end;
    AddConsole(FormatString('Gemma 4 normed rows: tail % CPU %', [worst, worstCpu]));
    CheckUtf8(worst <= TAILTOL, 'the normed row as of every row: relative ' +
      'error %', [worst]);
    CheckUtf8(worstCpu <= TOL, 'the normed row against the CPU: relative ' +
      'error %', [worstCpu]);
    Check(same, 'the normed row without the head');
    Check(rows, 'the rows of the tail');
    // a RouteTape follows every row: the CPU's choice of three rows in every
    // layer replayed on the device - all of it taken, the tail not pruned
    FreeAndNil(cpu);
    cpu := model.NewContext;
    FreeAndNil(ctx[0]);
    ctx[0] := dev.NewDeviceContext;
    SetLength(wide, v);
    tape := TDecoderRouteTape.Create;
    try
      model.RouteTape := tape;
      tape.Mode := drmRecord;
      model.ForwardEmbeds(cpu, pointer(emb), 3, pointer(wide));
      CheckEqual(tape.Pending, 3 * model.Config.Layers, 'recorded on the CPU');
      tape.Mode := drmReplay;
      dev.ForwardEmbeds(ctx[0], pointer(emb), 3, pointer(one));
      CheckUtf8((tape.Pending = 0) and (ctx[0].TailRows = 3), 'a route tape: ' +
        '% left, tail %', [tape.Pending, ctx[0].TailRows]);
      e := RelError(pointer(one), pointer(wide), v);
      CheckUtf8(e <= TOL, 'a route tape against the CPU: relative error %', [e]);
    finally
      model.RouteTape := nil;
      tape.Free;
    end;
  finally
    cpu.Free;
    for j := 0 to 2 do
      ctx[j].Free;
    dev.Free;
    model.Free;
    ref.Free;
    gpu.Free;
    Check(TinyGemma4SharedDelete(dir), 'the temporary copy deleted');
  end;
end;

procedure TTestInferVulkan.Gemma4PerLayerMatchesCpu;
const
  PROMPT = 300; // more than one chunk of the device forward pass (256)
  /// the relative error of the F32 logits: a cache of floats, of half floats
  // (as Gemma4MatchesCpu)
  TOL: array[boolean] of double = (1e-4, 1.5e-2);
  /// the logit cosine of Q8_0 / Q4_0 against the CPU, which computes with
  // Q8_0 activations: a prompt (and a branch) over all its rows, one decode
  // step over the 96 logits of a row - measured 2026-12-02 down to 0.951 and
  // 0.876 (Adreno X1-85): the tiny random weights with the norms over P = 32
  // lose much to the activations of the CPU, which is farther from the F32
  // model than the device (checked below)
  QCOS: array[boolean] of double = (0.94, 0.85);
  /// a decode step of Q8_0 / Q4_0 against the CPU: its 96 logits scatter
  // with the position (measured down to 0.678 at 335 tokens) - the device
  // is held to its own prefill instead (DTOL)
  DCOS = 0.5;
  /// a decode step against the prefill of the same tokens on the device
  // (both float activations, other kernels; the prefill without the grown
  // cache)
  DTOL = 2e-3;
  /// one decode step against the CPU: a cache of half floats gives a row of
  // 96 logits more than the 300 of a prompt (measured 0.049 at 321 tokens,
  // the prompt within TOL) - DTOL holds that path to its prefill
  STEPTOL: array[boolean] of double = (1e-4, 6e-2);
  NAMES: array[0..8] of RawUtf8 = ('ple F32', 'ple F32 KvF16', 'ple32 F32',
    'ple-k F32', 'ple BF16 GGUF', 'ple32 Q8_0 GGUF', 'ple32 Q4_0 GGUF',
    'ple32 Q8_0 at load', 'ple32 Q4_0 at load');
var
  dir: TFileName;
  gpu: TInferVulkanBackend;
  ref: TInferCpuFastBackend;
  model: TDecoderModel;
  dev: TQwen3Vulkan;
  c1, c3: TQwen3Context;
  c2, c4: TQwen3VkContext;
  ids, bad: TIntegerDynArray;
  l1, l2, l3: TSingleDynArray;
  i, k, v: PtrInt;
  seed: cardinal;
  e: double;
  cmp: TInferCompare;
  id: integer;
  quant: boolean;
  why: RawUtf8;
  m32: TDecoderModel;
  l4, steps, pre: TSingleDynArray;
  seq: TIntegerDynArray;
  cd, cc: double;
  coop: boolean;
  pass: PtrInt;
  name: RawUtf8;
  units: Int64;
begin
  if not HasDevice then
    exit;
  dir := FindInferRefDir('tiny-gemma4');
  if CheckFailed(dir <> '', 'tiny-gemma4 found') then
    exit;
  // Gemma 4 E2B / E4B (slice 8b): the per-layer inputs, the layers sharing
  // the cache of an earlier one (the last 3 of 8: sliding ones on layer 3,
  // the full one on 4 - ple-k: other sources), twice as wide feed-forward
  // blocks in those (ple); P = 8 (ple) and 32 (ple32, also quantized)
  // two passes: first without the matrix units of the GPU (backlog B31) with
  // every check, then the quantized variants once more on them (activations
  // as half floats) - without the check of a decode step against a prefill,
  // which holds both to float activations (DTOL; a prefill on the units
  // measured up to 2.1e-2 there on these random weights)
  for pass := 0 to 1 do
  for k := ord(pass = 1) * 5 to high(NAMES) do
  begin
    gpu := TInferVulkanBackend.Create;
    ref := TInferCpuFastBackend.Create;
    model := nil;
    dev := nil;
    c1 := nil;
    c2 := nil;
    c3 := nil;
    c4 := nil;
    try
      coop := gpu.UseCoopMat and (pass = 1);
      if (pass = 1) and not coop then
        continue;
      gpu.UseCoopMat := coop;
      name := NAMES[k];
      if coop then
        name := name + ' on the matrix units';
      case k of
        0, 1:
          model := NewDecoderModel(MakePath([dir, 'ple']), ref);
        2:
          model := NewDecoderModel(MakePath([dir, 'ple32']), ref);
        3:
          model := NewDecoderModel(MakePath([dir, 'ple-k']), ref);
        4:
          model := NewDecoderModelFromGguf(MakePath([dir, 'gguf', 'ple-bf16.gguf']),
            ref);
        5:
          model := NewDecoderModelFromGguf(MakePath([dir, 'gguf', 'ple32-q8_0.gguf']),
            ref);
        6:
          model := NewDecoderModelFromGguf(MakePath([dir, 'gguf', 'ple32-q4_0.gguf']),
            ref);
        7:
          model := NewDecoderModel(MakePath([dir, 'ple32']), ref, idtQ8_0);
      else
        model := NewDecoderModel(MakePath([dir, 'ple32']), ref, idtQ4_0);
      end;
      CheckUtf8((model.Config.PerLayerInput > 0) and
        (model.Config.Spec[model.Config.Layers - 1].KvShare > 0),
        '% per-layer inputs and shared layers', [name]);
      v := model.Config.VocabSize;
      SetLength(ids, PROMPT);
      seed := 61 + k;
      for i := 0 to PROMPT - 1 do
      begin
        seed := seed * 1103515245 + 12345;
        ids[i] := 3 + PtrInt(seed shr 16) mod (v - 4);
      end;
      // the CPU computes Q8_0 / Q4_0 matrices with Q8_0 activations, the
      // device in float: compared by cosine
      quant := k >= 5;
      dev := TQwen3Vulkan.Create(model, gpu);
      dev.KvF16 := k = 1;
      // batches of 33 sets: the rest of a layer with its per-layer input
      // (DENSEMOE_TAIL + PLE_ROOM, 17 sets) submitted ahead when less room is
      // left
      if k = 2 then
        gpu.Vulkan.BatchMaxSets := 33;
      c1 := model.NewContext;
      c2 := dev.NewContext;
      SetLength(l1, PROMPT * v);
      SetLength(l2, PROMPT * v);
      SetLength(l3, v);
      model.Forward(c1, pointer(ids), PROMPT, pointer(l1), true);
      units := gpu.CoopMatLinears;
      dev.Forward(c2, pointer(ids), PROMPT, pointer(l2), true);
      CheckUtf8((gpu.CoopMatLinears > units) = coop, 'Gemma 4 % prompt on the ' +
        'matrix units: %', [name, coop]);
      if quant then
      begin
        cmp := InferCompare(pointer(l2), pointer(l1), PROMPT * v, 0.5, 0.5);
        AddConsole(FormatString('Gemma 4 % prompt: %', [name, InferCompareText(cmp)]));
        CheckUtf8((cmp.NonFinite = 0) and (cmp.Cosine >= QCOS[false]),
          'Gemma 4 % prompt logits: %', [name, InferCompareText(cmp)]);
        // the size too (a cosine misses a factor; measured within 0.3 %)
        CheckUtf8(Abs(cmp.NormActual / cmp.NormReference - 1) <= 0.02,
          'Gemma 4 % prompt logits: norm % against %', [name, cmp.NormActual,
          cmp.NormReference]);
        // the rows on both sides of the chunk border, each on its own
        for i := 255 to 256 do
        begin
          cmp := InferCompare(@l2[i * v], @l1[i * v], v, 0.5, 0.5);
          CheckUtf8((cmp.NonFinite = 0) and (cmp.Cosine >= QCOS[true]) and
            (Abs(cmp.NormActual / cmp.NormReference - 1) <= 0.1),
            'Gemma 4 % prompt row %: %', [name, i, InferCompareText(cmp)]);
        end;
        // against the F32 model on the CPU: the device (float activations) no
        // farther than the CPU (Q8_0 activations) - measured Q8_0 0.959 and
        // 0.937, Q4_0 0.474 both (tiny random weights lose much to Q4_0)
        m32 := NewDecoderModel(MakePath([dir, 'ple32']), ref);
        try
          c3 := m32.NewContext;
          SetLength(l4, PROMPT * v);
          m32.Forward(c3, pointer(ids), PROMPT, pointer(l4), true);
          FreeAndNil(c3);
        finally
          m32.Free;
        end;
        cd := InferCompare(pointer(l2), pointer(l4), PROMPT * v, 0.5, 0.5).Cosine;
        cc := InferCompare(pointer(l1), pointer(l4), PROMPT * v, 0.5, 0.5).Cosine;
        CheckUtf8(cd >= cc - 0.01, 'Gemma 4 % against F32: device % CPU %',
          [name, cd, cc]);
      end
      else
      begin
        e := RelError(pointer(l2), pointer(l1), PROMPT * v);
        CheckUtf8(e <= TOL[dev.KvF16], 'Gemma 4 % prompt logits: relative error %',
          [name, e]);
      end;
      // decoding: one batch per token (c2) against the same after the same
      // prompt in another context (c4)
      c4 := dev.NewContext;
      dev.Forward(c4, pointer(ids), PROMPT, nil);
      // 15 more tokens: 315 of the 320 rows the first chunk allocated, so the
      // decode steps grow the cache (copying the rows of the sources)
      model.Forward(c1, @ids[200], 15, nil);
      dev.Forward(c2, @ids[200], 15, nil);
      dev.Forward(c4, @ids[200], 15, nil);
      for i := 0 to 5 do
      begin
        id := ids[i];
        model.Forward(c1, @id, 1, pointer(l1));
        dev.Forward(c4, @id, 1, pointer(l3));
        dev.Forward(c2, @id, 1, pointer(l2));
        CheckUtf8(CompareMem(pointer(l2), pointer(l3), v * 4),
          'Gemma 4 % decode step %: the bits of another context', [name, i]);
        SetLength(steps, 6 * v);
        MoveFast(l2[0], steps[i * v], v * 4);
        if quant then
        begin
          cmp := InferCompare(pointer(l2), pointer(l1), v, 0.5, 0.5);
          // and its size (a cosine misses a factor): measured within 4 %
          CheckUtf8((cmp.NonFinite = 0) and (cmp.Cosine >= DCOS) and
            (Abs(cmp.NormActual / cmp.NormReference - 1) <= 0.2),
            'Gemma 4 % decode step %: %', [name, i, InferCompareText(cmp)]);
        end
        else
        begin
          e := RelError(pointer(l2), pointer(l1), v);
          CheckUtf8(e <= STEPTOL[dev.KvF16], 'Gemma 4 % decode step %: relative error %',
            [name, i, e]);
        end;
      end;
      // the cache of the device in the format asked for
      CheckUtf8(c2.KvF16 = (k = 1), 'Gemma 4 % cache of half floats: %',
        [name, c2.KvF16]);
      // the same 321 tokens as one prefill in another context of the device,
      // whose cache grew before (330 other tokens, then Reset): it copies no
      // rows - its last 6 rows those of the decode steps, row by row
      if not coop then
      begin
        SetLength(seq, 321);
        MoveFast(ids[0], seq[0], PROMPT * SizeOf(integer));
        MoveFast(ids[200], seq[PROMPT], 15 * SizeOf(integer));
        MoveFast(ids[0], seq[PROMPT + 15], 6 * SizeOf(integer));
        SetLength(pre, 321 * v);
        c3 := dev.NewContext;
        dev.Forward(c3, pointer(ids), PROMPT, nil);
        dev.Forward(c3, @ids[100], 30, nil);
        c3.Reset;
        dev.Forward(c3, pointer(seq), 321, pointer(pre), true);
        FreeAndNil(c3);
        for i := 0 to 5 do
        begin
          e := RelError(@pre[(315 + i) * v], @steps[i * v], v);
          CheckUtf8(e <= DTOL, 'Gemma 4 % decode step % against a prefill: ' +
            'relative error %', [name, i, e]);
        end;
      end;
      // back to 3 tokens, far behind the window of 5: the device keeps every
      // row (the shared layers read those of their source), the CPU computes
      // the branch afresh
      c2.Truncate(3);
      SetLength(l1, 20 * v);
      SetLength(l2, 20 * v);
      dev.Forward(c2, @ids[100], 20, pointer(l2), true);
      c3 := model.NewContext;
      model.Forward(c3, pointer(ids), 3, nil);
      model.Forward(c3, @ids[100], 20, pointer(l1), true);
      if quant then
      begin
        cmp := InferCompare(pointer(l2), pointer(l1), 20 * v, 0.5, 0.5);
        CheckUtf8((cmp.NonFinite = 0) and (cmp.Cosine >= QCOS[false]) and
          (Abs(cmp.NormActual / cmp.NormReference - 1) <= 0.05),
          'Gemma 4 % branch at 3: %', [name, InferCompareText(cmp)]);
      end
      else
      begin
        e := RelError(pointer(l2), pointer(l1), 20 * v);
        CheckUtf8(e <= TOL[dev.KvF16], 'Gemma 4 % branch at 3: relative error %',
          [name, e]);
      end;
    finally
      c4.Free;
      c3.Free;
      c2.Free;
      c1.Free;
      dev.Free;
      model.Free;
      ref.Free;
      gpu.Free;
    end;
  end;
  // a row of the table with an infinite block scale (token 7): every row of
  // a Forward is checked before its first chunk - after 5 tokens, 256 others
  // and token 7 (two chunks) are refused with the cache as it was; 257 clean
  // ones then give the bits of a context that never saw the refused ones
  gpu := TInferVulkanBackend.Create;
  ref := TInferCpuFastBackend.Create;
  model := nil;
  dev := nil;
  c2 := nil;
  c4 := nil;
  try
    model := NewDecoderModelFromGguf(MakePath([dir, 'gguf', 'bad-plescale.gguf']), ref);
    dev := TQwen3Vulkan.Create(model, gpu);
    v := model.Config.VocabSize;
    SetLength(ids, 5 + 257);
    seed := 71;
    for i := 0 to high(ids) do
      repeat
        seed := seed * 1103515245 + 12345;
        ids[i] := 3 + PtrInt(seed shr 16) mod (v - 4);
      until ids[i] <> 7;
    SetLength(bad, 257);
    for i := 0 to 256 do
      bad[i] := ids[5 + i];
    bad[256] := 7;
    c2 := dev.NewContext;
    dev.Forward(c2, pointer(ids), 5, nil);
    why := 'accepted';
    try
      dev.Forward(c2, pointer(bad), 257, nil);
    except
      on E: EInferError do
        why := StringToUtf8(E.Message);
    end;
    CheckUtf8((PosEx('per-layer table', why) > 0) and (c2.Length = 5),
      'token 7 after 256 others: % (length %)', [why, c2.Length]);
    SetLength(l2, v);
    SetLength(l3, v);
    dev.Forward(c2, @ids[5], 257, pointer(l2));
    c4 := dev.NewContext;
    dev.Forward(c4, pointer(ids), 5, nil);
    dev.Forward(c4, @ids[5], 257, pointer(l3));
    Check(CompareMem(pointer(l2), pointer(l3), v * 4),
      'after the refusal: the bits of a clean context');
    // ForwardEmbeds of the device itself: the per-layer inputs need the ids
    SetLength(l1, model.Config.Hidden);
    why := 'accepted';
    try
      dev.ForwardEmbeds(c2, pointer(l1), 1, nil);
    except
      on E: EInferError do
        why := StringToUtf8(E.Message);
    end;
    CheckUtf8((PosEx('token ids', why) > 0) and (c2.Length = 5 + 257),
      'ForwardEmbeds: % (length %)', [why, c2.Length]);
  finally
    c4.Free;
    c2.Free;
    dev.Free;
    model.Free;
    ref.Free;
    gpu.Free;
  end;
end;

procedure TTestInferVulkan.Gemma4OnDevice;
const
  FILES: array[0..6] of RawUtf8 = ('gemma-4-12b-it-q8_0.gguf',
    'gemma-4-26b-a4b-it-q8_0.gguf', 'gemma-4-12b-it-q4_0.gguf',
    'gemma-4-e2b-it-q8_0.gguf', 'gemma-4-e4b-it-q8_0.gguf',
    'gemma-4-e2b-it-q4_0.gguf', 'gemma-4-e4b-it-q4_0.gguf');
  DATASETS: array[0..6] of RawUtf8 = ('gemma4-12b', 'gemma4-26b-a4b',
    'gemma4-12b', 'gemma4-e2b', 'gemma4-e4b', 'gemma4-e2b', 'gemma4-e4b');
  // the Q4_0 files: the QAT checkpoints (other weights than the reference)
  FROMQAT: array[0..6] of boolean = (false, false, true, false, false, true, true);
  // through TNativeLlmClient too (not the 26B-A4B: the CPU test has it)
  VIACLIENT: array[0..6] of boolean = (true, false, true, true, false, true, true);
  // the bounds of the raw text case 0 of the CPU from the same file (D6d):
  // 12B logits cosine 0.9854 and max 6.9, 26B-A4B 0.9953 - the other cases
  // closer; the reference was float32 transformers, the device computes in
  // float from the Q8_0 weights; the 12B Q4_0 (QAT, backlog B2: other
  // weights than the reference) against the CPU on the same file, which
  // quantizes the activations to Q8_0: cosine 0.9927 and max 3.57 at worst
  // (case 2, RTX 5090, CUDA and Vulkan alike)
  // E2B / E4B (8c), measured 2026-12-03 on the RTX 5090 (CUDA and Vulkan
  // alike): Q8_0 against the reference cosine 0.99995 / 0.99983, max 0.84 /
  // 0.81; Q4_0 (QAT) against the CPU 0.99877 / 0.99967, max 1.26 / 0.81
  COS: array[0..6] of double = (0.98, 0.99, 0.99, 0.9995, 0.999, 0.995, 0.998);
  MAXABS: array[0..6] of double = (8, 12, 5, 2, 2, 3, 2.5);
var
  fn, refdir: TFileName;
  gpu: TInferVulkanBackend;
  cpu: TInferCpuFastBackend;
  ref: TInferRefSet;
  model: TDecoderModel;
  dev: TQwen3Vulkan;
  timer: TPrecisionTimer;
  f: PtrInt;
  client: TNativeLlmClient;
  llm: ILlmClient;
begin
  if not HasDevice then
    exit;
  {$ifdef CPU32}
  AddConsole('SKIP Gemma 4 on the device: a 32-bit process');
  exit;
  {$endif CPU32}
  gpu := TInferVulkanBackend.Create;
  cpu := TInferCpuFastBackend.Create;
  model := nil;
  dev := nil;
  try
    for f := 0 to high(FILES) do
    begin
      // large models of their own: only where they were put (not
      // LAI_REQUIRE_MODEL)
      fn := FindVendorModel(Utf8ToString(FILES[f]));
      if fn = '' then
      begin
        AddConsole(FormatString('SKIP Gemma 4 on the device: no vendor/models/%',
          [FILES[f]]));
        continue;
      end;
      refdir := FindInferRefDir(DATASETS[f]);
      if CheckFailed(refdir <> '', Utf8ToString(DATASETS[f] + ' reference found')) then
        continue;
      ref := TInferRefSet.CreateFromFolder(refdir);
      try
        timer.Start;
        model := NewDecoderModelFromGguf(fn, cpu);
        dev := TQwen3Vulkan.Create(model, gpu);
        AddConsole(FormatString('% loaded and on % in % (routed on the device: %)',
          [FILES[f], fVk.DeviceName, timer.Stop, dev.DeviceRoutable]));
        CheckUtf8(dev.DeviceRoutable = (model.Config.Experts > 0),
          '% routed on the device', [FILES[f]]);
        if FROMQAT[f] then
          // QAT: other weights than the float32 reference - against the CPU
          CheckDeviceAgainstCpu(self, model, dev, ref, FormatUtf8('% on the device',
            [FILES[f]]), COS[f], MAXABS[f])
        else
        begin
          model.Device := dev;
          CheckDeviceCases(self, model, ref, FormatUtf8('% on the device', [FILES[f]]),
            COS[f], MAXABS[f]);
          model.Device := nil;
        end;
        FreeAndNil(dev);
        FreeAndNil(model);
      finally
        ref.Free;
      end;
      // the 12B, E2B and E4B through TNativeLlmClient on the device
      if VIACLIENT[f] then
      begin
        timer.Start;
        client := TNativeLlmClient.CreateFromGguf(fn, '', gpu);
        llm := client; // the interface frees the client, and with it its Device
        client.Device := TQwen3Vulkan.Create(client.Model, gpu);
        AddConsole(FormatString('% through the client on the device in %',
          [FILES[f], timer.Stop]));
        CheckGemma4Client(self, client, false);
        llm := nil;
      end;
    end;
  finally
    llm := nil; // the client and its device before the backend they compute with
    if model <> nil then
      model.Device := nil;
    dev.Free;
    model.Free;
    cpu.Free;
    gpu.Free;
  end;
end;

end.
