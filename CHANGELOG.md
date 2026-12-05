# Changelog

Finished work on the native inference engine and its surroundings, newest first. Each entry
keeps its number from the backlog ([docs/backlog.md](docs/backlog.md), which lists only open
items): `Bn` for a backlog item, `Dn` for a slice of phase D (more model families). The full
reports - design, measurements, tests, counterproofs and reviews - are in
[docs/native-inference.md](docs/native-inference.md). Speeds are measured on an
RTX 5090 unless stated otherwise.

## 2026-12

- **2026-12-05 - Documentation in English.** DESIGN.md and the reports under `docs/`
  (`native-inference.md`, `native-embeddings.md`, `distributed-execution.md`, `ideas.md`)
  are translated from German, as are the comments and messages of the scripts and
  `.gitattributes`/`.gitignore`; CONCEPT.md §1 now says the whole repository is English
  except `docs/backlog.md`, the maintainers' working list. Every number, code span, link
  target, table and heading level checked against the German text by a script. The README
  names the native families (gpt-oss, Gemma 4, Qwen3.5, Qwen3.8), JSON-bound answers and
  telemetry where it listed only Qwen.

- **2026-12-05 - MCP: the specification copy brought up to date, `arguments` must be an object.**
  The local copy of revision 2026-07-28 moves from upstream `3f6e5e17` to `e1effa02` (almost
  all editorial). Upstream resolved a contradiction: `CallToolRequestParams` always typed
  `arguments` as an optional object, but the `InvalidParamsError` text listed "invalid tool
  arguments" under `-32602`; it now names only an unknown tool or a request that does not
  satisfy the `CallToolRequest` schema, invalid arguments being a tool error (`isError`).
  The server now enforces the object: a `tools/call` whose `arguments` is not an object is
  `-32602`, refused in `Preflight` before any dispatch (so an `OnStreamCall` hook never
  answers it either) and again in `ExecuteToolCall`; before, a scalar reached the tool as
  `{}` and a tool without required parameters ran. The member is matched case-sensitively,
  the same for the tool and the `x-mcp-header` check (`McpToolCallArguments`). Wire JSON is
  parsed without custom variants (`McpInitJsonComplete`, the stdio legacy bridge, the agent's
  MCP toolbox), so with
  mORMot's BSON unit linked an object like `{"$oid":...}` stays an object. `TMcpHttpTransport`
  answers GET (was 200 with a status object) and DELETE (was 400) with 405 like the
  Streamable HTTP transport; both send `Allow: POST, OPTIONS` with a 405 (RFC 9110), and the
  CORS preflight of `TMcpHttpTransport` no longer offers GET. Counterproofs: without the
  check six assertions fail and the tool runs; with a case-insensitive lookup three fail;
  without the check in `Preflight` the hook answers (three fail). mcp suite FPC 3.2.4
  aarch64 0 / 1459, llm 0 / 1551. Review: Claude finder and Codex, three rounds; two edge
  cases of the mirrored-header check stay open (backlog B29).

- **2026-12-05 - Point 11 (rest of B21): float-lane exp for GELU-tanh and the masked
  softmax.** `GeluTanhGluF32` keeps t in double, takes a = -2|t| as float with its rest r,
  e = exp(a) from the float lanes of `InferExpSumF32`, corrects e + e r and finishes the
  sigmoid in float; below t = -9 the reference arithmetic. `SoftmaxMaskedF32` normalizes
  only the kept columns, masked columns are exactly 0. Gemma 4 E2B Q4_0 on the RTX WSL
  (1000 tokens prefill, 64 decode): prefill 1790-1828 -> 1584-1612 ms (GELU share 17 % ->
  6.5 %), decode 53.0-53.4 -> 50.2-50.7 ms/token. Accuracy test 1e-6 relative plus 1e-6 absolute to
  the double reference over t from about -12.5 to 0; NaN tests run on the test thread with masked FPU
  exceptions (the FPC workers on Linux aarch64 and macOS run unmasked, backlog B28).
  Gemma 4 26B-A4B: its free run spreads with any rounding a few ulp apart (expert routing
  near ties; a build with the reference formula in single variables spreads as well), so
  the free-run thresholds of `Gemma4Checkpoints` and `Gemma4GgufCheckpoints` are widened
  for that model and the check with the reference's routes is tightened (states 0.993,
  logits 0.998, new max error 6). Runs: RTX Windows Fast FPC and Delphi 13 0 / 2730, Delphi 7 0 / 2200, the 26B checkpoints with the new thresholds green under FPC and Delphi 13; RTX WSL infer 0 / 13989 (after the NaN tests mask the x87 too, `Math.SetExceptionMask`: on Linux x86_64 the NaN takes the RTL `Exp` on the x87, backlog B28), Snapdragon X and its WSL 0 / 2741, Mac M5 Pro 0 / 2739.

- **2026-12-05 - Point 10: JSON-constrained answers in the native client.** New unit
  `mormot.ai.infer.grammar`: `TInferJsonGrammar` compiles a subset of JSON Schema (`type`,
  `properties`, `required`, `additionalProperties`, `items`, scalar `enum`/`const`, `anyOf`,
  local `$ref` into `$defs`/`definitions`, annotations such as `title` and `description`
  skipped, a root `$schema` of a known dialect; every other keyword is refused before the first token), `TInferJsonMatcher`
  checks byte by byte with an undo log. `ResponseFormat` (`json_object`, `json_schema`) now
  works in `TNativeLlmClient` for the Qwen3 family, gpt-oss (Harmony) and Gemma 4, greedy
  and sampled, with and without thinking: the output parsers run in a strict mode (content
  only from text ids in the content state, stop only on a complete value, tools together
  with a response format refused, backlog B27). Strict JSON validator after RFC 8259 in
  `mormot.ai.llm.types` (`LlmJsonStrictEnd`, `LlmJsonIsOneValue`, depth 256, format depth
  258). `demos/infer/json-bench`: every bound answer that stopped was a value of the schema;
  greedy Qwen3-0.6B CUDA 1.77 -> 2.41 ms/token, full masks on 4 of 41 steps. 42
  counterproofs caught; Codex review concept two rounds, code ten rounds with a Claude
  finder. Runs: RTX Windows infer FPC and Delphi 13 0 / 26719 apart from the 26B GGUF under the old thresholds (green with the new ones), Delphi 7 0 / 11229, llm and mcp suites green on all three compilers; RTX WSL infer, llm and mcp green; Snapdragon X, its WSL and the Mac M5 Pro green.

- **2026-12-04 - Point 6 (B12 core): telemetry, energy per phase in `llm-bench`, GPU
  temperature in the governor.** New unit `mormot.ai.telemetry`: `TTelemetry` reads CPU
  busy (Windows and macOS from the system times, Linux from `/proc/stat`), on Linux cpufreq
  clock and hwmon temperature, and NVIDIA boards over NVML (power, limit, temperature,
  utilization, clock, energy counter; missing values named in `Missing`, never a silent 0);
  `TTelemetryStats` (time-weighted means, peaks counted on arrival, energy counter
  continuity, board identity by PCI address, name and UUID); `TTelemetryRecorder` (a
  sampling thread, `BeginPhase`/`EndPhase`, `CalibrateEnergy` per board); energy and tokens
  per joule only from a continuous counter over at least 20 counter steps with at most 1 %
  endpoint skew, otherwise the reason. `TInferCuda.PciBusId` and `TInferVulkan.PciBusId`
  (`VK_EXT_pci_bus_info`) find the model's board. `llm-bench` with `LAI_TELEMETRY=1`:
  decode of Qwen3-0.6B Q8_0, 4000 tokens: CUDA 1864.6 J, 2.15 tokens/J; Vulkan 2346.2 J,
  1.70 tokens/J. Governor: `MaxGpuTempC`/`ResumeGpuTempC`/`GpuPciBusId`, one latch per
  source, one shared wait budget, a lost sensor frees its latch, a known board left unread
  does not. Checked against
  `nvidia-smi`, `vmstat` and `top` on the RTX machine, its WSL and the Mac; NVML layout
  against `nvml.h` with a C probe. Codex review: concept three rounds, code sixty-four rounds and Fable twice.
  Runs: RTX llm suite FPC, Delphi 13 and Delphi 7 all green, infer suite FPC 0 / 26126, RTX WSL,
  Mac M5 Pro, Snapdragon X and its WSL green; B12 items 7 to 9 name the known limits.

- **2026-12-04 - Point 9: the edge cases of the D6e reviews.** Five layouts no published
  model has, tested on CPU, CUDA and Vulkan (tests, generators and fixtures only, no `src/`
  change): new fixtures `tiny-gemma4/narrow` (full layers narrower than the sliding ones),
  `tiny-qwen35/linear` (DeltaNet layers only) and `gateup-odd.gguf` (gate/up of an expert
  850 bytes, no whole words); `Gemma4VariantModel` builds the variants without sandwich
  norms, experts only and NoRope with a narrow head, checks that each took effect, and
  `Gemma4VariantsDiffer` that each changes the logits. Device cases 8-12 of
  `Gemma4MatchesCpu`, case 7 of `Qwen35MatchesCpu` (one word of attention scratch per row).
  Counterproofs on CPU, Vulkan and CUDA all caught; Codex review in five rounds, the last
  clean. Runs: RTX FPC and Delphi 13 0 / 26,126 each, Delphi 7 0 / 10,660; Mac M5 Pro
  Qwen3 0 / 4,023, Qwen35 0 / 740, Gemma4 0 / 171, Vulkan 0 / 3,146; Snapdragon X Qwen3
  0 / 5,530, Qwen35 0 / 2,017, Gemma4 0 / 235, GGUF 0 / 277, Vulkan 0 / 3,221.

- **2026-12-03 - Point 8c: Gemma 4 E2B and E4B against transformers, prefill pruning of
  the shared tail.** New reference datasets `gemma4-e2b`, `gemma4-e4b` (the folders in
  float32) and `gemma4-tokens/e2b`, `e4b` (E2B drops 267 merges of the 26B tokenizer and
  renames token 249788, E4B drops 253); checkpoints of folder and GGUF, both GPUs. The
  layers of the shared tail store no keys or values, so a prompt chunk now takes only its
  output row through them (CPU, CUDA, Vulkan; not with all logits, states or a route tape;
  a chunk without output skips them): prefill of 1000 tokens E2B 4,727 -> 9,640 tok/s on
  CUDA, 209 -> 619 on the CPU of the RTX machine, M5 Pro Vulkan 923 -> 2,621; decode
  unchanged. Found on the real files: the Q8_0 E2B file of ggml-org keeps K, V and the K
  norm of the shared layers (now accepted when shaped as their source, never read); the
  Q4_0 E2B/E4B files carry the 26B tokenizer. `fPart` sized per layer for the one-row tail
  (Codex review). Runs: RTX (i9-14900K, RTX 5090, Windows x64) FPC and Delphi 13 0 / 25,761 each, Delphi 7 0 / 10,410; Mac M5 Pro Qwen3 0 / 3,886, Gemma4 0 / 171, Vulkan 0 / 3,043; Snapdragon X Qwen3 0 / 5,395, Gemma4 0 / 235, GGUF 0 / 277, Vulkan 0 / 3,106. Mutations of the pruning on CPU, Vulkan and CUDA each caught.

- **2026-12-03 - B25: the Adreno X1-85 Vulkan comparisons.** `qkrope.comp` rounds the
  half-float KV cache to nearest even itself (`halfRne`): `packHalf2x16` truncated on that
  driver (a probe: 4096 of 4096 halves truncated), every cached value a little smaller - Gemma 4
  with a half-float cache beyond its tolerance since the test came. New `HalfRounding` test on
  Vulkan and CUDA (the stored halves bit for bit `InferSingleToHalf`). The Qwen2.5 Q4_K_M
  comparison flipped with the vectorised exp of the CPU (B22 2b, bisected): a step where the
  two choose otherwise must now be a near tie on both sides. Runs: RTX 5090 FPC and Delphi 13 0 / 22,580 each, Delphi 7 0 / 10,168; Mac M5 Pro Vulkan 0 / 2,956; Snapdragon X Vulkan 0 / 3,019 (the first fully green Vulkan suite on the Adreno).

- **2026-12-02 - Point 8b: Gemma 4 E2B and E4B on CUDA and Vulkan.** The per-layer table
  stays on the host (`TDecoderModel.PerLayerTokens`, rows checked up front by
  `CheckPerLayerRows`); one projection over all layers and the new kernel / shader
  `pleinputs` before layer 0, the gated input of a layer after its feed-forward residual
  (`geglu.comp` takes an offset now). Shared KV layers compute their queries only (`qkrope`
  with the query groups) and attend to the cache of their source; caches only for layers
  with their own; per-layer dense widths. A Forward is checked before its first chunk (ids,
  table rows, `ForwardEmbeds` refused; on Vulkan the KV cache of the whole Forward against
  the binding limit - a long prompt could land half in the cache before, Codex review).
  `Gemma4PerLayerMatchesCpu` on both devices, `pleinputs` and GeGLU-offset kernel tests.
  gemma-4-E2B-it answers on both GPUs from its folder and its Q4_0 GGUF.
  Runs: RTX (i9-14900K, RTX 5090, Windows x64) FPC and Delphi 13 0 / 22,578 each, Delphi 7 0 / 10,167; Mac M5 Pro Vulkan 0 / 2,955, Qwen3 0 / 3,759; Snapdragon X Qwen3 0 / 5,266, Gemma4 0 / 213, GGUF 0 / 277, Vulkan 2 / 3,018 (pre-existing, B25).

- **2026-12-02 - Point 8a: Gemma 4 E2B and E4B on the CPU.** Per-layer inputs
  (`TDecoderConfig.PerLayerInput`: the table read row by row from the mapping, by byte
  address, its block scales checked per row; the projection per layer as a sub-matrix),
  shared KV layers (`TDecoderLayerSpec.KvShare`: the cache, base and halves of the source
  layer, no K or V of their own, no rows held), a dense width per layer (`FfnWidth`, the
  double-wide MLP of E2B); `dxKvShare`, `dxPerLayerInput`, `dxFfnWidth` (the devices refuse
  them until 8b). Folder (the stale K/V of the shared layers in the published files checked
  and skipped) and GGUF (refused in another layout than the published files).
  `TGemma4SmallChatTemplate`: the template of E2B/E4B without the empty thought channel,
  picked by its jinja. New fixtures `tiny-gemma4/ple`, `ple32`, `ple-k`, their GGUF files and
  `gemma4-chat/e2b`. gemma-4-E2B-it answers behind `ILlmClient` from its folder and its Q4_0
  GGUF. Also fixed: the GGUF reader bounded a tensor's values by the bytes of the file, which
  refused a Q4_0 tensor that makes up most of it (Codex review). Runs: RTX (i9-14900K, RTX 5090, Windows x64) FPC and Delphi 13 0 / 22,138 each, Delphi 7 0 / 9,944; Mac M5 Pro Qwen3 0 / 3,759, Gemma4 0 / 170, Fast 0 / 2,683, GGUF 0 / 257, Vulkan 0 / 2,734; Snapdragon X Qwen3 0 / 5,266, Fast 0 / 2,685, Qwen35 0 / 1,950, GGUF 0 / 277, Gemma4 0 / 213, LlmNative 0 / 299, Vulkan Gemma4MatchesCpu 1 / 144 (pre-existing, B25).

## 2026-11

- **2026-11-30 - B22 (long context) 2e: GPU decode attention.** A decoded token's attention runs
  one warp per key range on NVIDIA (`attndec`/`attndec16` in `tools/cuda/ops.cu`, the
  `-DFAST` build of `tools/vk/attndec.comp`): key and value rows read whole by the warp, two
  queries, four keys per pass, one exp per key unless the maximum grows - for a GQA group of up
  to 2 and heads of up to 128 (a group of 8 lost with it and keeps `attention`). `attnmerge`
  (CUDA and Vulkan) computes the weights of the ranges once per block. `TQwen3Cuda.Partition`
  returns one plan for sizing and launching (`TQwen3CuAttnPlan`); new `UseDecodeAttention`,
  `SplitGroups`, `DecodeRuns`. Qwen3-0.6B Q8_0 decode on an RTX 5090 at 1,000 / 8,000 /
  32,000 tokens of context: CUDA 531 -> 536 / 377 -> 428 / 189 -> 240 tokens/s, Vulkan at
  32,000 161 -> 192; gpt-oss-20b at 32,000 (merge only) 117 -> 123. Raising `SPLIT_KEYS` did
  nothing (measured, not taken). New fixture `tiny-qwen3-sliding/g4` (a GQA group of 4).
  Runs: RTX (i9-14900K, RTX 5090, Windows x64) FPC and Delphi 13 0 / 21,495 each, Delphi 7 0 / 9,303; after the second Codex round CUDA / Vulkan suites again: FPC and Delphi 13 0 / 2,660 and 0 / 2,977, Delphi 7 0 / 60 and 0 / 2,749; Mac M5 Pro Vulkan 0 / 2,732; Snapdragon X Fast 0 / 2,685, Vulkan 2 / 2,768 (pre-existing, B25).
- **2026-11-30 - B22 (long context) 2c: KV cache in half floats on the CPU.**
  `TDecoderModel.KvF16` (off by default) keeps the keys and values of a CPU context as IEEE
  halves: half the memory and half the reading of a long context. The paths widen the halves
  (per tile in the prefill, in 16 KB stack chunks elsewhere) and call the unchanged float
  kernels, so `CausalAttentionF16` gives the bits of `CausalAttention` over the singles the
  halves stand for on every path; `Exact` keeps singles. New NEON/AVX2 conversions
  `InferHalfRowsToF32` and `InferF32ToHalfRow` (round to nearest even, a value without a finite
  half fails the Forward with EInferError). Qwen3-0.6B Q8_0 CPU decode at 8,000 / 32,000 tokens
  of context: i9-14900K 25.0 -> 35.0 / 7.9 -> 13.1 tokens/s, M5 Pro 48 -> 58 / 8.5-15.9 -> 20.4;
  prefill of 32,000 tokens 278 -> 228 s and 390 -> 272 s; KV memory allocated after that
  prefill 8,750 -> 4,375 MiB. The format is taken by an empty context. `embed-bench` builds again (Rope signature).
  Runs: RTX (i9-14900K, Windows x64) FPC and Delphi 13 1 / 20,992 each, Delphi 7 1 / 9,163 (each the BPE check for vocab.json and merges.txt, which were missing from the RTX test data; copied, the BPE suite then 0 / 281 with all three compilers); Mac M5 Pro Fast 0 / 2,683, Qwen3 KvF16 tests 0 / 794; Snapdragon X Fast 0 / 2,685, GGUF 0 / 277, Qwen3 0 / 4,642, Qwen35 0 / 1,950, LlmNative 0 / 299.
- **2026-11-23 - B22 (long context) 2f: four-query kernels in the CPU prefill attention.**
  `InferDotsF32x4` and `InferAxpyRowsF32x4` (NEON and AVX2) take four queries through a pointer
  table: each key or value chunk is loaded once for the four, the outputs of the value sum stay
  in registers over the tile - per query the bits of the single kernels, which stay unchanged
  as the oracle. `PrefillItem` groups queries sharing a key slice (scores) or a tile start
  (values; rows inside a sliding window cannot share it). Qwen3-0.6B Q8_0 CPU prefill of 8,000
  tokens: i9-14900K 25.4 -> 20.0 s, M5 Pro 35.0 -> 22.2 s.
  Runs: RTX (i9-14900K) FPC 0/19,005, Delphi 13 0/19,005, Delphi 7 0/7,260; Mac M5 Pro Fast 0/1,019; Snapdragon X Fast 0/1,023, Qwen3 0/4,296, GGUF 0/277, Qwen35 0/1,950, LlmNative 0/299.
- **2026-11-23 - B22 (long context) 2b with B21: vectorised Exp in the fast backend.** A probe
  of the tiled prefill showed the softmax at 65 % of the attention CPU time on the i9-14900K
  (System.Exp in double, ~40 ns per value). New NEON and AVX2 kernels `InferExpSumF32` and
  `InferSwiGluF32`, ported from ggml_v_expf / ggml_v_silu (llama.cpp f5e6915c, MIT): inputs
  x <= 0 or NaN, exactly 0 below -87 (no special-case branch, no Inf arithmetic), lanes
  selected by quiet compares only, the sigmoid from exp(-|x|) without overflow, at most 2 ulp.
  Used by `CausalSoftmaxF32` (decode, prefill and row paths stay bit-identical to each other;
  the maximum is now the stored single score or the sink) and the fast SwiGLU; `Exact` is
  unchanged. Qwen3-0.6B Q8_0 CPU on the i9: prefill 8,000 tokens 45.6 -> 25.3 s, decode at
  8,000 tokens of context 21.0 -> 25.1 tokens/s; M5 Pro +2-4 % (there the row kernels
  dominate: 2f).
  Runs: RTX (i9-14900K) FPC and Delphi 13 2/18,897 each (the Qwen3-30B-A3B GPU-vs-CPU argmax check hit a near tie on the CPU, 19.0370 vs 19.0325; the check now accepts at most two such ties, see the report), then CUDA 0/2,297 and Vulkan 0/2,858 with both compilers; Delphi 7 0/7,258; Mac M5 Pro Fast 0/913; Snapdragon X Fast 0/915, Qwen3 0/4,296, GGUF 0/277, Qwen35 0/1,950, LlmNative 0/299.
- **2026-11-23 - B22 (long context) 2d: CPU prefill attention in tiles.** The CPU prefill
  computed 8 rows of one query head per task, each row reading K and V of all its keys.
  Now 16+ rows over 256+ keys run in items of 16 rows times the query heads of one KV head
  (at most 32 queries) against tiles of 128 keys - each tile read once for all of them -
  bit-identical to the rows one after the other (`TiledAttention` switches it off for tests
  and A/B). Qwen3-0.6B Q8_0 CPU prefill of 8,000 tokens: i9-14900K 82.0 -> 45.7 s, M5 Pro
  85.7 -> 42.6 s; the path is now bound by the row kernels (next: a multi-query kernel).
  Runs: RTX (i9-14900K) FPC 0/18,780, Delphi 13 0/18,780, Delphi 7 0/7,244; Mac M5 Pro Fast 0/796; Snapdragon X Fast 0/798, Qwen3 0/4,296, GGUF 0/277, Qwen35 0/1,950, LlmNative 0/299.

- **2026-11-19 - B22 (long context) 2a: CPU decode attention in key tiles.** The CPU decode
  step read the KV cache once per query head (grouped-query: twice) in one task per head,
  4 KB apart per key, and was bound by memory from 8 threads on. Now the float path sums the
  weighted values in partial sums of 128 keys (a new canonical rounding order, Exact
  unchanged), and up to 4 rows over 256+ keys run four parallel passes over key tiles that read
  whole cache rows in order - bit-identical to the same rows inside a chunk. Qwen3-0.6B Q8_0
  CPU decode at 4,000 / 8,000 tokens of context: M5 Pro 41 -> 66 / 23 -> 44 tokens/s,
  i9-14900K 21 -> 33 / 14.7 -> 20.9.
  Runs: RTX FPC 0/18,714, Delphi 13 0/18,714, Delphi 7 0/7,244; M5 Pro 0/9,513 + LLM 0/740;
  Snapdragon X Fast 0/753, Qwen3 0/4,296, GGUF 0/277, Qwen35 0/1,950, LlmNative 0/299.

- **2026-11-17 - B16: Q5_0 and Q5_1 unpacked with NEON and AVX2.** The CPU unpacks these
  blocks to Q8_0 for every call of a tile, so a decode step unpacks the whole model:
  `InferQ5Unpack` / `InferQ51Unpack` (aarch64 NEON: tbl spreads the fifth bits, cmtst tests
  them; x86_64 AVX2: vpshufb and vpcmpeqb), byte-identical to the Pascal form. CPU decode on
  an M5 Pro: Qwen2.5-0.5B Q4_K_M (Q5_0 matrices) from 137 to 171 tokens/s, Qwen3-0.6B Q5_1
  from 108 to 134; on the i9-14900K 104 to 113 and 86 to 89. Prefill unchanged (a tile is
  unpacked once for all rows). Four mutants caught; RTX 5090 FPC and
  Delphi 13 0 / 18,645, Delphi 7 0 / 7,244, Mac M5 Pro 0 / 9,433, Snapdragon X 0 / 663.

- **2026-11-17 - B16/B2: one decode row of Q4_0, Q5_0 and Q5_1 through `matvec8`.** CUDA
  and Vulkan read these 32-value blocks a block per lane, the quants as whole words, instead
  of through `linear8`. Matrix products of a decode step (`linear-bench`): Gemma 4 12B Q4_0
  38 % faster on CUDA, 11 % on Vulkan; Qwen3-0.6B Q5_1 36 % and 5 %. Decode: Qwen3-0.6B Q5_1
  from 419 to 556 tokens/s on CUDA and from 434 to 469 on Vulkan, Qwen2.5-0.5B Q4_K_M (Q5_0
  matrices) from 528 to 644 and from 514 to 546; on an M2 Pro (MoltenVK) Qwen3-0.6B Q5_1
  from 57 to 95.5 and Qwen3.5-0.8B Q4_0 from 61.7 to 98.4 tokens/s. `linear-bench` takes
  `LAI_MATVEC=0/1`. Two mutants caught; RTX 5090 FPC
  0/18,643, Delphi 13 0/18,643, Delphi 7 0/7,244; Mac M2 0/9,427; Adreno Vulkan 0/1,718.

- **2026-11-17 - B16: Q5_1 weights.** `idtQ5_1` (GGUF type 7) on the CPU, CUDA and Vulkan.
  The CPU unpacks d and q as Q8_0 for the existing kernels and adds m * dx * sum(qx) per
  block afterwards (exact, so Exact stays bit-identical to the reference); the GPUs read it
  as dtype 8 in every Linear kernel. The minimum is checked as a scale. No official Q5_1
  file exists: `tools/infer-ref/quantize_q5_1.py` quantizes Qwen3-0.6B from its BF16 weights
  like `llama-quantize --pure`. Gate: against ggml itself (dataset `q51`: dequantization
  bit-exact, the Linear within the FP16 rounding of ggml's Q8_1 sum), then against FP32
  (logits cosine 0.979 or better) and on both GPUs against the CPU (0.9995). Five mutants
  caught; RTX 5090 FPC 0/18,643, Delphi 13 0/18,643, Delphi 7 0/7,244;
  Mac M2 0/9,427; Adreno Vulkan 0/1,718, 0/88, 0/21.
- **2026-11-17 - B2: Q4_0 weights on the GPUs.** CUDA and Vulkan had no kernel for Q4_0, so
  the QAT files of Gemma 4 ran on the CPU only. Q4_0 is now dtype 7 in every Linear kernel
  (CUDA `linear`, `linear8`, `linear8ids`, `gemm8`; Vulkan `linear`, `linear8` with and without
  expert ids, `gemm8`), the bytes read one by one (a block of 18 bytes starts 2-aligned).
  Gemma 4 12B Q4_0 on the RTX 5090 against the CPU on the same file: logits cosine 0.9927 to
  0.9996 on CUDA and Vulkan alike (the CPU quantizes the activations); loaded in 9 to 10 s
  instead of 16 to 17 s for Q8_0 (7.2 instead of 12.7 GB), 24 tokens in about the same time
  (decode still through `linear8`; `matvec8` for Q4_0 follows with B16). CUDA takes its fast
  kernels only at a 4-aligned weight address (`EnqueueLinearAt` may name a 2-aligned Q4_0
  matrix); Vulkan has a test switch `PlainLinear`, so `linear.comp` is tested for every block
  type. Counterproof: an offset of 7 instead of 8 and swapped nibbles each fail every Q4_0
  shape in every kernel on both GPUs, and without the alignment check CUDA stops with a
  misaligned address; green
  on FPC (RTX 0 / 18,193; macOS M2 0 / 9,119), Delphi 13 (0 / 18,193), Delphi 7 (0 / 6,963) and the
  Adreno X1-85 (Vulkan Linear tests).
- **2026-11-17 - B20 closed: the last decode measurements.** On the RTX 5090 with
  Qwen3.8-27B Q4_K_M (warm GPU, 200/256, alternating runs): `addnorm` on Vulkan with a subgroup
  sum takes 6.3 instead of 7.2 µs per call, end to end within the noise (61.0 to 61.4
  tokens/s, the rest is the start of each dispatch); one feature per warp for Q4_K gains 0.7 %
  on CUDA (63.65 -> 64.11) and loses on Vulkan - both below the 1 % threshold, not taken.
  Measuring note: with only 64 decode tokens the GPU leaving its power-saving state costs up
  to 15 %; measure warm and with 256 tokens. Remaining ideas are listed as on-demand in the
  backlog.
- **2026-11-17 - The AVX2 kernels run on Linux x86_64 (SysV).** The SysV entry of the AVX2
  kernels had only been checked by reading since the last Linux run (2026-10-14); six kernels
  came after it (`Mxfp4UnpackAvx2Asm`, `DeltaRowsF32Avx2Asm`, `Q4KSumsAvx2Asm`,
  `Q6KSumsAvx2Asm`, `Q4KSums2Avx2Asm`, `Q6KSums2Avx2Asm`). On the RTX machine (WSL Ubuntu 24.04,
  FPC 3.2.2, the Docker compiler) `infer.tests` passes with 0 / 10,057 and `Q8_0 kernel: avx2`.
  Counterproof: a numeric fault in the SysV branch of each kernel alone makes its backend
  comparison fail (13 to 16 assertions each); clean again 0 / 631. Found on the way: SwiGLU takes
  about four times as long on Linux as on Windows with the same source and compiler (to be
  addressed with a vectorised SiLU, see the backlog).
- **2026-11-16 - LLM clients: a provider call is sent at most once.** mORMot's
  `THttpClientSocket.Request` resent a POST once by itself, on a new connection, when no answer
  came (no headers within the timeout, connection closed while waiting) - the provider may have
  processed and billed the first call. All provider POSTs (OpenAI-wire chat, stream and
  embeddings; Anthropic chat and stream) now go through `LlmPostOnce`, which tells mORMot the
  call is the retry already, so it reports the error instead. Test
  `TTestLlmClient.ProviderPostIsNeverRepeated` (a local server answering too late; without the
  fix every call arrives twice).
- **2026-11-16 - B20, part 5: Q4_K in `matvec8` with 16-byte loads.** The decode profile
  after part 4 showed the matrix products equally fast on Vulkan and CUDA, and the Q4_K
  matrices of the FFN at 1.19 to 1.38 TB/s against 1.5 for Q8_0. A lane now reads the
  header of its Q4_K block and its 16 quant bytes as one 16-byte load each (a block of 144
  bytes and its rows start at a multiple of 16; CUDA takes `matvec8` for Q4_K only at such
  a weight address, `linear8` otherwise). Qwen3.8-27B Q4_K_M from 60.7 to 63.5 tokens/s
  (CUDA) and from 59.6 to 61.9 (Vulkan); Qwen3-0.6B Q4_K_M from 536 to 552 (CUDA) and 452 to
  463 (Vulkan); on an M2 Pro (MoltenVK) from 77.6 to 95.0.
- **2026-11-16 - B20, part 4: a narrower barrier in a Vulkan batch; `linear-bench`.** The new
  demo `demos/infer/linear-bench` times the one-row matrix products of a GGUF model per
  type and shape (CUDA as a graph, Vulkan by its profile). It showed Vulkan 2 to 4 us per
  dispatch behind CUDA at every shape - the cost of the barrier between the operations of a
  batch, which named every stage and every memory access. It now names the compute and copy
  stages and their shader and transfer accesses only (a batch holds nothing else). Vulkan
  on an RTX 5090: Qwen3.8-27B Q4_K_M from 56.5 to 59.3 tokens/s, Q8_0 from 46.4 to 48.4
  (CUDA 47.8); Qwen3-0.6B from 395 to 433 (Q8_0) and 414 to 445 (Q4_K_M); Qwen3-30B-A3B
  from 101 to 109. An M2 Pro (MoltenVK) stays as it was.
- **2026-11-16 - B20, part 3: every Q4_K quant byte read once in `matvec8`.** A lane took one
  Q4_K sub-block and used one nibble of the 32 bytes it read; its neighbour read them again
  for the other nibble. Now a lane takes 16 bytes and both nibbles (16 values of two
  sub-blocks), the activations mapped to match - on Vulkan and CUDA. Qwen3.8-27B Q4_K_M from
  56.6 to 60.6 tokens/s (CUDA) and from 53.1 to 56.4 (Vulkan); Qwen3-0.6B Q4_K_M from 488 to
  535 (CUDA) and from 400 to 422 (Vulkan); on an M2 Pro from 80 to 82.
- **2026-11-16 - B20, part 2: one decode row through `matvec8` on NVIDIA.** `linear8` read one
  144-byte Q4_K block per warp and step, so Q4_K_M matrices moved only about 0.98 TB/s
  against 1.46 TB/s for Q8_0. `matvec8` (until now for Apple GPUs) takes units of 32 weights
  per lane and now comes in a build with two output features per warp that loads the
  activations once for both; CUDA got the same kernel. Both backends take it for one row of
  Q8_0, Q4_K and Q6_K on NVIDIA, with pairs from 4096 output features on (narrower matrices
  decoded slower with them). On an RTX 5090: Qwen3.8-27B Q4_K_M from 40.5 to 56.6 tokens/s
  (CUDA) and from 44.4 to 53.1 (Vulkan), Q8_0 from 41.1 to 47.7 and from 44.6 to 46.2;
  Qwen3-0.6B on CUDA from 420 to 525 (Q8_0), Qwen3-30B-A3B from 109 to 119. Apple GPUs and
  every other Vulkan device keep their kernels.
- **2026-11-13 - B20, part 1: row norms with wide groups.** A decode step norms one row, so one
  work group of 128 waited out the latency of its loads (`addnorm` 4 of 25 ms per token of
  Qwen3.8-27B). `rmsnorm` and `addnorm` now run with 1024 threads on CUDA and with 1024 or 512
  invocations on Vulkan where the device allows it: Qwen3.8-27B decode on an RTX 5090 from 36.1
  to 40.6 tokens/s (CUDA, Q4_K_M) and from 39.4 to 44.6 (Vulkan).
- **2026-11-13 - B18 (issue #1): several heads on the device, a head index per call.**
  `CreateStack` takes a list of heads, `ForwardEmbeds(..., aHead)` picks one per call on the
  CPU, Vulkan and CUDA - the product stays in the pass. Qwen3-TTS's code predictor runs its
  15 heads on the device, against PyTorch with every code equal; on an RTX 5090 the 15
  products add almost nothing to a frame (Vulkan 8.3 ms with them, 8.2 ms without logits;
  with the heads on the CPU, measured in turn, 14.5 instead of 8.9 ms).
- **2026-11-13 - B19: Q4_K on CUDA as fast as Q8_0.** The CUDA linear kernels read a Q4_K
  block as 32-bit words with one 64-bit address per block instead of single bytes; Qwen3.8-27B
  Q4_K_M decode on CUDA from 31.7 to 36.1 tokens/s (Q8_0 36.5, Vulkan 39.4).
- **2026-11-13 - D6e2: Gemma 4 on Vulkan.** Heads of 512 in a variant of `attention.comp`
  (4 queries per work group, 12 KB shared memory), K=V with the value norm, the second RoPE
  set, sandwich norms, GeGLU, the dense block beside the experts, layer scalar and logit
  softcap; experts routed on the device when the gate/up slices fit the binding alignment.
  26B-A4B Q8_0 at about 35 tokens/s.
- **2026-11-13 - D6e1: Gemma 4 on CUDA.** The same building blocks as kernels; gate and up of
  the GGUF experts kept as one buffer, so a decode step picks the experts on the device.
  26B-A4B Q8_0 at about 40 tokens/s.
- **2026-11-12 - D6d: Gemma 4 from GGUF.** The ggml-org files of 26B-A4B, 31B and 12B (Q8_0
  against the D6b references, the 12B Q4_0 QAT file behind `ILlmClient`); the tokenizer from
  GGUF.
- **2026-11-12 - D6b: the published Gemma 4 checkpoints** (26B-A4B, 31B, 12B with its
  `gemma4_unified` layout) from safetensors in Q8_0 on the CPU against transformers in
  float32; 26B-A4B behind `ILlmClient`.
- **2026-11-12 - D7h: Qwen3.8 as a chat model.** Template, parser following the model's
  `response_template`, family chosen by the template of the files; the client on CUDA and
  Vulkan. Phase D7 (Gated DeltaNet) is complete.
- **2026-11-11 - D7g: Qwen3.8-27B** from GGUF (Q8_0, Q4_K_M) on CPU, CUDA and Vulkan against
  transformers; Q4_K_M decode 31.5 (CUDA) to 39.4 tokens/s (Vulkan).
- **2026-11-11 - D7f: Qwen3.5 from GGUF** with tokenizer and client; the tiled order of the
  value heads written by the converter is computed directly on all backends.

## 2026-10

- **2026-10-25 - D7e2: Qwen3.5 on Vulkan.** DeltaNet layers as shaders, state and restore
  points on the device; prefill of 512 tokens in 42 ms, decode 3.1 ms/token (Q8_0); also
  checked on an M2 Pro through MoltenVK.
- **2026-10-25 - D7e1: Qwen3.5 on CUDA.** Prefill of 512 tokens in 42 instead of 1801 ms,
  decode 2.5 instead of 37 ms/token (Q8_0).
- **2026-10-25 - D7d: state checkpoints** before each turn, so truncation and the prompt
  cache work for recurrent models; a branch is bit-identical to a recomputation.
- **2026-10-25 - D7c: Qwen3.5 as a chat model** (pre-tokenizer, template, parser for the
  XML-style tool calls).
- **2026-10-21 - D7b: DeltaNet prefill on all cores** (512 tokens of Qwen3.5-0.8B in 1.1
  instead of 9.4 s with 22 threads).
- **2026-10-21 - D7a: Gated DeltaNet on the CPU** from safetensors (Qwen3.5-0.8B logits within
  4e-5 of transformers, greedy identical).
- **2026-10-21 - D6c: Gemma 4 as a chat model** (tokenizer, template, parser, family behind
  `ILlmClient`).
- **2026-10-20 - D6a: Gemma 4 on the CPU** from safetensors, against two tiny models from
  transformers.
- **2026-10-20 - B17 (issue #1): device features for TTS stacks.** The normed last row from
  the device (`ForwardEmbeds(..., aNormed)`), `CreateStack` without a head, parallel
  conversion while loading (0.37 instead of 5.3-6.4 s).
- **2026-10-20 - D5: gpt-oss-20b complete.** D5d2 on Vulkan (127 tokens/s) and D5d1 on CUDA
  (124 tokens/s); D5c3 reasoning of earlier turns back to the template; D5c2 Harmony template
  and parser behind `ILlmClient`; D5c1 the o200k tokenizer; D5b2 gpt-oss from GGUF; D5b MXFP4
  and sharded safetensors.
- **2026-10-19 - D5a: gpt-oss on the CPU** (sinks, YaRN, biases, clamped SwiGLU).
- **2026-10-19 - D4b: sliding window and NoPE on Vulkan and CUDA.**
- **2026-10-19 - D4: sliding window and restore points on the CPU** (narrow cache, NoPE as a
  layer property, SmolLM3 configuration).
- **2026-10-19 - D1b: Qwen2.5 as a family** (bias on Q/K/V on all backends, template, parser).
- **2026-10-19 - D3c: experts chosen on the device for decode.** Qwen3-30B-A3B from 38.9 to
  97.3 tokens/s (CUDA, one graph again) and from 42.9 to 90.4 (Vulkan, one batch per token).
- **2026-10-19 - D3b: MoE on Vulkan** (Qwen3-30B-A3B decode 43-44, prefill 489-642 tokens/s).
- **2026-10-19 - B16: Q5_0** on CPU, Vulkan and CUDA (Qwen's Q4_K_M file of Qwen2.5-0.5B).
- **2026-10-19 - B15: quick start.** Q8_0 is the default of `TNativeLlmClient.Create`,
  `MaxContext` caps a conversation, `demos/llm/llm-quickstart.lpr`.
- **2026-10-19 - B14: feedback from flydev's TTS project.** `ForwardEmbeds`, `CreateStack`,
  `ForgetWeights`, BF16 and F16 in `InferRowToF32`, `TBpeTokenizer.CreateFromVocabMerges`,
  `TInferThreadPool.RunWorkers` with a worker index; F16 KV cache stays the default.
- **2026-10-19 - B13: identical CPU results under Delphi and FPC.** All inference units set
  `{$EXCESSPRECISION OFF}`; Delphi decodes 3-14 % faster.
- **2026-10-17 - D3a: MoE on CUDA** (routing still on the host).
- **2026-10-17 - D2: MoE on the CPU** (Qwen3-30B-A3B from safetensors and GGUF).
- **2026-10-17 - D1: shared decoder types** (`TDecoderModel`, per-layer `Spec`,
  tokenizer/template/parser interfaces, family registration).
- **2026-10-17 - B11: GPUs with a small buffer limit.** The head is computed in parts
  (Adreno X1-85, 128 MB per binding).
- **2026-10-17 - B10: `matvec8.comp` Q8_0 on the Adreno X1-85.** The word index is computed
  without the carry the Adreno compiler lost.
- **2026-10-17 - B7: embedding context stays at 512 tokens** (decision). RAG splits documents
  into chunks anyway (`ChunkText`), short chunks match more precisely, attention stays small,
  and vectors stored by lembed (contract v1) stay compatible. A longer text is rejected, not
  truncated; a larger limit only when a use case needs whole long texts as one vector.
- **2026-10-17 - B6: `scripts/build-delphi-demos.ps1`** for Delphi 13 and Delphi 7; Delphi
  attention no longer allocates per call.
- **2026-10-17 - B5: platform runs refreshed** in the README table, Windows ARM64 inference
  for the first time.
- **2026-10-17 - B3: CUDA backend** (C1-C5c: driver API loaded at runtime, embedded PTX, the
  whole forward pass on the card, decode as a CUDA graph - faster than Vulkan).
- **2026-10-17 - B2: Q4_0 unpacking** (Pascal word-wise, NEON); Q4_0 decode at or above Q8_0
  on ARM and x64.
- **2026-10-17 - B1: K-quant two-row kernels** completed with Q6_K and AVX2 (Q4_K_M prefill
  462 to 579 tokens/s on an i9-14900K).
- **2026-10-17 - B8: decode attention for long context.** Half-float KV cache (default on)
  and `attndec.comp` on Apple GPUs (M2 Pro at 4000 tokens 74 instead of 43 tokens/s).
- **2026-10-16 - B8: Vulkan on macOS (MoltenVK).** `matvec8.comp`, `gemm8.comp` and
  `flash.comp`; the GPU beats the CPU of the M2 Pro at 200 tokens in prefill and decode.
- **2026-10-16 - B9: test for Vulkan attention heads above 128.**
- **2026-10-16 - B1: Q4_K two-row kernel** (NEON; Q4_K_M prefill 275 to 299 tokens/s on a
  Snapdragon X).
