# Native Inference in Pascal — Plan

> **Status (2026-10-14):** Phase 0, 1a and 1b are done: BGE-M3 runs natively from text to
> vector, in FP32 against PyTorch and from the same Q8 GGUF as lembed against the oracle
> (token IDs, cosine, nDCG@10 - see there). 1c is done on aarch64 and x86_64 (AVX2):
> on x86_64 1.6 times (Linux) to twice (Windows) as fast as lembed, on aarch64 on par to faster, in each case
> with less memory; on Linux x86_64 (production) all suites and the
> corpus gate are green, a 90-minute soak test passed; in the backend it is the recommended
> provider (`AI_EMBED_PROVIDER=native`). Phase 1c is thus complete.
> Phase 2 (Qwen3 decoder) is done up to 2c: tokenizer and chat template match
> transformers in every reference case, and the greedy output of Qwen3-0.6B in FP32 is
> token-identical for all seven reference prompts - the gate of phase 2. 2d has been done since
> 2026-10-15: `mormot.ai.llm.native` puts the model behind `ILlmClient`, and the
> agent loop calls tools with it. Phase 2 is complete; phase 3 (speed) comes next.
> The basis is the user's draft
> ("Plan: Native Embedding and LLM Inference in Pascal", 2026-10-14). It was merged with the
> existing plan for embeddings ([native-embeddings.md](native-embeddings.md),
> "Option D") and agreed with Codex, which checked it against code, model file and
> reference data. The platform findings below were measured on 2026-10-14.
> Classification: [CONCEPT.md §5](../CONCEPT.md).

## Goal

A dedicated inference engine in pure Object Pascal for all platforms that mORMot2
supports (FPC and Delphi). It starts with **BGE-M3** (embeddings, replaces
`lembed0` + `libllama`/`ggml`) and is followed by **decoder LLMs** such as Qwen3. At run time
there is no dependency on foreign repositories and no copyleft templates.

**What changes with this:** So far neural-api was the strategic backend for native
inference (CONCEPT.md §5). That is dropped. The contribution offer
[neural-api#225](https://github.com/joaopauloschuler/neural-api/issues/225) has been closed as "not planned" since
2026-10-14. The dedicated engine takes over both: embedder
**and** generative `ILlmClient`. "Option D" from native-embeddings.md goes into
this plan as phase 1.

## Architecture

Each layer has a narrow, non-generic interface. New formats, backends,
tokenizers or models are added without changing existing code.

Style: like the rest of the extension **in the style of mORMot2** — rules in
[CONCEPT.md §1](../CONCEPT.md). For the engine this mainly means: no generics and
no anonymous methods (Delphi 7), mORMot building blocks for threads and buffers, no
heap allocation in the compute loops.

Location (decided): in the subfolder **`src/infer/`** of this repo. This is a clear
boundary, without a second repo and without a deep directory hierarchy. mORMot2 itself
also organizes by `src/<area>/`. The build scripts must add the path; today
they only know `src/`.

| Unit | Content |
|---|---|
| `mormot.ai.infer.tensor` | Tensor, data types (F32, F16, BF16, Q8_0, Q4_0 …), shapes |
| `mormot.ai.infer.memory` | Memory mapping (windows for Win32 only for models above 1.5 GB), scratch buffers |
| `mormot.ai.infer.loader.safetensors` | safetensors reader |
| `mormot.ai.infer.loader.gguf` | GGUF v3 reader, robust against corrupted files |
| `mormot.ai.infer.backend` | Backend interface, capability query, fallback |
| `mormot.ai.infer.backend.cpu` | Pascal reference + SIMD kernels (NEON, AVX2) |
| `mormot.ai.infer.tokenizer.ugm` | Unigram/SentencePiece incl. `precompiled_charsmap` |
| `mormot.ai.infer.tokenizer.bpe` | Byte-level BPE (Qwen) |
| `mormot.ai.infer.model.registry` | Models by `model_type` |
| `mormot.ai.infer.model.xlmr` | XLM-RoBERTa / BERT encoder (BGE-M3) |
| `mormot.ai.infer.model.qwen` | Qwen decoder |
| `mormot.ai.infer.pipeline.embed` | Pooling (CLS / mean / last token), normalization |
| `mormot.ai.infer.pipeline.generate` | KV cache, sampler chain, stop handling |

Public adapters sit next to the existing ones in `src/`:
- `mormot.ai.embed.native` with `TNativeEmbedder: IEmbedder`. The interface fits
  unchanged.
- `mormot.ai.llm.native` with `TNativeLlmClient: ILlmClient`. Completion and streaming
  including tool-call data fit. The engine itself must, however, provide the chat template,
  the parsing of tool arguments, stop tokens and the buffering of incomplete UTF-8 sequences.
  Inference settings come through an optional additional interface,
  **not** through the HTTP fields of `TLlmProviderConfig`.

**The native engine is one implementation among several.** Behind the same
interfaces `ILlmClient` and `IEmbedder` there already are today:

| Route | Chat (`ILlmClient`) | Embeddings (`IEmbedder`) |
|---|---|---|
| OpenAI-compatible: OpenAI, **IONOS AI Model Hub**, **Ollama**, LiteLLM, vLLM … | `TLlmClient` with `OpenAIConfig`/`OllamaConfig`/`LiteLLMConfig`/`LlmConfigFromEnv` (any `BaseUrl` + key) | `TProviderEmbedder` via `/embeddings` |
| Anthropic | `TAnthropicClient` | – |
| local with C library | – | `TLembedEmbedder` |
| **native (this plan)** | `TNativeLlmClient` | `TNativeEmbedder` |

Which route applies is decided by the consumer's configuration, never by an `{$ifdef}`. A
vector space stays bound to **one** model (reference contract): bge-m3 via IONOS
and bge-m3 locally are interchangeable only if their vectors pass the parity test against
the reference. Otherwise the index must be rebuilt. The consumer still lacks the
`provider` selection for embeddings (the backend factory only knows `none`/`lembed`).

### What the engine behind `ILlmClient` must provide

Everything that builds on `ILlmClient` and `IEmbedder` today stays unchanged and
works with the engine, **as soon as** it delivers the respective capability:
- agent loop `TLlmAgent`;
- MCP bridge `mormot.ai.agent.mcp`;
- structured output `ChatStructured`;
- RAG `TLlmRag` and the MCP tool `search_docs`;
- native store.

The engine itself must provide the capability. A cloud provider delivers it through its
API:

| Capability | via a provider | native |
|---|---|---|
| Chat + streaming | ✓ | Phase 2: tokens go directly from the decode loop to the streaming callback |
| Tool calls (agent loop, MCP tools) | ✓ | Phase 2. What the engine must provide for this:<br>• put the tool schema into the chat template<br>• translate the model's tool-call output (for Qwen3 JSON in `<tool_call>`) into `TLlmToolCall`<br>The agent loop stays the same. |
| Structured output | ✓ (`response_format`) | Point 10 (2026-12-05): `json_object` and `json_schema` (subset, everything else rejected) guaranteed by constrained decoding - JSON schema → grammar → mask over the logits, greedy and sampled, Qwen3 family, gpt-oss, Gemma 4; not together with tools (backlog B27). |
| Vision | ✓ | not planned (would need an image encoder, such as Qwen-VL) |
| Embeddings for RAG | ✓ (`TProviderEmbedder`) | Phase 1 (`TNativeEmbedder`) |

### Design decisions

**Configurable blocks instead of one class per model.** A transformer block is assembled from
the model configuration:

| Property | Variants |
|---|---|
| Normalization | LayerNorm, RMSNorm |
| Position of the norm | pre-norm, post-norm |
| FFN | GELU, SwiGLU |
| Positions | absolute, RoPE |
| Attention | MHA, GQA; optional Q/K norm |
| Head size | from the configuration (`head_dim`), **not** `hidden / heads` |
| Mask | bidirectional, causal |
| Bias | on/off per projection |

Qwen3 is nevertheless **not** just "llama2.c plus configuration". It needs Q/K norm, and
Qwen3-0.6B has `head_dim = 128`, although 1024 / 16 would be 64. The registry comes into being only
with the second model: no building ahead of need.

**Backend without generics and without anonymous methods.** Delphi 7 knows neither,
FPC 3.2.2 has no anonymous methods. The structure:
- **one** interface with typed operations (MatMul, Add, LayerNorm, RMSNorm,
  RoPE, Softmax, GELU, SiLU, Attention), implemented by a virtual base class;
- internally tables of procedure pointers for the scalar and SIMD kernels, chosen **once** at
  start by the CPU detection of mORMot2;
- **no** interface object per operation.

**Fallback per operation.** Each backend reports its support per operation **and**
data type/layout/shape. The CPU reference is used only on "not supported",
never after a run-time error. For the GPU phase, device assignment, buffer residency
and scratch memory belong in the design beforehand: A silent CPU fallback in the middle of the graph
otherwise costs copies and synchronization that nobody sees.

**The CPU reference is mandatory.** Each operation exists first in pure Pascal. It runs
everywhere, also under Delphi 7, and is the yardstick for all optimized paths.

**Threads.** `TSynParallelProcess` fits coarse row blocks, but has two
properties one has to know: Calls on **one** pool run one after the other, and
execution is synchronous. Therefore:
- a dedicated executor with explicit assignment;
- thresholds below which nothing is parallelized;
- never call the same pool recursively.

**Tokenizer.** One core with adapters for `tokenizer.json` (Hugging Face) and the
GGUF metadata. Equal charsmap bytes do not yet prove the same behavior:
whitespace, special tokens and post-processing are checked individually against the reference.
User text is tokenized with `parse_special = false` (reference contract v1).

**Positions in BGE-M3.** The original configuration has 8194 positions, the GGUF holds
8192, because the XLM-R offset (+2) was removed during conversion. This handling
stays explicit in the code per format and is never "fitted by calculation".

## Phases

Order (agreed with Codex): Errors are easiest to find in the FP32 path. The usable replacement for lembed (GGUF/Q8) comes **before** the decoder, so that the
first gain does not wait behind the largest scope.

### Phase 0 — Foundation

- ~~Decide the license~~ — **decided 2026-10-14**: mORMot triple license
  (MPL 1.1 / GPL 2.0 / LGPL 2.1) for the whole repo, also for `src/infer/`.
- Python reference script with `transformers`, checked in under `tools/`. The following is
  fixed: Python and package versions, model revision and hashes, FP32,
  `eval()` mode, attention implementation, tokenizer settings. The binding
  reference environment is **CPU on WSL aarch64**; GPU outputs later serve only as
  comparison.
- Checked in (`tests/data/infer-ref/`):
  - manifest;
  - token IDs, masks, positions;
  - final embeddings;
  - **complete** intermediate tensors for a few short cases (16 tokens × 24 layers ≈
    1.5 MiB per case).

  Hashes or sample values are not enough: They do not locate a numerical error and
  change already with harmless rounding differences.
- **Not** checked in (gitignored, generated on demand): activations over the whole
  corpus, attention matrices, model files.
- Tiny deterministic model and operator fixtures, so that the daily test suite
  runs without the 2 GB weights.
- Test framework: mORMot `TSynTestCase` like the existing suites. Comparisons via maximum
  absolute and relative deviation, cosine **and** norm. Cosine alone overlooks
  scaling errors.

**Done when:** the reference data for BGE-M3 exist and a test against the tiny
fixtures runs.

**Done (2026-10-14).** Result:
- Tool [tools/infer-ref/](../tools/infer-ref/) with a fixed environment (Python 3.12.13,
  torch 2.14.1+cpu, transformers 5.19.0); data in
  [tests/data/infer-ref/](../tests/data/infer-ref/) (about 7 MiB): operator fixtures,
  tiny XLM-R, six BGE-M3 cases with all 25 states plus a padded batch,
  FP32 vectors of the embed-de corpus. Model revision, file hashes and environment are in
  the manifests and in [UPSTREAM_BASE](../UPSTREAM_BASE).
- Two runs produce byte-identical blobs and a byte-identical `model.safetensors`.
- Suite `infer.tests` (`scripts/run-fpc-infer-tests.sh`, `-Suite infer` in both
  Delphi scripts), 149 assertions green under FPC 3.2.4 and 3.2.2 (aarch64-linux),
  Delphi 13 (Win64) and Delphi 7 (Win32). It tests the **test framework**, not yet a
  Pascal forward pass:
  - integrity (hashes);
  - rejection of corrupted data;
  - counterproofs for `InferCompare` (scaling, outliers, NaN/Inf);
  - internal consistency of the references.

  Counterproofs: A removed normalization, a flipped byte, a removed
  overflow guard in the loader and an overstretched cosine threshold make the run
  fail.

Findings that go into phase 1:
- **No safetensors for BGE-M3.** The revision contains only `pytorch_model.bin`
  (pickle). The tool converts to F32 safetensors (`vendor/models/bge-m3/`,
  gitignored) and checks tensors and forward pass against the source. Phase 1a reads this
  file.
- **Special tokens in text.** `tokenizer.json` lists `<s>` as an entry of the
  Unigram vocabulary. The HF tokenizer therefore recognizes it in text even with
  `split_special_tokens` or `encode_special_tokens` (measured, manifest
  `tokenizer_checks`). The reference IDs come
  from SentencePiece (`sentencepiece.bpe.model`), which never recognizes control symbols in text,
  with fairseq offset. For all texts without such a literal both are equal (checked).
  The native tokenizer must leave out the control entries when splitting.
- **FP32 against lembed-Q8:** cosine at least 0.99868, on average 0.99929 over the 262
  corpus documents.
- **Batch against single run:** bit-identical for the tiny model. For BGE-M3 the
  padded row deviates by at most 1.3e-7 (summation order). The engine tests
  therefore compare with a tolerance, not bit-exactly.

### Phase 1 — BGE-M3 as a replacement for lembed

**1a. FP32 on the CPU**
- Tensor core, safetensors reader with memory mapping, naive MatMul in FP32.
- XLM-RoBERTa forward pass (looked up in candle and `modeling_xlm_roberta.py`).
- Unigram tokenizer from `tokenizer.json`, CLS pooling and L2 normalization. Control
  entries (`<s>`, `</s>`, `<pad>`, `<unk>`, `<mask>`) are not recognized in text
  (finding from phase 0). Behavior like SentencePiece, not like the HF tokenizer: The
  latter also deviates for C1 control characters, Hangul jamo and combining characters.

**Done when:**
- the token IDs are identical;
- every layer lies within fixed absolute and relative tolerances;
- the final embedding has cosine ≥ 0.9999 and a norm of 1 ± 1e-5;
- batch and single call deliver the same;
- padding does not change the results.

**Done (2026-10-14).** Units under `src/infer/`: `tensor`, `memory`,
`loader.safetensors`, `backend`, `backend.cpu`, `model.xlmr`, `tokenizer.ugm`,
`pipeline.embed` (`TInferEmbedder`). Result against the reference:
- Tokenizer: all 1348 cases of `bge-m3-tokens` with identical IDs and identical
  normalized text (320 corpus texts, 128 edge cases, 900 Unicode mixtures), also
  under Delphi 7/Win32. Ported from llama.cpp (MIT, origin in `UPSTREAM_BASE`).
- Encoder: all 25 states of the six cases and of the padded batch within
  atol 1e-4 / rtol 1e-3; measured at most 1.7e-5 absolute in the states and
  1.8e-7 in the final embedding (cosine 0.999999999999).
- Text to vector in a padded batch: cosine ≥ 0.9999 per text; more than 512
  tokens are rejected, never truncated.
- Suite `infer.tests`: 752 assertions green under FPC 3.2.4/3.2.2 and Delphi 13; under
  Delphi 7 all parts run except the real model (SKIP: the 2.3 GB F32 file does not
  quite fit into a 32-bit process, that comes with Q8 in 1b).
- The reference calculation sums throughout in double (each factor is widened before
  the multiplication), so that x87, SSE and NEON deliver the same reference. A
  later SIMD path in FP32 is checked against this reference.
- Speed (scalar, one thread, aarch64): about 35 s for the six cases and the batch.
  Speed is the topic of 1c.

**1b. GGUF/Q8_0 — the same asset as lembed** (formerly "steps 3 and 4" in
native-embeddings.md)
- GGUF reader, Q8_0 dequantization or Q8_0×F32 kernel.
- Tokenizer adapter for the GGUF metadata.

**Done when:**
- the token IDs are identical to lembed on at least 1000 Unicode cases. Literal
  special-token strings (`<s>`, `</s>`, `<pad>`) in the text are checked **separately** against the
  intended behavior `parse_special = false`, not against lembed (which reads them as
  control tokens);
- corrupted files are reliably rejected;
- the cosine against the reference vectors from `tests/data/embed-de` (lembed) is ≥ 0.999;
- **nDCG@10 ≥ 0.8863** is reached, that is at most 1 percentage point below 0.8963.

Reference contract v1 is bound to **exactly this** Q8 GGUF, 512 tokens and the behavior of the
special tokens. A passed FP32 test (1a) therefore does **not** yet prove
compatibility with vectors that are already stored. Both references keep separate
identities (contract, fingerprint).

**Done (2026-10-14).** New: `loader.gguf`; GGUF constructors in `model.xlmr`,
`tokenizer.ugm` and `pipeline.embed` (`TInferEmbedder.CreateFromGguf`); Q8_0 as a
block type in `tensor`; `Linear` takes typed weights (`TInferWeight`). Result:
- **Computation path, measured before the build** (PyTorch with the Q8 weights against the
  lembed vectors of the 320 corpus texts): Q8 weights with F32 activations reach
  only cosine 0.99829 (one text below 0.999). Only when the activations are quantized to Q8_0 before every matrix multiplication, as in ggml, is every text above it
  (min 0.99949). The FP16 tanh-GELU table of ggml was worse (min 0.99883),
  so the exact GELU stays. The engine thus computes like ggml-cpu on aarch64:
  scale `max|x|/127` in FP16, `x·(1/d)` rounded to the nearest even number
  (NEON and AVX round this way, the C reference of ggml does not), integer block sums.
  The AVX path forms the reciprocal as `127/max|x|` and can shift a borderline case by one
  step: byte-identical to the aarch64 oracle, not to every ggml build.
- **Positions:** The converter of llama.cpp drops the first pad + 1 rows
  (8192 instead of 8194). The rule is in the code per format (`FirstPosition`: pad + 1 for
  safetensors, 0 for GGUF) and is tested with a counterproof.
- **Token IDs:** all 1318 cases without a special-token literal identical to lembed, all
  1348 identical to SentencePiece. The test checks the 30 literal cases separately: lembed
  reads control tokens there in 24 cases, the engine reads text (`parse_special = false`).
  Pieces of type UNUSED (`[PAD250000]`) are never recognized in text by lembed either (extra cases).
- **Vectors and gate** (whole corpus, `LAI_INFER_GATE=1`): cosine against lembed
  at least 0.99953 (all 320 texts above 0.999), **nDCG@10 0.8989**
  (gate 0.8863, lembed 0.8963).
- **Gate without lembed (2027-01-02):** the test now compares with the FP32 vectors of
  `transformers` (`bge-m3-embed-de`) and with SentencePiece only. Measured with AVX2 on the i9-14900K,
  whole corpus in 15 s: cosine against FP32 at least 0.99850 (gate 0.998), nDCG@10 0.9018, the FP32
  vectors 0.8939, gate still 0.8863. The three texts with `[PAD250000]` moved to `bge-m3-tokens`;
  SentencePiece 0.2.2 gives the ids lembed gave. They cannot show whether the tokenizer leaves UNUSED
  pieces out: with its score of -10000 the piece loses to its characters either way (tried).
  Counterproofs: positions counted from 2 instead of 0 (cosine 0.967, nDCG@10 still 0.8992) and control
  pieces matched in text both fail.
- **Corrupted files:** about 30 targeted defects (counts, types, NUL, nesting,
  alignment, overlap, gaps, order), every truncation of the tiny file and 4096
  flipped header bytes end in `EInferError`, never in another error.
- **Fixtures from ggml itself** (`q8`, `tiny-gguf`, `lembed-tokens`): FP16 rounding,
  activation quantization byte-exact, Q8_0 dot product, a tiny XLM-R as GGUF
  with a 64-piece tokenizer.
- **Platforms:** `infer.tests` green under FPC 3.2.4/3.2.2, Delphi 13 and Delphi 7.
  Under Delphi 7/Win32 the real model now runs too: The Q8 GGUF (634 MB) fits
  entirely into the address space, mapping in windows is needed only for a larger model.
- **Speed** (scalar, one thread, aarch64): the whole corpus in about 51 min;
  lembed needs about 72 s. That is the topic of 1c.

**1c. Speed, measurement, switching over** (formerly "steps 5 and 6")
- Minimal SIMD for the Q8_0 dot product (NEON, AVX2) and threads over row blocks.

**Done when:**
- the throughput reaches at least 80 % of lembed, at no more than 125 % peak RSS;
- the throughput is stable under sustained load: soak test over 90 minutes under Linux x86_64,
  throttled to 16 threads, every vector bit-identical across all passes (`embed-bench …
  soak90 16`). The initial indexing of 2 million texts is extrapolated from this, not
  waited for: 28 h of full load would be unnecessary load for the machine (changed 2026-10-14, agreed with
  the user);
- the build under FPC 3.2.2/3.2.4 and Delphi 7 to 13 is green (Delphi 7 without
  a performance target).

After that, **native** becomes the default. lembed stays as an explicit fallback and as an
independent oracle until the native gates stand on all target platforms.

**Status 2026-10-14: part a (aarch64) done.** New: `kernels` (NEON, instructions as
encoding, because FPC 3.2 does not assemble NEON register lists), `threads` (dedicated pool),
`TInferCpuFastBackend` in `backend.cpu`, the adapter `mormot.ai.embed.native`
(`TNativeEmbedder`, `SharedNativeEmbedder`) and `demos/infer/embed-bench.lpr`.
- **Two computation contracts** (decided with Codex): `Exact = true` computes bit-identical to
  the scalar double reference, but running on all cores. The default computes like ggml in
  float lanes (Q8_0 linear: SDOT partial sums, scaled per block with dw·dx, reduced
  at the end of the row; attention in float; GELU via a cubic Hermite table, error < 1e-9)
  and is checked against the reference with a tolerance. In both modes the quantization of the activations (byte-identical to ggml, NEON like Pascal) and the
  integer block sums stay exact. A caller that finds the pool occupied computes with the same
  kernels on its own thread: the same bits, independent of the load.
- **erf new:** dedicated polynomial fit (`tools/infer-ref/fit_erf.py`, mpmath),
  relative error < 1e-14, about 20 ns instead of up to 200 ns per value.
- **Quality (fast path, whole corpus):** nDCG@10 **0.9004** (lembed 0.8963,
  gate 0.8863), cosine against lembed at least 0.99949; the corpus in 34 s instead of
  51 min on the reference.
- **Throughput** (Snapdragon X, WSL aarch64, whole corpus, measured alternately, model
  on the Linux file system - over `/mnt/d` the mapping costs about 25 %):

  | | lembed | native | Share |
  |---|---|---|---|
  | 4 cores (taskset, 4 threads each), round 1 / 2 | 267 / 216 tokens/s | 284 / 280 | 106 % / 130 % |
  | whole machine, each at default, round 1 / 2 | 251 / 222 | 285 / 238 | 113 % / 107 % |
  | 1 core, 40 texts | 114 | 96 | 84 % |
  | Peak RSS | 760 MB | 480 MB | 63 % |

  The default is two thirds of the cores: Letting all cores spin is slower in the VM.
  Under sustained load the laptop throttles; therefore the runs alternate.
- **Extrapolation of initial indexing:** 5.6 texts/s at ⌀ 51 tokens gives about 100 h
  for 2 million texts on this laptop (extrapolation; the gate is the soak test, see above).
- **Reviews:** Codex and Claude finders found, among other things, an ABA error in the pool (jobs
  with 8, 2, 8 entries could mix count and base - now a seqlock), an
  overflow of the ticket counter (now restart at 2^30 when idle), the lost
  `Exact` mode in the serial attention path, a Delphi 7 startup error (signaling
  NaN through the x87 FPU) and tests that let NaN through. All fixed, with a counterproof.

**Status 2026-10-14: part b (x86_64, AVX2) done.**
- **Kernels** in `kernels` under `{$ifdef CPUX64}{$ifdef ASMX64AVX1}`, selected at run time
  with AVX2 + FMA + F16C: the FP32 kernel 4×2 (vpsignb/vpmaddubsw/vpmaddwd like ggml, FMA
  with dw·dx), the quantizer (byte-identical to Pascal), the exact integer block sums
  (vpmovsxbw + vpmaddwd, also for -128) and the two float attention kernels.
- **One ABI for all:** Each kernel gets exactly one record with its parameters
  and room for the registers that the ABI demands back (under Win64 also xmm6 to
  xmm15). The asm body is thus the same for Win64 and System V, FPC and Delphi; a
  Pascal wrapper with the usual signature fills the record.
- **F16C as bytes:** FPC 3.2.2 does not know `vcvtph2ps`/`vcvtps2ph`; checked with objdump.
- **Contract of the FP32 kernel:** Activations lie in -127..127 (the quantizer
  never writes -128). The vpsignb trick of ggml requires this; the test adheres to it.
- **LayerNorm on all cores**, row by row, with the reference arithmetic per row: bit-identical
  in both modes. On the i9 it thus dropped from 26 % to 3 % of the time.
- **Measurement** (i9-14900K, Windows 11, FPC 3.2.2 win64; newer numbers, against other engines too, under
  "BGE-M3 on the CPU against other engines"): native
  1039 tokens/s against lembed 524 (×1.98), 377 MB against 514 MB peak memory, cosine
  ≥ 0.9991. The default (22 threads) is also the best value.
- **Windows throttles windowless processes** (power throttling/EcoQoS, e.g. started via SSH or
  as a service): Both engines then lose about half (lembed 187, native
  417). `embed-bench` turns this off for itself; a Windows service that embeds a lot
  should do the same.
- **Initial indexing, extrapolated:** 20 texts/s at ⌀ 51 tokens gives about 28 h
  for 2 million texts on the i9.

- **Linux x86_64** (Ubuntu 24.04 under WSL2 on the i9, FPC 3.2.2 as in the Docker build,
  2026-10-14): MCP 1257, LLM 656, inference 828 with corpus gate (nDCG@10 0.8994, cosine
  ≥ 0.99918), the System V path thus ran on hardware for the first time. Throughput native
  861 against lembed 544 tokens/s (×1.58), 439 against 755 MB.
- **Finding on the way:** The fixture `tests/data/infer-ref/tiny-gguf/model.gguf` fell under
  `*.gguf` in `.gitignore` and was missing in every fresh clone (26 failures). Now checked in with
  an exception.

- **Soak test passed** (2026-10-14, Linux x86_64 under WSL2 on the i9, FPC 3.2.2,
  16 threads, `embed-bench … soak90 16`): 90 minutes, 248 full passes over the
  corpus plus 268 texts, in total 79,628 texts and 4.05 million tokens. Throughput over all
  nine 10-minute intervals 744 to 752 tokens/s, RSS constantly 437 MB (peak 442):
  no dip and no growth observed. **0 vectors** deviate from the first pass
  (79,308 bit-exact comparisons). CPU at 88 to 90 °C, fan 100 %; microcode 0x12F
  (the Raptor Lake fix from 0x12B on is applied). By rough estimate (about 25,000
  pool tickets per text, in total about 2.0 billion) the ticket restart at 2^30 ran
  once; the program did not count it.
- **Initial indexing, extrapolated:** from the soak 14.7 texts/s with 16 threads, for
  2 million texts about 38 h under Linux; from the single measurement with the default of 22
  threads (861 tokens/s) about 33 h, not measured over sustained duration.

- **Switching over in the backend** (2026-10-14): provider `native` in
  `landrix.server.ai.Embedder` - needs only `AI_EMBED_MODEL_PATH`, `AI_EMBED_THREADS`
  optional; `.env.sample`, Docker docs and entrypoint list it as the recommended route,
  lembed stays as fallback and oracle. The feature switch stays at `none` by default
  (no model in RAM as long as nobody turns AI on). A real warmup test loads
  the 32 KB fixture `tiny-gguf` for this.
- **Load governor** (`mormot.ai.governor`, in the backend `GetBulkEmbedder` with
  `AI_BULK_*`): duty cycle, temperature threshold via Linux hwmon, throughput heuristic.
  Review finding on the way: sysfs reports 4096 bytes for every file, so `StringFromFile` returned
  empty strings - the temperature was never readable; now `StringFromFileNoSize`,
  with a regression test against the real `/sys` and a counterproof.

**Phase 1c is complete.** Only the first caller of the governor (an
indexing job in the backend) and a run on real sensor hardware remain open.

### Phase 2 — Decoder

- Skeleton after llama2.c (MIT), rebuilt on configurable blocks.
- First model **Qwen3-0.6B**: Q/K norm, `head_dim` from the configuration, GQA.
- Byte-level BPE, KV cache, greedy sampling.
- Chat template of the supported models fixed in Pascal.
- `mormot.ai.llm.native` behind `ILlmClient`, with streaming and tool calls.

**Done when:** Greedy sampling in FP32 is token-identical to
`transformers` for a fixed set of prompts.

**Status 2026-10-14:** 2-0 to 2c done, the gate is met. 2d is open.

- **2-0, reference data** (`tools/infer-ref/make_reference_qwen3.py`, Qwen/Qwen3-0.6B in
  revision `c1899de289a04d12100db370d81485cdf75e47ca`):
  - `qwen3-tokens`: 2416 cases for the tokenizer;
  - `qwen3-chat`: 21 conversations for the chat template, with tools, tool calls and
    thinking;
  - `tiny-qwen3`: a tiny Qwen3 with 2 layers, BF16 weights and `head_dim` 32
    instead of 64/4, with all states;
  - `qwen3`: seven prompts of the real model in FP32, with states, logits and
    48 greedy tokens each, together with the gap between the two best logits per step.
- **2a, tokenizer** (`mormot.ai.infer.unicode`, `mormot.ai.infer.tokenizer.bpe`):
  - NFC and the character classes of the split regex (`\p{L}`, `\p{N}`, `\s`) are in the code as
    generated tables. They were measured against the HF tokenizer itself and checked against it over all
    code points.
  - Finding on the way: The NFC of the HF tokenizer is based on older Unicode data than Python
    (15.0), with 1129 deviations. The tables therefore follow the tokenizer, not the
    newest Unicode version.
  - The regex does not run through a regex engine, but as a hand-written comparison
    of its seven alternatives. Fuzzing with 200,000 cases against the HF pre-tokenizer
    found no deviation.
  - BPE works with the same merge order as the tokenizers library: rank,
    then position, stale entries are skipped.
- **2a, chat template** (`mormot.ai.infer.chat`): The Jinja template of Qwen3 is rebuilt in
  Pascal. Tools are serialized like Python's `json.dumps`
  (`PythonJson`).
  - One deviation is intended: Control tokens come only from the template, message text
    always stays text. An `<|im_end|>` in a user's text therefore does not close its
    turn.
  - `PythonJson` rejects floats with more than 15 significant digits instead of guessing the
    binary rounding. Exception: the arguments of a call in the history - the parsers
    keep such a float as the model wrote it, and every template returns
    it that way (since 2026-10-25 also Gemma 4 and Qwen3.5), so that an
    agent loop does not fail in the next turn.
- **2b, forward pass** (`mormot.ai.infer.model.qwen3`):
  - Structure: RMSNorm, Q/K norm per head, RoPE, GQA, causal attention, SwiGLU, tied
    or separate LM head.
  - BF16 weights are widened exactly to F32 on loading.
  - Deviation from the reference: States and logits deviate by at most 9e-5
    (cosine 0.99999999998).
  - Rotation angles: They follow the float32 steps of the reference.
- **2c, KV cache and greedy:**
  - Logits via the cache are bit-identical to a full pass.
  - All seven prompts are token-identical, also one with only 0.0046 gap between the
    two best tokens and the tool call.
  - Counterproof: Keys at position 0 instead of at their cache position turn the
    cache test and the greedy gate red.
  - Times on the Snapdragon X (WSL, FP32, Pascal scalar code): 4 + 48 tokens in
    13 s, 193 + 20 tokens in 46 s. Phase 2 is deliberately built for correctness,
    speed is phase 3.
- **2d, done 2026-10-15:** `mormot.ai.llm.native` (`TNativeLlmClient`) behind
  `ILlmClient`.
  - Prompt: the chat template with an opened assistant turn. `enable_thinking` comes
    per request from `Extra.chat_template_kwargs` (as in vLLM), otherwise the
    default of the client applies (on, as with the model).
  - Response: `TQwen3OutputParser` reads token by token.
    - A `<think>` as the first token opens the thinking phase. As with vLLM it ends up
      as `reasoning_content` in `Raw`, never in `Content`.
    - Every `<tool_call>` block of strict JSON with exactly
      `{"name": …, "arguments": {…}}` becomes a `TLlmToolCall`. The arguments are written as
      by `json.dumps`, which is how the template renders them back in the history; only a float that
      `json.dumps` would round (more than 15 digits or outside the
      double range) stays as the model wrote it - a tool that reads its
      arguments as double rounds or refuses this value. Everything else
      stays visible as text.
    - A token can end in the middle of a UTF-8 character; these bytes wait for the
      next token. Invalid UTF-8 becomes U+FFFD.
    - Line breaks: at the start, at the end of the thinking phase and before a valid
      tool call they are dropped (the template writes its own there), at the end of a
      normal answer and before a block that stays text, they stay.
  - `ChatComplete` and `ChatStream` run through the same path, so the streamed answer
    is the complete one in pieces.
  - Stop: `<|im_end|>` and `<|endoftext|>`. Context limit: The last token is not
    fed back, a prompt of P tokens allows MaxPositions − P + 1 new ones.
  - Deliberately not yet: sampling (temperature is ignored, decoding is greedy),
    prompt cache (both there since 3b/3c), images and `ResponseFormat` (both are rejected with an
    error instead of being silently ignored).
  - Tests: parser, prompt and decoding without a real model (tiny byte tokenizer,
    the tiny Qwen3 at the context limit); with Qwen3-0.6B the reference prompts
    (`chat_en` "Paris", `chat_tool` calls `get_weather` with `{"city": "Berlin"}`,
    `chat_think` gives exactly the reference thinking phase, `chat_de` streamed exactly the
    reference text) and an agent loop with a tool. Counterproofs trigger, among others: context
    one token too tight, keeping the line break at the start or dropping it at the end,
    think detection off, an additional (even empty) key in the tool call, a
    4-byte character emitted too early.

Qwen3-Embedding is **not** a by-product: It needs its own, separately trained
checkpoint and its own input conventions, not only last-token pooling. It belongs to
"Afterwards".

### Phase 3 — Quantization and speed

- Q4_0, later K-quants (ggml, MIT, adopted selectively).
- Full SIMD kernels (AVX2, NEON) and multithreading.
- Sampler: temperature, top-k, top-p, stop tokens.
- Benchmarks per platform.

**Done when:** quantized models pass the reference tests with a fixed tolerance
and the benchmarks are documented.

**3a, done 2026-10-15: speed of the decoder.**

- Finding (`demos/infer/llm-bench`, Snapdragon X, 8 threads): F32 managed 2.7 tokens/s in prefill
  and 1.6 tokens/s in decoding. 96 and 93 % of the time went into `Linear`, because
  the F32 branch of the fast backend was still the scalar reference loop.
- Implemented:
  - **Q8_0 weights:** `TQwen3Model.Create(…, idtQ8_0)` quantizes every matrix on
    loading row by row, byte-identical to ggml (also the tied head). The embedding
    then reads the row from the file per token. A NaN, an infinity or a
    weight beyond the Q8_0 range is rejected on loading.
  - **F32 in float mode:** `LinearTileWork` computes every tile with `InferDotsF32`
    (NEON, AVX2); `Exact` stays the bit-identical reference loop.
  - **Attention as backend operation** `CausalAttention` (`ioCausalAttention`): The
    reference backend computes in double as in phase 2. The fast one distributes head times
    8-row block over the pool, bit-identical with `Exact`, otherwise with float kernels.
- Measurement (200 / 1000 tokens of prompt, then 32 new; one run, the laptop throttles under
  sustained load):

  | | Prefill | Decode | Memory peak |
  |---|---|---|---|
  | F32 before, 200 | 2.7 tokens/s | 1.6 tokens/s | 3.8 GB |
  | F32, 200 | 103 tokens/s | 24 tokens/s | 3.8 GB |
  | F32, 1000 | 87 tokens/s | 5 tokens/s | 4.2 GB |
  | Q8_0, 200 | 246 tokens/s | 36 tokens/s | 2.2 GB |
  | Q8_0, 1000 | 157 tokens/s | 20 tokens/s | 2.6 GB |

  With Q8_0 and a long prompt, more than half of the time now goes into norms,
  RoPE, SwiGLU and the attention: That is the next lever.
- Fidelity:
  - F32 in float mode: Greedy stays token-identical on all seven reference prompts.
  - Q8_0: gate in `Qwen3Q8AgainstReference`. Cosine of the logits ≥ 0.98, at most
    3 logits deviation, greedy equal up to the first step at which the reference had
    less than 0.5 lead (measured at most 0.27). Most sensitive is
    `chat_tool` (193 tokens): in exact arithmetic cosine 0.9935 and 1.72 deviation,
    bit-identical on aarch64 and x86_64; with NEON 0.9965 / 1.36, with AVX2 0.9868 / 2.11.
    Float against exact Q8_0 computation alone: cosine 0.998 to 0.999, up to 0.95
    deviation, on both platforms. Presumed cause, not measured internally: A
    changed rounding flips individual int8 activations of the next layer. A
    broken quantizer misses the gate
    by far (shifted rows: cosine 0.23, deviation 24).
  - Finding: With Q8_0, Qwen3-0.6B answers the weather question of `chat_tool` itself
    ("Das …") instead of calling `get_weather` (reference gap 0.22). An experiment with
    quantized weights and F32 activations flips the same way, an F32 head does not
    help: The cause is the rounding of the weights, not our code. `TNativeLlmClient`
    therefore loads F32 by default, Q8_0 is an option. (Since B15, 2026-10-19,
    Q8_0 is the default and F32 the choice for tests and comparisons.)
- Counterproofs that trigger: Q8 rows shifted, attention without scaling,
  wrong KV head assignment, F32 tile too short, float attention in Exact mode,
  reference branch with one key too few, Q8 head equal to the embedding, missing
  NaN and range check, bias query removed, SIMD path with zero inputs.
**3b, done 2026-10-15: sampler** (`mormot.ai.infer.sampler`).

- The Hugging Face warpers in their order: temperature, top-k, top-p on
  what top-k leaves over, min-p; then a draw. Like transformers, top-k also keeps
  the tokens that are tied with the k-th. Temperature 0 (and anything below
  1e-30) is exactly the previous greedy (`InferArgMax`, moved here from the model).
- Exact without sorting the vocabulary: The probabilities are summed over all
  tokens, then a threshold drops until all tokens that the filters keep
  lie above it; only these are sorted.
- Repeatable: a dedicated splitmix64 generator. The same seed delivers the same random
  stream on every compiler and every CPU, so the same tokens, as long as the
  logits are equal (SIMD and `Exp` can shift a draw that falls exactly on a boundary). The test checks a sequence computed independently in Python; FPC
  aarch64 and Delphi 7 draw it identically. Draws identical to torch do not
  exist (different generator), only the same distribution.
- NaN, infinity and settings outside the range are rejected, via
  their bits (a comparison with NaN raises `EInvalidOp` under FPC).
- Client: The defaults come from the model's `generation_config.json`, as with vLLM
  (Qwen3: 0.6 / top-k 20 / top-p 0.95; without the file greedy). A request overrides
  them with `Temperature` (0 = greedy) and `Extra` `top_p`, `top_k`, `min_p`, `seed`,
  the field names of OpenAI and vLLM; without a seed every request draws a random one.
  The filters only shape a sampled draw: Without `generation_config.json` the
  defaults are greedy, and a request with only `top_p` stays greedy (vLLM would then
  sample with temperature 1). Boolean values do not count as a number.
- Tests: distributions over 70,000 draws against the exact probabilities
  (each filter alone and combined, top-p against the whole mass), NaN and -Inf,
  the fixed seed sequence, a vocabulary of 151,936 tokens against a nucleus determined
  by bisection, `generation_config.json` and the overrides; with Qwen3-0.6B:
  the same seed gives the same answer. Counterproofs (top-p against the candidates, seed
  ignored, temperature not applied, top-k off by one) trigger.

**3c, done 2026-10-15: prompt cache.**

- An agent loop or chat sends the whole history with every round, one round
  longer. The KV cache of a position depends only on the tokens up to that point; what is the same at
  the start therefore does not have to be recomputed.
- `TQwen3Context` remembers the token of every cached position. `TQwen3Model.Reuse`
  keeps the common start with the new prompt (at most all tokens except
  the last, which is computed for the logits; nothing from the context of another
  model) and forgets the rest.
- `NativeDecode` optionally takes a context and reports how many prompt tokens came from
  it. `TNativePromptCache` holds the contexts of finished requests (thread-safe;
  the one with the longest common start wins, the longest unused one is
  evicted). `TNativeLlmClient.Cache` has one slot; `Cache.Slots := 0` turns it off
  and frees the memory. The context of a failed request is
  discarded, not put back.
- The answer stays the same: The logits after a reused start are
  bit-identical to a fresh pass, on the reference and the fast backend,
  also with Q8_0 (every row is computed independently of the number of rows).
- Memory: a context holds 2 × layers × KvHeads × HeadDim singles per token of its
  capacity, for Qwen3-0.6B 224 KB per token, so 896 MB for 4096 tokens, plus
  intermediate buffers for the longest prompt (about 60 KB per token). Therefore
  only one slot by default.
- Measurement (Snapdragon, F32): The agent loop of the test (tool call, then answer)
  needs 2.5 s with cache instead of 3.5 s; the second round takes over 153 tokens.
- Tests: bit-identical logits for common start, equal and shorter prompt;
  `Truncate`, `Id`, a foreign model; the pool (longest start, LRU, slots, Clear);
  `NativeDecode` in the held context gives the same answer as fresh; with
  Qwen3-0.6B the second agent round hits the cache and answers the same as without cache.
  Nine counterproofs (owner ignored, whole prompt kept, IDs not
  stored, Truncate upwards, first instead of longest hit, LRU reversed,
  full list newly created, slots shortened wrongly, client without cache) trigger.

**3d, done 2026-10-15: norms, RoPE, SwiGLU and the growth of the KV cache.**

- Measured before (Q8_0, 200 tokens): 45 % of the prefill and 19 % of the decoding were
  outside the matrix products and the attention, in RMSNorm, RoPE and SwiGLU, which ran
  on one thread in the model. `llm-bench` now reports every operation separately.
- RMSNorm, SwiGLU and RoPE are backend operations (`ioRmsNorm`, `ioSwiGlu`,
  `ioRope`). The reference computes exactly as the model did before; the fast backend
  distributes rows or sections over the pool, with the same arithmetic. Thus
  everything stays bit-identical, in both modes, and no gate changes. SIMD is no longer
  worthwhile here: Together the three stay below 10 %.
- RoPE: `Forward` computes cos and sin once per position, instead of per layer and per Q and K
  (56 times the same for Qwen3-0.6B).
- KV cache: On its first growth it grew to exactly the prompt length, so that already the
  first decoded token copied the whole cache (about 300 ms at 1000 tokens). It
  now grows to double and at least a quarter above the need.
- Measurement (Snapdragon, 8 threads, one run; measured before on the same day):

  | | Prefill | Decode | Memory peak |
  |---|---|---|---|
  | F32, 200, before | 167 tokens/s | 30 tokens/s | 3.8 GB |
  | F32, 200 | 203 tokens/s | 33 tokens/s | 3.8 GB |
  | F32, 1000 | 138 tokens/s | 24 tokens/s | 4.1 GB |
  | Q8_0, 200, before | 282 tokens/s | 53 tokens/s | 2.1 GB |
  | Q8_0, 200 | 498 tokens/s | 64 tokens/s | 2.1 GB |
  | Q8_0, 1000 | 240 tokens/s | 40 tokens/s | 2.4 GB |

  At 1000 tokens half of the prefill now goes into the attention; it is the
  next lever for long prompts.
- Tests: RMSNorm, SwiGLU and RoPE bit-identical to the reference in all modes (below, at and
  above the thresholds, in place) and the reference against the formulas; the Qwen3 gates
  unchanged green. Counterproofs (row and section offset, wrong RoPE row,
  position without predecessor, SiLU without single rounding) trigger.

**3f, macOS done 2026-10-15: benchmark on the Apple M2 Pro** (FPC 3.2.4, 7 threads,
NEON dotprod; two runs, up to 12 % apart). The infer suite runs there green with all
models (2010 checks, as on the Snapdragon).

| | Prefill | Decode | Memory peak |
|---|---|---|---|
| F32, 200 | 162–181 tokens/s | 42 tokens/s | 3.8 GB |
| Q8_0, 200 | 515–562 tokens/s | 70–75 tokens/s | 2.1 GB |
| F32, 1000 | 147–160 tokens/s | 31–32 tokens/s | 4.1 GB |
| Q8_0, 1000 | 371–408 tokens/s | 44–47 tokens/s | 2.4 GB |

The M2 Pro decodes 9 to 33 % faster than the Snapdragon (probably the higher
memory bandwidth, not measured); `llm-bench` now measures the memory peak under macOS too
(`getrusage`).

**3e-1, done 2026-10-15: Q4_0 (experimental).**

- `idtQ4_0`: 32 values per block, one FP16 scale, nibbles (18 bytes). The quantizer
  `InferQuantizeRowQ4_0` delivers the bytes of ggml's `quantize_row_q4_0_ref` (d = the
  signed first value of largest magnitude / −8, q = min(15, trunc(x/d + 8.5)),
  every step in single), `InferRowToF32` dequantizes, the GGUF reader accepts Q4_0
  (ggml type 2).
- `Linear` with Q4_0: A Q4_0 block is losslessly a Q8_0 block with the same scale
  (q − 8). The reference backend unpacks the matrix, the fast one per tile of 16
  rows; after that the Q8_0 kernels compute unchanged, `Exact` stays bit-identical.
- Qwen3: `TQwen3Model.Create(…, idtQ4_0)` quantizes the layers to Q4_0, the head to
  Q8_0 (as llama.cpp keeps the output head finer).
- Check against ggml itself (new reference target `q4` in `tools/infer-ref`): bytes of the
  quantizer (first largest magnitude with sign, sums exactly at .5 and whole
  numbers, zero block, tiny and large values, clamping at 15), dequantization, Linear
  against `ggml_vec_dot_q4_0_q8_0`.
- Result on Qwen3-0.6B: too coarse. The logits are at cosine 0.76 to 0.96 (error
  up to 9.6), greedy leaves the reference in part already at the second token, `chat_tool`
  no longer calls the tool. The gate therefore checks only bounds that a broken
  quantizer misses by far.
- **Open: dedicated kernels.** Without them Q4_0 decodes half as fast as Q8_0 (31 instead of 63
  tokens/s, Snapdragon): Unpacking in Pascal per tile and token costs more than the
  halved memory bandwidth saves. ggml solves this with fused kernels (the nibbles in
  the registers and multiplied right away, NEON and AVX2) and on ARM additionally
  with repacking (Q4_0 rows interleaved to 4×4 or 8×4 on loading, one kernel computes
  4 or 8 rows). Worthwhile mainly for larger Qwen3 models (4B, 8B), for which 4 bits
  are enough in quality. Memory drops noticeably only with ready-quantized GGUF files
  (today 1.9 instead of 2.1 GB, because the BF16 file stays mapped).
- *B2 (2026-10-17):* The unpacking was the bottleneck, not the computation. `InferQ4ToQ8`
  now unpacks eight nibbles per Int64, bitwise only (`Q4Minus8`, on x86, x64 and
  aarch64; otherwise bytewise because of unaligned accesses), plus `Q4UnpackNeon` for
  every aarch64. Decode, Qwen3-0.6B Q4_0, 32 tokens: Snapdragon X 30 → 57 (Pascal)
  → 70–78 tokens/s (NEON), Q8_0 there 58–66; M2 Pro 28.5 → 84. A fused kernel
  is thus not needed for the goal "≥ Q8_0". On the i9-14900K the Pascal unpacking
  alone is enough: 64 → 79 tokens/s, Q8_0 there 71–73; an AVX2 unpacker is
  put on hold (at most about 1 ms per token).
- Next (decision 2026-10-15): 3e-2 load Qwen3 directly from GGUF, 3e-3 Q4_K/Q6_K (the
  Q4_K_M mix) with fused NEON and AVX2 kernels after the ggml model.

**3e-2, done 2026-10-15: Qwen3 directly from GGUF** (`TQwen3Model.CreateFromGguf`).

- The settings come from the metadata (`qwen3.block_count`, `…embedding_length`,
  `…attention.key_length` as head width, `…context_length`, `…rope.freq_base`,
  `…layer_norm_rms_epsilon`), the tensors under llama.cpp's names (`token_embd`,
  `blk.N.attn_q` … `ffn_down`, `output_norm`, `output`). If `output.weight` is missing,
  the head is tied to `token_embd`. Q8_0 and Q4_0 matrices are used directly from the
  mapped file (every FP16 scale checked for finiteness on loading), F32 likewise,
  F16 and BF16 widened to F32; the embedding is read per token from the file type.
- Rejected: another architecture, RoPE scaling, sliding window, a missing,
  additional or wrongly shaped tensor, an infinite scale.
- Two rounding findings on the way, both checked against ggml itself:
  - A GGUF writer quantizes Q8_0 **weights** with `quantize_row_q8_0_ref`:
    Ties are rounded away from zero (`roundf`), for the activations
    to the even number. Loading from safetensors used the activation rule so far,
    and BF16 weights (8 mantissa bits) do hit such ties. New:
    `InferQuantizeRowQ8_0Ref` for weights; the Q8_0 gate is then somewhat closer to
    FP32 (`chat_tool`: cosine 0.9972 instead of 0.9965 with NEON).
  - Q4_0: The built ggml libraries compute `x · (1/d) + 8.5` as a fused
    multiply-add (GCC combines it on aarch64 and with `-march=native` on x86),
    that is with one rounding instead of two. The quantizer now computes likewise (product
    exact in double); with two roundings some bytes deviated for the tiny model.
- Tests without a large model: a tiny Qwen3 as GGUF (`tiny-qwen3-gguf`, written by ggml's
  quantizers): settings as in `config.json`, every matrix byte-identical
  to our quantization (Q8_0 and Q4_0), logits against FP32, `Exact` bit-identical, F16
  with its own `output.weight`, eight corrupted files rejected.
- With Qwen's own file (`Qwen/Qwen3-0.6B-GGUF`, `Qwen3-0.6B-Q8_0.gguf`, revision
  `23749fe`, SHA-256 `9465e63a…`, as `vendor/models/qwen3-0.6b-q8_0.gguf`): It comes
  from other weights than the BF16 release of our reference
  (`token_embd` is byte-identical to ggml's quantizer applied to it, in the layers the
  scales of most blocks and the values deviate by a few percent). What is checked therefore is:
  every matrix with cosine ≥ 0.999 against its BF16 weights (measured 0.9998; a wrongly
  assigned one would be near 0) and the Q8_0 gate with greedy threshold 1 instead of 0.5 (`raw_fox`
  deviates at a step at which the reference was safe by 0.71). Qwen's file too does not call
  the tool in `chat_tool`.
- Loading: under Windows 0.4 s (the file is mapped, every scale read once), in
  WSL on `/mnt/d` a good 4 s - instead of about 13 s of quantizing from safetensors.
- Also rejected are RoPE over only part of the head
  (`qwen3.rope.dimension_count`) and a non-finite scale in the embedding, even if
  the head is not tied to it (review finding).

**3e-2b, done 2026-10-15: tokenizer and client from a GGUF file.**

- `TBpeTokenizer.CreateFromGguf` reads `tokenizer.ggml.*`: model `gpt2` with
  pre-tokenizer `qwen2` (the split regex of Qwen's `tokenizer.json`), the normal
  tokens (type 1) as BPE vocabulary, control and user-defined tokens (3, 4) as
  added tokens, unused ones (5, `[PAD…]`) as no token, the merges as "a b". GGUF
  stores no normalizer; NFC is applied as in Qwen's `tokenizer.json`
  (llama.cpp itself does not normalize). Any other tokenizer, another
  pre-tokenizer or an unknown token type is rejected.
- `TNativeLlmClient.CreateFromGguf(file)`: model, tokenizer and template from one
  file; model name from the file name; sampling greedy until `Sampling` is set
  (a GGUF file has no `generation_config.json`).
- Tests: the tokenizer from Qwen's Q8_0 file equals the one from `tokenizer.json` in every
  token, every added token and all 2416 gate cases; the client from the file answers
  `chat_en` "Paris" with the same prompt length as the reference and streams valid
  UTF-8; unigram, `llama-bpe` and byte-token tokenizers are rejected. Counterproofs
  (user-defined tokens dropped, unknown types skipped, pre-tokenizer
  unchecked, vocabulary one too short) trigger.

**3e-3a, done 2026-10-15: K-quants Q4_K and Q6_K (correctness).**

- The types of the widespread Q4_K_M files: `idtQ4_K` (superblock of 256 values in 8
  sub-blocks with 6-bit scale and minimum, 144 bytes) and `idtQ6_K` (16 groups with
  8-bit scale, 6-bit values, 210 bytes); the GGUF reader accepts them (ggml types 12, 14).
- `InferRowToF32` dequantizes them with the single steps of ggml's
  `dequantize_row_*` (checked bit-identical). Activations are quantized as Q8_K like in ggml
  (`InferQuantizeRowQ8_K`: scale from the first largest value with sign,
  ties to the even number, block sums per 16).
- `Linear`: exact integer sums per sub-block, for Q4_K the minima via the
  block sums of the activations; the scales in double. Reference and fast backend
  compute alike (the fast one distributes the tiles over the pool); SIMD kernels follow in
  3e-3b.
- The model uses Q4_K and Q6_K matrices from GGUF directly, the scales (for Q6_K at the
  block end) checked on loading.
- File: `unsloth/Qwen3-0.6B-GGUF`, `Qwen3-0.6B-Q4_K_M.gguf`, revision `50968a4`,
  SHA-256 `ac2d9771…`, as `vendor/models/qwen3-0.6b-q4_k_m.gguf`: Q4_K, Q6_K for
  `token_embd` (so the tied head) and half each of `attn_v` and
  `ffn_down`, quantized with an importance matrix. Loads in 2.9 s; every matrix with cosine
  ≥ 0.997 against the BF16 weights.
- Gate against FP32: cosine 0.867 (`chat_tool`) to 0.990, error up to 9.0 - clearly
  better than Q4_0 (0.66 to 0.96), but greedy deviates here too where the reference was
  safe by 1.37 (`chat_en` answers "Paris." with a period).
- Tests against ggml itself (reference target `qk`): Q8_K bytes, Q4_K and Q6_K dequantization
  bit-identical, `Linear` against `ggml_vec_dot_q4_K_q8_K` / `_q6_K_q8_K`; random blocks:
  `Exact` and float bit-identical to the reference, close to F32 on the dequantized rows.
  Counterproofs (scale/minimum of sub-block 4-7, swapped nibbles, minima added,
  Q6_K high bits, Q8_K ties and first largest) trigger.

**3e-3b, done 2026-10-16: K-quant kernels (NEON, AVX2).**

- Finding (one thread, `perf`): With SIMD only for the partial sums, 46 % of the time went into
  the Pascal finishing computation (unpacking 6-bit scales per sub-block, multiplying), 10 % into
  half-float calls, 22 % into the kernels.
- Fused kernels like in ggml: per superblock they deliver two exact int32, for
  Q4_K `isum` (Σ scale · partial sum) and `msum` (Σ minimum · block sums of the
  activations), for Q6_K `isum` (Σ scale · (q − 32) · x over the groups). The scales
  are unpacked in one go with ggml's masks. NEON: SDOT on the nibbles or the
  6-bit values built from `ql`/`qh` (opcodes from the GNU assembler); AVX2:
  `vpmaddubsw` (u8 × s8) and `vpmaddwd` right away with the scale, fully unrolled,
  only ymm0..ymm5. Pascal afterwards multiplies only two half-float scales per block
  (from the table). Because the integers are exact, `Exact` stays bit-identical to the
  reference; the reference still computes the partial sums in full in Pascal.
- FPC 3.2 does not know `vmovq`/`vpmovzxbw` with a 64-bit memory operand: loading is done
  via a general-purpose register.
- Measurement (Snapdragon X, 8 threads, one run):

  | | Prefill | Decode | Memory peak |
  |---|---|---|---|
  | Q4_K_M GGUF, 200 | 290 tokens/s | 73 tokens/s | 475 MB |
  | Q4_K_M GGUF, 1000 | 178 tokens/s | 44 tokens/s | 744 MB |
  | Q8_0 GGUF, 200 | 545 tokens/s | 65 tokens/s | 707 MB |
  | Q8_0 from safetensors, 200 | 457 tokens/s | 66 tokens/s | 2068 MB |

  Q4_K_M thus decodes faster than Q8_0 (half the bandwidth). In prefill it is
  still behind: The kernel computes one activation row per call and unpacks the same
  weights anew for every row (open: several rows per kernel).
- Tests: kernel bit-identical to Pascal (also 513 blocks, beyond the chunking of 512),
  `Exact` equal to the reference, on aarch64 (NEON) and under x86-64 emulation
  (AVX2, FPC 3.2.2 Win64 and Delphi 13). Counterproofs (scales masked to 4 bits,
  16 instead of 32 · block sum, each in NEON and AVX2; high nibbles against the wrong
  activations; minima added; chunking by blocks instead of bytes) trigger.

- Native on x86-64 (i9-14900K, Windows 11, FPC 3.2.2, 22 threads, 2026-10-16): Delphi 13
  (2255) and Delphi 7 (1401) green; `llm-bench` 200 tokens: Q8_0 GGUF 757 / 72 tokens/s,
  Q4_K_M 455 / 78 tokens/s (prefill / decode), 1000 tokens: Q8_0 540 / 44, Q4_K_M 369 / 47.
  `llm-bench` turns off the EcoQoS throttling under Windows (like `embed-bench`).

- Left open in phase 3 and done as backlog entries 2026-10-17 (today in
  [the 0.1.0 changelog](changelog/0.1.0.md)): K-quant prefill (B1, an attempt without a dedicated kernel was
  slower) and the Q4_0 unpacking on the CPU (B2).
- *B1, first part (2026-10-16):* `TInferKSums2` and `Q4KSums2NeonDot`.
  - One Q4_K weight row runs against two Q8_K token rows. Nibbles, scales and minima
    are unpacked once per block, the SDOTs run against both rows.
  - `LinearTileWork` takes the token rows in pairs.
  - `DotQ4K2` computes every result in the double arithmetic of `DotK`, `Exact` stays
    bit-identical.
  - Qwen3-0.6B Q4_K_M, prefill at 200 tokens: Snapdragon X 275 → 299 tokens/s (three
    A/B pairs), M2 Pro 271 → 294.
  - Q6_K the same way (`Q6KSums2NeonDot`, 2026-10-17): the 6-bit values and group scales
    once per half block for both rows; `DotK2` computes both K types. Prefill at
    200 tokens: Snapdragon X 291 → 311 tokens/s, M2 Pro 291 → 305.
  - AVX2 (2026-10-17): `Q4KSums2Avx2Asm` and `Q6KSums2Avx2Asm`, nibbles or 6-bit values
    and scale broadcast once for both rows (ymm0..ymm7, xmm6/7 under Win64 saved in the
    X area). i9-14900K, Q4_K_M prefill at 200 tokens: 462 → 579 tokens/s.
    The SysV entry (Linux x86_64) was at first only checked statically; real run on
    2026-11-17, see "Linux x86_64: SysV run of the AVX2 kernels".

- *B16 done (2026-10-19): Q5_0.* llama.cpp writes Q5_0 where a K-quant row is not a
  multiple of 256: Qwen's `qwen2.5-0.5b-instruct-q4_k_m.gguf` (hidden 896) has 133
  Q5_0 tensors, the embedding included, next to only 12 Q4_K, 12 Q6_K and 13 Q8_0.
  - `idtQ5_0` and `TInferBlockQ5_0` (22 bytes: FP16 scale, 32 fifth bits as a
    little-endian word, 32 nibbles like Q4_0; value = d · (q − 16)); `InferRowToF32`,
    GGUF type 6, `INFER_BLOCK_DTYPES` as a common list of the block types that the decoder
    reads in place.
  - CPU: `InferQ5ToQ8` unpacks losslessly to Q8_0 (q − 16 fits into an int8), like
    Q4_0 per tile; after that the same Q8_0 kernels, `Exact` bit-identical with the reference.
    Without dedicated SIMD code: 8 values per Int64, the fifth bits via a table of
    256 entries.
  - Vulkan (`linear8.comp` also with `-DIDS`, `gemm8.comp`, `linear.comp`) and CUDA
    (`linear`, `linear8`, `gemm8`, `linear8ids`): `dtype` 5, the weights unpacked in the shader
    like the other types. `matvec8.comp` does not know Q5_0, a decode step
    takes `linear8` there. The Adreno X1-85 computed the fifth bits wrongly from the whole
    `qh` word, shifted by j (NVIDIA correctly); the one byte of `qh` that the eight values need
    is therefore read - the same on both backends.
  - *Measured* on the RTX 5090 (i9-14900K), Qwen2.5-0.5B-Instruct, 200 tokens of prompt, 64
    new, Qwen's Q8_0 file against its Q4_K_M file:

    | | Q8_0 | Q4_K_M (mostly Q5_0) |
    |---|---|---|
    | Memory peak CPU | 718 MB | 542 MB |
    | CPU prefill / decode | 931 / 98 tokens/s | 891 / 101 tokens/s |
    | CUDA decode | 462 tokens/s | 447 tokens/s |
    | Vulkan decode | 418 tokens/s | 386 tokens/s |

    The benefit is that the file loads at all, and a quarter less memory;
    such a small model does not get faster (the head stays Q8_0, 136 million of the 494
    million parameters). Vulkan loses 8 % because `matvec8` is missing.
  - *Tests:* `Q5LikeGgml` (dataset `q5` from ggml itself: blocks of
    `quantize_row_q5_0_ref` with every q from 0 to 31 including clip, zero block, tiny and
    large rows, a repeated value, all fifth bits cleared, dequantized exactly like
    `dequantize_row_q5_0`; Linear like `ggml_vec_dot_q5_0_q8_0`), `LinearQ5MatchesReference`
    (unpacking against the definition for all nibble bytes and fifth bits, `Exact` bit-identical,
    896 and 4352 inputs), on CUDA and Vulkan `LinearMatchesReference` with Q5_0 (also 32,
    96 and 896 inputs, odd block counts) and `LinearIdsMatchesReference` (F32, Q8_0,
    Q5_0, Q4_K via expert IDs, IDs duplicated, x per slot and shared - reported by Codex as a
    gap), `Qwen25GgufMatchesCpu` also with Q4_K_M (logits cosine 0.9986 on the
    RTX 5090, 0.9988 on the Adreno). `Qwen25Gguf` loads Q4_K_M: every matrix against Qwen's
    Q8_0 file (lowest cosine 0.9972, one Q4_K matrix), not against the
    BF16 weights - both GGUF files come from a different checkpoint than
    `model.safetensors` (even Q8_0 reaches only 0.81 at layer 9 `k_proj`; ggml's own
    `dequantize_row_q5_0` delivers the same values as ours). Against the FP32 reference:
    logits cosine 0.968 to 0.991, largest error 3.9.
  - Green on the RTX computer under FPC and Delphi 13 (4786 assertions) and Delphi 7 (3169),
    on the Adreno X1-85 (Vulkan suite 787) and the M2 Pro (MoltenVK, 4025). Counterproof:
    12 injected faults (fifth bit of the upper half, wrong `qh` byte, sign
    in `Q5Minus16`, Q5_0 tiles unpacked as Q4_0; on CUDA and Vulkan high nibbles never,
    fifth bit shifted, wrong `qh` byte, rows of 20 or 24 bytes, nibbles from the
    wrong byte) - all fail. Review: Claude finder an outdated comment, Codex
    the two test gaps above; fixed.
  - *Open, only on demand:* Q5_1 (llama.cpp takes it as a replacement for Q5_K, so Q5_K_M files
    need Q5_K first); `matvec8.comp` for Q5_0; unpacking with NEON/AVX2.

### Phase 4 — GPU: Vulkan first, CUDA second

Decision 2026-10-15: **Vulkan first** (vendor-neutral: NVIDIA, AMD, Intel,
Qualcomm Adreno; on Linux additionally lavapipe as a CPU driver for tests), **CUDA stays the
second backend** (backlog B3). For both: **no bundled DLLs** — at run time only the
driver's loader is loaded (`vulkan-1.dll`, `libvulkan.so.1`).

- **Binding:** a lean unit of our own with only the required types and functions
  (instance, device, queue, buffer, memory, shader module, compute pipeline,
  descriptor sets, command buffer, fence), written from the Khronos headers
  (`vulkan_core.h` / `vk.xml`, license "Apache-2.0 OR MIT", the MIT branch is used).
  PasVulkan (`src/Vulkan.pas`) serves only for looking things up. Reason for our own unit:
  Delphi 7 to 13 and FPC, no 40,000-line generated file in the repo.
- **Shaders:** GLSL compute shaders under `tools/vk/`, translated to SPIR-V with
  `glslangValidator` at build time and checked in as Pascal constants (generated `.inc`). The
  compiler is needed only to generate them, not at run time and not for the build.
- **Tests:**
  - lavapipe under WSL: correctness without a GPU, runs in every FPC suite.
  - RTX 5090 on the RTX computer: performance.
  - Apple M2 Pro via MoltenVK.
  - Without a Vulkan loader the tests skip.
- **Apple GPU (M2):** Apple natively offers only Metal, no Vulkan.
  - *First step, done 2026-10-16:* the same Vulkan backend via MoltenVK (Vulkan
    on Metal, Apache-2.0).
    - *Instance:* It requests `VK_KHR_portability_enumeration` if the loader reports the
      extension, and sets `VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR` for it.
    - *Device:* It enables `VK_KHR_portability_subset` if it reports the extension
      (`TInferVulkan.Portability`).
    - *Loader:* It comes from the system, not from the repo: Vulkan SDK or Homebrew
      (`brew install molten-vk vulkan-loader`). `dlopen` with a bare name does not search
      `/opt/homebrew/lib`, so on macOS `TInferVulkan` tries this path as a
      second choice.
    - *Tested:* on the M2 Pro with MoltenVK 1.4.2 and loader 1.4.363.0. The
      Vulkan suite is green with `LAI_REQUIRE_VULKAN=1` (181 assertions, also Qwen3-0.6B
      and `TNativeLlmClient` on the device). The subgroups have 32 lanes, so the
      subgroup path of `linear8` runs.
  - *Metal argument buffers off (2026-10-16):* By default MoltenVK uses Metal argument buffers
    for descriptor sets.
    - Then every pipeline barrier ends the Metal compute encoder.
    - A small probe measures about 25 µs per dispatch with a barrier, about 5 µs without
      argument buffers.
    - `TInferVulkan` therefore turns the argument buffers off via `VK_EXT_layer_settings`:
      setting `MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS` = 0 for the layer `MoltenVK`.
      This happens only together with the portability instance and only if the
      environment variable of the same name is not set.
    - Our shaders bind at most eight buffers and do not need the argument buffers.
    - In the A/B test (three runs each, 200 tokens) decode rose from 62.3 to 65.8 tokens/s
      (+5.6 %); prefill fell from 306 to 303 tokens/s (−1.0 %).
    - The table below was measured before this change.
  - *Timestamps:* On Apple GPUs MoltenVK sets a timestamp only between Metal encoders.
    All timestamps of a batch therefore carry the same value.
    - `TInferVulkan` detects this only on a portability device: Two consecutive
      timestamps with the same value suffice, also across the command buffers of `BatchFlush`.
      After that `HasTimestamps` reports false, and `Profile` no longer measures anything.
    - A native device never decides this, because a tick can be long there
      (Codex review).
    - The test accepts this only on a portability device.
  - *Performance (Qwen3-0.6B Q8_0, `llm-bench`, 64 new tokens, tokens/s):*

    | Context | Prefill GPU | Prefill CPU | Decode GPU | Decode CPU |
    |---|---|---|---|---|
    | 200 | 305 | 563 | 63 | 73 |
    | 1000 | 275 | 409 | 53 | 46 |
    | 4000 | 194 | 145 | 34 | 21 |

    GPU means MoltenVK on the M2 Pro, CPU means NEON-SDOT with 7 threads.
    - With short context the GPU is slower than the CPU.
    - From about 1000 tokens it decodes faster, at 4000 tokens prefill too.
    - Prefill is far below what the GPU could compute. The kernels are tuned for
      the RTX (backlog B8).
  - *Kernel probe (wall clock, one kernel 50 times per batch, Q8_0):*
    - Decode linears (one row) reach 40 to 57 GB/s weight bandwidth, the LM head
      76 GB/s. The M2 Pro has about 200 GB/s.
    - The prefill linear (200 rows) reaches about 400 GFLOPS. The M2 Pro manages about
      6.8 TFLOPS in FP32.
    - The subgroup build of `linear8` is slower in prefill on Apple (about 260 GFLOPS).
  - *Decode kernel `matvec8.comp` (2026-10-16):* a dedicated kernel for one token row with
    Q8_0 weights.
    - Each group of 32 invocations computes one output, and each invocation takes whole
      34-byte blocks. The scale comes from one word; the 32 quants come from 8 words,
      for a block at address 0 mod 4 via a 16-bit shift.
    - It has a subgroup build like `linear8`.
    - The LM head rises in the probe from 76 to about 120 GB/s.
    - Qwen3-0.6B Q8_0 decodes on the M2 Pro at 90.2 instead of 65.8 tokens/s at 200
      tokens of context, at 68.2 instead of 53.6 at 1000 and at 40.0 instead of 34.3 at 4000. The
      GPU thus decodes faster than the CPU (73, 46, 21) at every length.
    - Four outputs per group instead of one were 4 % slower (fewer workgroups).
    - On the RTX 5090 the kernel is 5 % slower than `linear8`. With four outputs per
      group it was 10 %.
    - `TInferVulkanBackend.UseMatvec` is therefore preset only on Apple
      GPUs (vendor ID `$106B`).
    - `LinearMatchesReference` checks both kernels on every device. The counterproof (scale from
      the wrong word half) makes the test fail.
  - *`matvec8.comp` for K-quants (2026-10-16):*
    - *Unit:* Each invocation takes units of 32 weights: for Q8_0 one block, for
      Q4_K one sub-block, for Q6_K a quarter of a half under two scales.
    - *Reading:* It reads the scales once per unit, the quants as whole words.
      Q8_0 and Q6_K blocks are only 2-byte aligned. If a value lies at 2 mod 4,
      `word2` assembles it from two words without branching.
    - *Branching:* With a real branch Q8_0 decoded only 46 tokens/s, because
      neighboring invocations alternately take both cases.
    - *Own build per type:* The shader is compiled per weight type (`-DDTYPE`), six
      variants with the subgroup builds. One shader for all three types cost registers;
      Q8_0 decoded 88 instead of 98 tokens/s with it.
    - *Qwen3-0.6B on the M2 Pro, decode at 200 tokens of context (tokens/s):*

      | Format | before | now | CPU (NEON) |
      |---|---|---|---|
      | Q8_0 | 90.2 | 98.3 | 73 |
      | Q4_K_M | 56 (`linear8`) | 83.6 | 75 |

      At 1000 tokens Q8_0 decodes at 73.0 instead of 68.2.
    - *Counterproofs:* Q4_K without the upper bits of the minimum, Q6_K with a wrong second
      scale and `word2` without the shift make the test fail.
  - *Prefill kernel `gemm8.comp` (2026-10-16):* a tiled kernel from 16 token rows
    (`GEMM_ROWS`), for all weight types of `linear8`.
    - *Tile:* One workgroup of 256 invocations computes 64 rows × 64 outputs.
    - *Shared memory:* For each step of 32 inputs the activations and the
      dequantized weights lie there as `vec4`, 16 KB together.
    - *Computation:* Each invocation adds up 4 rows × 4 outputs from it. A loaded value
      thus serves 64 products instead of 8.
    - *Probe:* The prefill linear rises on the M2 Pro from about 400 to 1300 GFLOPS.
    - *Qwen3-0.6B Q8_0, prefill (tokens/s):*

      | Device | 200 | 1000 | 4000 |
      |---|---|---|---|
      | M2 Pro before | 303 | 272 | 193 |
      | M2 Pro with `gemm8` | 1125 | 889 | 381 |
      | M2 Pro CPU (NEON) | 563 | 409 | 145 |
      | RTX 5090 before | 10,000 | 9,500 | 7,150 |
      | RTX 5090 with `gemm8` | 13,600 | 14,550 | 9,840 |

      Decode remains unchanged.
    - `TInferVulkanBackend.UseGemm` is preset everywhere the device allows workgroups
      of 256 invocations. Vulkan guarantees only 128; without this capability it stays
      with `linear8` (Codex review).
    - `LinearMatchesReference` checks `gemm8` and `linear8` for many rows on every
      device, with a shape spanning several tiles in both directions (70 × 512 × 130).
    - The counterproof (wrong row in the accumulator) makes 30 assertions fail.
  - *Prefill attention `flash.comp` (2026-10-16):* The probe measured `attention.comp` on the
    M2 Pro at 220 GFLOPS in prefill (256 rows against 4000 keys, 37 ms per layer)
    and at 63 GFLOPS in decode at 4000 tokens.
    - *Cause:* One workgroup serves only 8 queries, and in the score part each
      invocation reads a key of its own (512 bytes apart from its neighbor).
    - *Design:* `flash.comp` holds up to 32 queries in shared memory. It loads keys and
      values in tiles of 16 bundled together and runs the online softmax per query.
    - *Output:* It is the same as with `attention.comp`, including the splits for
      `attnmerge.comp`.
    - *Requirements:* Head dimension up to 128, 256 invocations, 27 KB of shared memory.
    - *Probe:* 580 instead of 220 GFLOPS.
    - *Qwen3-0.6B Q8_0, prefill on the M2 Pro:* 1254 instead of 1125 tokens/s at 200 tokens,
      1197 instead of 889 at 1000, 708 instead of 381 at 4000.
    - *RTX 5090:* There the kernel is slower (5840 instead of 9880 at 4000 tokens).
      `TQwen3Vulkan.UseFlash` is therefore preset only on Apple GPUs.
    - *Test:* `AttentionRangesMatchCpu` checks both kernels with and without splits, also under
      lavapipe (Tiny-Qwen3, head dimension 32).
    - *Counterproof:* Without rescaling the sums the test fails.
    - Decode attention at long context remains open (63 GFLOPS).
  - *Second step, only if MoltenVK noticeably slows things down:* a Metal backend of our own. That would be
    an Objective-C runtime call via `objc_msgSend` (no Xcode project, no
    bundled library), with shaders in MSL instead of GLSL.

Stages:

- **4a** Loader, instance, device selection (discrete before integrated before CPU), buffers, one
  compute pipeline; test: a trivial shader against the CPU.
- **4b** `Linear` on the GPU (F32, Q8_0, Q4_K): weights uploaded once and
  cached, activations to the device and back on each call — as a difference test against the
  reference, no speed gain in decoding yet (transfer and fence per call).
- **4c** Norm, RoPE, SwiGLU, softmax, attention with KV cache on the GPU.
- **4d** the whole Qwen3 forward pass on the GPU, tensors stay there; only tokens in,
  logits out. Only here does performance count.

**4a done (2026-10-16):** `src/infer/mormot.ai.infer.vulkan.pas` (binding, device selection,
buffers in host-visible memory, compute pipeline, `Run` with fence), shader tool
`tools/vk/build-shaders.sh` (glslangValidator, installable without root via
`apt-get download glslang-tools` + `dpkg -x`), test `TTestInferVulkan`: sum on the
device bit-identical to the CPU. Green on lavapipe (WSL, FPC 3.2.4) and on the RTX 5090 with
Delphi 13 (Win64) and Delphi 7 (Win32). Source versions in `UPSTREAM_BASE`.

- Trap: FPC and Delphi arm floating-point exceptions; the threads that a
  driver starts (lavapipe/LLVM) inherit that, and a trap in them silently stalls the process
  (futex hang in `vkCreateDevice`). Every entry into the driver therefore masks all
  exceptions and restores them afterwards; under Delphi Win32 MXCSR as well.
- Structure offsets in `VkPhysicalDeviceLimits` are computed from the pinned `vulkan_core.h`
  (not from memory); 32-bit layout verified on the RTX 5090 with Delphi 7.
- `LAI_VULKAN_DEVICE=<index>` selects a device, `LAI_REQUIRE_VULKAN=1` turns the SKIP
  without a device into an error.
- Matrix units (backlog B31): `LAI_VULKAN_COOPMAT=0` skips their detection,
  `LAI_REQUIRE_COOPMAT=1` makes the test `CoopMatProduct` fail on a device without them;
  `llm-bench` with `LAI_FLASH_CM=0` keeps the prefill attention off them, with
  `LAI_COOPMAT=0` the products; the device keeps them enabled either way.
  It prints both subgroup widths and whether the products may use the units (those of enough rows and a
  supported weight type then do).

**4b done (2026-10-16):** `TInferVulkanBackend` (`src/infer/mormot.ai.infer.backend.vulkan.pas`)
is the fast CPU backend with `Linear` on the device for F32, Q8_0, Q4_K and Q6_K
(`tools/vk/linear.comp`: unpacks per element like `InferRowToF32`, computes in float against
F32 activations). Weights and bias are uploaded on the first call and stay
on the device (key: address, type, size), activations go to the device and back on each call;
without a shader type, above the device limit or with the device busy, the CPU computes.
Device memory with a staging buffer (discrete GPU) or mapped directly (integrated GPU,
lavapipe). Test: relative error ≤ 1e-5 against the reference F32 of the unpacked weights,
also > 65535 outputs, cache bit-identical; green on lavapipe and RTX 5090 (Delphi 13, Delphi 7).

- Trap: round buffer sizes up to whole 4-byte words - the shader reads bytes through a
  `uint` view, and the last word of 210-byte Q6_K blocks otherwise lay outside (the
  driver returns 0 there).
- Trap (test data): random bytes as FP16 scales contain signaling NaNs; x87
  (Delphi 7) throws `EInvalidOp` on them - always generate test weights with finite scales.
- No speed gain yet: every call waits for the device. That comes with 4c/4d.

**4c/4d done (2026-10-16):** `TQwen3Vulkan` (`src/infer/mormot.ai.infer.model.qwen3.vulkan.pas`)
computes the whole Qwen3 forward pass on the device: RMSNorm, projections, Q/K norm, RoPE,
causal attention (GQA) over a KV cache on the device, SwiGLU, residuals, final norm and
head - as **one** recorded batch per chunk (up to 256 tokens), so one wait per
token. Embeddings and RoPE factors go up through a mapped buffer, the logits
down. Shaders `tools/vk/{rmsnorm,rope,swiglu,attention}.comp`, batch API in
`mormot.ai.infer.vulkan` (descriptor sets from a pool reset per batch).
Tests: Tiny-Qwen3 (F32 and Q8_0 GGUF) against the CPU reference over 300 tokens (two chunks),
decode, reuse, ClearWeights, greedy; Qwen3-0.6B Q4_K_M/Q8_0 against the fast CPU backend
with a forced token sequence: logits cosine ≥ 0.997 and 0.999 respectively, argmax 16 of 16 (RTX 5090).

RTX 5090 (driver 616.64, Windows 11), `llm-bench … vulkan`, naive shaders:

| | Prefill 200 | Decode 200 | Prefill 1000 | Decode 1000 | CPU i9 (Prefill/Decode 200) |
|---|---|---|---|---|---|
| Q4_K_M | 1001 Tok/s | 121 Tok/s | 954 Tok/s | 91 Tok/s | 455 / 78 Tok/s |
| Q8_0 | 1612 Tok/s | 126 Tok/s | 1507 Tok/s | 94 Tok/s | 757 / 72 Tok/s |

- Far below what the card can do (0.6B in Q8_0 would be well above
  1000 tok/s decode when bandwidth-limited): `linear.comp` reads bytes individually and unpacks per element, `attention.comp`
  computes one workgroup per head and row, serially over the keys. **Next step
  4e:** fast shaders (vectorized loads, blocks instead of elements, subgroup reductions,
  matrix tiles for prefill, attention with shared key blocks), then `TNativeLlmClient`
  on request via the GPU.
- Limits are checked in advance: chunk rows limited by the logits of all rows and the
  65535 workgroups per dimension; KV capacity clamped to `maxStorageBufferRange`. (The
  scores buffer, which initially limited the context length, was dropped with the flash attention in 4e.)

**4e, first part (2026-10-16):** measured with GPU timestamps (`LAI_VULKAN_PROFILE=1` in
`llm-bench … vulkan`: GPU time per operation, host time for recording and waiting), then:

- `tools/vk/linear8.comp`: 4 outputs × 32 lanes per workgroup, each lane unpacks 8
  consecutive weights from whole words and computes them against up to 8 token rows
  (prefill uses each unpacked weight 8 times); `linear.comp` remains for F32 with an
  input width that is not a multiple of 8.
- Readback buffers (logits, staging) in `HOST_CACHED` memory: Reading the logits from
  uncached (write-combined) memory cost about 2 ms per token on the RTX 5090.
- Fusions: `qkrope.comp` (Q/K norm, RoPE, K/V into the cache - previously six dispatches),
  `addnorm.comp` (residual and the following RMSNorm); barriers only where a step depends on the
  previous one (Q/K/V and gate/up run side by side). About 480 dispatches with a barrier per
  token thus became about 300, most of them without a wait of their own.
- `attention.comp`: query head in shared memory, keys as `vec4`.

| RTX 5090 | Prefill 200 | Decode 200 | Prefill 1000 | Decode 1000 |
|---|---|---|---|---|
| Q4_K_M | 8337 Tok/s | 303 Tok/s | 6335 Tok/s | 196 Tok/s |
| Q8_0 | 8756 Tok/s | 320 Tok/s | 6581 Tok/s | 204 Tok/s |

- Trap: `VkPhysicalDeviceLimits` contains `size_t` fields - `timestampPeriod` lies at
  416 under 32 bit, at 424 under 64 bit (found by Codex; test `ProfilesBatches`).

**4e, second part (2026-10-16):** the attention for long contexts.

- Split-K (flash decoding): When decoding there was only one workgroup per head (16 on
  a card with 170 SMs). The keys of a row are now split into ranges of about 64
  as long as there are few workgroups (at most 2048 in total);
  `tools/vk/attnmerge.comp` merges the partial results via log-sum-exp. Decode at 1000
  tokens: 204 → 341 Tok/s.
- Flash attention: One workgroup computes up to 8 queries, namely the heads of one
  KV head (GQA) times rows. Every key and value read serves all of them. The keys run through
  in tiles of 128, their scores stay in shared memory (16 KB, the guaranteed
  minimum), the softmax runs online (running maximum, sums rescaled). The global
  scores buffer and with it the context limit are dropped. Attention time in prefill of 4000
  tokens: 829 → 185 ms.
- Lesson learned: The first tiled variant kept the global scores buffer and was slower
  (1139 ms). It was not the K/V traffic that limited it, but the score loads in the values step.
- `TQwen3Vulkan.SplitKeys` sets the range size (0 = no ranges). The test
  `AttentionRangesMatchCpu` runs both extremes, because with the default heuristic the
  tiny model never gets more than one tile per workgroup. The counterproof (without rescaling)
  was noticed only with this test.

| RTX 5090, Q8_0 | Prefill 200 | Decode 200 | Prefill 1000 | Decode 1000 | Prefill 4000 | Decode 4000 |
|---|---|---|---|---|---|---|
| 4e, part 1 | 8756 | 320 | 6581 | 204 | 3264* | - |
| 4e, part 2 | 9087 | 323 | 8818 | 319 | 6777 | 287 |

\* measured with split-K. Q4_K_M: prefill 1000 8345, decode 1000 299 Tok/s. Decode varies
between runs by about ±5 %.


**4e, third part (2026-10-16):** subgroup reductions in `linear8.comp`.

- The instance requests Vulkan 1.1 if the loader reports it
  (`vkEnumerateInstanceVersion`); device and `vkGetPhysicalDeviceProperties2` must follow,
  otherwise it stays at 1.0. With 1.1 the subgroup properties are queried
  (`TInferVulkan.SubgroupSize`/`SubgroupOperations`/`SubgroupStages`).
- `linear8.comp` is built twice. The second version (`-DSUBGROUP`, SPIR-V 1.3,
  `SPV_LINEAR8_SG`) sums the 32 partial sums per output with `subgroupClusteredAdd` instead of via
  shared memory with 5 barriers. It is used only for subgroups of 32 to 128 (power of two)
  with basic, arithmetic and clustered operations in the compute shader. lavapipe has smaller
  subgroups and takes the old version; `LinearMatchesReference` checks both on devices with subgroups
  (`TInferVulkanBackend.UseSubgroups`). Counterproof (cluster 16 instead of 32) on the RTX: 46
  failures.
- Trap (Codex): Vulkan guarantees no relationship between `gl_LocalInvocationID` and the
  lane in a subgroup. The subgroup path therefore derives lane and output from `gl_SubgroupID`
  and `gl_SubgroupInvocationID`, and only for fully occupied subgroups of at least 32.
  Otherwise this version also sums via shared memory, likewise on devices that at run time use
  smaller subgroups than they report.
- Gain only in prefill: RTX 5090, Q8_0, prefill 200/1000/4000 tokens 9087/8818/6777 →
  9839/9412/7112 Tok/s (+5 to +8 %). Decoding stays at about 320 Tok/s.
- When decoding, there are about 290 dispatches per token at about 2.5 ms GPU time, so just under
  9 µs per dispatch. The lower bound is about 4 µs (`swiglu`, `qkrope`). The bandwidth would be
  exhausted after about 0.4 ms for 0.6B in Q8_0. One only gets further with fewer dispatches
  (fusions: gate/up/SwiGLU, Q/K/V in one dispatch) and less host work per token.

**Decoding, first part (2026-10-16):** Measured per token (Q8_0, 200 tokens of context):
GPU 2.47 ms, host recording 0.27 ms, `InferArgMax` over 151936 logits 0.27 ms.

- `InferArgMax` compares the float bits as integers, without a branch on the sign.
  About half of the logits are negative, so branch prediction was wrong every second value.
  Result: 265 → 94 µs. Contract unchanged (first non-NaN value, then only strictly greater ones,
  -0 = +0). The CPU path benefits from this too.
  - Trap 1 (Claude review): FPC computes `cardinal(0) - x` in Int64 on 64 bit; the mask is
    therefore a product `(b shr 31) * $7fffffff`. Counterproof: 24 failures.
  - Trap 2 (Codex): The test must not produce random bit patterns via a `single` result,
    because a signaling NaN triggers an exception in the x87 of Delphi Win32.
- `TInferVulkan.BatchFlush`: a ring of 8 command buffers. A finished piece goes to the queue
  without a fence while the host keeps recording. The barrier at the start of the next
  buffer and the fence at the end cover all earlier submissions (submission order).
  `TQwen3Vulkan` submits after layer 0 and then after every fourth. For error paths:
  an abort waits for the device, a failed submit gives up the context, `fRecording`
  prevents a double `vkEndCommandBuffer` (Codex).

| RTX 5090, Q8_0, Decode | 200 | 1000 | 4000 tokens of context |
|---|---|---|---|
| before | 305 | 322 | 290 |
| now | 360 | 375 | 329 Tok/s |

- Measured and discarded (2026-10-16): fusions of gate/up/SwiGLU (one `linear8` dispatch in
  GLU mode, weights one after another in one buffer) and of Q/K/V (one dispatch, `qkrope` and
  `attention` with row stride). Result: decode 360/382/332 instead of 360/375/329, so within the
  noise, prefill about 1.5 % slower. Reason: SwiGLU drops out (−7.4 ms on 64 tokens), but
  the fused kernel becomes slower by about the same amount. The first version, in which each lane
  computed both rows, also halved the parallelism. Q/K/V already ran side by side without a barrier.
  So the assumption "fixed cost per dispatch" does not hold: The time is in the
  run time of the kernels, which depend on latency when decoding.
- Open: linear when decoding with more parallelism per matrix-vector product (about 10 µs per
  group), `addnorm` with subgroups (8 µs, 55 per token), argmax on the GPU (saves 94 µs and
  reading 600 KB).

**`TNativeLlmClient` on the GPU (2026-10-16):**

```pascal
gpu := TInferVulkanBackend.Create;
client := TNativeLlmClient.CreateFromGguf('qwen3-0.6b-q8_0.gguf', '', gpu);
client.Device := TQwen3Vulkan.Create(client.Model, gpu); // then belongs to the client
llm := client; // ILlmClient: ChatComplete, ChatStream, Agent, Tools as before
```

- The client stays free of Vulkan, because the bridge lies in the model. The abstract class
  `TQwen3Device` (in `mormot.ai.infer.model.qwen3`) computes a `TQwen3Model` elsewhere.
  `TQwen3Model.Device` determines where `NewContext` creates new contexts. `Forward`, `Reuse` and
  `Greedy` follow the context: A context of a device is computed there.
- `TQwen3Vulkan` is a `TQwen3Device`, `TQwen3VkContext` a `TQwen3Context`. Length, token IDs,
  `Common` and `Truncate` come from the base, so the client's prompt cache runs
  unchanged, with the KV cache on the card.
- `TNativeLlmClient.Device`: The device belongs to the client. Changing it empties the prompt cache
  and is rejected while requests are running (counter under lock; Claude and Codex review).
  `Release` discards contexts of another device. `TQwen3Vulkan.Destroy` resets
  `Model.Device`. The old contexts and the old device are released outside the spinlock
  (`TNativePromptCache.Take`), and the same change twice releases nothing
  (Codex follow-up review).
- Test `NativeClientOnDevice` (RTX 5090, Qwen3-0.6B Q8_0, greedy):
  - The answer on the GPU and on the backend is word for word identical.
  - The GPU answer is produced without a backend `Linear` call (`GpuLinears` stays the same).
  - The next conversation step comes from the prompt cache on the device.
  - `Device := nil` leads back to the backend.
  - Counterproof: With plain CPU contexts the test fails.

**KV cache in half precision (2026-10-17):**

- When decoding, the attention reads the whole KV cache for every new token. For
  Qwen3-0.6B that is in F32 about 115 KB per token of context for K and as much again for
  V, just under 1 GB per step at 4000 tokens. `TQwen3Vulkan.KvF16` (preset on) keeps K and V
  in half precision, two values in one word (`packHalf2x16`/`unpackHalf2x16`, core GLSL,
  no 16-bit extension needed). Built as variants `-DKVF16` of `qkrope.comp`,
  `attention.comp` and `flash.comp` (`SPV_*_F16`); in `qkrope` each invocation writes
  whole words, i.e. two dimensions, hence head dimension divisible by 4 (as
  required before). The F32 SPIR-V of the attention stayed the same up to the
  numbering.
- A context adopts the format when its cache is created, and again at its
  next `Forward` as long as it is empty (after `Reset`); `TQwen3VkContext.KvF16` shows it.
  Half the memory also means: twice as many tokens under `maxStorageBufferRange`.
- Accuracy: With F16 the logits deviate from the CPU by up to 1.1e-3 relative (F32 cache: under
  1e-4). `AttentionRangesMatchCpu` checks both formats with a tolerance of its own (1e-4 and 4e-3),
  via `attention.comp` and `flash.comp`, with and without splits, head dimension 32 and 256, and
  lets the cache grow once with content. Qwen3-0.6B against the CPU unchanged
  (cosine 0.9990 for Q8_0, 0.9972 for Q4_K_M; argmax 16 of 16).
- Counterproof, all eight fail: swapped half values in `qkrope` (V), in `attention`
  (K and V separately) and in `flash`, the second half of the rotation in the wrong place,
  the F32 `flash` for an F16 cache, copying over on growth with 2 bytes per value and an
  empty context that keeps its old format. `NativeClientOnDevice` demands word-for-word identical
  answers over a whole text and therefore stays with the F32 cache.
- RTX 5090, Qwen3-0.6B Q8_0, decode in tokens/s (two runs, equal to within 1 %); prefill
  stays unchanged:

  | Context | 200 | 1000 | 4000 | 8000 |
  |---|---|---|---|---|
  | F32 cache | 351 | 373 | 325 | 265 |
  | F16 cache | 361 | 383 | 346 | 287 |

  On the RTX bandwidth slows things down little (1.8 TB/s). `llm-bench` switches back to
  the F32 cache with `LAI_KV_F32=1`.
- *M2 Pro (MoltenVK, 2026-10-17):* hardly any effect. Decode with F32 and F16 cache: 107.6/107.2
  (200 tokens), 77.7/78.3 (1000), 42.9/43.4 (4000), 27.6/28.0 (8000), prefill
  unchanged. The drop at long context there thus does not come from bandwidth
  (at 8000 tokens 1.8 GB per token in F32, at 200 GB/s about 9 ms of 36), but from the
  attention itself; the preset stays on (neutral there, faster on the RTX, half the
  memory).

**Decode attention on Apple GPUs: `attndec.comp` (2026-10-17):**

- *Finding:* A probe that measures the attention of one layer alone (Qwen3-0.6B, 1 row,
  F16 cache) showed on the M2 Pro about 490 us per layer at 4000 tokens, 33 GB/s instead of
  the card's roughly 200. With only 63 keys, 512 workgroups already cost 283 us:
  A workgroup of `attention.comp` (128 invocations, 16 KB shared memory, about 10 barriers
  per tile) takes long there, probably only one runs at a time per GPU core, and every
  memory latency shows through. A variant with jointly loaded tiles (read
  contiguously, padded against bank conflicts) changed little (40 GB/s).
- *Kernel:* `attndec.comp` needs neither shared memory nor barriers. A workgroup is
  a subgroup of 32; lane l holds slot l (4 dimensions) of the up to 8 queries in registers
  and reads slot l of every key and value row (a row of 128 half values: 256 bytes in
  one piece across the 32 lanes). The score is the `subgroupAdd` of the partial products, the softmax
  runs online per key in registers. Bindings, push constants and output as
  `attention.comp`, `attnmerge.comp` merges the ranges. Vulkan 1.1 with
  subgroup arithmetic (`SubgroupLinear`), head dimension up to 128, F32 and F16 build.
- *One workgroup, one subgroup:* Without `requireFullSubgroups`, Vulkan does not guarantee
  that 32 invocations form a single subgroup (Codex finding); the hardware does so on Apple
  (SIMD groups of 32) and NVIDIA (warps of 32). `HasDecodeAttention` therefore applies only there,
  at subgroup size 32. If a group splits up anyway, the kernel stores NaN instead of
  partial sums, with no computation step after it: In `y` it safely stays put; through `attnmerge.comp`
  it is not guaranteed, because Vulkan allows compilers to assume NaN-free operands
  in arithmetic (Codex). The actual protection is enabling it only for Apple and NVIDIA. A
  fallback path via shared memory in the same kernel cost 17
  to 32 % on the M2 Pro, even when it was not taken (the shared memory array alone slows things down), and
  was dropped.
- *Split:* On the M2 Pro 256 workgroups were fastest (for Qwen3-0.6B 32
  ranges per KV head), at 4000 as at 8000 tokens (188 instead of 489 us per layer at 4000,
  351 instead of 916 at 8000, 88 to 93 GB/s). With 2 or 4 keys preloaded it ran
  slower (registers). At 200 tokens `attention.comp` is slightly faster (52 versus 60 us),
  hence only from `DecodeKeys` (512) keys.
- *RTX 5090:* there `attention.comp` is twice as fast (18 versus 37 us at 4000 tokens
  and 64 ranges; the new kernel would need thousands of workgroups).
  `TQwen3Vulkan.UseDecodeAttention` is therefore preset only on Apple GPUs, like
  `UseFlash` and `UseMatvec`.
- *Result*, Qwen3-0.6B Q8_0 on the M2 Pro, decode in tokens/s (two runs alternating,
  equal to within 1 %):

  | Context | 200 | 1000 | 4000 | 8000 |
  |---|---|---|---|---|
  | `attention.comp` | 107.2 | 78.6 | 43.4 | 28.0 |
  | `attndec.comp` | 107.1 | 101.0 | 74.3 | 56.6 |

- *Tests:* `AttentionRangesMatchCpu` decodes steps 2 and 3 via `attndec.comp`, with
  one range and with many, both cache formats; `Qwen3GgufMatchesCpu` decodes Q4_K_M
  through it, in each case where the device has it (M2 Pro, RTX 5090; not Adreno and lavapipe).
  Counterproof: without `subgroupAdd`, all lanes from slot 0, sums not rescaled, queries
  not scaled, maximum and sum swapped in `part[]`, the F32 kernel for an
  F16 cache: all six fail. Without limiting the ranges to the number of
  keys the test stays green - rightly so: empty ranges write sum 0, and
  `attnmerge.comp` skips them; the limit only saves empty workgroups.
- *CUDA (2026-10-17):* `TQwen3Cuda.KvF16`, also preset on. CUDA addresses 16-bit values
  directly, hence without word pairs: `qkrope` and `attention` in `tools/cuda/ops.cu` are
  templates over the type of the cache (`qkrope16`, `attention16`), converted via PTX `cvt`
  (`cvt.rn.f16.f32`, no `cuda_fp16.h`). The PTX of the F32 kernels stayed the same up to names and
  jump labels. Tests: `TinyQwen3MatchesCpu` with F32 and Q8_0 model each in
  both formats (with graph decode, reuse and growth of the cache), `TinyHeadDim256MatchesCpu`
  changes the format in the same context; F16 error on the RTX at most 4.7e-4.
  Counterproof: truncated half word on writing, swapped half values and words on
  reading the keys, value from the neighbor, the F32 attention for an F16 cache, copying over
  with 2 bytes, an empty context with the old format: all seven fail.

  | RTX 5090, Q8_0, Decode | 200 | 1000 | 4000 | 8000 |
  |---|---|---|---|---|
  | CUDA, F32 cache | 405 | 404 | 347 | 252 |
  | CUDA, F16 cache | 418 | 415 | 383 | 312 |

  Prefill gains 4 to 6 % at 4000 and 8000 tokens (10,045 instead of 9644, 7460 instead of
  7047 tokens/s). At 8000 tokens CUDA with F16 cache is now faster than
  Vulkan (312 versus 288) there too, where it was slower with the F32 cache (252 versus 267).

**Done when:** the GPU backend passes the same reference tests as the CPU (with
float tolerances) and decodes markedly faster on the RTX 5090.

#### CUDA (backlog B3)

In slices: C1 foundation, C2 `Linear`, C3 the remaining operations, C4 Qwen3 entirely on the
card, C5 speed.

- *C1, done 2026-10-17:* `mormot.ai.infer.cuda`.
  - *Binding:* the driver API, loaded at run time (`nvcuda.dll`, `libcuda.so.1`), only
    what compute needs: device, primary context (`cuDevicePrimaryCtxRetain` instead of
    `cuCtxCreate`, whose signature changed with CUDA 13), modules from PTX,
    device memory, `cuLaunchKernel`. Every public method makes the context current on the
    calling thread. 64-bit only; otherwise `TInferCuda.Available` is false.
  - *Kernels:* CUDA C under `tools/cuda/`, to PTX with `nvcc` (`compute_75`), checked in
    as `cardinal` arrays (`mormot.ai.infer.cuda.ptx.inc`, `tools/cuda/build-kernels.sh`).
    The driver translates the PTX on loading for its GPU. `nvcc` 13.4.92 comes from
    NVIDIA's pip package and also runs on aarch64: building happens on the laptop, the
    RTX computer remains the test machine. The PTX (ISA 9.4) requires a driver for CUDA 13.4
    or newer (PTX is exempt from NVIDIA's minor version compatibility) and
    at least Turing.
  - *Test:* `TTestInferCuda` (`AddMatchesCpu` bit-identical over 1,000,003 and 17 values,
    `RefusesMisuse` with the driver's error name, `UploadDownload`), SKIP without a driver,
    `LAI_REQUIRE_CUDA=1` turns that into an error. RTX 5090 (compute 12.0, driver
    CUDA 13.4): 11 assertions green under FPC 3.2.2 and Delphi 13. Counterproof (kernel
    subtracts) makes 2 fail.
- *C2, done 2026-10-17:* `TInferCudaBackend` (`mormot.ai.infer.backend.cuda`), the
  fast CPU backend with `Linear` on the card for F32, Q8_0, Q4_K and Q6_K, built like
  `TInferVulkanBackend` (weight cache, scratch buffer, CPU when the device is busy).
  - *Kernel:* `tools/cuda/linear.cu`, the CUDA form of `linear.comp`: a block of 128
    threads per output and token row, the weights dequantized per element like
    `InferRowToF32`, warp shuffle reduction; half float via `cvt.f32.f16` (without
    `cuda_fp16.h`, which needs headers that are missing in the pip package). Correct first, speed in C5.
  - *Test:* `LinearMatchesReference` (4 types × 6 shapes up to 70,001 outputs, bias, cache
    bit-identical, Q4_0 on the CPU). Green on the RTX 5090 under FPC 3.2.2 and Delphi 13
    (Windows) and under FPC 3.2.2 in the WSL of the RTX computer (Linux, `libcuda.so.1` of the
    WSL; the whole inference suite 2572 assertions). Counterproof (one error each in Q8_0, Q4_K
    and Q6_K) makes 18 fail, F32 stays green.
- *C3, done 2026-10-17:* `tools/cuda/ops.cu` with `rmsnorm`, `addnorm`, `swiglu`,
  `qkrope` (head norm, rotation, KV storing) and `attention` (causal, GQA; correct
  first: the scores in a scratch on the card, softmax, then the values - tiles in
  C5). `TInferCuda.Enqueue` starts without waiting (one stream, the order is kept),
  `Synchronize` waits, `TInferCuBuffer.CopyTo` copies on the card.
  - *Test:* `OpsMatchCpu` against `RmsNorm`, `Add`, `SwiGlu`, `Rope` and `CausalAttention` of the
    CPU reference (prompt, rows after a prefix, decode over 300 keys, head 256,
    the cache outside the new rows unchanged), `qkrope` and `attention` directly
    one after the other; `UploadDownload` checks `CopyTo`. RTX 5090: 112 assertions green under
    FPC 3.2.2 and Delphi 13. Counterproof (divisor of the norm, sign of the rotation,
    causal limit) makes 14 of 23 fail.
- *C4, done 2026-10-17:* `TQwen3Cuda` (`mormot.ai.infer.model.qwen3.cuda`), the
  CUDA form of `TQwen3Vulkan` behind the same `TQwen3Device` contract: the whole
  forward pass on the card, `TNativeLlmClient` takes it via `Device`.
  - *Flow:* per chunk and layer `EnqueueLinear` (Q, K, V, O, gate, up, down; without
    waiting, weights from the backend's cache), `qkrope`, `attention`, `addnorm`
    (residual plus norm of the next layer), `swiglu`; finally norm, head and a
    single download of the logits. `GpuLock` holds the card for the whole pass; `Linear`
    of other threads computes on the CPU meanwhile.
  - *Memory:* Chunks up to 256 rows, halved until the attention scores stay under 256 MB
    (a single row alone can be above that, until C5 brings the attention without a scores buffer).
    The KV cache grows as on the CPU and copies the existing tokens over on the
    card (`CopyTo`); the scores buffer gets a quarter of reserve, otherwise every
    decode step would allocate anew.
  - *Test:* `TinyQwen3MatchesCpu` (F32 and Q8_0: prompt over two chunks, decode,
    prefix reuse, `ClearWeights`, greedy, cache growth with content),
    `TinyHeadDim256MatchesCpu`, `Qwen3GgufMatchesCpu` (Qwen3-0.6B Q4_K_M: logit cosine
    at least 0.9972, Q8_0 0.9991, argmax 16 of 16) and `NativeClientOnDevice` (answer
    word for word identical to the backend, next step from the prompt cache on the card). RTX 5090:
    159 assertions green under FPC 3.2.2 and Delphi 13 and under FPC 3.2.2 in the WSL
    (Linux, whole inference suite 2645). Counterproof (scores stride, norm of the wrong
    layer, last row, length after decode, cache growth without copy) fails in each
    of the five cases.
- *C5, speed:* `llm-bench … cuda` measures like `vulkan` (shared path via
  `TQwen3Device`). Starting point on the RTX 5090 (Qwen3-0.6B, prefill / decode in tokens/s):

  | Model, prompt | Vulkan | CUDA after C4 |
  |---|---|---|
  | Q8_0, 200 | 13,683 / 358 | 1,859 / 222 |
  | Q8_0, 1000 | 14,581 / 364 | 1,494 / 109 |
  | Q4_K_M, 200 | 13,008 / 332 | 1,543 / 219 |
  | Q4_K_M, 1000 | 13,799 / 347 | 1,283 / 108 |

  - *C5a, done 2026-10-17:* `attention` is now the CUDA form of `attention.comp`
    (blocks of up to 8 queries - heads of one KV group times rows -, key tiles
    to 128, online softmax, the keys of a row split into ranges when decoding) with
    `attnmerge`; the same split as Vulkan (`SplitKeys`, preset 64). The scores buffer
    and its chunk limit are dropped. Decode at 1000 tokens of context: Q8_0 109 → 249, Q4_K_M
    108 → 213 tokens/s (as fast as at 200). Test: `OpsMatchCpu` with head blocks and
    1 to 5 ranges (also empty late ranges), `TinyQwen3MatchesCpu` decodes
    alternately with and without the split; RTX 5090 175 assertions green under FPC 3.2.2 and
    Delphi 13. Counterproof (weight in the merge, range one key too short, no
    rescaling, merge missing) fails in all four cases.
  - *C5b, done 2026-10-17:* the matrix products as CUDA forms of `linear8.comp`
    (4 outputs per block, one per warp, up to 8 rows, warp shuffle sum) and `gemm8.comp`
    (tile 64 × 64, activations and dequantized weights in shared memory), chosen
    as on Vulkan (`LinearShape`: `gemm8` from 16 rows, otherwise `linear8`, the simple
    kernel remains as fallback; `FastLinear` switches to it alone). Weight buffers are
    rounded up to whole 32-bit words: the kernels read words, the last one of a
    Q8_0 or Q6_K row reached 2 bytes beyond the data (Codex finding).

    | Model, prompt | Vulkan | CUDA after C5a | CUDA after C5b |
    |---|---|---|---|
    | Q8_0, 200 | 13,670 / 361 | 1,922 / 243 | 12,335 / 266 |
    | Q8_0, 1000 | 14,634 / 375 | 1,895 / 249 | 12,893 / 273 |
    | Q4_K_M, 200 | 13,017 / 332 | 1,589 / 226 | 11,358 / 274 |
    | Q4_K_M, 1000 | 13,922 / 346 | 1,548 / 213 | 11,887 / 281 |

    Test: `LinearMatchesReference` every shape with and without `FastLinear`, plus F32 with 520,
    100 and 36 inputs (all three kernels); RTX 5090 265 assertions green under FPC 3.2.2
    and Delphi 13 and under FPC 3.2.2 in the WSL (Linux, whole inference suite 2751). Counterproof (bytes in `weights8`, Q4_K minimum, last row in `gemm8`,
    shuffle over 16 lanes, `gemm8` for unsuitable inputs) fails in all five cases.
  - *C5c, done 2026-10-17:* a decode step as a CUDA graph. The measurement showed where
    the missing millisecond went: the host needed 1.8 ms for the roughly 370 kernel launches
    of one token, the card waited between them. `TInferCuda.CaptureBegin`/`CaptureEnd`
    record the step (stream capture) and start it as one graph; the graph
    of the previous step takes over the new parameters (`cuGraphExecUpdate`), with a different
    shape it is rebuilt. For this all kernels and copies run on a stream of their own,
    non-blocking, and only that stream is waited on (`cuStreamSynchronize`): a
    second instance in the same primary context, in another thread, may copy and wait during
    a recording (Codex finding; with a blocking stream and copies on
    the legacy stream it failed with `CUDA_ERROR_STREAM_CAPTURE_IMPLICIT`).
    `TQwen3Cuda.UseGraphs` (preset on). In addition the two inner loops of the attention
    were unrolled (`#pragma unroll 8`, decode +10 %); the same in `linear8` brought nothing and
    stayed out.

    | Model, prompt | Vulkan | CUDA after C5b | CUDA after C5c |
    |---|---|---|---|
    | Q8_0, 200 | 13,683 / 358 | 12,335 / 266 | 12,392 / 404 |
    | Q8_0, 1000 | 14,596 / 376 | 12,893 / 273 | 13,319 / 407 |
    | Q4_K_M, 200 | 12,993 / 331 | 11,358 / 274 | 11,367 / 360 |
    | Q4_K_M, 1000 | 13,893 / 349 | 11,887 / 281 | 12,193 / 362 |

    Test: `GraphRunsCapture` (recording, updating with different parameters, different
    shape, refusal of copies and waiting during the recording, abort, a second
    instance in another thread), `TinyQwen3MatchesCpu` decodes first kernel by
    kernel, then as a graph. RTX 5090: 279 assertions green under FPC 3.2.2 and Delphi 13
    and under FPC 3.2.2 in the WSL (Linux, whole inference suite 2765). `CopyTo` between
    buffers of two instances is rejected (two streams, Codex finding).
    Counterproof (no update, no launch, abort without end of the recording, copy on the
    legacy stream, blocking stream) fails in all five cases.

### Phase D — further decoder families

Plan, candidates and order: [backlog.md](backlog.md), section B4 (MoE, sliding
window, gpt-oss-20b, Gemma 4, Gated DeltaNet, Kolibri); the finished slices in
[the 0.1.0 changelog](changelog/0.1.0.md).

**D1 done (2026-10-17): shared decoder types.** Pure refactoring, the computation is
unchanged (all Qwen3 tests green without change, decode speed the same).

- `mormot.ai.infer.decoder`: `TDecoderModel` (load and check weights, forward, reuse,
  greedy, handover to a device), `TDecoderContext` (KV cache of a sequence),
  `TDecoderDevice` (GPU), `TDecoderConfig`. New in the configuration is `Spec`, the kind of
  each layer: `Mixer` (today only `dmAttention`) and `Ffn` (today only `dfDense`). Forward
  branches on it per layer (`AttentionBlock`, `DenseBlock`); a family that leaves `Spec`
  empty gets attention and SwiGLU everywhere.
- `mormot.ai.infer.model.qwen3` is now only the family: settings from `config.json`
  or the GGUF metadata, tensor names, weights. The old names (`TQwen3Context`,
  `TQwen3Config`, `TQwen3Device` ...) remain as aliases.
- `mormot.ai.infer.tokenizer`: `TInferTokenizer`, the interface that template and
  parser need (`TBpeTokenizer` inherits from it). `mormot.ai.infer.chat`: `TChatTemplate`
  (a family overrides `Build`). `mormot.ai.llm.native`: `TNativeOutputParser` assembles
  the answer (content, reasoning, tool calls, usage); a family overrides
  `Token` (which ids stop, open reasoning or a tool call) and `FlushOpen`.
- Two registrations: `RegisterDecoderModel` (model class by `model_type` or
  `general.architecture`; `NewDecoderModel`, `NewDecoderModelFromGguf`) and
  `RegisterNativeFamily` (tokenizer, template and parser for the model class).
  `TNativeLlmClient` chooses through them: `TNativeLlmClient.Create(folder)` reads `model_type`,
  `CreateFromGguf` the architecture.
- Devices (`TQwen3Vulkan`, `TQwen3Cuda`) take a `TDecoderModel` and reject models
  whose layers are not all attention with a dense block (`HasOnly`).

*Attaching a family:* a unit with `TXxxModel = class(TDecoderModel)` that overrides `ModelType`,
`Architecture`, `LoadConfig`, `LoadGgufConfig` (both end with `CheckConfig`),
`GgufName` and `LoadWeights` and registers itself in `initialization` with
`RegisterDecoderModel`; if it needs other layers, it extends `TDecoderMixer` or
`TDecoderFfn`, fills `Spec` and gets a branch of its own in `Forward`. For the client,
add tokenizer, template and parser (or the existing ones) with `RegisterNativeFamily`.

*Tests:* `DecoderFamilies` (registration, `NewDecoderModel` from folder and GGUF, `Spec`,
foreign `model_type`/architecture rejected) and `NativeFamilies` (classes of Qwen3,
incomplete registrations ignored, parser without tokenizer rejected). Green under
FPC 3.2.4 and 3.2.2 (WSL, 2600 assertions), on the RTX computer with a real model under
FPC 3.2.2, Delphi 13 and Delphi 7. Counterproof: eleven injected faults (layer list not filled, `HasOnly` always false, registry finds no class by `model_type` or architecture, foreign `model_type` or foreign architecture accepted, parser does not close open blocks, line breaks before a tool call remain, parser without tokenizer, family search ignores the class, family registered without template) - all fail.

**D2 done (2026-10-17): Mixture of Experts on the CPU.**

- `TDecoderFfn` has `dfMoe`; `TDecoderConfig` additionally `Experts`, `ExpertsUsed`,
  `ExpertIntermediate` and `NormTopK`, `TDecoderLayer` the router (F32, even if the
  matrices are quantized on loading) and the experts as one weight each.
- `MoeBlock`: RMSNorm, router logits, per token softmax (in double), the `ExpertsUsed`
  highest (on a tie the smaller id), normalized to sum 1 if `NormTopK`. Then
  expert by expert in id order (as the reference adds): its tokens gathered,
  one SwiGLU block over them, added into their rows with the router weight. Decode thus computes
  only the chosen experts, prefill one block per expert over all its tokens.
- `TQwen3MoeModel` (`model_type` `qwen3_moe`, GGUF architecture `qwen3moe`): experts from
  safetensors individually (`mlp.experts.E.gate_proj` ...), from GGUF as slices of the 3-D tensors
  `ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps` (`TDecoderModel.GgufExperts`, Q8_0,
  Q4_0, Q4_K, Q6_K, in place); dense layers according to `mlp_only_layers` and
  `decoder_sparse_step`, in GGUF where `ffn_gate_inp` is missing. GGUF holds no
  normalization: as llama.cpp does for qwen3moe, always normalized. Tokenizer, template and parser
  are those of Qwen3.
- GPU devices reject MoE models (`HasOnly`), that comes with D3.

*Reference:* `tiny-qwen3moe` (transformers 5.19 `Qwen3MoeForCausalLM`): 3 layers, 0 and 2 with
8 experts of width 64 and top-2, layer 1 dense; the first seed from 20261017 for which
the gap between the k-th and the (k+1)-th router logit of every token is at least 0.05 (otherwise
the expert choice would depend on rounding; chosen 20261018 with 0.17). Plus a variant without
normalization and GGUF files (Q8_0, Q4_0 from ggml) with 3-D experts.

*Tests:* `TinyMoeMatchesReference` (all states up to 3e-6, cache and prefill in two
parts bit-identical to the whole pass, greedy, without normalization), `TinyMoeQuantized` (Q8_0
on loading: at most 0.21 next to FP32 at cosine 0.9991 - the router of the tiny model is
sharp, token 5 of case 1 moves by 0.2 in layer 2; GGUF: every expert byte for byte like
our quantization, Q4_0 logits next to ours), `TinyMoeRefused` (missing keys,
more experts per token than experts, widths and experts that do not match the file),
`Qwen3MoeChatClientGguf` (Qwen3-30B-A3B Q4_K_M behind `TNativeLlmClient`, where the file
is located). Counterproof: 14 injected faults (probabilities not normalized, `NormTopK` skipped, lowest logit chosen, one expert twice, router weight skipped, sum not cleared, output into the gathered row instead of its own, every expert the same GGUF slice, shape of the experts unchecked, more experts per token than experts, `mlp_only_layers` skipped, `decoder_sparse_step` shifted by one, in GGUF every layer with experts, router quantized) - all fail, the doubled expert by a crash (the gather buffer overflows; `Route` never chooses twice).

*Qwen3-30B-A3B* (`Qwen/Qwen3-30B-A3B-GGUF`, revision `e4d4baf…`, `Qwen3-30B-A3B-Q4_K_M.gguf`,
SHA-256 `0d003f66…`, 18.6 GB; Q4_K, Q6_K
for a part of `attn_v` and `ffn_down_exps`, router F32) on the RTX computer (i9-14900K,
22 threads, CPU): loaded in 3.8 s, 17.7 GB peak; prefill 85 tokens/s, decode 16
tokens/s at 200 tokens of prompt (for comparison Qwen3-0.6B Q8_0: 759 and 70). Answers
`chat_en` with "Paris". Green under FPC 3.2.2, Delphi 13 (3165 assertions each) and Delphi 7
(1978, the 30B test needs a 64-bit process).

**D3a done (2026-10-17): Mixture of Experts on CUDA.**

- `TQwen3Cuda` takes layers with experts. The router computes on the device, its logits
  come down (one wait per MoE layer), the host makes the choice as on the CPU
  (`TDecoderModel.Route`). The token rows and weights of each expert go up in one
  upload; then expert by expert in id order: `gatherrows` gathers its
  rows, the existing linear kernels compute gate, up and down
  (`TInferCudaBackend.EnqueueLinearAt`: weights at a device address), `swiglu`,
  `scatteradd` adds with the router weight into the rows of its tokens (`tools/cuda/ops.cu`:
  `fill0`, `gatherrows`, `scatteradd`).
- The experts of a layer lie as one buffer on the device if they lie one after another in the
  host's memory (a 3-D tensor in GGUF): each expert an offset. Otherwise
  (safetensors) one buffer per expert. Individual buffers for the 18432 experts of
  Qwen3-30B-A3B would have more than doubled CUDA's 2 MB granularity (about 40 GB).
- No CUDA graph with experts: the host chooses in every layer.

*Tests:* `TinyMoeMatchesCpu` (F32 with one buffer per expert, Q8_0 from GGUF in one buffer,
Q8_0 on loading, cache in half floats; 300 tokens of prompt in two chunks, decode steps,
`ClearWeights`), `Qwen3MoeGgufMatchesCpu` (Qwen3-30B-A3B against the fast CPU, token by
token prescribed: under FPC argmax 16 of 16 and smallest cosine 0.992, under Delphi 13 with
different CPU kernels 15 of 16 and 0.988 - with close router decisions an expert can
flip; threshold 0.98 and 14 of 16).
Tolerances of the sharp tiny router: half-float cache up to 4.6e-3, Q8_0 on loading cosine
0.9988 (the CPU also quantizes the activations). Counterproof: nine injected faults
(`scatteradd` without router weight, `gatherrows` takes the row of the block, output not
cleared, all experts the tokens of the first, all experts at the same address, experts
always taken as one buffer, a graph despite experts, router weights not adopted,
the router logits of the first row for all) - all fail, one through a hanging
kernel (reading beyond the buffer). Review: Codex found that `InferCompare` takes NaN and
infinite values out of the cosine; the new tests check `NonFinite` too.

*Qwen3-30B-A3B Q4_K_M on the RTX 5090 (CUDA):* uploaded in 2.8 s; prefill 384 tokens/s
at 200 tokens of prompt, 494 at 2000 (CPU: 85 and 67); decode 33 to 35 tokens/s (CPU: 16 and
11). Decode depends on the three wait points per MoE layer (router down, two uploads)
and on about 45 kernel launches per MoE layer without a graph - the next lever is the choice on
the device (a route kernel, linear with expert ids from a device buffer, then a
graph again).

**D3b done (2026-10-19): Mixture of Experts on Vulkan.**

- `TQwen3Vulkan` takes layers with experts. The router computes in the batch, its logits go into
  a readable buffer, then the batch is submitted and waited for (one wait per
  MoE layer); the host chooses as on the CPU (`TDecoderModel.Route`), writes token rows and
  weights of each expert into a host buffer and starts the next batch, which copies them to the
  device. Then expert by expert in id order: `gatherrows.comp`, gate and up
  (`TInferVulkanBackend.RecordLinearAt`), `swiglu.comp`, down, `scatteradd.comp`; before that
  `fill0.comp` clears the output. Where the rows of an expert begin is passed as a push constant
  (`First`), not as an offset of a binding.
- Bindings with offset: `TInferVulkan.BatchDispatchAt` binds a slice of a buffer
  (offset a multiple of `minStorageBufferOffsetAlignment`, range at most
  `maxStorageBufferRange`; `MinStorageAlignment` reads the limit at byte 296 + 328 or
  + 320 under 32 bit). So the experts of a layer stay one buffer if they are one
  tensor in GGUF and each expert lies at a bindable offset (at least 4 bytes, the
  shaders read words) - individual buffers for 18432 experts otherwise ran into
  `maxMemoryAllocationCount` (under Windows often 4096). Otherwise (safetensors, Q8_0 on loading)
  one buffer per expert. The range must fit into a binding, the buffer as a whole need not.
- A batch has at most 4096 descriptor sets, one expert needs six: With models with
  hundreds of active experts in a prefill chunk the batch is split before every layer, every
  expert and the head when space gets tight (`TInferVulkan.BatchRoom`,
  `TQwen3Vulkan.NeedRoom`).

*Tests:* `BindsAtOffset` (slice from index 0, bytes before and after unchanged;
misaligned, too long, overflowing offset and wrong lengths are rejected),
`TinyMoeMatchesCpu` as on CUDA, plus the GGUF case with at most 40 dispatches per batch
(the experts of a layer across several batches) and the check that GGUF takes one buffer
per layer (`ExpertBuffers`), `Qwen3MoeGgufMatchesCpu` (Qwen3-30B-A3B against the fast
CPU, token by token and with the CPU's expert choice, see below). Green on the RTX 5090
(FPC, Delphi 13, Delphi 7) and the Adreno X1-85. Counterproof: thirteen injected faults
(shader without router weight, row of the block instead of the token row, `First` skipped,
output not cleared, all experts at offset 0, `RecordLinearAt` without offset, `Bind` without
offset, `Bind` without alignment check, batch never split, GGUF never one buffer,
router weights not adopted, router logits of the first row for all, weights copied from the
token rows) - all fail. Review: Codex found the limit of descriptor sets,
an overflow in the range check and a head in more parts than a very small batch
holds (now a clear message), the Claude finder the alignment below 4 bytes and that the
test did not prove the one-buffer path; all fixed.

*The expert choice prescribed in the comparison (`TDecoderRouteTape`).* Before, the 30B comparison measured
computation accuracy and routing in one cosine: if an expert flips on a close router decision,
the logits deviate without anything being wrong (threshold then 0.98 and 14
of 16). Now `TDecoderModel.Route` records experts and weights of each token
and layer during the CPU run (`drmRecord`); during the run on the device `Route` computes its own choice from the
device's logits, compares it and passes on the recorded one (`drmReplay`). One run
thus checks both separately: the logits only the computation (cosine at least 0.99, argmax
at least 15 of 16), the deviating choices the routing - allowed only with a close gap
between the k-th and the best omitted router logit (at most 0.1). Measured on CUDA and
Vulkan: under FPC cosine 0.9995, argmax 16 of 16, 162 of 1344 choices different with at most
0.052; under Delphi 13 0.9975, 15 of 16, 121 different with at most 0.071 - the remaining
deviation under Delphi comes from its CPU computation (backlog B13), not from the routing.
`RouteTapeReplays` checks the tape on the CPU: the same tokens replayed give the same
bits; the choice of other tokens forced counts deviations and changes the logits; an empty
tape raises an exception; Route called directly outputs experts and weights of the
recording bit-identically. Because the router logits of a wrong row are plausible in themselves
(small gap), additionally: at most a quarter of the choices different (measured 12 and
9 %, with this error 47 %). Counterproof of the tape: six errors (own choice instead of the
recorded one passed on, own weights, deviations not counted, gap from the
highest instead of the k-th logit, router logits of the first row on CUDA and on Vulkan) - all
fail; the one with the own weights survived at first, hence the direct test of Route.
Review: Claude finder and Codex found a `RouteTape := nil` on a model that was not loaded
in the `finally` of the tests and a comment that claimed more than was checked (now: recording
leaves the logits bit-identical); fixed.

*Qwen3-30B-A3B Q4_K_M on the RTX 5090 (Vulkan):* uploaded in 2.3 s, peak 17.9 GB;
prefill 489 tokens/s at 200 tokens of prompt, 642 at 2000; decode 43 to 44 tokens/s. CUDA in the
same run: prefill 383, decode 41 - Vulkan is ahead here, because an MoE layer on CUDA has three
wait points (router down, two uploads), on Vulkan one. On the M2 Pro (MoltenVK)
the full suite is green (2942 assertions, the tiny MoE on the GPU).

**D1b done (2026-10-19): Qwen2 / Qwen2.5 as a family.**

- `TQwen2Model` (`model_type` and GGUF architecture `qwen2`, looked up in
  `modeling_qwen2.py`): the same decoder as Qwen3 with a bias on the Q, K and
  V projections (none on O) and without RMSNorm per head. `config.json` names no `head_dim`
  and the GGUF file no `attention.key_length`: hidden divided by heads, with a check. Qwen3
  continues to require `head_dim` (`TQwen3Model.HeadNorm`).
- `TDecoderLayer` carries `QBias`, `KBias`, `VBias` (nil without); the CPU passes them to `Linear`,
  the head norms are dropped if `QNorm` is nil. Vulkan (`RecordLinear` with bias) and CUDA
  (`EnqueueLinear(At)` with bias) upload the biases in `UploadWeights`, so that neither a
  batch nor a CUDA graph has to upload; `qkrope.comp` and the CUDA kernel `qkrope` have
  a switch `norm` (0: q and k stay, `qn`/`kn` are not read).
- `TQwen2ChatTemplate`: the template of Qwen2.5 (revision `7ae5576…`): always a system turn
  (without a system message the default text of Qwen), tools in it, arguments of a
  tool call through `tojson` (`PythonJson`), `<tool_response>` as text - Qwen2.5 has no
  token for it. `TQwen2OutputParser`: the parser of Qwen3 without `<think>`.
- The GGUF loader names unsupported types by name (`unsupported ggml type 6 (Q5_0)`).

*Reference:* `tools/infer-ref/make_reference_qwen2.py` - `tiny-qwen2` (2 layers, bias not equal to
zero, `head_dim` 16 from 64/4, BF16, as GGUF Q8_0 without `key_length` and a file without
`attn_k.bias`), `qwen25-chat` (the cases of `qwen3-chat` through the Qwen2.5 template),
`qwen25` (Qwen2.5-0.5B-Instruct FP32, six prompts; `generate` with `repetition_penalty` 1,
because `generation_config.json` demands 1.1 and `generate` applies it even without
sampling).

*Tests:* `TinyQwen2MatchesReference` (all states, greedy, GGUF, missing bias rejected),
`Qwen25MatchesReference` (states and last logits up to 2e-3, greedy of all six prompts
identical), `Qwen25Gguf` (Qwen's Q8_0: cosine 0.990 to 0.995, largest error 2.6 - more than
with Qwen3-0.6B; greedy equal up to a position where the reference was less than 3 sure;
Q4_K_M rejected, see backlog B16), `Qwen25ChatTemplateMatchesReference` (same ids
and same text as transformers; the Qwen3 template rejects the tokenizer without `<think>`),
`Qwen25ChatClient` (`TNativeLlmClient`: "Paris", a tool call `get_weather` with
`{"city": "Berlin"}`), on Vulkan and CUDA `TinyQwen2MatchesCpu` and `Qwen25GgufMatchesCpu`
(cosine 0.999, argmax 16 of 16 on RTX 5090 and Adreno X1-85), the CUDA op test `qkrope`
also without norm. Green on the RTX 5090 under FPC and Delphi 13 (3606 assertions) and Delphi 7
(2174). Counterproof: thirteen injected faults (no Q bias on the CPU, head norms never,
head_dim from hidden / 2, `attn_v.bias` misnamed, no default system turn, arguments
literal, assistant with calls as text, `<tool_response>` as id, parser stops at a
think id, on Vulkan no K bias and always the head norm, on CUDA no bias and never the
head norm) - all fail. Review: Claude finder and Codex without finding; the finder missed the test
for empty arguments (`{}`), now there.

**B25: two Vulkan comparisons on the Adreno X1-85 (2026-12-03).** Reason: the Vulkan suite
on the Snapdragon laptop had been red since 2e (2 checks) and hid new errors - in the
counterproofs of 8b, `Gemma4MatchesCpu` failed there for every mutant.

- *Narrowed down:* built older commits in a worktree and ran them on the Adreno.
  `Gemma4MatchesCpu` (F32 with half-float cache, relative error 0.0238 against 0.015 allowed) was
  already red at the commit that brought the test (`aaf53de`, D6e2) - not a regression, the
  tolerance had been measured on the RTX. `Qwen25GgufMatchesCpu` (Q4_K_M, argmax 12 of 16, 14
  required) was green up to `6208e1a` and red from `5098254`: the vectorised `exp` of the
  fast CPU backend (B22 2b) - the Vulkan side stayed the same, the CPU reference moved.
- *Half-float cache:* a measurement attempt stored 4096 known values through `qkrope.comp -DKVF16`
  (without norm and RoPE): every stored half float equalled the truncated value, only 2002
  equalled the one rounded to the nearest even number - `packHalf2x16` truncates on this driver,
  every value in the cache becomes slightly smaller. The CPU (`InferSingleToHalf`) and CUDA
  (`cvt.rn.f16.f32`) round to the nearest even number. Fixed: `qkrope.comp` rounds itself
  (`halfRne`, a port of `InferSingleToHalf` including NaN, infinity and subnormal
  values), `packHalf2x16` is no longer used for writing. After that,
  `Gemma4MatchesCpu` is within the tolerance on the Adreno. New test `HalfRounding` (Vulkan and
  CUDA): the stored half floats bit for bit those of `InferSingleToHalf` (a NaN as
  any NaN: CUDA does not keep the payload bits) - random
  values, exactly midway between two half floats (even and odd, normal and subnormal),
  overflow, underflow, both infinities, NaN, −0 (the special values only as keys: values
  go through the multiplication by the norm factor). The same test reports through
  `tools/vk/halfprobe.comp` how the driver rounds in `packHalf2x16` - the Adreno X1-85: of
  2009 values where the two roundings diverge, all truncated.
- *Qwen2.5 Q4_K_M:* at the 4 diverging steps, the two best tokens were 0.018 to 0.073 apart on the CPU
  and 0.041 to 0.222 apart on the Adreno (logits 12 to 18) - close
  decisions that flip between the Q8 activations of the CPU and float on the device. The test
  now requires: a diverging step is close on both sides (distance ≤ 0.3),
  for Q4_K_M at least 12 of 16 equal, for Q8_0 14 as before; the cosine ≥ 0.99
  stays.
- *Counterproofs:* 5, all caught: `packHalf2x16` back for k, for v, halves rounded up instead of
  to the even number, the boundary of the subnormal values moved, the closeness bound 0.01.
- *Reviews:* Codex: `halfRne` equals `InferSingleToHalf` (recomputed at all midpoints);
  implemented: Q8_0 again with 14 of 16, special values in the rounding test, the buffers in the
  protected block.
- *Runs:* RTX (i9-14900K, RTX 5090, Windows x64) FPC and Delphi 13 each 0 / 22,580, Delphi 7 0 / 10,168 (NVIDIA rounds `packHalf2x16` to the nearest even number in all 2009 cases); Mac M5 Pro Vulkan 0 / 2,956; Snapdragon X Vulkan 0 / 3,019 - the first fully green Vulkan suite on the Adreno.

**Point 11: remainder of B21, vectorised exp for GELU-tanh and SoftmaxMasked (2026-12-05).**
Reason: inference wrap-up, Point 11. The fast backend still computed GELU-tanh (Gemma 4)
scalar in double.

- *GELU:* `GeluTanhGluF32` computes t = sqrt(2/pi) (g + 0.044715 g^3) in double, the argument
  a = -2|t| (never positive, no overflow, no cancellation) as float with the remainder
  r = a - float(a) and e = exp(a) in the float lanes of `InferExpSumF32`; e + e r corrects
  the rounding error of a to first order, the rest of the sigmoid in float:
  g / (1 + e) for t >= 0, g e / (1 + e) below that. Below t = -9 the computation of the reference
  (there 1 + tanh(t) cancels out in double: an error of a few ulp of 1, large against the
  small result, exactly 0 from exp(2t) <= 2^-53).
- *Accuracy:* A test with up = 1e8 over t from about -12.5 to 0 (2001 values) requires
  1e-6 relative plus 1e-6 absolute to the reference in double; a first version with t in float was off at t = -7 by a
  multiple of that (Codex, round 3, confirmed with a binary64 oracle). NaN, +-Inf and
  1e20 as the reference.
- *SoftmaxMasked:* `SoftmaxMaskedF32` (now in the interface, for direct tests) normalises only the
  kept columns; a NaN in a masked column no longer taints the sum.
- *Measurement* (Gemma 4 E2B Q4_0, 1000 tokens prefill, 64 decode, three rounds, RTX WSL,
  FPC 3.2.2): prefill 1790-1828 ms → 1584-1612 ms (GELU share 17 % → 6.5 %), decode
  53.0-53.4 → 50.2-50.7 ms/token. The first float version was faster (1550-1565 ms), but
  too inaccurate; with t in double and the whole sigmoid in double 1661-1683 ms.
- *Counterproofs:* without the correction e r and with the reference threshold far below - both
  caught by the strengthened test.
- *NaN and the worker threads:* On Linux aarch64 and macOS the FPC workers run
  with unmasked FPU exceptions; a NaN or -Inf gate raises an exception there. The kernel of HEAD did
  the same (probe). The NaN tests therefore compute on the test thread
  with masked FPU exceptions: 513 elements through `fFast.GeluTanhGlu` on every target, in the
  masked softmax every kept column NaN, every masked one exactly 0. The mask applies to
  both units (`Math.SetExceptionMask`): on Linux x86_64 a NaN takes the path through
  the RTL `Exp`, which computes on the x87 unit there, and `SetFpuFlags` masks only SSE on 64
  bit - the run on the RTX WSL failed on this with an FPU exception (probe: both
  kernels raise only with the SSE mask, not with both masks). The test reads the old mask
  before setting (`GetExceptionMask`), under FPC 3.2.4 aarch64 `SetExceptionMask`
  does not return the previous one (Codex round 11; the check "the FPU mask of the caller restored"
  caught the counterproof there), and under FPC x86_64 it restores the x87 control word and MXCSR separately
  (MXCSR without the sticky flags). The behaviour of the workers
  and of the calling thread is backlog B28.
- *Gemma 4 26B-A4B:* The full run on the RTX failed in `Gemma4Checkpoints`, at the
  26B MoE (case 0 max 15.2 instead of <= 12, case 2 states 0.947 instead of >= 0.975 and greedy
  leaves the reference where it was 1.1 certain). Narrowed down with four builds: the new
  softmax alone is bit-identical with HEAD, the new GELU alone shows the deviation. A
  third, equally accurate computation (the formula of the reference with float variables)
  fails in the same way (case 0 max 14.2, case 1 6.5), in case 2 it is better than HEAD.
  The new GELU is at max 2.1e-7 relative to double on 2000 samples, without
  noticeable bias (probe). With the routes of the
  reference all three agree (states >= 0.9955, logits >= 0.9989, max <= 3.97).
  The cause is therefore the routing of the 26B: roundings a few ulp apart flip other
  experts. The old thresholds were calibrated to the one computation of HEAD. New for the
  free run of the 26B: states >= 0.93 (case 0: 0.9), max 8 (case 0: 20), greedy may
  deviate where the reference was < 1.5 certain. In return the check with the routes
  of the reference is tighter: states >= 0.993 instead of 0.985, logits >= 0.998 instead of
  0.995, new max <= 6.
- *Runs:* Fast on Snapdragon X 0 / 2,738, its WSL 0 / 2,740, Mac M5 Pro Fast 0 / 2,738 and Qwen3 0 / 4,064, RTX Windows see Point 10 (Gemma 4 26B-A4B with the new thresholds green under FPC and Delphi 13), RTX WSL see Point 10; after the fix of the FPU mask Fast again on RTX Windows FPC 0 / 2,730, Delphi 13 0 / 2,730, Delphi 7 0 / 2,200, on Snapdragon X 0 / 2,741, its WSL 0 / 2,741 and the Mac 0 / 2,739.

**Point 10: bound JSON answers in the native client (2026-12-05).** Reason: inference
wrap-up, Point 10 (concept in two versions with two Codex rounds). `ResponseFormat` was
so far rejected in the native client; now it binds the answer to `json_object` or a
`json_schema`, greedy and sampled, with and without thinking, for the Qwen3 family
(Qwen2.5/3/3.5/3.8), gpt-oss (Harmony) and Gemma 4.

- *Grammar* (new unit `mormot.ai.infer.grammar`): `TInferJsonGrammar` translates a
  subset of JSON Schema - `type` (also as a list), `properties`, `required`,
  `additionalProperties` (false, true or a schema), `items`, scalar `enum`/`const`,
  `anyOf`, local `$ref` to `#/$defs/...` and `#/definitions/...`, annotations such as
  `title`, `description`, `default`, `examples` are skipped, `$schema` at the root
  only with a known dialect - into nodes. Every other
  keyword (`pattern`, `format`, `minLength`, `minimum`, `maxItems`, `oneOf`,
  `allOf`, `patternProperties`, remote `$ref` ...) is rejected before the first token,
  never skipped. Also rejected: a name twice in an object, names or strings
  without valid UTF-8, an empty name, the escape of U+0000, surrogates outside a
  pair, numbers with fraction, exponent or beyond 2^53 as a literal, and every text that is
  not a strict JSON value (see review round 4). `TInferJsonMatcher` checks byte by
  byte whether the content remains a prefix of a value of the schema (undo log: `Mark`,
  `Rollback`, `Commit`); whitespace up to `INFER_JSON_WS_MAX` per gap, digits up to
  `INFER_JSON_DIGITS_MAX` per part, so that every mask stays finite.
- *Strict parser mode:* With `ResponseFormat` the output parser of the family runs strict.
  Content arises only from text ids in the content state, and exactly their bytes are seen by the
  matcher; stop only when the matcher has a complete value (also in reasoning);
  control ids that the family does not explicitly allow are forbidden; reasoning only before
  the first content byte; fallback paths that would otherwise write text into the content are
  discarded. Harmony: only `analysis` and `final`, content only the body of `final`.
  Gemma 4: the channel head only as `thought`. Tools together with `ResponseFormat` are
  rejected (backlog B27).
- *Step:* `TNativeConstrainedStep.Choose` takes the argmax if it is finite and allowed
  (greedy shortcut); otherwise it sets every forbidden or non-finite logit to
  -Inf, lets the sampler choose and checks the choice. `Advance` feeds the bytes of a
  content token into the matcher. Text ids whose bytes cannot change anything in a free string
  are let through there without the matcher.
- *Reading the format:* `NativeResponseSchema` reads `type`, `json_schema` and `schema` from the text
  as it is written (`LlmJsonMember`, names decoded and compared exactly, every name
  at most once, nothing after the object); `OpenAIJsonSchemaFormat` keeps the
  schema text as it is written and in strict mode sets only the top-level
  `additionalProperties`. Both require a strict JSON value (`LlmJsonIsOneValue`).
- *Measurement* (`demos/infer/json-bench`, Marie Curie question, four fields, 3 runs, warm, end to
  end, ms per token, free → bound):

  | Model / device | greedy | sampled |
  |---|---|---|
  | Qwen3-0.6B CUDA | 1.77 → 2.41 | 5.90 → 9.70 |
  | Gemma 4 E2B CUDA | 13.28 → 15.50 | 24.17 → 30.77 |
  | gpt-oss-20b CUDA | 7.49 → 7.78 | 14.18 → 15.93 |
  | Qwen3-0.6B Vulkan (RTX) | 2.84 → 3.21 | 8.03 → 11.09 |
  | Gemma 4 E2B Vulkan (RTX) | 14.80 → 16.53 | 25.20 → 31.38 |
  | gpt-oss-20b Vulkan (RTX) | 7.54 → 8.05 | 15.16 → 16.47 |
  | Qwen3-0.6B CPU (i9) | 22.09 → 30.45 | 35.22 → 38.42 |
  | Qwen3-0.6B CPU (Snapdragon X) | 13.51 → 15.38 | 17.95 → 20.80 |
  | Qwen3-0.6B Vulkan (M5 Pro) | 4.31 → 4.84 | 5.45 → 10.04 |
  | Qwen3-0.6B CPU (M5 Pro) | 6.10 → 6.58 | 6.75 → 11.14 |

  Every bound answer that stopped was a value of the schema; free, Qwen3 did not keep
  to the field names (`birth_year` instead of `born`). gpt-oss sampled: 2 of 3 stopped, one
  ran into the 160 tokens. Greedy needs a full mask at only 4 of 41 steps (`` ``` ``,
  `birth`, `_year`, `' "'`); a full mask costs about 20 ms on the Snapdragon X and
  about 55 ms on the i9 (backlog B27: prefix tree).
- *Tests:* `TTestInferGrammar` (objects, literals, `anyOf`, `$ref`, strings and limits, matcher
  with rollback at every position, random paths over the real Qwen3 vocabulary, rejected input),
  strict modes in `test.infer.qwen35chat`, `test.infer.harmony`, `test.infer.gemma4`,
  `ChatPrompt` in `test.infer.llm` (reading the format, builder, `LlmJsonIsOneValue`).
- *Counterproofs:* 42 mutations (M1-M42) in grammar, step, parsers, format reading,
  builder, validator and kernels, all caught (two only after sharper test cases:
  `[1.,2]` directly at the validator, because the document parser rejects `[1.]` anyway).
- *Reviews:* Concept Codex in two rounds. Code Codex and a Claude finder in five rounds:
  among others the rejection instead of skipping of unknown keywords, comparing names exactly,
  the format as text instead of rewritten, escapes and surrogates, UTF-8 of the
  names, an empty name; round 4 (both): the strict scanner from mORMot let values without
  a comma through, `{"enum":[true false]}` was read as `[true,"alse"]` - now an own
  validator after RFC 8259 (`LlmJsonStrictEnd`, whitespace only space/TAB/LF/CR, numbers after the
  RFC, depth up to 256), checked before any trimming; json-bench counts the fields in the raw text and
  checks `born` at the number token. Round 5 (Codex): invalid UTF-8 in strings of the builder
  (now strict UTF-8 in `LlmJsonStringEnd`), a schema through `OpenAIJsonSchemaFormat`
  cost two levels of depth (format depth 258 = 256 + two wrappers), `~2` in a
  `$ref` bound to a definition (token now decoded in one pass, every other
  `~` rejected), the strict builder lost whitespace after the replaced value, json-bench
  rejected `1e999`. Round 6 (Codex and Claude finder): Delphi 13 bytes in literals
  (test data now built from bytes), `LlmJsonMember` aborted at a name that cannot be decoded
  (now skipped). Rounds 7 to 10 without finding in the code; round 8 demanded
  sharper NaN tests (see Point 11) and led to backlog B28; round 10 (Codex and
  Claude finder) to the thresholds of the 26B: `Gemma4GgufCheckpoints` adjusted as well,
  the greedy distance 1.5 stays deliberately for all cases (the flipping does not depend on the case).
- *Runs:* RTX Windows FPC and Delphi 13 the infer suite each 0 / 26,719 except the 26B GGUF under the old thresholds, with the new `Gemma4GgufCheckpoints` 0 / 3,122 and `Gemma4Checkpoints` 0 / 3,588 (both compilers), Delphi 7 0 / 11,229; llm suite FPC 0 / 1,534, Delphi 13 0 / 1,537, Delphi 7 0 / 1,535; mcp suite FPC 0 / 1,438, Delphi 13 0 / 1,438, Delphi 7 0 / 1,434. RTX WSL (x86_64, FPC 3.2.2) infer suite 0 / 13,989 (after the fix of the FPU mask in the NaN test, see Point 11), llm suite 0 / 1,540, mcp suite 0 / 1,438. Snapdragon X (FPC 3.3.1) and its WSL (FPC 3.2.4): Grammar 0 / 372, LlmNative 0 / 356, Qwen35Chat 0 / 214, Harmony 0 / 178, Gemma4 0 / 260. Mac M5 Pro: Grammar, LlmNative, Qwen35Chat, Harmony, Gemma4 and Vulkan 0 / 3,158 green, json-bench Qwen3-0.6B Vulkan greedy 4.31 → 4.84, sampled 5.45 → 10.04 ms per token, CPU 6.10 → 6.58 and 6.75 → 11.14.

**Point 6: telemetry, energy per phase in `llm-bench`, GPU temperature in the governor
(backlog B12, 2026-12-04).** Reason: inference wrap-up, Point 6 (concept with three
Codex rounds). Until now the engine could not say what a run produces in load, power and
heat; that was possible only with `nvidia-smi` from outside.

- *Unit `mormot.ai.telemetry`:* `TTelemetry` reads what the platform provides and names
  per probe what is missing (`Missing`, no silent 0): CPU load (Windows and macOS through
  `RetrieveSystemTimes`, Linux own evaluation of the `cpu` line of `/proc/stat`), on
  Linux clock (cpufreq; a mean over only part of the CPUs is listed as "cpu clock: n of m
  cpus" in `Missing`, CPUs without both frequencies as "none of n cpus …") and temperature (hwmon, all `temp<n>_input` of a CPU chip, per chip the package value, otherwise the hottest input, then the hottest chip; the CPU thermal zones always count; only plain decimal values up to 200 °C or 100 GHz count; moved here from `mormot.ai.governor`),
  NVIDIA cards through NVML (Windows: full path in the system folder, then `NVSMI`; Linux
  `libnvidia-ml.so.1`; not in a 32-bit process): power, limit, temperature,
  load, clock, energy counter. `TTelemetryStats` averages time-weighted (CPU load by
  its interval), keeps sampled peaks and checks the energy counter for continuity;
  `TTelemetryRecorder` probes in a thread (`BeginPhase`/`EndPhase`, a running probe
  is awaited), `CalibrateEnergy` measures the step size of the counter (without an energy export it returns immediately). Energy and
  tokens per joule only from the counter, only if it is continuous and has moved, the phase
  is at least 20 counter steps long and the probes are at most 1 % of the phase away from the
  time marks of the caller (`PhaseEnergy`, `TokensPerJoule`) - otherwise the reason.
- *Structure oracle:* a C program against `nvml.h` (NVIDIA/go-nvml `bf0799e`) under the
  RTX WSL: `nvmlPciInfo_t` 68 bytes (busId at 36, domain 16, bus 20, device 24),
  `nvmlUtilization_t` 8, handles 8 bytes; two readers (init, init, shutdown, one call
  keeps working). The Pascal probe (`demos/telemetry/telemetry-probe`) prints the same
  sizes and opens a second reader next to the first.
- *Counter-measurement RTX (Windows, driver 616.64):* power, limit, temperature, load
  and clock of the probe under constant load equal to `nvidia-smi` in the same second (at a
  load change values deviate at an interval of fractions of a second; the power partly to the
  hundredth of a watt, partly offset by one update of the power value); the energy counter
  jumps every about 110 ms, a probe costs 1.4 ms. CPU load with 16 of 32 threads
  busy (expected a good 50 %): per second 54, 53, 85, 38, 60, 41 %, mean 55 % - under
  Windows second values fluctuate strongly, averaged over a phase they agree. No comparison against the
  performance counters was possible: over SSH Windows refuses them.
- *Counter-measurement RTX WSL (Linux):* 16 of 32 threads busy: 50.0 to 50.1 % per second,
  `vmstat` 50 us / 50 id. NVML also works under WSL (counter step 110 ms, probe 7 to
  18 ms); cpufreq and hwmon do not exist there - clock and temperature under real Linux
  stay unchecked.
- *Counter-measurement Mac M5 Pro:* 9 of 18 threads busy: 50.0 to 58.0 % per second, `top`
  in 2-s windows 55.4 / 51.6 / 50.2 % (user + sys). Clock, temperature and GPU are reported
  as missing by the unit.
- *Finding on the way:* two probes a few microseconds apart (`BeginPhase` directly after
  a probe of the thread) see no new counter tick under Windows and macOS; at first this
  counted as contradictory and reset the base. Now the base stays and
  the next probe covers the time as well ("no counter tick"). In addition,
  `100.0 * …` computed in Single under FPC (66.666664 instead of 66.666667) - now first the share in
  double, then times 100 (also without 64-bit overflow for counters of any unit).
- *`llm-bench` with `LAI_TELEMETRY=1`:* the recorder is created before the warm-up (counter step
  on an idle card), `BeginPhase`/`EndPhase` lie exactly around the measured blocks of
  prefill and decode, on CPU as on device. It finds the card of the model through the
  PCI address: `TInferCuda.PciBusId` (`cuDeviceGetPCIBusId`, loaded optionally),
  `TInferVulkan.PciBusId` (`VK_EXT_pci_bus_info`, only if the device
  lists the extension). On the RTX CUDA and Vulkan report `0000:01:00.0`, NVML `00000000:01:00.0` -
  found. Qwen3-0.6B Q8_0, 200 tokens prefill, 4000 decode:

  | Backend | Decode | Energy | mean power (counter / NVML) | Tokens per joule |
  |---|---|---|---|---|
  | CUDA | 519.8 tokens/s, 7.695 s | 1864.6 J | 242.3 W / 236.9 W | 2.15 |
  | Vulkan | 430.6 tokens/s, 9.288 s | 2346.2 J | 252.6 W / 255.2 W | 1.70 |

  The prefill (15 ms) is shorter than 20 counter steps: no energy, the reason is stated there
  (before, the text printed a single counter step as "9.0 J").
- *Governor:* `MaxGpuTempC`, `ResumeGpuTempC`, `GpuPciBusId` ('' = the hottest card); one
  latch per source, a worker waits as long as one is set, both share the one
  wait budget `MaxCoolWaitMs`; a source that becomes unreadable releases its latch
  (`SensorsLost`). The throughput heuristic runs only as long as no threshold is active; if a
  threshold takes over (a sensor reads again), the configured duty applies, and the heuristic starts
  later with a new window and a new reference.
  `ReadGpuTempC` is virtual (default: an own `TTelemetry([tvGpuTemp])`, the selection
  in `GpuTempOf`; the reader is recreated after 30 s if its last probe did not read the
  chosen card (no library, address not found, handle invalid) or
  - without a chosen card, the hottest counts - did not read a card or NVML reports a different
  card count than at the start (`TTelemetry.BoardCountChanged`, a later
  added card; a failed count query is not a change); the gap
  of a card that was not chosen does not count. There is always exactly one reader: on
  renewal the previous one is read first, then a new one is opened next to it (two readers
  briefly side by side: structure oracle); the one that reads more is kept - the chosen card,
  without a selection the most cards, on a tie or if none reads the new one (its
  enumeration is the current one). With a chosen card the value of the kept reader counts;
  without a selection both probes are real measurements: the higher value of the two counts, whichever
  reader stays, and the cards of both count as known. Without a selection the
  governor remembers every card that gave a temperature as an own entry (identifier, UUID and
  PCI address). A reader keeps the identifiers of its start; therefore every reader links
  its cards once with the known entries when it is new, and the link holds
  for its whole lifetime - a card that moves afterwards stays linked under the identifier
  that this reader gives it. When linking a new reader, the UUID decides
  if both have one (a different UUID in the same slot is a different card), otherwise the
  PCI address (compared as an address, not as text); first the exact UUIDs are assigned across
  all cards, then the addresses, every card of the reader to at most one entry; a
  linked entry takes over the identifiers of the new reader (also without a temperature and also
  if it does not enumerate every card). An unlinked card that gives a temperature is
  a new entry; in a renewal it is linked in both readers and takes over the
  identifiers of the enumeration. The index is not an
  identifier (it moves up when a card before it is removed), a card without UUID and
  PCI address is not tracked (its gap counts as sensor loss). If the kept
  reader does not read a known entry (its card without temperature or none linked), the
  reading may set the latch but not release it - the hot card can be the unread one (the
  wait time is limited by `MaxCoolWaitMs`), and after the wait time it demands a renewal.
  If the new reader enumerates every existing card (`TTelemetry.Enumerated`), it deletes the
  entries it does not link, together with the link of the previous reader to them; the
  card that this reader has in the slot - a different one in place of the deleted one, perhaps
  the one it read hot - immediately becomes an own entry if a not yet linked card
  of the enumeration matches its identifier in this reader (read or not: the latch can
  be its), and does not take back a card that was not enumerated (a
  removed card does not hold the latch, even if another inherits its index; an
  existing one without temperature stays known); an enumeration with a card without UUID and
  PCI address deletes nothing. If the reader in use throws an exception on query, it reads
  nothing (its cards unread, a gap: renewed after the wait time; the note names the
  exception); a card count that throws an exception counts as a failed query, a
  shutdown that throws an exception ends the reader silently anyway. If creating
  the new reader fails with an exception, the measurement of the
  previous one counts; if only its query throws, it reads nothing, but its enumeration counts (a
  removed card is forgotten). If
  the reader reads nothing at all, this counts as sensor loss, as with the CPU.)
  `LoadGovernorSettings` is safe over a filled set (the set now
  has a `RawUtf8`). Tests on the wrong clock: GPU only, hot GPU next to a cool CPU
  and vice versa, shared budget, sensor loss, second worker, heuristic on and off.
- *Statistics and recorder (from the code reviews):* peaks and the number of values count on
  arrival (also a value only in the end probe), the mean weights a value up to the
  next probe; a card is the same only with the same PCI address, same name and
  same UUID, a lost one gets nothing more. The counter step applies per card (a
  card whose counter stands still gets none; after a card change in the same slot
  neither); the deviation of the endpoints counts from the times of the counter reading, not
  of the probe - per reading the farther end of its time window (timer before and after the
  call: a thread preempted in the call does not hide an offset). `BeginPhase` silently resets the CPU base, once more after the other readings of the opening probe (their duration does not belong to the phase; if this reading fails, only the next successful one sets the base, and only the
  intervals after it count). `EndPhase` fixes the phase once
  (own copy), if the end probe throws, the phase stays open and a second call
  ends it; a failed probe of the thread is listed as a gap in `Missing`, the
  thread keeps probing, the energy counter does not count as continuous across the gap (likewise
  for a failed end probe; a failed start probe leaves no phase
  open). The counter begins with its first successful reading. Under Windows with more
  than one processor group there is no CPU load ("not decided", such a computer
  was not available). The card number of the reader also belongs to the
  identity (two cards of one model without
  PCI address and UUID). A counter that jumped back is printed as the reason also for cards without
  a model.
- *Counterproofs:* latch not cleared on sensor loss, GPU skipped in `ThresholdActive`;
  `SameBoard` without UUID, weighting of the previous probe without identity check,
  deviation from the probe times, the step of card 0 for every card, no restart
  of the calibration on a falling counter, no copy of the previous probe, `EndPhase` with the
  running values, gap not named, phase closed before the end probe, `Phase` without
  copy, step without card check, jump back without reason, counter after a
  failed probe still continuous, card number not in the identity, `Gpus` of the
  reader without copy, end probe without gap, last counter value after a jump back not
  tracked, GPU temperature of the chosen card with the error of another, end probe
  only with `AddMissing`, counter without a seen first reading, `BeginPhase` leaves the old phase open after a
  failed probe, capability twice in `GpuNote`,
  processor groups ignored, PCI address with embedded null, `PhaseEnergy` without
  continuity check, base reading despite processor groups, no reason for an empty
  NVML table, start with an incomplete NVML table, CPU load of the start probe
  in the mean, interval shortened after "no tick", CPU interval from before the phase (phase opened on
  a probe without tick), continuous counter after a failed start probe,
  CPU peak from a start probe without duration, 64-bit overflow of the CPU computation,
  `/proc/stat` line with a column that is not a number (also "5x"), sums over Int64,
  one tick of load next to a huge idle time rounded to 0, GPU reader of the governor without
  a new attempt (also for partly enumerated cards, missing PCI address, invalid handle;
  conversely no new reader if nothing is missing or only a card that was not chosen is missing),
  later added card not seen, reader renewed at every check of the card count,
  reader discarded after a failed count query, first reader registered before
  creation, latch released for an unread known card, old reader kept on a
  tie, old reader kept if none reads (outdated reason in the
  note), known cards not reset after a complete reader, new reader read before the
  previous one, hot card of the old reader hidden in the renewal, hot value of the discarded reader skipped, card only of the discarded reader not known, removed known card without renewal, removed card next to a card without temperature never forgotten, exception when creating the new reader, card without PCI address forgotten in the new reader, removed card taken up again from the old probe, index of a removed card inherited by another, enumeration with a card without identifier deletes known cards, UUID from the enumeration not learned, old PCI address of the discarded reader taken over, address searched through the enumeration before the UUID, learning only from complete enumerations, new card without the identifiers of the enumeration, PCI address compared as text, PCI address before the UUID, link of the kept reader renewed after every renewal (also after moves), entries of the new reader not taken over, new card not linked in both readers of the renewal (one wait time too many), link of the kept reader to a deleted entry kept, card in place of a deleted entry known only at the next reading, exception of the reader in use not caught, no hint for a clock of only part of the CPUs (also in probe and phase text under Linux), exception of the card count not caught (and counted as a change), exception not in the note for a chosen card that was not found, exception at shutdown of a reader not caught, calibration waits without energy export, fixed message "no cpufreq files" for CPUs without both frequencies, duty lowered by the heuristic stays when a sensor reads again, enumeration of a new reader discarded whose query throws, hwmon inputs after `temp64_input` missed, invalid guest columns in `/proc/stat` accepted, cool package of one socket hides a hot second, system values with a suffix ("95000junk", also a null byte) read, oversized sensor value overflows when converting, thermal zone of a socket without hwmon value skipped next to a cool one (also without hwmon entry), counter value from a long reading window counted as on time, CPU base before the slow readings of the opening probe (also for a failed or solely successful late reading), embedded null in
  `/proc/stat` - all caught. Not caught: assigning the exact UUIDs not before the addresses
  (it would need an entry without UUID next to one with UUID, whose card took over the address
  of the first).
- *Reviews:* Concept Codex in three rounds; code Codex in sixty-four rounds and Fable
  twice (thread safety of the
  GPU reader in the governor, step and deviation per card, no tick at the phase start,
  card identity, peaks on arrival, calibration per card, the fixed phase,
  exceptions in probe and end probe, cleanup of the probe, processor groups under Windows,
  PCI addresses with embedded null, new attempt of the GPU reader on gaps and
  added cards). Rounds 20 to 28 found a chain of cases with several
  GPU readers side by side, reproduced so far only with the fake (own handles per init);
  Fable advised a single reader and found the case that counts on real
  hardware (the hot card unread, the cool one releases the latch) - implemented as
  above. Rounds 35 to 38 found cases in which a reader knows some cards only by the UUID
  and others only by the PCI address; Fable advised in a second round to record this class as a
  limit (backlog B12 Point 7), since no run shows that NVML delivers this way. Rounds
  39 to 41 led to the link per reader; their remaining cases require that an
  existing card changes the PCI address during operation and that readers with and without UUID
  alternate in doing so - likewise recorded as a limit, as well as, after round 44, readers with and without UUID in
  alternation (a replacement card in the same slot cannot be told apart from the old one without UUID).
- *Runs:* RTX (i9-14900K, RTX 5090, Windows x64) llm suite FPC 0 / 1,534, Delphi 13
  0 / 1,537, Delphi 7 0 / 1,535, infer suite FPC 0 / 26,126; RTX WSL (FPC 3.2.2) telemetry
  0 / 266, `LiveSample` with mandatory NVML 0 / 9, governor 0 / 296; Mac M5 Pro (FPC 3.2.4)
  llm suite 0 / 1,536; Snapdragon X (Windows ARM, FPC 3.3.1) llm suite 0 / 1,534, its WSL
  (FPC 3.2.4) 0 / 1,551; all Delphi demos build. `llm-bench` with `LAI_TELEMETRY=1` on CUDA
  at the last state: decode 4000 tokens 1908.0 J, 2.10 tokens per joule.
- *Open (backlog B12):* clock and power rule in the governor, `TNativeLlmClient`, distributed
  execution, AMD and Apple GPU, CPU clock and temperature under Windows and macOS, the
  Linux values on real hardware, CPU load against the Windows performance counters, the
  CPU load of a phase whose end waits for a running probe, calibration next to slow
  sensors.

**Point 9: edge cases from the reviews of D6e1/D6e2 (2026-12-04).** Reason: inference
wrap-up, Point 9 (concept with Codex review); five arrangements that no published
model has, but whose branches exist in CPU, CUDA and Vulkan. No change in `src/`,
only tests, generators and fixtures.

- *Fixtures:* `tiny-gemma4/narrow` (`make_reference_d6.py`, `moe_folder` pulled
  out of `tiny_gemma4` - `tiny-gemma4` bit-identical): full layers with heads of 16, narrower than the
  sliding ones of 32 and than the first rotation set, with a transformers reference.
  `tiny-qwen35/linear` (`make_reference_d7.py`): three DeltaNet layers, no attention; a
  forward with the transformers cache fails for this model (message in the manifest as
  `cache_error`, `cache_ok` false), hence no stepwise logits and greedy without cache.
  `gateup-odd.gguf` (`make_reference_d6d.py`): Gemma 4 with hidden 32 and experts of 25,
  Q8_0, `ffn_down_exps` in BF16 - gate and up of one expert 850 bytes, no whole words.
  All other GGUF fixtures regenerated bit-identical.
- *Variants:* `Gemma4VariantModel` loads a model normally, changes `fConfig` (without
  sandwich norms; only experts; NoRope instead of the second rotation set) and checks the
  configuration again; it aborts if the variant changes nothing or if after the check
  it is not in the configuration. `Gemma4VariantsDiffer` (CPU) shows that every variant
  changes the logits - the device tests compare a variant on both sides and
  would not see a switch that both ignore.
- *Tests:* `Gemma4MatchesReference` with `narrow` (states, rotation, greedy);
  `TinyLinearOnly` (CPU); `Gemma4MatchesCpu` on CUDA and Vulkan with cases 8-12
  (narrow, narrow NoRope, without sandwich norms, only experts, gate/up of 850 bytes - Vulkan
  one buffer per expert, CUDA no stride binding); `Qwen35MatchesCpu` with case 7 (only
  DeltaNet, one word of attention buffer per row on both devices, the tile check
  exact).
- *Counterproofs:* Vulkan 7 (Snapdragon), CUDA 7 (RTX), CPU 1 and 2 in the test helper, all
  caught: `AttnNorm` always, `FfnNorm` of the `dfDenseMoe` sum bound to sandwich norms,
  `FfnNorm` on `dfMoe`, NoRope keeps `rot`, narrow Rope2 layer keeps `rot`,
  word check of gate/up removed, attention buffer without a word per row, the CPU applies
  `AttnNorm` without sandwich norms, the variant not set.
- *Reviews:* Concept Codex. Code Codex in five rounds: buffer sizes for case 7, the
  variants check themselves (before and after `CheckConfig`), the cache probe takes only the
  recorded message, notes without a statement about foreign tools without a run,
  `Gemma4VariantsDiffer` with finite logits; last round clean.
- *Runs:* RTX (i9-14900K, RTX 5090, Windows x64) FPC and Delphi 13 each 0 / 26,126, Delphi 7 0 / 10,660; Mac M5 Pro Qwen3 0 / 4,023 (with Qwen3-0.6B), Qwen35 0 / 740, Gemma4 0 / 171, Vulkan 0 / 3,146; Snapdragon X Qwen3 0 / 5,530, Qwen35 0 / 2,017, Gemma4 0 / 235, GGUF 0 / 277, Vulkan 0 / 3,221.

**Gemma 4 E2B/E4B, slice 8c: real models and pruning of the prefill (2026-12-03).**
Reason: inference wrap-up, Point 8 (concept with Codex review). Builds on 8a and 8b.

- *8c1, against transformers:* new datasets `gemma4-e2b` and `gemma4-e4b`
  (`make_reference_d6b.py`, BF16 folder computed in float32, four prompts, last row
  of each state, the per-layer inputs of the last position, logits, greedy) and
  `gemma4-tokens/e2b`, `e4b` (`make_reference_d6d.py`: E2B discards 267 merges of the 26B and
  renames token 249788 to `<glitch_pruned_249788>`, E4B discards 253; one case per merge
  and per renamed token). `Gemma4Checkpoints` and `Gemma4GgufCheckpoints` take up E2B and
  E4B (shape, 20 and 18 shared layers, window 512); `Gemma4OnDevice` (CUDA, Vulkan)
  also the four GGUF files. `llm-bench` takes the tokenizer of the model family and warms up
  the CPU before the measurement.
- *Findings on the real files:* the Q8_0 file of E2B (`ggml-org`) contains K, V and
  `k_norm` of the 20 shared layers (601 tensors, the Q4_0 file 541) - the loader now
  accepts them if they have the shape of their source, and never reads them (fixture
  `ple-stale.gguf` with logits bit-identical to `ple-bf16.gguf`, `bad-stale.gguf` with the wrong shape
  rejected). The Q4_0 files of E2B and E4B carry the tokenizer of the 26B (all 514906
  merges, no token renamed), the Q8_0 files the corrected tables; the
  tokenizer test expects this per file (plus the number of tensors and of `attn_k`).
- *8c2, pruning:* the layers of the shared tail (`TDecoderModel.SharedTail`)
  write no cache, they read that of an earlier layer. A chunk without all
  logits therefore computes them only for the output row: on entering the tail
  the last row of the state (CPU also of the embedding for the per-layer projection, the
  table rows of every tail layer) moves to row 0, the rotation factors of the position
  past+n-1 are set anew, the attention runs with one row at this position. A
  chunk without logits and without `aNormed` skips the tail completely. Not pruned
  with `aAllLogits`, with `aOnState` (CPU), with RouteTape and with one row.
  CUDA: a second set of rotation factors for one row is loaded behind the n-row sets
  (the kernel reads the sine values at `rows*half`), the PLE offset is
  `(l*n + n-1)*P`. Vulkan: the same set lies behind the inputs in `fIn` and is copied to the start of `fDevCos`/`fDevCos2` on
  entry; the push constants for one row
  are reset. `fPart` is sized per layer in floats,
  `rows * PartRanges * (HeadDim + 2)` (Codex: the tail row can need more key ranges
  than the rows before it, and the most ranges times the widest head dimension
  could exceed a binding of 128 MiB at E2B, where no layer does), without the
  tail of a chunk without output, with an assertion at the use. `TailRows` on the context reports for the tests how many
  rows the tail computed in the last chunk.
- *Speed* (1000 tokens prefill, tok/s, without → with pruning; decode unchanged, on the
  GPUs the generated tokens equal, compared by hash):

  | Device | E2B | E4B |
  |---|---|---|
  | M5 Pro CPU | 362 → 1068 | 183 → 307 |
  | M5 Pro Vulkan | 923 → 2621 | 461 → 778 |
  | RTX computer CPU (i9-14900K) | 209 → 619 | 105 → 177 |
  | RTX 5090 CUDA | 4727 → 9640 | 3049 → 4630 |
  | RTX 5090 Vulkan | 2519 → 3631 | 1571 → 1950 |

- *Tests:* `Gemma4SharedTail` (CPU with reference and fast backend and half-float cache;
  CUDA, Vulkan with `ple`, KvF16, `ple32`, `ple-k` and a case with shared
  key ranges): chunks across the window, the last row against all rows
  (CPU bit-identical, devices within 1e-5, against the CPU within 1e-4 and 3e-2 with half-float cache),
  a chunk only for the cache, then three decode steps bit-identical to the other
  contexts, `TailRows` per chunk, with states the whole tail.
  `Gemma4SharedTailEmbeds` (CPU, CUDA, Vulkan): `aNormed` through `ForwardEmbeds` on a
  copy of `tiny-gemma4` without per-layer inputs with two shared layers (a model with
  per-layer inputs needs the ids); on the same copy (8 experts) the RouteTape: the
  CPU records every choice of every layer for three rows, the device replays them completely. `SameWeights` compares the global PLE projection
  (a folder turns it into Q8_0 on loading, the GGUF file keeps BF16: block by block within one
  quantisation step) and `PleTableNear` the table.
- *Counterproofs:* CPU 11, Vulkan 12 (Snapdragon), CUDA 12 (RTX), all caught: position of the
  tail row, missing copy of state, embedding or norm row, PLE row 0,
  rotation factors not set anew, tail one layer too early, pruning despite
  `aAllLogits` or states, attention length, skipping despite `aNormed`, pruning
  despite RouteTape, `fPart` sized only for the front rows (through the assertion).
- *Reviews:* Concept Codex. Code: Claude finder without P0/P1 (implemented: the case with
  shared key ranges, tensor count in the tokenizer test). Codex: implemented the
  `fPart` sizing per layer (P1), GGUF-only folders in the checkpoint tests, `SameWeights`
  with global projection and table, the renaming as a fixed expectation, `aNormed` test,
  file names in `UPSTREAM_BASE`, tokenizer notes restricted to the Q8_0 files. Second
  round: `fPart` in floats per layer (P1), folder with index without shards, `Q8RowsNear` with the
  stored half-float scale and NaN-proof, the temporary folder exclusive, the
  RouteTape test, the spelling of token 249788 also from the GGUF. In addition from 8a: loader,
  test, generator and docs attributed the arrangement of the shared sources in GGUF files
  to llama.cpp, without a run for it - now "arrangement of the published files, others
  not decided" (also the fields of the reference manifests). Third round: `fPart` by
  the plan that the layer really takes (sliding or full), only plans with more than one
  range; the stored scale itself checked against that of the source; both models with
  the same shapes before `SameWeights` reads; the copy without write protection and its deletion
  checked.
- *Open:* the Vulkan PLE projection in parts (backlog).
- *Runs:* RTX (i9-14900K, RTX 5090, Windows x64) FPC and Delphi 13 each 0 / 25,761, Delphi 7 0 / 10,410; Mac M5 Pro Qwen3 0 / 3,886, Gemma4 0 / 171, Vulkan 0 / 3,043 (before the last test tightening of `Q8RowsNear`); Snapdragon X Qwen3 0 / 5,395, Gemma4 0 / 235, GGUF 0 / 277, Vulkan 0 / 3,106. Counterproofs: mutations of the pruning on CPU (m1-m11), Vulkan (v1-v12, Snapdragon) and CUDA (c1-c12, RTX), every one caught - those of the sizing of `fPart` (v10, c10) through the assertion at the use.

**Gemma 4 E2B/E4B, slice 8b: CUDA and Vulkan (2026-12-02).** Reason: inference wrap-up,
Point 8 (concept with Codex review). Builds on 8a; the computation is that of the CPU.

- *Per-layer inputs:* the table stays on the host. Per chunk,
  `PerLayerTokens` writes the rows of the ids (times sqrt(P)) layer by layer `[L, n, P]` behind the
  rotation factors into the input buffer, uploaded like the embeddings. Before layer 0 a
  projection over all layers (`per_layer_model_projection` as one matrix `[L*P, H]`,
  E2B 8960 rows) and the new kernel/shader `pleinputs`: per layer and row a group
  of 128 over P values - times hidden^-0.5, norm over P, plus table row, times 2^-0.5, in
  the order of the CPU, in place in `fDevPle` (each element only by its
  thread). Per layer after the FFN residual and before the scalar: gate (linear), GeGLU with the
  inputs of this layer (CUDA: offset pointer; Vulkan: `geglu.comp` now has an
  offset in the push constant, because a binding offset would have to be aligned),
  projection, norm, residual. Per token and layer 5 more launches, once 2.
- *Shared KV:* cache buffers only for layers with their own cache; a shared layer computes
  only Q, launches `qkrope` with the Q groups alone (each group works on its head,
  the KV groups write into the cache - in the shared layer they would have run over the cache of the
  source) and reads keys and values of the source. Vulkan: the Q projection sets there the
  barrier that otherwise comes after K/V; unused descriptors get real buffers.
  K, V and `k_norm` are uploaded only where they exist.
- *FFN width per layer:* `MaxFfnWidth` for scratch and limits, `FfnWidth(l)` for the
  matrices.
- *Error paths:* `ForwardRows` checks before the first chunk the ids, all block scales of the
  table rows (`CheckPerLayerRows`, also checks the ids and a model without a table) and
  rejects `ForwardEmbeds` - a prompt over two chunks with a broken row at the
  end leaves the context as it was. Vulkan there now also checks the cache of the whole
  forward against `MaxStorageRange` (pre-existing: `Prepare` checked per chunk, a long
  prompt could end up half in the cache; Codex review). Vulkan rejects per-layer inputs without
  GeGLU and a global projection that does not fit into a binding (as F32 from BF16:
  E2B 52.5 MiB, E4B 105 MiB; splitting only when needed).
- *Tests:* `Gemma4PerLayerMatchesCpu` (CUDA and Vulkan) with `ple` (F32, KvF16), `ple32`,
  `ple-k`, `ple-bf16.gguf`, `ple32-q8_0.gguf`, `ple32-q4_0.gguf`, `ple32` as Q8_0 and Q4_0
  on loading: prompt over two chunks against the CPU (F32 within 1e-4, KvF16 within 1.5e-2;
  quantised cosine ≥ 0.94, norm within 2 %, the rows on both sides of the chunk boundary
  individually, and the device not farther from the F32 model than the CPU - measured Q8_0 0.959 against
  0.937, Q4_0 both 0.474: the tiny random model loses a lot at Q4_0, the CPU
  additionally at its Q8 activations). Decode steps across the cache boundary of 320
  rows (growth with copy of the source caches), CUDA as graph against single launches bit-identical
  and after `ClearWeights`, Vulkan with 33 sets per batch; the same 321 tokens as one
  prefill in a context whose cache is already large enough give every decode row within
  2e-3, quantised against the CPU plus the norm per row within 20 % (a single
  decode step against the CPU scatters quantised with the position down to cosine 0.68, with
  half-float cache up to 0.049 relative). Back by 3 tokens far behind the window, a
  branch against the CPU. `bad-plescale.gguf`: 256 valid ids plus id 7 after 5 tokens
  rejected, length 5, the continuation bit-identical to a clean context;
  `ForwardEmbeds` rejected on the device. Kernel tests: `pleinputs` with P = 256 (each thread
  two values), 35 layers and a projection where eps counts; `geglu.comp` with offset
  (values before and after never read, nothing written behind the count).
- *Counterproofs:* Vulkan 13, CUDA 10. Caught: cache of the own layer, KV groups in the
  shared layer, PLE after the scalar, without hidden^-0.5, without 2^-0.5, GeGLU without
  layer offset, the global FFN width, no up-front check of the rows, `ForwardEmbeds`
  allowed, `k_norm` without check, the projection of only one layer, the PLE weights not
  uploaded up front (CUDA: upload in graph capture). The missing barrier after Q shows up on
  NVIDIA Vulkan in 5 of 5 runs, not on Adreno (no race there). Not
  reachable: the reserve for the PLE part at the layer end (`LAYER_ROOM` 32 leaves enough for dense
  layers; needed only with experts and PLE together).
- *Reviews:* Concept Codex (section 5 of concept-8b: barrier, missing K/V weights and
  descriptors, token rows layer by layer from the host, up-front check before `CheckPart`,
  dispatch `(Layers, n)`, all PLE weights before the graph, GeGLU with offset). Code: Codex
  without finding in the computation; implemented the Vulkan cache limit up front, the id check in
  `CheckPerLayerRows`, norm and row checks, kernel test with P = 256, cache growth in the
  test, GeGLU canary. Second round: the corrections confirmed; in addition the
  reference prefill in a context whose cache has grown before (otherwise it copies
  itself), the comparison row by row, norms per decode row and in the branch, the
  format of the device cache. Left open: a kernel test of `qkrope` only with
  Q groups and a pre-filled cache (the counterproof with KV groups in the shared layer shows up
  on both devices).
- *Real model (RTX computer):* gemma-4-E2B-it from the BF16 folder and from the Q4_0 GGUF
  through `llm-quickstart` on CUDA and on Vulkan: "Paris" and Rayleigh scattering, as on the
  CPU. Speed and comparison against transformers in 8c.
- *Open:* 8c (E2B/E4B against transformers on CPU and GPU, tokenizer of E2B, speed,
  pruning of the prefill), 9.
- *Runs:* RTX (i9-14900K, RTX 5090, Windows x64) FPC and Delphi 13 each 0 / 22,578, Delphi 7 0 / 10,167; Mac M5 Pro Vulkan 0 / 2,955, Qwen3 0 / 3,759; Snapdragon X Qwen3 0 / 5,266, Gemma4 0 / 213, GGUF 0 / 277, Vulkan 2 / 3,018 (pre-existing, B25). Counterproofs on Snapdragon (Vulkan) and RTX (CUDA, barrier on NVIDIA Vulkan).

**Gemma 4 E2B/E4B, slice 8a: CPU (2026-12-02).** Reason: inference wrap-up, Point 8
(concept with Fable and Codex review). Sources only looked up: transformers 5.19.0
(`modeling_gemma4.py`), llama.cpp `2a4daf0e` (`src/models/gemma4.cpp`,
`conversion/gemma.py`), the `config.json` and safetensors heads of google/gemma-4-E2B-it @
4adf157 and gemma-4-E4B-it @ 4ecc2ba, the head of ggml-org/gemma-4-E2B-it-GGUF @ 2a8538c.

- *What E2B/E4B newly need:* per-layer embeddings (PLE: per token and layer P = 256 values -
  one row of the table `[vocabulary, layer * P]` times sqrt(P) plus a projection of the
  scaled embedding, normed per layer, the sum times 1/sqrt(2); each layer gates them in
  after its FFN: gelu(gate x) * input, projection, norm, residual - before
  `layer_scalar`), shared KV (the last 20 of 35 and 18 of 42 layers read the cache
  of the last layer of their type before them and have neither K nor V) and for E2B the double
  wide MLP of these layers. The table is huge: E2B 262144 x 8960 (BF16 4.7 GB, in the
  Q4_0 GGUF 1.3 GB).
- *Decoder:* `TDecoderLayerSpec.KvShare` (source + 1, 0 = own cache - a zeroed spec
  stays valid) and `FfnWidth` (0 = `Intermediate`), `TDecoderConfig.PerLayerInput`; new
  extras `dxKvShare`, `dxPerLayerInput`, `dxFfnWidth` (`dxSharedKv` stays K = V), the
  devices reject them until 8b. `CheckConfig` checks the source (earlier, attention, own
  cache, same window, same heads and RoPE, not K = V).
  - A shared layer computes only Q (norm, RoPE), reads keys, values (also the
    half floats) and the base of the source and shifts nothing (`Slide` belongs to the source, which
    ran earlier in the same forward); window, sinks and output are its own. It holds
    no rows (`CachedRows` 0) - E2B saves 20 of 35 caches.
  - PLE layer by layer: on embedding the table rows times sqrt(P) as `[layer, rows, P]`
    and the scaled embedding `fX0`; in layer l the rows l*P.. of the projection as an own
    matrix (contiguous, also Q8_0/Q4_0 in place), times hidden^-0.5, norm over P, plus
    table part, times 2^-0.5 - in the float order of transformers (the scale not folded into
    eps like llama.cpp). So all operands stay contiguous, and the
    pruning of the prefill (8c) is free.
  - The table stays in the mapping, as stored (BF16 or a block type), and is read per token
    row by row - through a byte address, because it has more values than a 32-bit
    index reaches (checked only on the real E2B, no test reaches beyond 2^31). Its block scales
    are checked by the lookup per row (`CheckScaleBlocks`), not by loading: that would read 1.3-2.5 GB from
    disk. Loading checks that a row consists of whole blocks and that the table fits into
    the address space (not on Win32: E2B is 1.3 GB even in Q4_0) - no
    fixture can trigger either, ggml does not write such files.
  - Memory in the prefill: the table rows of all layers per new token (E2B 35 KB, with 8,000
    tokens about 290 MB) next to `fGate`/`fUp` (together about 800 MB) - the pruning in 8c
    hits both.
  - `ForwardEmbeds` rejects PLE models before the cache changes (the table needs the
    ids; transformers searches for them backwards - for vision later ids in addition).
  - Buffers and overflow check by the widest layer (`fMaxFfn`) and `layer * P`; Q8_0/
    Q4_0 on loading also requires P and every width in whole multiples of 32.
- *Loading (folder):* `hidden_size_per_layer_input` (if the key is missing: 256 like
  transformers), `vocab_size_per_layer_input` equal to the vocabulary, `num_kv_shared_layers`
  (source like transformers' `store_full_length_kv`), `use_double_wide_mlp`. The
  published files still carry `k_proj`, `v_proj` and
  `k_norm` for the shared layers (transformers skips them): checked where present, counted, never used; any
  other unknown tensor stays an error.
- *Loading (GGUF):* `embedding_length_per_layer_input`, `attention.shared_kv_layers`,
  `feed_forward_length` as an array; `per_layer_token_embd`, `per_layer_model_proj`,
  `per_layer_proj_norm`, `blk.N.inp_gate`, `proj`, `post_norm`. A GGUF file is accepted only in
  the arrangement of the published E2B/E4B files: source of a shared
  layer "first shared layer minus 2 (sliding) and minus 1 (full)", for E2B/E4B
  the same as transformers; every other arrangement is not decided and is
  rejected, likewise fewer than two layers before the shared ones (addendum 8c: an earlier
  version attributed the rule to another tool, without a run for it).
  The numbers from `config.json` and the metadata are checked as Int64 before they land in
  `PtrInt` (on Win32 a huge value would otherwise wrap around).
- *GGUF reader (pre-existing, Codex review):* it limited the values of a tensor by the
  bytes of the file; a Q4_0 tensor has almost twice as many values as bytes, however - a
  table that makes up almost the whole file was rejected as "exceeds the file" (at
  E2B Q4_0 just not: 2.35 billion values in 2.84 GB). Now the bits of the file limit the
  values, the bytes are checked as before by the comparison with the offset (`q4-values.gguf`).
- *Chat template:* E2B carries a different `chat_template.jinja` than 26B/31B/12B (also in the GGUF):
  without thinking the generation prompt opens only the model turn, without an empty thought channel.
  With the empty channel, E2B wrote its thoughts anyway and closed them with `<channel|>`.
  `TGemma4SmallChatTemplate` recognises this template (`Recognizes`: turn and channel tokens
  present, the last `add_generation_prompt` block does not depend on `not enable_thinking` -
  independent of how the literals are written or split, Codex and
  Fable review), the client chooses
  it through the family; 38 conversations textually equal to transformers (`gemma4-chat/e2b`).
- *Tests:*
  - `Gemma4PerLayerMatchesReference`: three tiny models from transformers
    (`tiny-gemma4/ple` in the shape of E2B: 8 layers `s s F s F | s s F`, P = 8, shared 3,
    double wide, with the surplus K/V tensors; `ple32` in the shape of E4B with P = 32;
    `ple-k`: sources in a different arrangement than the published files, and K = V
    in the source layer). Every state
    (also the per-layer inputs) within 3e-4 - in layer 7 of `ple32` values around 10
    sum to one near 0, measured 2.03e-4, the logits within 1e-4 -, greedy, a case with the
    padding id and the highest id. The cache (53 positions, the window 5 moves) in
    pieces of 1, 3/9/1/20, 5 and 13 bit-identical to the full cache, on the reference and the
    fast backend and in half floats; back to a length within the window and on the full
    cache to 20; beyond the window no longer `Restorable`; `Reuse` of a branch after
    30 tokens bit-identical to a fresh pass. `ForwardEmbeds` rejected, P = 8 as
    Q8_0 rejected.
  - `Gemma4PerLayerGguf`: BF16 gives the logits of the folder (checked within 1e-5, measured without
    deviation), Q8_0 with the projection in BF16 (as ggml-org writes) every matrix of a
    layer as the bytes of Q8_0 on loading and the table rows in the rounding of their
    block. The per-layer inputs of Q8_0 and Q4_0 on loading and of the Q4_0 file (table and
    matrices Q4_0, `token_embd` Q8_0, projection BF16 - the structure of the real E2B file) against
    transformers: cosine 0.99998, 0.9969 and 0.9993 - an address error in a block row
    would leave nothing. Rejected: the deviating source, a surplus `attn_k`; an
    infinite scale in row 7 of the table loads and fails only at token 7, also after
    cached tokens (the cache stays as it was).
  - Devices: CUDA and Vulkan reject `ple` and the Q4_0 file (`Gemma4MatchesCpu`) instead of
    computing wrongly.
  - Adjusted: the old rejections (folder and GGUF) now check broken variants (all
    layers shared, a type without a source, a different table, different heads than the source, PLE
    without table, widths for 3 of 4 layers). `SameWeights` knows shared layers and PLE.
- *Counterproofs:* 22 injected faults, all caught: base of the own layer instead of the
  source, PLE after the scalar, without 2^-0.5, without sqrt(P), table row by row instead of
  layer by layer, always the projection of layer 0, the global FFN width, the wrong
  source, the check of the arrangement off, the surplus tensors not counted, no
  row check, `ForwardEmbeds` allowed, K = V kept in the shared layer, without the PLE
  norm, without the norm after the projection, the wrong RoPE in the shared layer, the
  32 check of P off, the MLP not double wide, the small template with empty channel,
  `Recognizes` without the thought channel (showed up only with a template without a channel),
  `Recognizes` through the literal (shows up with the split literal), the old limit of the
  GGUF reader.
- *Reviews:* Concept Fable and Codex (section "Review result" of the concept: encoding
  source + 1, no `Slide` in the shared layer, PLE layer by layer, block scales per row, P = 32
  for the quantised cases). Code: Fable and Codex without correctness finding; implemented
  were the template recognition, the GGUF reader, Int64 before `PtrInt`, a context buffer instead of
  an allocation per forward, the checks of the table on loading and the test gaps
  (quantised per-layer inputs, Q4_0 file, device rejection, `Restorable`, `Reuse`,
  scale errors after cached tokens).
- *Real model early (RTX computer, CPU):* gemma-4-E2B-it from the BF16 folder (Q8_0 on
  loading) and from the Q4_0 GGUF behind `ILlmClient`: "Why is the sky blue?" and "capital of
  France" answered correctly and briefly - only since the small template without thoughts.
- *Open:* 8b (CUDA, Vulkan), 8c (E2B/E4B against transformers, tokenizer of E2B - different
  merges than 26B, speed, pruning of the prefill), 9 (edge cases of the D6e reviews).
- *Runs:* RTX (i9-14900K, RTX 5090, Windows x64) FPC and Delphi 13 each 0 / 22,138, Delphi 7 0 / 9,944; Mac M5 Pro Qwen3 0 / 3,759, Gemma4 0 / 170, Fast 0 / 2,683, GGUF 0 / 257, Vulkan 0 / 2,734; Snapdragon X Qwen3 0 / 5,266, Fast 0 / 2,685, Qwen35 0 / 1,950, GGUF 0 / 277, Gemma4 0 / 213, LlmNative 0 / 299, Vulkan `Gemma4MatchesCpu` 1 / 144 (pre-existing, B25).

**Long context 2e: GPU decode attention (2026-11-30).** Reason: inference wrap-up, Point 2
(concept with Fable and Codex review, backlog B22 2e). The starting point was the assumption from the
backlog that CUDA leaves half the tile empty with `SPLIT_KEYS` 64 and blocks of 128 threads.

- *Probing (RTX 5090, Qwen3-0.6B Q8_0, F16 KV cache, decode 256 tokens):* `SplitKeys` 128/256
  and `SplitGroups` 1024/4096 changed nothing beyond ±2 % at 8,000 and 32,000 keys - the
  half-tile thesis is refuted (at 8,000, where it would have to apply). F32 KV halves the
  decode rate at 32,000 keys (190 → 106 tokens/s): `attention` is memory-bound,
  but with poor access - thread t reads the whole key row t, neighbouring threads
  2 KB apart. A prototype of `attention` with 2 instead of 8 query slots (43 instead of 107
  registers, 3 instead of 16 KB shared memory, Fable's suggestion) brought nothing (+1 % short, −7 % at
  32,000). A port of `attndec.comp` (one warp per key range, rows read across
  the warp) gained 14 % at 32,000 keys, but lost up to 13 % at 1,000-4,000: fixed
  cost of about 10 µs per layer, largely in the merge over 256 ranges
  (one `expf` per range and output dimension).
- *Change CUDA (`tools/cuda/ops.cu`, `mormot.ai.infer.model.qwen3.cuda`):*
  - New kernels `attndec`/`attndec16`: one warp per block, 2 queries (`DECQ`), 4 keys per
    pass with preloaded loads (`DECU`; 8 was slower), score as
    xor butterfly across the warp (bit-identical in all lanes, hence a warp-uniform branch:
    one `exp` per key as long as the maximum does not grow). Head dimension up to 128.
  - `attnmerge` new: maximum and denominator by block reduction, the weights `exp(m_s − M)`
    once per range in shared memory, in pieces of 1024 ranges.
  - `Partition` returns a `TQwen3CuAttnPlan` (Hb, Rb, Splits, Decode) and knows
    head dimension and window. The same plan sizes `fPart` (in steps of 32 ranges) and
    launches every layer; a check throws if a layer wants more ranges than
    were sized. Ranges at most as many as visible keys (window) and 65,535 (grid z).
  - `attndec` for one row, a GQA group up to 2 and heads up to 128. The ranges have
    32 keys until there are 128 ranges, above that 64 keys. The cap is
    `SplitGroups` (2048 blocks).
  - At group 8 (Qwen3-30B-A3B, gpt-oss) a Q=8 prototype lost 4-10 %; these models keep
    `attention`. New: `UseDecodeAttention` (default on), `SplitGroups`, `DecodeRuns`.
- *Change Vulkan (`tools/vk/attnmerge.comp`, `attndec.comp`, `model.qwen3.vulkan`):*
  the same merge. `attndec.comp -DFAST` (2 queries, 4 keys per pass, one `exp` per
  key) as `SPV_ATTNDEC2(_F16)` only on NVIDIA, there from `DecodeKeys` 4,096 visible
  keys (below that `attention.comp` is up to 9 % faster) with ranges of 32 keys -
  unlike under CUDA, 64 lost at 8,000 keys. Apple keeps the previous build
  (256 workgroups, from 512 keys). `Plan` knows the window; threshold and ranges
  count the visible keys.
- *Result CUDA (RTX 5090, decode 256 tokens, tokens/s, three runs alternating, same
  greedy tokens):*

  | Context | 1,000 | 4,000 | 8,000 | 16,000 | 32,000 |
  |---|---|---|---|---|---|
  | before | 531 | 471 | 377 | 280 | 189 |
  | only new merge | 515 | 482 | 393 | 301 | 199 |
  | 2e | 536 | 487 | 428 | 333 | 240 (+27 %) |

  gpt-oss-20b (group 8, only merge) at 32,000: 117 → 123; Qwen3-30B-A3B Q4_K_M: 81 → 87.5.
- *Result Vulkan (RTX 5090):* at 32,000 keys 161 → 192, at 16,000 +22 % against
  `attention.comp` with the new merge, at 4,000-8,000 +2 to +6 %, below that unchanged.
  M5 Pro (MoltenVK, own build) at 8,000 / 32,000 about 130 / 53 tokens/s.
- *Tests:*
  - CUDA `OpsMatchCpu`: `attndec`/`attndec16` against the CPU - one range, five, 256 over
    301 keys (105 empty), 9 keys in 4 ranges, heads of 32/64/128, GQA 1,
    window (also more ranges than window keys and a row that sees only itself),
    sinks (also huge), scale 0.3.
  - The merge is checked by 2,200 keys in 1,100 ranges (two pieces).
  - `part[]` and the cache rows after the new ones are NaN. The F16 helper can now do window
    and sinks.
  - `TinyQwen3MatchesCpu` decodes 24 steps: kernel changes in the graph with and without merge,
    across the 32 boundary at 320 keys, a step with `SplitGroups` 16. The
    head-256 test checks that `attndec` does not run.
  - New fixture `tiny-qwen3-sliding/g4` (8 heads on 2 KV heads, `make_reference_d4b.py`;
  g16 regenerated bit-identical). The sliding tests check through `DecodeRuns` that group 2 takes the
    new kernel and groups 4 and 16 keep the old one (CUDA and Vulkan on NVIDIA;
    Apple's build holds 8 queries and may take them).
  - Vulkan `Gemma4OpsMatchCpu` checks the FAST build (where present) and the merge in two pieces.
- *Counterproofs:*
  - CUDA, 13 injected faults: xor stage 16 missing, queries not scaled, sums not
    rescaled, m/l swapped, empty range without writing, lanes beyond the head load,
    merge denominator without the last range, sizing smaller than the plan, wrong index in the
    second merge piece, window ignored, sink not in the denominator, group up to 8 enabled,
    blocks of 128 threads.
  - Vulkan, 6 injected faults: no rescaling, `exp` without maximum, without `subgroupAdd`,
    merge piece index, merge denominator, group up to 8.
  - All fail, except blocks of 128: warps 1-3 then own no slot and
    write nothing, the result stays correct. The merge piece index showed up only after
    the two-piece case also had filled ranges in the second piece. Group up to 8 showed up only
    with the g4 fixture.
- *Reviews:*
  - Concept: Codex (start geometry, `part[]` alignment, empty ranges, head 256 for Qwen3.5)
    and Fable (unused query slots in `attention`, risk of large GQA groups, one `exp` per
    key, unroll).
  - Code: Fable without correctness finding. Implemented were test gaps (kernel change with
    the same topology, 32 boundary, `SplitGroups` cap, head 256), `fPart` in steps and
    the Vulkan threshold over visible keys; on NVIDIA only the FAST build is created now.
  - Codex: grid z cap 65,535, visible keys also for `WSplits`, the
    subgroup check in the test as in production.
- *Side finding (pre-existing, not 2e):* On the Adreno X1-85,
  `TTestInferVulkan.Qwen25GgufMatchesCpu` (argmax 12 of 16) and `Gemma4MatchesCpu`
  (F32 KvF16 prompt, relative error 0.024) fail - identical with HEAD before 2e. Backlog B25.
- *Runs:* RTX (i9-14900K, RTX 5090, Windows x64) FPC and Delphi 13 each 0 / 21,495, Delphi 7 0 / 9,303; after the second Codex round CUDA and Vulkan suites again: FPC and Delphi 13 0 / 2,660 and 0 / 2,977, Delphi 7 0 / 60 and 0 / 2,749; Mac M5 Pro Vulkan 0 / 2,732; Snapdragon X Fast 0 / 2,685, Vulkan 2 / 2,768 (pre-existing, B25).

**Long context 2c: KV cache in half floats on the CPU (2026-11-30).** Reason: inference
wrap-up, Point 2 (concept with Fable and Codex review, backlog B22 2c). Decode at long
context was bandwidth-bound: at 8,000 tokens Qwen3-0.6B reads about 1.8 GB of K and V per token.

- *Switch:* `TDecoderModel.KvF16` (default off), `TDecoderContext.KvF16` says what the context
  holds (the field moved from the CUDA and Vulkan contexts into the base class; their
  `KvF16` on the device, default on, stays separate from it). An empty context takes over the
  setting at the next `Forward`, one with tokens keeps its format (`Reset` to
  switch). Only where the backend announces it: `Supports(ioCausalAttention, idtF16)` is
  `not Exact` in the fast backend, false in the reference - `Exact` keeps F32, as laid down
  in the backlog. `CausalAttentionF16` exists in both anyway (a cache that was written in half floats before
  `Exact` was switched on computes in the double path through
  `INFER_HALF`, bit-identical to the reference).
- *Computation:* no new compute kernel. The paths widen half floats and call the
  existing F32 kernels - widening is exact, so `CausalAttentionF16` gives the bits of
  `CausalAttention` over the singles that the half floats stand for, on every path. Prefill:
  the keys of a tile once per tile, the values once per tile index across the
  span of rows (at most 128 + 15 keys), into the scratch per worker. Decode, row path
  and "pool busy": in pieces of 16 KB on the stack (L1), in decode once for the
  query heads of a KV head, in the row path per head - no shared buffer, even the second caller with a busy pool needs none.
  Dots are independent per key, axpy runs in key order into the same partial sum:
  the piecewise processing does not change a bit. A head above 4,096 takes a row from the heap.
- *Kernel (`mormot.ai.infer.kernels`):* `InferHalfRowsToF32` (NEON `fcvtl`/`fcvtl2`, AVX2
  `vcvtph2ps` as bytes) and `InferF32ToHalfRow` (first the range check on the bits,
  |x| < 65520, then NEON `fcvtn` or AVX2 `vcvtps2ph` with immediate 0 - to the nearest even
  value like `InferSingleToHalf`). A block outside the range aborts before the conversion,
  on both architectures: Delphi does not mask the overflow in MXCSR, FPC sets on aarch64
  traps in FPCR - the first version converted on NEON anyway and crashed on the M5 Pro at the
  signalling NaN of the test (Fable had suspected it).
- *Appending:* `InferF32ToHalfRow` instead of `MoveFast`. A key or value without a finite
  half float (NaN, infinite, 65520 and more) aborts `Forward` with `EInferError` (layer,
  position, bits) instead of computing with infinity - the cache holds only finite half floats,
  so the widening needs no NaN case. As with every exception in the layers,
  `Length` afterwards stands at the start of the part that failed (see `Forward`: with restore points
  a call computes in parts); a sliding window may have moved on, also in the
  failing layer (`Slide` runs before the narrowing) - `Restorable` says so.
- *Measured (`llm-bench`, `LAI_KV_F16=1`, Qwen3-0.6B Q8_0 CPU, twice alternating, F32 → F16):*
  i9-14900K decode 61.6 → 68.0 / 25.0 → 35.0 / 7.9 → 13.1 tokens/s at 1,000 / 8,000 /
  32,000 tokens of context, prefill 1.24 → 1.22 / 20.0 → 18.8 / 278 → 228 s, KV memory after
  a prefill of 32,000 tokens (`Grow` allocates 40,000 rows) 8,750 → 4,375 MiB. M5 Pro decode 110 → 121 / 48 → 58 / 8.5-15.9 → 20.4
  tokens/s, prefill 32,000 tokens 390 → 272 s. The default stays off (switching only with a
  decision).
- *Accuracy:* CPU F16 against CPU F32, last logits, cosine 0.9993 to 0.9998 on six
  prompts; `chat_tool` (193 tokens) 0.9990 on the i9, 0.984 on ARM. A probe with CUDA on
  the same prompt: CUDA F16 against CUDA F32 0.999997 - F16 itself costs almost nothing, the CPU
  amplifies every disturbance through the Q8_0 activations (an int8 rounding that flips in the
  next layer, as described for `Qwen3Q8AgainstReference`). On the i9 `chat_tool`
  with F16 is even closer to the reference (0.993 instead of 0.989). `Qwen3Q8KvF16` holds the limits of
  Q8_0 except for `chat_tool` (cosine 0.95, maximum error 4.5; ARM measured 0.964 / 3.81).
- *Tests:* `HalfConversions` (all 63,488 finite half floats widened; rows of any
  width with padding and guard; narrowing equal to `InferSingleToHalf` for every half float, the
  midpoints between neighbours and one ulp beside them; the first value outside is found
  everywhere), `CausalAttentionF16MatchesF32` (22 cases: decode, prefill, rows, Exact, reference,
  a backend without a pool; heads 8 to 4112; the same path choice as F32; the unseen rows
  of a window hold a signalling NaN and are never widened), a second
  caller with `CausalAttentionF16` with a busy pool, `KvF16Cache` (token by token = whole
  pass bit-identical, format adoption and retention, no F16 on the reference, a value above the
  range is rejected and the next `Forward` works), `SlidingWindowCache` additionally with
  fast backend and `KvF16` (all comparisons bit-identical), `Qwen3Q8KvF16`.
- *Counterproof (Snapdragon X):* `fcvtl2` replaced by `fcvtl` (63 / 1,639), value span in the
  prefill one row too short (16 / 201), `Slide` shifts one row too early (132 / 745),
  narrowing flips a bit (6 / 1,438); real 0.
- *Review:* Concept by Fable and Codex (implemented: stack pieces instead of a scratch contract outside
  the prefill, rejection on appending instead of infinity, vector kernel for the narrowing,
  `Exact` stays F32, the timing wrappers of the demos, tests for the second caller and the
  format changes). Code: Fable (only minor points, among them the NEON trap), Codex (implemented:
  negative lengths, bits instead of single in the error message, abort before `fcvtn`, stack buffer only
  on the F16 path, heads above 4,096, `CachedRows` as the minimum of both lengths, test limit only for
  `chat_tool`; documented instead of changed: an aborted `Forward` can have moved on windows of earlier
  layers - this applies to every exception in the layers).
- *In passing:* `embed-bench` no longer built (the `Rope` signature with `aRotDim` was missing).
- *Runs:* RTX (i9-14900K, Windows x64) FPC and Delphi 13 each 1 / 20,992, Delphi 7 1 / 9,163 (each the BPE check "vocab.json and merges.txt": the two files were missing in the test data of the RTX; copied afterwards, BPE suite with all three compilers 0 / 281); Mac M5 Pro Fast 0 / 2,683, Qwen3 (KvF16 tests) 0 / 794; Snapdragon X Fast 0 / 2,685, GGUF 0 / 277, Qwen3 0 / 4,642, Qwen35 0 / 1,950, LlmNative 0 / 299.

**Long context 2f: kernel for four queries in the CPU prefill attention (2026-11-23).**
Reason: inference wrap-up, Point 2 (concept with Fable review, backlog B22 2f). After 2d and 2b
the tiles hung on the row kernels: `InferDotsF32` loaded the key row anew for every query,
`InferAxpyRowsF32` loaded and stored the output for every key.

- *Change (`mormot.ai.infer.kernels`):* `InferDotsF32x4` and `InferAxpyRowsF32x4` (NEON as
  `.long`, AVX2) for exactly four queries through a pointer table `TInferRowsF32x4` (source and
  target per query, arbitrary strides). Per query the same accumulators, lanes, FMA operands and
  reductions as the single kernel - the same bits; every key or value chunk is
  loaded once for the four, the output of the value sum stays across the whole tile in
  registers (per lane the same FMAs in key order). The single kernels stay
  unchanged and are the oracle (a rebuild to "chunks outside" would, according to Fable, have tied them to the
  FMA latency).
- *Use (`PrefillItem`):* scores per tile in groups of four queries with the same
  key section (also rows with a window, per query the own score offset), values in
  groups with the same tile start: four at once over the smallest key count, the rest
  of each query as continuation in its own partial buffer (key order stays). Smaller
  groups take the single kernels. The grouping depends only on the shape. Limit: for
  rows with a window the tile of each row starts elsewhere, the values run singly there
  (the canonical sum from the first key of the row requires it) - Gemma's
  window layers gain only at the scores.
- *Kernel alone (one thread, d = 128, 128 keys, rows 4 KB apart):* scores i9
  64 → 109, M5 Pro 26-44 → 70, Snapdragon X 19 → 33 GFLOP/s; values 57 → 138, 33 → 105,
  15 → 67 GFLOP/s - without the repacking of the value tile that Fable named as an option.
- *End to end (`llm-bench`, Qwen3-0.6B Q8_0 CPU, twice alternating, old → new):* i9-14900K
  prefill 1.34 → 1.24 / 8.26 → 6.80 / 25.4 → 20.0 s at 1,000 / 4,000 / 8,000 tokens; M5 Pro
  1.06 → 0.86 / 35.0 → 22.2 s at 1,000 / 8,000. Decode unchanged (the decode path does not use the
  kernels; only after a measurement).
- *Tests:* `RowsF32x4MatchSingle` - both kernels against four single calls bit for bit, head 16
  to 512, 0 to 300 keys, rows with and without padding (4 KB), queries and outputs at
  irregular places, outputs with start values (continuation), guards behind; the x4 kernels
  are present exactly when the single kernels are. `PrefillAttentionMatchesRows` with two
  new cases (window starts in the middle of the block; 16 heads over 2 KV heads with sinks) - tile path
  against rows still bit-identical.
- *Counterproof (Snapdragon X):* score target of all queries with the offset of the first (4 / 1,021),
  only the first partial buffer zeroed (13), continuation beyond the smallest key count
  left out (13); real 0.
- *Review:* Fable on the concept (implemented: pointer table instead of a stride, no rebuild of the
  single axpy, kernel measurement first, buffer + 3 d, test case with window in the block) and on the code
  (without errors; implemented: comment, dispatch check in the test; documented: window limit).
- *Runs:* RTX (i9-14900K, Windows x64) FPC 0/19,005, Delphi 13 0/19,005, Delphi 7 0/7,260; Mac M5 Pro Fast 0/1,019; Snapdragon X Fast 0/1,023, Qwen3 0/4,296, GGUF 0/277, Qwen35 0/1,950, LlmNative 0/299.

**Long context 2b with B21: vectorised exp in the fast backend (2026-11-23).** Reason:
wrap-up of inference, point 2 (concept with two Codex rounds, backlog B22 2b and B21). Pulled
ahead of 2f because a probe showed where the time of the tile path from 2d goes.

- *Probe (not checked in, CPU time per phase of `PrefillItem` across all workers, Qwen3-0.6B
  Q8_0, 8,000 tokens):* i9-14900K dot products 142 s (17 %), softmax 541 s (65 %), values
  145 s (18 %); M5 Pro 159 s (39 %), 54 s (13 %), 194 s (48 %). On x86, `System.Exp` in
  double cost about 40 ns per value (14 billion calls at 8,000 tokens); on the M5 Pro, exp is
  cheap and the row kernels dominate (task for 2f).
- *Change (`mormot.ai.infer.kernels`):* `InferExpSumF32` (y = exp(x - m) in float lanes,
  sum in double) and `InferSwiGluF32` (SiLU times up, including the clamped form of gpt-oss),
  NEON (encoded as `.long`) and AVX2. Ported from `ggml_v_expf` / `ggml_v_silu`
  (llama.cpp `f5e6915c28f1`, MIT; ggml names the Arm Optimized Routines as its origin):
  constants and FMA structure 1:1. Changed: inputs x ≤ 0 or NaN; below -87 exactly 0 (the
  true value is below 1.7e-38), so n stays in -126 .. 0, k = 2^n is always normal and the
  ggml special branch for |n| > 126 is dropped, which computed Inf - Inf in the discarded lane part.
  Lanes only through quiet comparisons (AVX2 `vcmpps` with GE_OQ / UNORD_Q / GT_OQ / LT_OQ, NEON
  `cmhs` on the bits and `fcmeq`) and AND/ANDNOT/OR - `MINPS`/`MAXPS` signal Invalid
  even for a quiet NaN, and the MXCSR of FPC and Delphi does not mask Invalid. The
  sigmoid from e = exp(-|x|) as 1 / (1 + e) or e / (1 + e), without overflow for every finite
  gate. The remainder of a row runs through the same kernel on a padded buffer
  (padding = one real value, nothing written past the end). Assumptions documented:
  round to nearest, on aarch64 FPCR.AH = 0.
- *Use (`mormot.ai.infer.backend.cpu`, Fast only, `Exact` stays bit-identical):*
  `CausalSoftmaxF32` - shared by `CausalRows`, decode (2a) and prefill (2d), the three paths
  stay bit-identical to each other - now takes the maximum over the stored
  single scores and the sink (before, it could keep the unrounded double s[0] · scale),
  the sink part stays `Exp` in double from the same maximum. `TInferCpuFastBackend.SwiGlu`
  computes with `InferSwiGluF32`, also for small lengths and, when the pool is busy, with the
  caller's own arguments (the bits never depend on the pool). Not touched: `SoftmaxMasked`
  (encoder attention, logits) and GELU-tanh - only after measurement.
- *End to end (`llm-bench`, Qwen3-0.6B Q8_0 CPU, twice in alternation, old → new):* i9-14900K
  prefill 254 → 231 ms / 1.67 → 1.32 / 13.5 → 8.2 / 45.6 → 25.3 s at 200 / 1,000 / 4,000 /
  8,000 tokens, decode at 8,000 tokens of context 21.0 → 25.1 tokens/s (4,000: 33.1 → 38.2);
  M5 Pro prefill 1.05 → 0.99 / 36.8 → 36.2 s at 1,000 / 8,000, decode 46.3 → 47.7 (as the
  probe suggested: there, 2f is the lever).
- *Tests:* `VecExpKernels` - 200,001 values over [-87, 0] against `System.Exp` (at most 2 ulp
  on NEON and AVX2), sum, x - maximum, edges in one vector with ordinary lanes (0,
  -0, -86.9, -87, -87.01, -88, -89, -103.97, -104, -1e30, -Inf, NaN), every remainder length 0 to 17
  in place and separate with guard values behind them (Exp and both SwiGLU forms), SwiGLU over
  [-80, 80] against the double definition (relative 1e-6), gate -86 with up 3e38, NaN in gate or
  up, +Inf, ±0, the clamps; Fast `SwiGlu` = `InferSwiGluF32` bit for bit (through the pool and
  on the caller); the softmax with score and sink both 2^30 after rounding (weight exactly
  1/2). `DecoderNormAndSwiGlu`: `Exact` = reference bit-identical as before, Fast within the tolerance
  of the definition. The path tests (decode = chunk, prefill = rows) unchanged and bit-identical.
- *Finding in the final run:* Qwen3-30B-A3B GPU against CPU (CUDA and Vulkan) at first 15 of 16
  argmax equal. Ablation: softmax alone and SwiGLU alone each 16 / 16 at cosine 0.9995, both
  together 15 / 16. A probe showed a tie on the CPU at step 1 (19.0370 against 19.0325, the GPU 18.87 against 19.10); because the CPU token feeds both, a
  different text follows (including the lower cosine 0.9984 at step 5). The test required 16 / 16
  and had not hit a tie so far; now a deviation counts as a
  tie only if the GPU token on the CPU is less than 0.1 behind its best and on the
  GPU less than 0.5 ahead (the CPU-versus-GPU noise is about 0.2), at most two; every other
  deviation stays a failure (Codex review: the GPU bound added).
- *Counterproof (Snapdragon X):* one polynomial coefficient wrong (48 / 875, sweep 1,415 ulp, all
  attention and SwiGLU tolerances), remainder copied back one value too long (guard and
  path tests), flush mask in the NEON kernel replaced by `nop` (7 / 875, exactly the
  flush checks); real 0.
- *Review:* Codex on the concept in two rounds (implemented: one shared rounded maximum
  for scores and sink, no overflow in the sigmoid, quiet comparison instead of min/max, flush instead of
  special branch, busy path with local arguments) and on the code (implemented: negative length,
  padding with a real value, assumptions documented, tighter tolerance, remainder guard for
  SwiGLU, test for the Fast dispatch also on the caller); deliberately not changed, documented:
  flush below -87 (absolute error below 1.7e-38 times the weighted value), rounding mode,
  FPCR.AH. Claude finders without findings (all `.long` decoded, constants recomputed).
- *Runs:* RTX (i9-14900K, Windows x64) FPC and Delphi 13 each 2 / 18,897 (the two MoE checks above), after the test change CUDA 0 / 2,297 and Vulkan 0 / 2,858 with both compilers; Delphi 7 0 / 7,258; Mac M5 Pro Fast 0 / 913; Snapdragon X Fast 0 / 915, Qwen3 0 / 4,296, GGUF 0 / 277, Qwen35 0 / 1,950, LlmNative 0 / 299.

**Long context 2d: CPU prefill attention in tiles (2026-11-23).** Reason: wrap-up of
inference, point 2 (concept with Codex review, backlog B22).

- *Finding before (RTX computer, Qwen3-0.6B Q8_0, `llm-bench`):* CPU prefill of 8,000 tokens
  82 s, attention 90 %. The path computed 8 rows of one Q head per task with `CausalRows`,
  row by row: each row read K and V of all its keys (at 8,000 keys 8 MB per
  KV head, nothing stayed in L2), the two Q heads of a GQA group in separate tasks.
- *Change (`mormot.ai.infer.backend.cpu`):* a tile path in
  `TInferCpuFastBackend.CausalAttention` from 16 rows and 256 keys of the last row on.
  One task is a block of 16 rows times the Q heads of one KV head (at most 32
  queries, with more heads per group split into subgroups): the keys of the block in tiles of
  128, each tile once from memory for all queries (`InferDotsF32` per row on its
  slice), `CausalSoftmaxF32` per row and head, the values in the tiles of each row from
  its first key on, each partial sum from 0 on, added in order - the same bits as
  `CausalRows`. Bounds per row through counts, no pointer into an empty range. Blocks
  counted from the last row on (the tasks with the most keys first, the short
  block of the first rows last). Buffer per worker index (`RunWorkers`), grown without
  copying; a single item is computed by the calling thread with one buffer.
  `TiledAttention` (default on) switches the path off for tests and A/B, `PrefillRuns` counts
  it; `llm-bench` with `LAI_ATTN_ROWS=1` measures the old path.
- *End to end (`llm-bench`, prefill, twice in alternation, rows → tiles):* i9-14900K
  1.75 → 1.68 / 16.8 → 13.5 / 82.0 → 45.7 s at 1,000 / 4,000 / 8,000 tokens (attention at
  8,000 73.6 → 37.3 s); M5 Pro 1.17 → 1.11 / 18.0 → 11.5 / 85.7 → 42.6 s. The goal of the concept
  (a few seconds of attention) was not reached: the path is now compute-bound. At 8,000
  tokens it is about 7.3 TFLOP over 28 layers for scores and values; 36 s of attention on the
  M5 Pro is about 200 GFLOP/s. The row kernels reload the key row into the
  registers for each query; on the i9, about 14 billion `Exp` of the softmax come on top. Follow-up slices in the
  backlog: multi-query kernel (2f) and 2b.
- *Tests:* `PrefillAttentionMatchesRows` compares the tile path bit for bit with the rows
  (`TiledAttention` off) in 15 cases: blocks with a remainder (17 rows), first rows below one
  tile, subgroups of 2 and 1 heads, GQA 1 to 16, head dimension 32 to 512, window 300
  and 257 with NaN before it, sinks, a block of exactly 16 rows, a single item; the bounds
  exactly (15 rows, 255 / 256 keys, window 255 over 1,000 keys). `PrefillRuns`
  proves which path ran. `DecodeAttentionMatchesChunk` now computes its chunk oracle with
  the tile path switched off, so that the two new paths do not check each other.
- *Counterproof:* values summed directly into the output instead of via partial sums (10 / 36 - all
  tile cases), threshold `> 256` instead of `>= 256` (1 / 798); real 0.
- *Review:* Codex on the concept (implemented: no pointer for empty ranges, blocks from behind,
  odd GQA, oracle of the decode test independent, estimate over all layers) and on the
  code (implemented: buffer for only one thread with one item, threshold tests); Claude finders
  without findings except a comment.
- *Runs:* RTX (i9-14900K, Windows x64) FPC 0/18,780, Delphi 13 0/18,780, Delphi 7 0/7,244; Mac M5 Pro Fast 0/796; Snapdragon X Fast 0/798, Qwen3 0/4,296, GGUF 0/277, Qwen35 0/1,950, LlmNative 0/299.

**Long context 2a: CPU decode attention in tiles (2026-11-19).** Reason: wrap-up of
inference, point 2 (concept with review by Codex and Fable, order in the backlog under B22).

- *Finding before (RTX computer, Qwen3-0.6B Q8_0, `llm-bench`):* CPU decode 44 / 20 / 14
  tokens/s at 1,000 / 4,000 / 8,000 tokens of context, attention 48 / 74 / 82 % of the time
  (GPUs, by contrast, at about 60 % of the bandwidth: CUDA 516 → 188 tokens/s from 1,000 to 32,000).
  With 4 / 8 / 16 / 24 / 32 threads at 8,000: 8.4 / 14.2 / 14.9 / 14.7 / 14.7 - from 8 threads on,
  memory is the limit. `CausalRows` read K and V per Q head (GQA: twice), in tasks per
  head, and a key row of one KV head lies 4,096 bytes from the next (one page
  per key, the prefetcher does not follow).
- *First attempt, discarded:* passes per KV head (scores for all Q heads of the group, the
  values in pieces of the head dimension), bit-identical to the old path: +16 % at 1,000 and 4,000,
  nothing at 8,000. A probe (28 layers, shape of Qwen3-0.6B, without model) showed the
  value pass at 14 GB/s: 128 bytes per key and page.
- *Change:* a new canonical float arithmetic and a decode path
  (`mormot.ai.infer.backend.cpu`):
  - `CausalRows` (Fast path) sums the weighted values per tile of `CAUSAL_TILE` (128)
    keys from the first key of the row on, starting at 0, and adds the partial sums in
    order (`AddPart`); the softmax lives in `CausalSoftmaxF32`. `Exact` and reference
    stay unchanged.
  - `TInferCpuFastBackend.CausalAttention` takes four parallel passes for up to 4 rows from 256 keys of the last
    row on: scores per tile over all KV heads (whole cache lines
    in a row), softmax per row and head, partial sums per tile over all KV heads, sum per
    row and head in tile order - the same bits as the same rows in a chunk.
    Buffers `fDecScores`/`fDecParts` grow without copying, with reserve; `DecodeRuns` counts the
    path.
- *Probe (ms per token for the attention, old → new):* M5 Pro 4.2 → 3.2 / 18.2 → 8.7 /
  38.2 → 15.3 / 77.4 → 28.3 at 1,000 / 4,000 / 8,000 / 16,000 keys (up to 130 instead of 48
  GB/s); i9 5.9 → 5.0 / 23.3 → 18.5 / 78.3 → 69.2 / 136 → 115. On the i9 the softmax costs
  18 ms at 8,000 (M5 Pro 1.5): `System.Exp` on Windows x64 33-80 ns per value - 2b.
- *End to end (`llm-bench` Qwen3-0.6B Q8_0, decode 64 tokens, twice in alternation):* M5 Pro
  100 → 109 / 41 → 66 / 23 → 44 tokens/s at 1,000 / 4,000 / 8,000; i9-14900K 70 → 75 (200),
  45 → 56 / 21 → 33 / 14.7 → 20.9. On the RTX computer `CompatTelRunner` (system,
  up to 37 % CPU) was running at the time, so the values scatter more there.
- *Tests:* `DecodeAttentionMatchesChunk` compares 1-4 rows alone (decode path, with a
  check via `DecodeRuns`) bit for bit with the same rows in a chunk of 5 (old
  path): GQA 1 to 16, head dimension 32 to 512, windows with NaN before them, rows with and without
  window and with different tile counts in the same call, sinks. The Q4_K case `chat_tool`
  of `Qwen3GgufMatchesCpu` (0.6B, 193 tokens) fell with the new rounding order on NEON
  from 0.867 to 0.799 cosine against BF16 (Q8_0 of the same case 0.997 → 0.998): bound for `chat_tool` 0.75 (catches only gross errors), the shorter prompts stay at 0.8.
- *Counterproof:* softmax left out, tile start shifted by one, values of only the first
  head of a group (35 / 35 / 31 of 695), decode path never taken (40 / 743),
  sum over the tile count of the last row (3 / 743); real 0.
- *Review:* Claude finders and Codex without arithmetic errors; implemented: a check that the decode path runs (and does not run for the chunk),
  two test cases (tile count and window different per row), buffers without copying,
  comments.
- *Runs:* RTX (i9-14900K, Windows x64) FPC 0/18,714, Delphi 13 0/18,714, Delphi 7 0/7,244 (the BPE suite repeated on the RTX with FPC and Delphi 13 after adding the missing model files `merges.txt`/`vocab.json`, each 0/281); Mac M5 Pro 0/9,513 and LLM 0/740; Snapdragon X Fast 0/753, Qwen3 0/4,296, GGUF 0/277, Qwen35 0/1,950, LlmNative 0/299.

**B16 Q5_0/Q5_1 unpacked with NEON and AVX2 (2026-11-17).** Reason: wrap-up of inference,
point 7c; adopted only with a measurement.

- *Finding before:* `LinearTileWork` unpacks Q4_0, Q5_0, Q5_1 and MXFP4 per tile (16
  weight rows) and call to Q8_0. In prefill this hardly matters (one tile for all
  token rows); in decode every token unpacks the whole model. Q4_0 and MXFP4 already had
  kernels (NEON; MXFP4 also AVX2), Q5_0 and Q5_1 only the Pascal form with 64-bit words and
  a table for the fifth bits. Snapdragon X: CPU decode Qwen3-0.6B Q5_1 52-63 against
  Q8_0 65-68 tokens/s, although Q5_1 reads a third fewer bytes; Qwen3.5 Q4_0 (NEON)
  by contrast faster than Q8_0.
- *Change:* `InferQ5Unpack`, `InferQ51Unpack` (`mormot.ai.infer.kernels`, type
  `TInferQ4Unpack`), in `LinearTileWork` instead of `InferQ5ToQ8`/`InferQ51ToQ8` when set.
  aarch64 (`Q5UnpackNeon`, `Q51UnpackNeon`, opcodes from GNU as 2.42): the four qh bytes by
  `tbl` onto the 32 lanes (byte j shr 3 to lane j), `cmtst` against the bits 1 .. 128, masked to 16,
  ORed to the nibbles, for Q5_0 minus 16. x86_64 (`Q5UnpackAvx2`,
  `Q51UnpackAvx2`, FPC and Delphi): the same with `vpbroadcastd`/`vpshufb`/`vpcmpeqb`, nibbles
  as one 32-byte row (`vinserti128`), volatile registers only, `vzeroupper`. Q5_1 leaves m
  out (the m part comes from the source blocks as before).
- *Measurement (CPU decode, `llm-bench` 16/128, old = HEAD against new, alternating):* M5 Pro
  (four times): Qwen2.5-0.5B Q4_K_M (Q5_0 matrices) 132-141 → 166-174 tokens/s, Qwen3-0.6B Q5_1
  105-115 → 131-138; Q8_0 as control unchanged, prefill unchanged. i9-14900K (three times,
  Pascal against AVX2): Qwen2.5 103-104 → 113-114, Qwen3 Q5_1 84-87 → 88-89.
- *Side finding:* Q5_1 prefill on the CPU half as fast as Q8_0 - `AddMins` scalar in
  double; as a point under B16 in the backlog.
- *Tests:* `LinearQ5MatchesReference` and `LinearQ51MatchesReference` compare the kernel
  byte for byte with the Pascal form (every nibble, qh 0, all bits, patterns); the Exact comparisons
  with the reference run through the kernel.
- *Counterproof:* NEON (Q5_0 upper fifth bits from the lower qh bytes, Q5_1 m not
  skipped) and AVX2 (Q5_0 without offset, Q5_1 qh read from m): 26 / 663 and
  26 / 652 respectively, in both tests each; real 0.
- *Runs:* RTX 5090 FPC 0 / 18,645, Delphi 13 0 / 18,645, Delphi 7 0 / 7,244; Mac M5 Pro (MoltenVK) 0 / 9,433 and LLM 0 / 740; Snapdragon X (FPC 3.3.1 aarch64) Fast suite 0 / 663, GGUF 0 / 277, `Qwen3GgufQ51` 0 / 25.

**B16/B2 `matvec8` for Q4_0, Q5_0 and Q5_1 done (2026-11-17).** Reason: wrap-up of
inference, point 7b; adopted only with a gain of at least 1 % per type and backend.

- *Change:* `matvec8` (one row when decoding) in CUDA (`linear.cu`: `matvec8q40`,
  `q50`, `q51`, each with `f2`) and Vulkan (`matvec8.comp`, `-DDTYPE=5/7/8`, each with `_F2`, `_SG`).
  One unit is a block of 32 values: word k of the quants carries the values 4k..4k+3 in the lower nibble,
  16+4k.. in the upper - exactly the activations `xv[k]` and `xv[k + 4]` of the
  existing reading (8 vec4 in a row). Q4_0 and Q5_0 start on an even byte:
  the words from byte a + 2 as for Q8_0 (the Adreno formula for the carry), for Q5_0 first
  qh, then the quants; `spread4` distributes the fifth bits onto bit 4 of the four bytes. On
  Vulkan `spread4` takes the qh byte first (like `linear8.comp`: the Adreno driver computed
  wrong bits from the whole shifted qh word). Q5_1 (24 bytes) always lies
  4-aligned (CUDA checks the address, Vulkan binds from an aligned offset):
  d and m one word, then qh and the quants; value d · Σq·x + m · Σx. Q4_0 and Q5_0 compute
  (q − offset) · x per byte. `MATVEC_TYPES` in both backends, the fields
  `[1..2, 2..8]` (6, MXFP4, stays empty). `linear-bench` takes `LAI_MATVEC=0/1`.
- *Measurement (RTX 5090, `linear-bench`, 20 rounds, each three times in alternation; all matrices of one
  decode step once):* Gemma 4 12B Q4_0 CUDA 9.91 → 6.12 ms, Vulkan 7.36 → 6.58 ms (with
  pairs; without pairs 7.78 ms - slower than `linear8`, the pairs stay); Qwen3-0.6B Q5_1
  CUDA 1.07 → 0.69 ms, Vulkan 1.09 → 1.03 ms; Q5_0 of Qwen2.5-0.5B (4864 × 896) CUDA 6.72 →
  4.01 µs, Vulkan 6.25 → 6.14 µs (the smaller Q5_0 matrices on Vulkan are below the
  timestamp resolution of 4.1 µs). Decode (`llm-bench` 200/256, after a warm-up run, twice in
  alternation, HEAD against new): Qwen3-0.6B Q5_1 CUDA 419 → 556 tokens/s, Vulkan 434 → 469;
  Qwen2.5-0.5B Q4_K_M (Q5_0 matrices) CUDA 528 → 644, Vulkan 514 → 546. M2 Pro (MoltenVK,
  four times in alternation): Qwen3-0.6B Q5_1 57.0 → 95.5, Qwen3.5-0.8B Q4_0 61.7 → 98.4. `llm-bench`
  does not load Gemma (its tokenizer is not a byte-level BPE); the logits of
  `Gemma4OnDevice` are unchanged (prefill via `gemm8`). Adreno still does not take `matvec8`
  on its own.
- *Tests:* `LinearMatchesReference` (CUDA and Vulkan) already had Q4_0, Q5_0 and Q5_1 in all
  shapes, including five one-row shapes; with `UseMatvec` they now run through `matvec8` with
  one and two features (rows with an odd block count only 2-aligned: (1, 32, 3)).
- *Counterproof:* (M1) the upper fifth bits from the lower qh half, (M2) Q4_0 without
  offset 8 and Q5_1 without m - each in CUDA and Vulkan: CUDA 20 / 1,004, Vulkan 40 / 1,718; real 0.
- *Review:* Codex and Claude finders without functional findings (two outdated doc places and
  one comment corrected).
- *Runs:* RTX 5090 FPC 0 / 18,643, Delphi 13 0 / 18,643, Delphi 7 0 / 7,244; Mac M2 (MoltenVK) 0 / 9,427 and LLM 0 / 740; Adreno X1-85 (FPC 3.3.1 aarch64) Vulkan linear 0 / 1,718 with `matvec8`.

**B16 Q5_1 done (2026-11-17).** Reason: wrap-up of inference, point 7a. llama.cpp writes Q5_1
roughly as a substitute in Q5_K_M files; official Q5_1 files hardly exist.

- *Block:* 24 bytes - d, m (each FP16), qh[4], qs[16]; value d · q + m, q (0..31) packed like
  Q5_0. `idtQ5_1` (GGUF type 7, GPU `dtype 8`), `INFER_DTYPE_SIZE/BLOCK/NAME`,
  `INFER_BLOCK_DTYPES`; `InferRowToF32` computes d · q + m (d · q exact, the sum rounded once -
  exact in double, both halves between 2⁻²⁴ and 2¹⁶ -, so the same bits on every
  compiler, also Delphi 7 with x87). `CheckScales` also checks m for NaN and
  infinity.
- *CPU:* cannot be unpacked losslessly to Q8_0. `InferQ51ToQ8` unpacks d and q (0..31) as
  Q8_0; the existing Q8_0 kernels compute the d part, then per block
  m · dx · Σqx is added (dx · Σqx exact in double, once per activation block). The reference
  first computes the d part over all blocks, then the m part in block order; Exact does
  the same after its kernel and is thus bit-identical. ggml computes with Q8_1 activations,
  whose sum s is rounded as FP16: against ggml a tolerance (measured at most 1.4e-3
  at values up to 30, relative 8e-5).
- *GPU:* `dtype 8` in CUDA `linear`, `linear8`, `linear8ids`, `gemm8` and Vulkan `linear`,
  `linear8` (also `-DIDS`), `gemm8` - the qh byte singly as for Q5_0 (Adreno). `matvec8`
  initially stayed with Q8_0/Q4_K/Q6_K (since 7b also Q5_1, see there).
- *Model:* No official file, hence `tools/infer-ref/quantize_q5_1.py`: every Q8_0 matrix
  of Qwen's `qwen3-0.6b-q8_0.gguf` requantized to Q5_1 from the BF16 weights of `model.safetensors`
  (gguf-py, the numpy form of `quantize_row_q5_1_ref`, like `llama-quantize --pure`),
  norms, metadata and tokenizer unchanged, `general.file_type` 9. Every source matrix was checked beforehand
  against its Q8_0 form (bound cosine 0.99, measured 0.9998 in the worst case) - a
  wrongly assigned matrix would be near 0. SHA-256: `model.safetensors`
  `f47f7117…`, `qwen3-0.6b-q8_0.gguf` `9465e63a…`, result `qwen3-0.6b-q5_1.gguf`
  `5741d60a75b39ee880b0d1d260f5a094a62f5044e02036e55151e3c15a9f0d0a` (453 MB, Q8_0 640 MB);
  197 matrices Q5_1, 113 F32.
- *Gate in two stages:* (1) against ggml itself - dataset `q51` from the lembed oracle build
  (`quantize_row_q5_1_ref`, `dequantize_row_q5_1`, `ggml_vec_dot_q5_1_q8_1`): dequantizing
  bit-identical, linear within the tolerance above. (2) against FP32 (`Qwen3GgufQ51`): every matrix close to
  its BF16 weights (cosine at least 0.9992, bound 0.998), logits cosine 0.979
  (chat_en) to 0.991, distance at most 4.3 (bounds 0.97 and 5.5); greedy deviates only
  where the reference was at most 0.65 sure (bound 1 as for Q8_0). On the device against the CPU
  (`Qwen3GgufMatchesCpu`): cosine 0.9995 on CUDA and Vulkan, argmax 16 of 16.
- *Tests:* `LinearQ51MatchesReference` (unpacking and `InferRowToF32` against the definition, the
  reference against the dequantized weights, Exact bit-identical, float path), `Q51LikeGgml`,
  m as scale in the tiny GGUF test; GPU `LinearMatchesReference` and `LinearIdsMatchesReference`
  with Q5_1 (at 256 and 896 inputs).
- *Counterproof:* (A) reference without the m part and `CheckScales` without m, (B) Exact without the last
  m block and `InferRowToF32` without m, (C) wrong fifth bits when unpacking, (D) GPU without m,
  (E) GPU reads the fifth bit from the wrong byte: each one fails - CPU 7 to 19 / 19,
  ggml 1 to 6 / 11, scales 2 / 28; GPU CUDA 44 / 1,004 (every Q5_1 shape in all four
  kernel kinds) and 4 / 48, Vulkan 77 / 1,718 (seven kinds) and 8 / 88; real 0.
- *Runs:* RTX 5090 FPC 0 / 18,643, Delphi 13 0 / 18,643, Delphi 7 0 / 7,244; Mac M2 0 / 9,427; Adreno (ARM64, FPC 3.3.1) CPU Q5_1 tests 0 / 19, 0 / 11, 0 / 28 and Vulkan 0 / 1,718, 0 / 88, 0 / 21. One test at first compared the expression d · q + m unrounded with the single value; on ARM64 and with Delphi Win64 (intermediate run 1 / 18,643) this showed up - the expected value is now held in a single variable.

**B2 done (2026-11-17): Q4_0 on the GPUs.** Reason: The QAT files of Gemma 4 are Q4_0,
and CUDA and Vulkan both had no kernel for it - the 12B Q4_0 ran only on the CPU.

- *Change:* Q4_0 as `dtype 7` (18 bytes: FP16 d, 16 bytes qs; value d · (q − 8), the low
  nibble of qs[j & 15] below 16, the high one from 16) like Q5_0 in B16:
  - **CUDA (`linear.cu`):** `weight()` and the row length of the simple kernel `linear`,
    `rowBytesOf()` and `weights8()` for `linear8`, `linear8ids` and `gemm8`.
  - **Vulkan:** `linear.comp` (`weight`, row length), `linear8.comp` (also `-DIDS`) and
    `gemm8.comp` (`weights8`, row length).
  - Bytes singly or via `bytes8` (any alignment): a block starts only on an even
    byte. `LINEAR_DTYPE` in both backends; admission, models and decoders ask generically.
  - `matvec8` (one row) initially stayed with Q8_0/Q4_K/Q6_K; Q4_0 decoded via `linear8`
    (since 7b via `matvec8`, see there).
  - **CUDA, alignment (Codex review):** `EnqueueLinearAt` takes any weight address; a
    Q4_0 matrix behind an odd number of blocks starts only 2-aligned, and the
    fast kernels read 32-bit words. `LinearShape` therefore takes `gemm8`, `matvec8` and `linear8` only for an address
    that is a multiple of 4, otherwise the simple kernel
    (it reads bytes). Vulkan already rejects such an offset (`MinStorageAlignment`).
    This also covers experts in a buffer whose length is not a multiple of 4 bytes
    (an odd block count for Q8_0, Q5_0 or Q4_0): `TQwen3Cuda` then computes them singly
    via `EnqueueLinearAt`; F32 still needs a 4-aligned address.
  - **Vulkan, test switch `PlainLinear` (review):** `linear.comp` so far ran only for F32
    with an input count that is not a multiple of 8 - the Q4_0, Q5_0 and MXFP4 branch
    there had never been tested. `PlainLinear` sends every linear there; `LinearMatchesReference`
    has a seventh pass for it.
- *Tests:* `LinearMatchesReference` (CUDA and Vulkan) with Q4_0 in all shapes and all
  kernel kinds, on Vulkan with `PlainLinear` also `linear.comp` (rows with an odd block count
  only 2-aligned); CUDA additionally Q4_0 via `EnqueueLinearAt` at offset 2 and 18, one
  and 20 rows; `LinearIdsMatchesReference` with
  Q4_0 experts at 256 and 896 inputs; the old expectation "Q4_0 stays on the CPU"
  is dropped. `Gemma4OnDevice` adds `gemma-4-12b-it-q4_0.gguf`: the QAT weights are different
  from those of the float32 reference (against it cosine 0.36 to 0.78 on CPU and GPU alike), hence the new
  `CheckDeviceAgainstCpu` - the same file on the CPU and the device, logits of the last
  position. Measured cosine 0.9927 to 0.9996, distance at most 3.57 (the CPU quantizes the
  activations to Q8_0); bounds 0.99 and 5. The client runs on the device with Q8_0 and
  Q4_0.
- *Counterproof:* (1) offset 7 instead of 8, (2) nibbles swapped, each in all five
  Q4_0 sections: CUDA 48 / 872 (`LinearMatchesReference`) and 4 / 40 (experts), Vulkan
  77 / 1,487 and 8 / 72 - every Q4_0 shape in every kernel kind, `linear.comp` included;
  real 0. (3) Without the alignment check in `LinearShape`: `CUDA_ERROR_MISALIGNED_ADDRESS`
  at offset 2.
- *Speed (RTX 5090, from the device tests):* 24 tokens with Q4_0 on CUDA 0.56 s, Vulkan
  0.52–0.54 s; Q8_0 0.55–0.62 s. Loading 9–10 s instead of 16–17 s (7.2 instead of 12.7 GB).
- *Runs:* RTX 5090 FPC 0 / 18,193, Delphi 13 0 / 18,193, Delphi 7 0 / 6,963; Mac M2 (MoltenVK)
  0 / 9,119; Adreno X1-85 (FPC 3.3.1 aarch64) Vulkan linear 0 / 1,487, 0 / 72 and 0 / 21 (`LinearInParts`).

**B20 closed (2026-11-17): measurements on the remainder.** RTX 5090, Qwen3.8-27B Q4_K_M,
`llm-bench` 200/256, each variant in alternation, after a warm-up run.

- *Measurement pitfall:* With only 64 decode tokens, the GPU leaves its
  power-saving state (P5, 180 MHz) only during the run: cold Vulkan 53 and CUDA 57 tokens/s, warm 61 and 63.6. So measure
  warm and with 256 tokens.
- *Starting point (profile, 64 tokens):* `addnorm` 127 calls per token at 7.2 µs (0.92 ms, 5 %);
  other small shaders about 2 µs; for 5120 values the bandwidth would need under 0.1 µs.
- *`addnorm` on Vulkan, attempt:* (A) sum by `subgroupAdd` (two barriers instead of eleven),
  (B) the row kept in registers between the passes (up to 8 per invocation), (A+B). Profile per
  call: 7.2 / 6.3 / 7.4 / 6.8 µs. End to end (four rounds): 61.0 / 61.4 / 61.2 / 61.3
  tokens/s at a scatter of ±1.5 - noise. The remainder is start-up overhead per dispatch.
  Discarded.
- *Q4_K one feature per warp (`matvec8`, instead of two from 4096 outputs):* CUDA ahead in all six
  pairs, 63.65 → 64.11 (+0.7 %); Qwen3-0.6B Q4_K_M unchanged (557.6 / 559.4). Vulkan
  60.6 → 59.7 (worse, scattering strongly). Below the threshold of 1 %, not adopted.
- *Other points* (Q8_0 bandwidth, reductions above 128, other Vulkan devices, CUDA time per
  kernel) are in the backlog under "Weitere Punkte nur bei Bedarf" (further points only on demand).

**Linux x86_64: SysV run of the AVX2 kernels (2026-11-17).** Reason: Since the last run on
Linux x86_64 (2026-10-14, `ab03023`), the SysV entry had only been checked statically.

- *Inventory:* 12 AVX2 kernels in `mormot.ai.infer.kernels`, each one shared body with
  ABI prologue (`ABIWINX64`: `rcx`, otherwise `rdi`). New since `ab03023`: `Mxfp4UnpackAvx2Asm`,
  `DeltaRowsF32Avx2Asm`, `Q4KSumsAvx2Asm`, `Q6KSumsAvx2Asm`, `Q4KSums2Avx2Asm`,
  `Q6KSums2Avx2Asm`. Of the registers that must be preserved under SysV, among these six only
  `DeltaRowsF32Avx2Asm` uses one (`rbx`); it is saved and loaded independently of the ABI.
- *Run:* RTX computer, WSL Ubuntu 24.04 (account sh), FPC 3.2.2 (Docker compiler), 32 threads,
  fresh state via `git archive` with the small models on ext4: `infer.tests` 0 / 10,057,
  `Q8_0 kernel: avx2`. Skipped only the large models and the device tests (llvmpipe).
- *Counterproof:* per kernel one arithmetic error only in the SysV branch of the prologue (source pointer shifted by
  1 byte or activation shifted by 4 bytes), one run `-t TTestInferFast` each: exactly
  the backend comparisons of that kernel fail (MXFP4 13, delta 16, Q4_K/Q6_K 14 each, the
  two-row kernels 16 assertions each); clean again 0 / 631.
- *Speed (`llm-bench`, Qwen3-0.6B Q4_K_M, 200/32, 16 threads, same machine):* Linux
  384 / 65 tokens/s, Windows (FPC 3.2.2, same source) about 500 / 79. The matrices are
  about 15 % slower under WSL (as on 2026-10-14). **Conspicuous: SwiGLU** needs 138 ms under Linux with
  one thread instead of 35 ms (50 tokens; 32 instead of 8 ns per element). `System.Exp` alone
  is equally fast on both systems (micro-test about 30 ns, also with a single result);
  the cause has not been narrowed down (assumption: a path of the RTL that only takes effect with the real
  value distributions). Remedy without the RTL: a vectorised SiLU in the Fast backend (backlog).

**B20, part 5 done (2026-11-16): Q4_K in `matvec8` with 16-byte loads.** The reason was
the decode profile after part 4.

- *Measurement (`LAI_VULKAN_PROFILE`, Qwen3.8-27B Q4_K_M, decode, per token):* 16.4 ms GPU, of which
  `linear` 13.85 ms - as much as the matrices of one pass on CUDA (`linear-bench`
  13.87 ms). The gap between Vulkan and CUDA for the matrices is thus closed; Vulkan 59.9 against
  CUDA 60.6 tokens/s. Largest item after that: the Q4_K matrices of the FFN (192 per token) with
  1.19 to 1.38 TB/s against 1.5 to 1.56 TB/s for Q8_0 of the same size.
- *Probe (`linear-bench`, CUDA, per matrix):* head and quants of a unit each as one
  16-byte load instead of four words each: `ffn_down` (5120 x 17408) 41.6 → 35.1 µs,
  `ffn_gate`/`ffn_up` (17408 x 5120) 36.3 → 33.6 µs, all matrices of one pass 13.87 →
  13.10 ms. Discarded: the loop over the units unrolled twice (`gate`/`up` again
  36.3 µs; for all types also Q8_0 10240 x 5120 37 → 44.5 µs); one feature per warp for
  Q4_K (33.8 and 33.0 µs, about 0.17 ms per token, close to noise; Q8_0 loses in the process).
- *Change:*
  - **CUDA (`linear.cu`, `unitDot<3>`):** `__ldg` of a `uint4` for the block head and for the
    16 quant bytes of the unit. A Q4_K block (144 bytes) and every row start at a
    multiple of 16; `LinearShape` takes `matvec8` for Q4_K only for a weight address
    that is a multiple of 16 (`EnqueueLinearAt` takes any address), otherwise `linear8`.
  - **Vulkan (`matvec8.comp`, define `W4`, only the Q4_K builds):** binding 0 as `uvec4 w4[]`
    instead of `uint w[]` - a single declaration, no second view of the same binding
    (MoltenVK); the code for Q8_0 and Q6_K is dropped in these builds.
- *Speed (`llm-bench` 200/64, decode, tokens/s, two runs each):*
  - **CUDA:** Qwen3.8-27B Q4_K_M 60.7 → 63.5; Qwen3-0.6B Q4_K_M 536 → 552; Qwen3-30B-A3B
    122.7 → 125.1.
  - **Vulkan:** Qwen3.8-27B Q4_K_M 59.6 → 61.9; Qwen3-0.6B Q4_K_M 452 → 463; Qwen3-30B-A3B
    109.6 → 109.2 (noise: the experts are computed by `linear8ids`).
  - `linear-bench` Vulkan: `ffn_down` 42.4 → 36.9 µs, `gate`/`up` 39.1 → 36.8 µs.
  - **M2 Pro (MoltenVK, one feature per warp):** Qwen3-0.6B Q4_K_M 77.6 → 95.0 (+22 %), Q8_0
    unchanged (106.9 / 105.2).
- *Tests:* `LinearMatchesReference` (CUDA) additionally computes a Q4_K row via
  `EnqueueLinearAt` at a weight address 4 and 16 bytes into a buffer.
- *Counterproof:* the quants of the neighbouring unit (`uu xor 1`) in both kernels and without the check
  of the address in `LinearShape`: Vulkan 26 of 2,161 assertions fail (Q4_K shapes,
  Qwen3-0.6B, Qwen2.5, Qwen3-30B-A3B, Qwen3.8-27B Q4_K_M), CUDA fails at the Q4_K shapes
  and aborts at the weight 4 bytes into the buffer with `CUDA_ERROR_MISALIGNED_ADDRESS` (the context
  is dead afterwards); real build Vulkan 0 / 2,166, CUDA 0 / 1,989.
- *Runs:* RTX 5090 FPC 0 / 17,584, Delphi 13 0 / 17,584, Delphi 7 0 / 6,544; Mac M2 Pro (FPC,
  MoltenVK): `infer.tests` 0 / 8,700, `llm.tests` 0 / 730.
- *Review* (Claude finders and Codex): no errors in addresses, range bounds, preprocessor
  and arithmetic. Fixed: two comments still called Q4_K "4-aligned"; in the new test
  a buffer stayed unreleased when creating the second one failed. Discarded: a check
  for Vulkan as in CUDA - `w4[]` counts from the start of the binding, an offset that the
  device allows (`minStorageBufferOffsetAlignment`) shifts nothing.
- `linear-bench` reads `LAI_PAIRS` (threshold for two features per warp) for such probes.

**B20, part 4 done (2026-11-16): `linear-bench` and a narrower barrier in the Vulkan batch.**
The goal was the gap between Vulkan and CUDA (Qwen3.8-27B Q4_K_M 56.4 against 60.6 tokens/s).

- *CUDA profile, discarded:* events after each kernel without a graph count the launch gaps under
  Windows (sum 20.8 ms per token = wall time without graph, with graph 16.5 ms); as nodes
  in the graph (`cuEventRecordWithFlags`, `CU_EVENT_RECORD_EXTERNAL`) each event costs about
  5 µs (decode 22.4 ms). Not adopted.
- *New: `demos/infer/linear-bench`* (`linear-bench file.gguf [vulkan|cuda] [rounds=5]`): all
  2-D weights that the device multiplies, grouped by type and shape; one row through
  each matrix of the group, several rounds - CUDA as one graph (wall time around start and
  wait), Vulkan as one batch (sum of the profile; the wall time counted the waiting of the GPU
  during recording: 23.8 ms instead of 15.3); beforehand one pass over all groups,
  so that the GPU clocks up (without it the first groups ran at half speed: the head
  1589 instead of 805 µs). New for this: `TInferCuda.GraphLaunch` and `TInferVulkan.ProfileNs`.
- *Finding:* Vulkan lagged CUDA by 2 to 4 µs per dispatch for every shape (matrices of one
  pass 15.3 against 13.9 ms) - fixed costs, not bandwidth. A probe without a barrier
  (wrong results, for the time only) gave 82 tokens/s, a narrow one 59.6.
- *Change (`TInferVulkan.Barrier`):* instead of `ALL_COMMANDS` with `MEMORY_WRITE` →
  `MEMORY_READ | MEMORY_WRITE`, the barrier between the operations of a batch names only
  the stages compute and transfer with `SHADER_WRITE | TRANSFER_WRITE` →
  `SHADER_READ | SHADER_WRITE | TRANSFER_READ | TRANSFER_WRITE` - a batch holds only
  dispatches on storage buffers and buffer copies; host and earlier submissions are ordered by the
  unchanged barriers in `CmdBegin` and `CmdSubmit`.
- *Speed (`llm-bench` 200/64, decode, tokens/s, Vulkan):*
  - **RTX 5090:** Qwen3.8-27B Q4_K_M 56.5 → 59.3, Q8_0 46.4 → 48.4 (CUDA 47.8);
    Qwen3-0.6B Q8_0 395 → 433, Q4_K_M 414 → 445; Qwen3-30B-A3B 101 → 109.
  - **M2 Pro (MoltenVK):** within noise (Qwen3-0.6B Q4_K_M 81.9 / 81.6 → 81.9 / 81.4, Q8_0
    111 / 108 → 108 / 107.6).
  - `linear-bench` afterwards: matrices of one pass Vulkan 14.7 against CUDA 13.8 ms; the remainder
    still lies per dispatch (48 × 5120: 6.1 against 4.6 µs).
- *Counterproof:* without a barrier in the batch, 417 of 1,955 assertions of
  `TTestInferVulkan` fail (plus exceptions in `Route` and `InferSoftCap`); real build 0 / 2,166.
- *Runs:* RTX 5090 FPC 0 / 17,582, Delphi 13 0 / 17,582, Delphi 7 0 / 6,544; Mac M2 Pro
  (FPC, MoltenVK): `infer.tests` 0 / 8,700, `llm.tests` 0 / 730.
- *Review* (Claude finders and Codex): the barrier covers every pair of dispatch and copy
  (RAW, WAR, WAW), nothing reads via `Barrier` on the host. In `linear-bench` the
  variable `tries` shadowed the constant `TRIES` (Pascal does not distinguish upper and
  lower case; the measurement was once each instead of best of three) - now `TIMED_RUNS`; a
  device that shows itself as "one timestamp per batch" only during warm-up returned 0 and
  a division by zero - now an error message. Added in the header: experts (3-D) are missing,
  a group smaller than the L2 reads from there from the second round on.

**B20, part 3 done (2026-11-16): every Q4_K quant byte read once.** The reason was the
profile after part 2.

- *Measurement (`LAI_VULKAN_PROFILE`, Qwen3.8-27B Q4_K_M, per token):* GPU 18.4 ms, of which `linear`
  15.2 ms. The `matvec8` pipelines temporarily named by type: Q4_K (128 calls, `ffn_gate`
  and `ffn_up` together, `ffn_down`) 8.8 ms, Q8_0 6.4 ms - by bytes about 1.09 TB/s against
  1.36 TB/s. The narrow Q8_0 matrices (`ssm_alpha`/`ssm_beta`, 48 outputs) showed 63 µs per
  call: a measurement artefact - they run without a barrier next to `attn_qkv`, and the timestamp at the
  end of the pipeline waits for all dispatches before it.
- *Cause:* One lane took a Q4_K sub-block (32 values) and read for it the 32 bytes of the
  pair of sub-blocks, of which it needed one nibble each; the neighbouring lane read the same
  bytes for the other one.
- *Change (`matvec8.comp`, `linear.cu`):* unit uu = u mod 8 of a block takes the 16 bytes
  from 16 + 32 (uu div 2) + 16 (uu mod 2) and both nibbles - 16 values each of the sub-blocks
  2 (uu div 2) and 2 (uu div 2) + 1 with their scales (`scaleMinK4`); `xAt` assigns the
  activations. The same number of units, every byte read once.
- *Speed (`llm-bench` 200/64, decode, tokens/s):*
  - **RTX 5090, CUDA:** Qwen3.8-27B Q4_K_M 56.6 → 60.6; Qwen3-0.6B Q4_K_M 488 → 535;
    Qwen3-30B-A3B 119 → 122; Q8_0 47.7 → 47.8 (within noise).
  - **RTX 5090, Vulkan:** Qwen3.8-27B Q4_K_M 53.1 → 56.4; Qwen3-0.6B Q4_K_M 400 → 422;
    Qwen3-30B-A3B 98.5 → 102.
  - **M2 Pro (MoltenVK, one feature per warp):** Qwen3-0.6B Q4_K_M 80 → 82, Q8_0 109 → 110.
- *Tests:* the shapes of `LinearMatchesReference` from part 2 (one Q4_K row with one and
  ten blocks, odd outputs, one and two features per warp).
- *Counterproof:* `xAt` without the half uu mod 2 makes 24 (Vulkan) and 18 (CUDA) assertions
  fail, across the models with Q4_K; real build Vulkan 0 / 2,166, CUDA 0 / 1,987.
- *Runs:* RTX 5090 FPC 0 / 17,582, Delphi 13 0 / 17,582, Delphi 7 0 / 6,544; Mac M2 Pro (FPC,
  MoltenVK): `infer.tests` 0 / 8,700, `llm.tests` 0 / 730.
- *Review* (Claude finders and Codex): no errors; the index arithmetic recomputed against `DequantQ4K` for
  all uu and k. Added: the overview comments of both kernels (they still spoke
  of 32 consecutive weights).

**B20, part 2 done (2026-11-16): one decode row through `matvec8` on NVIDIA.** The reason was
part 1: Q4_K_M moved only about 0.98 TB/s in the matrix products, Q8_0 about 1.46 TB/s.

- *Cause:* `linear8` (Vulkan and CUDA) takes 8 weights per lane and step; a warp thus reads
  one Q4_K block of 144 bytes per step (for Q8_0 eight blocks, 272 bytes), with the
  scales byte by byte - few loads at the same time. `matvec8.comp` (so far Apple only)
  takes units of 32 weights per lane with the scales once and the quants as words.
  But each unit reads 128 bytes of activations for 16 bytes of Q4_K quants.
- *Probe (RTX 5090, Qwen3.8-27B, decode, tokens/s):* `matvec8` on Vulkan Q4_K_M 44.4 → 47.7;
  with two features per warp (the activations of a unit loaded once) 53.1, with three
  51.1, with four 49.5. Qwen3-0.6B becomes slower with two features per warp for all matrices
  (Q4_K_M 401 → 360: too few groups); from 2048 or 4096 outputs on, equally fast as without,
  from 8192 the 27B loses again (51.9).
- *Change:*
  - **Vulkan:** `matvec8.comp` with `FEAT` (default 1), builds `SPV_MATVEC8_<type>_F2[_SG]`;
    `TInferVulkanBackend` takes `matvec8` on Apple (as before, one feature per warp) and on
    NVIDIA, there with two from `MatvecPairsFrom` = 4096 outputs. Other devices unchanged.
  - **CUDA:** `matvec8` new in `linear.cu` (`unitDot<DT>`, `matvec8Body<DT, FEAT>`, six
    kernels: three types, `FEAT` 1 and 2; parameters as for `linear8`); `TInferCudaBackend` takes it for one
    row of Q8_0, Q4_K and Q6_K (`UseMatvec`, `MatvecPairsFrom` = 4096).
- *Speed (RTX 5090, `llm-bench` 200 tokens prompt, 64 tokens decode, tokens/s):*
  - **CUDA:** Qwen3.8-27B Q4_K_M 40.5 → 56.6, Q8_0 41.1 → 47.7; Qwen3-0.6B Q8_0 420 → 525,
    Q4_K_M 404 → 488; Qwen3-30B-A3B Q4_K_M 108.6 → 118.9.
  - **Vulkan:** Qwen3.8-27B Q4_K_M 44.4 → 53.1, Q8_0 44.6 → 46.2; Qwen3-0.6B about 400 and
    Qwen3-30B-A3B about 98 to 100 unchanged (within noise).
- *Tests:* `LinearMatchesReference` of both backends computes one row through `linear8`,
  `matvec8` with one and with two features per warp; new shape 1 x 2560 x 37 (ten K-quant
  blocks, more units than lanes, odd outputs).
- *Counterproof:* both features of a group taken from the same row make 84 (Vulkan) and 76
  (CUDA) assertions fail, across all models; real build Vulkan 0 / 2,166, CUDA
  0 / 1,987.
- *Runs:* RTX 5090 FPC 0 / 17,582, Delphi 13 0 / 17,582, Delphi 7 0 / 6,544; Mac M2 Pro (FPC, MoltenVK, one feature per warp as before): `infer.tests`
  0 / 8,700, `llm.tests` 0 / 730.
- *Review* (Claude finders and Codex): no errors. Added: outdated comments
  (`UseMatvec`, `LinearShape`, `linear.cu`, `FastLinear`). The remark that the last Q8_0 row
  reads 2 bytes past the data does not apply: the CUDA buffer is rounded up to
  words (as in Vulkan).

**B20, part 1 done (2026-11-13): the norms of a row in wide groups.** The reason was
B19: Qwen3.8-27B decoded on both backends far below the bandwidth of the RTX 5090.

- *Measurement (`LAI_VULKAN_PROFILE`, Qwen3.8-27B, decode 32 tokens, per token):* about 25 ms, of which
  `linear` 18.8 ms (75 %), `addnorm` 4.0 ms (16 %, 127 calls at about 31 µs), the rest each under
  0.4 ms; `rmsnorm` about 24 µs per call. Both files alike: The Q4_K_M file from ggml-org
  loads 18.6 GB (many matrices in Q8_0), not the assumed 16.5 GB.
- *Cause:* `addnorm.comp`/`rmsnorm.comp` and the CUDA kernels compute one row in one
  group of 128. In decode that is one row, so one group; each invocation does 40 rounds in
  a row for 5120 values and waits out the latency each time (in `addnorm` also
  writing and reading the same buffers, which the compiler was not allowed to reorder).
- *Change:*
  - **Vulkan:** `LOCAL` as a define (default 128), builds with 512 and 1024
    (`SPV_ADDNORM512/1024`, `SPV_RMSNORM512/1024`); `TQwen3Vulkan` takes 1024, otherwise 512, otherwise
    128 according to `MaxInvocations` and `MaxGroupSizeX`. The buffers of `addnorm` are `restrict`
    (they never overlap). (Since B31 P2, step 8, `addnorm.comp` runs half of that width on two
    columns per invocation: `SPV_ADDNORM256/512`, default 64.)
  - **CUDA:** `blockSumN` for every block size made of multiples of 32 up to 1024 (with 128 the same
    sums as `blockSum`), `rmsnorm` and `addnorm` run with `NORM_BLOCK` = 1024 threads,
    `addnorm` with `__restrict__`.
- *Speed (RTX 5090, `llm-bench` 200 tokens prompt, 64 tokens decode, tokens/s):*
  - **CUDA:** Q4_K_M 36.1 → 40.6, Q8_0 36.5 → 41.3.
  - **Vulkan:** Q4_K_M 39.4 → 44.6, Q8_0 39.4 → 45.0.
  - An `addnorm` on Vulkan still takes about 8 µs (1024) instead of 31 µs.
- *Tests:* `TTestInferVulkan.RowNormsMatchCpu` (new): `rmsnorm` and `addnorm` in every group
  the device can do, against the CPU - one row of 5120, three of 1000, one of 77, `rmsnorm`
  also in place; the CUDA op test computes the norms with 128, 512, 1024 and 160
  threads.
- *Counterproof:* a reduction from `LOCAL / 4` on (Vulkan) and a sum over only 4 warps (CUDA)
  make 95 (Vulkan) and 101 (CUDA) assertions fail, across all models.
- *Runs:* RTX 5090 FPC 0 / 16,760, Delphi 13 0 / 16,760, Delphi 7 0 / 6,124; Mac M2 Pro
  (FPC, MoltenVK): `infer.tests` 0 / 8,280, `llm.tests` 0 / 730,
  `RowNormsMatchCpu` in all three groups (128, 512, 1024).
- *Review* (Claude finders and Codex): no errors. Added: op tests in all block sizes
  (CUDA) and in place (Vulkan), a pipeline in the test released on an error, an
  outdated comment in `ops.cu`. Named as further candidates: the norm per head, `gatednorm`,
  `gatherrows`/`scatteradd` (backlog B20).
- *Open at the time (backlog B20, meanwhile done: parts 2 to 5 and closure 2026-11-17):* Q4_K reaches only about 0.98 TB/s in the matrix products against 1.46 TB/s
  for Q8_0 (addressed in part 2).

**B18 done (2026-11-13): several heads on the device, head index per call.** The reason was
issue #1 (flydev): The code predictor of Qwen3-TTS takes a different one of its 15
heads per step. Before, the stack was loaded without a head, the normalised row fetched back and the
head computed on the CPU.

- *Interface (`mormot.ai.infer.decoder`):*
  - **`CreateStack` with a list of heads** (`const aHeads: array of RawUtf8`, each
    [VocabSize, Hidden]): head 0 is `Head`, `LoadStackHeads` loads the others after
    `LoadWeights` via `Matrix` under the name `lm_head.<i>.weight` (`SourceName`), in the type
    of the first head. Rejected are an empty name, a missing tensor and a stack
    with a tied head (`tie_word_embeddings`; Gemma 4 always ties): there the embedding
    is the head, whatever the list says (Codex review).
  - **`HeadCount`, `HeadOf(i)`.**
  - **`ForwardEmbeds(..., aHead)`:** default 0, checked before the cache changes, also without
    logits. On the CPU, on Vulkan and CUDA; `TDecoderDevice.ForwardEmbeds` passes it through.
- *Devices:* `TQwen3Vulkan` and `TQwen3Cuda` upload all heads in `UploadWeights` (same
  shape, so one split of the head for all) and compute the logits with `HeadOf(aHead)` in the
  same pass. CUDA records the decode step anew on every call anyway and
  updates the graph; a different head there is just a different pointer.
- *Speed (RTX 5090, predictor in F32, one frame = 15 steps, two rows, then one each;
  probe with 20 frames):*
  - **Vulkan:** 8.3 ms per frame with the heads on the device, 8.2 ms entirely without logits.
  - **CUDA:** 7.1 to 7.6 ms with the heads, 6.8 to 7.6 ms without logits.
  - The 15 products thus cost almost nothing on the device; on the CPU (`TInferCpuFastBackend`,
    F32) they were added to the steps in the test: measured frame by frame in alternation, Vulkan
    8.9 ms with the heads on the device against 14.5 ms with the heads on the CPU, CUDA 7.7
    against 11.2 ms. (A first run, both ways one after the other, showed 22.9 ms on Vulkan for
    the way with heads - a disturbance of the measurement that the probe and the alternation do not show.)
  - Two stacks on one backend (talker and predictor as at flydev) do not slow each other down.
- *Tests:*
  - **`TTestInferQwen3.StackWithHeads`:** `tiny-qwen3/stack` has a second head
    `outer.head2.weight`, the embedding with inverted sign (exact in BF16), and a
    tied configuration `tied` (`make_reference_b14.py`). Head 0 gives the bits of the model,
    head 1 exactly their negation, switched per call on one context; list of one and of
    no head; rejected: head 2, `HeadOf(-1)`, an empty name, a missing second
    tensor, a tied stack.
  - **`StackHeadsOnDevice` (Vulkan, CUDA):** the same on the device, head 0 against the CPU, also
    via `TDecoderModel.ForwardEmbeds`.
  - **`Qwen3TtsOnDevice`:** the predictor with its 15 heads on the device against PyTorch
    (cosine 0.9999999999, largest deviation 1.1e-4, all codes equal), plus the time per frame
    against the heads on the CPU.
- *Counterproof:* A device that ignores `aHead` and always takes head 0 makes six assertions each fail on Vulkan and
  CUDA (`StackHeadsOnDevice`, `Qwen3TtsOnDevice`).
- *Runs (RTX 5090):* full suite FPC 0 / 16,714, Delphi 13 0 / 16,714, Delphi 7 0 / 6,087 (before
  the corrections from round 2, which only check the loading of a list); afterwards `TTestInferQwen3`
  with the last state: FPC 0 / 10,689, Delphi 13 0 / 10,689, Delphi 7 0 / 2,532.
- *Review* (Claude finders and Codex, three rounds):
  - **Round 1:** Codex - Gemma 4 always ties the head to the embedding, head 0 of a list
    would silently have been the embedding (fixed: a tied stack rejects a list).
    Claude - the check of `aHead` also without logits documented, BF16 checked before
    widening, docs.
  - **Round 2:** Codex - a list with one or no head skipped every check
    (fixed: a list is always checked strictly, an empty one must not yield a head);
    Claude - messages now name the tensor of the caller.
  - **Not fixed (older than B18):** gpt-oss compares against all tensors of the
    file when loading; as a stack of a larger checkpoint it therefore fails to load even with one head.
  - **Round 3:** without findings.

**B19 done (2026-11-13): Q4_K on CUDA as fast as Q8_0.** The reason was D7g: Qwen3.8-27B
Q4_K_M decoded on the RTX 5090 with CUDA more slowly than with Vulkan and than Q8_0 on CUDA.

- *Cause:* `weights8` in `tools/cuda/linear.cu` (used by `linear8`, `linear8ids` and
  `gemm8`) fetched scales and minima of a Q4_K block as single bytes and half-words, each
  with its own 64-bit byte address - about ten loads including address arithmetic per eight weights.
  Q8_0 needs one scale and two words for this. The Vulkan shader computes the same in
  32 bit.
- *Change:* A Q4_K block always lies at an address divisible by 4 (a row is
  a multiple of 144 bytes, an expert starts at `ids * stride` with `stride` divisible by 4,
  likewise gate and up from GGUF). The kernel therefore reads it as words: `d` and
  `dmin` from word 0, the twelve scale bytes from words 1 to 3, the nibbles from word 4 on; the
  64-bit address is computed once per block. The floating-point arithmetic is unchanged.
- *Speed (RTX 5090, `llm-bench` 200 tokens prompt, 64 tokens decode):*
  - **Qwen3.8-27B Q4_K_M on CUDA:** 31.7 → 36.1 tokens/s (31.5 → 27.7 ms per token).
  - **For comparison:** Q8_0 on CUDA 36.5, on Vulkan Q4_K_M 39.4 and Q8_0 39.4.
  - The remaining gap to Vulkan (about 2 ms per token) also exists for Q8_0, so it is
    no longer specific to Q4_K. Both backends are far above the bandwidth limit for Q4_K_M
    (about 9 ms per token for 16.5 GB): backlog B20.
- *Tests:* `LinearIdsMatchesReference` now also checks Q4_K with 512 inputs (two blocks per
  row). `LinearMatchesReference` covers `linear8` and `gemm8` with several blocks, the
  random blocks also set the upper scale bits.
- *Counterproof:* Without the upper scale bits for `j >= 4`, 31 assertions fail in
  `TTestInferCuda`: `LinearMatchesReference`, `LinearIdsMatchesReference` and the Q4_K_M models
  (Qwen3-0.6B, Qwen2.5-0.5B, Qwen3-30B-A3B, Qwen3.8-27B).
- *Runs (RTX 5090, `TTestInferCuda` with all models):* FPC 0 / 1550, Delphi 13 0 / 1550,
  Delphi 7 0 / 58 (32 bit, without CUDA: builds and skips).
- *Review:* Claude finders and Codex: byte assignment and alignment confirmed for all callers.
  A comment named the byte offsets for `j >= 4` wrongly (fixed). The finder missed
  a Q4_K case with several blocks in `linear8ids` (added). Codex notes as non-blocking
  that no test checks Q4_K gate/up from GGUF with an offset up pointer; the
  pointer arithmetic is the same as for Q8_0, which `Gemma4MatchesCpu` covers.

**D6e2 done (2026-11-13): Gemma 4 on Vulkan.** `TQwen3Vulkan` accepts Gemma 4, with
the same steps as CUDA in D6e1.

- *Shaders* (`tools/vk/`):
  - **`attention.comp`:** The number of queries per work group (`MAXQ`) and of
    output values per invocation (`NV`) are defines. The standard build stays at 8 and 2.
    `SPV_ATTENTION512` (and `_F16`) is built with 4 and 4 and takes heads up to 512 in
    12 KB of shared memory; the 16 KB that every device offers are not enough for 8 queries of
    512.
  - **Scale:** A push constant `scale` gives the factor of the scores (0 means
    1/sqrt(d)). `flash.comp` and `attndec.comp` do not know one and therefore run only for
    heads up to 128 and the standard scale.
  - **`qkrope.comp`:** heads up to 512 and `vnorm`. The reduction of the value norm is computed by
    every work group (the barriers sit in uniform control flow), and it is used by
    those of one KV head.
  - **`route.comp`:** the scale per expert (binding 3).
  - **`linear8.comp -DIDS`:** a start byte `base` where the experts begin.
  - **New shaders:** `geglu.comp` (the argument of tanh limited to ±20; the CPU sets
    tanh = ±1 beyond that) and `scale.comp`.
- *Host:*
  - **`Plan`:** chooses per layer the shader, the heads and rows per work group and the split of the
    keys.
  - **Second RoPE set:** Its factors lie in a separate buffer `fDevCos2`. An
    offset in `fDevCos` would have to fall on the alignment of the bindings.
  - **Gate and up from GGUF:** As in D6e1, they are present as one buffer. Each expert is
    bound at its offset; a slice must be a multiple of
    `MinStorageAlignment`, otherwise the old way applies. When chosen on the device,
    `RecordLinearIds` (new: `aBase`) reads the up rows from the first up slice.
  - **Room in the stack:** Before the second half of a layer with a dense block and experts,
    room is checked again (`DENSEMOE_ROOM`). After the experts and
    after each feed-forward block it is checked once more (`DENSEMOE_TAIL`; Codex review:
    `RecordMoe` can end with two free sets when the host chooses the experts). `LAYER_ROOM` stays 32; the first attempt with 48 broke an
    existing test with stacks of 40.
- *On the side, also on CUDA:* The `FfnNorm` applies to a dense block with sandwich norms
  and to the dense block next to the experts, never to a pure expert block (like
  `MoeBlock` on the CPU; review).
- *Accuracy (RTX 5090, Q8_0 from GGUF against transformers in float32):* as on CUDA apart from
  the last digits.
  - **12B:** cosine 0.98856 in the raw-text case 0, 0.9992–0.99995 otherwise.
  - **26B-A4B:** 0.9984–0.9997.
  - **Greedy:** equal where the reference was sure.
  - **Client:** The 12B answers the question about the capital (Paris) via the client on the device,
    calls `get_weather` and replies with 17 °C.
- *Speed (RTX 5090, Vulkan):*
  - **26B-A4B Q8_0:** 24 tokens in 0.64–0.68 s, a good 35 tokens/s, the experts chosen on the
    device (CUDA: a good 40).
  - **12B Q8_0:** 24 tokens in 0.68–0.71 s.
- *Tests* (`test.infer.vulkan`):
  - **`Gemma4OpsMatchCpu`:** the shaders against the CPU.
    - Heads of 512 with K=V, value norm, scale 1, with float and half-float cache, with
      blocks of several rows, with window and in ranges.
    - Heads of 256 with window and of 384 with scale 0.3.
    - `geglu` and `scale`.
  - **`Gemma4MatchesCpu`:**
    - The cases of D6e1.
    - Whether the device routes depends here on the offset alignment of the device (the Q8_0 GGUF
      has slices of 2176 bytes).
    - Q8_0 when loading in stacks of 51 sets (53 since B31 P2 step 5, without the
      activations in half floats): The counterproof without the room checks after the
      experts fails (on 2026-12-14 with both removed: more than 53 dispatches).
  - **`Gemma4OnDevice`:** as on CUDA.
  - **`RouteMatchesHost`:** with expert scales.
- *Runs:*
  - **RTX 5090 (Windows x64):** FPC 0 / 16,641, Delphi 13 0 / 16,641, Delphi 7 0 / 6,060
    (without CUDA, as always).
  - **Mac M2 Pro (MoltenVK):** inference 0 / 8,216, LLM 0 / 730. `Gemma4OpsMatchCpu` and
    `Gemma4MatchesCpu` (tiny models) run there on the GPU; the large models are missing on the
    Mac and are skipped.
- *Review* (Claude finders and Codex):
  - **Round 1:**
    - Codex: After `RecordMoe`, the second room check was missing in the layer with a dense block
      (fixed, `DENSEMOE_TAIL`).
    - Claude: line endings CR CR LF in 55 comment lines (fixed); the `FfnNorm` of a pure
      expert block with sandwich norms (fixed, also on CUDA); test gaps for heads of 512
      with blocks of several rows and with window (three cases added); a comment.
  - **Round 2:**
    - Claude: After a pure expert block with a layer scalar, room was also missing (fixed,
      the same check after every feed-forward block).
    - Codex: no test for a pure expert block with sandwich norms (no current model
      has one; in the backlog).

**D6e1 done (2026-11-13): Gemma 4 on CUDA.** `TQwen3Cuda` accepts Gemma 4
(`DECODER_EXTRAS_GEMMA4`): from the folder as from GGUF, dense and with experts.

- *Kernels* (`tools/cuda/ops.cu`):
  - **Heads up to 512 values:** `attentionT` has a template parameter for the
    output blocks per thread, `attention512` and `attention512_16` take heads up to 512
    (24 KB shared memory). `qkrope` holds a normed head of 512.
  - **`qkrope` with `vnorm`:** the value norm (RMSNorm without weight per KV head).
  - **K=V:** The device binds `v` to the raw keys, which `qkrope` only reads.
  - **Scale of the attention:** a separate value for the scores (0 means as before
    1/sqrt(d), Gemma computes with 1).
  - **New kernels:** `geglu` (GeGLU in float like `GeluTanhGlu`) and `scale` (the
    layer scalar).
  - **Router:** `route` takes the scale per expert, after renormalising like
    `TDecoderModel.Route`.
- *Host:*
  - **Head shapes per layer:** The scratch buffers have the size of the widest shape, the
    KV cache the shape of its layer. `Partition` splits the attention per layer, because the
    groups of the KV heads differ in size. `fPart` is created for the largest split before recording a
    graph.
  - **Second RoPE set:** Its factors lie in `fDevCos` behind the first.
  - **Norms:** the sandwich norms.
  - **Dense block next to the experts:**
    - The input of the router is `RMSNorm(x) * RouterScale` in `fDevH2`.
    - The experts compute on their own norm.
    - Their sum lands in `fDevMoeOut`, is normed and added to the dense block.
    - After that always follows the `FfnNorm`, as in `DenseMoeBlock`.
  - **Layer scalar:** It comes between the residual and the input norm of the next layer.
  - **Softcap:** It is applied to the read logits (`InferSoftcap`, now in the
    interface of `mormot.ai.infer.decoder`).
- *Experts chosen on the device:*
  - **Layout in the file:** GGUF stores gate and up in one tensor
    (`ffn_gate_up_exps`), per expert first the gate rows, then the up rows. `GateUp` uploads the
    tensor as one buffer. Gate and up are offsets in it, two slices further
    from expert to expert.
  - **Effect:** A decode step stays one CUDA graph. Before, the host chose per layer.
  - **Further cases:** The widened F32 experts from the folder lie the same way. For
    Q8_0 from the folder (one buffer per expert), the host still chooses.
  - **Alignment:** A slice that is not whole words takes the old way
    (Codex review: The up rows would otherwise not lie on word boundaries).
- *Accuracy (RTX 5090, Q8_0 from GGUF against transformers in float32):*
  - **12B:** logits with cosine 0.9887 in the raw-text case 0 (largest error 6.4),
    0.9992–0.99995 in cases 1..3.
  - **26B-A4B:** cosine 0.9984–0.9997, largest error 5.9.
  - **Greedy:** equal where the reference was sure.
  - **Device against CPU:** On the device the values are closer to the reference than on the
    CPU from the same file, because the CPU computes with Q8_0 activations.
- *Speed (RTX 5090):*
  - **26B-A4B Q8_0:** 24 tokens in 0.56–0.58 s (a good 40 tokens/s). With the choice on the
    host it was up to 23 s.
  - **12B Q8_0:** 24 tokens in 0.63–0.67 s.
  - **Loading:** 26B-A4B in 35 s, 12B in 16 s (the file, then the upload).
  - **Memory:** The 26B-A4B in Q8_0 occupies a good 25 GB of the 32 GB. The 31B in Q8_0
    (33 GB) does not fit.
- *Not on the device:* Q4_0 (no GPU had a Q4_0 kernel at the time; since B2,
  2026-11-17, on CUDA and Vulkan). The client on the device therefore ran with the 12B in Q8_0.
- *Tests* (`test.infer.cuda`):
  - **`OpsMatchCpu`:**
    - Heads of 512 (16 heads on 2 KV heads with K=V and a quarter rotating, 4 on
      one with value norm), 384 with scale 0.3, 256 with window, value norm and scale 1.
    - The same with half-float cache (`Attention16Case`: the new cache rows within
      the rounding of a half float, the attention over the stored half floats).
    - `geglu` and `scale`.
  - **`RouteMatchesHost`:** with expert scales.
  - **`Gemma4MatchesCpu`** (the tiny models against the CPU):
    - F32 with cache in floats and in half floats, Q8_0 when loading, the dense model,
      the tiny GGUFs from D6d.
    - A model with heads of 44 and 15 rotating pairs.
    - Prompt over two chunks.
    - Decode steps as a graph bit-identical to single starts.
    - The expert choice of the device equal to that of the host.
    - A branch behind the window.
  - **`Gemma4OnDevice`:**
    - 12B and 26B-A4B against the references from D6b.
    - The 12B via `TNativeLlmClient` on the device: Paris, `get_weather`, 17 °C.
  - **`CheckGemma4Client`:** The chat check from `TTestInferGemma4` is now a free
    procedure, so that the CUDA test can use it too.
- *Runs:* RTX computer FPC 16,402, Delphi 13 16,402 (both with `LAI_REQUIRE_CUDA`),
  Delphi 7 5,867 (32 bit: without CUDA and without the large models) - all green; `TTestInferCuda`
  alone 1,546. Mac and WSL not: no CUDA there, the remaining code has no platform branch.
- *Review:* Claude finders and Codex in three rounds. Round 1: the finder without P0/P1, both
  found the gate/up slice without whole words (fallback to one buffer per expert) and the
  attention buffers of size 0 of a model made only of DeltaNet layers (at least one word);
  the finder wanted the half-float cache with heads of 512 checked at op level
  (`Attention16Case`) and the `FfnNorm` of a `dfDenseMoe` block without a condition as on the
  CPU. Round 2: Codex found that a NoRope layer with its own head width got `rot` of the whole
  model (now 0); targeted tests for these edge cases, which no current model
  produces, came with point 9 (2026-12-04). Round 3: without findings.

**D6d done (2026-11-12): Gemma 4 from GGUF.** `TGemma4Model.CreateFromGguf` reads the
architecture `gemma4` as the llama.cpp converter writes it (looked up in
`conversion/gemma.py`, `src/models/gemma4.cpp` and `src/llama-vocab.cpp`, commit `2a4daf0…`,
no code taken over); checked with tiny GGUFs and with the files from ggml-org:
`gemma-4-26B-A4B-it-GGUF`, `gemma-4-31B-it-GGUF` (from the same revisions as in D6b) and
`gemma-4-12B-it-GGUF` (from `43c9d01`: the weights of `707f0a3`, a corrected
`tokenizer.json`). The 12B GGUF has the same architecture as the others and loads as
`TGemma4Model`.

- *What the file carries:* the head widths as `key_length` (full layers) and
  `key_length_swa`, the KV heads as a number or as a field per layer (when the full layers
  have their own), the layer kinds as `sliding_window_pattern`, the experts with
  `expert_feed_forward_length`. Unlike for Qwen3.5, the norms stand in the file
  as the model multiplies by them (Gemma 4 does not compute with `1 + weight`). The
  router is called `ffn_gate_inp` (its scale `ffn_gate_inp.scale`), `per_expert_scale` is called
  `ffn_down_exps.scale`, the layer scalar `layer_output_scale.weight`; gate and up of the
  experts lie in one tensor, the gate rows first. The loader recognises K=V as llama.cpp does,
  by a full layer having no `attn_v`.
- *The proportional RoPE:* The file writes the full head width as
  `rope.dimension_count` and in addition `rope_freqs` - one factor per pair of the full head, 1 for
  the rotating ones, 1e30 for the others (the angle divided by 1e30: none). The loader
  counts the ones (r) and afterwards demands only 1e30. From r the fraction
  `Rope2Partial` is derived so that `Trunc(fraction * head) shr 1` gives r under every rounding
  ((2r + 1) / head; Codex review: 2r / head would give 29.999… for a head of 44 and 15 pairs
  and thus 14; `rope44.gguf` pins it down).
- *Rejected:* another architecture, per-layer embeddings and shared KV layers (E2B,
  E4B), a feed-forward width per layer (the double-width MLP), a RoPE scaling,
  a different rotation width of the sliding layers than their whole head, a
  `sliding_window_pattern` of a different length, `rope_freqs` with a rotating pair behind a
  resting one, an `output.weight` (an untied head), a missing or an unknown
  tensor, a sliding layer without `attn_v`.
- *Tokenizer* (`TSpBpeTokenizer.CreateFromGguf`, `tokenizer.ggml.model` = `gemma4`): all
  tokens as vocabulary, the control tokens (3) and user-defined tokens (4) - exactly the 24
  `added_tokens` - as added tokens, the byte tokens (6) checked as `<0xHH>`, the merges as
  "a b"; a byte token that is not exactly `<0xHH>` (the form that the decoder
  reads as a byte) is rejected (Codex review). For the 26B and 31B, tokens and merges are equal to those from `tokenizer.json`; the 12B
  carries the corrected `tokenizer.json` from `43c9d01` (the "glitch tokens": 239 merges
  fewer, otherwise equal). llama.cpp itself encodes differently - it cuts the text before the BPE
  at line breaks and also recognises the user-defined tokens inside the text; we stay with
  the pipeline of transformers. All 3197 cases of `gemma4-tokens` are equal with all three
  files (none changes because of the missing merges); `gemma4-tokens/12b` checks
  one text from each missing merge (232 of the 239 give different ids there than the old
  file). `tokenizer.gguf` (`make_reference_d6d.py gemma4-tokenizer-gguf`, gitignored, 16 MB)
  carries the metadata of the 26B file without its tensors - so the tokenizer from GGUF also runs
  on computers without the 27 GB.
- *What Q8_0 from the file is:* `llama-quantize` from the BF16 conversion. Every weight
  of all three files - matrices and experts in Q8_0, router, norms, scales and
  layer scalars in F32 - is byte-identical to Q8_0 when loading from the folder (`SameWeights`,
  on the RTX computer against the folders from D6b). Only different are the
  embedding rows (in the file Q8_0, in the folder BF16) and the epsilon of the norms (float32:
  9.99999997e-7 instead of 1e-6 - transformers adds it the same way; with exactly 1e-6 the logits
  of the tiny model from BF16 GGUF are bit-identical to those of the folder, cross-checked). The
  Q4_0 files come from the QAT checkpoints (`*-qat-q4_0-unquantized`), so from different
  weights: no comparison with the reference, only the client (12B).
- *Accuracy (Q8_0 from GGUF against transformers in float32, RTX computer):* 31B states
  >= 0.9966, logits >= 0.9984, largest error 2.0. 26B-A4B in cases 1..3 states
  >= 0.9786, logits >= 0.9964; in the raw-text case 0 states 0.955 and logits 0.9953 (from the
  folder 0.933 and 0.994) - with the expert choice of the reference all cases >= 0.996 / 0.9994
  as in D6b. 12B in cases 1..3 states >= 0.9933, logits >= 0.9979; in the raw-text case 0
  states 0.946, logits 0.9854, largest error 6.9 (from the folder 0.988, 0.9906 and 4.1):
  the case in which the instruct model runs into loops on prose, and here only the
  Q8_0 embeddings change anything - for the GGUF its own thresholds there, checked only where the comparison
  with the folder has shown it (otherwise SKIP). Greedy equal everywhere where the
  reference was sure.
- *Loading:* 26B-A4B 19 s, 31B 25 s, 12B 8 s (from safetensors in Q8_0: 36, 53 and 23 s; the
  file supplies the blocks, nothing is quantized).
- *Client* (`TNativeLlmClient.CreateFromGguf`, from the file only: model, tokenizer,
  template): 26B-A4B Q8_0 loads in 22 s, answers "Paris" in 1.1 s, calls `get_weather` with
  `{"city": "Berlin"}` and replies with "17°C with rain"; 12B Q4_0 (QAT) loads in 5 s
  and answers likewise. `suppress_tokens` of the 12B (`<image|>`, `<audio|>`) are not yet applied by the client
  (backlog).
- *Tests:* `test.infer.qwen3`: `Gemma4TinyGguf` (both tiny models as BF16 and Q8_0: the
  settings and layers of the folder, the rotating pairs, the logits, every state, the
  bytes of every weight, Q8_0 against Q8_0 when loading with the same expert choice),
  `Gemma4GgufRefused` (twelve damaged files, each at its own check; a head
  of 44 keeps its 15 pairs),
  `Gemma4GgufCheckpoints` (the three Q8_0 files against the references from D6b, for the 26B-A4B
  with the expert choice of the reference, and against the folders); `test.infer.gemma4`:
  `Gemma4GgufTokenizer`, `Gemma4GgufChat`, in `Gemma4TokenizerPipeline` a small
  tokenizer from GGUF, two wrong byte tokens and a GGUF tokenizer of another kind rejected.
  The tiny GGUFs (4.9 MiB) are written by `make_reference_d6d.py
  tiny-gemma4-gguf` after the model of the converter.
- *Runs:* RTX computer FPC 16,171, Delphi 13 16,171, Delphi 7 5,863 (the large models only
  64 bit; the first Delphi 7 run found that `Gemma4GgufTokenizer` wanted to map the 26 GB file even under
  32 bit - there it now checks only `tokenizer.gguf`) - all green; Mac M2
  Infer 8,019, LLM 730 green (without the weights); on the WSL of this computer only small things (the
  generators, the tokenizer class), large models do not fit into memory here.
- *Review:* Claude finders and Codex in four rounds. Round 1: Codex found the rounding of the
  rotating pairs (see above), the finder the too loosely checked byte tokens and the multiply
  read `sliding_window` (both fixed) and asked for a justification of the
  12B thresholds. Round 2: Codex found that `<0X41>` got through and the weight comparison left out the
  norms (`SameWeights` now checks every weight), both demanded a test for the
  rounding (`rope44.gguf`) and for wrong tokenizers; the loose thresholds of the 12B have since applied
  only after the comparison with the folder. Round 3: the finder wanted a merge-rank test
  (`' ab'`), Codex without findings. Round 4 (the 32-bit correction): both only the SKIP message
  (adjusted).

**D6b done (2026-11-12): the published Gemma 4 checkpoints on the CPU.**
`google/gemma-4-26B-A4B-it` (revision `4d7ae49…`, MoE: 30 layers, 128 experts, 8 of them per
token), `gemma-4-31B-it` (`842da37…`, dense: 60 layers, hidden 5376) and `gemma-4-12B-it`
(`707f0a3…`, dense: 48 layers) from their safetensors in Q8_0, against transformers 5.19 in
float32. The computation is the one from D6a; only the layout of the 12B is new. Only on the
RTX computer.

- *12B:* `Gemma4UnifiedForConditionalGeneration`, `model_type` `gemma4_unified`
  (`modeling_gemma4_unified.py`): the layout of `gemma4`, the text model a dense Gemma 4
  (the same layers, norms, layer scalar, K=V in the full layers) - `TGemma4UnifiedModel`
  with its own chat family (template and parser of Gemma 4, `tokenizer.json` and
  `chat_template.jinja` are the same). Newly rejected: `use_double_wide_mlp` (all three
  models have it off).
- *Reference* (`make_reference_d6b.py`, on the RTX computer, 16 threads): four prompts as with
  Qwen3.5 (raw text, German, code, a chat turn with template, thinking off), each with the ids, the
  logits of the last position, the last row of each state, 24 greedy tokens. The model
  is loaded in BF16, each matrix is taken to float32 only in the product (`upcast_gemma`):
  Linear, the embedding matrix with its scale (loading in BF16 rounds sqrt(hidden), for the 31B
  73.32 to 73.5), the experts (`Gemma4TextExperts` takes its 3D tensors slice by slice,
  which the Linear patch does not catch); the remaining parameters of the text model in their
  stored type from the files, the buffers in float32. Proof: the tiny models from D6a
  (with and without experts) and the real 12B (48 GB in float32) give the same bits
  on both loading paths; an expert computation in BF16 shows up in the comparison.
- *`<bos>`:* The tokenizer of Gemma 4 sets none (its `post_processor` is empty), only the
  chat template writes it. The first run had the raw texts without `<bos>` and looped on the 31B
  (“France is France is …”, “LLLL…”), while the chat case was right - a
  Fable reviewer found the cause, Codex and a look at `src/models/gemma4.cpp` of llama.cpp ruled out
  a computation error. Now the generator puts `<bos>` in front itself.
- *The instruct models on raw text:* even with `<bos>` the 12B and 26B-A4B answer the
  prose beginnings in loops or with a thought channel of their own (12B: “athought …
  <|channel>thought … The capital of France is **Paris**”), code and chat are clean; the
  31B continues the raw text sensibly. Real behaviour (the same computation in float32), the
  cases stay as reference - what is compared is what transformers computes; where the reference
  itself decided narrowly, greedy may differ.
- *Accuracy (Q8_0, CPU, 22 threads):*
  - 31B: states >= 0.997, logits >= 0.9986, largest error 1.8, greedy the same everywhere.
  - 12B: states >= 0.988, logits >= 0.9906 and largest error 4.1 in raw-text case 0 (the
    chat case 0.9995), greedy the same except at steps where the reference was unsure.
  - 26B-A4B: logits >= 0.992, states >= 0.98 - except in raw-text case 0, where from layer 24
    they fall to 0.933 (largest error 10.5); the chat case 0.996. Shown that it is
    the choice among 128 experts that Q8_0 tips at narrow spots: The reference records the
    choice of the router of transformers (`route_ids`, `route_weights` per layer and token),
    the test plays it back (`TDecoderRouteTape.Add`, new) - then all four cases are at
    states >= 0.996 and logits >= 0.9994 (case 0: 0.9959 and 0.9994), and our own choice
    would differ for 7 to 11 % of the routed tokens, always at a router margin of
    at most 0.17 (logits).
  - Loading in Q8_0: 26B-A4B 36 s, 31B 53 s, 12B 23 s; prefill of 26 tokens 1.1 s (26B-A4B)
    to 4.2 s (31B).
- *Tests:* `TTestInferQwen3.Gemma4Checkpoints` (all three models: shape, every state of the
  last row, logits, greedy; thresholds per model according to the measurements, its own for the raw-text case
  0; for the 26B-A4B additionally `Gemma4RoutesReplayed` with the expert choice of the reference;
  `CheckLastRows` takes a first case for this),
  `TTestInferGemma4.Gemma4CheckpointChat` (26B-A4B behind `ILlmClient` on the CPU: “Paris”
  in 1.7 s, a call `get_weather` with `{"city": "Berlin"}`, the answer “17°C with rain”,
  with thinking a reasoning and “391” - 310 tokens in a minute), in `Gemma4Refused` the
  layout `gemma4_unified` with the tiny model (the same states) and the rejected
  double-wide MLP, in `Gemma4RequestOptions` the family. As with the 27B only where the
  weights are, not under `LAI_REQUIRE_MODEL`; the references (5.5, 9.2 and 7.0 MiB)
  are in the repo.
- *Counterproof:* four injected faults (unified reads `config.json` at the top instead of
  `text_config`, the double-wide MLP accepted, `gemma4_unified` not registered,
  no chat family for it) - all fail.
- *Incidentally:* `CheckLastRows` takes a first case (`aFirst`) and now also checks that
  states and logits are finite (`NonFinite = 0`); `TDecoderRouteTape.Add` is public
  (the router of a reference, handed to this engine).
- *Runs:* RTX computer FPC 13,834, Delphi 13 13,834, Delphi 7 5,673 (the large models only
  64 bit) - all green; Mac M2 Infer 7,786, LLM 730 green (without the weights); on the WSL
  of this machine only the affected classes (2,649 green), the full run does not fit here
  into memory.
- *Review:* Claude finder and Codex in three rounds. Round 1: Codex without finding; the finder
  wanted thresholds per case instead of one for all (done: its own for raw-text case 0) and
  a proof that the deviation of the 26B-A4B is the expert choice (done:
  `Gemma4RoutesReplayed`). Round 2: Codex found that `NonFinite` was not checked (added in
  both procedures), the finder the missing size check of `route_weights`
  (added). Round 3: without finding.

**D7h done (2026-11-12): Qwen3.8 as a chat model.** Qwen3.8 has the model class of
Qwen3.5 (`qwen3_5`), but its own chat template and its own `response_template` in
`tokenizer_config.json` (revision `3756181…`). Both rebuilt, no code taken over. The
GGUF files from `ggml-org` carry byte-for-byte the same template (`tokenizer.chat_template`,
SHA-256 checked).

- *Template* (`TQwen38ChatTemplate`, a variant of `TQwen35ChatTemplate`):
  - Thinking is on unless a request turns it off.
  - With thinking, the system turn begins with the reasoning-effort instruction: `xhigh`
    (the default, also for `''`) and `low` have one text each, `medium` none. Any other
    value is rejected as in transformers; without thinking the effort is not read.
  - A system turn with only tools, system text or this instruction (Qwen3.5 writes an empty turn for
    an empty system message).
  - `preserve_thinking` (default on): every assistant turn gets its `<think>` block,
    not only the ones after the last user question.
  - A `</think>` in the content stays text; the reasoning comes only from `Reasoning`.
  - Argument values: a string raw, everything else as `tojson` (`true`, `null`, `100000.0`;
    Qwen3.5 writes Python's `str()`). `""` as arguments writes nothing.
  - The `{% generation %}` markers output nothing.
  - New for all templates: `DefaultPreserveThinking` (false except for Qwen3.8);
    `Encode`/`Render` and `NativeChatPrompt` take it as the default of `preserve_thinking`.
- *Choice of the template:* `TChatTemplate.Recognizes` says whether a template text is its
  own; Qwen3.8 recognizes its own by four features (`reasoning_effort`, `'xhigh'`,
  `preserve_thinking`, `<function=`; Qwen3.5 does not have the first three, gpt-oss no
  xhigh). Several families may be registered for one model class: `NativeFamilyForTemplate` takes the first whose template
  recognizes the text, otherwise the first. The client reads the text from `chat_template.jinja`, otherwise
  from `tokenizer_config.json` (a string, or from a list the one with the name
  `default`; `NativeChatTemplateOfFolder`), for GGUF from `tokenizer.chat_template`.
  An unknown template gives the family of the model class, as before.
- *Parser* (`TQwen38OutputParser`, derived from the parser of Qwen3.5): how the
  `response_template` of the model reads an answer, a `<tool_call>` also ends the
  reasoning (the model left out `</think>`) and a call before it (it left out `</tool_call>`;
  the block is parsed as it stands, a broken one stays text without an invented end tag).
  A value may end without `</parameter>`, before the next `<parameter=` or before
  `</function>` (`ParseQwen35ToolCall` with `aOpenEnd`); a `</parameter>` behind the
  next parameter then no longer ends it. The layout stays strict: text that the
  parser of the model would skip over turns the block into text. It still types the values by the
  schema as in D7c - in all cases of the reference the same as the typing of
  transformers.
- *Reference* (`make_reference_d7h.py`, WSL aarch64, transformers 5.19.0):
  - `qwen38-chat`: the 71 conversations of `qwen35-chat` with the defaults of Qwen3.8, 52
    of its own (every effort with thinking on, off and without a value, with and without system text or
    tools, a rejected effort, `preserve_thinking`, `</think>` in the content, argument values,
    `""` as arguments) and the 134 schemas: 257 cases, 12 rejected. The tokenizer of
    Qwen3.8 is that of Qwen3.5 with seven appended audio tokens (checked); no id of the
    reference is one of them, the tests use the tokenizer of Qwen3.5.
  - `qwen38-parse`: 31 answers with their prompt as ids and what `parse_response` of
    transformers makes of them with the `response_template` (reasoning, content, calls with
    the values typed by the schema).
  - Deliberately left out: an empty `reasoning_effort` (transformers rejects it, for us
    an empty string is no value, as with all families) and a float with more than 15
    digits in the arguments (transformers rounds it, the rebuild keeps it literally -
    see the addendum to D7c).
- *Tests* (`TTestInferQwen38Chat` in `test.infer.qwen35chat`):
  - The template rejects the 12 cases that transformers rejects; the other 245 are
    identical in text and, except for the 12 with a control token as a literal in the text, identical in ids.
  - The parser gives reasoning, content and calls as `parse_response` does in all 31 cases.
  - The rules: defaults, recognizing the two templates (each of the four features needed), the
    choice of the family where a folder has its template, the options of a request.
  - The client with Qwen3.8-27B (Q4_K_M) on CUDA and Vulkan (`CheckQwen38Client`, in
    `Qwen38OnDevice`): template and parser according to the file, with thinking and effort `low`
    reasoning and then 391 (about 2 s), without thinking “Paris”, a call `get_weather` with
    `{"city": "Berlin"}`, the answer with the result (the reasoning before the call
    returned).
- *Counterproof:* 29 injected faults, all fail: in the template the effort (missing, wrong
  text, unchecked, also without thinking, not before the tools), the system turn (empty as with
  Qwen3.5, without effort), `</think>` in the content split, `preserve_thinking` skipped,
  arguments as `str()`, `""` rejected, both defaults off, `Recognizes` with one
  feature fewer or for everything, `Render` without the default; in the parser the call in the
  reasoning, no call before the next one, an invented end tag, the open value end (off,
  past the next parameter, one character swallowed); the choice of the family, both
  forms of `tokenizer_config.json`, the default of `preserve_thinking` in the request
  and in the prompt; for Qwen3.5 the split at `</think>` and the empty system turn.
- *Review:* Claude finder and Codex in three rounds. Taken over:
  - the open value end of the `response_template` (Codex);
  - along with it the whitespace at the end of an open last value (Codex);
  - `Recognizes` with individual features instead of a fixed piece of text;
  - docs for `ChatTemplateOptions` (without the default of `preserve_thinking`) and for
    `NativeChatTemplateOfFolder`;
  - a flag instead of the freed client in the device tests.

  Deliberately left:
  - A `</function>` in the middle of an open value turns the block into text (strict layout,
    the parser of the model would skip over the rest).
  - An empty `<tool_call>` directly before another one stays text.
- *Runs:* RTX computer FPC and Delphi 13 10574 assertions each (with Qwen3.8-27B and the client
  on CUDA and Vulkan), Delphi 7 5651 (32 bit, without the 27B model); Mac M2 Infer 7359 and
  LLM 730 (MoltenVK). In WSL only the affected classes (Qwen3.5 and Qwen3.8 chat, 229):
  the full run aborted twice because the laptop was just short of memory (the WSL VM
  restarted), no test failure; the full FPC suite ran on the Mac instead.
- *Incidentally:* `PythonStrip` is now in the interface of `mormot.ai.infer.chat`. For
  the choice of the family there is its own name `NativeFamilyForTemplate` instead of an overload of `NativeFamily`:
  Delphi 7 does not resolve a `nil` call of the overload.

**D7g done (2026-11-11): Qwen3.8-27B.** The model (`Qwen/Qwen3.8-27B`, revision
`3756181…`, `model_type` `qwen3_5`) is Qwen3.5 in large: 64 layers (16 × three Gated DeltaNet
and one full attention), hidden 5120, full attention with 24 heads of width 256 on 4
KV heads, DeltaNet with 16 key to 48 value heads, untied head. No new computation:
read from `ggml-org/Qwen3.8-27B-GGUF` (revision `8ccda14…`, converted from the same
checkpoint revision, `.src_sha`), where the value heads are tiled (D7f). Only
on the RTX computer (96 GB, RTX 5090).

- *The files:* Q8_0 (28.6 GB, everything Q8_0 except norms and small DeltaNet parts) and Q4_K_M
  (19.4 GB: Q4_K only in FFN and embedding, otherwise Q8_0); both without the MTP layer (it lies there
  in a file of its own). `output_gate_type: "swish"` in `config.json` is not read by transformers
  5.19 (nor by the current main branch): the output gate of the full attention
  stays sigmoid, the gated norm of the DeltaNet layers computes with silu (swish) anyway.
- *Reference:* `make_reference_d7.py qwen38-27b` on the RTX computer (the same four prompts
  as `qwen35-0.8b`; the chat case with `enable_thinking` false). Loaded in float32 the
  model would need 110 GB; therefore the BF16 matrices stay BF16 and are taken to
  float32 only in their product (exact), everything else from the files in its stored type to
  float32 (the checkpoint of 0.8B keeps `A_log` and the gated norm in F32, which a
  BF16 load would round - found this way on the first attempt). Counterproof: Qwen3.5-0.8B on
  this path (`LAI_QWEN35_UPCAST=1`) gives the same bits as the float32 loading path. One hour
  with one thread, about 60 GB RAM. Answers of the reference: “Paris.”, code, “391”.
- *Accuracy:* Q8_0 on the CPU states >= 0.9983, logits >= 0.9987 (text 0.9999),
  largest error 0.72; on CUDA and Vulkan (float activations) text 0.99998, chat 0.9993.
  Q4_K_M in the text >= 0.997, in the chat case 0.967 on the CPU and 0.9695 on both devices
  (largest error 4.4 to 4.6), greedy still the same there: the error of the Q4_K weights -
  three computation paths with different activations land on the same value.
- *Speed (RTX 5090, 200 tokens prompt, 32 new, `llm-bench`):* Q4_K_M on CUDA prefill 530
  tokens/s, decode 31.5 tokens/s, on Vulkan 560 and 39.4 (18.7 GB); Q8_0 on CUDA 552 and
  35.9 (27.5 GB, fits on the 32 GB card). That Q8_0 decodes faster on CUDA than
  Q4_K_M and Vulkan faster than CUDA points to the Q4_K kernel of CUDA (backlog). On the
  CPU (22 threads) about 0.65 s per token in Q8_0, 0.5 s in Q4_K_M.
- *Tests:* `TTestInferQwen35.Qwen38Gguf` (CPU, both files: shape of the model, every state
  of the last row, logits, greedy), `Qwen38OnDevice` in `TTestInferCuda` and
  `TTestInferVulkan` (both files on the device: logits of the last row, greedy; the
  shared part `CheckDeviceCases` in `test.infer.qwen3`). As with the 30B model only where
  the files are, not under `LAI_REQUIRE_MODEL`; the reference (`qwen38-27b`, 9 MiB)
  is in the repo.
- *Chat:* The template of Qwen3.8 is a different one from that of Qwen3.5 (thinking on by default,
  reasoning effort xhigh/medium/low as an instruction in the system turn, `preserve_thinking`);
  `TNativeLlmClient` took the Qwen3.5 template until then. Done in D7h (above).
- *Incidentally:* `demos/infer/llm-bench` no longer built since D7a (`Rope` without `aRotDim`, no
  `DeltaRule` in the timing backend) and did not know Qwen3.5 and Gemma 4.
- *Counterproof:* `LinGroup` without the tiled order - on the CPU wrong from layer 0
  (535 errors), on CUDA and Vulkan logits cosine 0.78.
- *Review:* Claude finder and Codex without finding. Notes of the finder deliberately left: the
  reference is looked for before the files (it is in the repo, as with the other real
  models), greedy without stop ids (as `CheckLastRows`; only the tokens of the
  reference are compared), `output_gate_type` (above).
- *Runs:* RTX computer FPC and Delphi 13 10490 assertions each (with Qwen3.8-27B on CPU,
  CUDA and Vulkan), Delphi 7 5595 (32 bit: the 27B model skipped); WSL Infer 7237 and
  LLM 741 (Lavapipe); Mac M2 Infer 7303 and LLM 730 (MoltenVK).

**D7f done (2026-11-11): Qwen3.5 from GGUF.** `TQwen35Model.CreateFromGguf` reads the
architecture `qwen35` as the converter of llama.cpp writes it (looked up in
`conversion/qwen.py` and `src/models/qwen35.cpp`, commit `956591f…`, no code taken over);
checked with tiny GGUFs and with `ggml-org/Qwen3.5-0.8B-GGUF` (revision `807dfd9…`, Q8_0 and
Q4_0, converted from the same checkpoint revision `2fc0636` as our safetensors).

- *What the converter changes:* It converts BF16 to float32 before any change; the norms stand
  as `1 + weight` in the file (except `linear_attn.norm`), `A_log` as `-exp(A_log)` (`ssm_a`),
  `conv1d` without the middle dimension, `dt_bias` as `ssm_dt.bias`. The loader takes the values
  as they stand: with BF16 weights the logits are those of the folder within 6e-7.
- *Value heads in tiled order:* If there are more value than key heads, the
  converter reorders them (`_LinearAttentionVReorderBase`): head h then reads key head `h mod kh`
  instead of `h div (vh / kh)`. Instead of sorting back on load (the columns of `ssm_out` in
  groups of 128 did not work for K-quants with blocks of 256), `DeltaRule` gets a
  parameter `aGroup`: key head = `(h div aGroup) mod kh` - `vh / kh` as before, 1 tiled
  (`TDecoderConfig.LinTiled`, `TDecoderModel.LinGroup`). Everything else per value head (V channels,
  z, beta, decay, `dt_bias`, A, `ssm_out`) stands in the file in the same order. On
  the CPU, in `deltanet.cu` and in `deltarule.comp`. Qwen3.5-0.8B has 16/16 heads (nothing
  reordered), Qwen3.8-27B 16/48.
- *What the file otherwise carries:* behind the model the layers of the multi-token prediction
  (`nextn_predict_layers`, one in the Q8_0 file, none in the Q4_0 file) - not
  computed and not counted; the layer kinds from `attention.recurrent_layers` or
  `full_attention_interval`; the DeltaNet shapes from `ssm.*` (value width = `inner_size /
  time_step_rank`: llama.cpp itself takes the key width there). `ssm_alpha` and `ssm_beta`
  are present quantized (the folder path keeps them in F32). Rejected: a RoPE scaling, a
  window, weights in a Hadamard basis (`prism.*`), no whole value heads, an
  odd rotation width, an `ssm_a` that is not negative and finite (a file with
  `A_log` itself would let the state grow instead of decay).
- *Tokenizer:* `tokenizer.ggml.pre` `qwen35` is the Qwen3.5 regex with NFC; the file carries 7
  more control tokens than `tokenizer.json` (`<|audio_start|>` .. `<|audio_pad|>` from
  `added_tokens_decoder` of `tokenizer_config.json`, as transformers loads them); all 3181
  cases of `qwen35-tokens` the same. `TNativeLlmClient.CreateFromGguf` answers, calls tools
  and takes the next question from the reset point (17 tokens).
- *Accuracy (Qwen3.5-0.8B against transformers, WSL on aarch64 and RTX computer):* Q8_0
  states and logits cosine >= 0.998, greedy the same where the reference was sure (like Q8_0
  on loading); Q4_0 in cases 0..2 states >= 0.960, logits >= 0.980 - in the chat case
  (25 tokens) only 0.64, exactly like Q4_0 on loading from the folder (0.66): the error of Q4_0
  at 0.8B, not of the file.
- *Tests:* `test.infer.qwen35`: `TinyGguf` (both tiny models as BF16 and Q8_0, the
  text layout tiled: settings of the folder, every reference case, Q8_0 close to F32),
  `GgufRefused` (ten damaged files, each at its own check), `Qwen35Gguf` (the
  real files); `test.infer.qwen35chat`: `Qwen35GgufTokenizer`, `Qwen35GgufChat`;
  `DeltaRuleMatchesReference` (CPU, with tiled cases against a naive computation of its own),
  `DeltaNetOpsMatchCpu` (CUDA) and `DeltaRuleMatchesCpu` (Vulkan) each with one tiled
  case, `Qwen35MatchesCpu` on both devices with the text layout from GGUF (BF16, Q8_0).
  The tiny GGUFs are written by `make_reference_d7.py tiny-qwen35-gguf` after the model of the
  converter.
- *Counterproof:* 22 injected faults, all fail - 21 under WSL (Lavapipe): the
  CPU delta rule without `aGroup`, `LinGroup` never tiled, `LinTiled` not set, the norms
  +1 once more, `ssm_a` taken as `A_log`, the MTP layers computed or counted,
  `recurrent_layers` skipped, `prism.*`, a wrong `inner_size`, a RoPE scaling
  and a positive `ssm_a` accepted, the value width as key width, the whole head width
  rotated, always tied head, the untied head (`output.weight`) not counted,
  the weight type taken from Q of layer 0 (a DeltaNet layer has none), the pre-tokenizer without NFC or as qwen2, `deltarule.comp` without `group`,
  the push with grouped mapping; one on the RTX computer: `deltarule` in `deltanet.cu`
  without `group`.
- *Review:* Claude finder and Codex in two rounds. Round 1: Codex without finding, the finder found: an
  `ssm_a` that still contains `A_log` would run through wrong without an error - now rejected (with a
  damaged file and counterproof); a wrong comment in the CUDA test. Note: `DeltaRule`
  has one more parameter, a backend of its own outside this repo must follow.
  Round 2 (the corrections): both without finding.
- *Runs:* RTX computer FPC and Delphi 13 9341 assertions each, Delphi 7 5593 (all models,
  CUDA and Vulkan); WSL Infer 7233 and LLM 741 (Lavapipe); Mac M2 Infer 7299 and LLM 730
  (MoltenVK). On the RTX computer the client answers from the Q8_0 file on the CPU in
  194 ms, the next question in 248 ms.

**D7e2 done (2026-10-25): Qwen3.5 on Vulkan.** `TQwen3Vulkan` accepts Qwen3.5 as
`TQwen3Cuda` since D7e1.

- *Shaders* (`tools/vk/`): `dnconv.comp`, `dnprep.comp`, `deltarule.comp`, `gatednorm.comp`,
  `splitgate.comp`, `gatemul.comp` - the shapes of the CUDA kernels. `deltarule.comp` holds one
  column of S in 32 invocations of eight values each over all tokens of the chunk; the two
  sums per token run through shared memory (no subgroups: every device takes it).
  `qkrope.comp` gets `Rot` in the push; in the build with half-float cache (`-DKVF16`, two values per
  word) each word is made from its two positions, each rotated or passed through on its own -
  so `rot / 2` may also be odd (Codex review: the first version packed pairs per half
  and then shifted them).
- *Device:* `RecordDeltaNet` (the four projections next to each other without a barrier, then
  convolution, preparation, delta rule, gated norm, output); the states per
  DeltaNet layer zeroed in the batch of the first chunk; the KV cache only for the
  attention layers; `SaveStates`/`LoadStates` as a batch of copies of their own under `GpuLock`;
  `Reuse` takes `Usable`, `CheckPart` at the entry. Flash and decode attention stay off at
  head dimension 256 (they take at most 128); `attention.comp` computes.
- *Accuracy:* Qwen3.5-0.8B in F32 against transformers: cosine 0.99999999999, all
  greedy tokens the same - on the RTX 5090 (NVIDIA driver) and the M2 (MoltenVK).
- *Speed (RTX 5090, Qwen3.5-0.8B):*

  | | Prefill 512 | Decode |
  |---|---|---|
  | Vulkan F32 | 43.0 ms | 4.09 ms/token |
  | Vulkan Q8_0 | 42.0 ms | 3.14 ms/token |
  | CUDA Q8_0 (D7e1) | 42.3 ms | 2.47 ms/token |

  With 2000 tokens prompt: prefill 167 ms, decode 2.76 ms/token. CUDA starts a
  decode step as a graph, Vulkan as a batch. On the M2: “Paris” in 132 ms, the next
  question in 139 ms.
- *Tests* (`test.infer.vulkan`): `DeltaRuleMatchesCpu` (`deltarule.comp` against
  `TInferCpuBackend.DeltaRule`, key dim 16, 48, 128, 256), `Qwen35MatchesCpu` (as on
  CUDA, without graphs: two contexts bit-identical; plus - also on CUDA - the text layout with 6
  rotated values per head and half-float cache), `Qwen35OnDevice` (skipped on a
  CPU implementation such as Lavapipe).
- *Counterproof:* 25 injected faults under WSL (Lavapipe), all fail - in `dnconv`
  weight, shifting, silu; in `dnprep` L2 norm, scale, -exp(A_log), beta; in `deltarule`
  decay, beta, key head, writing back, the sum over 16 instead of 32 invocations (only
  caught with `DeltaRuleMatchesCpu`: the tiny models have key dim 16); `gatednorm` without z;
  `qkrope` the whole head rotated, the last value of the portion not rotated, the old
  pair version of the F16 branch; `splitgate` swapped; `gatemul` without sigmoid; in the device
  no zeroing, no loading and no saving of the reset points, `Reuse` with `Common`, `Rot`
  over the whole head, `fStateOk` never set, no output gate.
- *Review:* Claude finder and Codex in two rounds. Fixed: the F16 branch of `qkrope.comp`
  with odd `rot / 2` (see above, with test case and counterproof of the old version); the
  zeroing of the states reserved space in the batch for all layers at once, the first norm
  after it none at all (now per layer and before the norm); the temp folder of the new test case
  does not stay behind on an exception.
- *Runs:* RTX computer FPC and Delphi 13 8586 assertions each, Delphi 7 5338 (Vulkan also in the
  32-bit process: tiny Qwen3.5 against the CPU); WSL Infer 6582 and LLM 741 (Lavapipe); Mac M2
  Infer 6628 and LLM 730 (MoltenVK, with Qwen3.5-0.8B).

**D7e1 done (2026-10-25): Qwen3.5 on CUDA.** `TQwen3Cuda` accepts Qwen3.5: the Gated
DeltaNet layers, the output gate of the full attention and the partial RoPE.

- *Kernels* (`tools/cuda/deltanet.cu`, new module `PTX_DELTANET`): `dnconv` (the causal
  convolution one thread per channel, its last inputs in registers, then silu), `dnprep`
  (per row and head: Q and K L2-normalized, Q times dk^-0.5; per value head beta, the decay
  and silu(z)), `deltarule` (per value head and column j of S one warp - the row S[j]
  stays in the registers of the 32 lanes over all tokens of the chunk, the dot products by
  shuffle), `gatednorm` (RMSNorm per value head times silu(z)), `splitgate` and `gatemul` (the
  query projection carries query and gate per head; then attention times sigmoid(gate)).
  `qkrope` gets `rot`: only the rotated portion of a head rotates (64 of 256 for
  Qwen3.5-0.8B), the rest passes through normed. Computing in float like the other kernels.
- *State on the device:* per DeltaNet layer convolution and S as buffers of the context,
  zeroed when a sequence begins (outside the CUDA graph: otherwise it would replay the zeroing
  at every step); the KV cache only for the attention layers. A decode step
  stays one graph.
- *Reset points:* `TDecoderCheckpoint` now carries length and slot, the copies lie per
  slot; `TDecoderContext.SaveStates`/`LoadStates` are virtual, `TQwen3CuContext` copies on
  the device (on the stream, in sequence with the kernels). `TDecoderModel.Forward` also splits for
  a device context before every turn token; `CheckPart` (state after an error, splitting
  like a fresh pass) is a method of the context, which the device calls itself at its entry.
  `Reuse` of the device takes `Usable`.
- *Accuracy:* Qwen3.5-0.8B in F32 on the RTX 5090 against transformers: logits with cosine
  0.99999999999 and max. 5e-5, all greedy tokens of the four cases the same (the CPU: 4e-5).
- *Speed (RTX 5090, Qwen3.5-0.8B, 22 threads of the CPU for comparison):*

  | | Prefill 512 | Decode |
  |---|---|---|
  | CPU F32 | 1108 ms | 83.6 ms/token |
  | CPU Q8_0 | 1801 ms | 37.2 ms/token |
  | CUDA F32 | 44.6 ms | 3.47 ms/token |
  | CUDA Q8_0 | 42.3 ms | 2.47 ms/token (405 tokens/s) |

  With 2000 tokens prompt: prefill 172 ms, decode 2.44 ms/token. The chunk form of the
  delta rule is not needed here either.
- *Tests* (`test.infer.cuda`): `DeltaNetOpsMatchCpu` (every kernel against the CPU, key dim 16,
  48, 128 and 256, kernel 1, 3 and 4), `OpsMatchCpu` with partial RoPE, `Qwen35MatchesCpu`
  (tiny Qwen3.5 in F32, with half-float cache, in Q8_0 and in the text layout; a prompt over two
  chunks, decode steps as a graph bit-identical to single starts, reset points on the
  device: branching and return bit-identical to a fresh device context),
  `Qwen35OnDevice` (Qwen3.5-0.8B against transformers, then through `TNativeLlmClient` on the
  device: “Paris” in 27 ms, the next question “Berlin” with 17 tokens from the reset point and
  the same as without cache, the call of `get_weather`; the backend computes nothing itself in doing so).
  Not tested: a chunk that fails on the device in the middle of the layers (there is no
  state callback there with which a test could force it).
- *Counterproof:* 24 injected faults on the RTX computer, all fail - in `dnconv`
  weight, shifting, silu; in `dnprep` L2 norm, scale, -exp(A_log), beta; in `deltarule`
  decay, beta, key head of the value head, writing back; `gatednorm` without z; `qkrope` the
  whole head rotated or without the rest; `splitgate` swapped; `gatemul` without sigmoid; in
  the device no zeroing, no loading and no saving of the reset points, `Reuse` with `Common`,
  `rot` over the whole head, cos/sin over the whole head, `fStateOk` never set, the state of another
  layer.
- *Review:* Claude finder and Codex in two rounds. Fixed: A direct call of
  `TQwen3Cuda.Forward` bypassed the check of the state after an error and the splitting of
  D7d (now `TDecoderContext.CheckPart` at the entry of the device); a failed creation of the
  state buffers left the context incomplete (`Prepare` creates every missing one). In the
  second round both without finding.
- *Runs:* RTX computer FPC and Delphi 13 8425 assertions each, Delphi 7 5229 (without CUDA: a
  32-bit process does not load the driver); WSL Infer 6473 and LLM 741; Mac M2 Infer 6030 and
  LLM 730.

**D7d done (2026-10-25): reset points of the Qwen3.5 state.** A context with
DeltaNet layers held its state only for the whole sequence (D7a: back only to 0 or
stay). In chat the prompt cache never helped with that: The next request of a conversation
writes the last assistant turn without its `<think>` block, so the common beginning ends
in the middle of the sequence - Qwen3.5 recomputed the whole history every time.

- *Reset points* (`TDecoderContext.CheckpointId`, `MaxCheckpoints`, `Checkpoints`): Before
  every token with the id `CheckpointId` the context stores a copy of its states
  (convolution inputs and delta-rule matrices of all DeltaNet layers), the last
  `MaxCheckpoints` (default `DECODER_CHECKPOINTS` = 4, for Qwen3.5-0.8B about 19 MiB each).
  `Forward` computes the tokens in parts up to before every such token; it does not split
  with `aOnState` (states of a pass), for embedding rows, on a device and without
  `CheckpointId` or `MaxCheckpoints`. What a later part would reject (ids, length,
  head), `Forward` rejects before the first part; if a part fails in the layers,
  `Length` stands at the beginning of this part - from the second part on a reset point, if one
  was kept there (see *Bit-identical*).
- *Back* (`Restorable`, `Truncate`, `Usable`): The reset points are now also
  restorable; `Truncate` copies the state back and forgets the later points;
  `Usable` (and with it `Reuse` and the prompt cache of the client) takes the common beginning,
  otherwise the last reset point before its end, otherwise 0 - not a point exactly at the end:
  There the new prompt replaces the turn token. `Reset` forgets all; their buffers
  stay allocated for the next ones, so a context in the prompt cache holds up to four copies.
- *Bit-identical:* How `Forward` splits depends only on the ids - and on the calls
  in which the tokens came. The context therefore keeps a reset point only if every
  part before it began at 0 or at a turn token and none carried one inside - this is how
  a fresh pass splits as well. After a prompt in two calls whose first ended in the middle of the
  turn, and after tokens generated token by token, no more points are made until
  the context goes back to one or starts anew; so in a tool loop they do not
  displace the usable ones either. A different `CheckpointId` discards all. `Usable` takes a
  point only where the cache holds the turn token and the new prompt still matches after it -
  not exactly at the end of the common beginning, where the new prompt replaces the turn token, and
  not where after a `Truncate` a different token came. Then a fresh context with
  the same `CheckpointId` before it splits exactly the same way, and the logits are bit-identical to a
  recomputation, on every backend. In chat the next question starts from the point before the
  last answer in the history and computes the rest in one call; a tool loop
  continues from `Length` (the whole cache fits). Why the limits (Codex review and
  Claude finder, three rounds): Backends that compute differently depending on the row count (CUDA and
  Vulkan from 16 rows) would otherwise be off. On the reference the parts are even bit-identical
  to a single pass. Continuing from `Length` stays as before: the same only
  on backends that compute each row independently of the others.
- *Turn boundaries* (`TChatTemplate.TurnStart`): the control token that opens every turn
  (`<|im_start|>` for Qwen2.5, Qwen3 and Qwen3.5, `<|start|>` for Harmony, `<|turn>` for
  Gemma 4); `TNativeLlmClient` sets it as `CheckpointId` of every context. For models without
  DeltaNet this changes nothing: They do not split.
- *Tests* (`test.infer.qwen35`, `Checkpoints`, 145 assertions): with tiny Qwen3.5 on the
  reference, the fast backend and in Q8_0 - two reset points, restorable exactly
  there, all logits in their place, a branch after the second point continues from there
  and is bit-identical to a fresh pass, back to the first point gives the
  first logits, a branch that replaces the turn token at the second point continues from the
  first, a prompt in two calls, a replaced turn token after `Truncate`
  and a tool loop leave only usable points, a different `CheckpointId` discards
  them, a branch before it starts anew, a point at the beginning of a part,
  `MaxCheckpoints` keeps the last ones (also when displacing), a wrong id computes nothing, `Reset`. With the
  real Qwen3.5-0.8B (`test.infer.qwen35chat`): the second question of a conversation takes the
  history from the reset point before its last turn and answers as without cache.
- *Real model* (Qwen3.5-0.8B, Q8_0, greedy): The second question of a conversation takes 17
  tokens from the reset point before the first answer (before: 0, the whole history anew); a
  new question after a tool loop takes 279 tokens (tools, question, call). Both answers
  the same as without cache.
- *Counterproof:* 16 injected faults, all fail - the client without `CheckpointId`, no
  saving, no copying back of the state, a point exactly at the end of the common
  beginning, later points not discarded, `Reset` keeps them, wrong logit offset, no
  splitting, no `TurnStart` for Qwen3.5, the newest displaced instead of the oldest, unsuitable
  points stored, the turn token not checked, `Truncate` does not reset the splitting,
  a changed `CheckpointId` keeps the points, a part with a different beginning not recognized,
  wrong ids rejected only in the later part.
- *Runs:* WSL (FPC 3.2.4) Infer 6467 and LLM 741; RTX computer FPC and Delphi 13 8160 each,
  Delphi 7 5223 (without the real model: it needs 64 bit); Mac M2 Infer 6024 and LLM 730
  (without the weights of Qwen3.5).
- *Review:* Claude finder and Codex in four rounds. Fixed: a point exactly at the end of the
  common beginning, a prompt in two calls, a replaced turn token after `Truncate`,
  unsuitable points that displaced the usable ones in a tool loop, a changed
  `CheckpointId`, an index error in the test, imprecise places in the docs.

**D7c done (2026-10-25): Qwen3.5 as a chat model (tokenizer, template, parser).**
Qwen3.5 behind `ILlmClient`, on the CPU and from safetensors. Source: `Qwen/Qwen3.5-0.8B`
revision `2fc06364715b967f1860aea9cf38778875588b17` (`tokenizer.json`, `chat_template.jinja`),
rebuilt, no code taken over.

- *Tokenizer* (`TBpeTokenizer`, `bptQwen35`): byte-level BPE with NFC like Qwen3, but with its own
  regex. The letter sequence takes the combining characters along (`[\p{L}\p{M}]+`), the
  punctuation class excludes them. Written by hand as a leftmost-first match over the o200k classes,
  `ContractionEnd` shares it with the split of Qwen2. New for all byte-level and
  unigram tokenizers (`TBpeTokenizer`, `TUgmTokenizer`): A `tokenizer.json` with `truncation`
  or `padding` is rejected, as is a vocabulary text with two ids. The tokenizers library
  otherwise truncates or pads, or takes the last id, respectively. An export with `truncation`
  set, as some BERT-like models have it, therefore no longer loads; the
  published files of all supported models have both at `null`. From the
  local backlog. GGUF (`tokenizer.ggml.pre` of Qwen3.5) comes later.
- *Template* (`TQwen35ChatTemplate`):
  - Every message is trimmed (Python's `strip`).
  - The tools stand in the system turn. Their instruction text contains `<tool_call>` as a
    control token, behind it stands the trimmed system text.
  - After the last real user message every answer has a `<think>` block, even an
    empty one. The reasoning comes from `Reasoning` or from a `</think>` in the content.
  - Tool calls stand as `<function=NAME>` with one `<parameter=KEY>` per argument. The
    arguments must be a JSON object: a string stands raw, an object or array as
    `tojson`, every other value as Python's `str()` (`True`, `None`, `100000.0`).
  - Tool answers are wrapped in a user turn. If a tool message stands at the very front,
    the template opens no turn, and the rebuild copies that.
  - Thinking is off unless a request asks for it.
  - Rejected as in transformers: no message, no real user message, a
    system turn after the first, arguments that are not an object.
- *Parser* (`TQwen35OutputParser`, derived from the parser of Qwen3): If the prompt ends in an
  open `<think>` (thinking on), the answer begins in the reasoning, after a closed one
  in the content (`Prompt`). A `<tool_call>` block becomes a call if it follows the layout of the
  template (`ParseQwen35ToolCall`). A value ends at a `</parameter>` that is followed by a
  further parameter or the end; it may therefore itself contain this text. An
  object or array ends at the first such place where it is valid JSON. A raw
  string that contains `</parameter>` and then `<parameter=` is split there, because the
  format has no escape for it.
  Transformers has no `response_schema` for this format. The values are therefore typed by the
  schema of the tool, modeled on the `qwen3_coder` parser of vLLM, but stricter: With a
  string type “null” stays a string, and an invalid boolean does not become `false`.
  - `integer` and `number` become a JSON number of the respective kind, `boolean` becomes `true`
    or `false` (any spelling), `object` and `array` become JSON text of the respective
    kind. Whitespace around the value does not count.
  - `null` or `None` becomes `null` where the schema allows `null` or names a type that is
    not a string.
  - Everything else stays a string, as it is written.
  - The type comes from `type` (for a list the first except `null`) or from the variants
    of `anyOf` and `oneOf`. The client passes the tools of the request on to the parser
    (`TNativeOutputParser.Tools`).
- *Reference* (`make_reference_d7c.py`):
  - `qwen35-tokens`: 3181 cases, 2037 of them with a marker; in addition there are the cases of Qwen3, o200k
    and Gemma 4. Per case it holds the ids, the NFC text and the pieces of the pre-tokenizer.
  - `qwen35-chat`: 205 cases, 10 of them rejected. They are the 26 conversations of Qwen3, 45
    of its own (thinking on and off, trim, reasoning back or from the content, tool flows, every
    kind of argument value, wrapped tool answers, a tool message first) and 134 schemas.
- *Tests* (`test.infer.qwen35chat`):
  - The pieces match in all 3181 cases, with a small tokenizer and without a model. The
    ids are the same, and decoding returns the NFC text.
  - The template rejects the 10 cases that transformers rejects. The other 195 are
    identical in text, 185 of them identical in ids; the other 10 hold a control token as a literal in the
    text, which stays text here.
  - The calls are tested, as is the way back template → parser for every kind of value, the
    parser itself and the request options.
  - Qwen3.5-0.8B behind `ILlmClient` in Q8_0:
    - It answers “Paris” (17 × 23 is too hard for it, also in transformers: 331).
    - It calls `get_weather` with `{"city": "Berlin"}` and answers the result.
    - It calls `set_heating` with `{"celsius": 21}` as a number; this checks that the client gives the
      tools to the parser.
    - With thinking it delivers a reasoning.
  - `TUgmTokenizer` rejects a modified BGE-M3 `tokenizer.json`: with `truncation`, with
    `padding`, with a piece twice.
  - Green in WSL (FPC 3.2.4: Infer 6309, LLM 741), on the RTX computer under FPC and Delphi 13
    (8002 each) and Delphi 7 (5072; the real model needs 64 bit) and on the M2 Pro (Infer
    5874 with the ids of Qwen3.5, LLM 730).
- *Counterproof:* 42 injected faults, all fail:
  - in the tokenizer: regex of Qwen2, marks not letters or something else, prefix after CR/LF,
    digit sequences, the checks for `truncation` and duplicate texts;
  - in the template: trim, think block only with reasoning, line breaks before a call, strings
    as JSON, a control token as text, the tool message first, the rejections, thinking
    swapped or on, an empty system text, wrapped tool answers as a request;
  - in the parser: the prompt skipped, values untyped, number, `null`, line break,
    spelling, type list, `anyOf`, `None`, trim, name and end rule, and the client without tools.
- *Review:* Claude finder and Codex in three rounds. Fixed:
  - a `</parameter>` in the value;
  - `anyOf`/`oneOf` and a type list of only `null`;
  - booleans with whitespace;
  - `None` from the template;
  - the schema once per call;
  - the name on a rejection;
  - tests that would have passed on a foreign rejection;
  - the count of the cases identical in text.
- *Addendum 2026-10-25, imprecise floats:* The templates of Gemma 4 and Qwen3.5 rejected a
  float in the arguments of a call that `json.dumps` would round (more than 15
  digits) - but the parsers keep it literally, so the agent loop failed in the
  next turn. Now both read the arguments with `THarmonyJson.Parse(..., true)` and
  pass the float on literally, as Harmony, Qwen2.5 and Qwen3 already do (Qwen3 writes
  the arguments unchanged). The values then do not necessarily agree
  with transformers, which rounds the float first. For
  tool schemas the rejection stays. Tests for Qwen2.5, Qwen3, Harmony, Gemma 4 and Qwen3.5; counterproof without the
  flag: the tests of Gemma 4 and Qwen3.5 fail.

**D7b done (2026-10-21): the prefill of Qwen3.5 on all cores.** First measured: After
D7a, in the prefill of 512 tokens (Qwen3.5-0.8B, F32, RTX computer) 5.8 s of 9.4 s were in the
recurrence and 1.6 s in the convolution - both serial, the rest already ran on all cores.

- *Delta rule as an operation of the backend* (`TInferBackend.DeltaRule`): the reference in
  `TInferCpuBackend` computes head by head over all tokens (the state of a head, 64 KB
  at 128 x 128, stays in the cache, instead of running through all 16 heads per token) with
  double sums as in D7a. `TInferCpuFastBackend` gives every value head an item on the pool;
  with `Exact` bit-identical to the reference, otherwise the float kernel `InferDeltaRowsF32` (NEON and AVX2;
  per row of S two passes: decay and prediction `S^T k`, then correction and output
  `S^T q`). A key_dim that is not a multiple of 16 is computed by the reference.
- *Preparation as items* (`TDecoderModel.DeltaPrep`): per Q or K head (convolution, silu,
  L2 norm) and per value head (its V channels, beta, decay, silu(z)) one item on
  `Backend.RunItems`, each computes like the serial loop (bit-identical). The convolution now runs
  token by token along the rows; before, channel by channel across all rows, with
  a stride of 24 KB per token. The state of the items lies in the context, not in the model:
  one model serves several contexts at the same time.
- *The chunk form is not taken over.* After this the recurrence makes up 3-4 % of the prefill.
  The chunk form of transformers (matrix products per block of 64 tokens) computes more and
  pays off only with tensor cores - an option for D7e.
- *Measurement* (RTX computer, i9-14900K, 22 threads, FPC 3.2.2, best of three runs,
  512 tokens):

  | | D7a | D7b without float kernel | D7b |
  |---|---|---|---|
  | Prefill F32 | 9.36 s (55 tok/s) | 1.32 s | 1.10 s (465 tok/s) |
  | Prefill Q8_0 | 9.78 s (52 tok/s) | 2.05 s | 1.81 s (282 tok/s) |
  | of which recurrence (F32) | 5.8 s | 0.26 s | 0.04 s |
  | Decode Q8_0 | 57.8 ms/token | 39.9 ms/token | 37.4 ms/token |

  On the Snapdragon X (WSL, 8 threads) Q8_0 from 18.0 s to 1.86 s. The values there scatter
  widely (power management of the laptop), therefore the table of the RTX computer applies.
- *Tests:* `TTestInferFast.DeltaRuleMatchesReference` (the reference against the written-out
  definition with S in double; the exact fast backend bit-identical for output and state; the
  float kernel within 1e-5 + 1e-4 relative; shared key heads, rows wider than their heads,
  a single value head, a key_dim without full lanes; the kernel writes nothing beyond its
  rows). The tiny model `tiny-qwen35/text` now has value heads of 8 values for
  keys of 16: Before, all test models (also Qwen3.5-0.8B) had dk = dv, a mix-up
  of the two went unnoticed. Qwen3.5-0.8B stays at 4e-5 in F32 (logits); in Q8_0 the
  cosine of the logits in the chat case drops to 0.9984 (x86_64) and 0.9988 (aarch64), greedy
  identical - the bound in the test is now 0.997 instead of 0.998, so that it does not
  stand on the edge.
  Green in WSL (FPC 3.2.4, 6156 assertions; four more fail only on
  `LAI_REQUIRE_MODEL=1` without gpt-oss-20b on the laptop), on the RTX computer under FPC and
  Delphi 13 (7853) and Delphi 7 (4936, the real model needs 64 bit), on the M2 Pro
  (Infer 5737, LLM 730).
  Counterproof: 23 injected faults (beta and decay swapped in the kernel, no decay in the
  reference, `Exact` skipped, heads tiled, no silu(z), K scaled, no items for the
  value heads, the last head missing, the row width skipped, V, z and output offsets
  with dk instead of dv, beta and decay raw, plus eight errors from D7a in the rebuilt code) - all
  fail; three of them only with the new tiny model. Review: Claude finder and Codex in
  two rounds; fixed: an index into an empty array in kernel 1, the Q8_0 bound on the
  edge, outdated statements in README and unit header.

**D7a done (2026-10-21): Qwen3.5 on the CPU (Gated DeltaNet).** The computation of
Qwen3.5 (dense: 0.8B to 27B) against `transformers` 5.19 (`modeling_qwen3_5.py`, rebuilt, no
code taken over), at first on the CPU, serial and from safetensors. Model:
`Qwen/Qwen3.5-0.8B` revision `2fc06364715b967f1860aea9cf38778875588b17`.

- *Gated DeltaNet* (`dmDeltaNet`, `TDecoderModel.DeltaNetBlock`): `in_proj_qkv` through a
  causal depthwise convolution (`linear_conv_kernel_dim`, without bias) with silu; Q and K per head
  L2-normalized (eps 1e-6), Q times key_dim^-0.5; beta = sigmoid(`in_proj_b`), the decay
  g = -exp(`A_log`) * softplus(`in_proj_a` + `dt_bias`); per value head a matrix
  S [key_dim, value_dim]: S times exp(g), then the delta rule S += k (beta (v - S^T k))^T,
  read with q; one key head serves several neighbouring value heads (`repeat_interleave`).
  Then RMSNorm per value head times silu(`in_proj_z`) and `out_proj`. It is computed token by
  token (the recurrent form), also in the prefill - transformers takes the chunk form there; both
  differ by less than 1e-5 on the tiny models. (D7b did not take over the chunk form,
  see there.)
- *State in the context:* per DeltaNet layer the last `kernel - 1` inputs of the convolution and
  the matrices S; no KV rows for these layers. The state stands for the whole sequence:
  `Restorable` only 0 and `Length`, `Reuse` otherwise computes from the start. A `Forward` that fails in the
  layers leaves the state half advanced - then only 0 is reachable,
  and a further `Forward` without `Reset` is rejected. Reset points (checkpoints of the
  state for the prompt cache) came with D7d.
- *Full attention with output gate* (`Spec.OutputGate`): `q_proj` delivers per head first the
  query, then as many gate values; the attention output times sigmoid(gate) before `o_proj`.
  *Partial RoPE* (`Config.RopeDims`): only the first int(head_dim * `partial_rotary_factor`) values
  of each head rotate (rotate_half within this part, the frequencies over this part);
  `TInferBackend.Rope` has `aRotDim` for this. The multimodal sections (`mrope_section`)
  change nothing for text: all three positions of a token are equal.
- *Family* (`mormot.ai.infer.model.qwen35`): `TQwen35Model` (`qwen3_5`, the settings in
  `text_config`, the tensors under `model.language_model.`; vision part and `mtp.*` stay
  untouched) and `TQwen35TextModel` (`qwen3_5_text`, under `model.`). Every RMSNorm except the
  gated one computes times (1 + weight): folded in on loading in float32, -exp(`A_log`)
  likewise. The head is tied as the top-level `tie_word_embeddings` says (transformers
  reads only this one for `qwen3_5`, default false; checked). When quantizing,
  `in_proj_b` and `in_proj_a` stay F32. Rejected: an activation other than silu,
  `attention_bias`, `attn_output_gate` false, `mlp_only_layers`, a different `rope_type`, an
  unknown RoPE key, an odd rotating part, no `rope_theta`. It reads the RoPE values
  like transformers (`convert_rope_params_to_dict`): `rope_scaling` instead of
  `rope_parameters` if given and not empty; `type` instead of `rope_type`; what is missing there, from
  above (`partial_rotary_factor`, `rope_theta`); a model of full attention only is
  allowed.
  GPU devices reject Qwen3.5 (mixer, `dxOutputGate`, `dxPartialRope`).
- *Reference* (`make_reference_d7.py`): `tiny-qwen35` (layout of the published checkpoints
  with vision part and an `mtp` tensor beside it, three DeltaNet layers and one full, BF16) and
  `tiny-qwen35/text` (`Qwen3_5ForCausalLM`: own head, two value heads per key head, kernel 3,
  half a head rotates) - per case all states, the logits of one pass and token by token
  with cache, greedy with and without cache the same, plus the proof that recurrence and gate take effect;
  `qwen35-0.8b` (four prompts, last rows of all states, logits, greedy).
- *Tests* (`test.infer.qwen35`): tiny all states to 1e-4, token by token bit-identical to the
  prefill and in two pieces, embedding rows, greedy; the state (reset points, branch,
  continuing, failed `Forward`); fast path, Q8_0 and Q4_0; the rejections;
  Qwen3.5-0.8B in F32: logits measured accurate to 4e-5 (bound in the test 1e-3), greedy
  identical in all four cases; in Q8_0 (on loading) cosine of the logits measured 0.9990 to
  0.9999 (bound 0.998), greedy identical. The helpers of the decoder tests
  now stand in `TTestInferDecoder` (`CheckLastRows` for the last rows of a real
  model).
  Green in WSL (FPC 3.2.4), on the RTX 5090 under FPC and Delphi 13 (7814 assertions) and
  Delphi 7 (4900, the real model needs 64 bit) and on the M2 Pro (5698).
  Counterproof: 25 injected faults (convolution weights reversed, no silu, no L2 norm,
  Q not scaled, no decay, no beta, heads tiled instead of interleaved, no gate,
  query and gate swapped, frequencies over the whole head, norm without 1 +, state or
  convolution not zeroed, arbitrary reset points, a half-advanced state
  accepted, no silu(z), head always tied, no shifting of the convolution, positive
  decay, no `dt_bias`, the gated norm with 1 +, RoPE over the whole head, the factor
  from above skipped, above before `rope_parameters`, the tying from `text_config`) - all
  fail. Review: Claude finder and Codex in two rounds; fixed: `partial_rotary_factor`
  and `rope_theta` from above, `rope_scaling` (also empty) and `type`, a model with full
  attention only, an unguarded `Exp` at beta, an overlapping `MoveFast`, a missing
  test of the tying rule, `.D[] :=` in a test (the AArch64 bug of FPC on the Mac).

**D6c done (2026-10-21): Gemma 4 as a chat model (tokenizer, template, parser).** Gemma 4
behind `ILlmClient`, at first on the CPU and from safetensors (the real weights come with
D6b). Source: `google/gemma-4-26B-A4B-it` revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`
(`tokenizer.json`, `chat_template.jinja`); `gemma-4-31B-it` and `gemma-4-12B-it` have the same
files (same SHA-256). Rebuilt, no code taken over.

- *Tokenizer* (`mormot.ai.infer.tokenizer.spbpe`, `TSpBpeTokenizer`): BPE in the style of
  SentencePiece - every space becomes U+2581 (replace normalizer), no cut before the BPE
  (the split on " " then finds none), the whole text is one word; the symbols are the
  characters of the vocabulary, a foreign character its UTF-8 bytes as `<0xNN>` (byte fallback,
  all 256 byte tokens mandatory, so never `<unk>`); merges by rank, on a tie leftmost
  first. Decoding: U+2581 as space, `<0xNN>` as byte. Rejected: a different
  pipeline, `truncation`/`padding` (the library would truncate with it), a vocabulary text with
  two ids, a merge outside the vocabulary or duplicated. Invalid UTF-8 becomes U+FFFD per
  byte. GGUF came with D6d (`CreateFromGguf`).
- *Template* (`TGemma4ChatTemplate` in `mormot.ai.infer.chat`): `<bos>`, a system turn with
  thinking, tools or a first system message (`<|think|>`, the trimmed instructions,
  every tool as `<|tool>declaration:NAME{...}<tool|>`), then the turns. An assistant turn
  writes its reasoning as `<|channel>thought ... <channel|>` (only after the last
  user message, with `preserve_thinking` also before calls), the calls as
  `<|tool_call>call:NAME{key:value}<tool_call|>`, the results of the following tool messages
  as `<|tool_response>response:NAME{value:...}<tool_response|>`, then the content without
  channel blocks; the model turn continues after the results. Strings stand between
  `<|"|>` tokens, keys in the order of Jinja's `dictsort` (Python `lower()` for
  ASCII, Latin-1, Latin Extended-A, Greek, Cyrillic - another capital letter in a
  key is rejected instead of guessed, as is a capital sigma whose lowercase depends on the
  word end), type names uppercase (ASCII only), numbers like Python.
  Thinking is off unless a request asks for it (`TChatTemplate.DefaultEnableThinking`,
  false for Gemma; the client takes it over as the default). Deviations on purpose:
  control tokens as ids, any text stays text; a tool message without a call before it is
  rejected (the template silently drops it); what the template would write as a Python repr
  (list as description or type) or could not take, is rejected.
- *Parser* (`TGemma4OutputParser` in `mormot.ai.llm.native`): the thought channel becomes
  reasoning (the line `thought` is dropped; another, empty or truncated channel
  stays content, as in transformers, and a control token after it acts as in the content), every `<|tool_call>` block a call if its arguments
  are readable in the dialect of transformers (`ParseGemma4ToolCall`: strings between the
  `<|"|>` tokens, a `\w+` key directly after `{` or `,` in quotation marks, then
  strict JSON, an object; `\w` as a subset of the regex module - a non-ASCII digit
  for instance not -, so a call that transformers rejects is never accepted), otherwise it stays
  text; `<turn|>`, `<|tool_response>` and `<eos>`
  stop. New `TNativeOutputParser.Prompt`: `NativeDecode` gives the parser the prompt, because
  after tool results with thinking the prompt ends in an open thought channel.
- *Client:* `TGemma4Model` and `TGemma4TextModel` are registered as a family
  (`TSpBpeTokenizer`, `TGemma4ChatTemplate`, `TGemma4OutputParser`); `preserve_thinking` from
  `chat_template_kwargs` (`TChatTemplateOptions.PreserveThinking`).
- *Reference* (`make_reference_d6c.py`): `gemma4-tokens` - 3197 cases (corpus, the cases of the
  earlier tokenizers, own ones for runs of spaces, byte fallback, literals, 1200 generated),
  ids of the tokenizers library without added tokens; `gemma4-chat` - 452 conversations and
  tool schemas (52 designed, 400 generated over the branches of `format_parameters`), text and ids
  of transformers 5.19.
- *Tests* (`test.infer.gemma4`): the pipeline with tiny tokenizers (merges over the space,
  byte fallback, merges of byte tokens, invalid UTF-8, the rejections), all
  tokenizer cases identical in ids and text, all chat cases identical in text (tiny tokenizer, without a model)
  and identical in ids (61 cases with a control token literal in the text identical in text only: there the
  HF tokenizer reads a control token, we read text - checked that our ids yield the text and
  contain fewer control tokens), the rejections and the `dictsort` table, the
  argument dialect, the parser (channel, calls, stops, cuts, open channel in the prompt), the
  options and the registered family.
  Counterproof: 24 injected faults (space not replaced, byte fallback wrong,
  U+2581 not decoded, wrong position in the merge queue, `dictsort` with capitalization,
  no trim, generation prompt without empty channel, no continued model turn, tool name
  always `unknown`, reasoning before the last user message, comma in front, `preserve_thinking`
  off, key without quotation marks, `<|tool_response>` does not stop, prompt channel
  overlooked, channel line in the reasoning, thinking default on, option lost, orphaned
  tool message swallowed, every channel as reasoning, capital sigma guessed, numbers as
  `\w`, literal as control token) - 23 fail; the remaining one (numbers via `json.dumps` instead of
  `str()`) is equivalent, Python writes both the same. Review: Claude finder and Codex in
  four rounds; found and fixed among others byte literals that encode wrongly under Unicode Delphi, `truncation`/`padding` and duplicate vocabulary texts, another or empty channel
  as reasoning, an invalid channel head that swallowed a call, `\w` laxer than
  transformers, the final sigma, unchecked literal cases.

**D6a done (2026-10-20): Gemma 4 on the CPU.** The computation of Gemma 4 (26B-A4B, 31B)
against `transformers` 5.19 (`modeling_gemma4.py`, rebuilt, no code taken over), at first on
the CPU and from safetensors.

- *Decoder:* The layers may now be shaped differently - `Spec.HeadDim` and `Spec.KvHeads`
  per layer (Gemma 4: sliding layers with `head_dim` 256, full layers with `global_head_dim` 512 and
  their own KV heads), the KV cache with its own width per layer. `Spec.KIsV`: V is the
  K projection (`attention_k_eq_v`, no `v_proj`), taken over raw before norm and rotation. A
  second rotation set (`Spec.Rope2`, `Rope2Theta`, `Rope2Partial`): the “proportional” RoPE
  of the full layers - the frequencies over the whole head dimension, only the portion
  `partial_rotary_factor` rotates, the rest has frequency 0. `AttentionScale` (Gemma: 1, the
  heads are normed; `CausalAttention` has `aScale` for this), `ValueNorm` (RMSNorm without weight
  over every V head), `SandwichNorm` (norm after the attention and after the FFN, each before the
  residual), `Activation` with GeGLU (`gelu_pytorch_tanh`, new backend operation
  `GeluTanhGlu`), `EmbedScale` (sqrt(hidden) in float32), `LogitSoftcap`
  (tanh(x / c) * c), `Scalar` per layer (the whole state times `layer_scalar`, every value).
- *MoE of Gemma 4* (`dfDenseMoe`): the dense GeGLU block and the experts side by side on
  the same residual - dense on the pre-FFN norm, the experts on their own norm, every output
  normed, the sum once more; the router on an RMSNorm without weight times `router.scale`
  and hidden^-0.5 (folded into a norm weight), softmax over all experts, top-k renormalized,
  each weight times `per_expert_scale` (`Route(..., aExpertScale)`). The experts are present as
  `gate_up_proj [E, 2I, H]` (first gate, then up rows) and `down_proj [E, H, I]`; F32 points
  into the once-widened tensors, Q8_0/Q4_0 quantize the rows of the slice per expert
  (`QuantizedRows`).
- *Family* `mormot.ai.infer.model.gemma4`: `TGemma4Model` reads the layout of the published
  checkpoints (`Gemma4ForConditionalGeneration`, `model_type` gemma4, settings in
  `text_config`, tensors under `model.language_model.`; vision and audio part stay untouched),
  `TGemma4TextModel` that of `Gemma4ForCausalLM` (`gemma4_text`). `per_layer_config` (as
  `save_pretrained` writes it) replaces `global_head_dim` and `num_global_key_value_heads` entirely, as in
  `Gemma4TextConfig`; the last layer is always full. Rejected: per-layer embeddings and
  shared KV (E2B, E4B), an untied head, bias, bidirectional attention over everything,
  another activation or RoPE kind, a RoPE entry `null` (transformers then builds no
  set and fails in the pass). The GPU devices rejected every extra beyond gpt-oss
  (`DECODER_EXTRAS_GPTOSS`), until D6e came (CUDA: D6e1).
- *Reference* (`make_reference_d6.py`): `tiny-gemma4` - 4 layers (sliding with window 5, full,
  sliding, full), head dimension 16 (sliding, 2 KV heads) and 32 (full, 1 KV head, K=V),
  the proportional RoPE, dense
  block beside 8 experts (top-3, the router sharp enough: distance between the k-th and
  (k+1)-th logit at least 0.022), softcap 3 (takes effect: largest raw logit 3.02), scalars
  0.6-1.4; `tiny-gemma4/dense` - 6 layers from the defaults (without `layer_types` and
  `rope_parameters`), without experts, K≠V, `config.json` as `save_pretrained` writes it
  (`per_layer_config`).
- *Tests:* `Gemma4MatchesReference` (every state to 1e-4 at cosine 0.99999999999, both
  rotation sets, cache and two chunks bit-identical to the whole pass, rows from `Embed`
  give the logits of the ids, greedy over 24 tokens the same, a scalar 0 zeroes the state; the
  dense model likewise), `Gemma4Quantized` (every quantized expert row byte for byte the
  quantization of the F32 row; replayed with the expert choice of the F32 run: Q8_0 up to 0.64
  at cosine 0.989, Q4_0 cosine 0.705 - the tiny model is chaotic, normed heads with
  scale 1 give a sharp softmax), `Gemma4Refused` (the rejections; accepted:
  `per_layer_config` by layer kind, a last sliding layer becomes full and gives the states
  of the reference; `GeluTanhGlu` of the fast backend in parallel bit-identical to the reference).
- Green on the RTX computer under FPC and Delphi 13 (6992 assertions) and Delphi 7 (4521), under
  WSL (5299) and on the M2 Pro (5345; LLM suite 730). Counterproof: 24 injected faults (V norm,
  scale 1, the norm after the attention, after the FFN, after the dense block, after the experts,
  the router on the wrong norm, `per_expert_scale`, the layer scalar, a scalar 0 as
  “none”, the embedding scale, the softcap, SwiGLU instead of GeGLU, rotate all pairs, the
  exponents over the rotated portion, one KV width for all layers, the GELU constant,
  `NormTopK` off, the last layer not full, K=V off, `per_layer_config` skipped, gate and
  up slice swapped, the router root forgotten, V copied from Q) - all fail. Review:
  Claude finder and Codex each found the scalar 0 as “none” and the skipped
  `per_layer_config` (as `save_pretrained` writes it), the finder in addition the missing check of the
  backend operation and weak thresholds; in the re-review Codex that a `per_layer_config: null`
  already switches off the global keys and a RoPE entry `null` fails in transformers
  (now rejected), the finder the missing test for a scalar 0. Fixed. The Mac found
  incidentally that the D5e test compared `TThreadID` with 0 (under Darwin a pointer).

**D5e done (2026-10-20): issue #1 (flydev) - normed row from the device, stack without head,
parallel loading.** flydev pulled `mormot2-qwen-tts` to `21aa4bb` and reported three things
(<https://github.com/landrix/mORMot2-ai/issues/1>): His rebuild of the Vulkan pass broke
silently with the new push constants (wrong codes, no error); the talker needs on the
device the normed last row (the input of the code predictor), and the predictor takes a different one of its 15 heads
per step; `CreateStack` converts on one thread (Q8_0: 6.1 s
against 0.56 s with his pool).

- `TDecoderModel.ForwardEmbeds(..., aNormed)` (and `TDecoderDevice.ForwardEmbeds`,
  `TQwen3Vulkan`, `TQwen3Cuda`): `aNormed <> nil` receives the last row after the final
  RMSNorm (`[Hidden]`) - exactly what the head multiplies. With the logits of the last
  row, with those of every row (then every row is normed and the last one read) or without
  logits; on the device only in the last chunk, on Vulkan in the same readback buffer behind the
  logits, on CUDA a download from the norm buffer (a decode step stays a CUDA graph; a
  switch between with and without row rebuilds the graph once). With this flydev does not need
  the rebuilt Vulkan pass any more.
- `CreateStack(..., aHead = '')`: a stack without head (`HasHead` false) - no logits, only
  the normed row; a request with logits is rejected before the cache changes
  (CPU and device). Such a stack loads no head, not even a tied one; the device uploads
  none. `aEmbedding` and `aHead` may both be empty (the predictor of Qwen3-TTS).
- `TInferBackend.RunItems(aJob, aCount)`: independent entries on the threads of the backend,
  if it has a free pool (`TInferCpuFastBackend` and with it Vulkan and CUDA), otherwise in
  sequence. Loading uses it: Q8_0 and Q4_0 quantize row by row on the pool, and
  each row block by block over 32 floats on the stack (no row buffer, no heap in the
  threads - flydev's note); BF16 and F16 are widened in pieces of 4096 values. The
  bytes are the same as on one thread (Q8_0 and Q4_0 quantize every block on its own);
  a NaN is still rejected with name, row and column, by the pool as `EInferError` with
  the same message.
- *Measured* (talker and predictor of Qwen3-TTS-12Hz-0.6B, BF16 checkpoint, loaded twice):
  on the RTX computer (i9, 22 threads) Q8_0 5.3-6.4 s before, 0.37-0.38 s after; F32
  0.65-1.2 s before, 0.38-0.43 s after. On the Snapdragon X under WSL (8 threads, model in the
  Linux file system) Q8_0 10-16 s before, 2.8-5.9 s after.
- *Tests:* `StackFromCheckpoint` (the normed row is bit-identical to the state `norm` of the
  last row, with and without logits, the logits unchanged; a stack without head gives
  the same bits, rejects logits, the cache stays), `LoadOnAllCores` (F32, Q8_0 and Q4_0 from
  safetensors and F16 from GGUF on the pool byte for byte as on one thread; a NaN in the
  last row rejected by the pool, with row and column), on Vulkan and CUDA
  `NormedRowOnDevice` (with the last logits, with all, without, two single steps, over two
  chunks, stack without head, against the CPU) and in `Qwen3TtsOnDevice` the normed row of the
  talker against PyTorch and the predictor without head step by step, its 15 heads applied on the
  CPU, against flydev's reference (all greedy codes the same).
- Green on the RTX computer under FPC and Delphi 13 (6776 assertions) and Delphi 7 (4305), under
  WSL with Lavapipe (5083) and on the M2 Pro (MoltenVK, 5129; LLM suite 730). Counterproof: 15
  injected faults (`RunItems` never on the pool, wrong block and piece offset, remainder too short,
  wrong source type, the first instead of the last row on the CPU, the norm without logits
  skipped, logits without head let through, on Vulkan and CUDA row 0 with all logits,
  the norm without logits skipped and the row to the first instead of the last chunk, on
  Vulkan read from the start of the readback buffer) - all fail. Review: Codex without finding;
  the Claude finder noticed that `LoadOnAllCores` failed on one core and did not show
  that the pool really computes (now: skipping, 64 entries of 1 ms that must
  run on other threads), Codex in the re-review that an entry that never ran counted as a foreign
  thread (now: every entry must run). Fixed.

**D5d2 done (2026-10-20): gpt-oss on Vulkan.** `TQwen3Vulkan` accepts gpt-oss like
`TQwen3Cuda` has since D5d1.

- *Sinks:* `attention.comp`, `flash.comp` and `attndec.comp` bind the sinks as binding 5
  (push `hasSinks`; without them an arbitrary buffer is bound), `attnmerge.comp` as binding
  2 - in the maximum and in the denominator, as on CUDA and the CPU.
- *Biases:* O and the router via `RecordLinear`; the experts via
  `RecordLinearAt(..., aBias, aBiasFirst)` on the host path and via `RecordLinearIds(...,
  aBias)` on the device path. The row of an expert does not sit at a binding offset (that
  would have to be aligned to `minStorageBufferOffsetAlignment`, which is 64 bytes per row
  for the narrow model) but is passed as an index in the push: `biasOff` in
  `linear`/`linear8`/`gemm8`/`matvec8`, `ids[slot] * nout` in `linear8 -DIDS`. `TLinearPush`
  has `BiasOff` for this.
- *SwiGLU:* `swiglu.comp` with `alpha` and `limit` in the push (`TSwiGluPush`), clamped by
  comparison like the CPU.
- *MXFP4:* type 6 in `linear8`/`gemm8` (and `linear`, where it is unreachable: MXFP4 always
  goes through `linear8` or `gemm8`, like Q5_0); `matvec8` stays with Q8_0/K-quants. For the
  exponents 0 and 1 the scale `2^(e - 128)` is subnormal, and Vulkan may set a subnormal
  operand to 0 without `DenormPreserve` - even if the weight itself is normal (4 · 2^-128 =
  2^-126). There the shaders compute `ldexp(k * 0.25, e - 126)` (exact for every value of
  the table; the exponent is not below -126, where SPIR-V `Ldexp` may also set the result to
  0). One limit remains: weights that are themselves subnormal (e 0 with k 1 to 3, e 1 with
  k 1, around 10^-38) may still be set to 0 in the product by such hardware.
- *Accuracy:* gpt-oss-20b against transformers: cosine 0.9999999 for text, 0.999997 / max.
  0.048 for the chat case, all 16 greedy tokens of the four cases equal.
- *Speed (RTX 5090, GGUF, prompt 200):* prefill 1120 tokens/s (1413 at 2000), decode 127;
  with the choice on the host 83.
- *Tests:* `LinearMatchesReference` with MXFP4; `GptOssMatchesCpu` (from `GptOssRefused`) as
  on CUDA, plus Q8_0 at load time via `matvec8.comp` (a row reads the biases of its expert
  at the offset), with and without subgroups, and `CheckAttentionRanges('tiny-gpt-oss')` -
  the sinks in `attention`, `flash` and `attndec`, one range and one per key, both cache
  formats, going back in the context; `GptOss20bOnDevice` as on CUDA.
- Counterproof: 30 injected faults - sink not in the denominator (`attention`, `flash`,
  `attndec`), sink of head 0, `attnmerge` without sink, SwiGLU without +1, without limit for
  up, without alpha, MXFP4 nibbles swapped (`linear8`, `gemm8`), E8M0 doubled, `linear8
  -DIDS` with the bias of the feature instead of the expert, `biasOff` skipped (`linear8`,
  `gemm8`, both branches of `matvec8`), the backend does not set `BiasOff` or does not bind a
  bias (`RecordLinearAt`, `RecordLinearIds`), no MXFP4 shader, no O bias, no router bias
  (host and device path), gate bias of expert 0, no gate bias on the device path, no sinks,
  `attnmerge` without sinks, the plain SwiGLU. Two survived at first: the sink of head 0 only
  in the maximum (equivalent - any M above all exponents stabilises equally; caught in the
  denominator) and the shared-memory branch of `matvec8` (the RTX 5090 runs the subgroup
  build; now a test case without subgroups). All others fail directly.
- Review: Codex found that Vulkan may set the subnormal MXFP4 scale of the exponents 0 and 1
  to 0 before the product (now `ldexp`, an exact test with weights 2^-126 and inputs 2^126;
  the old version fails it on the M2 Pro under MoltenVK with 0 instead of 32, NVIDIA and
  Lavapipe keep subnormal values), then that `ldexp` itself may set results below -126 to 0
  (now `ldexp(k * 0.25, e - 126)`); the Claude finder found only an outdated sentence of the
  docs. In the last re-review both had no finding except the limit named above.
- Green on the RTX computer under FPC and Delphi 13 (6733 assertions each; gpt-oss-20b on
  Vulkan and CUDA under both with the same answers) and Delphi 7 (4277), under WSL aarch64
  with Lavapipe (Infer 5055, LLM 741) and macOS M2 Pro with MoltenVK - there `flash.comp`,
  `attndec.comp` and `matvec8.comp` run on their own (Infer 5101, LLM 730).

**D5d1 done (2026-10-20): gpt-oss on CUDA.** `TQwen3Cuda` accepts gpt-oss; the check on
`TDecoderModel.Extras` is gone there (on Vulkan since D5d2).

- *Sinks:* `attention`/`attention16` get the sinks per head as the last parameter (0: none);
  with one range the sink enters maximum and denominator at the end (`M = max(m, sink)`, `y =
  acc * exp(m - M) / (l * exp(m - M) + exp(sink - M))`, like the CPU: a sink far above all
  scores does not overflow), with several ranges once in `attnmerge` (the maximum starts at
  the sink).
- *Biases:* O via `EnqueueLinear`, the router on both paths (choice on the host and on the
  device), the experts on the host path via `EnqueueLinearAt` (the row of the expert in the
  bias buffer), on the device path in `linear8ids` (`bias[ids[slot] * nout + o]`, new last
  parameter, 0 for none). All biases and sinks are uploaded at creation (a graph cannot
  upload).
- *SwiGLU:* `swiglu(g, u, n, alpha, limit)` - with `limit > 0` the clamped form of gpt-oss
  in the steps of `TInferCpuBackend.SwiGlu`, otherwise as before.
- *MXFP4:* type 6 in `linear`, `linear8`, `gemm8` and `linear8ids` - the blocks read as they
  lie (17 bytes per 32 values, `byteAt`/`bytes8` at any address), value =
  `kvalues[q] * 2^(e - 128)` like ggml (`E8M0_TO_FP32_HALF`, subnormal below e = 2), every
  product exact in float. The experts of a layer lie contiguously: the choice on the device
  takes effect (`linear8ids`), a decode step stays one graph.
- *Accuracy:* The device computes the activations in float, the CPU in Q8_0 before MXFP4 and
  Q8_0 weights. Against transformers (the cases of `TTestInferQwen3.GptOss20b`, safetensors
  checkpoint) the device is therefore closer: logits with cosine 0.9999999 for text and
  0.99989 / max. 0.37 for the chat case (the CPU 0.993 / 3.3), all 16 greedy tokens of the
  four cases equal.
- *Speed (RTX 5090, GGUF with Q8_0 matrices, prompt 200):* prefill 861 tokens/s (1156 at
  2000), decode 124 tokens/s; with the choice on the host 72; the CPU (22 threads) 133 / 21.
- *Tests:* `OpsMatchCpu` with the clamped SwiGLU (limit 7 and 0.8) and sinks (one range,
  five, with window; a sink far above all scores); `LinearMatchesReference` with MXFP4 (rows
  without 4-byte alignment, all kernels) and an exact case for the edge exponents 0, 1, 2,
  127, 128, 200; `GptOssMatchesCpu` (from `GptOssRefused`): tiny-gpt-oss in F32 (choice on
  the host), from the Q8_0 GGUF and the MXFP4 checkpoint (choice on the device, against the
  choice of the host, also as a graph), with F16 cache and the narrow model, against the
  CPU; `GptOss20bOnDevice`: gpt-oss-20b against the transformers reference, then via
  `TNativeLlmClient` on the device - 391, the call of `get_weather`, the answer with the 17
  degrees of the tool.
- `llm-bench` registers gpt-oss (`mormot.ai.infer.model.gptoss` in the uses).
- Counterproof: 24 injected faults - sink skipped (attention, `attnmerge`), sink of head 0,
  SwiGLU without limit for up or gate, without +1, without alpha, MXFP4 nibbles swapped
  (`linear8` and `linear`), E8M0 doubled (normal and subnormal), 18 bytes per MXFP4 block,
  `linear8ids` without bias or with the bias of expert 0, the backend drops it, no MXFP4
  kernel, no O bias, no router bias (host and device path), all experts with the bias of
  expert 0, no gate bias on the device path, the plain SwiGLU (both paths), no sinks - all
  fail (the subnormal exponent only at the exact edge case).
- Review: Codex found that the sink did not enter the maximum (a sink far above all scores
  made `exp(sink - m)` overflow, the output became 0) - now like the CPU, with a test case of
  large sinks at which the old formula fails -, that the clamped SwiGLU with `fminf` lost a
  NaN (now comparisons like on the CPU, test `SwiGluNaN`), in the 20b test a check that could
  not fail (the client now computes on the CUDA backend), the release on an exception and a
  missing NaN check of the logits; the Claude finder, that the three expert biases were only
  checked together (now each on its own). One limit remains documented: if a sink lies more
  than about 103 above all scores, the share of the keys is smaller than the smallest float -
  0, like the weights of the fast CPU backend. In the last re-review both had no finding.
- Green on the RTX computer under FPC and Delphi 13 (6431 assertions each, gpt-oss-20b on
  CUDA under both with the same answers) and Delphi 7 (4003, without CUDA: a 32-bit process
  does not load the driver), under WSL aarch64 (Infer 4840, LLM 741) and macOS M2 Pro (Infer
  4826, LLM 730).

**D5c3 done (2026-10-20): the reasoning of earlier turns goes back to the template.**
`TLlmMessage.Reasoning` carries the reasoning of an assistant turn, `TLlmChatResponse.Reasoning`
and `TLlmStreamDelta.ReasoningDelta` deliver it (so far only as `reasoning_content` in `Raw`,
which stays). `TLlmAgent` carries it into the turn with the tool calls.

- *Templates:* gpt-oss writes it as the `thinking` of the template - the analysis before the
  calls (unless a later turn answers without a call) and, in the last turn without a
  generation prompt, before the answer; otherwise it is dropped. If a call turn has reasoning
  *and* content - gpt-oss sometimes writes an analysis and a preamble on `commentary`, the
  parser turns this into reasoning and content -, the preamble follows the analysis as a
  `commentary` message, as the model wrote it; the template rejects this pair, and the agent
  loop would otherwise abort in the next step (deliberate difference). Qwen3 takes it as
  `reasoning_content`: the `<think>` block of the turns after the last user question, the
  content is then no longer searched for a `<think>`. Qwen2.5 has no reasoning and skips the
  field. Empty means none (the template would distinguish "present but empty"; `TLlmMessage`
  cannot express that).
- *Wire:* `ParseOpenAIChatResponse` and the SSE stream read `reasoning_content` (vLLM,
  DeepSeek), if that is empty or missing `reasoning` (newer vLLM, Ollama, OpenRouter), only
  as a string. `AddMessage` sends it back, under `TLlmProviderConfig.ReasoningField`: empty
  means `reasoning_content` - DeepSeek demands it in thinking mode in every later request
  with `tools` (otherwise HTTP 400), vLLM passes it on to the template -, `OllamaConfig`
  sets `reasoning`, the only name that Ollama's OpenAI endpoint reads (`LlmConfigFromEnv`:
  environment variable `LLM_REASONING_FIELD`). It is present only if a provider delivered
  it; whoever sends such a history to OpenAI itself must clear the field (OpenAI rejects
  unknown fields). The Anthropic wire neither reads nor sends it (a thinking block would
  need its signature).
- *Fixtures:* `qwen3-chat` five more cases (26: reasoning before a call with and without
  content, before the last user question, last answer, chain; `qwen25-chat` the same, Qwen2.5
  skips it), `gpt-oss-chat` seven more (444, of which 106 rejected: call with reasoning,
  later answer, last answer with and without generation prompt, intermediate turn, chain,
  last call); the old cases unchanged, same pins.
- *Tests:* the template tests over both fixtures, plus Qwen3 with reasoning and `<think>` in
  the content (checkable only in the text: in the reference `<think>` would be an additional
  token) and Qwen2.5 with reasoning (same ids); `HarmonyTemplateRules` with reasoning and
  preamble; `ReasoningRoundTrip` (wire), `StreamReasoning` (SSE), the agent test returns the
  reasoning, the parsers deliver `Response.Reasoning` and `ReasoningDelta` equal to the
  `Raw`; `GptOss20bChat` returns the reasoning before the call and checks the analysis in the
  prompt.
- Counterproof: 19 injected faults (agent forgets the reasoning, wire reads none, no
  fallback to `reasoning` when `reasoning_content` is missing or empty, an object as
  reasoning, wire sends none, field name skipped, Ollama with `reasoning_content`, SSE and
  native parser without `ReasoningDelta`/`Response.Reasoning`, Qwen3 skips it or splits the
  content anyway, Harmony puts the content before the reasoning, loses the preamble or the
  analysis, keeps it after an answer, no analysis before the last answer, analysis before
  every answer) - all fail.
- Review: Codex and the Claude finder both found that a call turn of gpt-oss with analysis
  *and* preamble (reasoning and content) made the agent loop fail at the template in the
  next step - now the preamble as `commentary`; Codex also found that DeepSeek demands
  `reasoning_content` back with tools (the draft did not send it) and that Ollama reads only
  `reasoning` (`ReasoningField`, also via `LLM_REASONING_FIELD`); the finder found an empty
  `reasoning_content` next to `reasoning`. All fixed, in the third re-review both had no
  finding.
- Green on the RTX computer under FPC and Delphi 13 (6244 assertions each; gpt-oss-20b gets
  the reasoning back before the call and keeps answering with the 17 degrees of the tool)
  and Delphi 7 (4001), under WSL aarch64 (Infer 4838, LLM 741), macOS M2 Pro (Infer 4824,
  LLM 730); the LLM suite last under Delphi 13 (740) and Delphi 7 (728).

**D5c2 done (2026-10-20): gpt-oss as a chat model (Harmony).** gpt-oss-20b runs behind
`ILlmClient`: `TNativeLlmClient` recognises it by `model_type` or by the GGUF architecture
(`RegisterNativeFamily(TGptOssModel, TBpeTokenizer, THarmonyChatTemplate,
THarmonyOutputParser)`).

- *Template* (`THarmonyChatTemplate`): the `chat_template.jinja` of revision `6cee5e8…` in
  Pascal - system message (identity, knowledge cutoff, date, reasoning effort, channels, the
  note on `functions`), developer message (the instructions of a first system message, the
  tools as a TypeScript namespace), then the turns: an answer as `final`, a turn with tool
  calls as `analysis` (its content, unless a later turn answers without a call) plus
  `assistant to=functions.NAME<|channel|>commentary json`, a tool result as
  `functions.NAME to=assistant` with the content as a JSON string, the last turn without a
  generation prompt with `<|return|>`. The tool schemas run through the template's
  TypeScript translation including its quirks, rebuilt on a tree of the Python values
  (`THarmonyJson`, recorded by the existing `PythonJson`): `str()` for enum and type lists
  (`True`, `None`), `tojson` for defaults; `" | \n"` between oneOf variants and 20 spaces
  before their default, 16 before the type of a property of a nested object (expressions
  without `-` in the tag, `lstrip_blocks` only acts before block tags); the marker for
  object variants is set in the loop where Jinja scopes it - it never takes effect; without
  `items`, `['items']` finds the method `dict.items` (true, but without a type: the same
  `any[]`). What Python would write as `repr` (an array in an enum) or what the template
  cannot take (a description that is not a string, `required`, `oneOf` or `enum` that are
  not arrays) it rejects. Options per request (`TChatTemplateOptions`,
  `EncodeWith`/`RenderWith`): `ReasoningEffort` (low, medium, high), `ModelIdentity`,
  `CurrentDate` (otherwise today, local like `strftime_now`).
- *Deliberate differences:* control tokens as ids, every text stays text (the template
  rejects a content with `<|channel|>…` - here it is text); an empty tool description
  becomes `// ` (transformers fails without); several calls in one turn get one message each
  (the template writes only the first) and a result gets the name of the call with its
  `ToolCallId` (the template: the last call); a second system message is rejected (the
  template drops it); an empty effort or an empty identity is the default (transformers
  would write it empty); `parameters` that count as true but are not an object are rejected
  (the template would write `() => any`), false ones like `null` yield no parameters, as
  there.
- *Parser* (`THarmonyOutputParser`): the messages of the answer - header up to `<|message|>`
  (`<|channel|>` and channel, `to=` before or after the channel, content type with
  `<|constrain|>`), body up to `<|end|>`, `<|call|>` or `<|return|>` (the latter two stop,
  as does `<|endoftext|>`). `analysis` becomes reasoning (`reasoning_content` as with vLLM),
  `final` and `commentary` without recipient the content, a message to `functions.NAME` a
  tool call if the body is a JSON object (in the form of `json.dumps`, as the template writes
  it back), otherwise text in the content; another recipient (a built-in tool of OpenAI,
  none offered) goes into the reasoning.
- *Client:* `NativeTemplateOptions` reads `reasoning_effort` as a field of the request
  (OpenAI) or from `chat_template_kwargs` (vLLM), plus `model_identity`; two different values
  or one that is not a string are rejected - for every family, also Qwen (as with vLLM); an
  empty value counts as none; `TNativeLlmClient.ReasoningEffort` is the default.
  `NativeDecode` draws only ids that the tokenizer knows: gpt-oss has 201,088 rows in the
  embedding for 200,019 tokens, Qwen3 151,936 for 151,669; the filler rows of gpt-oss have
  small but non-zero weights (norm 0.029 on average against 0.279), and drawing one of them used
  to abort with "outside the tokenizer".
- *Fixture* `gpt-oss-chat` from `make_reference_d5c.py`: 22 conversations (effort, identity,
  system, multi-turn, last answer with and without generation prompt, line breaks, Unicode,
  tools, tool flows with and without a later answer, two results, chains) and 415 tool
  schemas (15 designed, 400 generated over the branches of the TypeScript translation),
  rendered by transformers with a fixed date; transformers rejects 106 (all `"// " +
  non-string`).
- *Tests:* `HarmonyTemplateText` (all 437 cases text-equal, the rejected ones rejected - with
  a mini tokenizer, without a model), `HarmonyTemplateIds` (id-equal with the HF tokenizer),
  `HarmonyTemplateRules` (two calls in one turn, today's date, ten rejections, identity and
  effort), `HarmonyParser` (channels, calls, recipients before and after the channel,
  preamble, no object, built-in tool, control token in the text, aborts, stream),
  `HarmonyRequestOptions`, `DecodeDrawsTokenizerIds` (tiny-gpt-oss with a tokenizer of 80
  ids: only these, the same turns up to the first filler row), `GptOss20bChat` (the real
  model, greedy, effort low: "17 × 23" with reasoning and the answer 391, a call
  `get_weather` with `{"city": "Berlin"}`, after the result an answer with its 17 degrees).
- Counterproof: 24 injected faults in the template (oneOf separator and indentation, nested
  objects, the limit of 50 characters, `str()` of true, -0.0 as true, `required` skipped,
  analysis despite a later answer, tool result not as a JSON string, no `<|return|>`, keep
  calls after an answer, the tools line, the blank line after the instructions, empty
  arguments, oneOf default as `str()`), in the parser (analysis as content, other recipients
  as content, `<|call|>` does not stop, recipient only before the channel, an aborted or
  invalid call disappears) and in the client (effort of the request skipped, the whole
  embedding drawn, prompt without options) - all fail. Three survived at first (the limit of
  50, -0.0, a recipient on `commentary`): the reference and the test had no case for them,
  now two more schemas and the test on `commentary`.
- Review: Codex and the Claude finder both found that a header aborted by `<|end|>` stayed
  and passed its recipient on to the next message (an invented tool call was possible) - now
  forgotten, with a test; the finder also found `parameters` `null` (an MCP tool without a
  schema made the request fail, now no parameters) and empty options (now the default).
- Green on the RTX computer under FPC and Delphi 13 (6218 assertions each, gpt-oss-20b under
  both with the same answers; load 34 s, 4-5 s per request) and Delphi 7 (3977), under WSL
  aarch64 (4814) and macOS M2 Pro (4830).
- The reasoning of earlier turns did not come back here yet - added in D5c3.

**D5c1 done (2026-10-20): the tokenizer of gpt-oss (o200k).** `TBpeTokenizer` reads the
`tokenizer.json` of `openai/gpt-oss-20b` (revision `6cee5e8…`) and the tokenizer metadata
of GGUF files with the pre-tokenizer `gpt-4o`; Harmony, parser and the family follow in
D5c2.

- *Pipeline:* no normalizer (Qwen has NFC), the split expression of o200k (verbatim from
  `tokenizer.json`, `O200K_SPLIT_REGEX`), ByteLevel, BPE with `ignore_merges` (a piece that
  is itself a token is not split). The constructor takes normalizer (NFC or none) and
  expression (Qwen2 or o200k) in any combination; it rejects anything else. `ignore_merges`
  changes nothing for o200k: no token of the vocabulary falls apart through BPE alone (the
  generator checked every token that decodes as text without the replacement character
  U+FFFD and is a single piece), so it only counts for other vocabularies and is tested with
  an artificial tokenizer.
- *Expression:* by hand like that of Qwen2, as leftmost-first over the seven alternatives;
  `[^\r\n\p{L}\p{N}]?U*W+` with the give-back step of `U*` (W+ is then the last character of
  the run that lies in W), uppercase runs, digits in groups of three, `[\r\n/]*` after
  punctuation, contractions only as a suffix to a word. The classes for this lie in a second
  table (`mormot.ai.infer.unicode.o200k.inc`, `O200kClassOf`): uppercase and titlecase
  letters, lowercase letters, modifier and other letters (in both sets), marks (in both
  sets, but not `\p{L}`), digits, whitespace. Measured code point by code point with the
  regex engine of tokenizers 0.23.3, each set separately, also the two negated classes;
  letters, digits and whitespace are exactly those of the Qwen2 table, the folding of the
  contractions again ASCII plus U+017F.
- *GGUF:* `ggml-org/gpt-oss-20b-GGUF` has the same 199,998 tokens and 446,189 merges, the 21
  control tokens as control and 1069 unused filler rows up to the 201,088 rows of the
  embedding (no token). GGUF stores neither normalizer nor `ignore_merges`: `gpt-4o` gets
  `ignore_merges` like the `tokenizer.json` of gpt-oss. llama.cpp itself takes an
  approximation of the expression there and no `ignore_merges` - we follow Hugging Face.
- *Fixture* `gpt-oss-tokens` from `make_reference_d5c.py`: 3095 cases (embed-de, the cases of
  `bge-m3-tokens` and `qwen3-tokens`, 79 specific to o200k - upper/lower case, titlecase
  letters, marks, digit groups, slashes with line break, Harmony literals - and 2400 mixed:
  600 each from `make_reference.py` and `make_reference_qwen3.py`, 1200 over the o200k
  classes), each with the ids of `tokenizer.json` without added tokens (every text is text)
  and the pieces of the pre-tokenizer as byte offsets. The `tokenizer.json` is not in the
  repo (`vendor/models/gpt-oss-20b/`, 27 MB).
- *Tests* (`test.infer.harmony`): `O200kClasses` (samples, each class against the Qwen2
  table for all code points, the numbers of the generator), `O200kSplitMatchesReference`
  (all cases piece-equal, without a model), `O200kPipeline` (`ignore_merges`, no NFC, the
  combinations, three rejections), `O200kIdsMatchReference` (all cases id-equal, decoding
  returns the text), `O200kTokens` (sizes, the Harmony control tokens, literals stay text),
  `O200kGguf` (the real file: every token equal, all cases id-equal).
- Green on the RTX computer under FPC and Delphi 13 (6140 assertions each, with the real
  GGUF file), under WSL aarch64 (4745) and on the M2 Pro (4761).
- Counterproof: 20 injected faults in the expression (give-back step of `U*`, the classes of
  U, W, prefix and punctuation, contraction, digits in groups of four, no `/`, no optional
  space), in the pipeline (NFC always, `ignore_merges` never or not read, GGUF `gpt-4o` with
  NFC, the pair `vocab.json` + `merges.txt` without NFC) and in the ASCII table - 15 fail
  directly, the pair without NFC locally with the Qwen3 model (it is missing in the mutation
  environment). Four survive and are equivalent: prefix first or last (in alternative 1 and
  in 2) and a mark as prefix (a mark lies in U and W, the piece ends at the same place), `W*`
  after `U+` (alternative 2 only comes into play if no W follows).
- Review: Codex without finding (compared all reference texts with its own reimplementation),
  in the re-review two wrong statements of this documentation (now corrected); the Claude
  finder without finding in the code (300,000 random strings against a backtracking engine),
  but four imprecise places in the docs (an outdated gap in the backlog, the check of
  `ignore_merges` described too broadly, "identical to Hugging Face" instead of to the
  tokenizers library without added tokens, the composition of the cases) - corrected.

**D5b2 done (2026-10-20): gpt-oss from GGUF.** `TGptOssModel` reads the architecture
`gpt-oss` of llama.cpp; checked with a tiny GGUF and with `ggml-org/gpt-oss-20b-GGUF`
(revision `15dcfc7…`, `gpt-oss-20b-MXFP4.gguf`, converted from the same checkpoint revision
`6cee5e8`).

- *Metadata* as in the published file: sizes, `expert_*`, `attention.sliding_window` (the
  even layers slide, like `set_swa_pattern(2)`), `rope.scaling.type` yarn with `factor`,
  `original_context_length` and `yarn_beta_fast`/`_slow` (if they are missing: 32 and 1; the
  published file has them, written by a newer converter than the llama.cpp state pinned in
  UPSTREAM_BASE, which takes the betas only from the context parameters). llama.cpp fixes
  the SwiGLU limit 7 and alpha 1.702 in the code (no key) - so do we. `truncate` false like
  the checkpoint; llama.cpp itself rounds the bounds of the YaRN correction range
  (floor/ceil, so like `truncate` true) and thus deviates slightly from transformers.
  Rejected: a `rope.scaling.attn_factor` or `yarn_log_multiplier`, another scaling type, a
  missing `output.weight`.
- *Tensors:* 19 per layer - `attn_q/k/v/output` with bias, `attn_sinks.weight`, `attn_norm`,
  `post_attention_norm`, `ffn_gate_inp` with bias, `ffn_gate_exps`/`ffn_up_exps`/
  `ffn_down_exps` (gate and up already separate, MXFP4 in place via `GgufExperts`) with their
  biases. `CheckScales` checks the MXFP4 blocks of a GGUF file (a block outside the exact
  range must hold only zeros).
- *Fixture* `tiny-gpt-oss/gguf` from `make_reference_d5.py`: `tiny-gpt-oss/mxfp4` as the
  converter writes it, with the keys of the real file; the repacking of the blocks reads
  ggml's own `dequantize_row_mxfp4` back as the values of the checkpoint. `bf16.gguf`
  (matrices in BF16), `q8_0.gguf` (matrices and embedding in Q8_0 like the real file),
  `betas.gguf` (betas 16 and 2) and seven broken variants.
- *Tests:* `GptOssGguf` - against the safetensors folder with `swiglu_limit` 7 (the limit
  that llama.cpp sets): the same settings, all experts byte for byte equal, the logits of
  all positions bit-equal; `q8_0.gguf` up to 0.042 (cosine 0.99985); the betas of the file;
  seven rejections. `GptOss20b` now also checks the real GGUF file: all 768 experts byte for
  byte equal to the repacking from safetensors, against transformers logits at cosine
  0.9997-0.9999 (chat turn 0.990, max. 3.1; the Q8_0 matrices add to the Q8_0 effect of the
  activations), greedy 16 of 16 except case 0 (deviates at step 3, where the reference had a
  lead of only 0.067). Load 4.8 s (in place) instead of 20 s.
- Counterproof: 11 injected faults (betas not read, the odd layers slide, another SwiGLU
  limit, `truncate` true, `attn_factor` or tied head accepted, norms swapped, gate and up or
  their biases swapped, tensor count, MXFP4 scales not checked) - all fail. The tied head
  survived at first: the test looked for "tied" in the error text, and that is already in
  the file name `bad-tied.gguf`.
- Review: Codex without finding (also checked the fixture hashes and the tensors against
  safetensors); the Claude finder found that the pinned llama.cpp state does not know the
  beta keys (now documented: the real file has them), a misplaced comment and an
  expectation that was too soft in the case without an index (now with the file name).
- Green on the RTX computer under FPC and Delphi 13 (6060 assertions each, the real GGUF
  file under both with the same values) and Delphi 7 (3839) and on the M2 Pro (4690).

**D5b done (2026-10-20): MXFP4 and gpt-oss-20b on the CPU.** The published
`openai/gpt-oss-20b` (revision `6cee5e8…`, MXFP4 experts, three part files) runs on the CPU
and matches transformers in float32; GGUF for gpt-oss follows (D5b2), then tokenizer and
Harmony (D5c) and the devices (D5d).

- *Type* `idtMXFP4` (`TInferBlockMxfp4` like ggml `block_mxfp4`: one E8M0 exponent, 16 bytes
  of E2M1 nibbles, value j in the low half and j + 16 in the high half, 17 bytes per 32
  values); GGUF type 39. `InferRowToF32` returns 2^(e-127) times the E2M1 value, exactly;
  from e = 253 this can exceed Single, then the infinity is written as bits (Delphi would
  raise on a float overflow).
- *Computation:* an MXFP4 block becomes a Q8_0 block - the doubled E2M1 values (0, 1, 2, 3,
  4, 6, 8, 12 and negative, like `kvalues_mxfp4` of ggml) as int8, 2^(e-128) as the FP16
  scale. This is exact for e 104..143 (FP16 holds 2^-24..2^15), and the existing Q8_0 kernels
  compute with it, with Q8_0 activations like ggml. gpt-oss-20b uses e 115..136 (all 597
  million blocks counted). A block outside the range must hold only zeros (+0 or -0),
  otherwise the loaders reject the file. The fast path unpacks per tile (16 outputs) as with
  Q4_0/Q5_0; `InferMxfp4Unpack` exists for this (AVX2 `vpshufb`, NEON `tbl`, equal to the
  Pascal routine for every byte and every exponent).
- *Part files:* `TSafeTensorsFile.OpenFolder` takes `model.safetensors`, otherwise the files
  of `model.safetensors.index.json` (the order of transformers); `CreateFromIndex` checks
  each file as before and the `weight_map` against the files in both directions: no tensor
  is missing, none is superfluous, none lies in another file, no name twice, only plain file
  names next to the index (no path, no drive, nothing hidden). A file that the map does not
  name does not belong to the checkpoint and is not opened. The decoder opens its folder
  through this.
- *gpt-oss:* `quantization_config` with `quant_method` mxfp4 is accepted (anything else
  rejected); the experts then come from `gate_up_proj_blocks`/`_scales` and
  `down_proj_blocks`/`_scales` - rows are outputs, gate and up alternating, byte j holds
  value 2j in the low half and 2j + 1 in the high half. Repacked into the block form of ggml
  at load time (`TDecoderModel.OwnMxfp4`, one field per matrix kind for all experts of a
  layer) and checked; they stay MXFP4, which `aWeights` also demands (the other matrices
  follow `aWeights`).
- *Fixtures:* `mxfp4` from ggml itself (`quantize_row_mxfp4_ref`, `dequantize_row_mxfp4`,
  `ggml_vec_dot_mxfp4_q8_0` of the lembed oracle); `tiny-gpt-oss/mxfp4` - the configuration
  of `tiny-gpt-oss` with MXFP4 experts as in the real checkpoint, two files with an index, a
  zero block with e 0 and a -0 block with e 255; transformers reads at load time exactly the
  values that the generator wrote. `gpt-oss-20b`: four prompts (text, German, code, a chat
  turn via the template), each with ids, logits of the last position, the last row of every
  state and 16 greedy tokens. Generated on the RTX computer (Windows, 96 GB) in an
  environment with the same pins: the experts stay BF16 (the MXFP4 values are exact there)
  and become float32 per expert only on use - so about 50 GB suffice instead of 84.
- *Result gpt-oss-20b* (RTX computer, fast backend, F32 around the MXFP4 experts): text,
  German and code with logits at cosine 0.99999 (max. 0.12), greedy 16 of 16; the chat turn
  (78 tokens with Harmony tokens) at 0.9933 (max. 3.27), greedy likewise 16 of 16. This is
  the Q8_0 effect, not an error: transformers itself with Q8_0-quantised expert inputs is at
  0.99258 (max. 3.32) for the chat turn and at 0.9999 for the others (measured with a helper
  script that quantises the expert inputs in transformers like `quantize_row_q8_0`; not in
  the repo). Load 20 s.
- *Speed* (RTX computer, i9, 64 prompt tokens, 32 new): F32 around the experts prefill 39,
  decode 5.3 tokens/s; Q8_0 around the experts prefill 42, decode 7.6. Measured per token in
  decode: the 288 MXFP4 linears 160 ms with the Pascal unpacking, 75 ms with the SIMD
  unpacking (this is why the kernel exists); the remaining Q8_0 matrices including the head
  41 ms.
- *Tests:* `Mxfp4LikeGgml` (unpacking bit-equal to ggml, also outside the exact range; the
  Q8_0 blocks exact precisely there; linear against ggml), `LinearMxfp4MatchesReference`
  (unpacking against the definition for every byte and every exponent, kernel = Pascal,
  exact = reference bit-equal, float within tolerance), `SafeTensorsIndex` (27 checks),
  `GptOssMxfp4` (expert 3 of every layer like transformers, the zero blocks accepted, all
  states, fast path, Q8_0 around MXFP4, six rejections), `GptOss20b` (skipped without
  `vendor/models/gpt-oss-20b`).
- Review: Codex found that the index loader applied the size limit only after reading the
  whole file (now beforehand via the file size) and a duplicate `weight_map` key at the top
  (mORMot would take the first, Python the last: now rejected); the Claude finder found two
  numbers in the docs and that the test did not check the exponents of the zero blocks (now 0
  and 255).
- Green on the RTX computer under FPC and Delphi 13 (5813 assertions each, gpt-oss-20b under
  Delphi 13 with the same values as FPC) and Delphi 7 (3815; there without the 20b model, 32
  bit), on the M2 Pro (4666) and under WSL aarch64 (4647, the NEON kernel).
- Counterproof: 28 injected faults (exponent 0/1, nibble swapped, no or too late infinity, a
  wrong E2M1 value, the range from 105, the unpacking to Q8_0 on both paths and in the AVX2
  kernel, every check of the index, nibble pairs, gate/up rows, down rows, the scale of the
  neighbouring block, the exponent range, -0 as a value, every quantisation, the biases ...) -
  all fail. The range from 105 survived at first because the test used the constant itself;
  it now checks with fixed bounds.

**D5a done (2026-10-19): gpt-oss on the CPU.** The computation of gpt-oss, against
transformers 5.19 with a tiny model; the published weights (MXFP4), GGUF, the o200k
tokenizer, Harmony and the devices follow (D5b to D5e, [backlog.md](backlog.md)).

- `mormot.ai.infer.model.gptoss`: `TGptOssModel` (`model_type` `gpt_oss`) reads
  `config.json` - `rope_parameters` (transformers 5) or `rope_scaling` with `rope_theta` at
  the top (transformers 4, as it is for `openai/gpt-oss-20b`), `layer_types` (otherwise the
  even layers slide, like `GptOssConfig`), `sliding_window` (otherwise 128), `swiglu_limit`
  and `swiglu_alpha` (otherwise 7 and 1.702; the real configuration names no alpha). Without
  RoPE entries the YaRN of `GptOssConfig` (32 over 4096, betas 32/1, `truncate` false);
  `null` as in transformers: `factor` = `max_position_embeddings` / original,
  `attention_factor` none, `head_dim` = hidden / heads, `num_key_value_heads` = heads.
  Rejected (in D5a): `quantization_config` (since D5b: MXFP4), `attention_bias` false, tied
  embeddings, another `rope_type`, a RoPE key that we do not read (`mscale` ...), a `factor`
  of 0 or below.
- *Experts in the layout of transformers 5:* `gate_up_proj` is `[experts, hidden, 2 *
  width]` with gate and up alternating in the columns, `down_proj` `[experts, width,
  hidden]` - both transposed relative to `nn.Linear`. At load time re-sorted per expert into a
  gate, up and down matrix (`TDecoderModel.MatrixOf`: F32 taken over, otherwise quantised row
  by row to Q8_0/Q4_0 like `Matrix`), the biases separated likewise.
- *Decoder:* `TDecoderLayer` has `OBias`, `Sinks`, `RouterBias` and flat
  `ExpertGateBias`/`ExpertUpBias`/`ExpertDownBias`; `TDecoderConfig` has `SwiGluLimit`/
  `SwiGluAlpha` and the YaRN fields (`RopeFactor`, `RopeOriginal`, `RopeBetaFast`/`Slow`,
  `RopeTruncate`, `RopeAttention`). `TDecoderModel.Extras` reports what a model needs beyond
  attention, RMSNorm and the plain SwiGLU; `TQwen3Vulkan` and `TQwen3Cuda` reject a model
  with extras until they compute it.
- *Backend:* `CausalAttention` takes `aSinks` (one logit per head enters every softmax,
  without a value: the weights of the keys add up to less than 1), reference and fast path;
  `SwiGlu` with `aLimit > 0` the clamped variant (gate clamped above, up clamped on both
  sides, `(u + 1) * g * sigmoid(alpha * g)`, every step rounded in float32). The router
  selects as before by softmax over all logits with renormalisation - this is the same as the
  softmax over the selected logits of gpt-oss.
- *YaRN* in `CheckConfig` (`YarnFrequencies`): the frequencies below the correction range
  stay (extrapolation), those above are divided by the factor (interpolation), a ramp in
  between; the range bounds in double as in Python, every tensor step in float32. `Rotary`
  multiplies cos and sin by the attention factor (0.1 ln f + 1 or `attention_factor`). Since
  the devices fetch their factors via `Rotary`, they already compute YaRN too.
- *Fixture* `tiny-gpt-oss` from `tools/infer-ref/make_reference_d5.py`: 3 layers (window 5,
  full, window 5), 8 experts, top-3, `head_dim` 24, YaRN with `truncate` false (the ramp lies
  in the middle of the 12 frequencies), sinks, all biases, `swiglu_limit` 0.8 (the clamp
  changes about a third of the values, checked by the generator); plus the RoPE factors of
  positions 0..63 and of two variants (`truncate` true; `attention_factor` with other betas).
  The biases on the residual path (`o_proj`, `down_proj`) are kept small, otherwise one
  direction wins and greedy repeats a token. `tiny-gpt-oss/narrow`: 2 layers with experts of
  width 16 at hidden 64 (a row of `down_proj` is longer than one of `gate_up_proj`).
- *Tests:* `GptOssMatchesReference` (YaRN factors, all states, cache = full run bit-equal,
  prefill in two pieces, greedy over 24 tokens), `GptOssQuantized` (F32 on the fast backend,
  Q8_0 exact and float; Q8_0 against FP32 apart by up to 0.49, cosine 0.9968 - the clamp at
  0.8 and the top-3 router are sharp in this tiny model), `GptOssConfig` (transformers-4
  form bit-equal, the defaults, both YaRN variants against their reference, 14 rejections,
  a surplus tensor), in `test.infer.fast` sinks on all paths against the definition (a sink
  of -1e30 takes nothing, one of 80 takes everything) and the clamped SwiGLU bit-equal on all
  paths and in float32 steps, `GptOssRefused` on Vulkan and CUDA.
- Review: the Claude finder and Codex both found the row buffer in `LoadExperts` too small
  (a row of `down_proj` has hidden values, the buffer held 2 * width - a heap overflow when
  hidden > 2 * width; fixed, `narrow` checks it) and `factor: null`, which silently switched
  YaRN off; the finder found the two bench demos that still overrode `CausalAttention` and
  `SwiGlu` with the old signatures; Codex found `attention_factor: null` and, in the
  re-review, `head_dim`/`num_key_value_heads: null`, which transformers derives. The last
  re-review had no finding.
- Green on the RTX computer under FPC and Delphi 13 (5440 assertions each) and Delphi 7
  (3665) and on the M2 Pro (4515). Counterproof: 37 injected faults (sink not in the
  denominator on both paths, sinks discarded, each of the three clamps and the +1 of the
  SwiGLU, every bias gone or from the wrong expert, YaRN without factor, without ramp
  clamping, without rounding up, without attention factor, gate and up or their biases
  swapped, down not transposed, wrong defaults, the counting of the tensors, the small buffer,
  the rejection on the devices ...) - all fail. A test for the precedence of theta in
  `rope_parameters` was added only through the counterproof.
- *Trap (macOS):* FPC 3.2.4 on aarch64-darwin compiles `TDocVariantData.D[name] := value` so
  that 0 is stored (constant as well as variable; `I[]` and `AddOrUpdateValue` with a variant
  are correct). Our source code does not use the setter; the tests write floating-point
  values via `SetFloat` (variant).

**D4b done (2026-10-19): sliding window and NoPE on Vulkan and CUDA.** Until now both devices
rejected such models (D4).

- *Window:* `attention.comp`, `flash.comp`, `attndec.comp` and `attention`/`attention16` in
  `tools/cuda/ops.cu` get `window` (0: none). Every query already had its key range
  (`j0`/`j1`, distributed over the splits); it now starts at `total - window` instead of at
  0, and the splits divide only the window. Keys before it are not read, not merely masked.
  The ranges still grow with the row, so `lo`/`hi` per block in `flash.comp` and
  `attention.comp` remain correct unchanged.
- *NoPE:* `qkrope.comp` and `qkrope`/`qkrope16` get `rope` (0: q and k unrotated, as the CPU
  leaves them - not computed with the factors 1 and 0, so NaN and infinity are also correct).
- *Cache:* on the device the cache of every layer holds all rows (like
  `TDecoderContext.FullCache` on the CPU); a device context can thus go back to any length
  (`Restorable` holds for all). The narrow cache of the CPU only saves memory; it will come
  to the device when a model shows that it is worth it (for gpt-oss-20b, whose half of the
  layers have a window of 128, it saves almost half of the KV memory at long context).
- *One row per block for window layers:* a block computes the values of all keys `lo`..`hi`
  of its queries, those outside the range of a query with weight 0 - and 0 times a NaN or
  infinite value gives NaN (Codex in the review). A window layer with several rows therefore
  runs with `RowBlock` 1 (all queries of a block share one range) via `attention.comp` or
  `attention`, with its own splits; layers without a window as before. A mask in the value
  loop would have been the direct solution, but costs too much under Vulkan on the RTX 5090
  (Qwen3-0.6B Q8_0, prefill 4000 tokens 9750 -> 5490 tokens/s, decode -18 %; as a selection
  on the weight still -32 % and -12 %, branching per tile likewise), under CUDA 4-10 %. At
  the causal edge of a prompt chunk the earlier rows of a block keep summing the values of
  later rows with weight 0, as since phase 4c - this would affect only a model whose values
  are themselves already NaN or infinite. Measured afterwards unchanged: Vulkan prefill 4000
  9694 against 9750, decode 345 against 342; CUDA 10075 against 9950, 371 against 376
  (noise). The head block of a window layer is that of `attention.comp` (at most 8 queries),
  even if the chunk computes `flash.comp` with 32 - fixture `tiny-qwen3-sliding/g16` (16
  heads on one KV head, from `make_reference_d4b.py`) checks this; with the head block of
  `flash.comp` it fails.
- `TQwen3Vulkan`/`TQwen3Cuda` take window and NoPE per layer from `Config.Spec`; the
  rejection is gone. Push records and kernel parameters extended by `Window` and `Rope`
  respectively, SPIR-V and PTX regenerated.
- *Tests:* `SlidingWindowMatchesCpu` on both devices with `tiny-qwen3-sliding` (window 5) and
  `tiny-smollm3` (window 6 and NoPE layer): prompt over two chunks, the window wraps around
  dozens of times, both cache formats, one range and one range per key, Vulkan also
  `flash.comp` and `attndec.comp`, CUDA the decode steps as a graph; then back to 3 tokens
  (behind the window) and 20 different ones from there, against a recomputation of the CPU.
  Under Vulkan this runs via `CheckAttentionRanges`, now for every family of
  `NewDecoderModel` and with this jump back also for the previous models. `OpsMatchCpu`
  (CUDA) checks the kernels individually: window 3, 5, 64, 1 (only itself) and one over all
  keys, in ranges, with and without head norm, NoPE alone and with window; the keys and
  values before the window are NaN - if they were read, they would show through.
- Green on the RTX computer under FPC and Delphi 13 (5182 assertions each) and Delphi 7
  (3407), on the Adreno X1-85 (Vulkan suite 860, the window tests then once more with `g16`)
  and the M2 Pro (MoltenVK, 4257). Counterproof: 13 injected faults - the window skipped in
  `attention.comp`, `flash.comp`, `attndec.comp` and `ops.cu`, one too far in
  `attention.comp`, the rotation despite NoPE in `qkrope.comp` (q and F16 keys) and `ops.cu`,
  no window or always RoPE from Pascal (Vulkan and CUDA), the shared splits for window
  layers, the head block of `flash.comp` for a window layer - all fail.
- Review: the Claude finder found an outdated test name in the D4 section; Codex found the
  weight 0 times NaN over the shared key range of a block (above, solved via one row per
  block); in the re-review both found the head block that was too large (fixed, with `g16`
  as a test). The last re-review had no finding.

**B13 done (2026-10-19): CPU computation bit-equal under Delphi 13 and FPC.**
Occasion: Qwen3-30B-A3B gave different logits on the CPU under Delphi 13 than under FPC
(against the GPU with a given expert choice cosine 0.9975 and argmax 15 of 16 instead of
0.9995 and 16).

- *Narrowed down* with a check program that computes the same inputs under both compilers on
  the RTX computer (AVX2) and compares every result bitwise: all operations of the two CPU
  backends (linear F32 and Q8_0, RmsNorm, SwiGLU, RoPE, attention, softmax), the tiny model
  in F32 and Q8_0 and Qwen3-0.6B over all 28 layers were already bit-equal. Deviating only
  the MoE block, from the MLP output of layer 0.
- *Cause:* the weighting of the experts, `dst^[i] := dst^[i] + w * src^[i]` in `single`.
  Delphi Win64 without `{$EXCESSPRECISION OFF}` computes a `single` expression in `double`
  and rounds once, FPC rounds after the product and after the sum (like the float32
  reference). The RTL `Exp` in the router was not the cause.
- *Fixed:* all 24 units under `src/infer` set the directive (Delphi x64 only; Delphi 7
  computes on the x87 and is left out), the rule is in `CONCEPT.md` §1. Afterwards
  bit-equal: all operations, the tiny models (dense and MoE) and Qwen3-30B-A3B over all 48
  layers up to the logits, prefill and decode step.
- *Speed (Delphi 13, CPU, `llm-bench`, mean of two runs):* Qwen3-0.6B Q8_0 decode 68.7 ->
  71.1 tokens/s, prefill 658 -> 720; Qwen3-30B-A3B Q4_K_M decode 11.9 -> 13.6, prefill 62 ->
  75 - the conversions to `double` and back are gone (share of `add` in prefill from 9 to
  2 %).
- *Tests:* the Delphi exception in `Qwen3MoeGgufMatchesCpu` (CUDA and Vulkan) is gone: argmax
  16 of 16 instead of at least 15. Delphi 13 now reaches the same numbers as FPC (cosine
  0.99948, 162 of 1344 routes chosen differently, largest router margin 0.052).
  Counterproof: without the directive in `decoder.pas` the test fails under Delphi 13 on
  both GPUs (15 of 16, cosine 0.9975).
- `mormot.ai.vectorstore.native` also sets the directive (`DotRow` sums `single` products;
  the tests there keep to 1e-6 and stay green, 301 under Delphi 13).
- Green on the RTX computer under FPC and Delphi 13 (4996 assertions each) and Delphi 7
  (3325). FPC does not compile the directive, nothing changes for the M2 Pro and Adreno.
  Review: Claude finder and Codex without finding; the finder named the vector store, added
  afterwards.

**B15 done (2026-10-19): Q8_0 as default, `MaxContext`, quickstart demo.**
The occasion was neural-api (`LoadModel(dir)` and `ChatReply`, int8 as default): the entry
point should be just as short with us.

- *Default (user decision):* `TNativeLlmClient.Create(folder)` now quantises the matrices to
  Q8_0 at load time - a quarter of the memory of F32, roughly double the decode speed.
  Whoever needs token equality with transformers (tests, comparisons) passes `idtF32`; the
  client tests now do this explicitly, `Qwen3ChatClientQ8` checks the default. The finding
  of phase 2 remains correct: Q8_0 can tip a close decision (the weather question). GGUF
  files are not affected, they load their types as stored.
- *Context:* The KV cache has always grown only with the conversation (doubling, up to
  `MaxPositions`, on CPU and GPU). New is `TNativeLlmClient.MaxContext` (0 = the length of
  the model, 40960 for Qwen3): a longer prompt is rejected, a longer answer ends with
  `lfrLength`; this keeps the cache below roughly double the cap (since B32 at least 256
  tokens, `DECODER_MIN_CACHE`). Below that
  `NativeDecode` takes an `aMaxContext`. Tests: `DecodeOnTinyModel` (the same rules with cap
  100, a cap above `MaxPositions` extends nothing), `Qwen3ChatClientQ8` (cap below the prompt
  rejected, cap = prompt gives exactly one token).
- *Demo:* `demos/llm/llm-quickstart.lpr` - folder or GGUF file, one question, the answer
  streamed, optionally `vulkan` or `cuda`; plus a snippet of ten lines in the README. Run on
  the RTX computer under FPC, Delphi 13 and Delphi 7 on CPU, Vulkan and CUDA, with folder
  and GGUF, also Qwen3-30B-A3B on CUDA; the README snippet under FPC in WSL. Entered in
  `build-demo.sh` and `build-delphi-demos.ps1`.
- Green on the RTX computer under FPC and Delphi 13 (4996 assertions each) and Delphi 7
  (3325) and on the M2 Pro (4175). Counterproof: default back to F32, cap skipped, cap
  beyond `MaxPositions`, the client does not pass `MaxContext` through - all four fail.
  Review: Claude finder without finding; Codex: a later lowering of `MaxContext` does not
  shrink the contexts in the prompt cache - now described at the property, with `Cache.Slots
  := 0` as a remedy.

**B14 points 1, 2, 4 and 5 done (2026-10-19): BF16/F16 rows, tokenizer from `vocab.json` + `merges.txt`, F16 KV cache, buffer per worker.**
The remaining feedback from flydev from the TTS project (backlog B14).

- *Point 1:* `InferRowToF32` widens BF16 and F16, bit by bit via `PCardinalArray` (a NaN
  never enters the FPU, important under Delphi 7). The decoder now uses `InferRowToF32` for
  this instead of its own loops (`WidenTensor` over the whole tensor as one row, `WidenRow`
  is dropped); the same computation, so nothing cost. Test `RowToF32Widens`: zero and minus
  zero, normal numbers, smallest subnormal, largest finite value, both infinities, NaN with
  payload, row 1 of 2 and no value beyond `aCols`.
- *Point 2:* `TBpeTokenizer.CreateFromVocabMerges(vocab.json, merges.txt)`, the files of
  transformers' `Qwen2Tokenizer`. The older pair does not carry the pipeline in itself; the
  class can only do that of Qwen2 (NFC, split with the Qwen2 regex, ByteLevel). Instead of
  GPT-2 as the default (as it stood in the plan), the constructor therefore checks what the
  folder says: a `tokenizer_config.json` next to it must name `Qwen2Tokenizer(Fast)` and
  must not set `add_prefix_space`. Rebuilt as transformers 5.19 loads it (checked against the
  source code and with experiments):
  - Added tokens from `added_tokens_decoder`, without it (older folders) from
    `added_tokens.json`; transformers renumbers them consecutively behind the vocabulary,
    so the ids must lie exactly like this, and no content may already be in the vocabulary.
  - Every named special token must be an added token: a missing one would be appended by
    transformers with a new id, an entry of the vocabulary it recognises in the text as a
    whole (`Encode` does not). Checked are every key on `_token`, `extra_special_tokens`,
    `additional_special_tokens`, `model_specific_special_tokens`, from the config and
    (without decoder) from `special_tokens_map.json`. If one of `unk_token`, `eos_token` and
    `pad_token` is missing, the default of `Qwen2Tokenizer` (`<|endoftext|>`) applies to it.
    Deliberately without transformers' precedence rules between the files and lists (the
    review rounds always found new special cases in them): everything that is read is
    checked. A folder whose files contradict each other can thus be rejected although
    transformers loads it - none is accepted whose ids deviate.
  - Rejected, because transformers then reads something else or appends tokens that
    `Encode` does not append: a `tokenizer.json` next to it (that is what `Create` is for),
    a file with `tokenizer.model`, `tiktoken.model` or `tekken.json` in its name; in the
    config `fast_tokenizer_files`, an embedded `vocab` or `merges`, `add_bos_token` or
    `add_eos_token`; two added tokens with the same content (transformers then renumbers).
  - `merges.txt` like the Rust parser of tokenizers, which transformers 5.19 uses: every line
    that starts with `#version` skipped; empty lines, surrounding spaces and more than one
    space rejected; LF or CRLF.
  Qwen3-TTS ships exactly this pair without `tokenizer.json`: `vocab.json` is byte-equal to
  that of Qwen3-0.6B, `merges.txt` equal except for the missing header line, plus 7 more
  added tokens (`<tts_pad>` = 151671 etc.). transformers 5.19.0 on the TTS folder gives the
  reference ids for all 2416 cases of `qwen3-tokens` (except for the known cases in which it
  reads control token literals in the text as control tokens). Tests: `VocabMergesFiles`
  (without a model, 53 checks: every rule above accepted and rejected) and
  `VocabMergesMatchTokenizerJson` (the pair of Qwen3-0.6B, copied without its
  `tokenizer.json`, = its `tokenizer.json`: every token, every added token, the reference
  ids; the pair of Qwen3-TTS by SHA-256 at revision `85e237c`: 151676 tokens, the Qwen3
  tokens unchanged, the reference ids).
- *Point 4 (decision 2026-10-19: the default stays F16, no switching by length):* Measured
  with `llm-bench` (Qwen3-0.6B Q8_0, RTX 5090, 64 new tokens, `LAI_KV_F32=1` for F32):

  | Context | CUDA F16 / F32 | Vulkan F16 / F32 |
  |---|---|---|
  | 200 | 403 / 392 tokens/s (+3 %) | 362 / 355 (+2 %) |
  | 4000 | 372 / 344 (+8 %) | 347 / 328 (+6 %) |
  | 16000 | 235 / 178 (+32 %) | 212 / 183 (+16 %) |

  Plus half the memory. The error (logits about 1e-3 instead of 1e-4) does no harm where
  every step ends in a token id; it grows where floats are fed back step by step
  (`ForwardEmbeds` loops of a language model: talker of Qwen3-TTS 7e-3 instead of 3e-5, at
  flydev 2.3e-2). A switch by length would have made a context compute differently depending
  on its history and saves little at short context anyway. Instead `KvF16` (Vulkan, CUDA) and
  `ForwardEmbeds` say what F16 brings and costs and when to turn it off.
- *Point 5:* `TInferThreadPool.RunWorkers` with `TOnInferWorkerItem = procedure(aItem,
  aWorker)`: `aWorker` is 0 for the calling thread, 1..`Workers` for those of the pool; during
  a run an index is exactly one thread. A job creates `Workers + 1` buffers before the run
  and takes the one of its index. `Run` stays as it was (shared `Start`). Measured on the
  RTX computer (32 threads, 20000 items with 16 KB of intermediate buffer each): Delphi 13
  67 ms with an allocation per item against 12 ms with a buffer per index; FPC 7 ms either
  way (its heap works per thread) - so flydev's finding is a Delphi matter, the rule is now
  stated at the pool. Test `ThreadPoolWorkerIndex`: every item once, index in 0..`Workers`,
  the same thread for an index over 3000 runs, no thread with two indices, the workers took
  part, an exception reaches `RunWorkers`, `Run` afterwards, without workers everything with
  index 0.
- Green on the RTX computer under FPC and Delphi 13 (4985 assertions each) and Delphi 7
  (3318), on the Adreno X1-85 (Vulkan suite 805; the new CPU tests natively on Windows ARM)
  and the M2 Pro (4164). Counterproof: 42 injected faults over all rounds (BF16/F16 shift and
  row offset, half a tensor in the decoder, every rule of the tokenizer switched off
  individually, worker indices swapped or constant, the job keeping the index after `Run`) -
  all fail.
- Review: the Claude finder and Codex found, in five rounds, mainly how exactly transformers
  5.19 loads a folder without `tokenizer.json` (precedence of the files, defaults of
  `Qwen2Tokenizer`, renumbering of the added tokens, a `tokenizer.json` next to it), plus the
  pool test that depended on the scheduler (now `WaitForPeer`). At the user's request the
  conclusion was made by a Fable reviewer without Codex, with its own experiments in
  transformers: `merges.txt` is read in 5.19 by the Rust parser of tokenizers (every
  `#version` line skipped, empty lines and margins rejected), and a special token from the
  vocabulary is recognised by transformers in the text as a whole - both adopted, the
  re-review without finding.

**B14 points 3 and 6 done (2026-10-19): embedding rows, decoder stack, `ForgetWeights`.**
The occasion is flydev's TTS project (backlog B14): he had to rebuild the pass of
`TQwen3Vulkan` in order to feed finished embeddings instead of token ids, and ran into stale
weights in the GPU cache.

- `TDecoderModel.ForwardEmbeds`: rows `[n, Hidden]` instead of ids, on CPU, Vulkan and CUDA
  (`TDecoderDevice.ForwardEmbeds`, `Chunk` takes ids or rows). Rows from `Embed` give the
  logits of the ids bit-equal; ids and rows can be mixed across chunks (text with image or
  audio rows inserted). A position with a row has the id -1 in the cache: `Common` never
  matches it, `Reuse` stops there.
- `TDecoderModel.CreateStack`: a decoder as one stack of a larger checkpoint - the settings
  from an object of `config.json` (path with dots, e.g.
  `talker_config.code_predictor_config`), the tensors under a prefix instead of `model.`,
  its own embedding (or none: then only `ForwardEmbeds`) and its own head; the only check is
  that every tensor under `<prefix>layers.` is understood. For a stack `TQwen3Model` takes a
  multimodal RoPE (`mrope_section`, sum = head_dim / 2, type default) as an ordinary RoPE:
  the same angles as long as the three position components are equal (a sequence in order,
  as with the talker of Qwen3-TTS; Codex confirmed it in the source code of Qwen3-TTS).
- `TInferBackend.ForgetWeights(aFrom, aTo)`: Vulkan and CUDA discard every device copy whose
  host memory touches the range, and raise `WeightEpoch` (whoever has uploaded weights looks
  them up anew). A `TDecoderModel` forgets its weights on release on its backend, a
  `TQwen3Vulkan`/`TQwen3Cuda` on its own, `TXlmrModel` likewise. *New rule:* release a model
  before its backend (the library does so everywhere).
- In the test the trap really occurred: after releasing the talker, the widened BF16 weights
  of the predictor lay at the same addresses with the same sizes - the GPU computed with the
  weights of the talker (logits cosine 0.04) until the device forgot on release.
- *Tests:* `EmbeddingRows` (bit-equal, mixed, ids in the cache, `Reuse`, `Common` with a
  negative id), `StackFromCheckpoint` (fixture `tiny-qwen3/stack` from
  `make_reference_b14.py`: the same bits as the model, path with dots, without embedding;
  rejected: an unknown layer tensor, MRoPE with a missing frequency or a section that is not
  positive, scaled RoPE, missing object, missing head, no prefix), `Qwen3TtsStacks` against
  flydev's reference `qwen3-tts-lm` (PyTorch float32; model by hash from the manifest): every
  state of the talker up to 1.8e-4, its logits up to 1.3e-5, the 15 logit rows of the code
  predictor up to 8.2e-5, all greedy codes equal; on CUDA, Vulkan (RTX 5090) and the Adreno
  `Qwen3TtsOnDevice` (talker logits up to 2.9e-5 with KV cache in floats),
  `EmbeddingRowsOnDevice` (bit-equal to the ids, mixed, 300 rows over two chunks) and
  `ForgetWeightsServesNew` (old copy without the call, new one after it, other weights
  remain, device and model forget on release).
- Green on the RTX computer under FPC and Delphi 13 (4882 assertions) and Delphi 7 (3215), on
  the Adreno X1-85 (Vulkan suite 805) and the M2 Pro (MoltenVK, 4071, without the TTS model).
  Counterproof: 13 injected faults (ids 0 instead of -1 on CPU and CUDA, `Common` matches
  negative ids, prefix cut off wrongly, layer tensors not counted, MRoPE sum not checked,
  model_type also checked for the stack, every chunk from row 0 on Vulkan and CUDA, buffers
  not moved when shifting together, weights starting only inside the range forgotten, device
  and model forget nothing on release) - all fail. Review: the Claude finder named the new
  release order, negative ids in `Common` and unchecked MRoPE sections (in the re-review: a
  test for this); Codex the missing 32-bit skip of the TTS test (3.6 GB), the untested chunk
  boundary and the shifting together in the cache. Fixed.

**D3c done (2026-10-19): expert choice on the device during decode.** A decode step (one
token row) chooses the experts itself on CUDA and Vulkan; the host no longer waits per MoE
layer. Prefill continues to choose on the host (there the throughput of the expert blocks
counts, not the wait points).

- A route kernel or shader recomputes `TDecoderModel.Route` on the router logits: the k
  highest logits, on a tie the lower id (the same experts as the host for the same logits),
  softmax and normalisation on CUDA in double like the host, on Vulkan in float (Vulkan does
  not have to support doubles); ids and weights sorted by id into a device buffer, so the
  device sums in id order like the CPU.
- `linear8ids` (CUDA, `tools/cuda/linear.cu`) or `linear8.comp` with `-DIDS` (Vulkan): the
  computation of `linear8` for one row, workgroup y is a slot of the k chosen experts, the
  matrix of the expert at id times stride in the buffer of all experts of a layer; gate and
  up read the same row, down the row of its slot. `TInferCudaBackend.EnqueueLinearIds`,
  `TInferVulkanBackend.RecordLinearIds`.
- `moecombine` sums the k outputs with their weights in slot order - the same computation as
  `fill0` and a `scatteradd` per expert.
- A decode step is thus again a CUDA graph on CUDA (the choice lies in the graph) and a batch
  without an intermediate submit on Vulkan.
- Only if every MoE layer has its experts in one buffer (today with GGUF files) that the
  device binds completely (Vulkan: at most `maxStorageBufferRange` or `MaxLinearBytes`), in a
  type with the `linear8ids` form (block types; F32 at a width divisible by 8), at most 64
  of at most 4096 experts are chosen and no `RouteTape` is set (`DeviceRoutable`,
  `RouteOnDevice`); otherwise as before on the host. `CheckRoute` (test and diagnosis) reads
  the logits and the choice back after every route and compares them with
  `TDecoderModel.Route`.

*Measured:* Qwen3-30B-A3B Q4_K_M on the RTX 5090, 200 tokens prompt, 64 new, the same build
with `LAI_ROUTE_HOST=1` (choice on the host) and without:

| | Decode, choice on the host | Decode, choice on the device | Prefill |
|---|---|---|---|
| CUDA | 38.9 tokens/s | 97.3 tokens/s | 383 (unchanged) |
| Vulkan | 42.9 tokens/s | 90.4 tokens/s | 490 (unchanged) |

*Tests:* `RouteMatchesHost` on CUDA and Vulkan (kernel or shader against `RouteRef`, the
written-out choice of the host, which on CUDA is first checked against `TDecoderModel.Route`;
8 of 128 with and without normalisation, 2 of 8, 4 of 64; random values, ties at the k
boundary, all-equal logits, large and very negative values; a NaN weight counts as an
error). `TinyMoeMatchesCpu`: the GGUF (experts in one buffer) chooses on the device, the
other cases on the host; decode steps with `CheckRoute` (every choice equal to that of the
host) and without, on CUDA as a graph, each against the choice of the host on the same
device (CUDA relative 1e-6, Vulkan 1e-5 - there the weights come from float). Against the
CPU the first steps are checked only by cosine (0.999), the later ones not at all: with Q8_0
the CPU also quantises the activations, and at a close router decision an expert then
flips - with the choice of the host on the device just the same.
`Qwen3MoeGgufMatchesCpu`: after the tape eight decode steps with its own choice and
`CheckRoute`: 384 rows, no other choice than the host, weights on CUDA bit-equal, on Vulkan
up to 9e-8. Green on the RTX computer under FPC and Delphi 13 (4325 assertions) and Delphi 7
(2869), on the Adreno X1-85 and the M2 Pro (MoltenVK, 3723 assertions, the tiny MoE chooses
on the device there). Counterproof: fourteen injected faults (route on CUDA and Vulkan: tie
to the higher id, never normalised, on CUDA not sorted by id; `linear8ids`: down reads row 0,
expert id + 1, on Vulkan always expert 0; `moecombine` without weights; device choice despite
`RouteTape`; Vulkan never routable) - all fail. Review: Codex found two Vulkan pipelines that
the destructor did not release, and that a NaN weight would have passed the maximum
comparison; the Claude finder, that `GpuLinearIds` on Vulkan overlooked `MaxLinearBytes`.
Fixed.

**D4 done (2026-10-19): sliding window, cache semantics, NoPE.** On the CPU; the GPU devices
at first rejected such models with a clear message (since D4b they compute them).

- `TDecoderLayerSpec` has `Window` (0: no window) and `NoRope`. A token sees the last
  `Window` tokens including itself - key j for query i if i - Window < j <= i, as
  transformers masks. `TInferBackend.CausalAttention` has `aWindow` for this; keys before the
  window are not read (the test fills them with NaN). `NoRope` omits the rotation of Q and K
  in that layer.
- The cache of a window layer holds only what the next token needs: row 0 is the position
  `CachedBase`, before new rows `Slide` shifts those still needed (aPast - Window + 1 ..
  aPast - 1) to the start. The buffer has double the window (one shift per Window tokens),
  grows for a large prefill chunk and shrinks back to the double at the next step of at most
  one window. A chunk thus never overwrites a key that one of its rows still needs.
  `TDecoderContext.FullCache` keeps all rows and only masks - the reference.
- Restore points: `Restorable(t)` holds for 0, for the full length and for every length whose
  window still lies in the buffer; `Truncate` rejects others, `Usable` gives the longest
  common start to which the cache can go back (otherwise 0), `Reuse` and the prompt cache of
  the client choose accordingly - a conversation that jumps back behind the window is
  recomputed instead of working with missing keys.
- Configuration like transformers 5.19: Qwen3/Qwen2 with `use_sliding_window`
  (`sliding_window`, otherwise 4096; `null` means no window) on `layer_types` or on the
  layers from `max_window_layers` (otherwise 28); Qwen3-MoE on all layers (Qwen3MoeConfig
  knows no layer selection). A layer type `sliding_attention` without a window is rejected,
  as transformers cannot mask it.
- `TSmolLM3Model` (`smollm3`, looked up in `modeling_smollm3.py` and
  `configuration_smollm3.py`): without bias and head norm, `head_dim` from hidden / heads,
  NoPE by `no_rope_layers` (otherwise every `no_rope_layer_interval`-th layer), window by
  `layer_types` (also without `use_sliding_window`, as the model masks) or on the NoPE
  layers. Only from `config.json`: llama.cpp fixes the NoPE layers for smollm3 instead of
  reading them - GGUF is rejected until it has been checked against the reference. Not a
  chat family (template and parser of SmolLM3 are still missing).

*Reference:* `tools/infer-ref/make_reference_d4.py` (without model download): `tiny-smollm3`
(4 layers: full with RoPE, window without RoPE, window with RoPE, full without RoPE; window 6)
and `tiny-qwen3-sliding` (window 5 from `max_window_layers` 1, without `layer_types` in the
file). Three sequences each (5, 13, 29 tokens) with all states and 24 greedy tokens without
EOS - the window wraps around several times; the generator checks that greedy with and
without the cache of transformers is equal and that the logits deviate without a window (by
up to 1.54 and 0.93 respectively).

*Tests:* `DecoderOpsMatchReference` (a different window for each attention case, 1 to 12
together, reference and float path against the definition, keys outside the window NaN; a
window over all keys gives the same bits as none), `SlidingWindowMatchesReference` (all
states, greedy through the narrow cache), `SlidingWindowCache` - the gate, on the reference
and the fast backend: 53 positions in chunks of 1, 2, 5, 6, 7, 13 and mixed give the bits of
the full cache; fed one at a time, a window layer holds 12 rows (the double), a full one all;
after every length 0 to 40 a branch of 8 tokens bit-equal to the recomputation (Truncate
where `Restorable` allows it - checked against the rule -, otherwise `Reuse` from 0); after a
prefill of 40 the buffer shrinks to 12 rows at the next step with the same bits; `FullCache`
can do any length, is locked on a filled context. `SlidingWindowConfig` (derivations and
rejections as above, each with its message), on Vulkan and CUDA `SlidingWindowRefused`
(window alone, NoPE alone; replaced since D4b by `SlidingWindowMatchesCpu`). Green on the
RTX computer under FPC and Delphi 13 (4281 assertions) and Delphi 7 (2848), locally on the
Adreno. Counterproof: sixteen injected faults (float path reads from key 0, reference path
without window, window one too short, `Slide` discards a needed key, `Slide` shifts nothing,
`Restorable` one too generous, `Truncate` without check, `Reuse` after `Common`, NoPE
skipped, window not passed to the attention, narrow cache never used, Qwen3 window from
`max_window_layers` + 1, `no_rope_layers` inverted, interval shifted by one, Vulkan accepts a
window, Vulkan accepts NoPE). Review: the Claude finder found deviations from transformers
(missing keys with default values, `null`, SmolLM3 without `use_sliding_window`, Qwen3-MoE on
all layers), rejection tests without a message and a buffer that did not shrink after a
large prefill; Codex found an enlargement that, when memory ran short, left keys and values
of different sizes, a context choice in the prompt cache that counted the last token, and
device tests that checked window and NoPE only together. All fixed, the fixes re-checked.

### Comparison with llama.cpp b12977 (2026-12-14)

flydev compared 0.1.0 with llama.cpp b12977 on an AMD RX 9060 XT (Vulkan, Qwen3-0.6B Q8_0,
Synopse forum, 2026-12-11): prefill of 512 tokens at 0.27 of llama.cpp, decode at 0.96
(depth 512) and 0.80 (depth 0), the decode faster at depth 512 than at depth 0. Measured
again on the RTX 5090 with the same file (SHA-256 `9465e63a...b031`) and the official
Vulkan build of the same release (`llama-bench -dev Vulkan1 -ngl 99 -fa on -b 2048 -ub 512
-ctk f16 -ctv f16`; without `-dev` it also used the Intel iGPU of that computer); `llm-bench`
built with Delphi 13, medians of five runs, tokens/s:

| Scenario | mormot2-ai | llama.cpp | Ratio |
|---|---|---|---|
| pp512 | 16,270 | 51,843 | 0.31 |
| tg128 @ d512 | 467 | 522 | 0.90 |
| tg128 @ d0 (before B32) | 461 | 563 | 0.82 |
| tg128 @ d0 (after B32) | 494 | 563 | 0.88 |

- The depth anomaly was the KV cache: a context started with room for 64 tokens and grew
  twice during the 128 decode steps (new buffers for every layer, the rows copied), about
  18 ms per 128 tokens on the RTX. At depth 512 the prefill had already laid out 640 rows;
  after B32 depth 0 decodes faster than depth 512 (494 against 462), as the shorter
  attention leads one to expect.
  B32 lays out at least `DECODER_MIN_CACHE` (256) rows and adds `TDecoderContext.Reserve`;
  `llm-bench` reserves prompt + new tokens, as llama.cpp lays out its whole context.
- The prefill gap is not specific to AMD. Linear products take 79 % of the prefill time
  (`LAI_VULKAN_PROFILE=1`); llama.cpp reports matrix cores at start-up
  (`matrix cores: NV_coopmat2` on the RTX), our `gemm8` kernels do not use them. Open as
  backlog B31.

**B31 P0, detection (2026-12-14):** `TInferVulkan.Open` reads the products through
`vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` whenever the device lists
`VK_KHR_cooperative_matrix` (Vulkan 1.1 or later). It enables that extension together with
`VK_KHR_shader_float16_int8`, `VK_KHR_vulkan_memory_model` and `VK_EXT_subgroup_size_control`
only when a 16x16x16 product f16 x f16 -> f32 with subgroup scope and without saturation is
listed, compute shaders may use them (`cooperativeMatrixSupportedStages`), and
`vkGetPhysicalDeviceFeatures2` reports `cooperativeMatrix`, `shaderFloat16`,
`vulkanMemoryModel` with `vulkanMemoryModelDeviceScope` (enabled device-wide, the model would
otherwise forbid Device scope in every shader) and `computeFullSubgroups`. The last one is there because the Vulkan
specification (VUID-RuntimeSpirv-OpTypeCooperativeMatrixKHR-10770) requires a pipeline with
cooperative matrices to require full subgroups unless its SPIR-V is 1.6 or later; ours is
1.3, built for Vulkan 1.1. What the devices report: `CoopMatProduct` prints the
products, `llm-bench` their number:

| Device | Driver | Matrix units |
|---|---|---|
| RTX 5090 | NVIDIA 616.64 | yes, 15 products: f16, bf16, s8/u8 and float8 (e4m3, e5m2) inputs |
| M5 Pro | MoltenVK 1.4.2 | no |
| Adreno X1-85 | Qualcomm | no |
| llvmpipe | Mesa 25.2.8 (WSL) | no |

The test shader `coopmat16.comp` multiplies one 16x16 tile with small integers whose partial
sums stay within 627, exact even where the units sum in halves, so the result must equal the
CPU sums; the
periods of the inputs (31 and 29) make a wrong row stride or swapped rows and columns change
the result. Prefill is
unchanged (pp512 16,214 tokens/s on the RTX); the kernel that uses the units is slice P1.

**B31 P1, the prefill kernel (2026-12-14):** `gemm8.comp` built with `-DCOOPMAT`, same
bindings, push constants and dequantization (`weights8`) as `gemm8.comp`.
`TInferVulkanBackend.LinearShape` takes it for 16 rows or more of Q8_0, Q4_0, Q5_0, Q5_1, Q4_K
and Q6_K weights (`COOPMAT_TYPES`) where `CoopMat` holds and the subgroups are 32 wide; F32
stays exact on `gemm8.comp`, MXFP4 too (its subnormal scales are below the range of half
floats). A work group of 8 subgroups computes 128 rows x 64 features: per step of 32 inputs
every invocation converts its activations and dequantized weights to half floats in shared
memory, then issues the next step's global loads before the 16 x 16 products of this one run,
summed in floats. A whole tile without a bias is stored straight from the matrix units, any
other block by block through shared memory (bias, bounds).

| Qwen3-0.6B Q8_0, RTX 5090, Vulkan | pp512 tokens/s | linear in the profile |
|---|---|---|
| `gemm8.comp` | 16,220 | 24.0 ms of 30.2 |
| on the matrix units | 23,700 | 14.1 ms of 20.4 |
| llama.cpp b12977 | 51,843 | |

Tiles measured (subgroups x inputs per step x features, pp512, single runs; repeated runs of
one build differ by about 100 tokens/s): 8x32x64 23,800, 4x32x64
21,200, 4x64x64 21,800, 8x64x64 22,500, 8x32x128 15,900, 4x32x128 13,400; two blocks of 16
rows per subgroup 17,800-18,700. Wider tiles leave too few work groups for 512 rows, more work
per invocation in the staging slows it: the limit is loading, dequantizing and converting, not
the matrix units (backlog B31 P2). Every loop over the accumulators needs `[[unroll]]`: without
it they went to local memory and the prefill ran at half the speed.

Precision: `LinearMatchesReference` holds the units to 2e-3 relative error against the
reference (largest 4.3e-4 over all shapes and types) and checks that exactly the eligible
shapes ran on them (`CoopMatLinears`); the logits of a 160-token prompt of Qwen3-0.6B against
the CPU keep their cosine (Q8_0 0.99979 / 0.99979 without the units, Q4_K_M 0.99918 / 0.99919,
Q5_1 0.99982 / 0.99982). Tiny Gemma 4 and Qwen3.5 run on the units too, two of their checks
were calibrated on float activations: the Gemma 4 test runs every variant without the units
with all checks, then its quantized variants once more on the units, without the check of the
decode steps against a prefill of the same tokens (2e-3, both in float activations; the decode
steps follow a cache the prefill on the units wrote, up to 2.1e-2 on these random weights);
the Qwen3.5 variant quantized to Q8_0 at load has a cosine bound of 0.99 for its prompt and
decode logits against the CPU on the units (measured 0.9949; 0.995 without them; the Q8_0 GGUF
keeps 0.98 either way). Both tests check that their prompt ran on the units (`CoopMatLinears`).

Range: half floats end at 65504. An activation or a dequantized weight beyond that becomes
infinite on the units (a product with it NaN), where `gemm8.comp` keeps it. Scaling the rows by a power of two would lift that limit (backlog B31
P2).

**B31 P2, step 1: shapes and chunks (2026-12-14).** llama.cpp b12977 on the same RTX and file
(`llama-bench -p 512 -n 0`): 51,555 tokens/s with NV_coopmat2 (its default), 52,020 with
`GGML_VK_DISABLE_COOPMAT2=1` - only `VK_KHR_cooperative_matrix`, as here - and 23,917 without
matrix units (`GGML_VK_DISABLE_COOPMAT=1`): the goal is within reach of the same extension.
Its GPU time per operation (`GGML_VK_PERF_LOGGER=1`, second run, 11.3 ms with the logger):
matrix products about 8.5 ms, flash attention 1.5 ms, norms, RoPE, GLU, adds and cache writes
together about 1.2 ms (norm, multiply, RoPE and the cache write fused).

`linear-bench` with `LAI_ROWS` times every matrix of the model as a prefill does (outputs x
inputs, microseconds per matrix at 512 / 256 rows; llama.cpp at 512 for comparison):

| shape | 512 rows | 256 rows | llama.cpp |
|---|---|---|---|
| 1024 x 1024 | 32.8 | 32.8 | 45.3 |
| 2048 x 1024 | 32.8 | 32.8 | 46.9 |
| 3072 x 1024 | 43.0 | 34.9 | 46.7 |
| 1024 x 2048 | 63.8 | 63.1 | 35.0 |
| 1024 x 3072 | 98.9 | 99.9 | 43.3 |

The time grows with the inputs and hardly with the rows: the loop of a work group over the
inputs is bound by latency (about 1 microsecond per step of 32), and these shapes give too few
work groups to hide it (64 for 1024 outputs at 512 rows on 170 SMs). At 1024 inputs the
kernel is faster than llama.cpp's, at 2048 and 3072 1.8 to 2.3 times slower.

The forward pass of the device ran in chunks of at most 256 rows (`CHUNK_MAX`, from the limit
of 65535 work groups that `ChunkRows` computes per model anyway), so pp512 paid every product
twice. The limit is now 1024 (`Qwen3VulkanChunkRows`, `Qwen3CudaChunkRows`; `llm-bench`
takes `LAI_CHUNK_ROWS`), tokens/s of Qwen3-0.6B Q8_0, two runs each:

| chunk rows | 256 | 512 | 1024 |
|---|---|---|---|
| RTX 5090 Vulkan pp512 | 23,600 | 35,700 | 35,700 |
| RTX 5090 Vulkan pp1024 | 20,900 | 29,900 | 39,200 |
| RTX 5090 Vulkan pp2048 | 16,800 | 22,300 | 27,200 |
| RTX 5090 CUDA pp512 | 15,100 | 24,000 | 24,000 |
| RTX 5090 CUDA pp1024 | 14,200 | 21,800 | 26,400 |
| RTX 5090 CUDA pp2048 | 12,600 | 18,300 | 21,300 |
| M5 Pro Vulkan (MoltenVK) pp512 | 3,210 | 3,400 | 3,400 |
| M5 Pro Vulkan (MoltenVK) pp1024 | 2,780 | 2,980 | 3,190 |
| M5 Pro Vulkan (MoltenVK) pp2048 | 2,230 | 2,390 | 2,520 |

Vulkan pp512 at 1024 rows: GPU 13.15 ms, linear 8.1 ms (about llama.cpp's; 113 profile intervals:
a stamp follows each barrier, Q/K/V and gate/up share one),
attention 3.56 ms (llama.cpp 1.5 ms) - the attention is the larger gap now. On Vulkan a model
with wide feed-forward blocks keeps fewer rows per chunk (Qwen3.8-27B: 17,408 values, 481
rows), as the element-wise dispatches stay below 65535 work groups; CUDA has no such limit.
All the logits of a chunk (perplexity, scoring) stay within 256 MiB on both, as on CUDA
before (Vulkan was limited by the binding range alone: 622 MB at 1024 rows of a 151,936-token
vocabulary, and as much again to read back).

The tests keep chunks of 256 rows (`TTestInferVulkan`, `TTestInferCuda`): their prompts of 300
and 400 tokens cover the borders of chunks. `TinyQwen3MatchesCpu` compares one chunk of 300
rows with two: in floats the rows differ by rounding from row 14 on (6.7e-7; the attention
cuts the keys of a row into as many ranges as the rows of its chunk leave room for), on the
matrix units that may tip the rounding of an activation to half floats (4.8e-4, bound 2e-3).

**B31 P2, step 2: the prefill attention on the matrix units (2026-12-14).** `tools/vk/flashcm.comp`
is flash attention on `VK_KHR_cooperative_matrix`, with the bindings and push constants of
`flash.comp`: a work group of 4 subgroups holds 64 queries (16 per subgroup, the heads of
a GQA group times rows), loads the scaled queries once as half floats, and walks the keys
its rows see in tiles of 32. Per tile each subgroup computes its 16 x 32 scores as Q·Kᵀ on
the units, then two lanes per query row take the online softmax in floats (maximum and sum
exchanged through shared memory, basic subgroup operations only), and P·V is again a
product on the units, added to the output in floats. Shared memory: 31,232 bytes.

It runs on a device with matrix units (`CoopMat`) and subgroups of 32 on them
(`CoopSubgroupSize`, see "subgroups of 32 required" below) that gives a work
group 128 invocations and its 31,232 bytes (more than `gemm8.comp -DCOOPMAT` takes), for
16 rows or more, heads of a multiple of 16 values up to 128, no attention scale of its own
(`AttentionScale` 0; attention sinks as `flash.comp` takes them), and only with a KV cache
of half floats (`KvF16`, the default): the cache then holds half floats already, while a
cache of floats keeps the exact kernels, as F32 weights stay off the units. Layers with a
sliding window keep `attention.comp` (one row per work group).

Precision: the scaled queries become half floats too (the other kernels keep them in
floats), each value clipped to 65504 so that a score cannot become infinite (with finite
keys in the cache). A query with a larger value would then point elsewhere, and its scores
could change order - the same range limit as the products on the units (`UseCoopMat`). The
rows of a block of 64 queries share the tiles of values: a row multiplies the values of
later rows by a weight of 0, so a value that is infinite in the cache of half floats
(beyond 65504) makes NaN in more rows than with `attention.comp`'s blocks of 8 queries (the
same limit as at the causal edge of a chunk there, described with the sliding windows
above). The softmax weights are rounded to half floats before they are summed, so the sum
matches what P·V multiplies. The two lanes of a query row exchange their maximum and sum
through shared memory, indexed by subgroup and lane (the local index need not map to them
in order), and the masking takes no branch per lane, so every lane of a subgroup reaches
its subgroup barriers in the same control flow.

Its key ranges have their own limits (`FlashCmSplitKeys` 256, `FlashCmSplitGroups` 1024):
with the budget of `attention.comp` (2048 work groups, 64 keys) pp512 cut every row into 8
ranges, and merging them cost more than the work groups gained. Tokens/s of Qwen3-0.6B Q8_0
on the RTX 5090 per budget of work groups (keys per range 64):

| budget | 256 | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|
| pp512 | 41,061 | 40,503 | 37,350 | 37,405 | 37,383 |
| pp1024 | 52,542 | 55,264 | 53,815 | 49,311 | 38,470 |
| pp2048 | 44,308 | 49,151 | 49,867 | 46,832 | 37,264 |
| pp4096 | 33,741 | 40,462 | 43,085 | 41,840 | 34,807 |

Ranges of 256 keys within 1024 work groups give 2 ranges at pp512 and up to 4 per chunk of
1024 rows. Tiles of 64 keys were slower (attention of pp512 3.28 instead of 2.83 ms, both
with the old budget); 8 subgroups per work group need 62,464 bytes of shared memory, more
than the 48 KB a work group gets on the RTX 5090.

| tokens/s | flashcm.comp | without (`LAI_FLASH_CM=0`) | llama.cpp b12977 |
|---|---|---|---|
| pp512 | 41,090 | 35,674 | 52,037 |
| pp1024 | 53,597 | 39,253 | 49,201 |
| pp2048 | 50,095 | 27,147 | 51,453 |
| pp4096 | 44,020 | 16,851 | 50,448 |

pp512 in the profile: GPU 11.27 ms (13.15 before), linear 8.09 ms, `flashcm` 1.66 ms plus
0.34 ms `attnmerge.comp` (3.56 ms before; llama.cpp 1.5 ms). The greedy tokens of `llm-bench`
are the same with and without. Beyond 2048 tokens the cost of the attention grows with the
keys each row sees, and the gap to llama.cpp widens again (pp4096 0.87). Two runs each
(mean), after the review fixes; without: one run.

`AttentionRangesMatchCpu` runs it on `tiny-qwen3` (prompt of 400 rows in chunks of 256
against the CPU, one key range per row and as many as the budget of work groups allows - 64
and 102 for the two chunks) and checks that `FlashCmRuns` grew by exactly one run per layer
and chunk where it may run, and `FlashCmSplitRuns` (runs with more than one range) exactly
where ranges were asked for: also on the full layers of the other callers (sliding windows,
GQA groups of 4 and 16, SmolLM3, `tiny-gpt-oss/narrow` with sinks and heads of 16 values),
never on layers with a window, on `tiny-gpt-oss` (heads of 24) or on heads of 256. A pass
with `flash.comp` alone keeps that kernel covered where `flashcm.comp` would take
precedence. Before that the test checks that the pipeline is there and on where the backend
runs the matrix units and the device offers 32 KB of shared memory or more. A build whose
plan never picks it, or that creates it switched off, fails these checks; so does a shader
that ignores the sinks (`tiny-gpt-oss/narrow`).

**B31 P2, step 3: split-K for the products on the matrix units (2026-12-14).** After step 2,
`linear-bench` (`LAI_ROWS=512`, Qwen3-0.6B Q8_0, RTX 5090) showed the time of a product on the
matrix units growing with its inputs and hardly with its outputs: 1024 x 1024 (outputs x
inputs) 32.8 µs, 2048 x 1024 33.3 µs, 1024 x 3072 99.1 µs. A matrix of 1024 outputs at 512 rows
runs in tiles of 128 rows and 64 features as 16 x 4 = 64 work groups on 170
multiprocessors, each walking all its inputs in steps of 32. Steps of 64 inputs instead of 32
(less loop overhead) were slower: pp512 36,600 instead of 41,200.

Split-K cuts the inputs of such a product into ranges: `gemm8.comp -DCOOPMAT` takes the inputs
of work group z (`kSplit`), writes its partial sums without the bias into a scratch buffer of
32 MiB (`fCmPart`, made at the first split and kept, since a recorded batch may still use it),
and `tools/vk/splitsum.comp` adds the ranges in a fixed order plus the bias into y. Both
dispatches end in a barrier, so the next split product may reuse the scratch. A product of n
work groups takes at most `CmSplitGroups` div n ranges (rounded down: none above half the budget),
each of at least `CmSplitMinK` inputs in whole steps of 32 (only the last one shorter), at most
65535 and as many as the scratch holds. The experts (`RecordLinearAt`) and matrices in parts
are never split, as their callers count their dispatches; the reserves of `TQwen3Vulkan.NeedRoom`
grew where their margin did not hold a second dispatch per product that may split (dense and
experts of Gemma 4, per-layer inputs). Where the device has no memory left for the scratch,
split-K turns itself off (`CmSplitGroups` 0) and the product runs as one dispatch.

Budget of work groups (ranges of at least 256 inputs; rounded up in the first rows, down
in the last), µs per matrix at 512 rows and tokens/s:

| budget | 1024 x 1024 | 1024 x 2048 | 2048 x 1024 | 1024 x 3072 | 3072 x 1024 | pp512 | pp2048 |
|---|---|---|---|---|---|---|---|
| none | 32.8 | 63.4 | 33.4 | 98.5 | 43.0 | 41,100 | 50,600 |
| 128, up | 22.5 | 36.9 | 33.4 | 55.3 | 43.0 | 46,700 | 50,500 |
| 256, up | 18.4 | 28.7 | 28.2 | 37.3 | 46.5 | 47,500 | 53,800 |
| 384, up | 18.4 | 32.8 | 32.0 | 45.1 | 46.6 | 46,000 | 50,500 |
| 512, up | 18.4 | 31.0 | 30.7 | 40.8 | 39.0 | 48,000 | 50,000 |
| 192, down | 20.5 | 32.9 | 33.4 | 46.7 | 43.0 | 48,900 | 50,500 |
| 256, down | 18.4 | 28.7 | 28.1 | 37.3 | 43.0 | 50,200 | 53,500 |
| 384, down | 18.4 | 32.8 | 31.9 | 45.1 | 46.6 | 45,800 | 52,200 |
| 512, down | 18.4 | 31.2 | 30.7 | 40.9 | 46.7 | 46,300 | 51,400 |

Ranges of at least 128 or 512 inputs were slower than 256 (budget 512: pp512 47,000 and
45,500). Two ranges for 3072 x 1024 (192 work groups) cost more than they gain, hence the
rounding down. The defaults are tuned on the RTX 5090 alone (170 multiprocessors); other
devices take them over the environment of the benchmarks (`LAI_CM_SPLIT_GROUPS`,
`LAI_CM_SPLIT_MIN_K`).

| tokens/s | step 2 | split-K | without (`LAI_CM_SPLIT_GROUPS=0`) | llama.cpp b12977 |
|---|---|---|---|---|
| pp512 | 41,090 | 50,190 | 41,100 | 52,037 |
| pp1024 | 53,597 | 57,700 | 54,137 | 49,201 |
| pp2048 | 50,095 | 53,520 | 50,555 | 51,453 |
| pp4096 | 44,020 | 46,445 | 44,136 | 50,448 |

pp512 in the profile: GPU 8.97 ms (11.27 after step 2), linear 5.29 ms (8.09) plus 0.57 ms
`splitsum.comp` in 140 dispatches, `flashcm` 1.61 ms, `attnmerge` 0.34 ms; host recording
0.50 ms, wall time 10.2 ms against 9.8 ms for llama.cpp. Two runs each (mean), without: one run.

`LinearSplitK` runs Q8_0, Q4_K and Q6_K in four shapes - one whole tile in 4 ranges, partial
tiles of rows and outputs in 3 uneven ranges across the 256 inputs of a K-quant block, 7 ranges
with a last one of 32 inputs, 20 rows in 8 ranges - with a bias and without, against the
reference and against the same product as one dispatch, and checks exactly one split product
and one product on the units per run. Three split products in one batch (one without a barrier
asked for, a new command buffer, the next two in one command buffer) share the scratch, each
against the reference; a matrix in parts runs on the units in three parts, never split.
Leaving out the last range in `splitsum.comp` fails it (relative error 0.27-0.68 for the Q8_0
shapes), so does a bias added in every range (0.025-0.054 for the Q8_0 shapes with a bias; the
K-quants have no shape of 800 inputs).

**B31 P2, step 4: 32 x 32 per subgroup (2026-12-14).** Each of the 8 subgroups of
`gemm8.comp -DCOOPMAT` summed 16 rows against all 64 features of the tile: per 16 inputs one
A and four B loads from shared memory for four products. With `WN` subgroups side by side
along the features (`NSG / WN` along the rows) and `RPS` blocks of rows each, `RPS 2, WN 2`
gives each subgroup 32 x 32 - two A and two B loads for the same four products - in the same
tile of 128 x 64. Measured in turns with the old layout (`linear-bench`, 512 rows, µs per
matrix of outputs x inputs, and tokens/s; the first two rows in two turns of two runs, the
others two runs):

| layout | 1024 x 1024 | 1024 x 2048 | 2048 x 1024 | 1024 x 3072 | 3072 x 1024 | pp512 | pp2048 |
|---|---|---|---|---|---|---|---|
| 16 x 64 (NSG 8, RPS 1, WN 1) | 18.4 | 28.7 | 28.3 | 37.3 | 43.0 | 50,110 | 53,690 |
| 32 x 32 (NSG 8, RPS 2, WN 2) | 18.4 | 28.4 | 27.0 | 36.9 | 43.0 | 50,310 | 54,150 |
| 32 x 32, tile 64 x 64 (NSG 4) | 22.5 | 38.9 | 32.8 | 66.0 | 44.9 | 42,280 | 45,900 |
| 32 x 64, tile 128 x 128 (CN 128) | 21.8 | 39.0 | 39.1 | 56.4 | 67.4 | 37,540 | 42,250 |
| 64 x 32, tile 128 x 128 (RPS 4, WN 4) | 21.4 | 38.9 | 39.1 | 56.6 | 67.2 | 37,670 | 42,140 |
| 32 x 32, steps of 64 inputs | 24.6 | 40.9 | 40.8 | 56.2 | 66.7 | 39,980 | 43,900 |

(One pp2048 run of the old layout read 50,893; the mean leaves it out.) The gain is small: the
loads from shared memory were not what bounds the kernel - loading, unpacking and converting
the weights and activations of a step is. Each 16 x 16 block is summed in the same order as
before (`LinearMatchesReference`: largest relative error on the units 4.27e-4, as before; no
test compares the two layouts bit for bit). Dropping the offset of the subgroup's features in the store
through shared memory fails `TTestInferVulkan` (289 assertions, logits cosine 0.09-0.28).

**B31 P2, step 5: the activations once in half floats (2026-12-14).** Each work group of
`gemm8.comp -DCOOPMAT` loaded its 128 rows x 32 inputs of activations as floats and converted
them to half floats itself - per step, and again in every work group along the features (16
of them for 1024 outputs) and in every product on the same input (Q, K and V; gate and up).
Now `tools/vk/tohalf.comp` converts an input once into a scratch of 32 MiB
(`GEMM_CM_HALF_BYTES`, made at first use: 1024 rows of 16384 inputs - the chunks keep rows
times the widest element-wise row within 65535 x 128 values, the input of the output projection
up to twice that; a larger input stays in floats), and the build `-DCOOPMAT -DXHALF` reads it as
`uvec4` of 8 half floats: half the bytes, no conversion per tile. Both builds store
activations and dequantized weights into shared memory as one `uvec4` per 8 values (one
16-byte store instead of 8), and convert with the same `packFloat2x16(f16vec2(..))`, so they
sum the same half floats (on the RTX 5090 bit for bit the same results, with the same
split-K ranges - the order of the operations inside the matrix units is up to the device).

`TInferVulkanBackend.RecordProduct` keeps the input that the scratch holds (buffer, rows,
inputs) and the value of `TInferVulkan.BatchOps` after its last product: a product on the
same input with no other operation recorded in between reuses it (the products of a group
without barriers between them, the parts of a matrix - their row copies write y; a product
writing its own input is refused). Before a
new input is converted, `BatchBarrier` records a barrier when the last operation had none:
products on the old half floats may still be running. Each converted input costs one
dispatch more; the reserves of `TQwen3Vulkan` grew by one per input (`LAYER_ROOM` keeps its
32 for about 27, `DENSEMOE_ROOM` 31, `PLE_ROOM` 9, `EXPERT_ROOM` 10 for 8, 5 before the
per-layer inputs). An input above `CmHalfMaxBytes` stays in floats; without device memory
for the scratch, `UseCmHalf` turns itself off.

RTX 5090, Qwen3-0.6B Q8_0, `LAI_CM_HALF=0` / `1` (`linear-bench` at 512 rows in µs per matrix
of outputs x inputs; there all matrices of a batch share one conversion, nearly free per
matrix; tokens/s, two runs each):

| activations | 1024 x 1024 | 1024 x 2048 | 2048 x 1024 | 1024 x 3072 | 3072 x 1024 | pp512 | pp1024 | pp2048 | pp4096 |
|---|---|---|---|---|---|---|---|---|---|
| converted per tile | 18.4 | 28.7 | 27.6 | 37.2 | 43.0 | 50,290 | 57,800 | 53,740 | 46,690 |
| once in half floats | 16.4 | 24.6 | 24.6 | 33.2 | 36.3 | 51,590 | 60,750 | 56,160 | 47,980 |
| llama.cpp b12977 | | | | | | 52,000 | 49,200 | 51,500 | 50,400 |

In the profile of pp512 (`LAI_VULKAN_PROFILE=1`) the products take 4.63 instead of 5.29 ms,
`tohalf.comp` 0.41 ms in 112 dispatches (3.6 µs each, mostly the dispatch and its barrier:
on average 3.5 MiB in, 1.75 MiB out). The packed stores alone (a first trial without the conversion) gained
about 1 %. Written by the kernels that make the activations (norms, SwiGLU, attention), the
half floats would save the conversions too - open in B31.

`LinearHalfActivations` checks that Q8_0, Q4_K and Q6_K products give the same sums bit for
bit with and without the conversion and above `CmHalfMaxBytes`, with split-K and without
(the output and the partial sums NaN before each run), the conversions counted; in one batch
two products sharing an input, a new input right after products without a barrier, the same
input after a copy into it; in a second batch two split products sharing one conversion. Without the barrier before the conversion, the products
before it read the next input (relative error 1.4-1.5 on the RTX 5090 - this depends on
them still running); without comparing the buffer, a product on another input reuses the old
one - both failed the test. `LinearSplitK` checks that the three parts of a matrix share one
conversion; its products sharing the scratch of split-K run without the conversion, whose
barrier would otherwise hide a missing one after `splitsum.comp` (Codex review), and the
Q8_0 case of `Gemma4MatchesCpu` loads in batches of 53 sets without it, so that the last
expert still ends 4 sets before the rest of the layer.

**B31 P2, step 6: the half floats from the kernels that make the activations
(2026-12-15).** After step 5, `tohalf.comp` still ran once per input: 112 dispatches at pp512, 0.40 ms
in all, each with a barrier. The kernels that make those inputs now write them in
half floats too, into the same scratch and with the same conversion (`packFloat2x16` of
`float16_t` pairs): `addnorm.comp` (the norm before the attention, from the residual of
the previous layer, and the norm before the feed-forward block), `swiglu.comp` (the input of
down, two values per invocation) and `attnmerge.comp` (the merged key ranges, the input of
the O projection). Each has a `-DXHALF` build, created only with `CoopMat` (it needs
`shaderFloat16`); its float output is the same as before, and the plain builds are
unchanged. In the norms and the merge, neighbouring values belong to neighbouring
invocations: the even one packs the pair, its neighbour's value passed through shared
memory, so each value is computed as before.

`TInferVulkanBackend.HalfInputOf(x, rows, inputs, weight type)` returns the scratch where
the next products on x would read half floats (the conditions of `LinearShape` and of the
scratch) and nil otherwise; it records a barrier where the last dispatch had none, forgets
what the scratch held and notes x and `BatchOps`. The kernel is then the next dispatch, and
right after it `HalfInputWritten(x, rows, inputs)` keys the scratch to x as a conversion
would - only if that dispatch was the one operation since, else the products convert x
again; the products read the scratch while nothing else is recorded. A call for another
buffer, other rows or inputs than the last `HalfInputOf`, or without one, raises (a later
reservation for another x may already have overwritten the scratch), and so does a product
(also of the experts) with the scratch as one of its buffers or as y of a matrix in parts.
A missed call costs a conversion; the one promise left to the caller is that the dispatch
between the two calls is the `-DXHALF` kernel writing x. `TQwen3Vulkan.FuseHalfInputs` (on
with `CoopMat`) uses it for these three kernels in every model it runs where the next
product takes half floats; the norm before layer 0 (`rmsnorm.comp`), GeGLU (Gemma), a merge
before an output gate and the norms of the other blocks keep `tohalf.comp`.

RTX 5090, Qwen3-0.6B Q8_0, `LAI_FUSE_HALF=0` / `1` (tokens/s, two runs each, alternating):

| | pp512 | pp1024 | pp2048 | pp4096 |
|---|---|---|---|---|
| converted by `tohalf.comp` | 51,850 | 61,060 | 56,220 | 48,370 |
| written by the kernels | 53,770 | 62,870 | 57,850 | 49,520 |
| llama.cpp b12977 | 52,000 | 49,200 | 51,500 | 50,400 |

GPU time of pp512 8.73 -> 8.30 ms (`tohalf.comp` 0.40 ms in 112 dispatches -> 0.002 ms in
one; `swiglu.comp` 0.23 -> 0.17 ms with two values per invocation).

The `Qwen3GgufMatchesCpu` prompt of 160 rows (Q4_K_M, Q8_0, Q5_1, key ranges of 64 so that
`attnmerge.comp` runs in every layer) gives the same logits bit for bit with and without,
with 112 conversions without and 1 conversion plus 111 written inputs with; and once more
with the half floats written but unused (`UseHalfInputsWritten` false), so that the products
convert the float output of the `-DXHALF` builds - also the same bit for bit. That run sees
the float output only through its half floats; `HalfWritingKernelsMatchPlain` compares the
floats of each `-DXHALF` build with its plain build directly (every group size of
`addnorm.comp`, plain and clamped SwiGLU, heads of 128 and 512 with and without sinks), and
its half floats with those `tohalf.comp` makes of them - the same bit for bit. Without
`HalfInputWritten` after the norm, 56 conversions were left; with the two values of a pair
swapped in `addnorm.comp`, the logits differed - both failed the test.

**B31 P2, step 7: fewer split products and their sums folded (2026-12-15).** After step 6,
`splitsum.comp` took 0.57 ms of the 8.33 ms of pp512 in 140 dispatches: the Q, K, V, O and
down projections of every layer split over their inputs, each followed by two barriers and
the sum. Two changes:

- Products recorded side by side - Q, K and V on the same input, gate and up - share the
  split budget. `TInferVulkanBackend.CmSideGroups` gives split-K the work groups of all of
  them (`CmGroups` counts a product's); where they reach `CmSplitGroups` together, none of
  them is split. Q, K and V of 512 rows of Qwen3-0.6B are 128 + 64 + 64 = 256 work groups:
  they fill the GPU side by side, with no barrier between them and no sum. Below the budget
  each product is split on its own work groups as before - a split product runs apart from
  the others anyway, between its barriers; so too where one of the group does not run on
  the matrix units (another weight type runs another kernel, possibly with a barrier between them).
- The O and down projections leave their partial sums to the `addnorm.comp` after them
  (`TInferVulkanBackend.RecordLinearParts`, `TQwen3Vulkan.FoldSplitSums`): a push constant
  `splits` makes it read t as that many blocks and add them in the order of
  `splitsum.comp`, so t is the same bit for bit. Only where nothing comes in between: no
  output bias, no norm of the block output (Gemma); the down projection not in the last
  layer (`add.comp` follows there) nor with a layer scalar or per-layer inputs (Gemma 4).

RTX 5090, Qwen3-0.6B Q8_0 (tokens/s, two runs each, alternating with the build of step 6 -
which measured a little differently here than in its own runs above):

| | pp512 | pp1024 | pp2048 | pp4096 |
|---|---|---|---|---|
| step 6 | 53,800 | 62,880 | 58,010 | 49,590 |
| step 7 | 58,020 | 64,420 | 59,440 | 50,680 |
| llama.cpp b12977 | 52,000 | 49,200 | 51,500 | 50,400 |

GPU time of pp512 8.33 -> 7.60 ms, `splitsum.comp` 140 -> 1 dispatch (the down projection of
the last layer); the profile's entries for the products 169 -> 113 (it times what ends with
a barrier: Q, K and V side by side are one entry now, as gate and up were). Of the two, the shared budget brings most;
`LAI_FOLD_SUMS=0` (the sums by `splitsum.comp` again) measured 7.72 ms, and folding alone,
before the shared budget, 8.33 -> 8.18 ms (`addnorm.comp` 0.45 -> 0.56 ms reading the
partial sums, `splitsum.comp` 0.57 -> 0.35 ms).

The order of the sums changes with the splits, so the logits are no longer those of step 6
bit for bit (the tests compare them with the CPU as before). `LinearSplitK` checks that a
product side by side with the whole budget is not split and equals one without split-K bit
for bit, and that the partial sums `RecordLinearParts` leaves, added in their order, are
those of `splitsum.comp`; `RowNormsMatchCpu` runs `addnorm.comp` over three partial sums
against the CPU; `Qwen3GgufMatchesCpu` compares the logits with and without folding (the
same bit for bit, all 55 sums folded: 28 O, 27 down), and in one chunk of 512 rows counts 56
split products (O and down; Q, K and V side by side, none) and 55 folds. Counterproofs:
`CmSideGroups` ignored - 10 checks of `LinearSplitK` failed; the side groups raising each
product's own count instead (the first version) - 10 others; the model counting none - 140
split products at 512 rows, 3 checks of `Qwen3GgufMatchesCpu` failed; `addnorm.comp` adding the first block last - 9 checks of
`RowNormsMatchCpu` and 3 of `Qwen3GgufMatchesCpu` failed (the partial sums of that test had
to fill their mantissas: `Fill` gives multiples of 2^-22, whose sums are exact in any
order).

Mixed weight types in Q, K and V (added after a review the same day): `Qwen3GgufMatchesCpu`
turns every K matrix of the Q8_0 file into the floats of its blocks (exact: a half float
times a byte), which runs on the device but not on the matrix units, and runs one chunk of
1024 rows before and after. Before, Q, K and V (256 + 128 + 128 work groups) fill the budget
together and only O and down split, 56 products; after, the three share no budget and V
(128 work groups) splits on its own as well, 84 - with the logits of both within cosine 0.99.
Counterproof: `SideGroups` passing a product off the matrix units over instead of giving -1 -
56 products with K as floats (Q and V together 384 work groups), 1 check failed. Gate and up
of mixed types have no such test: the one left on the matrix units counts the same with the
other passed over or with no shared budget - its own work groups against the same budget - at
any width, so only a check of `TQwen3Vulkan.SideGroups` itself would tell them apart.

**B31 P2, step 8: `addnorm.comp` on two columns per invocation (2026-12-15).** After step 7,
`addnorm.comp` took 0.56 ms of the 7.60 ms of pp512 in 55 dispatches - about 10 us each, for
some 15 MB (x read and written, four blocks of partial sums, y, its half floats), much of it
in the L2 cache. On the RTX 5090 `TQwen3Vulkan` ran it in work groups of 1024 invocations,
chosen for a decode step's one row (B20): in a prefill, one such work group per row fits a
multiprocessor at a time, and most of it waits in the ten rounds of its reduction; the
`-DXHALF` build added two barriers per pass to pack neighbouring values. Measured on pp512
(GPU time of `addnorm.comp`, two runs each):

| `addnorm.comp` | ms |
|---|---|
| 1024 invocations, one column each (step 7) | 0.563 |
| 512 or 256, one column each | 0.45 |
| 128, one column each | 0.56 |
| 512 or 256, two columns each | 0.338 |
| the same with `subgroupAdd` for the reduction | 0.337 |
| 512, one column each, with `subgroupAdd` | 0.345 |
| 1024, two columns each | 0.563 |

The pairs bring it, without subgroup operations: each invocation adds, norms and writes two
neighbouring columns, the `-DXHALF` build packs its own pair with no barrier. Half as many
invocations then go through as many rounds of loads as twice as many with one column (two
independent loads per round), so `TQwen3Vulkan`
keeps its choice by device width and runs `addnorm.comp` with half of it: 512 where it had
1024, 256 for 512, 64 for 128 (`SPV_ADDNORM512/256`, default 64) - for the prefill and the
decode alike, which therefore norm in the same order. A check per pair (an odd last column)
in the loop over the partial sums cost nearly half of the gain (0.44 ms; likely the loads
no longer issued together); with an even column count, the same for the whole work group, the
loops run without it (0.337 ms), an odd count takes the checked loops.

RTX 5090, Qwen3-0.6B Q8_0 (tokens/s, two runs each, alternating with the build of step 7):

| | pp512 | pp1024 | pp2048 | pp4096 |
|---|---|---|---|---|
| step 7 | 57,800 | 64,150 | 58,950 | 50,230 |
| step 8 | 59,640 | 65,350 | 60,180 | 51,230 |
| llama.cpp b12977 | 52,000 | 49,200 | 51,500 | 50,400 |

GPU time of pp512 7.60 -> 7.38 ms. Decode unchanged: `addnorm.comp` 14.44 ms for 64 tokens
both ways (one row per work group; pairs in 1024 invocations measured the same). The norm
sums its squares in another order, so the logits change in their last bits.
`RowNormsMatchCpu` and `HalfWritingKernelsMatchPlain` run every build against the CPU and
the plain build (1 x 77 and 3 x 1025 for an odd count). Counterproofs: the second column of each pair
without its partial sums - 27 checks failed; the pair check one column too far in the odd
loop - the 3 checks of 77 columns; the half floats of a pair packed swapped - 122 checks
(`HalfWritingKernelsMatchPlain` and the model tests); the odd loop storing the residual
without its row offset - the 15 checks of 3 x 1025.

**B31: subgroups of 32 required where the default width differs (PR #6 by flydev,
2026-12-15).** The kernels on the matrix units are written for subgroups of 32. flydev's AMD RX
9060 XT reports 64 by default, but 32 to 64 for a pipeline that requires its width
(`VK_EXT_subgroup_size_control`), so they stayed off there. Where the default width is not 32
and the device lets compute pipelines require 32, `TInferVulkan` now enables
`subgroupSizeControl` and creates every pipeline with full subgroups with
`VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` of 32; all other pipelines keep the
default width. `CoopSubgroupSize` is the width of those pipelines, `CoopMaxSubgroups` the most
subgroups in one of their work groups (`maxComputeWorkgroupSubgroups` with a required width,
at most `MaxInvocations / 32`, else `MaxInvocations / CoopSubgroupSize`): `gemm8.comp -DCOOPMAT` needs 8, `flashcm.comp` 4,
`coopmat16.comp` 1, and each checks its own count. A device with 32 by default (NVIDIA,
Apple) takes the same path as before.

Measured by flydev (RX 9060 XT, AMD driver 26.11.2, Windows 11, Qwen3-0.6B Q8_0, tokens/s,
median of 5 runs, token hashes as before for each prompt size):

| | pp512 | pp1024 | pp2048 | pp4096 | tg128 @ d0 | tg128 @ d512 |
|---|---|---|---|---|---|---|
| before (e70df09) | 4,277 | 4,601 | 3,682 | 2,534 | 277.7 | 273.7 |
| subgroups of 32 required | 12,921 | 13,021 | 12,518 | 11,679 | 277.3 | 261.9 |

Decode at depth 512 lost about 4 % there and comes back with `LAI_VULKAN_COOPMAT=0`; decode
of one row uses neither the products on the matrix units nor `flashcm.comp` (both from 16
rows), so the cause is open. `CoopMatProduct` prints both widths and runs `coopmat16.comp`
on such a device too.

**B31 P3, step 1: the CUDA prefill products on the tensor cores (2026-12-15).** CUDA ran
every product of 16 rows or more through `gemm8` (64 rows x 64 features per block, float
arithmetic). The new kernel `gemmmma` in `tools/cuda/linear.cu` is its counterpart to
`gemm8.comp -DCOOPMAT`: the activations and the dequantized weights rounded to half floats,
their products summed in float by `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` (inline
PTX; m16n8k8 is the shape of `compute_75`, the target of the kernels), the bias added after.
A block of 8 warps computes 128 rows x 64 features, each warp 32 x 32 as 2 x 4 products of
16 x 8; per step of 32 inputs the activations and the weights (`weights8`, the dequantization
of `gemm8`) wait in shared memory as half-float pairs, 20 words per row so that the eight rows
of a fragment load fall into different banks. `TInferCudaBackend.UseMma` (default true) takes
it for the types of the matrix units on Vulkan (Q8_0, Q4_0, Q5_0, Q5_1, Q4_K, Q6_K); F32 stays
exact on `gemm8`, MXFP4 too (its scales may leave the half-float range). `LAI_MMA=0` in
`llm-bench` and `linear-bench` turns it off.

Two changes made it pay off, measured with `linear-bench` (`LAI_ROWS=512`, Qwen3-0.6B Q8_0,
RTX 5090, us per matrix, outputs x inputs):

| 512 rows | `gemm8` | `gemmmma` | + loads ahead | + split-K |
|---|---|---|---|---|
| 1024 x 1024 | 38.7 | 45.1 | 42.7 | 23.6 |
| 1024 x 2048 | 77.3 | 88.2 | 84.0 | 39.5 |
| 2048 x 1024 | 63.6 | 46.0 | 44.1 | 40.6 |
| 1024 x 3072 | 128.6 | 149.0 | 143.6 | 52.6 |
| 3072 x 1024 | 92.8 | 66.8 | 56.3 | 54.8 |
| all matrices once | 14.91 ms | 14.19 ms | 13.15 ms | 8.11 ms |

- **Loads ahead:** each thread loads the activations and weights of the next step into
  registers while the tensor cores add the current one; before, every step waited for its
  own loads.
- **Split-K, as on Vulkan (step 3):** a product of 1024 outputs at 512 rows has 16 x 4 = 64
  blocks for the 170 multiprocessors, and its time grew with the inputs. A product of n
  blocks now cuts its inputs into at most `MmaSplitBlocks` div n ranges (default 1024
  blocks, `MMA_SPLIT_BLOCKS`) of at least `MmaSplitMinK` (256) inputs, only the last one
  shorter: one block per tile and range (grid z), the partial sums in a scratch buffer of 32
  MiB (made at the first split and kept), summed with the bias by the new kernel `splitsum`
  in a fixed order - the result does not depend on the blocks. The whole products of 512
  rows took 9.17, 8.39 and 8.11 ms with budgets of 256, 512 and 1024 blocks, ranges of 128
  and 512 inputs 8.20 and 8.66 ms (budget 1024). No scratch is made during a graph capture:
  a captured product splits once one outside a capture made it (`linear-bench` runs one per
  group first; the graphs of the models have single rows, which never reach `gemmmma`).
  `LAI_MMA_SPLIT_BLOCKS` and `LAI_MMA_SPLIT_MIN_K` set both in the two benches.

At 2048 rows all products took 48.8 ms on `gemm8`, 26.0 ms on `gemmmma` without split-K and
24.3 ms with it. `llm-bench` on the same file (tokens/s, two runs each, alternating with the
build of B31 P2 step 8):

| CUDA | pp512 | pp1024 | pp2048 | pp4096 |
|---|---|---|---|---|
| `gemm8` | 23,980 | 26,480 | 21,200 | 15,350 |
| `gemmmma`, budget 256 | 33,530 | 34,980 | 26,860 | 18,180 |
| `gemmmma`, budget 1024 | 35,630 | 35,940 | 27,370 | 18,400 |
| Vulkan (step 8) | 59,640 | 65,350 | 60,180 | 51,230 |

Decode is unchanged (1.84 ms per token at depth 512 both ways; one row never takes
`gemmmma`). The prefill of pp2048 runs in two chunks of 1024 rows (`Qwen3CudaChunkRows`),
whose products took 13.84 ms in `linear-bench` (`LAI_ROWS=1024`): about 28 of its 74 ms. The
remainder - attention, which on Vulkan runs on the matrix units since step 2, and the
element-wise kernels - is not broken down by a CUDA profile yet.

As on the matrix units of Vulkan, an activation or a dequantized weight that rounds past
the largest half float (65504) becomes infinite on the tensor cores where `gemm8` keeps it
(e.g. a Q8_0 block of scale 1024 with a quant of 64, Codex review); `UseMma` documents it.
Where the device has no memory for the scratch of 32 MiB (`CUDA_ERROR_OUT_OF_MEMORY`, now
in `EInferCuda.CuResult`), `RunLinear` runs the product unsplit and sets `MmaSplitBlocks`
to 0 until it is set again, as `RecordProduct` on Vulkan; any other failure is raised.

Tests:
- `LinearMatchesReference` runs the shapes `gemmmma` takes on the tensor cores split
  (37 x 1024 x 33 in 4 ranges of 256 inputs, 70 x 512 x 130 in 2, 20 x 896 x 33 in 3 of 320,
  320 and 256; the last not for the K-quants) and unsplit (`MmaSplitBlocks` 0), counts both
  (`MmaLinears`, `MmaSplitLinears`) and checks the other kernels do not change; tolerance
  2e-3 as on the matrix units of Vulkan, largest relative error 4.3e-4, the second call from
  the weight cache bit-identical. These run through `Linear` (`splitsum` launched).
- `MmaSplitEnqueued` takes the path of the models (`EnqueueLinear`): Q8_0, Q4_K and Q6_K at
  129 x 1024 x 33 with `MmaSplitBlocks` 6 - two tiles of rows, 3 ranges of 352, 352 and 320
  inputs (ending inside the 256-value blocks of the K-quants) - two products after each
  other through the same scratch (weights and bias uploaded beforehand: an upload waits for
  the stream), the first with a bias, then both again in a graph (the same bits); it checks
  the partition itself (`MmaSplits`) too.
- The model tests run their prefill on the tensor cores with the tolerances of Vulkan's
  matrix units (`TinyQwen3MatchesCpu` chunks 2e-3, measured 5.1e-4; `Qwen35MatchesCpu`
  cosine 0.99 for the Q8_0 model quantized at load, measured down to 0.9948 for the prompt
  and 0.99483 for a decode step over its cache - the GGUF case keeps 0.98), `Gemma4PerLayerMatchesCpu` a
  second pass on them. Each checks that its quantized prompt ran products on the tensor
  cores; `TinyQwen3MatchesCpu` and `Gemma4PerLayerMatchesCpu` also that the runs without
  them ran none. The tiny models have fewer than 256 inputs per product, so they never split.

CUDA class on the RTX: 0 of 4,069 failed. Counterproofs:
- `splitsum` without the last range: the 16 split shapes of `LinearMatchesReference` failed,
  none unsplit.
- The second rows of the A fragment read from the first (a1 from row g): 197 checks, split
  and unsplit and in seven model tests, the tensor-core pass of `Gemma4PerLayerMatchesCpu`
  among them (cosine 0.18).
- `EnqueueLinearAt` without the tensor cores: 11 checks, the counts of `MmaSplitEnqueued`
  and of the three model tests.
- The enqueued `splitsum` without the bias: the first product of `MmaSplitEnqueued` for all
  three types (with a bias of 1 only Q8_0 failed, the K-quant sums hid it: now 50), and the
  real Qwen2.5 GGUF files (`Qwen25GgufMatchesCpu`).
- Each range started at the 256-value block before it: 14 checks, `MmaSplitEnqueued` for
  all three types and 20 x 896 in `LinearMatchesReference`.

**B31 P3, step 2: a CUDA profile per kernel (2026-12-15).** The share of the products in
the prefill of step 1 was estimated from `linear-bench`; CUDA had nothing like
`TInferVulkan.Profile`. `TInferCuda.Profile` now records a CUDA event (`cuEventRecord`)
right before and one right after every kernel, copy and graph launched outside a capture,
and whenever the host waits (`Synchronize`, `Launch`, `Upload`, `Download`) sums the time
between the two (`cuEventElapsedTime`) per name: the kernel's name from
`TInferCuModule.Kernel`, `copy`, `upload`, `download` or `graph` for the others (`kernel`
for a kernel of no module; a kernel named like one of these is summed with it). Only a
complete pair counts, so what lies between the stop event of one operation and the start
event of the next is in neither, and an operation enqueued while the profile is off, or
whose launch failed, leaves nothing behind. When the GPU has run out of work, though, what
the host does between the two events of an operation (its launch) counts as its time; the
kernel's name is looked up only after the second event. After 2048 operations without a wait the host waits for the
last one and sums them. `ProfileText` lists the names longest first as on Vulkan,
`ProfileOf` gives one, `ProfileNs` all, `ProfileReset` forgets them (also the operations
not summed yet). The event functions are loaded optionally: a driver without them only
loses the profile (`HasEvents`); an event call that fails turns the profile off and never
raises - the operation itself goes on. The kernel names are kept under a lock (modules may
be made on another thread) and leave with their module; without memory for a name the
kernel counts as `kernel`. `llm-bench` prints the profile with
`LAI_CUDA_PROFILE=1` for the timed prefill and decode; `LAI_CUDA_GRAPHS=0` runs the decode
without graphs, so that its kernels show one by one instead of as `graph`.

RTX 5090, Qwen3-0.6B Q8_0 (the build of step 1; pp2048 74 ms without the profile, 76 ms
with it; pp512 14 and 15 ms):

| GPU time, ms | pp512 | pp2048 |
|---|---|---|
| `attention16` (prefill attention) | 2.81 | 36.31 |
| `gemmmma` | 7.79 | 25.97 |
| `splitsum` | 1.33 | 3.94 |
| `addnorm`, `qkrope16`, `swiglu`, `attnmerge` (the last only in pp512: one chunk) | 1.43 | 3.25 |
| the rest (norms, uploads, the head on `matvec8q8f2`) | 0.38 | 0.84 |
| all | 13.76 | 70.31 |

At pp2048 the attention is half of the GPU time (the prompt in two chunks of 1024 rows: the
second attends to 2048 keys); at pp512 the products are, and `splitsum` costs a sixth of
them - on Vulkan its sums went into `addnorm.comp` (step 7). A decode step on its graph
takes 1.52 ms of GPU time plus 0.1 ms for the download of the logits (1.92 ms per token
without the profile). Without graphs the profile costs: 5.92 ms per token with it, 3.04
without - two more event records for each of the 371 operations of a token. The GPU then
runs out of work between them, so each operation's time includes the launch of its kernel
by the host: the GPU times add up to 4.91 ms per token, more than the whole step takes
without the profile. Looking the names up after the second event changed nothing (6.01 ms
per token, 4.96 ms of GPU time, within the noise). The shares still point the way
(`matvec8q8` 49 %, `addnorm` 16 %, `attndec16` 11 %); the absolute times of small kernels
without graphs do not.

Tests: `ProfileCountsOperations` (skipped when the driver has no events) - with it on, two
products of one row count `matvec8q8`, `upload` and `download` twice each, a third one
while off between them not at all; 5000 enqueued products (the host waits twice in between)
count 5000 times; off between enqueued products, those are not counted; a device copy counts
as `copy`; `ProfileReset` before the wait drops the products enqueued before it; no more
than 2048 operations are kept between two waits; a captured product counts as `graph` once
per launch (`CaptureEnd` and `GraphLaunch`) and not as its kernel; a kernel looked up twice
is named once, and its name leaves with the module; a launch the driver refuses (4096
threads in a block) is not counted, the next product is, and the profile stays on; a
failing `cuEventRecord` or `cuEventElapsedTime` (the test swaps in a stub) turns the profile
off and drops the operations not summed yet, while the products still run and give the
same values.
Counterproofs, four builds: `ProfileReset` keeping the operations not summed and a kernel
named again on each lookup (2 checks); the names kept after the module, the profile timing
while off and a copy named `kernel` (7 checks); no wait after 2048 operations and the stop
event recorded before the launch's result is checked (2 checks); `ProfileFail` leaving the
profile on and the operations not summed in place (4 checks).

**B31 P3, step 3: the CUDA prefill attention on the tensor cores (2026-12-15).** The
profile of step 2 showed `attention16` at half of the GPU time of pp2048. The new kernel
`attnmma` in `tools/cuda/ops.cu` is the CUDA form of `flashcm.comp`, with the parameters
and the output of `attention16` (`y`, or the `part[]` ranges of `attnmerge`).

How it works:

- A block of 4 warps holds up to 64 queries: `headBlock` heads of one KV head times
  `rowBlock` rows (60 for a group of 6). Each warp holds 16 queries as the A fragments of `mma.sync` m16n8k8 (f16 × f16 →
  f32, the shape `compute_75` has).
- Per tile of 32 keys, the keys are staged in shared memory as half-float pairs (a row per
  key) and the values transposed (a row per dimension).
- S = Q·Kᵀ runs on the tensor cores into registers. The online softmax stays in registers:
  the four lanes of a fragment row share maximum and sum by shuffles.
- The weights are rounded to half floats and become the A fragments of P·V directly,
  because the accumulator rows of S are the rows of P. Their sum is taken over the rounded
  weights, in floats, so it matches what P·V multiplies.
- A warp skips the products of a tile none of its queries sees.
- Sinks and key ranges work as in `attention16`; rows beyond the block's keys are staged as
  zeros.

The value tile had a 16-way bank conflict on its stores: the rows of 8 dimensions are
8 × 40 / 2 = 160 words apart, a multiple of 32. The key column of each block of 8
dimensions is therefore permuted by an exclusive or with 2c. Pairs stay pairs, the 16 words
a warp's stores hit (head 128) fall into 16 banks, and the fragment loads stay free of conflicts (Codex
review). This saved about 10 % of `attnmma` at pp4096. ptxas `sm_120`: 154 registers, no
spills, 18,944 bytes of shared memory.

`TQwen3Cuda` takes `attnmma` when all of these hold:

- `UseMmaAttention` is on (the default);
- the cache is in half floats (`KvF16`);
- the chunk has 16 rows or more;
- the layer has no sliding window (those layers keep one row per block on `attention16`);
- the head is a multiple of 8 up to 128 values;
- the model has no scale of the scores of its own. Gemma 4's scale of 1 gives larger scores;
  with its queries and weights in half floats, `attnmma` moved the logits of the tiny Gemma 4
  by 2.7 %, so it is kept from it as `flashcm.comp` is on Vulkan.

Its key ranges have their own budget: `MmaSplitKeys` 256 and `MmaSplitGroups` 1024, the
values of `flashcm.comp`. Ranges of 128 keys, or of 512 keys with 2048 blocks, were within
a few percent of it. Tiles of 64 keys and blocks of 8 warps were measured slower and dropped.
`llm-bench` takes `LAI_MMA_ATTENTION=0`, `LAI_MMA_SPLIT_KEYS` and `LAI_MMA_SPLIT_GROUPS`
and prints them on its `attention:` line.

Precision is as on Vulkan:

- The scaled queries are clipped at 65504, so a score stays finite with finite keys. An
  infinite query value is clipped too, for which `attention16` can give NaN.
- NaN stays NaN, as in `attention16`. The softmax drops a NaN score, so a row that saw one
  makes its sum NaN at the end; otherwise a sink would have turned a NaN query into zeros
  (Claude and Codex review).
- The queries of a block share the tiles of values. A query multiplies the values of later
  rows by a weight of 0, so a value that is infinite in the half-float cache makes NaN in
  more rows than with `attention16`'s blocks of 8 queries (Codex review, documented at the
  kernel, not changed).

RTX 5090, Qwen3-0.6B Q8_0, prefill in tokens/s (the better of two runs), decode 64 tokens
unchanged at about 520 tokens/s:

| | pp512 | pp1024 | pp2048 | pp4096 |
|---|---|---|---|---|
| `attention16` (`LAI_MMA_ATTENTION=0`) | 35,210 | 35,540 | 27,340 | 18,420 |
| `attnmma` | 38,990 | 44,960 | 42,800 | 38,380 |
| Vulkan (P2 step 8, for comparison) | 59,640 | 65,350 | 60,180 | 51,230 |

The profile (`LAI_CUDA_PROFILE=1`), GPU time in ms:

| | pp512 | pp2048 |
|---|---|---|
| `attention16` before, `attnmma` now | 2.81 → 1.39 | 36.31 → 8.04 |
| `attnmerge` (step 2: counted with other kernels at pp512, none at pp2048) | 0.35 | – → 1.31 |
| `gemmmma` | 7.84 | 27.1 |
| `splitsum` | 1.30 | 4.0 |
| all | 13.76 → 12.37 | 70.31 → 44.87 |

The products are now the largest share (60 % at pp2048, 63 % at pp512); `attnmma` follows,
then `splitsum`.

Tests:

- `OpsMatchCpu` launches `attnmma` directly against the CPU's `CausalAttention` over the
  same halves (within 4e-3). The cases cover:
  - a group of 6, whose blocks hold 60 queries;
  - heads of 40, 64, 80 and 128 values;
  - one to five key ranges, with `attnmerge`;
  - sinks;
  - a scale of 0.05;
  - a NaN query value over one range, with and without sinks, and over three with sinks;
  - a NaN key value that only later rows see: after 30 cached rows over one range and over
    three (where it lies in the last), and after none over three, where it moves through
    all three ranges as the rows go on and the late rows have valid tiles after the one
    holding it.

  The outputs that see a NaN are preset to 7 and must become NaN, while the others match.
  With several ranges, `part[]` is preset to 1e30 and every value of it must be written.

  The cached rows after the prompt are NaN.
- `MmaAttentionMatchesCpu` runs a GQA group of 2, groups of 16 and 4 with layers of a
  sliding window between them, and gpt-oss with its sinks, compared by cosine: a half-float
  cache moves its logits by 0.15 on `attention16` as well. Each runs these modes against
  the CPU and against `attention16`:
  - the default ranges;
  - one range;
  - ranges of 16 keys;
  - ranges capped to one by `MmaSplitGroups` 1;
  - a prompt after 10 cached rows.

  It checks the run counts of `attnmma` and its split runs, and that `attnmma` is never used
  when off or on a float cache.
- `SlidingWindowMatchesCpu` now pins `UseMmaAttention` off: its `SplitKeys` variation is
  meant for `attention16`.

The CUDA test class passes, 0 of 4224 checks failed. The counterproofs ran as the tests
grew through the reviews, each against the tests of its time (the number of checks then in
the last column):

| Counterproof | Checks failed | Of |
|---|---|---|
| the window condition dropped | 12 | 4179 |
| no rescale of the output | 156 | 4179 |
| the split index ignored in the key range | 143 | 4179 |
| the clip without the NaN exception | 1 | 4207 |
| `MmaSplitGroups` ignored | 4 | 4207 |
| the permutation only on the load side | 134 | 4207 |
| no NaN marking of a row | 2 | 4211 |
| the kernel skips writing a NaN row to `y` | 2 | 4211 |
| the raw score checked for NaN before the range filter | 2 | 4215 |
| the NaN marked on one lane of four only | 2 | 4215 |
| the kernel skips writing a NaN row to `part[]` | 4 | 4224 |
| the NaN marking reset at each active tile | 1 | 4224 |

**B31 P3, step 4: faster CUDA prefill products (2026-12-15).** After step 3 the products
were 60 % of the GPU time of a prefill. `gemmmma` now does three things the products on
Vulkan already did:

- **The instruction form of compute capability 8 and newer.** `mma.sync` m16n8k16 instead
  of m16n8k8 halves the mma instructions per input; the fragment loads stay the same.
  `gemmmma` moved from `tools/cuda/linear.cu` into its own module `tools/cuda/mma.cu`,
  which `build-kernels.sh` builds twice: `PTX_MMA` for compute_75 and `PTX_MMA80` for
  compute_80. `TInferCudaBackend` loads `PTX_MMA80` on a device of compute capability 8 or
  newer (`MmaK16`; set to false, it loads the compute 7.5 kernels on any device, for the
  tests). The dequantization that `linear.cu` and `mma.cu` share is in
  `tools/cuda/dequant.cuh`, unchanged.
- **Activations in half floats once per input.** The new kernel `tohalf` converts x into a
  scratch of 32 MiB, and `gemmmmah` reads it there. The products on the same input one after
  another (queries, keys and values; gate and up) convert it once. The rounding is the same
  as inside `gemmmma`, so the sums keep their bits (`UseMmaHalf` false converts each tile in
  the product, as before; `LAI_MMA_HALF=0` in `llm-bench` and `linear-bench`). An input of
  more than 32 MiB in half floats stays in floats, as does a product captured into a graph
  before the scratch was made.
- **A smaller split budget.** `MmaSplitBlocks` went from 1024 to 256 blocks, the budget of
  Vulkan. With the faster products the larger budget only helped at 512 rows, and there
  the two now take the same time.

Whether the scratch still holds the half floats of x is decided by a new counter,
`TInferCuda.Ops`. It counts every call that may write device memory or change what runs on
it (Upload, CopyTo, Launch, Enqueue, GraphLaunch and the capture calls), once when the call
starts and once when it returns. The counter is one for the process, because two
`TInferCuda` may share the primary context of a device and with it their buffers. A product
keeps the half floats only when the counter moved by exactly its own calls, so a write by
any other call in between makes the next product convert again. Writes of other threads
count when they are ordered with the product's thread, as they must be anyway when they
write a buffer its kernels read. A product into its own input (y over x) now raises
`EInferCuda` before anything is uploaded or enqueued; its blocks would overwrite inputs
that other blocks still read.

Other changes measured and dropped on the way (linear-bench, all products of
Qwen3-0.6B Q8_0, 512 / 2048 rows, ms):

| | 512 | 2048 |
|---|---|---|
| step 3 | 8.08 | 24.06 |
| m16n8k16 | 6.62 | 19.17 |
| + activations in half floats (read as halves, a timing probe) | 5.96 | 16.44 |
| + no dequantization at all (a timing probe) | 5.53 | 14.65 |
| Vulkan (P2 step 8) | 5.25 | 13.99 |

`ldmatrix`, 16-byte stores into shared memory, double buffering in shared memory, steps of
64 inputs, `cvt.rn.f16x2.f32` and a Q8_0 dequantization in half-float pairs (exact: the
product of a half and an int8 rounded once) changed nothing within the noise. A probe
with a tighter register limit spilled and was slower.

The split budget, with all changes (ms):

| budget | 512 | 1024 | 2048 |
|---|---|---|---|
| 1024 | 6.02 | 10.16 | 16.96 |
| 512 | 6.00 | 9.84 | 16.98 |
| 256 | 6.02 | 9.52 | 16.10 |
| none | 9.54 | 10.85 | 16.09 |

All products, step 3 against step 4 (ms): 8.09 → 6.00 at 512 rows, 13.83 → 9.52 at 1024 and
24.13 → 16.10 at 2048.

RTX 5090, Qwen3-0.6B Q8_0, prefill in tokens/s (the better of two runs), decode 64 tokens
unchanged at about 520 tokens/s:

| | pp512 | pp1024 | pp2048 | pp4096 |
|---|---|---|---|---|
| step 3 | 39,240 | 45,080 | 43,020 | 38,440 |
| step 4, `LAI_MMA_HALF=0` | 43,650 | 53,180 | 49,420 | 44,290 |
| step 4 | 45,410 | 54,920 | 51,700 | 45,240 |
| Vulkan (P2 step 8, for comparison) | 59,640 | 65,350 | 60,180 | 51,230 |

The profile (`LAI_CUDA_PROFILE=1`), GPU time in ms, step 3 → step 4:

| | pp512 | pp2048 |
|---|---|---|
| `gemmmma` → `gemmmmah` | 7.84 → 6.95 | 27.1 → 23.8 |
| `splitsum` | 1.30 → 0.77 | 4.0 → 1.45 |
| `tohalf` (4 per layer) | – → 0.40 | – → 1.03 |
| all | 12.37 → 11.21 | 44.87 → 39.86 |

The products are still the largest share (59 % at pp2048), `attnmma` follows with 20 %.

Tests:

- `LinearMatchesReference` runs the shapes on the tensor cores also on the compute 7.5
  kernels (`MmaK16` false), checks one conversion per product and the same bits with
  `UseMmaHalf` false.
- The new `MmaHalfInputs` enqueues products on device buffers:
  - two products on one input convert it once, with the bits of float activations;
  - an upload into x between them converts again;
  - an aborted capture converts again;
  - a capture right after a product on x converts inside the graph, and the graph
    replayed after x changed and another input filled the scratch multiplies the new x;
  - a capture before the scratch exists keeps the floats;
  - y = x is refused before any upload (`Ops` unchanged);
  - `MmaK16` follows the compute capability.

The CUDA test class passes, 0 of 4686 checks failed. The counterproofs, each against the
tests of its time:

| Counterproof | Checks failed | Of |
|---|---|---|
| the cache ignores `Ops` | 9 | 4686 |
| y over x not refused | 2 | 4686 |
| `CaptureAbort` not counted | 2 | 4686 |
| `CaptureBegin` not counted | 2 | 4686 |
| `tohalf` swaps the halves of a pair | 278 | 4683 |

The first test run crashed: an unsplit product on half floats got 9 of its 10 kernel
parameters. The reviews (Claude and Codex, five rounds) found that the first counter
belonged to one `TInferCuda` and missed writes through another one sharing the context,
that a product into its own input was a race on float activations, and that switching
`MmaK16` was not safe against a failing module load or another thread.

**B31 P3, step 5: the products on one input side by side (2026-12-16).** After step 4 the
CUDA products still ran one after another, each on its own blocks: at 1024 rows of
Qwen3-0.6B the keys and values (8 x 16 = 128 blocks each) split over their inputs, each
followed by `splitsum`, while the queries (256 blocks) did not. On Vulkan, recording the
products of one input side by side (P2 step 7) brought most of that step. CUDA has no
barriers to leave out, so the same needs one launch:

- `TInferCudaBackend.EnqueueLinears(x, rows, in, sides, count)` takes products on the
  same x (`TInferCuSide`: weights, outputs, y, bias). Where there are two or three, all run
  on the tensor cores (`IsMma`), read x in half floats and their blocks together reach
  `MmaSplitBlocks` (or the budget is 0), the new kernel `gemmmmag` in `tools/cuda/mma.cu`
  runs them in one launch: the tiles of features (grid x) of product 0 first, from `cut1`
  those of product 1, from `cut2` those of product 2 (past the grid with two products).
  Each block picks its product uniformly and runs `gemmmmaBody` on it, never split - so the
  sums of each product are those of `gemmmmah` alone, unsplit, bit for bit. Below the
  budget each product runs on its own as `EnqueueLinear` runs it, split on its own blocks.
- The decision is made from the shapes before the weights are looked up, so a decode step
  (one row) looks them up once, as before.
- `TQwen3Cuda` gives it Q, K and V (with the variants of the models: the gated query of
  Qwen3.5, no K and V in a layer sharing the cache of another, K as V in Gemma 4) and gate
  and up. `MmaSideLaunches` counts the launches; `UseMmaSide` false (`LAI_MMA_SIDE=0` in
  `llm-bench`) runs the products one after another, for comparisons.

RTX 5090, Qwen3-0.6B Q8_0 (tokens/s, two runs each, alternating `LAI_MMA_SIDE` in one
build; decode unchanged):

| | pp512 | pp1024 | pp2048 | pp4096 |
|---|---|---|---|---|
| one after another | 46,110 | 55,870 | 52,380 | 45,740 |
| side by side | 53,480 | 60,530 | 56,430 | 48,850 |
| Vulkan (P2 step 8) | 59,640 | 65,350 | 60,180 | 51,230 |

Profile of pp2048 (two chunks of 1024 rows), GPU time 32.50 ms (39.86 after step 4):

| Kernel | ms | Launches |
|---|---|---|
| `gemmmmag` (Q, K, V; gate, up) | 10.90 | 112 |
| `attnmma` | 7.99 | 56 |
| `gemmmmah` (O, down; split) | 6.45 | 112 |
| `attnmerge`, `qkrope16`, `addnorm`, `swiglu` | 4.66 | 278 |
| `tohalf` | 1.02 | 224 |
| `splitsum` | 0.72 | 112 |

`splitsum` now sums only the O and down projections (128 blocks each at 1024 rows); folding
them into `addnorm` as on Vulkan would save at most those 0.72 ms, and `tohalf` written by
`addnorm` and `swiglu` themselves at most 1.02 ms (backlog B31, open after P3 step 5).

The products of a launch must not write what another one reads: `EnqueueLinears` refuses a
y over another y. `EnqueueLinear`, `EnqueueLinearAt`, `EnqueueLinears` and
`EnqueueLinearIds` refuse an x or y smaller than the product, a y over x and a buffer of
the weight cache as y (`CheckBuffers`: the cache makes its buffers as
`TInferCuWeightBuffer`), before anything is uploaded or enqueued - so
no product, of the same call or a later one, reads a weight another one wrote. A product
also refuses a y over its own weights or bias (`RunLinear`): weights of `EnqueueLinearAt`
in a buffer of the caller's that is also y. `EnqueueLinearIds`, which takes raw addresses
of weights, bias and ids, does not check them against y; its only caller, the MoE experts,
writes to buffers of its own.

Tests:

- `LinearSideBySide`:
  - Three products of Q8_0, Q4_K and Q6_K (200, 72 and 130 outputs, two with a bias, 300
    rows: partial tiles both ways) run side by side, enqueued and in a graph, with the bits
    of each alone unsplit; one launch and one conversion of x each time.
  - Two of them run side by side with the y of the third untouched.
  - Below the budget the three run one after another, each split.
  - On float activations they run one after another with the same bits.
  - Two groups on one x convert it once.
  - Refused before anything is uploaded or enqueued: a y over another, a y or x too small,
    the bias of the other product of a group and a single product's own weights of the
    cache as y; of `EnqueueLinearIds` too its own weights of the cache as y, y over x, an
    x short of one row per slot (one row shared by all slots is enough) and a y short of
    one row per slot; before anything is enqueued: a y over its weights in a buffer of the
    caller's (`EnqueueLinearAt`).
- `TinyQwen3MatchesCpu` runs the prompt of the Q8_0 file with `UseMmaSide` false and true,
  both unsplit: no launch side by side, then 4 per layer (two chunks), and the logits the
  same bit for bit. `Qwen35MatchesCpu` does the same for its Q8_0 case with the gated query
  of Qwen3.5 (twice as wide, split by `splitgate` after K and V): two launches side by side
  per attention layer and per dense feed-forward block, counted from the model's layers.

The CUDA test class passes, 0 of 4712 checks failed (FPC and Delphi 13; Delphi 7 builds and
runs the other classes, a 32-bit process has no CUDA tests). The
counterproofs, each against the tests of its time (the runs of 4702 checks also failed the
case of two groups on one x, which then left the budget too high for the first group -
not counted below):

| Counterproof | Checks failed | Of |
|---|---|---|
| `gemmmmag` gives the first tile of product 1 to product 0 | 5 | 4699 |
| a y over another y not refused | 1 | 4702 |
| side by side below the budget too | 1 | 4699 |
| the sizes of x and y not checked | 3 | 4705 |
| a buffer of the weight cache accepted as y | 1 | 4707 |
| a y over its own weights not refused (`RunLinear`) | 1 | 4707 |
| `EnqueueLinearIds` without both `CheckBuffers` calls | 2 | 4711 |
| `EnqueueLinearIds` without the size of y for a shared x | 1 | 4711 |
| `EnqueueLinearIds` without the check of y over x | 1 | 4712 |
| the model runs Q, K and V one by one again | 3 | 4708 |

The reviews (Claude and Codex, seven rounds) found that a y over a buffer of the weight cache
went unchecked - first closed by address checks within a group, which left two calls one
after another open, then by the class of the cache's buffers - that the buffer sizes were
not checked at all, that the side-by-side path looked the weights up twice on decode steps
and with `UseMmaHalf` false, that the model test compared another switch than the one it
named, that `EnqueueLinearIds` checked none of the buffers, nor y over x, nor the width of
x, and that the Qwen3.5 test only asked for some launch side by side instead of their exact
count.

### The CPU backend against llama.cpp, memory bandwidth and sgemm (2026-12-31)

Backlog B34, step 1. llama.cpp b12977 (official Windows CPU builds) and `llm-bench` on the same
files, 512 prompt tokens, then 128 new ones at depth 512; five rounds, the programs alternating
within each round, medians in tokens/s, power throttling off for both. `llm-bench` with its
default KV cache (floats), in brackets with `LAI_KV_F16=1`; `llama-bench` with its defaults. FPC
3.2.4 on the i9-14900K (Windows), FPC 3.3.1 on the Snapdragon X. The i9 was in use for other work
(editors, agents), not for other measurements.

| Computer, model | Threads | Prefill: ours | llama.cpp | Ratio | Decode: ours | llama.cpp | Ratio |
|---|---|---|---|---|---|---|---|
| i9, Qwen3-0.6B Q8_0 | 16 | 785 (793) | 680 | 1.15 | 63.6 (67.9) | 81.0 | 0.79 (0.84) |
| | 22 | 823 (855) | 817 | 1.01 | 64.6 (67.6) | 75.8 | 0.85 (0.89) |
| i9, Qwen3-30B-A3B Q4_K_M | 16 | 82.9 (81.5) | 130.8 | 0.63 | 16.0 (16.3) | 21.8 | 0.73 (0.75) |
| | 22 | 89.7 (91.1) | 156.0 | 0.58 | 16.1 (16.2) | 23.9 | 0.67 (0.68) |
| i9, gpt-oss-20b MXFP4 | 16 | 127.1 (127.5) | 100.5 | 1.26 | 20.3 (20.8) | 21.8 | 0.93 (0.95) |
| | 22 | 143.0 (143.6) | 122.1 | 1.17 | 21.0 (21.1) | 22.2 | 0.95 (0.95) |
| Snapdragon X, Qwen3-0.6B Q8_0 | 8 | 547 (557) | 1,097 | 0.50 | not usable | | |

- *Snapdragon decode:* between 38 and 61 tokens/s within one series, the read bandwidth fell from
  100 to 47 GB/s between two runs of `cpu-bench`: the laptop clocks down under load. The prefill
  ratio was 0.45 in a first series and 0.50 in the one of the table.
- *Memory bandwidth* (`demos/infer/cpu-bench`, new): i9 read 69 to 72 GB/s and triad 60 to 68
  GB/s, with 8, 16 and 22 threads alike. Snapdragon read 100, triad 68 GB/s before it clocks down.
- *Decode against the bandwidth of the i9:* the weights read per token, from the tensor sizes of
  the files (of the experts the chosen share), at 72 GB/s; the KV cache is not counted, so the
  real ceiling is somewhat lower:

  | Model | Weights per token | Ceiling | Ours | llama.cpp |
  |---|---|---|---|---|
  | Qwen3-0.6B Q8_0 | 0.63 GB | 114 tokens/s | 57 % | 71 % |
  | Qwen3-30B-A3B Q4_K_M | 1.92 GB | 38 tokens/s | 43 % | 64 % |
  | gpt-oss-20b MXFP4 | 2.58 GB | 28 tokens/s | 75 % | 79 % |

- *Products of 512 rows*, `Linear` with F32 weights against `cblas_sgemm` of OpenBLAS 0.3.34,
  GFLOP/s, results equal within 2e-5 absolute:

  | Inputs x outputs | i9: ours | sgemm | Ratio | Snapdragon: ours | sgemm | Ratio |
  |---|---|---|---|---|---|---|
  | 1024 x 1024 | 507 | 511 | 0.99 | 163 | 440 | 0.37 |
  | 1024 x 3072 | 603 | 925 | 0.65 | 169 | 468 | 0.36 |
  | 3072 x 1024 | 514 | 961 | 0.54 | 146 | 451 | 0.32 |
  | 4096 x 4096 | 553 | 988 | 0.56 | 158 | 481 | 0.33 |

- *Against the proposed gates* (decode 0.9 of llama.cpp or 80 % of the bandwidth; float kernel 0.7
  of sgemm): the decode of gpt-oss-20b passes, that of both Qwen3 models does not; the float kernel
  passes in one of four shapes on the i9 and in none on the Snapdragon. The gaps are backlog B35.
- *Not measured:* the M5 Pro (off) and Linux on the i9.

### Q4_K on AVX2, step 1: the activation quantizer (2027-01-02)

Backlog B35, item 1. Measured first, on the i9-14900K (FPC 3.2.4, Windows, a virtual machine
with a load of about 1.4 cores beside it), the programs alternating within each round:

- *Not the experts:* the dense Qwen3-0.6B Q4_K_M had the larger gap, prefill 546 against 1,392
  tokens/s with 16 threads.
- *Not AVX-VNNI, not the repacked weights:* llama.cpp b12977 (official Windows CPU build) ran the
  prefill at 1,255 to 1,412 tokens/s with 16 threads, whether its `alderlake` or its `haswell`
  library was loaded, with `--repack 0` or `1`.
- *Its prefill does depend on a switch of its own:* `GGML_CPU_TILED_MM=0` against `1`, `haswell`
  library, `--repack 0`, medians of three: 101.6 against 190.1 tokens/s with one thread, 864
  against 1,266 with 16; the decode does not change.
- *Not the wake-ups of the thread pool:* an empty `Run` takes 3 to 4 us with 16 threads; waking
  only the workers that sleep changed neither that nor the tokens/s, and was dropped.

Where a `Linear` of 1024 x 1024 Q4_K weights spent its time on one P core, in ns per block of 256
weights and row, 128 rows: 9.8 in all, of which the integer kernel 4.4, the scaling of its sums in
double about 3.6, and the quantization of the activations to Q8_K about 1.8 - plain Pascal, 1.8 us
per block of 256 activations. With a single row, as in the decode, the calling thread quantizes
alone while the others wait: 13 ms per token of Qwen3-30B-A3B in its experts alone, by
calculation.

Two changes, with the bytes of the Pascal code (whose limit for a block of zeros was corrected
with them: `$02FE0000`, 3.7321945e-37, is the last magnitude for which `-127 / m` overflows):

- `InferQ8KQuantizeRow`, an AVX2 kernel behind `InferQuantizeRowQ8_K`: 34 ns per block instead of
  1,804 (E core 80 instead of 2,363).
- The Q4_K kernels read the eight minimums back with two loads of 4 bytes, as they were stored,
  not one of 8 over both: one row 5.5 ns per block instead of 8.4, two rows 3.3 instead of 4.4
  (E core 16.3 instead of 17.8 and 11.9 instead of 12.7). In `Linear` with 128 rows this alone
  gave 7.7 instead of 9.8 on the P core, more than in the kernel by itself.

Medians of three rounds in tokens/s, 512 prompt tokens, then 64 new ones at depth 512, half-float KV
cache (`LAI_KV_F16=1`) as in llama.cpp:

| Model | Threads | Prefill: before | now | llama.cpp | Ratio | Decode: before | now | llama.cpp | Ratio |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B Q4_K_M | 1 | 55.3 | 77.9 | 194.9 | 0.40 | 23.2 | 27.3 | 29.6 | 0.92 |
| | 16 | 549 | 673 | 1,449 | 0.46 | 73.2 | 94.2 | 98.3 | 0.96 |
| | 22 | 648 | 801 | 1,351 | 0.59 | 75.2 | 91.0 | 104.8 | 0.87 |
| Qwen3-30B-A3B Q4_K_M | 16 | 83.1 | 106.1 | 139.8 | 0.76 | 16.2 | 23.2 | 22.1 | 1.05 |

### Q4_K and Q6_K on AVX2, step 2: four token rows at once (2027-01-02)

`InferKUnpack` unpacks a Q4_K or Q6_K weight row into one common form (quants as bytes, the group
scales and minimums as int16, the two factors in double), `InferKDotX4` multiplies it with four
activation rows: exact int32 sums per block, then the double arithmetic of the reference on the
four rows in one vector, in its order and without FMA. So the results keep their bits - exact and
fast mode alike, and one token at a time still gives the bits of the prefill. Rows left over from
the fours take the kernels of before. `Linear` of 1024 x 1024 with 128 rows, one core of the
i9-14900K, ns per block and row:

| | before step 1 | after step 1 | now |
|---|---|---|---|
| Q4_K, P core | 9.8 | 5.9 | 3.2 |
| Q6_K, P core | 8.2 | 6.5 | 3.3 |
| Q4_K, E core | 19.7 | 16.8 | 10.4 |
| Q6_K, E core | 18.8 | 16.6 | 10.4 |

Prefill of 512 tokens in tokens/s, medians of three rounds as above, all columns but
"before step 1" measured anew:

| Model | Threads | before step 1 | after step 1 | now | llama.cpp | Ratio |
|---|---|---|---|---|---|---|
| Qwen3-0.6B Q4_K_M | 1 | 55.3 | 77.6 | 125.3 | 195.3 | 0.64 |
| | 16 | 549 | 680 | 1,013 | 1,460 | 0.69 |
| | 22 | 648 | 804 | 1,151 | 1,340 | 0.86 |
| Qwen3-30B-A3B Q4_K_M | 16 | 83.1 | 105.7 | 145.3 | 139.5 | 1.04 |

Step 3 below replaces `InferKDotX4` for Q4_K, and for Q6_K on CPUs with AVX-VNNI. The decode uses
the one-row kernels of step 1 and did not change beyond the spread of the rounds.
Tried and dropped: the token rows in chunks of 16 (1 %, with the two-row kernel), and prefetching
the next four rows (Qwen3-0.6B 3 to 6 % faster, Qwen3-30B-A3B 1 % slower, E cores slower).

### Q4_K and Q6_K on ARM: quantizer, 4 x 4 and 4 x 1 kernels (2027-01-02)

The same gap on aarch64, closed in the same order; every kernel gives the bits of the reference, in
exact and fast mode alike:

- `InferQ8KQuantizeRow` in plain NEON: 135 ns per block of 256 activations instead of 2,115 (M5 Pro),
  68 instead of 2,048 (Snapdragon X).
- `InferKPanel4x4` for a prompt: four weight rows times four activation rows with SMMLA, on CPUs with
  FEAT_I8MM (`HasArmI8mm`). `InferKPanelUnpack` unpacks the weights per call, `InferKPanelPair`
  interleaves the activation rows in place. Used from 12 token rows on: with four rows the unpacking
  cost more than it saved (7.2 against 4.3 ns per block on the M5 Pro).
- `InferQ4KDotRows4` / `InferQ6KDotRows4` for one token at a time, and for what the panels leave: four
  weight rows times one activation row with SDOT. Without I8MM they serve the prompt too, as fast as
  the two-row kernels did.

Medians of five rounds in tokens/s, the programs alternating; Qwen3-0.6B Q4_K_M, 512 prompt tokens,
then the decode at depth 512 (64 new tokens, 32 on the laptop), half-float KV cache, llama.cpp b12977
(its official macOS and Windows arm64 packages) on the CPU alone:

| Device | Threads | Prefill: before | now | llama.cpp | Ratio | Decode: before | now | llama.cpp | Ratio |
|---|---|---|---|---|---|---|---|---|---|
| M5 Pro | 1 | 91.2 | 221.7 | 220.3 | 1.01 | 45.9 | 57.3 | 65.9 | 0.87 |
| | 6 | 458 | 1,113 | 1,068 | 1.04 | 117.0 | 156.7 | 185.0 | 0.85 |
| | 12 | 749 | 1,723 | 1,727 | 1.00 | 106.1 | 134.1 | 222.4 | 0.60 |
| Snapdragon X | 8 | 343 | 890 | 985 | 0.90 | 64.4 | 75.1 | 99.6 | 0.75 |

The laptop clocks down under load: its rounds spread by 10 to 20 % in the prefill, and more in the
decode of llama.cpp (63.7 to 100.3).

What the measurements decided:

- *The M5 Pro runs half as many SMMLA per cycle as SDOT* (1.7 and 3.4 measured, in a loop of
  nothing else): the matrix instruction, with twice the products, gains nothing by itself there. The gain of the 4 x 4 kernel comes from unpacking
  and loading less often.
- *Weight rows in memory order.* A first 4 x 1 kernel took one block of each of the four rows in turn:
  faster on weights in the cache (5.2 instead of 6.4 ns per block), slower in the model (144 instead
  of 153 tokens/s with 6 threads). Prefetching made it worse (139 and 137). One row after the other,
  with the double arithmetic for the four rows afterwards, is faster in both.
- *`ld1 {v2.h}[0]` keeps the rest of the register* and so waits for its last value: the double
  arithmetic took 8.5 cycles per block and row, 2.5 with `ldr h2`.
- *Not the attention, for the rest of the decode gap:* from depth 16 to 1,024 a token of ours gets
  10.2 ms slower on one thread, one of llama.cpp 12.6 ms. What is left is in `Linear`, and grows with the
  threads: 1,024 x 1,024 Q4_K weights in the cache take 25 us with one thread, 6.5 with 6 and 11.6
  with 12 (see the next section).

### One token row: fewer, larger work items (2027-01-02)

A `Linear` handed its outputs to the threads in tiles of 16, each of them a work item to be claimed:
64 items for 1,024 outputs, of about a microsecond or less each, in every one of the roughly 200
such steps of a token (128 and 192 items for the wider ones). With one token row it now makes at most four items per thread
(`ONE_ROW_ITEMS`), still claimed by whoever is free; several rows at once, as in a
prompt, keep the tiles. This concerns every
weight format, and no result changes: the tiles are the same.

Decode of Qwen3-0.6B Q4_K_M at depth 512 in tokens/s, half-float KV cache, medians of five rounds
with the programs alternating. "1", "2" and "4" are the items per thread:

| M5 Pro, threads | tiles (before) | 1 | 2 | 4 (now) | llama.cpp b13895 | now / llama.cpp |
|---|---|---|---|---|---|---|
| 4 | 130.9 | 167.8 | 164.5 | 162.0 | 160.7 | 1.01 |
| 6 | 152.8 | 189.6 | 186.2 | 184.0 | 185.3 | 0.99 |
| 8 | 136.8 | 189.3 | 185.8 | 184.3 | 204.4 | 0.90 |
| 10 | 143.5 | 197.5 | 193.5 | 191.1 | 221.0 | 0.86 |
| 12 | 137.1 | 191.5 | 190.4 | 186.1 | 220.5 | 0.84 |
| 18 | 101.4 | 183.4 | 175.8 | 151.5 | 178.9 | 0.85 |

(The column "1" comes from a run of its own a few minutes earlier.) The i9-14900K, with 8 P and 16
E cores, 128 new tokens; Qwen3-30B-A3B three rounds and 32 new tokens:

| i9-14900K | Threads | tiles (before) | 1 | 2 | 4 (now) | b12977 | b13895 | now / b13895 |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B Q4_K_M | 8 | 104.9 | 109.1 | 110.6 | 110.6 | 109.0 | 108.7 | 1.02 |
| | 16 | 97.4 | 83.9 | 97.2 | 99.0 | 100.4 | 100.5 | 0.99 |
| | 22 | 94.6 | 87.4 | 95.1 | 93.2 | 106.5 | 104.7 | 0.89 |
| Qwen3-30B-A3B Q4_K_M | 16 | 23.3 | 19.2 | 22.4 | 23.3 | 23.3 | 23.2 | 1.00 |

- *One item per thread is best on the Mac and worst on the i9:* there it costs up to 18 % as soon as
  E cores take part, because every `Linear` then waits for the slowest core. Four items cost the i9
  nothing beyond the spread and keep most of the gain on the Mac, except with 18 threads.
- *Dropped:* an even split into exactly as many items as intended (rounding up leaves 1,024 outputs
  on 18 threads with 16 items); it differed from the rounded one by less than the spread on both
  machines.

The newer llama.cpp (b13895, 2027-01-01) reads prompts faster on the i9 than b12977, which the
sections above compare with: Qwen3-0.6B Q4_K_M 1,613, 1,762 and 1,824 tokens/s with 8, 16 and 22
threads instead of 1,268, 1,464 and 1,347. Ours were at 813, 1,025 and 1,169 at this point, a ratio
of 0.50, 0.58 and 0.64, and at 148.8 against 148.0 with Qwen3-30B-A3B and 16 threads; the next
section has the state after it.

### Q4_K and Q6_K on AVX2, step 3: grouped blocks, AVX-VNNI, RMSNorm (2027-01-02)

*What makes b13895 faster*, measured first: Qwen3-0.6B Q4_K_M on the i9-14900K, `llama-bench -p 512
-n 0`, official Windows CPU builds, medians of three in tokens/s. `alderlake` and `haswell` are two
of the CPU libraries of the build, the first being the one it picks on this CPU:

| | 1 thread | 16 threads |
|---|---|---|
| b12977, `alderlake` | 190.8 | 1,450 |
| b13895, `alderlake` | 247.7 | 1,778 |
| b13895, `haswell` | 187.0 | 1,419 |
| b13895, `alderlake`, `--repack 0` | 202.5 | 1,308 |
| b13895, `alderlake`, `GGML_CPU_TILED_MM=0` | 208.0 | 1,597 |
| b13895, `alderlake`, both | 98.6 | 844 |
| b13895, `alderlake`, `-fa off` | 187.6 | 1,155 |

So the gain over b12977 comes with the library for CPUs with AVX-VNNI; without it b13895 is as fast
as its predecessor. Our own prefill spent 76 % of its time in `Linear` with one thread, 16 % in the
attention and 6 % in RMSNorm.

*The kernels.* `InferKGroupUnpack` and `InferKGroupRow` put weights and activations into the same
order: each 32-bit lane of a vector holds four quants of one group, so that a group scale is
applied to sums of its products, no longer to every pair of them. `InferQ4KGroupX4` and `InferQ6KGroupX4` multiply that with four
token rows, with `vpdpbusd` on CPUs with AVX-VNNI; Q4_K has a variant for AVX2 alone, Q6_K without
AVX-VNNI stays with `InferKDotX4` of step 2. The sums per block are the exact int32 ones, the double
arithmetic after them is that of the reference in its order, without FMA: the results keep their
bits. Kernel alone, four blocks and 64 rows, ns per block and row:

| | step 2 | AVX2 | AVX-VNNI |
|---|---|---|---|
| Q4_K, P core | 2.75 | 2.13 | 1.91 |
| Q6_K, P core | 2.74 | - | 2.13 |
| Q4_K, E core | 9.52 | 6.94 | 6.58 |
| Q6_K, E core | 9.53 | - | 7.75 |

- *Aligned activation blocks:* 320 bytes from a cache line on instead of the 292 of a Q8_K block
  made the kernel 16 to 23 % faster on the P core.
- *In pieces that stay in the L1 cache:* the first version took all rows of a prompt for one output
  after the other and gained only 12 to 18 % in the model. Now it is four blocks, 16 rows and the 16
  outputs of a tile at a time.
- *RMSNorm* has AVX2 kernels for the sums of squares of four rows (`InferRowSquares4`) and for the
  scaling (`InferScaleRow`), with the bits of the Pascal code: about 1 % of the prefill instead
  of 6. NEON still runs the Pascal code.

512 prompt tokens, decode at depth 512, half-float KV cache, tokens/s, medians of five rounds
(three with one thread and for Qwen3-30B-A3B), the programs alternating; Windows 11, FPC 3.2.4,
"before" with the kernels of step 2 and the work items of the previous section:

| Model | Threads | Prefill: before | now | b13895 | Ratio | Decode: before | now | b13895 | Ratio |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B Q4_K_M | 1 | 122.7 | 183.3 | 253.0 | 0.72 | 25.0 | 23.7 | 27.7 | 0.86 |
| | 8 | 792 | 1,164 | 1,605 | 0.73 | 105.9 | 111.9 | 105.8 | 1.06 |
| | 16 | 1,033 | 1,419 | 1,786 | 0.79 | 95.3 | 101.5 | 104.5 | 0.97 |
| | 22 | 1,161 | 1,529 | 1,854 | 0.82 | 96.7 | 98.1 | 108.1 | 0.91 |
| Qwen3-30B-A3B Q4_K_M | 16 | 147.4 | 183.3 | 148.0 | 1.24 | 23.6 | 23.6 | 23.8 | 0.99 |

The decode does not use the new kernels for the weights; its differences between "before" and "now"
are within or near the spread of the rounds. With one thread `Linear` now takes about 75 % of the
prefill and the attention about 21 %: the next candidate, for the dense models (see below).

### The attention of a prompt on AVX2: softmax, grouping (2027-01-02)

With the kernels of step 3 the attention took 23 % of the prefill of Qwen3-0.6B Q4_K_M on one thread
of the i9-14900K. Its parts, in time stamp ticks (512 tokens, half-float KV cache, medians of three runs; 2,098 million in
all, those of the softmax include 2 % from a warm-up and two decoded tokens):

| Part | Million ticks | Share |
|---|---|---|
| softmax: scale and maximum, a Pascal loop | 491 | 23 % |
| softmax: times 1 / sum, a Pascal loop | 482 | 23 % |
| softmax: `InferExpSumF32` | 84 | 4 % |
| scores, four queries at once | 318 | 15 % |
| scores, one query | 162 | 8 % |
| values, four queries at once | 377 | 18 % |
| halves widened | 91 | 4 % |
| the other value rows, the partial sums added | 74 | 4 % |

Changed, every result with the bits of before:

- *The two loops of the softmax* run on AVX2 (`InferScaleMaxF32`, `InferScaleF32`): eight scores at a
  time in double, rounded to single as before. The decode uses them too.
- *Scores in groups of four* whenever the queries start at the same key, as the values already did: where
  the prompt meets itself every row ends at another key, and its scores went one query at a time.
- *`InferAddF32`* adds the partial sums; `InferDotsF32x4` shares the last two steps of its four sums.

The attention takes 333 ms of this prompt instead of 639 with one thread, and 36 instead of 58 with
16; that is 14 % of the prefill with one. 512 prompt tokens, decode at depth 512, as in the table of
step 3 ("before" is its state, measured again):

| Model | Threads | Prefill: before | now | b13895 | Ratio | Decode: before | now | b13895 | Ratio |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B Q4_K_M | 1 | 182.5 | 208.3 | 255.1 | 0.82 | 29.6 | 29.3 | 32.0 | 0.92 |
| | 8 | 1,175 | 1,298 | 1,598 | 0.81 | 110.9 | 118.2 | 105.8 | 1.12 |
| | 16 | 1,430 | 1,527 | 1,777 | 0.86 | 103.9 | 103.0 | 104.1 | 0.99 |
| | 22 | 1,540 | 1,606 | 1,848 | 0.87 | 102.3 | 100.8 | 108.4 | 0.93 |
| Qwen3-30B-A3B Q4_K_M | 16 | 182.7 | 191.7 | 149.6 | 1.28 | 24.2 | 23.8 | 23.9 | 1.00 |

A longer prompt gains more: 1,000 tokens with 22 threads and the float KV cache at 1,465 instead of
1,341 tokens/s (the two measured in different runs of the same day).

Tried and dropped, none of them faster beyond the spread with one thread, nor with 16 (the ones marked *
were measured there only as part of the combinations): key tiles of 32 and 64* rows instead of 128, which do fit the L1 cache; score rows and buffers
aligned to 64 bytes with a stride that is no power of two*; the values in sub-blocks of 32* keys; these
together (32, aligned, 32 and 64, aligned, 64); the loads of the queries folded into the FMAs. The kernels
of ARM have no counterpart of the two softmax loops yet.

### BGE-M3 on the CPU against other engines (2027-01-02)

Until now the embeddings were timed against lembed only. i9-14900K, Windows 11, FPC 3.2.4, the 320 texts
of embed-de (16,268 tokens, 5 to 234 each), one text at a time after eight to warm up; three rounds,
the engines in turn, medians. The cosine is the lowest against the FP32 vectors of `transformers`, the
nDCG@10 that of the vectors of each engine (FP32: 0.8939).

| Engine | Weights | Threads | tokens/s | Cosine | nDCG@10 |
|---|---|---|---|---|---|
| native | Q8_0 | 22 (default) | 1,107 | 0.9985 | 0.9018 |
| llama.cpp b13895, `llama-server` | Q8_0, the same file | default | 1,185 | 0.9988 | 0.9010 |
| | | 8 | 1,104 | | |
| | | 24 | 1,184 | | |
| llama.cpp b13895, `llama-embedding` | Q8_0, the same file | 8 | 1,128 | 0.9988 | 0.9010 |
| | | 24 | 1,227 | | |
| lembed (two runs) | Q8_0, the same file | default | 521 / 502 | 0.9988 | 0.8991 |
| ONNX Runtime 1.32.0 | FP32 | default | 1,334 | 1.0000 | 0.8939 |
| ONNX Runtime 1.32.0 | INT8 | default | 2,895 | 0.9678 | 0.8911 |
| OpenVINO 2026.5.1 | FP32 | 8 | 1,146 | 1.0000 | 0.8939 |
| OpenVINO 2026.5.1 | INT8, the same file | 8 | 828 | 0.9666 | 0.8916 |

With one thread (one run each): native 122, llama.cpp 176, ONNX Runtime FP32 221 and INT8 609 tokens/s.

- *The lead over lembed is one over lembed.* The server of a current llama.cpp is 7 % faster than
  the native engine on the same file with all threads, tokenizer and HTTP included, and 1.4 times as fast
  with one. `llama-embedding`, whose time has neither tokenizer nor warm-up, comes to 11 %. The linear
  layers take 81 % of the native time (attention 5 %, GELU 7 %, LayerNorm 3 %).
- *ONNX Runtime with INT8* is 2.6 times as fast as the native engine. Its vectors are further from the FP32
  ones (0.968), the ranking on this corpus is not noticeably worse. Why it is this fast is not measured.
- *OpenVINO* gains nothing from that INT8 file. 8 threads were the fastest of 8, 16 and 24 in a trial with
  every fourth text.

Files: `BAAI/bge-m3` at `5617a9f61b02` (`onnx/model.onnx` with its data file) and `Xenova/bge-m3` at
`4de132583038` (`onnx/model_int8.onnx`). Calls: `embed-bench <gguf> all [threads|lembed]` and
`bench_embed.py ort|openvino|llama …` in `tools/infer-ref`. `llama-embedding` is not in the packages of
llama.cpp: it was built from the tag, with the `ggml` libraries of the official package, and changed in
two places: one text per pass (it fills a pass with several texts; with up to 64 texts and 2,048 tokens per pass it
reached 1,267 tokens/s), and the time of its loop printed, without the tokenizer. An empty request to
`llama-server` takes 0.2 to 0.4 ms of the 43 ms per text. Under Windows lembed finds its libraries only
with their folder in `PATH`.

### After that — as needed

Reranker (BGE-Reranker), sparse/ColBERT output of BGE-M3, Qwen3-Embedding; for further
decoders see phase D.

A separate track alongside is the distribution of large jobs to unused computers:
[distributed-execution.md](distributed-execution.md). Its executor is this engine.

## Platforms and tests

### Measurement on 2026-10-14

| Platform | Compiler | Result |
|---|---|---|
| WSL Linux aarch64 | FPC 3.2.4 (baseline) + 3.2.2 | green (MCP 1257, LLM 656, inference 1215, all demos) |
| WSL2 Linux x86_64 on the RTX computer (Ubuntu 24.04) | FPC 3.2.2 (like Docker) | green from a clean `git archive`: MCP 1257, LLM 656, inference 828 with corpus gate |
| macOS M2, aarch64-darwin | FPC 3.2.4-rc2 via SSH | green: MCP 1257, LLM 647 (the vec0 test is skipped for lack of the extension); on 2026-10-15 inference 1597 with all models (BGE-M3, Qwen3-0.6B), with corpus gate 1604, nDCG@10 0.9004 as on the Snapdragon. Found in the process: mORMot fills `CpuFeatures` on aarch64 only under Linux, so under macOS the Pascal kernels ran instead of the SDOT ones; `HasArmDotProd` queries `hw.optional.arm.FEAT_DotProd` there via sysctl. On 2026-10-16 inference 2629 including the Vulkan suite on the M2 Pro GPU via MoltenVK (Homebrew `molten-vk` 1.4.2, `vulkan-loader` 1.4.363.0, `LAI_REQUIRE_VULKAN=1`). |
| Windows ARM, aarch64-win64 | FPC 3.3.1 (fpcupdeluxe, `D:\bin\fpc`) | green: MCP 1257 and LLM, **but** only with an ARM64 `sqlite3-64.dll` (sqlite.org 3.51.2) next to the binary. mORMot2 has no static SQLite for this target. There is no script yet. |
| Windows x64 | Delphi 13 | green (MCP 1257, LLM 659, inference 1205) |
| Windows x64 under Prism | FPC 3.2.2 | compatibility probe only, not for performance statements |
| Windows 11 x64, i9-14900K, 96 GB, RTX 5090 (32 GB, driver 616.64), via SSH (`ai-rtx5090`) | FPC 3.2.2 win64 (compiled locally, run natively) | green, state `bfd2507` + README rework: MCP 1257, LLM 656 (with vec0), inference 821 (without the converted FP32 model, whose tests skip); the Delphi 13 test binary there is green as well (inference 818 before the last tests). Delphi 13 is installed, the CUDA toolkit (`nvcc`) is not. |
| Windows x86 | **Delphi 7** | green after the rework (MCP 1253, LLM 647, inference 669; vec0 skipped, there is no 32-bit bundle), see below |

### Roles in the test plan

Compiler compatibility, numerical correctness and performance are checked **separately**.
There must be no green results from skipped tests:
- Mandatory tests without a model are separate from model-dependent runs.
- Skipped tests are reported explicitly.
- Untested mORMot targets count as "unchecked".

| Platform | Role |
|---|---|
| WSL aarch64, FPC 3.2.4 + 3.2.2 | Main correctness; differential tests scalar ↔ NEON |
| macOS M2 | Mapping, file system, NEON correctness; native benchmarks |
| Windows x64 (RTX computer) | AVX2 correctness and native x64 performance (also POPCNT for the store); CUDA differential tests and performance |
| Linux x64 | Deployment target (Docker); on the RTX computer via WSL2 (Ubuntu 24.04, FPC 3.2.2, account `rtx5090`), set up since 2026-10-14 |
| Delphi 13 Win64 | Compiler/ABI and runtime correctness |
| Delphi 7 Win32 | Build plus small tests on RTTI, Unicode, numerics and memory limits; **no** performance gate |
| Windows ARM, FPC 3.3.1 | experimental until script and SQLite DLL are settled |
| Windows x64 under Prism | Compatibility probe |

## Delphi 7

> **Done (2026-10-14):** all 22 units build, both suites run green under Delphi 7
> (`scripts/run-delphi7-tests.ps1`), and also continue to run under FPC 3.2.4/3.2.2, Delphi 13,
> macOS and Windows ARM. Implemented as planned below; plus one finding: the stdio transport
> would have encoded incoming UTF-8 twice under Delphi 7 (`StringToUtf8` on an AnsiString) —
> fixed in `McpReadLine`, secured by `StdioReadsUtf8Unchanged`, which for the first time
> checks the real read path. Added beforehand: `RegistriesKeepTheirContract` and
> `TypedToolCarriesManagedFields` as a net for the rework, afterwards
> `GenericShellMatchesRecordTool`. Traps for the engine: see "Practice" below.

**Finding before the rework (2026-10-14, dcc32 against mORMot2 master):**
- The mORMot2 core, `mormot.db.raw.sqlite3.static` and `mormot.net.client` build.
- Of the 22 landrixai units, **11** build unchanged: `llm`, `llm.types`, `llm.openai`,
  `llm.anthropic`, `llm.sse`, `embeddings`, `embed.provider`, `vectorstore`, `rag`,
  `sqlite`, `mcp.tools`.

The obstacles:

| Cause | Places | Consequence |
|---|---|---|
| `TMcpToolBase<T: record>` (generic class, `mcp.pas:1068`) | 1, plus the specialisation `rag.tool.pas:75`; in the consumer about 200 uses | `mcp`, `mcp.stdio`, `mcp.legacy`, `mcp.server`, `rag.tool`, `llm.structured`, `agent.mcp` |
| generic registries `IKeyValue<>`/`TPair<>` from `mormot.core.collections` (`mcp.pas:1153 ff.`, `:3386 ff.`) | 12 | MCP core |
| `exit(value)` | ~37 (`mcp.server` 21, `mcp` 12, `agent`, `agent.mcp`, `vectorstore.native`) | among others `agent` |
| Record with methods (`TTopK`, `vectorstore.native.pas:267`) | 1 | `vectorstore.native` |
| `for … in` | 4 (`mcp.pas`) | MCP core |
| UTF-8 BOM | `mcp.server.pas` | `mcp.server` |
| missing `uses mormot.core.unicode` (`Utf8ToString`) | 2 | `embed.lembed`, `vectorstore.sqlitevec` |

Further errors may lie behind the first ones.

**Approach (agreed with Codex):**
1. **Mechanical:**
   - replace `exit(x)`;
   - remove the BOM and add `uses`;
   - convert `TTopK` to the mORMot pattern
     (`{$ifdef USERECORDWITHMETHODS}record{$else}object{$endif}`);
   - replace `for … in`.
2. **Registries:** convert to a non-generic mORMot structure (`TSynDictionary`) for **all**
   compilers. One code path is better than `{$ifdef}` branches.
3. **Typed tools:** a non-generic base that takes an RTTI descriptor.
   - `TypeInfo` alone delivers **no** record field metadata under Delphi 7. The base
     therefore takes registered `TRttiCustom` descriptions (`Rtti.RegisterFromText`, with
     its layout rules).
   - Initialisation and release of managed fields (strings, dynamic arrays) of the argument
     records must be preserved in the process.
   - `TMcpToolBase<T>` stays under `HASGENERICS` as a thin shell on top, so that the
     consumer stays unchanged.
4. **Tests:**
   - own script `run-delphi7-tests.ps1` (Win32, dcc32, explicit paths; the installed
     `dcc32.cfg` points to a wrong path);
   - programs that need generics are left out;
   - mandatory are runtime tests on schema generation, serialisation, Unicode, store and
     numerics, not only "builds".
5. The consumer's backend stays FPC-only and is **not** part of this port.

Main risk: treating the whole thing as pure syntax work while schema generation,
serialisation or the lifetime of managed fields break at runtime. Effort: a few days.

**Practice (learned during the rework, also applies to the engine):**
- No array constructors (`TFoo.Create(1, 2)`), no `Default()`, no `as` from interface to
  class (`ObjectFromInterface`), no `TThread.Start` (`TSynThread`), no constant
  `-2147483648` (`Low(integer)`), no `UnicodeString` without `HASVARUSTRING`, no global
  `FormatSettings` (before Delphi XE).
- No UTF-8 BOM and no non-ASCII characters in string literals: Delphi reads a file without
  a BOM as ANSI.
- After the first error dcc32 often reports follow-on errors in foreign units (also in
  mORMot) — always fix the first error.
- Delphi 7 truncates the program name at the first dot (`mcp.tests` → `mcp.exe`) and needs
  FastMM4 as a separate library.

**Engine under Delphi 7 / Win32:**
- Pure Pascal reference, no SIMD obligation. Assembler would be possible, but is not a goal.
- Large weights as Q8_0/F16; norm parameters and the like stay F32. Accumulation is in FP32.
- Context, batch, scratch and KV cache are limited. The model is never unpacked completely
  to FP32.
- Address space: 2 GB, with LAA on 64-bit Windows 4 GB. The mapping helper of mORMot rejects
  views above `MaxInt` on CPU32, so `mormot.ai.infer.memory` maps in windows.
- Gate: correctness only, no performance.

## Templates and licences

| Area | Project | Licence | Use |
|---|---|---|---|
| Decoder framework | llama2.c (Karpathy) | MIT | port |
| Model details | candle (Hugging Face) | MIT / Apache 2.0 | look up; code only from the MIT branch |
| Specification | transformers (Hugging Face) | Apache 2.0 | look up **only** |
| Tokenizer | tokenizers (Hugging Face) | Apache 2.0 | look up **only** (clean room) |
| Quantisation, GGUF, CPU kernels | llama.cpp / ggml | MIT | port selectively |
| CUDA kernels | calm (zeux), llama.cpp | MIT | port selectively |

**Do not use:** PasLLM (AGPL 3.0) and neural-api (LGPL 2.1) as a template.

**Obligations:**
- When porting, carry the copyright notice of the template along and record the origin per
  file.
- Apache 2.0 code is **not** adopted: it is incompatible with GPLv2, one branch of the
  triple licence, and cannot simply be relabelled.
- Before every adoption, check the current LICENSE file of the template. (No legal advice.)

**Models:** BGE-M3 (MIT), Qwen3 (Apache 2.0, used only as weights, not as code).

## Reference values

| | |
|---|---|
| BGE-M3 | 24 layers, hidden 1024, 16 heads, FFN 4096, approx. 568M parameters |
| BGE-M3 memory | FP32 approx. 2.2 GB, Q8_0 approx. 600 MB |
| Generation | limited by the memory bandwidth: tokens/s ≈ bandwidth / model size |
| lembed today (Snapdragon X, WSL) | ~25 texts/s short, ~3.6–5.7 texts/s at ⌀ 51 tokens |

## Open decisions

1. ~~Licence~~ — **decided 2026-10-14**: mORMot triple licence for the whole repo, also for
   the engine (`LICENSE`).
2. ~~Timing of the Delphi 7 port~~ — **done 2026-10-14**, before the first engine code: the
   engine is built from the start under `run-delphi7-tests.ps1`.
3. ~~Maximum context length for embeddings~~ — **decided 2026-10-17**: 512 tokens as in
   contract v1 (reason: [the 0.1.0 changelog](changelog/0.1.0.md) B7).
