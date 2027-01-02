# mormot2-ai — the `mormot.ai.*` extension for mORMot2 (FPC · Delphi 7 … 13)

A **mORMot-native** AI extension for **Free Pascal** and **Delphi 7 to 13** — the same
compiler range as mORMot2. It covers the Model Context Protocol, LLM clients, embeddings,
vector search and RAG, and it brings **its own inference engine in plain Object Pascal**:
no Python, no llama.cpp, no foreign `.so`/`.dll` to ship (the GPU backends load only the
system's Vulkan loader or NVIDIA driver). mORMot2's HTTP stack, JSON,
RTTI, SQLite and crypto are the foundation, not a dependency we tolerate.

> **Status, 2026-12-06 (release 0.1.0):** MCP, LLM clients, agent loop, RAG and the native
> vector store are done and in use. The native inference engine runs BGE-M3 embeddings
> from the same GGUF file as `lembed`, with the same quality and 1.6 to 2.2 times its speed
> on x86_64, and it is the recommended provider of the consuming backend. Behind
> `ILlmClient` it runs the decoder families **Qwen3**, **Qwen3-MoE**, **Qwen2.5**,
> **gpt-oss**, **Gemma 4** (E2B to 31B, dense and mixture of experts) and **Qwen3.5 /
> Qwen3.8** (Gated DeltaNet), from safetensors or llama.cpp GGUF files, with greedy output
> checked against `transformers`; chat templates, tool calls, a prompt cache and answers
> bound to a subset of JSON Schema (not together with tools) included. The forward pass runs on the CPU (NEON, AVX2), on Vulkan
> (an RTX 5090, an Adreno X1-85, Apple GPUs through MoltenVK) and on CUDA. Three test
> suites - about 29,700 assertions on Windows x64 with every model, fewer where a feature
> or a model is missing - pass on every platform in the table below (the inference suite
> wherever it ran).

## What it does

| Area | Units | In short |
|---|---|---|
| **MCP server** | `mormot.ai.mcp[.server/.stdio/.tools]` | protocol revision **2026-07-28** (stateless); tools from typed records, input schema generated from RTTI; stdio, HTTP, Streamable HTTP, in-process; OAuth 2.1 resource server (opt-in) |
| **LLM clients** | `mormot.ai.llm[.openai/.anthropic/.native/.sse/.structured]` | OpenAI wire as lingua franca (OpenAI, LiteLLM, Ollama-compatible), native Anthropic driver, local models on the native engine (Qwen3, Qwen3-MoE, Qwen2.5, gpt-oss, Gemma 4, Qwen3.5, Qwen3.8; CPU, CUDA, Vulkan); streaming, tool calls, reasoning, structured output, answers bound to a JSON schema, vision |
| **Agent** | `mormot.ai.agent[.mcp]` | tool-calling loop; MCP tools usable by the agent |
| **Embeddings** | `mormot.ai.embeddings`, `.embed.{native,provider,lembed}` | one `IEmbedder` seam: the native engine, any OpenAI-compatible API, or sqlite-lembed |
| **Vector search** | `mormot.ai.vectorstore[.native/.sqlitevec]` | native store in mORMot's SQLite: float32 rows as the truth, 1-bit RAM index with exact rescoring, SQL key filters — measured at 2 million × 1024 |
| **RAG** | `mormot.ai.rag[.tool]` | strict, atomic ingestion; retrieval; RAG as an MCP/agent tool |
| **Load governor** | `mormot.ai.governor` | paces bulk jobs: duty cycle, CPU temperature threshold (Linux hwmon), GPU temperature threshold (NVML), throughput heuristic; `TGovernedEmbedder` wraps any `IEmbedder` |
| **Telemetry** | `mormot.ai.telemetry` | CPU load (Windows, Linux, macOS), CPU clock and temperature (Linux), NVIDIA boards through NVML loaded at run time (power, limit, temperature, load, clock, energy counter); a recorder per phase with time-weighted means, sampled peaks and tokens per joule from the energy counter; whatever a platform lacks is reported, never a silent 0 |
| **Native inference** | `src/infer/mormot.ai.infer.*` | GGUF and safetensors loaders (one file or several with an index); Q8_0, Q4_0, Q5_0, Q5_1, Q4_K, Q6_K, MXFP4 weights; SentencePiece/Unigram, byte-level BPE and SentencePiece-style BPE tokenizers (`tokenizer.json`, `vocab.json` + `merges.txt` or GGUF); the XLM-RoBERTa encoder (BGE-M3) and a decoder with dense and mixture-of-experts layers, sliding-window attention, layers without rotary positions and Gated DeltaNet layers with a recurrent state (Qwen3, Qwen3-MoE, Qwen2.5, SmolLM3, gpt-oss, Gemma 4 - E2B and E4B with their per-layer inputs and shared KV layers too - and Qwen3.5 on the CPU), embedding rows instead of ids and decoder stacks of larger checkpoints, with or without their own embedding and head, or with several heads picked per call (`ForwardEmbeds`, which also hands back the normed last row, on a GPU too, and `CreateStack`), chat templates, sampler, prompt cache, JSON-constrained decoding (`mormot.ai.infer.grammar`: a subset of JSON Schema compiled to a byte matcher that masks the logits of every step); CPU backend with NEON and AVX2 kernels and its own thread pool (jobs may take the index of their thread, for scratch buffers per thread; weights are converted at load on it); Vulkan (embedded SPIR-V) and CUDA (embedded PTX, driver API) without shipped libraries |

## Where it runs

Number of assertions per suite, every one passing; all rows ran on 2026-12-06 on the same
commit:

| Platform | Compiler | MCP | LLM | Inference |
|---|---|---|---|---|
| Windows x64 (i9-14900K, RTX 5090) | FPC 3.2.2 | 1459 | 1534 | 26720 ³ |
| Windows x64 (i9-14900K, RTX 5090) | Delphi 13 | 1459 | 1537 | 26720 ³ |
| Windows x86 (i9-14900K) | **Delphi 7** | 1455 | 1535 | 11230 ⁴ |
| Linux x86_64 (WSL2, i9-14900K) | FPC 3.2.2 | 1459 | 1549 | 13989 ⁵ |
| macOS aarch64 (M5 Pro) | FPC 3.2.4 | 1459 | 1536 | 14140 ⁶ |
| Windows ARM64 (Snapdragon X) | FPC 3.3.1 ¹ | 1459 | 1534 ² | 14148 ¹ |
| Linux aarch64 (WSL2, Snapdragon X) | FPC 3.2.4 | 1459 | 1551 | – ⁷ |

¹ FPC 3.3.1 is a development compiler, the only one for this target (FPC 3.2 and Delphi
have none), so this row does not count as a release platform. The Vulkan suite runs on the
Adreno X1-85 GPU (`LAI_REQUIRE_VULKAN=1`) with the small models: the Qwen3-0.6B head
exceeds the 128 MB the GPU binds per buffer and runs in parts (backlog B11).
² Needs an ARM64 `sqlite3-64.dll` next to the binary — mORMot2 ships no static SQLite for
that target.
³ With every model, gpt-oss-20b, Gemma 4 up to 31B, Qwen3.8-27B and Qwen3-30B-A3B
included, on the CPU and on the RTX 5090 through CUDA and Vulkan. Only the BGE-M3 corpus
gate (`LAI_INFER_GATE=1`) is not part of the count.
⁴ Natively on the same machine. In a 32-bit process CUDA and every model whose weights
need more address space skip (Qwen3-0.6B in F32, Qwen3.5, Gemma 4, Qwen3-TTS, the large
GGUF files); the tiny models, the tokenizers, the chat templates and the Vulkan kernels
run.
⁵ The production target (Docker uses the same FPC 3.2.2), AVX2 kernels on the System V
entry, with Qwen3-0.6B, BGE-M3 Q8_0 and Gemma 4 E2B Q4_0. Vulkan there is llvmpipe (a CPU
implementation), so the model tests on the device skip. The BGE-M3 corpus gate passed in
an earlier run (2026-10): nDCG@10 0.8994 on the AVX2 path.
⁶ With the small models only (the large ones skip), NEON dot-product kernels, and the
Vulkan suite on the M5 Pro GPU through MoltenVK. The BGE-M3 corpus gate passed in an
earlier run on an M2 Pro (2026-10, nDCG@10 0.9004).
⁷ The inference suite does not run on the WSL of this laptop (memory); it ran natively on
the same machine, see the Windows ARM64 row.

Counts differ because some tests only exist where a feature does: the `vec0` extension
has no 32-bit or macOS build (its tests skip), Delphi runs an extra branch for its UTF-16
strings in the chunking test, the load governor reads other sensors per OS, every SIMD
kernel of a CPU is checked against Pascal (NEON has more of them than AVX2), and Qwen3
on the GPU skips on a CPU implementation of Vulkan.

## Native inference

The engine replaces `lembed` (llama.cpp inside SQLite) and, later, every other foreign
library. It is written from published specs and MIT-licensed templates (llama2.c, ggml,
calm); Apache-2.0 sources (transformers, tokenizers) are only read, never copied. It
targets mORMot2's compiler range — Delphi 7 as a correctness tier without a speed goal;
the tested configurations are listed under [Where it runs](#where-it-runs).

```pascal
program embed;

{$I mormot.defines.inc}

uses
  {$I mormot.uses.inc}
  mormot.ai.llm.types, mormot.ai.embeddings, mormot.ai.embed.native;

var
  emb: IEmbedder;
  v: TLlmEmbedding;
begin
  // one shared embedder per logical model name: the first call decides the
  // model path and the thread count
  emb := SharedNativeEmbedder('vendor/models/bge-m3-q8_0.gguf', 'bge-m3');
  v := emb.Embed('Abdichtung eines Flachdachs');
  // v: 1024 floats, L2-normalised - ready for TNativeVectorStore
end.
```

A chat model is as short - Qwen3, Qwen3-MoE, Qwen2.5 or gpt-oss from a Hugging Face folder or one
GGUF file, behind the same `ILlmClient` as the HTTP providers:

```pascal
program chat;

{$I mormot.defines.inc}

uses
  {$I mormot.uses.inc}
  mormot.core.os, mormot.ai.llm.types, mormot.ai.llm, mormot.ai.llm.native;

var
  llm: ILlmClient;
  msgs: TLlmMessageDynArray;
begin
  // a Hugging Face folder (quantized to Q8_0 at load), or one GGUF file with
  // TNativeLlmClient.CreateFromGguf; the family comes from the files
  llm := TNativeLlmClient.Create('vendor/models/qwen3-0.6b');
  SetLength(msgs, 1);
  msgs[0] := LlmMessage(lrUser, 'Why is the sky blue?');
  ConsoleWrite(llm.ChatComplete(LlmChatRequest('', msgs)).Content);
end.
```

Streamed, and on Vulkan or CUDA: [`demos/llm/llm-quickstart.lpr`](demos/llm/llm-quickstart.lpr)
(`llm-quickstart <folder | file.gguf> [question] [cpu | vulkan | cuda]`).

**How it is checked.** Every layer is compared against a fixed Python reference
(`tools/infer-ref/`, data under `tests/data/infer-ref/`); token ids match SentencePiece
on all 1351 cases, special-token literals included (they are text here); on a German retrieval
corpus the Q8_0 embeddings reach nDCG@10 **0.9004** on the NEON path (2026-10-14) and
**0.9018** on the AVX2 path (2027-01-02; the FP32 vectors of `transformers` 0.8939, gate
0.8863), with a cosine of at least 0.9985 against those FP32 vectors. The backend has two arithmetic contracts: `Exact = true` is bit-identical to the
scalar double reference on all cores; the default computes in float lanes like ggml and
is tested against the reference with stated tolerances.

### Measured throughput

BGE-M3 (`bge-m3-q8_0.gguf`, the file lembed uses) on the embed-de corpus: 320 texts,
16268 tokens, mean 51 tokens per text, one text at a time. `demos/infer/embed-bench`
runs the native engine and lembed (`embed-bench [gguf] all [threads|lembed]`),
`tools/infer-ref/bench_embed.py` the other engines over the same texts; runs
alternate between the engines so that heat and background load hit all alike.

**x86_64, AVX2** — Intel Core i9-14900K (8 P-cores with HT + 16 E-cores, 32 threads),
Windows 11, FPC 3.2.4 win64, 2027-01-02, medians of three rounds (lembed: two runs, in
turn with the native engine):

| Engine | Weights | Threads | tokens/s | native / engine | lowest cosine to FP32 | nDCG@10 |
|---|---|---|---|---|---|---|
| **native** | Q8_0 GGUF | 22 (default) | **1107** | | 0.9985 | 0.9018 |
| llama.cpp b13895, `llama-server` | the same file | default | 1185 | 0.93x | 0.9988 | 0.9010 |
| lembed | the same file | default | 521 / 502 | 2.1x / 2.2x | 0.9988 | 0.8991 |
| ONNX Runtime 1.32.0 | FP32 | default | 1334 | 0.83x | 1.0000 | 0.8939 |
| ONNX Runtime 1.32.0 | INT8 (`Xenova/bge-m3`) | default | 2895 | 0.38x | 0.9678 | 0.8911 |
| OpenVINO 2026.5.1 | FP32 | 8 | 1146 | 0.97x | 1.0000 | 0.8939 |
| OpenVINO 2026.5.1 | the same INT8 file | 8 | 828 | 1.34x | 0.9666 | 0.8916 |

The native engine is a little behind llama.cpp and well behind ONNX Runtime with INT8 weights,
whose vectors are further from the FP32 ones while the ranking on this corpus hardly changes.
Peak working set: native 379 MB, lembed 514 MB. Details, one thread and the calls:
[docs/native-inference.md](docs/native-inference.md).

Started over SSH (2026-10-14), both engines ran at well under half their speed on this machine
(native 417 tokens/s, lembed 187): Windows power throttling slowed the windowless process down.
Switching off execution-speed throttling for the process
(`SetProcessInformation(ProcessPowerThrottling)`) restored the numbers above;
`embed-bench` does so unless `LAI_THROTTLE` is set. A Windows service doing bulk
embedding may want the same.

**x86_64 Linux, AVX2** — the same i9-14900K, Ubuntu 24.04 under WSL2, FPC 3.2.2,
2026-10-14:

| | lembed | native | native / lembed |
|---|---|---|---|
| default threads, run 1 / 2 | 544 / 545 tokens/s | 861 / 860 tokens/s (22 threads) | 1.58x / 1.58x |
| native with 8 / 16 / 24 / 32 threads | | 640 / 755 / 877 / 709 tokens/s | |
| peak RSS | 755 MB | 439 MB | 0.58x |

**aarch64, NEON dot product** — Snapdragon X (12 cores), WSL2, FPC 3.2.4, model on the
Linux file system, 2026-10-14:

| | lembed | native | native / lembed |
|---|---|---|---|
| 4 cores (taskset, 4 threads each), run 1 / 2 | 359 / 297 tokens/s | 361 / 341 tokens/s | 1.00x / 1.15x |
| whole machine, default threads, run 1 / 2 | 336 / 316 tokens/s | 385 / 315 tokens/s (8 threads) | 1.15x / 0.99x |
| peak RSS | 758 MB | 617 MB | 0.81x |

Peak RSS includes the pages of the mapped model file and moves with the page cache
(480 to 617 MB for native over several runs). The laptop throttles under sustained load;
the spread between runs is that, not noise in the engines. The default thread count is
two thirds of the logical cores.

**Qwen3-0.6B decoder** — Snapdragon X, WSL2, FPC 3.2.4, 8 threads, a 200-token prompt
then 32 new tokens (`demos/infer/llm-bench`), 2026-10-15:

| | prefill | decode | peak RSS |
|---|---|---|---|
| FP32, before phase 3 | 2.7 tokens/s | 1.6 tokens/s | 3.8 GB |
| FP32 | 203 tokens/s | 33 tokens/s | 3.8 GB |
| Q8_0 | 498 tokens/s | 64 tokens/s | 2.1 GB |
| FP32, 1000-token prompt | 138 tokens/s | 24 tokens/s | 4.1 GB |
| Q8_0, 1000-token prompt | 240 tokens/s | 40 tokens/s | 2.4 GB |
| Q8_0 GGUF file | 545 tokens/s | 65 tokens/s | 0.7 GB |
| Q4_K_M GGUF file | 290 tokens/s | 73 tokens/s | 0.5 GB |

The same on an Apple M2 Pro (macOS, FPC 3.2.4, 7 threads; two runs, which differ by
up to 12 %):

| | prefill | decode | peak RSS |
|---|---|---|---|
| FP32 | 162-181 tokens/s | 42 tokens/s | 3.8 GB |
| Q8_0 | 515-562 tokens/s | 70-75 tokens/s | 2.1 GB |
| FP32, 1000-token prompt | 147-160 tokens/s | 31-32 tokens/s | 4.1 GB |
| Q8_0, 1000-token prompt | 371-408 tokens/s | 44-47 tokens/s | 2.4 GB |

And on an Intel i9-14900K (Windows 11, FPC 3.2.4, 22 threads, AVX2 and AVX-VNNI), speeds as
medians of three runs, 2027-01-02:

| | prefill | decode | peak RSS |
|---|---|---|---|
| Q8_0 (from safetensors) | 832 tokens/s | 80 tokens/s | 2.1 GB |
| Q8_0 GGUF file | 839 tokens/s | 81 tokens/s | 0.7 GB |
| Q4_K_M GGUF file | 1514 tokens/s | 115 tokens/s | 0.5 GB |
| Q8_0 GGUF, 1000-token prompt | 856 tokens/s | 61 tokens/s | 1.0 GB |
| Q4_K_M GGUF, 1000-token prompt | 1465 tokens/s | 81 tokens/s | 0.8 GB |

The Q4_K_M row of the Snapdragon X is older than the Q4_K kernels of 2027-01-02: with a 512-token
prompt (Windows, half-float KV cache) they raised its prefill from 343 to 890 tokens/s
(`docs/native-inference.md`, also for the comparison with llama.cpp).

**Qwen3-30B-A3B** (mixture of experts, 128 experts with 8 active per token,
`Qwen3-30B-A3B-Q4_K_M.gguf`, 18.6 GB) on the same machine, a 200-token prompt,
2026-10-17 to 19, the CPU 2027-01-02:

| | prefill | decode |
|---|---|---|
| CPU (22 threads) | 168 tokens/s | 26 tokens/s |
| RTX 5090, CUDA | 383 tokens/s | 97 tokens/s |
| RTX 5090, Vulkan | 489 tokens/s (642 at 2000 tokens) | 90 tokens/s |

A decode step chooses the experts on the device (a route kernel, the k chosen experts in
one matrix product per projection): one CUDA graph or one Vulkan batch per token. With the
choice on the host, as before 2026-10-19, the same build decodes 39 (CUDA) and 43 (Vulkan)
tokens/s. A prefill still chooses on the host.

**gpt-oss-20b** (mixture of experts, 32 experts with 4 active per token, MXFP4 experts,
`ggml-org/gpt-oss-20b-GGUF` with Q8_0 matrices, 12 GB) on the same machine, a 200-token
prompt, 2026-10-20, the CPU 2027-01-02:

| | prefill | decode |
|---|---|---|
| CPU (22 threads) | 138 tokens/s | 21 tokens/s |
| RTX 5090, CUDA | 861 tokens/s (1156 at 2000 tokens) | 124 tokens/s |
| RTX 5090, Vulkan | 1120 tokens/s (1413 at 2000 tokens) | 127 tokens/s |

On the GPU the MXFP4 experts are read as they are stored (17 bytes per 32 weights); with the
experts chosen on the host the same build decodes 72 (CUDA) and 83 (Vulkan) tokens/s.

FP32 keeps greedy output token-identical to `transformers`; Q8_0 passes its own gate but
can flip a close decision - with it, Qwen3-0.6B answers the weather question of the
reference prompt itself instead of calling the tool. `TNativeLlmClient` still loads a folder
as Q8_0 by default (a quarter of the memory, about twice the decoding speed); pass
`idtF32` for tests and comparisons. `MaxContext` caps a conversation (and with it the KV
cache, which grows by doubling as the conversation does).

Plan, phases, gates and the full record: [docs/native-inference.md](docs/native-inference.md).

## A server in thirty lines

A tool is a class over a typed record. The input schema is generated from the record's
RTTI — there is no hand-written JSON Schema, so it cannot drift from the code:

```pascal
uses
  mormot.core.base, mormot.core.rtti, mormot.core.variants,
  mormot.ai.mcp, mormot.ai.mcp.stdio;

type
  TAddParams = record
    a: integer;
    b: integer;
  end;

  TAddTool = class(TMcpToolBase<TAddParams>)
  protected
    function ExecuteTyped(const aParams: TAddParams;
      const aAuthCtx: TMcpAuthContext): variant; override;
  end;

function TAddTool.ExecuteTyped(const aParams: TAddParams;
  const aAuthCtx: TMcpAuthContext): variant;
begin
  result := _ObjFast(['sum', aParams.a + aParams.b]);
end;

var
  server: TMcpServer;
  transport: TMcpStdioTransport;
  tool: IMcpTool;
begin
  // FPC 3.2 and Delphi 7 have no RTTI for plain records — declare the fields once.
  if not RecordHasFields(TypeInfo(TAddParams)) then
    Rtti.RegisterFromText(TypeInfo(TAddParams), 'a,b:integer');

  server := TMcpServer.Create('DemoServer', '1.0');
  try
    tool := TAddTool.Create('add', 'Add two numbers');
    server.RegisterTool(tool);
    server.Start;

    transport := TMcpStdioTransport.Create(server);
    try
      transport.Start;
      while transport.IsActive do
        Sleep(100);
    finally
      transport.Free;
    end;
  finally
    server.Free;
  end;
end.
```

Without generics (Delphi 7, or by choice) a tool derives from `TMcpRecordTool`, names its
record once and casts it back — `TMcpToolBase<T>` does exactly this for you. On Delphi 7 a
record only has `TypeInfo` if it holds a managed field (a string, say), so this one does:

```pascal
type
  TGreetParams = record
    name: RawUtf8;
    times: integer;
  end;

  TGreetTool = class(TMcpRecordTool)
  protected
    function ExecuteRecord(const aParams;
      const aAuthCtx: TMcpAuthContext): variant; override;
  public
    constructor Create(const aName, aDescription: RawUtf8);
  end;

constructor TGreetTool.Create(const aName, aDescription: RawUtf8);
begin
  inherited CreateTyped(TypeInfo(TGreetParams), aName, aDescription);
end;

function TGreetTool.ExecuteRecord(const aParams;
  const aAuthCtx: TMcpAuthContext): variant;
var
  p: ^TGreetParams;
begin
  p := @aParams; // the parsed record, of the type given to CreateTyped
  result := _ObjFast(['greeting', 'Hello ' + p^.name, 'times', p^.times]);
end;

// once, before the first tool is created - FPC 3.2 and Delphi 7 have no field RTTI:
//   if not RecordHasFields(TypeInfo(TGreetParams)) then
//     Rtti.RegisterFromText(TypeInfo(TGreetParams), 'name:RawUtf8 times:integer');
```

That `Rtti.RegisterFromText` line is the one thing that catches everyone: under FPC a plain
record carries no field RTTI, so the schema generator has nothing to read and the tool
shows up with an empty input schema. Register the record once at startup and it works.

Swap `TMcpStdioTransport` for the HTTP or Streamable transport and nothing else changes —
the server and its tools do not know which transport they are behind. Full examples in
[`demos/`](demos/).

## MCP — revision 2026-07-28, and only that one

The 2026-07-28 revision is the largest change since MCP launched, and it is **stateless**:
`initialize`, protocol sessions (`Mcp-Session-Id`), request batching, SSE resumability and
the legacy HTTP+SSE transport are **gone**. Every request carries its own protocol version
and client capabilities in `params._meta`; `server/discover` replaces the handshake.

We deleted the removed machinery rather than keeping it behind a negotiation layer. There
is **no multi-version support** — a greenfield project has nothing to be compatible with,
and a second code path is a second thing to get wrong.

**One temporary exception, marked for removal: the stdio legacy bridge**
(`mormot.ai.mcp.legacy`, code marker `LEGACY-ERA`). Clients still open stdio servers with
the old `initialize` handshake — Claude Code does so by default, and its `server/discover`
probe gives up after 3 s, which a slowly starting process misses. On stdio only, the bridge
answers `initialize` (2025-11-25 lifecycle), `notifications/initialized` and `ping`, then
passes requests without `_meta` to the unchanged 2026-07-28 core with the metadata filled
in. The spec allows a server to serve both eras. Requests that carry `_meta` stay purely
modern; `TMcpStdioTransport.AcceptLegacyInitialize := false` switches the bridge off. It
goes away once clients probe by default and survive a slow start — see
[CONCEPT.md §6](CONCEPT.md).

What that buys, beyond simplicity: session expiry, the use-after-free surface around the
streamable transport and the legacy SSE session map all stopped being problems, because
the state they guarded no longer exists.

Implemented, each built against the spec text: `server/discover`, `_meta` transport of the
protocol version, tools/resources/prompts, resource templates and completion, pagination
with a deterministic `tools/list` order, subscriptions, MRTR, cacheable results
(`ttlMs`/`cacheScope`), progress notifications with server-enforced monotonicity,
extensions, OTel `_meta` keys, `x-mcp-header`, JSON Schema 2020-12 in `inputSchema`.

**Deliberately not implemented:** `notifications/message` (logging) is deprecated in
2026-07-28 — "new implementations SHOULD NOT adopt it".

Transports: stdio, HTTP, Streamable HTTP, in-process. Tools register via
`TMcpServer.RegisterTool(IMcpTool)`; the input schema is generated **from RTTI** out of a
typed record (`TMcpToolBase<T: record>`), so there is no hand-written JSON Schema to drift.
It lists the items of an array and the fields of a nested record too, and describes
`TDateTime` as ISO 8601 text. The arguments of a call are checked against it on every level;
`MarkOptional(['note', 'lines.comment'])` names the fields a caller may leave out.

**Local by default.** The two HTTP transports listen on `127.0.0.1` and refuse a request
with an `Origin` header, i.e. from a web page, with 403. Set `BindAddress := '0.0.0.0'` for
the other interfaces (with a token verifier, see below) and list the web origins you serve
in `CorsOrigins`, e.g. `'https://app.example.com,http://localhost:5173'`; `'*'` allows every
page. Programs send no `Origin` and are not concerned.

**Authorization is opt-in, and closed once it is on.** The core is an OAuth 2.1 resource
server (RFC 9728 metadata, token validation before dispatch, audience binding, 401/403
challenges); the seam is `IMcpTokenVerifier`. Authorization is `OPTIONAL` in the
specification and the core follows that: **with no verifier set the server is open**, so any
HTTP deployment has to set one (stdio SHOULD NOT use it — credentials come from the
environment there). What the core does guarantee is that authorization can never be half on:
`Start` refuses a verifier without an `AuthResource` or without `AuthorizationServers`, and a
request a configured verifier does not accept is refused before dispatch, with a zeroed
context (`IsAuthenticated=false`, no scopes) so a tool that gates on identity fails closed.
Found a path around a configured verifier? [SECURITY.md](SECURITY.md).

### The spec is vendored

A verbatim copy of the specification lives under
[`docs/specs/mcp-2026-07-28/`](docs/specs/mcp-2026-07-28/) — 31 files including the full
schema reference. It is there so reviews and audits can **cite the normative text instead
of recalling it**. In protocol work the most common defect is not in the code, it is the
reviewer inventing a requirement, or remembering an older revision — and both sound
plausible. See the [README](docs/specs/mcp-2026-07-28/README.md) there for provenance,
license and how to update.

## LLM client and provider drivers

A clean-room client over provider-neutral records (`mormot.ai.llm.types`). The **OpenAI
Chat Completions wire is the lingua franca**: one `TLlmClient` covers OpenAI, LiteLLM and
Ollama-compatible endpoints. A provider whose wire genuinely differs gets a **native
driver** behind the same `ILlmClient` seam:

- **Anthropic** (`mormot.ai.llm.anthropic`, `TAnthropicClient`): the native Messages API —
  top-level `system`, mandatory `max_tokens`, `input_schema`/`tool_use`/`tool_result`,
  `x-api-key` + `anthropic-version` (`TLlmProviderConfig.ApiVersion`, by default
  `2023-06-01`), event-typed SSE. A response keeps its `content` array as written in
  `ProviderRaw` (a stream puts it together from its blocks); an assistant message carrying it
  sends it back byte for byte, with thinking and its signature and any server tool blocks
  (the same content with its signature was accepted back: `msg-thinking-tool-followup` in
  `tests/data/llm`, sent re-serialized by its recorder). The thinking text
  goes to `Reasoning`, the stop word to `StopReason`, `container.id` to `ContainerId`, which
  `TLlmChatRequest.ContainerId` sends back (the agent does so from round to round); the
  input of a server tool streams like a tool call but is not reported as one;
  `pause_turn` is `lfrPauseTurn`, and `TLlmAgent` sends a paused turn back and asks again.
  The agent loop, RAG and structured output stay provider-agnostic; only the `ILlmClient`
  instance changes.
- **OpenAI Responses** (`mormot.ai.llm.responses`, `TResponsesClient`,
  `OpenAIResponsesConfig`): `POST /responses`; `ChatComplete` and `ChatStream` are always
  stateless (`store: false`, and `include: ["reasoning.encrypted_content"]`). A response keeps its `output` array as
  written in `ProviderRaw`; an assistant message carrying it sends the items back byte for
  byte, reasoning items with their `encrypted_content` included (a second turn built that
  way was accepted: `responses-tool-2` in `tests/data/llm`, its request beside it). A
  history without such items goes out as plain messages, `function_call` and
  `function_call_output` items (`responses-history`). `MaxTokens` is `max_output_tokens`, a
  `json_schema` `ResponseFormat` becomes `text.format`, the summary of the reasoning goes to
  `Reasoning`, `status: incomplete` by `max_output_tokens` is `lfrLength`. A stream reports
  text, reasoning and the arguments of each function call as deltas and ends with the
  response of its terminal event (`response.completed` or `response.incomplete`). For
  anything the neutral records do not carry, `CreateRaw` and `StreamRaw` send a body as
  written and return the answer, or each event, as received - `store` included: the caller
  sets it there.

**Behind an endpoint in front of a provider** (a gateway that holds the provider keys and
takes its own): `TLlmChatRequest.IdempotencyKey` is sent as the `Idempotency-Key` header
by all three wire clients (1 to 200 characters of `A-Z a-z 0-9 . _ : -`, anything else
fails before the call is sent); `TLlmProviderConfig.AutoIdempotencyKey` makes a new random
key for every call that has none - off by default, so nothing changes towards a provider.
A call is sent once, so a key per call never joins two different calls; a caller that
repeats a call itself and wants both attempts to count as one sets the key. With
`AuthScheme = lasBearer`, `TAnthropicClient` sends its key as `Authorization: Bearer` and
no `x-api-key`. `temperature` goes out as the request or `Extra` sets it, whatever
`ApiVersion` is: under `2026-10-21` the provider answers 400 (recording
`msg-temperature-v2026`), so a caller of that version leaves it unset.
`TLlmProviderConfig.MaxTokensField` names the member `MaxTokens` goes out as on the Chat
Completions wire: `max_tokens` unless set, `max_completion_tokens` from `OpenAIConfig`
(`chat-reasoning-max-tokens` shows a reasoning model refusing `max_tokens`;
`chat-max-completion-classic` and `chat-max-completion-4o-mini` show `gpt-4.1-mini` and
`gpt-4o-mini` taking the new name; for further models it rests on the provider's
documentation) and from
`LlmConfigFromEnv` when `LLM_BASE_URL` is not set; `LLM_MAX_TOKENS_FIELD` overrides it, and
`MaxTokensField := ''` gives `max_tokens` back.
`TLlmProviderConfig.MaxRequestBytes` refuses a larger request body before connecting: an
endpoint that rejects a body without reading it closes the connection, and the client
may then see the broken connection instead of the status. An automatic key does not
protect a repetition by the caller: after an error with `PossiblySent`, a second call
has a new key.

- **Native** (`mormot.ai.llm.native`, `TNativeLlmClient`): a model from a folder
  (safetensors) or one GGUF file on this machine, run by the native engine - Qwen3,
  Qwen3-MoE, Qwen2.5, gpt-oss, Gemma 4 (E2B and E4B too), Qwen3.5 or Qwen3.8, on the CPU and
  on CUDA or Vulkan, chosen by `model_type` or the GGUF architecture
  (`RegisterDecoderModel`, `RegisterNativeFamily`). The prompt is the family's chat
  template; the answer is parsed token by token - a leading `<think>` block (gpt-oss: the
  analysis channel) becomes `TLlmChatResponse.Reasoning`, also as `reasoning_content` in
  `Raw` (as vLLM returns it), each `<tool_call>` a `TLlmToolCall`. The agent loop hands the
  reasoning of a turn with tool calls back (`TLlmMessage.Reasoning`), and the template puts
  it where the model expects it (gpt-oss: the analysis before the calls, Qwen3: the
  `<think>` block after the last user query); the OpenAI wire reads `reasoning_content` or
  `reasoning` and sends it back in `TLlmProviderConfig.ReasoningField` - `reasoning_content`
  by default (DeepSeek requires it in requests with tools), `reasoning` for Ollama; the
  Anthropic wire reads it from its thinking blocks and sends the turn back as
  `ProviderRaw` instead. `ChatComplete` and
  `ChatStream` share one decoding path. Thinking is switched per request through
  `Extra.chat_template_kwargs.enable_thinking`, as with vLLM. Sampling follows the model's
  `generation_config.json` (as vLLM does) unless a request sets `Temperature` (0 = greedy)
  or `Extra` `top_p`, `top_k`, `min_p`, `seed`; a seed gives the same random stream on
  every compiler and CPU. `ResponseFormat` binds the answer to JSON: `json_object` or a
  `json_schema` (a subset: `type`, `properties`,
  `required`, `additionalProperties`, `items`, scalar `enum` and `const`, `anyOf`, local
  `$ref`; any other keyword - `pattern`, `format`, `minLength`, `minimum`, `oneOf` and the
  like - is refused before the first token, never ignored). Every decoding step masks the
  logits to the tokens that keep the content a prefix of a value of the schema, so an answer
  that stops is such a value and a cut one a prefix of one, greedy or sampled, with or
  without thinking (Qwen3 family, gpt-oss, Gemma 4; not together with tools).
  `demos/infer/json-bench` measures the cost. Images are refused rather than ignored.
  On a GPU: `client.Device := TQwen3Vulkan.Create(client.Model, gpu)` (Vulkan, with a
  `TInferVulkanBackend` as the client's backend) or `TQwen3Cuda` - the same answers, the KV
  cache on the card (half floats by default: 16-32 % faster decoding at 16000 tokens of
  context on an RTX 5090; set `KvF16` false where floats are fed back step by step, as in a
  speech model's talker, since the rounding then adds up). On NVIDIA a decoded token's
  attention runs one warp per key range for models with up to 2 query heads per KV head
  (`UseDecodeAttention`): Qwen3-0.6B decodes at 32000 tokens of context 27 % faster with CUDA
  and 19 % with Vulkan. On the CPU,
  `client.Model.KvF16 := true` keeps the cache of a new context in half floats too (off by
  default, not with `Exact`: 40-66 % faster decoding at 8000-32000 tokens of context on an
  i9-14900K and half the memory; the attention computes on the singles the halves stand for,
  with the same bits on every path).

**Vision:** `TLlmMessage.Images` carries attachments (`LlmImageMessage`/`LlmImageBase64`/
`LlmImageUrl`); both wires serialise them (OpenAI `image_url` including base64 `data:` URIs,
Anthropic an `image` block with a typed `source`; an empty `MediaType` falls back to
`image/png`).

**Time limits and cancellation:** `TLlmProviderConfig` has a limit per phase -
`ConnectTimeoutMs` (30 s by default), `FirstByteTimeoutMs` (120 s for `ChatStream`, 600 s
for `ChatComplete` and `Embeddings`), `IdleTimeoutMs` between two parts of a stream
(120 s; in `msg-stream-omitted`, 54 s of thinking with display `omitted`, the stream
carried only `ping` events, at most 30 s apart, which keep the limit from passing) - and
`TotalTimeoutMs` for the whole request (off by default). A set `TimeoutMs`
stands for the first three. One watchdog thread, shared by all requests, enforces
`TotalTimeoutMs` and the connect limit during the TLS handshake, which does not keep to
the socket's timeout. A request is stopped through `TLlmChatRequest.Cancel`
(`NewLlmCancel`), from any thread or from inside the stream callback: a TLS handshake or a
blocking read is woken at once and no further event is delivered; during the TCP connect
itself a cancel takes effect when the connect ends, at the latest after its limit.
Known exception: when a direct TCP connect is cancelled, succeeds all the same and the TLS
handshake after it stalls, that handshake is not woken.
Every failure raises `ELlmClient` with a `Kind` (`lekConnect`, `lekTimeoutFirstByte`,
`lekTimeoutIdle`, `lekTimeoutTotal`, `lekCancelled`, `lekTransport`, `lekHttpStatus` with
`HttpStatus` and the start of the `Body`, `lekProvider`, `lekProtocol`) and
`PossiblySent` - false only when the request certainly did not reach the provider, so it
cannot have been billed. An answer sent with a Content-Length reaches the client only in
complete blocks: until the first block is complete the first-byte limit applies to each
wait, and `TotalTimeoutMs` bounds the whole answer. The
native client checks the token and `TotalTimeoutMs` before each new token; computing the
prompt is not interrupted. `Embeddings` takes no token. Tests: `tests/test.llm.call.pas`,
built on the oracles of `tests/test.llm.transport.pas`.

**HTTP proxy:** `TLlmProviderConfig.Proxy` names one proxy for the three wire clients,
`Embeddings` and `LlmGet`: `http://proxy.example:8080`, or with a Basic login
`http://user:password@proxy.example:8080` (percent-encode any of `@ : / ? # %` in either
part). Empty, the default, is a direct connection: no system or environment setting is
looked at, so a caller that wants the proxy of the system finds it out and sets the field.
An `https` endpoint is reached through a `CONNECT` tunnel - TLS runs to the provider and
checks its certificate; a plain `http` request goes to the proxy, which reads all of it, key
included. **The proxy login is never encrypted on its way to the proxy** (Basic over plain
`http`), also for an `https` endpoint: whoever can read the network between the program and
the proxy can read it. `ConnectTimeoutMs`, `TotalTimeoutMs` and a cancel cover the
proxy handshake too. A proxy that cannot be reached, asks for another login or refuses the
tunnel is `lekConnect` with `PossiblySent = false`; the message names host and port of the
proxy, never the login, and not the status either: mORMot does not report it, so 407 and 502
read the same (towards a plain `http` endpoint a 407 is `lekHttpStatus`). A list of proxies,
a path or another scheme, an `https://` proxy included, is refused before connecting and not
quoted in the message. Basic is the only login.
Tests, with the oracles on mORMot's tunnel first: `tests/test.llm.proxy.pas`. That the name
in the certificate is checked through the tunnel is tested with OpenSSL only; on Windows
(SChannel, Win32) a manual run on 2026-12-27 showed it, with `tests/manual.llm.proxy.lpr`: a
local proxy leads every host to `github.com:443`; `https://github.com/` answered, the same
server as `https://wrong-name.example/` was refused at the TLS handshake (0x80090322). That
program goes to the internet and is part of no suite; its head says how to build it.

**A GET beside the calls:** `LlmGet(config, '/balance')` asks an endpoint for a small JSON
answer on the way the calls take - bearer (`lasBearer`), proxy, time limits, cancel,
`MaxResponseBytes`, `ELlmClient` with `HttpStatus` and `Body` - and returns the body. It
never sends an `Idempotency-Key`; the first byte is waited for up to 120 s unless
`FirstByteTimeoutMs` or `TimeoutMs` says otherwise.

**Usage per part:** `TLlmChatResponse.UsageDetail` and `TLlmStreamDelta.UsageDetail`
split the usage of a call into disjoint parts (`mormot.ai.llm.usage`): input not read from
or written to a cache, cache reads, cache writes (Anthropic also by lifetime, 5 minutes or
1 hour), output, reasoning, and the web search and web fetch requests of server tools. The
set `Known` tells a reported 0 from a part the provider did not report; the tier, region and
speed, the usage object as written (`Raw`; on the Anthropic stream the two usage events merged) and every non-zero count that maps to no part
(`Unrated`) come along. `LlmUsageFromResponse` reads it from a whole OpenAI Chat, OpenAI
Responses or Anthropic Messages response - also without the client, for a proxy that
prices calls. Each split rests on a recorded response (`tests/data/llm`): OpenAI counts
the cached tokens inside the prompt tokens and the reasoning inside the completion,
Anthropic leaves the cache out of `input_tokens` and counts the thinking inside
`output_tokens`. The cache writes of the Responses API go to `Unrated`: no recording shows
whether they are part of `input_tokens`. Numbers that contradict each other (a part larger
than its whole) give `false` and only `Raw`, never an exception. Tests:
`tests/test.llm.usage.pas`.

**Structured output** and **embeddings** run through the same seam; RAG combines
`IEmbedder` with `IVectorStore` (native store or sqlite-vec today, pgvector only when a
deployment needs it).

### Tests

The Anthropic driver test (`tests/test.llm.anthropic.pas`) is **hermetic** — no network, no
API key. It checks request construction (system hoisting, `input_schema`, tool round-trip),
response parsing (text/tool/usage, stop-reason mapping) and SSE decoding against canned
payloads, and runs as part of the suite.

The server side of a stream is covered too: `tests/test.net.asyncstream.pas` checks mORMot's
chunked async responses (`THttpAsyncServer.AsyncResponseStart/Chunk/End/Pending`), which a
gateway needs to relay an LLM stream as SSE. It is also part of the LLM suite and covers
incremental delivery, a stream that holds no worker thread, backpressure, client disconnect,
abort, a client that closes while the stream is silent (seen without writing) and HTTP/1.0.
This test needs mORMot2 81b1ef8f0 or later: before #870 `AsyncResponseEnd` could block up to
5 seconds on Linux while the client had unread data, and before #871 a start attempted inside
`Request()` could be answered with `acrClosed` instead of `acrBackpressure`.

**Native libraries are handled defensively.** `sqlite-vec` and `lembed` are external
`.so`/`.dll` files; the suite must catch the dynamic load and **skip cleanly** when they are
missing, never crash (see the env-gated `VectorStoreKeyedOps` test). That constraint goes
away once the **native engine** ([docs/native-inference.md](docs/native-inference.md))
and the native vector store replace the foreign libraries.

### Running the demos live

Provider configuration comes from the environment (`demos/.env`, copied from
[`demos/.env.sample`](demos/.env.sample)) — **API keys only from the environment**, never
committed, never logged:

```bash
bash scripts/build-demo.sh llm/llm-anthropic.lpr
set -a; . demos/.env; set +a      # ANTHROPIC_API_KEY[/_MODEL]
bin/fpc/demos/llm-anthropic
```

`llm-anthropic` is a line-for-line rebuild of the OpenAI tool-loop demo (`llm-agent`): the
same `TLlmAgent` and toolbox, only `TAnthropicClient` instead of `TLlmClient` — which is
what makes the lingua-franca seam a claim you can check rather than one you have to believe.

## Build & test

```bash
# from this repo, on Linux/WSL:
bash scripts/run-fpc-tests.sh        # MCP suite
bash scripts/run-fpc-llm-tests.sh    # LLM suite
bash scripts/run-fpc-infer-tests.sh  # native inference suite (reference data, no model needed)
LAI_INFER_GATE=1 bash scripts/run-fpc-infer-tests.sh  # + BGE-M3 Q8 corpus gate (nDCG@10; 15 s on an i9-14900K)
bash scripts/build-demo.sh           # all demos (or pass one, e.g. llm/llm-agent.lpr)
# VERBOSE=1 for the full compiler/test log; logs land in bin/fpc/
```

```powershell
# Delphi 13, on Windows:
.\scripts\run-delphi-tests.ps1               # MCP, LLM and inference suites (-Suite mcp|llm|infer, -ShowAll)
.\scripts\build-delphi-demos.ps1             # all demos (or -Demo infer\llm-bench.lpr)
.\scripts\build-delphi-demos.ps1 -Delphi7 -FastMM4 <dir>   # the same with Delphi 7
# logs and binaries land in bin\delphi\
.\scripts\run-delphi-tests.ps1 -Suite infer -Tests TTestInferFast   # some classes only, also with Delphi 7
# FPC, on Windows (x64): one suite, some classes of it, or the whole inference suite in parallel
.\scripts\run-fpc-win64-tests.ps1 -Suite infer -Tests TTestInferFast
.\scripts\run-fpc-win64-tests.ps1 -Suite infer -Lanes
# Delphi 7 (Win32):
.\scripts\run-delphi7-tests.ps1 -FastMM4 <dir>   # same suites; bin\delphi7\
```

**Requirements:** a mORMot2 source tree, plus
- **FPC 3.2.4** (currently the release candidate) for the bash scripts. They pin it
  (`scripts/fpc-env.sh`: a `fpc324` wrapper if one is on the PATH, else `fpc`) and stop on
  any other version, because a machine with several FPCs otherwise builds with whichever one
  the shell finds first. Override deliberately with `FPC=<compiler>`; `FPC_EXPECT=<version>`
  still insists on a version. Unit caches live under `lib/<fpc version>`, so builds with
  different compilers never share `.ppu` files.
- **One run per checkout at a time** (`scripts/build-snapshot.sh`). `run-fpc-tests.sh`,
  `run-fpc-llm-tests.sh`, `run-fpc-infer-tests.sh` and `build-demo.sh` share `bin/fpc`, so
  each takes a `flock` on `~/mormot2-ai-build/<checkout>-<hash>/mormot2-ai.lock`
  for the build and the test run. A second run waits up to `LAI_LOCK_WAIT` seconds
  (default 1800) and names the last registered holder. Where `flock` is missing (macOS)
  runs go on unlocked. `embed-reference.sh` holds the lock only while it builds its demo;
  do not run it alongside the LLM suite, which reads the reference files it writes.
- **WSL on a Windows drive:** if the checkout lives under `/mnt/<drive>`, the scripts mirror
  the Pascal sources with `rsync` to `~/mormot2-ai-build/<checkout>-<hash>/mormot2-ai/src` and
  build there. The programs are copied back to `bin/fpc` and run from there; stack traces
  show the snapshot paths. Measured on 2026-12-20: a warm MCP suite run took 5 s, against
  20 s when building on `/mnt/d`. `LAI_BUILD_DIR` moves `~/mormot2-ai-build`. Without
  `rsync`, or with `LAI_BUILD_IN_PLACE=1`, they
  build in the checkout.
- **Delphi 13** (`dcc64`, compiler 37.0) for `run-delphi-tests.ps1`; override with
  `-Dcc <path>`. On ARM64 Windows the x64 test programs run under emulation.

- **Delphi 7** (`dcc32`) for `run-delphi7-tests.ps1`: `-Delphi7 <install dir>` (or
  `DELPHI7`) and `-FastMM4 <dir with FastMM4.pas>` (or `FASTMM4`) — mORMot2 uses FastMM4
  as memory manager on Delphi 7, and it is a separate library. The `vec0` test is skipped
  there (no 32-bit build of the extension); the script says so.

Which compiler ran which suite on which platform: [Where it runs](#where-it-runs). Lazarus
is optional; `.lpi` files exist for the test projects, the scripts do not need the IDE.

The two native extensions (`sqlite-vec`, `lembed`) are **optional**: the tests that need
them skip without them; everything else, the native vector store and engine included,
runs.

**Locating mORMot2:** the scripts expect a mORMot2 source tree (`src/`, `static/`). With
no configuration they assume the submodule case — `<consumer>/shared/delphi/libs/_git_Synopse2`,
three levels above this repo. For a **standalone clone**, point at it explicitly:

```bash
MORMOT2_ROOT=/path/to/mORMot2 bash scripts/run-fpc-tests.sh
```

## Using it in your own project

There is no package file to install — add this repository's `src` (and `src/infer` for
native inference) plus mORMot2's source directories, and use the units. This is what the build scripts do; the flags below are lifted from
[`scripts/run-fpc-tests.sh`](scripts/run-fpc-tests.sh):

```bash
MORMOT2=/path/to/mORMot2
LAI=/path/to/mormot2-ai

fpc -MDelphi -Sci -Ci -O2 \
  -Fi"$MORMOT2/src;$MORMOT2/src/core;$MORMOT2/src/net" \
  -Fu"$LAI/src;$LAI/src/infer;$MORMOT2/src/app;$MORMOT2/src/core;$MORMOT2/src/crypt;$MORMOT2/src/db;$MORMOT2/src/lib;$MORMOT2/src/net;$MORMOT2/src/orm;$MORMOT2/src/rest;$MORMOT2/src/soa" \
  -Fl"$MORMOT2/static/$(fpc -iTP)-linux" \
  your-program.lpr
```

`-MDelphi` is not optional — the sources use Delphi-mode syntax, as mORMot2 itself does.
Start the program as mORMot2 programs do, with `{$I mormot.defines.inc}` and
`uses {$I mormot.uses.inc} ...`: on POSIX that brings in `cthreads`, which the MCP
transports and the native engine's thread pool need.
`-Fl` points at mORMot2's static libraries (the bundled SQLite among them); drop it only if
you use no unit that needs them.

In Lazarus, add `$(LAI)/src` and `$(LAI)/src/infer` to the project's *Other unit files* and mORMot2 per its own
instructions. Consuming this repository as a **git submodule** is the arrangement the
default paths assume — see "Locating mORMot2" under Build & test.

## Layout

```
mormot2-ai/
  src/
    mormot.ai.mcp[.server|.stdio|.tools|.legacy]  MCP: core, transports, sample tools
    mormot.ai.llm[.types|.openai|.anthropic]      LLM clients (+ .sse, .structured)
    mormot.ai.agent[.mcp]                         agent / tool-calling loop
    mormot.ai.embeddings, .embed.{native,provider,lembed}
    mormot.ai.vectorstore[.native|.sqlitevec]
    mormot.ai.sqlite                              SQLite helpers, extension loader
    mormot.ai.rag[.tool]
    mormot.ai.governor                            load governor for bulk jobs
    mormot.ai.telemetry                           CPU and GPU readings, per-phase recorder
    infer/mormot.ai.infer.*                       the native inference engine:
      tensor, memory, loader.{gguf,safetensors}, tokenizer[.ugm|.bpe], model.xlmr,
      decoder, model.qwen3[.vulkan|.cuda], chat, sampler, pipeline.embed,
      backend[.cpu|.vulkan|.cuda], kernels (NEON, AVX2), threads, vulkan, cuda
  tests/    mcp.tests · llm.tests · infer.tests (mORMot TSynTests), data/ (reference data),
            manual.llm.proxy (by hand, goes to the internet)
  demos/    stdio · http · jsonrpc · streamable · llm/* (llm-quickstart: a local model in
            a few lines) · rag/* · infer/{embed,llm}-bench · telemetry/telemetry-probe
  tools/    infer-ref (Python reference for the engine), vk and cuda (shader and kernel
            sources; the compiled SPIR-V / PTX is in git) - none needed to build
  docs/     native-inference.md · native-embeddings.md · specs/mcp-2026-07-28/
  vendor/   mormot.ext.os (adopted) · models, sqlite-ext (gitignored, not in git)
  scripts/  run-fpc-{tests,llm-tests,infer-tests}.sh · build-demo.sh · fpc-env.sh
            run-fpc-win64-tests.ps1 · run-delphi-tests.ps1 · run-delphi7-tests.ps1
            build-delphi-demos.ps1
            x64-ext-verify.sh
  CONCEPT.md  DESIGN.md  LICENSE  NOTICE  SECURITY.md  UPSTREAM_BASE
```

## Maturity

Not everything here carries the same weight. "Live" means it was run against a real
provider or runtime, not only against tests.

| Area | State | Notes |
|---|---|---|
| MCP core, JSON-RPC, tool/resource registry | **stable** | hardened over five review rounds; a real consumer registers its tools and supplies the token verifier |
| Transports: stdio, HTTP, Streamable HTTP, in-process | **stable** | concurrency covered (parallel clients, keep-alive reuse) |
| MCP authorization (resource server) | **stable** | opt-in per spec (`OPTIONAL`), closed once a verifier is set; the verifier itself is supplied by the consumer |
| LLM client, OpenAI wire | **stable, live** | also covers LiteLLM and Ollama-compatible endpoints |
| Anthropic driver | **stable, live** | streaming, tool loop and structured output verified against a real model |
| Agent / tool-calling loop, structured output, vision | **stable, live** | |
| Embeddings via provider API | **stable** | |
| Native vector store (`mormot.ai.vectorstore.native`) | **stable** | no C extension; persisted model contract, SQL key filters, 1-bit RAM index with exact rescoring — measured at 2M × 1024 ([docs/native-embeddings.md](docs/native-embeddings.md)) |
| RAG (ingestion, retrieval, RAG-as-tool) | **works** | ingestion is strict and atomic; the rollback test still needs the runtime |
| Native embeddings (`mormot.ai.embed.native`) | **stable** | BGE-M3 from GGUF Q8_0; passes its quality gates on aarch64 and x86_64; AVX2 and NEON kernels; 90-minute soak test passed (79,628 texts, every vector bit-identical to the first pass); the recommended provider of the consuming backend |
| Decoder (`mormot.ai.infer.decoder`, `.model.qwen3`, `.tokenizer.bpe`, `.chat`) and its client (`mormot.ai.llm.native`) | **works** | Qwen3, Qwen3-MoE and Qwen2.5, SmolLM3 without a chat template; sliding windows with a cache that keeps twice the window and restore points the prompt cache respects, layers without rotary positions (NoPE), each checked bit for bit against a full cache; tokenizer: 2416 cases identical to Hugging Face, fuzzed against its pre-tokenizer, from `tokenizer.json`, from `vocab.json` + `merges.txt` (Qwen3-TTS ships no `tokenizer.json`) or from GGUF; chat templates identical to `transformers` (26 conversations each for Qwen3 and Qwen2.5, reasoning given back included); greedy output token-identical in FP32 (Qwen3-0.6B 7 prompts, Qwen2.5-0.5B 6, tiny MoE models); behind `ILlmClient` with streaming, tool calls and reasoning, agent loop tested; FP32, Q8_0, Q4_0, Q4_K_M (with Q5_0, as Qwen's own Q4_K_M file of Qwen2.5-0.5B has it); greedy or sampled (temperature, top-k, top-p, min-p, seed); prompt cache for the next turn. Embedding rows instead of ids (`ForwardEmbeds`, bit for bit the logits of the ids, and on request the normed last row - on Vulkan and CUDA too) and stacks of larger checkpoints (`CreateStack`, also without a head: the normed row only; or with several heads, one picked per call, on Vulkan and CUDA in the same pass): the talker and code predictor of Qwen3-TTS against PyTorch (states within 1.8e-4; the predictor step by step on the GPU, without a head and its 15 heads applied by the caller, or with all 15 on the device - every greedy code equal); weights converted at load on all cores (both stacks of Qwen3-TTS in Q8_0 in 0.37 s instead of 6 s on 22 threads, byte for byte the same); a model must be freed before its backend (it forgets its GPU copies, `ForgetWeights`). Sliding windows and NoPE also on Vulkan and CUDA (the device cache keeps every row, so a context goes back to any length). gpt-oss on the CPU: attention sinks, YaRN, biases on the output, router and experts, the clamped SwiGLU, against `transformers` with a tiny model (every state, greedy); gpt-oss-20b from its MXFP4 checkpoint (three files with an index) on the CPU against `transformers` in float32 (logits at cosine 0.99999 for plain text, 0.993 for a chat turn - the error of Q8_0 activations in the experts, as in ggml; greedy identical), decoding at 18 tokens/s on an i9-14900K (22 threads, 200-token prompt, 2027-01-02); also from llama.cpp's GGUF (`ggml-org/gpt-oss-20b-GGUF`: every expert byte for byte as repacked from safetensors, loaded in 5 s); its o200k tokenizer from `tokenizer.json` or GGUF (3095 cases identical to the tokenizers library, piece by piece and id by id; text stays text); its Harmony chat template identical to `transformers` (444 conversations and tool schemas, text and ids, the reasoning before a tool call given back) and its output parser (reasoning, content, tool calls) - gpt-oss-20b behind `ILlmClient` answers with reasoning and calls tools; on Vulkan and CUDA too (logits against `transformers` at cosine 0.9999999 for plain text and 0.9999 for the chat turn - float activations there -, greedy identical). Gemma 4 (26B-A4B, 31B layout) on the CPU from safetensors: heads of two shapes, K = V, the proportional RoPE, the norms around both blocks, GeGLU, a dense block beside the experts, layer scalars and the logit soft cap, against `transformers` with two tiny models (every state, greedy); its tokenizer (SentencePiece-style BPE with byte fallback, 3197 cases identical to the tokenizers library), its chat template (452 conversations and tool schemas text-identical to `transformers`, 391 of them id-identical - the other 61 hold a control token literal in a text, which stays text here; thinking off unless asked) and its output parser (thought channel, tool calls in its own argument dialect) behind `ILlmClient` - the published checkpoints too: gemma-4-26B-A4B-it, gemma-4-31B-it and gemma-4-12B-it (its own layout, `gemma4_unified`) from their safetensors in Q8_0 against `transformers` in float32 (31B logits at cosine 0.9986 or better, 12B 0.9906, 26B-A4B 0.992 - where Q8_0 tips the choice among its 128 experts at a close router, as shown by replaying the reference's choices: 0.9994), 26B-A4B behind `ILlmClient` answers, calls tools and reasons on the CPU; also from llama.cpp's GGUF (`ggml-org/gemma-4-*-it-GGUF`: every Q8_0 matrix and expert byte for byte our Q8_0 at load, the logits within the D6b bounds, its tokenizer from the file - 3197 cases identical, the 12B with its fixed tokenizer - and behind `ILlmClient` from the file alone, the 12B in Q4_0 too) - and on CUDA (heads of 512 values, K = V, the value norm, the second rotary set and the dense block beside the experts as kernels: 12B and 26B-A4B Q8_0 against `transformers` at logits cosine 0.9887 or better, greedy identical where the reference was sure; 26B-A4B at about 40 tokens/s on an RTX 5090, its experts chosen on the device; the 12B behind `ILlmClient` on the device), and on Vulkan the same (26B-A4B at about 35 tokens/s there); the QAT files in Q4_0 run on both GPUs too (backlog B2). Gemma 4 E2B and E4B on the CPU: per-layer inputs (the table of 4.7 GB read row by row from the mapping), layers on the cache of an earlier one, the double-wide MLP, against `transformers` with three tiny models (every state, greedy, the sliding cache bit for bit in chunks) and their GGUF files; their own chat template (no empty thought channel, 38 conversations text-identical) - gemma-4-E2B-it answers behind `ILlmClient` from its folder and its Q4_0 GGUF, on CUDA and Vulkan too (the per-layer table stays on the host, a row per token uploaded); both checked against `transformers` in float32 from their folders and their Q8_0 GGUF files (Q8_0 logits at cosine 0.9994 or better), the Q4_0 files on CUDA and Vulkan against the CPU, and a prompt takes only its output row through the layers that store no cache (prefill of 1000 tokens of E2B at 9,640 tokens/s on an RTX 5090 instead of 4,727). Qwen3.5 on the CPU from safetensors: the Gated DeltaNet (a causal convolution, a delta-rule state per value head carried from token to token, its gated norm) beside full attention with an output gate and a partial RoPE, against `transformers` with two tiny models (every state, one token at a time bit for bit the prefill, greedy) and Qwen3.5-0.8B (logits measured within 4e-5 in float32, tested within 1e-3, greedy identical; Q8_0 at cosine 0.998, greedy identical); such a context keeps restore points of its state before every turn start (the last four), so the prompt cache takes the history of a conversation that goes on - a branch the bits of a fresh pass; the prefill runs on all cores (the delta rule one value head per thread with a NEON or AVX2 kernel, the convolution along the rows: 512 tokens of Qwen3.5-0.8B in 1.1 s instead of 9.4 s on 22 threads); its tokenizer (the Qwen3.5 regex, which joins the combining marks to the letters: 3181 cases identical to the tokenizers library, piece by piece and id by id), its chat template (205 conversations and tool schemas: the 10 `transformers` refuses refused here too, the other 195 text-identical, 185 of them id-identical - the other 10 hold a control token literal in a text, which stays text here; thinking off unless asked) and its output parser (the `<think>` block, tool calls as `<function=...>` blocks with one `<parameter=...>` per argument, their values typed by the tool schemas, modelled on vLLM's parser and stricter where a text is ambiguous) behind `ILlmClient` - Qwen3.5-0.8B answers and calls tools; on CUDA too (logits against `transformers` at cosine 0.99999999999, greedy identical; 512 tokens of prefill in 42 ms, 405 tokens/s decoding on an RTX 5090, its states and restore points on the device) and on Vulkan (318 tokens/s there; on an M2 through MoltenVK too); also from llama.cpp's GGUF (`ggml-org/Qwen3.5-0.8B-GGUF`: Q8_0 within the error of Q8_0 at load, greedy identical; its tokenizer with the 3181 cases; behind `ILlmClient` from the file alone; the value heads in the converter's tiled order computed as they stand, on CPU, CUDA and Vulkan). Qwen3.8-27B (64 layers, 16 key heads read by 48 value heads) from `ggml-org/Qwen3.8-27B-GGUF` on the CPU, CUDA and Vulkan against `transformers` in float32: Q8_0 logits at cosine 0.9987 or better, Q4_K_M at 0.967 for a chat turn (the error of its Q4_K weights, the same on all three paths); on an RTX 5090 60.6 (CUDA) and 59.3 (Vulkan) tokens/s decoding in Q4_K_M; its own chat template (thinking on by default, the reasoning effort as an instruction, the reasoning of earlier turns kept: 257 conversations and tool schemas, the 12 `transformers` refuses refused here too, the other 245 text-identical) and its output parser as the model's own `response_template` reads an answer (31 answers parsed as `transformers` parses them), picked by the template the file carries - behind `ILlmClient` on CUDA and Vulkan it reasons, answers and calls tools. Q5_1 too (a pure Q5_1 file of Qwen3-0.6B quantized from its BF16 weights, `tools/infer-ref/quantize_q5_1.py`: logits at cosine 0.979 or better against FP32, on CPU, CUDA and Vulkan). Not yet: Q5_K (Q5_K_M files) |
| Speech recognition (`mormot.ai.asr`, `.asr.native`, `mormot.ai.infer.audio`, `.model.qwen3asr`, `.asr.qwen3`, `.model.parakeet`) | **works, CPU** | Qwen3-ASR-0.6B from its Hugging Face checkpoint behind `IAsrTranscriber`: WAV reader, resampler and log-mel against `transformers`/librosa, every encoder stage within 1e-4, greedy tokens and parsed text identical to `transformers` on the test clips; forced language, context words, long audio cut at quiet moments; 32-44 tokens/s on an M2 (real-time factor about 0.15); the decoder also on Vulkan and CUDA with the same texts (17.75 s of audio decoded in 0.33 s on an RTX 5090), or in Q8_0 on the CPU; Qwen3-ASR-1.7B with the same code and the same checks. Parakeet TDT 0.6B v3 on the CPU (FastConformer encoder, TDT decoder, text): every step, duration and text identical to `transformers` on the test clips, 17.75 s of audio encoded in 1.05 s on an M5 Pro, behind `IAsrTranscriber` as `TNativeAsrParakeet` (the demo picks it by `model_type`); Parakeet Ultra (`moondream/parakeet-ultra`) with the same code and the same checks. A GPU encoder follows ([docs/native-asr.md](docs/native-asr.md)) |
| GPU backends (`mormot.ai.infer.vulkan`, `.cuda`, `.model.qwen3.vulkan`, `.model.qwen3.cuda`) | **works** | the whole forward pass, experts included, checked against the CPU on every run (logits cosine, argmax, for MoE the expert choice separately); Vulkan on an RTX 5090, an Adreno X1-85 and an M2 Pro (MoltenVK), CUDA on the RTX 5090 - mixture of experts with Qwen3-30B-A3B on the RTX 5090, on the other GPUs with the tiny MoE model; flash attention, F16 KV cache, the experts of a decode step chosen on the device, a decode step as one CUDA graph; every GGUF weight type the CPU reads (Q8_0, Q4_0, Q5_0, Q5_1, Q4_K, Q6_K, MXFP4); gpt-oss on Vulkan and CUDA (attention sinks, the output, router and expert biases, the clamped SwiGLU, MXFP4 weights) |
| Load governor (`mormot.ai.governor`) | **works** | tested on a fake clock and a fake sysfs tree; the CPU temperature path needs a Linux CPU sensor, which WSL2 does not expose - not yet seen on real sensor hardware; the GPU temperature threshold reads NVML (one latch per source, one shared wait budget) |
| Telemetry (`mormot.ai.telemetry`) | **works** | NVML values equal to `nvidia-smi` in the same seconds under steady load on an RTX 5090 (Windows; during a load change readings a fraction of a second apart differ), NVML under WSL too; CPU load against a known load on Windows, WSL (equal to `vmstat`) and macOS (beside `top`); `llm-bench` with `LAI_TELEMETRY=1` prints energy and tokens per joule per phase (CUDA and Vulkan find their board by its PCI address). Not yet: CPU clock and temperature on Windows and macOS, the Linux clock and temperature on real hardware, AMD and Apple GPUs (backlog B12) |
| Embeddings via `lembed` (local GGUF) | **works, needs a native library** | shared per model name; calls are serialised (its context is not re-entrant); kept as fallback and for the speed comparison until an independent one replaces it (backlog B34) |
| Vector store `sqlite-vec` | **works, needs a native library** | superseded by the native store; real-extension test is env-gated (`SQLITE_EXT_DIR`) |
| pgvector backend, Ollama embedder | **not built** | the `IVectorStore` / `IEmbedder` seams exist; built when a deployment needs them |

The "needs a native library" rows are **optional dependencies**: an application that
selects one of these adapters has to provide its library (or handle the error its
constructor raises without it); the tests that need one are skipped when it is missing.
The libraries are **not in git** — `vendor/models` and `vendor/sqlite-ext` are ignored
and have to be provided locally.

## Roadmap

Done:
- ✓ **MCP** — server adopted and renamed into `mormot.ai.*`, moved to revision 2026-07-28
  (stateless) with the removed machinery deleted, used by a real consumer.
- ✓ **LLM** — clean-room client: OpenAI wire and Anthropic, agent/tool loop, structured
  output, vision, embeddings, RAG.
- ✓ **Compiler range of mORMot2** — FPC and Delphi 7 to 13, non-generic core.
- ✓ **Native vector store** — replaces sqlite-vec.
- ✓ **Native inference, phases 0 to 1b and the speed work of 1c** — reference data,
  BGE-M3 in FP32 and from the Q8_0 GGUF, NEON and AVX2 kernels, measured against lembed.
- ✓ **Qwen3 decoder up to its gate** — byte-level BPE tokenizer and chat template
  identical to Hugging Face on every reference case; Qwen3-0.6B in FP32 with KV cache,
  greedy output token-identical to `transformers` for all seven reference prompts.
- ✓ **Qwen3 behind `ILlmClient`** — `mormot.ai.llm.native`: streaming, stop tokens, tool
  calls, reasoning; the agent loop runs a tool with the local model.
- ✓ **Qwen3-MoE and Qwen2.5** — mixture of experts (Qwen3-30B-A3B) and the Qwen2.5
  family on the CPU, Vulkan and CUDA, both behind `ILlmClient` (see item 3 below).
- ✓ **gpt-oss, Gemma 4, Qwen3.5 and Qwen3.8** - on the CPU, CUDA and Vulkan, from
  safetensors and from llama.cpp's GGUF, each checked against `transformers` and behind
  `ILlmClient` with its own chat template and output parser (see item 3 below).
- ✓ **Answers bound to JSON** - `ResponseFormat` (`json_object`, a `json_schema` subset)
  in the native client, every decoding step masked by `mormot.ai.infer.grammar`.
- ✓ **Speech recognition** - `mormot.ai.asr.native`: Qwen3-ASR-0.6B and 1.7B, the decoder on
  the CPU, Vulkan or CUDA, WAV to text identical to `transformers`, demo
  `demos/asr/transcribe`; Parakeet TDT 0.6B v3 on the CPU in `mormot.ai.infer.model.parakeet`
  (steps and text identical to `transformers` on the three test cases), behind
  `IAsrTranscriber` as `TNativeAsrParakeet`, Parakeet Ultra too; live dictation behind
  `IAsrStream` (`TNativeAsrParakeet.OpenStream`, demo `demos/asr/dictate`; stretches cut
  at pauses, idle in silence, memory bounded over an hour, several streams on one
  transcriber, a revision of every stretch as offline -
  [docs/native-asr-live.md](docs/native-asr-live.md), window
  measurements with `demos/asr/window-bench`).
- ✓ **Telemetry and load governor** - energy and tokens per joule per phase from NVML,
  CPU load on every OS, a GPU temperature threshold in the governor.

Next, in this order:
1. **Quantisation and speed** — done: Q8_0 weights, SIMD and threads for the decoder
   (decoding 15x faster in FP32, 22x in Q8_0). Sampling is done too (temperature, top-k, top-p, min-p,
   reproducible per seed), and so is a prompt cache (the next turn of a conversation
   only computes what is new), and norms, RoPE and SwiGLU run on all cores (prefill
   up to 1.8x faster). Q4_0 works (byte-identical to ggml) but is experimental: too
   coarse for a 0.6B model; it now decodes faster than Q8_0. Qwen3
   loads straight from llama.cpp GGUF files (Q8_0, Q4_0, F16), tokenizer included, so
   one .gguf file is a complete native `ILlmClient`, and Q4_K_M files load too (Q4_K
   and Q6_K, checked against ggml itself, with fused NEON / AVX2 kernels: 73 tokens/s
   decoding in 475 MB). Open items: [docs/backlog.md](docs/backlog.md), finished ones:
   [docs/changelog/0.1.0.md](docs/changelog/0.1.0.md).
2. **GPU** — the whole Qwen3 forward pass runs on Vulkan: an RTX 5090 prefills Qwen3-0.6B
   at about 13600 and decodes at about 365 tokens/s (Q8_0; the i9 CPU: 839 and 81), with
   flash attention still about 330 tokens/s at 4000 tokens of context; `TNativeLlmClient`
   decodes there with `client.Device := TQwen3Vulkan.Create(client.Model, gpu)`. On a Mac
   the same backend runs through MoltenVK (Homebrew `molten-vk` and `vulkan-loader`); on
   the M2 Pro it beats the NEON CPU path (prefill 1254 against 563, decode 98 against
   73 tokens/s at 200 tokens of context). Vulkan first (the driver's loader at run time, shaders as embedded SPIR-V,
   no shipped DLLs), CUDA through the driver API as the second backend - done too:
   `TQwen3Cuda` (kernels as embedded PTX, a decode step as one CUDA graph) prefills about
   12400 and decodes about 404 tokens/s on the RTX 5090 (Q8_0; Vulkan 13700 and 358).
3. **More decoder families (phase D)** — under way. Done: shared decoder types and two
   registries, so a family is one unit (D1); mixture of experts on the CPU, CUDA and
   Vulkan with Qwen3-30B-A3B (D2, D3a, D3b), and a routing tape that lets the GPU
   comparison check computation and expert choice separately; Qwen2 / Qwen2.5 with QKV
   bias and its own chat template (D1b); sliding-window attention with a compact cache,
   valid restore points for the prompt cache and layers without rotary positions, SmolLM3
   as the reference family (D4, CPU); the expert choice of a decode step on the GPU (D3c,
   Qwen3-30B-A3B from 39 to 97 tokens/s on CUDA); Q5_0 weights, so Qwen's own Q4_K_M files
   of small models load, and Q5_1 (B16); Q8_0 as the native client's default, `MaxContext` and a
   quickstart demo (B15); CPU results bit-identical under Delphi 13 and FPC, Delphi
   decoding 3-14 % faster with it (B13); embedding rows instead of ids and decoder stacks,
   for speech, vision and audio models (B14: Qwen3-TTS's talker and code predictor, its
   `vocab.json` + `merges.txt` tokenizer, BF16 and F16 rows in `InferRowToF32`,
   thread-pool jobs with scratch buffers per thread); sliding windows and NoPE on Vulkan
   and CUDA (D4b); gpt-oss on the CPU - attention sinks, YaRN, biases, the clamped SwiGLU,
   against transformers with a tiny model (D5a); MXFP4 weights and safetensors split into
   several files, gpt-oss-20b on the CPU against transformers (D5b), also from GGUF
   (D5b2), its o200k tokenizer (D5c1) and its Harmony chat format behind `ILlmClient` (D5c2),
   the reasoning of earlier turns back to the template (D5c3), gpt-oss-20b on CUDA (D5d1)
   and Vulkan (D5d2); Gemma 4 on the CPU (D6a) with its tokenizer, chat template and parser
   behind `ILlmClient` (D6c), the published gemma-4-26B-A4B, 31B and 12B on the CPU against
   transformers (D6b) and from llama.cpp's GGUF with its tokenizer (D6d), Gemma 4 on CUDA
   (D6e1: 26B-A4B Q8_0 at about 40 tokens/s on an RTX 5090, its experts chosen on the
   device) and Vulkan (D6e2: heads of 512 in the 16 KB of shared memory every device
   offers), Gemma 4 E2B and E4B on the CPU (8a) and on CUDA and Vulkan (8b); Qwen3.5 with
   its Gated DeltaNet on the CPU, serial, against
   transformers - Qwen3.5-0.8B greedy identical (D7a), its prefill on all cores (D7b, 8.5
   times faster), its tokenizer, chat template and parser behind `ILlmClient` (D7c),
   restore points of its state at every turn start, so a conversation that goes on takes
   its history from the prompt cache (D7d), Qwen3.5 on CUDA (D7e1: 405 tokens/s decoding
   on an RTX 5090) and Vulkan (D7e2, on Apple GPUs too), Qwen3.5 from llama.cpp's GGUF
   with its tokenizer (D7f), Qwen3.8-27B from llama.cpp's GGUF on the CPU, CUDA and Vulkan
   against transformers (D7g: Q8_0 and Q4_K_M, 39 tokens/s decoding on an RTX 5090), its
   chat template and parser behind `ILlmClient`, picked by the template of the file (D7h);
   Q4_K on CUDA as fast as Q8_0 (B19: Qwen3.8-27B Q4_K_M from 31.7 to 36.1 tokens/s);
   stacks with several heads, one picked per call and on the GPU in the same pass (B18:
   Qwen3-TTS's code predictor with its 15 heads on the device); the row norms of a decode
   step with wide groups (B20, part 1: Qwen3.8-27B 12-14 % faster on CUDA and Vulkan);
   one decode row of Q8_0 and K-quant weights through `matvec8` on NVIDIA, two output
   features per warp for wide matrices (B20, part 2: Qwen3.8-27B Q4_K_M from 40.5 to 56.6
   tokens/s on CUDA and from 44.4 to 53.1 on Vulkan); a Q4_K quant byte read once, both
   nibbles by one lane (B20, part 3: 60.6 and 56.4); the barrier between the operations of a
   Vulkan batch names compute and copy stages only (B20, part 4: Vulkan Qwen3.8-27B Q4_K_M
   59.3 tokens/s, Qwen3-0.6B 7 to 9 % faster) and `demos/infer/linear-bench` times the matrix
   products of a GGUF model per shape on CUDA and Vulkan; Q4_K read in 16-byte loads (B20,
   part 5: Qwen3.8-27B Q4_K_M 63.5 tokens/s on CUDA, 61.9 on Vulkan, Qwen3-0.6B Q4_K_M 22 %
   faster on an M2 Pro); one decode row of Q4_0, Q5_0 and Q5_1 through `matvec8` too (B16:
   Qwen3-0.6B Q5_1 from 419 to 556 tokens/s on CUDA, from 57 to 95.5 on an M2 Pro); Q5_0 and
   Q5_1 unpacked with NEON and AVX2 on the CPU (B16: decode 24-25 % faster on an M5 Pro).
   Plan and order:
   [docs/backlog.md](docs/backlog.md)
   (the working list, kept in German); finished items: [CHANGELOG.md](CHANGELOG.md), up to
   0.1.0 in [docs/changelog/0.1.0.md](docs/changelog/0.1.0.md).
4. **After that, on demand** — a reranker, Qwen3-Embedding, BGE-M3 sparse/ColBERT output.

Alongside, as a separate track: **distributed execution** - big inference jobs pulled
by idle machines on the network (task parallelism with leases, not model parallelism;
embeddings in the LAN first, LLM batch jobs later), see
[docs/distributed-execution.md](docs/distributed-execution.md). Also alongside:
the first real consumer of the load governor (a bulk indexing job in the backend), agent loop limits (cancellation, deadlines, context budget),
token-based chunking. [CONCEPT.md](CONCEPT.md) §9 is
the single source of truth for open points.

## Why a standalone extension

- **Not an upstream mORMot PR** (decided 2026-07-29). mORMot2 stays the **foundation**,
  not the delivery target: an own repository keeps our own pace and platform goals
  (native inference engine, CUDA) and lets MCP follow the 2026-07-28 spec alone.
  Rationale: [CONCEPT.md §1](CONCEPT.md).
- **FPC and Delphi 7 to 13** — the same compiler range as mORMot2. FPC is the reference
  compiler and the gate; Delphi 13 (Win64) and Delphi 7 (Win32), the two ends of the
  range, build the library and run all test suites.
  Parts that only exist under FPC — the POSIX process launcher in `vendor/` — stay behind
  `{$ifdef FPC}` instead of being duplicated. The library needs no generics: the MCP
  registries are `TSynDictionary`, typed tools build on `TMcpRecordTool`, and the generic
  `TMcpToolBase<T>` is only a shorthand where the compiler has generics.
- **Written like mORMot2** — unit headers, `{ ****** section }` layout, `RawUtf8`,
  `TDocVariantData`, `ESynException`, `f` field prefix, `///` docs. Stricter than mORMot2
  where Delphi 7 or readability needs it: a non-generic core (generics only as an optional
  typed shell under `HASGENERICS`), no anonymous methods, no inline variables, no
  `exit(value)`, no `with`, and an `a` prefix on our own parameters. The full rule set
  is in [CONCEPT.md §1](CONCEPT.md).
- **Spec-driven, not diff-driven** — we follow the published specs (MCP, JSON-RPC,
  provider wires) rather than chasing another library's changes.
- **License MPL/GPL/LGPL** (the mORMot three-license, confirmed 2026-10-14 — also for the
  native inference engine) — the adopted MCP units require it, and it composes with
  MIT-licensed ported code and LGPL-with-linking-exception.

## Origin and license

The MCP server units were **adopted** from
[flydev-fr/mormot2-extensions](https://github.com/flydev-fr/mormot2-extensions)
(mORMot-licensed) and renamed into the `mormot.ai.*` namespace; the original per-unit
headers are retained. Details: [NOTICE](NOTICE), [LICENSE](LICENSE), [DESIGN.md](DESIGN.md).

The vendored MCP specification under `docs/specs/` is **not** part of this work and not
covered by the three-license above — it keeps its own upstream license alongside it.

### Relationship to flydev — code adoption, not a fork

Our adoption from flydev so far comes from `mormot2-extensions`: the MCP units, their
tests and demos, and `mormot.ext.os`. From
[flydev-fr/mormot.ai](https://github.com/flydev-fr/mormot.ai) we may adopt **code only**,
selectively (pgvector, if a deployment needs it): no fork, no shared repository, no
upstream PRs. Its evaluation baseline is **pinned** in [UPSTREAM_BASE](UPSTREAM_BASE) so
that a later adoption can work from a diff; nothing from it is in this repository yet.
Both projects use the `mormot.ai.*` namespace — fine while they are used separately; a
program combining both has to mind the overlapping unit names.

> **Rule: whoever ports from upstream bumps `UPSTREAM_BASE` in the same commit.** Without
> it the diff base is lost and the next round has to guess. The same file records the
> templates of the native inference engine, the model revision and file hashes behind its
> reference data, the Python environment that produced them, and the mORMot2 commit the
> suites last ran against.

## A note on the documentation language

Everything in this repository is written in English: this README, [CONCEPT.md](CONCEPT.md)
(decisions, open points, licensing strategy), [DESIGN.md](DESIGN.md) (architecture,
protocol details, review history), the reports under [docs/](docs/) and the code comments.
The design documents and reports were written in German at first and translated in
December 2026. One file stays German on purpose: [docs/backlog.md](docs/backlog.md), the
maintainers' working list of open items; what is finished moves to the English
[CHANGELOG.md](CHANGELOG.md), and at each release into a file of its own under
[docs/changelog](docs/changelog). Some tests and demos use German texts as data (a German
retrieval corpus, German prompts) - that is test data, not documentation.
