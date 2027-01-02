# Changelog

All notable changes to this project are documented here: the changes since the last
release in this file, each release in a file of its own under
[docs/changelog](docs/changelog) (moved there when it is released). The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Entries that finish a backlog
item keep its number (`Bn`, `Dn`; open items are in [docs/backlog.md](docs/backlog.md));
the full reports of the inference engine are in
[docs/native-inference.md](docs/native-inference.md).

## [Unreleased]

### Changed

- **Breaking change: the MCP HTTP transports are local by default** (reported by flydev).
  `TMcpHttpTransport` and `TMcpStreamableHttpTransport` listen on `127.0.0.1` instead of
  all interfaces, and refuse every `Origin` header not listed in `CorsOrigins` with 403,
  for any method and before the token is looked at. `CorsOrigins` is empty by default (was
  `'*'`) and takes a CSV list; the answer names the origin that asked, with
  `Vary: Origin`. Before, `TMcpHttpTransport` never checked the header and always listened
  on all interfaces, and its `Host` property had no effect: it is now the same value as
  `BindAddress`. Requests with no `Origin` header, i.e. from programs, are not concerned.
  **To keep the old behavior:** `BindAddress := '0.0.0.0'` and `CorsOrigins := '*'`, which
  switches the protection against DNS rebinding off.

- **The generated JSON schema describes dates and nested types** (reported by flydev), for
  tool inputs and `ChatStructured` alike: `TDateTime`, `TDateTimeMS` and `TDate` are a
  `string` described as ISO 8601 (was `number`, although mORMot writes text), an array has
  its `items`, and a nested record its `properties`, down to `MCP_SCHEMA_MAX_DEPTH` levels.
  A `variant` field of a tool input is published with no type, as it takes any value (was
  `object`). A date argument that mORMot cannot read, e.g. `"tomorrow"`, is refused by name: it was
  loaded as 0 with no error. A number and the empty string (no date) are still accepted.

- **Breaking change: tool arguments are checked below the first level too** (B37): a
  missing or wrong field of a nested record, or of the records of an array, is refused with
  its path, e.g. `lines[1].qty (expected an integer)`, where it was loaded as zero before.
  `null` for a required array or nested record is refused as well, where the schema
  describes its content (not for an array of `variant`, nor at the depth limit).
  **To accept calls without such a field:** `MarkOptional(['lines.comment'])`, the path
  having no index. The nested fields are listed as `required` in the schema accordingly.

- **Browser clients can call tools with mirrored parameters** (B38): the CORS preflight of
  `TMcpStreamableHttpTransport` allows the `Mcp-Param-*` headers it is asked for. Before, a
  browser could not call a tool using `MirrorToHeader`, even from a listed origin.

- **Breaking change: a typed tool refuses an argument sent twice** (B29), whatever its
  case, e.g. `lines[0].qty (sent more than once)` for `{"Qty":1,"qty":2}`: the record loader
  reads all of them, so the `Mcp-Param-*` check could compare the header with one value and
  the tool run with the other. That check refuses it too, with `-32020`, for the mirrored
  arguments of any tool. Fields the tool does not declare are still not judged; a tool
  implementing `IMcpTool` itself checks its other arguments itself.

- **An empty `Mcp-Param-*` header is the empty string, not an absent header** (B29): it is
  accepted for an argument `""`, which could not be sent before, and refused if the argument
  is absent or `null`. `=?base64??=` is decoded as the empty string, and invalid Base64 is
  refused where it was read as one. New: `McpFindHeader`, `McpTryDecodeHeaderValue`.

- **FPC 3.2.4 is the only FPC target.** 3.2.4 is released; FPC 3.2.2 is no longer built or
  tested (`scripts/fpc-env.sh`, `CONCEPT.md` §1). Earlier measurements taken with 3.2.2 stay
  in the documents as recorded.

- **Breaking change: `OpenAIConfig` sends `max_completion_tokens`** (gateway slice 3b):
  `TLlmChatRequest.MaxTokens` goes out under the name in the new
  `TLlmProviderConfig.MaxTokensField` - `max_tokens` unless set, as before for every other
  configuration (`OllamaConfig`, `LiteLLMConfig`, a record filled by hand).
  `OpenAIConfig` sets `max_completion_tokens`, and so does `LlmConfigFromEnv` when
  `LLM_BASE_URL` is not set; `LLM_MAX_TOKENS_FIELD` overrides it. The reason is the
  recorded answer of a reasoning model, which refuses `max_tokens`
  (`tests/data/llm/openai/chat-reasoning-max-tokens`); `gpt-4.1-mini` and `gpt-4o-mini`
  are recorded taking `max_completion_tokens` (`chat-max-completion-classic`,
  `chat-max-completion-4o-mini`), for further models it rests on the provider's
  documentation. `OpenAIChatRequestJson` takes the name as
  a further optional parameter.
  **To keep the old name:** set `MaxTokensField := ''` on the configuration, or
  `LLM_MAX_TOKENS_FIELD=max_tokens` for `LlmConfigFromEnv`. An OpenAI-compatible server that
  knows only `max_tokens` needs this when it is reached through `OpenAIConfig`. The next
  release is 0.2.0 for this change.

- **SSE framed as the standard says** (gateway slice 2, block 1): `mormot.ai.llm.sse` now
  frames events like the WHATWG HTML section on server-sent events - an event ends at its
  blank line, several `data:` lines are joined with LF, `event:` and `id:` are kept, one
  space after the colon is removed (no longer the whole payload trimmed), CR alone ends a
  line, a CRLF split between two writes stays one line end, and a leading BOM is skipped.
  `ProcessData` receives the event name and its data; the new `OnRawEvent` sees every
  framed event, flagged when `Flush` dispatched it without its closing blank line. The
  4 MiB limit now bounds one event (its open line plus its data lines) and is set with
  `MaxEventBytes`; a single write holding many small events is no longer refused.
  A server that sends `data:` lines without blank lines between them now produces one
  event with the lines joined, as the standard says.

- **Fewer lost words in the live dictation stream** (backlog B30): `RightSeconds` defaults
  to 3 s (was 1.5 s; the commit lag rises to about 2.9 s mean, the floor of
  `MaxBacklogSeconds` to 3.6 s), and the final search of a stretch encodes the whole
  stretch from its first row, as offline, instead of a window from `CommitEnd - Left`. On
  `de_dictation` 76 instead of 85 word edits against the spoken text; the end of `de_long`
  is no longer lost; a stretch end costs more (on `de_dictation` at most 2.84 s, before
  1.17 s). `demos/asr/dictate` times stretch ends apart. Details in [docs/native-asr-live.md](docs/native-asr-live.md)
  ("Word loss").

- **`MaxResponseBytes` bounds every answer** (gateway slice 2, block 2), not only a
  stream: `ChatComplete` and `Embeddings` read through the same sink now. Past the cap the
  request fails with `lekProtocol`.

- **The Anthropic wire reads thinking** (block 4): the text of the thinking blocks goes to
  `Reasoning` and, in a stream, to `ReasoningDelta` (thinking deltas are delivered now);
  `pause_turn` maps to `pause_turn` / `lfrPauseTurn` instead of `''`. `Extra` can no
  longer replace `messages` in an Anthropic request.

- **Anthropic `Usage.PromptTokens` counts the cache** (block 3): it is now the sum of all
  input parts (`input_tokens` plus cache reads and writes), the meaning it has on the OpenAI
  wire; before it was `input_tokens` alone, which leaves the cache out (12 instead of 10456
  on a cached prompt). The Anthropic stream reports its usage once, at `message_delta`,
  with the counts of `message_start` merged in; `message_start` no longer sets `HasUsage`.

- **`LlmJsonMember` moved to `mormot.ai.llm.types`** (block 3), so that
  `mormot.ai.llm.usage` can use it below the client; units that call it already use
  `mormot.ai.llm.types`.

- **Errors of the LLM clients carry their kind** (block 2): parse errors raise
  `lekProtocol`, a provider error inside a 2xx answer `lekProvider`, a non-2xx status
  `lekHttpStatus`. The message of a non-2xx answer quotes only the start of the body
  (`LlmEllipsize`), as the stream path already did. `LlmPostOnce` is no longer called by
  the clients directly; `TLlmCall` wraps it.

- **Q4_K and Q6_K weights are faster on AVX2** (B35): the activations are quantized by an AVX2
  kernel (`InferQ8KQuantizeRow`), the Q4_K kernels no longer wait for their own stores, and a
  prompt goes through kernels for four rows at once (`InferQ4KGroupX4`, `InferQ6KGroupX4`, with
  AVX-VNNI where the CPU has it; `InferKDotX4` for Q6_K where it has not). On an i9-14900K with 16
  threads Qwen3-30B-A3B Q4_K_M decodes at 24 instead of 16 tokens/s and reads a prompt of 512 tokens
  at 183 instead of 83, Qwen3-0.6B Q4_K_M at 1,419 instead of 549; the results are the same bit for
  bit (but for the limit under "Fixed"). New: `InferQuantizeRowQ8_KPascal`, the yardstick of the
  quantizer.
- **BGE-M3 is timed against current engines** (B34): `tools/infer-ref/bench_embed.py` runs the texts of
  `embed-bench` through llama.cpp, ONNX Runtime and OpenVINO. On an i9-14900K the native engine embeds
  1,107 tokens/s, llama.cpp b13895 1,185 from the same file, ONNX Runtime 1.32.0 1,334 in FP32 and 2,895
  with INT8 weights, lembed 521. `embed-bench` compares with the FP32 vectors of `transformers` instead of
  those of lembed, and no longer counts the tokens within the measured time.
- **RMSNorm uses AVX2** (B35): `InferRowSquares4` and `InferScaleRow`, with the same bits. It took
  6 % of the prefill of Qwen3-0.6B Q4_K_M on one thread, now about 1 %.
- **The attention of a prompt takes about half the time on AVX2** (B35): the softmax scales its scores
  in AVX2 (`InferScaleMaxF32`, `InferScaleF32`), and more of the scores are computed for four queries at
  once; the same bits. Qwen3-0.6B Q4_K_M on an i9-14900K reads a prompt of 512 tokens at 208 instead
  of 183 tokens/s with one thread, at 1,527 instead of 1,430 with 16, and Qwen3-30B-A3B Q4_K_M at 192
  instead of 183.
- **Q4_K and Q6_K weights are faster on ARM** (B35): a NEON kernel quantizes the activations, a
  prompt goes through a kernel for four outputs and four rows with the matrix instructions
  (`InferKPanelUnpack`, `InferKPanel4x4`, CPUs with FEAT_I8MM), a single token through one for four
  outputs (`InferQ4KDotRows4`, `InferQ6KDotRows4`, SDOT). Qwen3-0.6B Q4_K_M on an M5 Pro with 6
  threads reads its prompt at 1,113 instead of 458 tokens/s and decodes at 157 instead of 117, on a
  Snapdragon X with 8 threads at 890 instead of 343 and 75 instead of 64; the same bits as before
  (but for the limit under "Fixed").
- **Decoding uses many threads better** (B35): a `Linear` with one token row is split into at most
  four work items per thread, no longer one per 16 outputs. For every weight format, with the same
  results. Qwen3-0.6B Q4_K_M on an M5 Pro decodes at 184 instead of 153 tokens/s with 6 threads and
  at 186 instead of 137 with 12; on an i9-14900K 5 % faster with 8 threads, unchanged with 16 and 22.

- **The quality gate of BGE-M3 no longer depends on lembed** (B34): the Q8_0 file is compared with the
  FP32 vectors of `transformers` (cosine at least 0.998, nDCG@10 at least 0.8863 as before), its token
  ids with SentencePiece alone.

### Fixed

- **The K-quant quantizer stores zeros up to the exact limit**: activation blocks whose largest
  magnitude lies just above 3.7320437e-37 overflowed a division, up to and including
  3.7321945e-37 (the single `$02FE0000`).

- **A cancel just before the connection is no longer lost**: a call cancelled after its
  start, but before its socket existed, fails without connecting, and the watchdog repeats
  an abort the socket did not keep. Before, the cancel took effect only when the connect
  had ended by itself. Test: `EarlyCancelIsNotLost` in `tests/test.llm.proxy.pas`.

### Added

- **`demos/infer/cpu-bench`** (backlog B34): the memory bandwidth of a computer (read, triad) and the
  GFLOP/s of `TInferCpuFastBackend.Linear` with F32 and Q8_0 weights, optionally beside
  `cblas_sgemm` of a BLAS library loaded at run time, whose results are compared. The CPU
  backend measured against llama.cpp b12977 with it and `llm-bench`: `docs/native-inference.md`,
  "The CPU backend against llama.cpp, memory bandwidth and sgemm".

- **`TLlmProviderConfig.Proxy`** (gateway slice 5c): one HTTP proxy for every call of the
  three wire clients, `Embeddings` and `LlmGet`, with an optional Basic login; an `https`
  endpoint is reached through a `CONNECT` tunnel. Empty, the default, connects directly as
  before. Time limits and cancel cover the proxy handshake. A proxy that cannot be reached or
  refuses the `CONNECT` is `lekConnect`, not sent, and the message names the proxy without
  the login; for a plain `http` endpoint there is no `CONNECT`, and a refusal such as 407 is
  an answer, `lekHttpStatus`. The login goes to the proxy unencrypted, also for an `https`
  endpoint. An unusable setting, an `https://` proxy included, fails before connecting
  (`LlmParseProxy`). Tests, with oracles on mORMot's tunnel
  against a small proxy on 127.0.0.1: `tests/test.llm.proxy.pas`.

- **`LlmGet`** (gateway slice 5c): a small GET on the way the calls take, e.g. for the
  balance of a gateway, with bearer, proxy, time limits, cancel, `MaxResponseBytes` and
  `ELlmClient` errors, without an `Idempotency-Key`.

- **`TLlmProviderConfig.MaxRequestBytes`**: a request body over this size fails before
  the client connects (`lekUnknown`, not sent), in every call of the three wire clients,
  the raw path and `Embeddings` (`LlmCheckRequestBytes`). 0, the default, is no limit.
  For an endpoint with a body limit of its own: one that rejects a body without reading
  it closes the connection, and the client may see that instead of the status.

- **`LlmConfigFromValues`**: the rules of `LlmConfigFromEnv` on given values, so they
  can be tested (`ConfigFromValues` in `tests/test.llm.contract.pas`).

- **Client for the OpenAI Responses API** (gateway slice 3b): `mormot.ai.llm.responses`
  with `TResponsesClient` behind `ILlmClient` and `OpenAIResponsesConfig`. `ChatComplete`
  and `ChatStream` are always stateless (`store: false`,
  `include: ["reasoning.encrypted_content"]`); a response keeps
  its `output` array in `ProviderRaw` (`lprOpenAIResponsesOutput`) and an assistant
  message carrying it sends the items back byte for byte, so a tool loop keeps its
  reasoning items. `ChatStream` reports text, reasoning summary and function call
  arguments as deltas and takes finish reason, usage and `ProviderRaw` from the terminal
  event. `CreateRaw` and `StreamRaw` send a body as written, `store` as the caller set it. Built against ten new
  recordings (`tests/data/llm/openai/responses-*`, 2026-12-23); a `refusal` part,
  `response.failed` and an `error` event inside a stream follow the documentation only.
  Tests: `tests/test.llm.responses.pas`.

- **`Idempotency-Key` and a bearer token at the Messages wire** (gateway slice 3b), for an
  endpoint in front of a provider: `TLlmChatRequest.IdempotencyKey` is sent as the
  `Idempotency-Key` header by `TLlmClient`, `TAnthropicClient` and `TResponsesClient`
  (`LlmIdempotencyKeyValid`; an invalid key fails before the call is sent), and
  `TLlmProviderConfig.AutoIdempotencyKey` makes a random key per call that has none. Off
  by default. `TAnthropicClient` with `AuthScheme = lasBearer` sends its key as
  `Authorization: Bearer` instead of `x-api-key` - before, it ignored `AuthScheme` and
  always sent `x-api-key`, which `AnthropicConfig` (`lasNone`) still gives. Tests:
  `tests/test.llm.contract.pas`.

- `scripts/run-fpc-llm-tests.sh` passes its arguments to the test program
  (`--test TTestLlmResponses` runs one class).

- **The Anthropic turn in its own form** (gateway slice 2, block 4): `ProviderRaw` and
  `ProviderRawKind` in `TLlmChatResponse`, `TLlmStreamDelta` (on the Done chunk, put together
  from the blocks of the stream) and `TLlmMessage`; the Anthropic wire sends an assistant
  message's `ProviderRaw` back byte for byte in place of `Content`/`ToolCalls`, and
  `TLlmAgent` hands it on, so thinking keeps its signature. `StopReason` (the provider's
  own word, both wires), `ContainerId`, `lfrPauseTurn` (the agent sends a paused turn back
  and asks again), `TLlmAgent.Cancel`, `TLlmProviderConfig.ApiVersion` (Anthropic
  `anthropic-version`, default unchanged `2023-06-01`). Tests:
  `tests/test.llm.anthropic.turn.pas`.

- **Container and stream gaps recorded** (block 4, backlog B36): `TLlmChatRequest.ContainerId`
  goes out as `container` (a string is accepted: `msg-container-followup`), and `TLlmAgent`
  passes the container of one round to the next. `scripts/anthropic-stream-timing.py`
  records the time of each stream event; with thinking display `omitted` a 54-second
  thinking stream carried only `ping` events, at most 30 s apart, so `IdleTimeoutMs` keeps
  its 120 s. Fixed on the way: the input of a server tool (`server_tool_use`) streams with
  `input_json_delta` and was reported as a client tool call (`msg-stream-web-search`); now
  only `tool_use` blocks are.

- **Usage per part** (gateway slice 2, block 3): `TLlmUsageDetail` in
  `TLlmChatResponse.UsageDetail` and `TLlmStreamDelta.UsageDetail`, filled by the OpenAI
  and Anthropic wires; the new unit `mormot.ai.llm.usage` with `LlmUsageFromResponse`
  (OpenAI Chat, OpenAI Responses, Anthropic Messages), `LlmUsageInput`,
  `LlmUsageOutput` and `LlmUsageMergeAnthropic`. Tests against the recorded responses:
  `tests/test.llm.usage.pas`.

- **Cancellation and time limits per phase for the LLM clients** (gateway slice 2,
  block 2): `ILlmCancel` (`NewLlmCancel`) in `TLlmChatRequest.Cancel`; `ConnectTimeoutMs`,
  `FirstByteTimeoutMs`, `IdleTimeoutMs`, `TotalTimeoutMs` in `TLlmProviderConfig` (a set
  `TimeoutMs` keeps its meaning for the first three); `ELlmClient.Kind`, `HttpStatus`,
  `Body`, `PossiblySent`; `TLlmCall`/`TLlmCallStream`, `LlmCallJson`, `LlmCallSse` for wire
  drivers; `TLlmSseStreamBase.OnHalt`. One shared watchdog thread enforces
  `TotalTimeoutMs` and the connect limit during the TLS handshake. The native client
  (`TNativeLlmClient.TotalTimeoutMs`) and `NativeDecode` honour the token and the total
  limit per token; its errors report `PossiblySent = false`. `ParseOpenAIEmbeddings` now
  raises for a body that is no JSON object (`lekProtocol`) or carries a provider error
  (`lekProvider`) instead of returning no vectors. Tests: `tests/test.llm.call.pas`.

- **Oracle tests for the HTTP client behaviour the LLM clients rely on**
  (`tests/test.llm.transport.pas`, gateway slice 2, block 0): against a raw mock that
  stalls, over plain TCP and over TLS (OpenSSL, SChannel), `TCrtSocket.Abort` from another
  thread ends a request waiting for its headers or for the next chunk with status 666 and
  no exception; a `ReceiveTimeout` set while the body arrives applies to the next read; an
  exception raised by the output stream reaches the caller; a `Content-Length` body
  reaches the output stream only in complete blocks, a chunked body chunk by chunk.

- **A revision at every stretch end of the live dictation stream** (backlog B30):
  `IAsrStream` now gives `aseRevision` after every `aseStretchEnd` - the stretch searched
  anew as a whole, the text of `Transcribe` on its audio; the committed text stays, a
  consumer may replace the stretch's text with it. On `de_dictation` (Parakeet v3) 41
  instead of 39 of 42 facts (numbers, measures, dates) come through, 70 instead of 76 word
  edits against the spoken text; Ultra keeps its count. A stretch end with a final search
  (pause, longest stretch, end of the audio) costs no more; one ended by its committed
  search encodes the stretch once more for its revision.
  `demos/asr/dictate` prints revised stretches and the revised text. Details in
  [docs/native-asr-live.md](docs/native-asr-live.md) ("Revision").
- **Several live dictation streams on one transcriber, measured** (backlog B30, slice L5):
  `demos/asr/dictate --streams n [--stagger s]` runs n sessions at once, each in a thread
  of its own with a stream of its own; `--threads n` sets the CPU backend's threads; on
  Windows the demo opts out of power throttling. A new check runs two streams at once and
  compares each with a stream alone. On the i9 two streams cost twice one: one live session
  on its CPU at the default hop, two with `Hop` 1.04 s. Details in
  [docs/native-asr-live.md](docs/native-asr-live.md) ("Several streams").
- **Stretches of the live dictation stream** (backlog B30, slice L3): the stream starts
  idle and opens a stretch at sound (`TAsrQuiet`, `AsrFrameEnergy`: quiet 10-ms frames
  below -60 dBFS or 10 times the noise estimate), ends it in the middle of a pause and
  turns idle, cuts a stretch that reaches `MaxStretchSeconds` at its quietest row
  boundary; the audio kept is bounded by the longest stretch. New options
  `PauseSeconds`, `MinSpeechSeconds`, `PreRollSeconds`, `MaxStretchSeconds` (defaults
  0.8, 0.2, 0.3, 30 s). Checked against the rules written apart in the test, the text of
  each stretch against `Transcribe` on its audio; an hour of audio keeps the memory and
  lag of 160 s. `demos/asr/dictate` takes the new options, `--loop`/`--gap` for long
  sessions and `--flood`; details in [docs/native-asr-live.md](docs/native-asr-live.md).

- **Live dictation stream** (backlog B30, slice L2): `IAsrStream` and `IAsrStreamer` in
  `mormot.ai.asr` (`TAsrStreamOptions`, `TAsrStreamUpdate`, `AsrStreamOptionsInit`);
  `TNativeAsrParakeet.OpenStream` gives a `TNativeAsrParakeetStream`: audio in packets,
  resampled with state (`TInferResampler`), the running peak rule
  (`InferAudioLimitPeakRunning`), log-mel frames computed once on arrival
  (`TInferMelStream`, `InferNemoNormalize`), windows encoded every hop, committed and
  tentative text, stretches ended by the end token, the budget or the token limit.
  Checked against the offline pass (text, tokens and encoder rows bit for bit), for any
  packet sizes and rhythm of `Process`, and against the simulation of L0b (the same text
  on `de_dictation` with a token limit of 2,000 per stretch). Demo `demos/asr/dictate` (a
  WAV file in real time or as fast as it goes, with the commit lag); details in
  [docs/native-asr-live.md](docs/native-asr-live.md). (In L2 a stretch ended only at an
  end token, the per-row budget or the token limit; L3 added the pause and longest-stretch
  rules.)

- **Stream search in the window measurements** (backlog B30, slice L0b):
  `demos/asr/window-bench` decodes the windows as the stream will, with the resumable
  search of L1 (committed search to `e - Right`, tentative search on a copy to `e`), and
  reports the commit and tentative lags and how often the tentative text is taken back;
  its committed text equals the joined search of L0a in every measured setting. Starting
  values kept (the quality bound is not shown yet); results in [docs/native-asr-live.md](docs/native-asr-live.md).
- **Dictation test clip** (backlog B30): `tests/data/asr/de_dictation.wav`, 160 s of the
  author's voice under CC0 (a site report with numbers, a self-correction, a filler, a
  slip of the tongue and a pause of about 10 s), with its spoken text in
  `transcripts.json`; marked `"reference": false`, which
  `tools/infer-ref/make_reference_asr.py` now skips.
- **Resumable Parakeet search** (backlog B30, slice L1): `TParakeetGreedy.Resume` goes
  on with an explicit `TParakeetState` (row, length, last row, the token whose `Predict`
  is due, text tokens, why it stopped, the networks' state) to a stop row, pausing or
  ending there; a copy of the state is a tentative search. Ends: the end token, the
  offline length bound or a per-row budget, a token limit. `ParakeetCutFloor`,
  `TParakeetSearch` (now public, `SetRows`), `TParakeetDecoder.StreamRules`; the
  offline search is one `Resume`. Checked split at every row, on scripted networks
  and on the reference rows ([docs/native-asr-live.md](docs/native-asr-live.md)).
- **Window measurements for live dictation** (backlog B30, slice L0a):
  `demos/asr/window-bench` runs Parakeet on windows of a clip as a stream would see them
  and compares features, encoder rows, tokens and words with the offline pass and with
  what was spoken, and times the encoder per window length. Results and the starting
  defaults (`Hop` 0.48 s, `Left` 4 s, `Right` 1.52 s) in
  [docs/native-asr-live.md](docs/native-asr-live.md).
- **Parakeet behind `IAsrTranscriber`** (backlog B30, slice B4): `TNativeAsrParakeet` in
  `mormot.ai.asr.native` with the input rules of Qwen3-ASR (resampling, peak limit, long
  audio cut at quiet moments). The model is not told the language: a language of the
  options is reported as given; the context is ignored; `MaxNewTokens` counts the tokens
  that give text. Less than one frame of audio gives an empty piece. The demo
  `demos/asr/transcribe` picks the class by the `model_type` of `config.json`. `de_long`
  comes out word for word, in one piece and in pieces of 8 s.
- **NeMo as a second oracle of Parakeet** (backlog B30, after B3):
  `tools/infer-ref/oracle_nemo_parakeet.py` runs NVIDIA's NeMo 3.0.0 on the cases of
  `asr-parakeet`; the tokens other than the blank, their frames and the texts equal the
  transformers reference (with both greedy strategies).
- **Concept for live dictation** (backlog B30): [docs/native-asr-live.md](docs/native-asr-live.md),
  Parakeet in windows with the decoder state carried on, slices L0 to L6.
- **Parakeet Ultra** (backlog B30, slice B4): `moondream/parakeet-ultra` (F16 weights, F32
  norms) runs with the same code. Without `generation_config.json` the search starts from
  the blank and has no end token (our rule). New reference set `asr-parakeet-ultra`;
  `TTestInferParakeetUltra` passes every check of the v3 tests.
- **Parakeet TDT 0.6B v3 on the CPU** (backlog B30, slices B1 to B3):
  `mormot.ai.infer.model.parakeet` with the FastConformer encoder (`TParakeetEncoder`:
  subsampling in pieces, relative attention in blocks of 64 query rows, conv module with
  folded BatchNorm), the TDT decoder (`TParakeetDecoder`: LSTM, joint network), the greedy
  search (`TParakeetGreedy`, its corner cases our rules) and id → text
  (`TParakeetText`). Against the new reference set `asr-parakeet` (transformers 5.19.0)
  our front end, the encoder stages the reference keeps, every step and duration and the
  text agree on both speech clips and on a cut of the short one whose last encoder row
  is padding; `de_long` comes out word for word. Most corner cases of the search are
  tested on scripted networks (the rule for ties is not tested). Encoding `de_long` (17.75 s of audio): M5 Pro 1.05 s,
  i9-14900K 1.86 s (FPC) / 2.06 s (Delphi 13); decoding 0.03 to 0.19 s; behind `IAsrTranscriber`
  since B4 (above). Details: [docs/native-asr.md](docs/native-asr.md), B1 to B3.
- **Speech recognition with Qwen3-ASR-1.7B** (backlog B30, slice A6): the larger model
  runs with the same code; the new reference set `asr-qwen3-1.7b` and the test class
  `TTestInferAsr17`, which inherits every check of the 0.6B model (encoder stages, first
  logits, greedy tokens, texts, Vulkan, CUDA, Q8_0). The reference generator takes the
  model as a parameter, and both manifests keep the model configuration the tests
  compare with. Decoding `de_long` (17.75 s of audio): RTX 5090 CUDA 0.51 s, Vulkan
  0.61 s, i9-14900K CPU F32 21.2 s, Q8_0 9.54 s (Delphi 13); M5 Pro CPU F32 4.56 s,
  Q8_0 1.65 s, Vulkan 2.20 s. Details: [docs/native-asr.md](docs/native-asr.md), A6.
- **Speech recognition with the decoder on the GPU** (backlog B30, slice A5 step 1):
  `TNativeAsrQwen3.Device` takes a `TQwen3Vulkan` or `TQwen3Cuda` of its decoder (owned,
  swapped under the transcription lock, a device of another model refused); front end
  and encoder stay on the CPU. A new constructor argument loads the decoder weights in
  Q8_0. The demo `transcribe` takes `--vulkan`, `--cuda` and `--q8`. On Vulkan, CUDA and
  the CPU every test case gives the reference's text and token count; Q8_0 gave no word
  error. Decoding `de_long` (17.75 s of audio, 77 tokens): RTX 5090 CUDA 0.33 s, Vulkan
  0.48 s, i9-14900K CPU F32 5.94 s, Q8_0 3.18 s (Delphi 13); M5 Pro CPU F32 1.69 s,
  Q8_0 0.82 s, Vulkan 0.89 s. Details: [docs/native-asr.md](docs/native-asr.md), A5.
- **CUDA products on one input side by side** (backlog B31, slice P3 step 5): the new
  `TInferCudaBackend.EnqueueLinears` takes products on the same input. Where there are two
  or three, they all run on the tensor cores on x in half floats (`UseMmaHalf`, within the
  scratch of 32 MiB) and their blocks together reach the split budget (`MmaSplitBlocks`),
  the new kernel `gemmmmag` runs them in one launch, never split: the
  sums of each are those of the product alone, unsplit, bit for bit. Otherwise they run one
  after another as `EnqueueLinear` runs each. The CUDA forward pass of the decoder models
  gives it the queries, keys and values and the gate and up projections, as Vulkan records
  them side by side since P2 step 7. `MmaSideLaunches` counts the launches, `UseMmaSide`
  (`LAI_MMA_SIDE=0` in `llm-bench`) turns them off.

  RTX 5090, Qwen3-0.6B Q8_0, prefill in tokens/s, decode unchanged:

  | | pp512 | pp1024 | pp2048 | pp4096 |
  |---|---|---|---|---|
  | one after another | 46,110 | 55,870 | 52,380 | 45,740 |
  | side by side | 53,480 | 60,530 | 56,430 | 48,850 |

  The GPU time of pp2048 went from 39.9 to 32.5 ms.
- **Faster CUDA prefill products** (backlog B31, slice P3 step 4): `gemmmma` moved into the
  new module `tools/cuda/mma.cu`, built twice.
  - On compute capability 8 and newer it runs `mma.sync` m16n8k16 (`PTX_MMA80`), on 7.5 the
    m16n8k8 of before (`PTX_MMA`). `TInferCudaBackend.MmaK16` tells which one is loaded.
  - The activations are converted to half floats once per input by the new kernel `tohalf`
    and read so by `gemmmmah`: products on the same input one after another convert it once,
    with the same bits (`UseMmaHalf`, `MmaHalfConversions`; `LAI_MMA_HALF=0` in `llm-bench`
    and `linear-bench`).
  - The split budget `MmaSplitBlocks` is 256 blocks instead of 1024.
  - The new counter `TInferCuda.Ops`, one for the process, tells the backend whether any
    call could have written the input since.

  RTX 5090, Qwen3-0.6B Q8_0, prefill in tokens/s, decode unchanged:

  | | pp512 | pp1024 | pp2048 | pp4096 |
  |---|---|---|---|---|
  | before | 39,240 | 45,080 | 43,020 | 38,440 |
  | now | 45,410 | 54,920 | 51,700 | 45,240 |

  All products of 2048 rows took 24.1 ms before, 16.1 ms now.
- **The CUDA prefill attention on the tensor cores** (backlog B31, slice P3 step 3): the
  new kernel `attnmma` in `tools/cuda/ops.cu` is the CUDA form of `flashcm.comp`.
  - It uses `mma.sync` m16n8k8 with blocks of 64 queries and tiles of 32 keys.
  - The online softmax stays in registers, and the half-float weights feed P·V straight
    from the accumulator of S.
  - The value tile is permuted so that its stores avoid bank conflicts.

  `TQwen3Cuda` uses it for chunks of 16 rows or more on a half-float cache, without a
  sliding window, with a head of a multiple of 8 up to 128 values, and not for Gemma 4.
  Other cases keep the kernels they had. The settings are `UseMmaAttention`, `MmaSplitKeys`
  (256) and `MmaSplitGroups` (1024); `llm-bench` takes `LAI_MMA_ATTENTION=0`,
  `LAI_MMA_SPLIT_KEYS` and `LAI_MMA_SPLIT_GROUPS`.

  RTX 5090, Qwen3-0.6B Q8_0, prefill in tokens/s:

  | | pp512 | pp1024 | pp2048 | pp4096 |
  |---|---|---|---|---|
  | before | 35,210 | 35,540 | 27,340 | 18,420 |
  | with `attnmma` | 38,990 | 44,960 | 42,800 | 38,380 |

  The attention at pp2048 went from 36.3 to 8.0 + 1.3 ms of GPU time.
- **A GPU profile per kernel on CUDA** (backlog B31, slice P3 step 2):
  `TInferCuda.Profile` records a CUDA event right before and one right after every kernel,
  copy and graph launched outside a capture and sums the time between the two per kernel
  name whenever the host waits (`ProfileText`, `ProfileOf`, `ProfileNs`, `ProfileReset`;
  `HasEvents`: the event functions are optional; a failing event call turns the profile
  off instead of raising). `llm-bench` prints it with `LAI_CUDA_PROFILE=1`;
  `LAI_CUDA_GRAPHS=0` decodes without graphs. RTX 5090, Qwen3-0.6B Q8_0, pp2048: the
  prefill attention 36.3 of 70.3 ms of GPU time, the products 26.0, their partial sums 3.9.
  Without graphs the GPU runs out of work between the extra event records, and the time of
  each small decode kernel then includes its launch by the host.
- **The CUDA prefill products on the tensor cores** (backlog B31, slice P3 step 1): the new
  kernel `gemmmma` in `tools/cuda/linear.cu` computes products of 16 rows or more of Q8_0,
  Q4_0, Q5_0, Q5_1, Q4_K and Q6_K weights with `mma.sync` (half-float inputs, sums in
  float, as `gemm8.comp -DCOOPMAT` on Vulkan; F32 and MXFP4 stay on `gemm8`), loading the
  next step while the tensor cores add the current one, and splits the inputs of products
  with few blocks (`TInferCudaBackend.MmaSplitBlocks`, default 1024 blocks;
  `MmaSplitMinK`, 256 inputs), the partial sums summed by the new kernel `splitsum` in a
  fixed order. `TInferCudaBackend.UseMma` (default true) switches it, `LAI_MMA=0` in
  `llm-bench` and `linear-bench`. RTX 5090, Qwen3-0.6B Q8_0: all products of 512 rows
  14.91 -> 8.11 ms; prefill pp512/1024/2048/4096 23,980 / 26,480 / 21,200 / 15,350 ->
  35,630 / 35,940 / 27,370 / 18,400 tokens/s, decode unchanged. The results differ from
  `gemm8` within the tolerance of the matrix units (largest relative error 4.3e-4 in the
  tests); as there, a value that rounds past the largest half float (65504) becomes
  infinite. Without device memory for the 32 MiB of partial sums a product runs unsplit.
  `EInferCuda.CuResult` holds the result of the failed driver call.
- **The matrix units on GPUs whose default subgroups are not 32** (backlog B31, PR #6 by
  flydev): where a device runs shaders at another width by default but lets a compute
  pipeline require 32 (`VK_EXT_subgroup_size_control`; flydev's AMD RX 9060 XT: 64, 32 to 64), the
  pipelines on the matrix units now require 32 and the others keep the default.
  `TInferVulkan.CoopSubgroupSize` is their width, `CoopMaxSubgroups` the most subgroups in one
  of their work groups, checked by each kernel against its own count. Measured by flydev on
  the RX 9060 XT (Qwen3-0.6B Q8_0): pp512 4,277 -> 12,921, pp4096 2,534 -> 11,679 tokens/s;
  decode at depth 512 273.7 -> 261.9 tokens/s, cause open. Devices with subgroups of 32 by
  default are unchanged.
- **Speech recognition on the CPU** (`mormot.ai.asr`, `.asr.native`,
  `mormot.ai.infer.audio`, `.infer.model.qwen3asr`, `.infer.asr.qwen3`, demo
  `demos/asr/transcribe`; backlog B30, slices A0-A4 of
  [docs/native-asr.md](docs/native-asr.md)): Qwen3-ASR-0.6B from a WAV file or samples
  to text, 30 languages detected or forced, an optional context, long audio cut at quiet
  moments. The WAV reader is checked against soundfile, the resampler against
  `librosa.resample`, both log-mel front ends (Qwen3-ASR, Parakeet), the encoder and the
  text handling against transformers 5.19.0, the input gain against the `qwen-asr`
  package 0.0.6.
- **Split-K for the products on the matrix units of the GPU** (backlog B31, slice P2): a
  product on the matrix units (`gemm8.comp -DCOOPMAT`) of n work groups cuts its inputs
  into at most `TInferVulkanBackend.CmSplitGroups` div n ranges (a budget of 256 work groups; none
  above half the budget) of at least `CmSplitMinK` (256) inputs, only the last one
  shorter: one work group per tile and range, the partial sums in a
  scratch buffer of 32 MiB (made at the first split), summed with the bias by the new
  `tools/vk/splitsum.comp`. Before, a matrix of 1024 outputs at 512 rows ran in 64 work
  groups on the 170 multiprocessors of an RTX 5090, and its time grew with the inputs.
  `CmSplitLinears` counts the split products; `llm-bench` and `linear-bench` take
  `LAI_CM_SPLIT_GROUPS` (0: no split) and `LAI_CM_SPLIT_MIN_K`. The experts and matrices in
  parts are never split (their callers count their dispatches); the dispatch reserves of
  `TQwen3Vulkan` grew where their margin did not hold a second dispatch per product that
  may split. Without device memory for the scratch, split-K turns itself off. Qwen3-0.6B Q8_0 on the RTX 5090:
  pp512 41,100 -> 50,200, pp1024 53,600 -> 57,700, pp2048 50,100 -> 53,500, pp4096
  44,000 -> 46,400 tokens/s (llama.cpp b12977: 52,000 / 49,200 / 51,500 / 50,400); 1024 x
  3072 (outputs x inputs) at 512 rows 99 -> 37 µs, GPU time of pp512 11.3 -> 9.0 ms. `LinearSplitK` checks
  uneven ranges, ranges across K-quant blocks, partial tiles and the bias against the
  reference and against one dispatch, three split products sharing the scratch in one
  batch, and that a matrix in parts stays whole.
- **Prefill attention on the matrix units of the GPU** (backlog B31, slice P2):
  `tools/vk/flashcm.comp` computes the attention of 16 rows or more as flash attention on
  `VK_KHR_cooperative_matrix` - 64 queries per work group, tiles of 32 keys, Q·Kᵀ and P·V
  in half floats summed in floats, the softmax online in floats - on matrix units with
  subgroups of 32 (31,232 bytes of shared memory per work group), where the KV cache holds
  half floats (`KvF16`, the default; a cache of floats keeps the exact kernels) and the
  heads have a multiple of 16 values up to 128 and no attention scale of their own (not
  Gemma 4); layers with a sliding window keep `attention.comp`.
  `TQwen3Vulkan.UseFlashCm` (on where the device has it, `HasFlashCm`), `FlashCmRuns`,
  `FlashCmSplitRuns`, `FlashCmSplitKeys` (256) and `FlashCmSplitGroups` (1024) for its key
  ranges; `llm-bench` takes `LAI_FLASH_CM=0`, `LAI_FLASH_CM_SPLIT_KEYS` and
  `LAI_FLASH_CM_SPLIT_GROUPS`. Qwen3-0.6B Q8_0 on the RTX 5090: pp512 35,700 -> 41,100,
  pp1024 39,200 -> 53,600, pp2048 27,200 -> 50,100, pp4096 16,900 -> 44,000 tokens/s
  (llama.cpp b12977: 52,000 / 49,200 / 51,500 / 50,400); the attention of pp512 takes
  1.66 ms plus 0.34 ms to merge the ranges instead of 3.56 ms. `AttentionRangesMatchCpu`
  and `GptOssMatchesCpu` (its fixture `tiny-gpt-oss/narrow`: attention sinks) check that it
  ran exactly once per layer and chunk where it may, in one key range and in many;
  forcing `attention.comp` in its place, or ignoring the sinks in the shader, fails that.
  `Qwen3GgufMatchesCpu` runs the real model with and without the matrix units, flashcm.comp
  included.
- **Prefill on the matrix units of the GPU** (backlog B31, slice P1): `gemm8.comp` built
  with `-DCOOPMAT` computes the Linear products of 16 rows or more on
  `VK_KHR_cooperative_matrix` - tiles of 128 rows x 64 features, activations and dequantized
  weights as half floats, summed in floats - for Q8_0, Q4_0, Q5_0, Q5_1, Q4_K and Q6_K
  weights where `TInferVulkan.CoopMat` holds and the subgroups are 32 wide
  (`TInferVulkanBackend.UseCoopMat`, on by default there); F32 and MXFP4 weights stay on
  `gemm8.comp`. On the RTX 5090 Qwen3-0.6B Q8_0 pp512 rises from 16,220 to 23,700
  tokens/s (llama.cpp b12977: 51,843); the logits of a 160-token prompt keep their cosine
  against the CPU (0.99979 against 0.99979 without the units). `LinearMatchesReference`
  checks the kernel against the reference (largest relative error 4.3e-4, bound 2e-3) and
  which shapes ran on it (`CoopMatLinears`), `Qwen3GgufMatchesCpu` the real model; a wrong
  layout of B and a wrong store of whole tiles fail them. Half floats end at 65504: larger
  activations or weights become infinite on the units (see `UseCoopMat`).
- **Matrix units of the GPU are detected** (backlog B31, slice P0):
  `TInferVulkan.CoopMat` is true when the device offers `VK_KHR_cooperative_matrix` with
  half floats, the Vulkan memory model, pipelines that require full subgroups and a
  16x16x16 product f16 x f16 -> f32; the device is then created with these features, and
  `TInferVkPipeline.Create` takes `aFullSubgroups`. `CoopMatShapes`/`CoopMatText` list all
  products the driver reports, `llm-bench` prints the detection and their number,
  `LAI_VULKAN_COOPMAT=0` switches the detection off. Test `CoopMatProduct`
  (`tools/vk/coopmat16.comp`, one 16x16 tile) must match the CPU exactly; on the RTX 5090
  it does (FPC and Delphi 13), a shader with the wrong layout of B fails it. Nothing computes on the matrix
  units yet; that is slice P1.
- Test `SilentClientDisconnectIsReported`: a client that closes while the stream is silent
  is seen by polling `AsyncResponsePending()` alone, within a second (Linux 7-14 ms, Windows
  16 ms).

### Changed

- **Build lock and WSL snapshot for the bash build scripts** (`scripts/build-snapshot.sh`):
  one build/test run per checkout at a time (`flock`, waits up to `LAI_LOCK_WAIT` seconds
  and names the holder; unlocked where `flock` is missing, e.g. macOS); on `/mnt/<drive>` the Pascal sources are mirrored with `rsync` to
  `~/mormot2-ai-build` and built there, the programs are copied back to `bin/fpc`. Warm MCP
  suite run 5 s instead of 20 s. Without `rsync` or with `LAI_BUILD_IN_PLACE=1` the build
  stays in the checkout.

- **CUDA products check their buffers** (backlog B31, slice P3 step 5):
  `TInferCudaBackend.EnqueueLinear`, `EnqueueLinearAt`, `EnqueueLinears` and
  `EnqueueLinearIds` raise `EInferCuda` for an x or y smaller than the product or nil, for a
  y over x (`EnqueueLinearIds` and `EnqueueLinears`; the other two refused it before) and
  for a buffer of the weight cache (`DeviceWeight`) as y, before anything is uploaded or
  enqueued; a product also refuses a y over its own weights or bias (weights of
  `EnqueueLinearAt` in a buffer of the caller's that is also y) before it is enqueued;
  `EnqueueLinearIds` does not check its raw addresses of weights, bias and ids against y. No
  model does either.
- **A CUDA product into its own input is refused** (backlog B31, slice P3 step 4):
  `TInferCudaBackend.EnqueueLinear` and `EnqueueLinearAt` raise `EInferCuda` when y overlaps
  x, before anything is uploaded or enqueued (as `RecordProduct` on Vulkan); the blocks of
  one product would overwrite inputs that others still read. No model does it.
- **`addnorm.comp` on two columns per invocation** (backlog B31, slice P2): half as many
  invocations per row (64, 256 or 512 instead of 128, 512 or 1024), each adding, norming and
  writing two neighbouring columns - the `-DXHALF` build packs its own pair without barriers,
  and the work groups of a prefill fit the GPU more at once; with an even column count (every
  model) the loops run without a check per pair. RTX 5090, Qwen3-0.6B Q8_0: `addnorm.comp`
  0.563 -> 0.337 ms in pp512, pp512 57,800 -> 59,640, pp1024 64,150 -> 65,350, pp2048
  58,950 -> 60,180, pp4096 50,230 -> 51,230 tokens/s; decode unchanged. The norm sums its
  squares in another order, so the logits change in their last bits. `SPV_ADDNORM512/1024`
  are now `SPV_ADDNORM256/512` (their work-group sizes).

- **Fewer split products on the matrix units, and the sums of the O and down projections
  folded into the norm after them** (backlog B31, slice P2): products recorded side by side
  (Q, K and V; gate and up) share the split-K budget
  (`TInferVulkanBackend.CmSideGroups`, `CmGroups`), so Q, K and V of 512 rows fill the GPU
  together without input ranges; the O and down projections leave their partial sums to
  `addnorm.comp`, which adds them in the order of `splitsum.comp`
  (`TInferVulkanBackend.RecordLinearParts`, `TQwen3Vulkan.FoldSplitSums`,
  `LAI_FOLD_SUMS=0` in `llm-bench`). `splitsum.comp` runs once instead of 140 times at
  pp512. RTX 5090, Qwen3-0.6B Q8_0: pp512 53,800 -> 58,020, pp1024 62,880 -> 64,420,
  pp2048 58,010 -> 59,440, pp4096 49,590 -> 50,680 tokens/s (llama.cpp b12977: 52,000 /
  49,200 / 51,500 / 50,400). The logits change in their last bits (another order of the
  sums). `Qwen3GgufMatchesCpu` checks Q, K and V of mixed types too (K as floats: off the
  matrix units, so no shared budget; 84 instead of 56 split products at 1024 rows).
- **The kernels that make the inputs of the products on the matrix units write them in
  half floats too** (backlog B31, slice P2): `addnorm.comp` (the norms before the attention
  and the feed-forward block), `swiglu.comp` and `attnmerge.comp` (the merge of the key
  ranges, the input of the O projection) have `-DXHALF` builds that also store their
  output into the scratch of `tohalf.comp`, the same conversion - so `tohalf.comp` no
  longer runs for these inputs. `TInferVulkanBackend.HalfInputOf(x, ...)` gives the scratch
  where the next products on x will read half floats, `HalfInputWritten` tells them it holds x,
  `CmHalfFills` counts these inputs; `TQwen3Vulkan.FuseHalfInputs` (on with the matrix
  units), `LAI_FUSE_HALF=0` in `llm-bench`. Qwen3-0.6B: 111 of 112 conversions of a prompt
  replaced (left: the norm before layer 0), logits the same bit for bit. RTX 5090,
  Qwen3-0.6B Q8_0: pp512 51,850 -> 53,770, pp1024 61,060 -> 62,870, pp2048 56,220 -> 57,850,
  pp4096 48,370 -> 49,520 tokens/s (llama.cpp b12977: 52,000 / 49,200 / 51,500 / 50,400);
  GPU time of pp512 8.73 -> 8.30 ms.

- **Activations once in half floats for the products on the matrix units** (backlog B31,
  slice P2): the new `tools/vk/tohalf.comp` converts an input once into a scratch of 32
  MiB, and `gemm8.comp -DCOOPMAT -DXHALF` reads it - instead of every work group converting
  its tiles in every product on that input (Q / K / V, gate / up). Products on the same
  input with no other operation in between share the conversion
  (`TInferVulkan.BatchOps`; `BatchBarrier` before a new input, while earlier products may
  still read the old one). Both builds store activations and weights into shared memory 8
  half floats at a time, with the same conversion: on the RTX 5090 the sums are the same
  bit for bit (with the same split-K ranges). A product may not write its own input.
  `TInferVulkanBackend.UseCmHalf` (on with the matrix units), `CmHalfMaxBytes`,
  `CmHalfConversions`; `LAI_CM_HALF=0` in `llm-bench` and `linear-bench`; the dispatch
  reserves of `TQwen3Vulkan` grew by one per converted input. RTX 5090, Qwen3-0.6B Q8_0:
  pp512 50,290 -> 51,590, pp1024 57,800 -> 60,750, pp2048 53,740 -> 56,160, pp4096 46,690 ->
  47,980 tokens/s (llama.cpp b12977: 52,000 / 49,200 / 51,500 / 50,400); 3072 x 1024
  (outputs x inputs) at 512 rows 43.0 -> 36.3 µs. `LinearHalfActivations` checks the sums,
  the counted conversions and their reuse within a batch.

- **32 x 32 per subgroup in the products on the matrix units** (backlog B31, slice P2):
  `gemm8.comp -DCOOPMAT` lays its 8 subgroups out 4 x 2 over the tile of 128 rows x 64
  features (new macro `WN`, `GEMM_CM_WN`), each subgroup 2 x 2 blocks of 16 - two A and two
  B loads from shared memory for four products instead of one and four. RTX 5090,
  Qwen3-0.6B Q8_0: 2048 x 1024 (outputs x inputs) at 512 rows 28.3 -> 27.0 µs, pp512
  +0.4 % (50,310 tokens/s), pp2048 +0.9 % (54,150); each 16 x 16 block is summed in the same order as before.

- **The GPU prefill takes chunks of up to 1024 tokens instead of 256** (backlog B31, slice
  P2): a matrix product of 256 rows took about as long as one of 512, so pp512 paid every
  product twice. `Qwen3VulkanChunkRows` and `Qwen3CudaChunkRows` hold the limit (fewer rows
  where a dispatch or a binding would be too large, as before; all the logits of a chunk
  within 256 MiB on Vulkan too); `llm-bench` takes
  `LAI_CHUNK_ROWS`, `linear-bench` measures prefill shapes with `LAI_ROWS` (and
  `LAI_COOPMAT`). Qwen3-0.6B Q8_0 on the RTX 5090, 256 -> 1024 rows: Vulkan pp512 23,600 ->
  35,700, pp1024 20,900 -> 39,200, pp2048 16,800 -> 27,200 tokens/s; CUDA pp512 15,100 ->
  24,000, pp1024 14,200 -> 26,400, pp2048 12,600 -> 21,300; on the M5 Pro (MoltenVK) pp1024
  2,780 -> 3,190. The tests keep chunks of 256 to cover their borders;
  `TinyQwen3MatchesCpu` compares one chunk of 300 rows with two.

- `tests/test.net.asyncstream.pas` asserts what it only measured before, now that mORMot2
  fixed both Linux findings (#870, #871): `AsyncResponseEnd` returns within a second with
  unread data, and every start attempted inside `Request()` is answered `acrBackpressure`.
  The test needs mORMot2 81b1ef8f0 or later.

### Fixed

- **A client that closes silently is reported again** (B35, fixed in mORMot2):
  `TTestAsyncStream.SilentClientDisconnectIsReported` failed since the mORMot2 commit
  `3c648f2a3`, which pauses the reads of a connection during `HTTP_ASYNCRESPONSE`, so that
  only a write found the closed client. Reported as synopse/mORMot2#985, fixed with
  synopse/mORMot2#988 (merged 2026-12-25). Against mORMot2 `f37bd386e` (2.4.18976) the class
  passes with 332 of 332 assertions on FPC 3.2.4 (Linux aarch64), Delphi 13 (Win64) and
  Delphi 7 (Win32).

- **Half floats of `addnorm` (`-DXHALF`) match `tohalf.comp` on the RX 9060 XT** (B31; PR #7
  by flydev): one value of 4096 in check #15 of `HalfWritingKernelsMatchPlain`, a float
  exactly halfway between two half floats, came out as the other neighbour. Each half float
  is now converted from the bits of its float or'ed with a zero known only at run time
  (`p.splits >> 31`), so from the value as stored in `y`; only the three `SPV_ADDNORM*_XH`
  constants change (rebuilt with glslang 15.1.0, the plain builds are byte for byte the
  same). The test prints the first differing values. Checked on the RX 9060 XT (Delphi 13,
  FPC 3.2.3) by flydev, on the RTX 5090 (FPC 3.2.2 and Delphi 13, 63 assertions in the
  check) and the M5 Pro (MoltenVK, no matrix units there, so no assertion in that check).

- **Parakeet writes digits** (B30, B4): `TParakeetText` dropped every added token of
  `tokenizer.json`, the digits 0 to 9 among them (added tokens there, not special), so
  "15 mm" came out as " mm". Now only the control tokens (special, or reading `<...>`)
  give no text; found with the `de_long` reference of Parakeet Ultra.
- **A KV cache no longer grows during a short decode** (B32; found with flydev's
  comparison against llama.cpp b12977, see
  [native-inference.md](docs/native-inference.md#comparison-with-llamacpp-b12977-2026-12-14)):
  a new cache is laid out for at least `DECODER_MIN_CACHE` (256) tokens instead of 64, on
  the CPU, Vulkan and CUDA alike (`DecoderCacheRows`). On a device every growth allocates
  new buffers for every layer and copies the rows: 128 tokens decoded after a one-token
  prompt grew the cache twice; on the RTX 5090 (Vulkan, Qwen3-0.6B Q8_0) they now take
  about 18 ms less (494 instead of 461 tokens/s). New `TDecoderContext.Reserve` lays the
  cache out for a known prompt and answer at once, `TDecoderContext.Capacity` reports its
  size; `llm-bench` reserves prompt + new tokens.

- `ChatStructured` (`mormot.ai.llm.structured`) and several tests and demos kept a
  `PDocVariantData` into the variant returned by a function (`_Json`, `_JsonFast`,
  `_JsonFastFloat`, `GetValueOrNull`) and used it in later statements, after that
  temporary value could already be gone. The parsed value now lives in a local variable,
  or `GetAsDocVariantSafe` points into the owning document
  ([#5](https://github.com/landrix/mORMot2-ai/issues/5), reported with an access
  violation in `TTestMcpCore.InputRequiredRoundTrip` under FPC 3.2.5).
- FPC 3.2.4 warnings about uninitialised managed function results in
  `mormot.ai.llm.native` and two test units.

## Releases

- [0.1.0](docs/changelog/0.1.0.md) - 2026-12-06

[Unreleased]: https://github.com/landrix/mORMot2-ai/compare/v0.1.0...HEAD
