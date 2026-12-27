# DESIGN — `mormot.ai.*`

## Goal

A mORMot-native AI extension. First use case: **landrix as an MCP server** —
it provides tools/resources that an external agent (e.g. Claude Desktop)
calls via the Model Context Protocol. Long term: a Synopse contribution.

## Current state (phases A·B·C·D complete)

The MCP server is **adopted** (mORMot-licensed) instead of built from scratch — base:
flydev-fr/mormot2-extensions, renamed to `mormot.ai.*` (commit pin: see
`UPSTREAM_BASE`). Built on top of it: the spec upgrade to **MCP 2026-07-28**
(phase C, stateless — see below) and the clean-room LLM client (phase D:
OpenAI wire + Anthropic driver, agent/tool loop, embeddings/RAG, agentic RAG,
vision). Build **+ all tests + all demos green** (aarch64-linux/FPC 3.2.2):
**892 assertions** MCP suite + **361 assertions** LLM suite. Open is the
layering/the merge/the backend binding (phase E, see [CONCEPT.md](CONCEPT.md)).

## Architecture (adopted)

```
mormot.ai.mcp         Core: types, auth context, IMcpTool/IMcpResource,
                      RTTI schema generation, JSON-RPC 2.0 processor,
                      TMcpToolBase<T: record>, TMcpServer (registry + dispatch:
                      server/discover, tools/list, tools/call, resources/*)
mormot.ai.mcp.server  Transports: HTTP (THttpAsyncServer), Streamable HTTP
mormot.ai.mcp.stdio   stdio transport (line-based JSON-RPC, worker thread)
mormot.ai.mcp.tools   Example tool parameter records
```

Core API: `TMcpServer.RegisterTool(IMcpTool)` / `RegisterResource`,
`Start`/`Stop`/`IsActive`, `ExecuteRequest(json)` and `PreflightRequest` (validates
without dispatching and returns the HTTP status that an HTTP transport has to
send). Tools implement `IMcpTool` or inherit `TMcpToolBase<T: record>` — the
**input schema is generated via RTTI from the typed record** (no
hand-written JSON schema).

## Protocol: MCP 2026-07-28 (stateless), only this revision

The revision has **removed** the `initialize` handshake and the protocol sessions.
Consequences that shape the whole implementation:

- **Every** request carries its own protocol version and client capabilities in
  `params._meta` — there is no connection state from which they could follow.
  If they are missing, the request is invalid (`-32602`); a foreign version results in
  `-32022` together with a list of the supported versions.
- `server/discover` replaces `initialize` as the entry RPC (MUST be implemented).
- Every result carries `resultType` and `_meta.serverInfo` (`FinalizeResult`).
- **Pagination** on all lists (`tools/list`, `resources/list`, `prompts/list`):
  `cursor` in, `nextCursor` out, page size via `ListPageSize` (0 = off).
  The cursor is **keyset-based** (it names the last *name* delivered,
  not an index) and wrapped in base64uri — an index cursor would skip entries
  as soon as the registry changes between two pages. That is why the lists
  are **sorted**: a dictionary enumeration is not a defined order,
  and a cursor over it delivers duplicates and gaps.
  An **empty** cursor string is **valid** according to the spec (presence decides,
  not the value); a forged one results in `-32602`.
- **Prompts**: `prompts/list` (paginated + cacheable) and `prompts/get`, which as a
  third method may return an `InputRequiredResult`. `IMcpPrompt` renders
  either a full result object or a bare `messages` array (the
  server wraps it). Optional fields (`title`, `arguments`) are
  **omitted** instead of being sent empty.
- **Resource templates**: `resources/templates/list` (paginated + cacheable)
  publishes RFC 6570 templates (`file:///{path}`). A template is never
  read — it tells the client which URIs it may build; the concrete URI then
  goes to `resources/read`. **Limit:** `resources/read` resolves exclusively by an
  **exact** registry hit; an expanded `file:///src/main.pas`
  results in `-32602` unless exactly this URI is also registered. A
  matcher/resolver hook is still missing — so only publish templates if
  the URIs they describe really exist as resources.
- **Completion**: `completion/complete` for prompt and template arguments.
  Whoever wants to deliver suggestions additionally implements `IMcpCompletable` —
  whoever does not gets an empty `values` list instead of an error (having nothing
  to suggest is not a failure). The **limit of 100 is enforced by the
  server**, not by the handler: an implementation that returns more is
  truncated and `hasMore` is set, instead of putting an overlong response
  on the wire.
- **Caching hints are mandatory** on `server/discover`, `tools/list`, `prompts/list`,
  `resources/list`, `resources/templates/list` and `resources/read`: `ttlMs` (≥ 0)
  and `cacheScope`. Configurable on the
  `TMcpServer` — **separately for lists and read** (`ListCacheTtlMs`/`ListCacheScope`
  vs. `ReadCacheTtlMs`/`ReadCacheScope`), so that a cacheable tool list does not
  force releasing resource **contents** to shared proxies as well. The scope
  is an **enum** (`TMcpCacheScope`), not a string: that way a typo cannot produce a
  successful but spec-invalid response, and a server reconfigured at runtime
  cannot tear apart a reference-counted field under parallel requests.
  **Defaults are deliberately conservative**: `ttlMs = 0` (stale immediately) and
  `cacheScope = private`. Reason: the registry can change at any time via
  `RegisterTool` and until `subscriptions/listen` there is no
  invalidation signal; and `public` explicitly allows shared proxies, according to the spec,
  to serve a response to other callers **across authorization contexts**. `cacheScope` is a
  cache hint, **never** an access control.
- **`subscriptions/listen`** replaces the GET stream and `resources/subscribe`: a
  long-lived POST response stream that delivers only the notification types that the
  client requested in the filter (whitelist — the server may not send anything else).
  The first message is the acknowledgement, every message carries
  `_meta.subscriptionId` (= id of the listen request). On a **server-side**
  abort two messages go out: first `notifications/cancelled` with `requestId` + reason
  (the cancellation page makes this a **MUST**, and it is the only permitted
  occasion for this notification), then the empty result for the listen request, which
  closes it (**SHOULD** according to the subscriptions page). If the **client** closes the
  stream, that is itself the cancellation message and gets no response.
  `RegisterTool`/`RegisterResource` trigger the
  list_changed notifications themselves, which is why `server/discover` reports
  `listChanged`/`subscribe` — the announcement matches the behavior.
  **Only the Streamable HTTP transport** can do this; stdio and the plain
  HTTP transport answer with `-32601` instead of an empty success response.
  A host that mounts `ExecuteRequest` on its own, non-streaming route
  switches the announcement off with
  `Processor.AdvertiseListNotifications := false` (issue #2): the
  capability objects stay, only `listChanged`/`subscribe` are dropped.
  Two limits are set deliberately: `MaxSubscriptions` (default 8), because every
  open stream holds a worker thread, and `MCP_SUBSCRIPTION_MAX_PENDING`
  (256) per stream — a client that cannot keep up is dropped instead of letting
  memory grow. `Stop` aborts all streams **before** it shuts down the
  HTTP server: its shutdown waits only for a limited time for workers
  and then cleans up by force.
- **MRTR (Multi Round-Trip Requests)** replaces the server-initiated requests of the
  old revisions: if a handler needs more input, it throws `EMcpInputRequired`
  and the server answers with `resultType: "input_required"` together with `inputRequests`
  (map of server-assigned keys → `elicitation/create`/`sampling/createMessage`/
  `roots/list`) and/or `requestState`. The client collects the input and **repeats
  the original request** with `inputResponses` + `requestState` — both sit directly
  in `params`, **not** in `_meta`. Handlers receive the retry fields via
  `IMcpInteractiveTool`/`IMcpInteractiveResource` (optional; whoever does not
  implement them is called unchanged via `Execute`/`Read`).
  The server centrally enforces what the spec forbids the server: only on
  `tools/call`/`resources/read`, at least one of `inputRequests`/`requestState`,
  only the three permitted request methods, and **no** request for a capability
  that the client has not declared. Their absence results in `-32021` **with
  `data.requiredCapabilities`** (the spec explicitly demands the list — a
  free-text message cannot be evaluated by a client) and **HTTP 400**. This status
  is the only one that the preflight **cannot** decide: whether a capability
  is needed only shows in the handler. That is why the Streamable transport
  executes a request **without** an `OnStreamCall` hook first and fixes the status afterwards
  (`McpHttpStatus`); only with a hook does the SSE head have to go out beforehand, because the hook
  may send intermediate events.
  An interim result carries **no** caching hints (the spec demands them only on
  `complete`), and a retry is never marked `public`/reusable — the
  response is by definition shaped by exactly this caller. What counts is the
  **presence** of the retry fields, not their content: `VarIsVoid()` considers an empty
  object empty, a value check would let `inputResponses:{}` pass as shareable.
  Both fields are type-checked (`-32602`) — a `requestState` as a number would otherwise
  silently become a string that this server never issued.
  `requestState` is **attacker-controlled**: the server passes it through raw (only
  the handler knows what it encoded) and offers `TMcpRequestStateCodec` for it —
  HMAC-SHA256 over a payload that also signs principal, request binding and deadline,
  i.e. exactly the three replay defenses that the spec demands.
- **Validation decides the HTTP status, and does so before streaming**:
  `PreflightRequest` checks envelope, `_meta` and method existence. Rejected
  requests go out as buffered JSON with **400** (or **404** for `-32601`),
  never as an SSE stream. An `OnStreamCall` hook therefore sees only already
  validated requests. What the preflight cannot know (`-32021`, see above),
  `McpHttpStatus` decides on the finished response — without a hook the SSE head only goes out
  afterwards. **With** a hook it stays at `200`, because the hook may send
  intermediate events beforehand; that is the deliberate price of streaming.
- **Authorization (OAuth 2.1 resource server)** — the server is **exclusively** a
  resource server: OAuth flow, PKCE, redirects and client registration are the business of the
  authorization server and the client, **not** ours. (The earlier note "RFC 9207 /
  Client ID Metadata Documents / issuer binding" in CONCEPT.md was a mistake — those are
  client/AS duties.) Our four duties:
  1. **RFC 9728 Protected Resource Metadata** (MUST) under the well-known path. Note:
     RFC 9728 **inserts** the segment between host and path — `https://host/mcp`
     publishes under `https://host/.well-known/oauth-protected-resource/mcp`, not
     the other way round. Both forms (path + root) are routed, because clients try both.
     The document MUST name at least one `authorization_servers` entry; `Start`
     rejects a configuration without one, while that is still a developer error.
  2. **Validate the token before anything is processed** — in both HTTP transports
     before the body. The check itself is done by `IMcpTokenVerifier`: the **only** seam
     where a deployment docks on. The submodule knows no keys, no JWKS, no
     user store and so stays landrix-free.
  3. **Audience** (MUST): accept only tokens that are issued for **this** resource.
     A token for another service results in **401**, not 403 — it is not too weak
     here, it does not belong here at all. A verifier without a set `AuthResource`
     is a start error: without a canonical URI the check is undefined, and "accept everything"
     would be the only unacceptable interpretation.
  4. **Challenges**: 401/403/400 with `WWW-Authenticate` (`resource_metadata`, for
     a missing scope additionally `error="insufficient_scope"` + **all** required scopes in
     **one** challenge — requesting them incrementally costs one authorization
     round trip each). A handler triggers this via `EMcpInsufficientScope`; the transport
     turns it into 403 together with the challenge, instead of letting the exception into the worker.
  The verified `TMcpAuthContext` is **passed through to `ExecuteRequest`** and
  reaches the handler — otherwise the whole seam would be decorative. Auth configuration is
  **startup configuration**: `TokenVerifier`/`AuthResource`/`ScopesSupported` are locked after
  `Start`, because swapping them under running requests is a data race that no
  lock makes sensible. A `subscriptions/listen` stream easily outlives a token —
  it ends itself as soon as `ExpiresUnix` is reached.
  **Without a verifier the server stays open** (auth is `OPTIONAL` according to the spec), and
  `ExecuteRequest` itself is deliberately unprotected: authorization is transport-bound,
  stdio SHOULD **not** use it according to the spec, and an in-process caller holds the
  server object anyway. Whoever builds a **new** transport must call `Authorize` there.
- Streamable HTTP: **POST only** (GET/DELETE → 405), no batching, no
  resumability (`Last-Event-ID`), no `Mcp-Session-Id`; the standard headers
  `MCP-Protocol-Version`/`Mcp-Method`/`Mcp-Name` are mandatory and are checked against the
  body (`-32020` + 400). The check itself lives as a free function
  `McpValidateRequestHeaders` in the **core unit**, not in the transport: whoever mounts the
  server as a route on a foreign HTTP host (as Landrix does) has to enforce
  the same contract — otherwise the route would be a second entrance through which
  the stricter transport could be bypassed.

Older, handshake-based revisions are **not** served (greenfield: what the
spec removes is deleted here, not deactivated).

## Transports

stdio · HTTP · **Streamable HTTP** · in-process (`ExecuteRequest` directly).
The legacy HTTP+SSE transport was **deleted** with 2026-07-28 (the spec lists it
as *Deprecated*). The production transport relevant for landrix (behind Caddy)
is **Streamable HTTP**.

## Clean-room policy (binding)

Applies to the **future, self-built** parts (above all `mormot.ai.llm`) — not
to the adopted, mORMot-licensed MCP server.

- Self-built parts are implemented **clean-room** against the **official sources**:
  - MCP spec — https://modelcontextprotocol.io
  - JSON-RPC 2.0 — https://www.jsonrpc.org/specification
  - the respective provider API documentation
- **No foreign source code is taken over.** The internal process/provenance
  documentation (partition wall) is kept separately and **not checked in**.
- Reason: legally clean and fit to be accepted as a mORMot contribution.

## Build & test

```bash
# in WSL (native aarch64), from the repo root:
bash shared/delphi/landrixai/scripts/run-fpc-tests.sh   # lib + tests
bash shared/delphi/landrixai/scripts/build-demo.sh      # all demos
```
Wiring like the backend: mORMot unit/static paths from
`shared/delphi/libs/_git_Synopse2`; build output under `bin/` (gitignored).

## Test policy

The tests use mORMot's **`TSynTests`** (not FPCUnit) — fitting the
contribution goal. Two runners:
- `tests/mcp.tests.lpr` — MCP suite (core + transports + Streamable),
  **560 assertions** green; `scripts/run-fpc-tests.sh`.
- `tests/llm.tests.lpr` — LLM suite (SSE, client, agent, agent MCP, **Anthropic**,
  structured, RAG, RAG tool, vision), **273 assertions** green;
  `scripts/run-fpc-llm-tests.sh`.

Add new tests in the matching runner.

## Roadmap

- **Phase A** ✓ — flydev MCP server adopted, `mormot.ai.*`, build/tests/demos green.
- **Phase B** ✓ — the registry carries a real consumer: landrix docks its
  tools on via `TMcpServer.RegisterTool` and provides the token verifier
  (`IMcpTokenVerifier`) via the `mormot.ai.mcp` auth context. The binding
  lives outside this repo (`backend/src/landrix.server.ai.*`, docs:
  [Feature-MCP-Auth.md](../../../docs/Feature-MCP-Auth.md)) — exactly the separation
  that CONCEPT §7 demands.
  **Deviation from the plan:** "auth via the backend's existing mORMot auth" did
  not hold up. The spec demands an **OAuth 2.1 resource server** from the MCP server
  (RFC 9728 metadata, audience binding, validation before any processing) — a
  home-made bearer scheme would not have been found by any client. The consumer therefore provides
  a real resource server. Without a verifier the core stays **open** (auth is `OPTIONAL` according to the
  spec, see "Auth" above) — it is closed as soon as one is set.
- **Phase C** ✓ — MCP spec to **2026-07-28** (stateless): `initialize`, sessions,
  batching, SSE resumability and the HTTP+SSE transport are **deleted**;
  `server/discover` + per-request `_meta` take their place. See "Protocol"
  above. (The interim state 2025-11-25 with version negotiation is thereby obsolete.)
- **Phase D** ✓ — clean-room LLM client (`mormot.ai.llm.*`): provider drivers +
  agent/tool-calling loop + embeddings/RAG + second provider (Anthropic) +
  vision. Fully built, review-hardened, **273 assertions** green
  (`llm.tests.lpr`); streaming/tool loop/RAG/vision verified live. Details below.
- **Phase E** (open) — layering/merge/backend binding, see
  **[CONCEPT.md](CONCEPT.md)** (single source of truth for the open points) and
  "Open points" further below.

### Phase D in detail — architecture decisions:
  - **Canonical wire = OpenAI Chat Completions** (lingua franca): one
    OpenAI wire client + provider config (base URL/auth/model) covers OpenAI,
    LiteLLM and Ollama compat; native adapters only where the wire really differs.
  - **Hybrid JSON**: typed records (`mormot.ai.llm.types`) as the API surface,
    wire mapping/parsing via `TDocVariantData` (provider tolerance).
  - **Streaming first**: the only real risk was clarified first. Verified from
    the source text: `THttpSocket.GetBody(DestStream)` writes **every transfer chunk
    live** into the passed `OutStream` (mormot.net.http.pas) — a custom
    `TStream` (`TLlmSseStream` in `mormot.ai.llm.sse`) parses the `data:` events
    incrementally. Caveat: **do not** offer any content encoding (gzip) for the stream request,
    otherwise GetBody throws.
  - **Callback = method pointer (`of object`)**, NOT `reference to`/closures —
    FPC 3.2.2 does not know the modeswitches `functionreferences`/`anonymousfunctions`
    (only from 3.3.1).
  - **State**: fully built + review-hardened, **273 assertions** green
    (`llm.tests`, `scripts/run-fpc-llm-tests.sh`). Building blocks:
    - `mormot.ai.llm.types` — provider-neutral records.
    - `mormot.ai.llm.sse` — `TLlmSseStream` (streaming parser; whole/1-byte/tool-call).
    - `mormot.ai.llm` — `ILlmClient`/`TLlmClient` (`ChatComplete` + `ChatStream`)
      over `THttpClientSocket`; free functions `OpenAIChatRequestJson` /
      `ParseOpenAIChatResponse` (tested hermetically).
    - `mormot.ai.llm.openai` — provider configs `OpenAIConfig`/`OllamaConfig`/
      `LiteLLMConfig`/`OpenAIResponsesConfig`.
    - `mormot.ai.llm.responses` — `TResponsesClient` for the OpenAI Responses wire
      (stateless; free functions `ResponsesRequestJson` / `ParseResponsesResponse`,
      `TResponsesSseStream`; `CreateRaw`/`StreamRaw` for a body as written).
    - `mormot.ai.agent` — `ILlmToolbox` (tool-source-agnostic seam) +
      `TLlmCallbackToolbox` + `TLlmAgent` (tool-calling loop: offer tools →
      execute `tool_calls` → feed `role:tool` back → until an answer, with a
      `MaxIterations` guard).
    - `mormot.ai.agent.mcp` — `TLlmMcpToolbox`: `ILlmToolbox` over a
      `TMcpServer` (JSON-RPC `tools/list`/`tools/call` in-process). With it,
      an agent directly drives the tools that an MCP server exposes — the same
      RTTI schema generator at both ends (the suite's closing piece).
    - `mormot.ai.llm.structured` — typed output: `ChatStructured(client, req,
      TypeInfo(TRec), out rec)` generates the JSON schema from the record
      (`TMcpSchemaGenerator`, the same machinery as MCP tool input), sets
      `response_format: json_schema` and loads the answer via `RecordLoadJson` into
      the record. `ResponseFormat` field in `TLlmChatRequest` + demo
      `demos/llm/llm-structured.lpr`. **Live**: extracting an invoice from German text against
      Ollama (`german-text-3.1`) → typed record.
    - **DoS cap**: optional `MaxResponseBytes` in `TLlmProviderConfig` wraps
      the stream `OutStream` with `TLimitedStreamWriter` (mORMot-native, caps the
      *cumulative* response — a complement to the per-chunk `MaxHttpChunkSize`).
    - Demos `demos/llm/llm-chat.lpr` (streaming) + `llm-agent.lpr` (tool loop).
    - **Verified live against Ollama (172.16.122.3)**: (a) token streaming
      end to end (`gemma3:12b`): `TLlmClient → THttpClientSocket → GetBody (live
      chunks) → TLlmSseStream → OnDelta`; (b) tool-calling loop
      (`german-text-3.1`): the model calls `get_weather`, the agent executes it, the model
      answers from the tool result.
    - **Review-hardened** (landrix-code-review, 8 findings fixed + tests):
      `AddOrUpdateFrom` instead of the duplicating `AddFrom`; SSE `Flush` for a last
      event without a trailing `\n`; `RawBody` for readable non-SSE error bodies;
      leak-/double-free-safe `ChatStream` (TLimitedStreamWriter cannot throw at
      Position=Size=0) + connect guard; MCP `isError` pass-through;
      `IsValidJson` guard for tool args; `content` omitted instead of `""` for
      assistant tool-only messages. **95 assertions** green (incl. structured output).
    - `mormot.ai.embeddings` — `IEmbedder` (backend-neutral) + `TProviderEmbedder`
      (OpenAI wire `/embeddings`). Client extended by `Embeddings(model, input[])` +
      `ParseOpenAIEmbeddings` (connect parameterized by endpoint). Demo
      `demos/llm/llm-embed.lpr`. **Live**: text-embedding-3-small (1536d),
      cos(Hund,Katze)=0.59 vs cos(Hund,Auto)=0.25. **104 assertions** green.
  - **RAG (in progress, backend FPC Linux+Windows)**: feasibility confirmed — mORMot's
    **static SQLite exports `sqlite3_load_extension`** (mormot.db.raw.sqlite3.static.pas:1047)
    + `enable_load_extension`, so mORMot's own SQLite can load the extensions
    `vec0`/`lembed0` (FPC, Linux+Windows). Plan: `IEmbedder` (provider ✓ /
    local `TLembedEmbedder` via `select lembed(...)` open) + `IVectorStore`
    (sqlite-vec `vec0` KNN) + chunking + `TLlmRag` (ingest/query→grounding prompt→
    ChatComplete). Conceptually based on [landrix/sqlite-vec-for-Delphi]
    (sqlite-vec + sqlite-lembed + sqlite-vector, GGUF e.g. BGE-M3).
    **Foundation proven** (spike `demos/rag/rag-spike.lpr`, FPC/WSL aarch64 green):
    vec0+lembed0 loaded into mORMot's SQLite (`db_config(SQLITE_DBCONFIG_ENABLE_LOAD_EXTENSION)`
    + `load_extension`), GGUF model registered, German text embedded locally,
    vec0 KNN semantically correct — offline. Binaries/models in `vendor/sqlite-ext/`
    + `vendor/models/` (gitignored; aarch64-linux + win64 + all-MiniLM/bge-m3 present).
    - **Units built + review-hardened**: `mormot.ai.vectorstore` (loader
      `Enable/LoadSqliteExtension`, `IVectorStore`/`TVec0Store`, `TLembedEmbedder`
      as a local `IEmbedder`, blob helpers) + `mormot.ai.rag` (`ChunkText`
      word-aligned/UTF-8-safe, `TLlmRag` ingest/query→grounding→ChatComplete
      with citations). Provider `Embeddings` in the client (`/embeddings` +
      `ParseOpenAIEmbeddings`) + `mormot.ai.embeddings.TProviderEmbedder`. Demo
      `demos/rag/rag-chat.lpr` **live**: local lembed retrieval + OpenAI answer,
      grounded + cited. Chunking/blob hermetic.
      Review fixes: embedder pins store lifetime; dim/topK guards; add
      transactional; embed throws on an empty result; injection delimiter; empty-store
      early return.
  - **Agentic RAG** ✓ (`mormot.ai.rag.tool`): `TRagSearchTool` =
    `TMcpToolBase<TRagSearchParams>` exposes retrieval as the **`search_docs`** MCP tool
    — the same tool for external MCP clients **and** for the in-process agent (via
    the existing `TLlmMcpToolbox` bridge, no new toolbox wiring). The agent
    decides itself **when** it retrieves, and answers with citations only from the
    hits. Demo `demos/rag/rag-agent.lpr` **live** (refined query → retrieval).
  - **Anthropic driver** ✓ (`mormot.ai.llm.anthropic`, `TAnthropicClient`): native
    Messages API adapter behind the same `ILlmClient` seam — `system` top-level,
    `max_tokens` mandatory, tools via `input_schema`/`tool_use`/`tool_result`,
    `x-api-key`+`anthropic-version`, event-typed SSE (`TAnthropicSseStream`:
    message_start/content_block_delta/message_delta/message_stop/**error**). Parallel
    tool results are bundled into **one** user message with several `tool_result` blocks;
    `input_tokens` from `message_start` fills `TotalTokens`. Test hermetic
    (no key/network). **Live** (`claude-opus-4-8`): tool loop `get_weather` → grounded
    answer.
  - **Vision/multimodal** ✓: `TLlmMessage.Images` (`TLlmImage` source/media type/data;
    `LlmImageBase64`/`LlmImageUrl`/`LlmImageMessage`) — both wires serialize
    (OpenAI `image_url` incl. base64 `data:` URI, Anthropic `image` block with
    typed `source`); empty `MediaType` → default `image/png`. Demo
    `demos/llm/llm-vision.lpr` provider-agnostic (`VISION_PROVIDER=openai|anthropic`).
    **Live** against `gpt-4o-mini` **and** `claude-opus-4-8` (both recognize the same
    inline base64 circle).
  - **Open points** (roadmap → see [CONCEPT.md §6](CONCEPT.md), consolidated there):
    1. **x86_64-linux `.so`** of `vec0`/`lembed0` ✓ **present + runtime-verified**
       (all 4 arch builds present; vec0 `v0.1.10-alpha.4` + lembed0 checked against mORMot's static
       SQLite — aarch64 native + x86_64 in the amd64 container via
       `scripts/x64-ext-verify.sh`). Remainder: wiring into the Docker image.
    2. **Interface/impl split** of the VectorStore/embedder units (CONCEPT §3) ✓
       **implemented** — `vectorstore`(+`.sqlitevec`) / `embeddings`(+`embed.provider`/
       `embed.lembed`); the engine is SQLite-free, demos green. Remainder = pgvector (Point 3).
    3. **Merge** with the parallel `mormot.ai.*` repo (CONCEPT §4): align
       namespaces (SSE → `mormot.ai.http.sse`, chunking → `mormot.ai.chunk`), split up
       RAG, pgvector as a second `IVectorStore` backend.
    4. Define **memory/session interfaces** (layer A), implement the backend binding
       (layer B) — see
       [docs/Feature-LandrixAI-Agent.md](../../../docs/Feature-LandrixAI-Agent.md).
    5. **Anthropic remaining surface** ✓ **done**: structured output via
       `output_config.format` (the adapter translates the neutral `ResponseFormat` +
       injects `additionalProperties:false`) and Anthropic **streaming** — both
       verified **live** against `claude-opus-4-8`; `llm-structured`/`llm-chat` now
       provider-agnostic (`LLM_PROVIDER`).
    6. **MCP transport production readiness** (critical review, CONCEPT §6): the
       real auth resolver was the last remaining point and is redeemed with **phase B**
       — the consumer sets an `IMcpTokenVerifier` (OAuth 2.1 resource
       server). Without it the core stays open (spec: `OPTIONAL`); with it every
       request that is not accepted is rejected before dispatch.
       Sessions/legacy SSE are **deleted** with 2026-07-28 (which removes
       session expiry, UAF surface and hardening of the legacy transport); concurrency
       is now covered by `ConcurrentPosts` (4 parallel clients + keep-alive reuse).
       Still open are TVec0Store/lembed real tests + RAG atomic rollback (they need the
       sqlite-vec runtime).
    7. **MCP features after phase 1+2**: `CacheableResult` (`ttlMs`/`cacheScope`),
       `subscriptions/listen`, **MRTR**, **auth** (OAuth resource server),
       **pagination** and **prompts** are **built** (see the protocol section
       above); `-32021` is triggered by the MRTR capability gate, the
       `tools/list` order is now deterministic (sorted — a prerequisite
       of pagination, not cosmetics); `resources/templates/list` and
       `completion/complete` are built as well. **Also built since 2026-08-01**
       (the earlier remaining list): `x-mcp-header`, extensions framework,
       JSON Schema 2020-12 rules, OTel `_meta` keys, progress notifications and
       the **template resolver** — details below under "Remaining protocol gaps closed".
       **Logging notifications are deliberately NOT built**: `notifications/message`
       is *deprecated* in 2026-07-28 ("New implementations **SHOULD NOT** adopt
       it"), and [CONCEPT.md §6](CONCEPT.md) already decided this with "Roots / Sampling /
       Logging (deprecated) — do not even build". The
       earlier mention as an open gap was a documentation error.

### Remaining protocol gaps closed (2026-08-01, MCP **829** assertions green)

The list remaining after the 2026-07-28 rework, each built against the spec text:

- **OTel `_meta` keys** — `traceparent`/`tracestate`/`baggage` are the only
  reserved keys **without** a prefix (an explicit exception to the naming rule) and live
  as `TMcpTraceContext` in `TMcpCallContext`, so that a handler passes them on to downstream
  services. **A value with control characters is discarded**, not
  passed on: a handler that writes it into an outgoing header would otherwise carry
  a CRLF injection along. A non-string is ignored instead of stringified.
- **Extensions framework** — `TMcpServer.RegisterExtension`, delivered in
  `server/discover` under `capabilities.extensions`; **omitted** if nothing
  is registered. `McpIsValidExtensionId` enforces the prefix that is **mandatory**
  for extension identifiers (unlike an ordinary `_meta` key); an
  invalid ID **throws** instead of being silently ignored. Reverse direction:
  `McpClientSupportsExtension` reads `_meta.clientCapabilities.extensions` — per
  request, because there is no handshake to remember it from.
- **Progress notifications** — `progressToken` (string|integer, otherwise no opt-in) is
  read, `TMcpCallContext.Progress` is **always** set, so that no handler needs
  a nil check. The monotonicity duty ("MUST increase") is **enforced on the
  server side**: a repeated or smaller value is discarded instead of sent.
  The transport passes in a **lazy** sink that writes the SSE head only at the first
  report — a handler that stays silent thereby keeps the full choice of status
  (the 400 of `-32021`, the 403+`WWW-Authenticate` of a scope rejection).
- **`x-mcp-header`** — author side `TMcpToolBase<T>.MirrorToHeader`, check side
  `McpCollectHeaderParams` + validation against the body (`-32020` + 400, via
  `McpValidateRequestHeaders` — core unit, not transport, see above).
  All constraints of the spec are enforced: token syntax (RFC 9110 `1*tchar`), only
  `string`/`integer`/`boolean` (**no `number`**), unique case-insensitively, and
  **statically reachable** — an annotation under `items`/`oneOf`/`$ref` makes the
  tool definition invalid and is not silently ignored. Integers are compared
  **numerically**, the `=?base64?…?=` sentinel is decoded beforehand.
- **JSON Schema 2020-12** — `McpCheckSchema`, applied **once at `RegisterTool`**
  instead of on every `tools/list`. **No keywords are restricted any more** (the
  revision deliberately opened up `inputSchema`/`outputSchema`); what is checked is what a
  *server* owes: no `$ref` into the network (the consumer would not be allowed to
  resolve it anyway) and limits for depth/subschema count (`SchemaMaxDepth` 32,
  `SchemaMaxNodes` 4096) against DoS on the counterpart's validator.
- **Template resolver** — new add-on `IMcpExpandableResourceTemplate`:
  `resources/read` falls back from the exact registry hit to template matching.
  `McpMatchUriTemplate` handles RFC 6570 **level 1**; operator forms (`{+var}`,
  `{#var}`, `{var*}`, …) make a template **unmatchable** instead of half understood — a
  guessed operator would otherwise resolve to the *wrong* resource. The last variable
  is greedy (otherwise `file:///{path}` could never match a real file URI). A
  template **without** the add-on remains pure advertising and keeps answering `-32602`.

**Not built, on purpose:** logging notifications (`notifications/message`) — see
the note above; deprecated in this revision and deselected in CONCEPT.md §6.

### Review hardening (critical review, fixed — build + tests green)

Findings from a critical review worked off (verified: MCP **202** + LLM **256**
assertions, all 15 demos build):
- **JSON-RPC robust**: `ParseRequest` validates `jsonrpc:"2.0"` + params type;
  `ExecuteRequest` catches **every** exception (not only `ESynException`) and maps to
  correct codes (−32600 Invalid Request / −32601 Method Not Found / −32603 Internal) —
  a tool exception can no longer tear down the HTTP worker.
- **Auth honest**: `IsAuthenticated` is **fail-closed** (identity comes only from a
  real auth resolver, never from the transport).
  > The earlier session findings (Streamable UAF across lock boundaries, thread safety and
  > leak of the legacy SSE session map) are **moot** with the switch to 2026-07-28:
  > protocol sessions and the SSE transport were deleted, not repaired.
- **RAG ingestion strict + atomic**: exact vector count enforced (otherwise an error);
  `IVectorStore.AddBatch` commits a document in **one** transaction (no
  partial index).
- **build-demo.sh** builds **all** demos again (before only 5 MCP demos despite "ALL DEMOS
  OK"); **demo hardening**: the Streamable demo binds loopback, `ask_claude` only via
  `MCP_ENABLE_ASK_CLAUDE=1` (new `BindAddress` property on the transport).

### Review hardening round 2 (after the 2026-07-28 rework, MCP **402** assertions green)

Multi-angle review of the rework (5 Claude angles + Codex as a second reader from a different model family):

- **HTTP status always came as 200**: the deferral writes the SSE head before the
  result exists. Now `TMcpServer.PreflightRequest` decides **before** streaming
  and the transport answers buffered with 400/404 (spec: MUST).
- **`OnStreamCall` bypassed the entire validation**: a hook that returned `true` got
  unchecked requests (no `_meta`, no version) and answered without `resultType`/
  `serverInfo`. Now the preflight runs before it and `FinalizeResponseJson` after it.
- **`McpRequestParams` appended a second `_meta`** if the caller already had one
  (`TDocVariantData` allows duplicates, lookups only see the first) → the server
  rejected its own client request as incomplete. Now a real merge.
- **`-32602` instead of `-32603`** for an unknown tool / unknown resource / missing
  name (`EMcpInvalidParams`); `-32002` no longer exists in this revision.
- **Sentinel `=?base64?…?=` case-sensitive** (spec: MUST be exactly lowercase) — otherwise
  a legitimate name that looks like the sentinel would be silently rewritten.
- **`FinalizeResult` silently discarded non-object payloads** → empty success response instead of an
  error; now an exception. Duplicate keys excluded via `AddOrUpdateValue`.
- **Bootstrapping**: every `_meta` rejection now names the supported version — a
  first-contact client otherwise cannot learn it anywhere (`server/discover` itself needs
  valid `_meta`).
- **Empty 400 avoided**: an array body/missing `method` also returns a JSON-RPC
  error, otherwise the spec's compatibility probe reads "legacy server" and falls back to
  the removed handshake.
- **Test gaps**: `GetAndDeleteReturn405` never sent DELETE; new `HeaderValidationFailures`
  (9 `-32020` cases incl. sentinel upper/lower case), `ProtocolErrorsUseHttpStatus`
  (404/400/array body/no stream on rejection), `ConcurrentPosts` (concurrency +
  keep-alive after a stream), `RequestParamsMergeExistingMeta`, `ResultMustBeAnObject`,
  `PreflightDecidesHttpStatus`. Test helpers now use `McpRequestParams` instead of a
  second, diverging copy of the `_meta` rules.
- **Demos**: `tools/call`/`resources/read` carried no `_meta` (so they ran into `-32602`,
  but reported "SUCCESS"); curl examples lacked the mandatory headers; the DELETE
  example and the banner "2025-03-26" were outdated. The `jsonrpc` demo was missing from
  `build-demo.sh` and was never built.
- **Delphi artifacts removed**: `.dproj`/`.groupproj` deleted (the project group
  still referenced the deleted SSE demo), `.dpr` → `.lpr`. The repo is FPC-only.

### Review hardening round 3 (MRTR, MCP **483** assertions green)

Two Claude angles + Codex on the MRTR diff. The core finding runs through all three:
**everything that the preflight cannot decide had been left unhandled.**

- **`-32021` came as HTTP 200** and **without `data.requiredCapabilities`** — both
  MUST rules. It is the only status case that the preflight cannot see (whether a
  capability is missing only shows in the handler). Now `McpHttpStatus` derives the status from the
  **finished response**; the Streamable transport therefore executes first without a hook and
  writes the head afterwards, the plain HTTP transport sets the status likewise.
- **`OnStreamCall` bypassed the MRTR rules** — the same class as in round 2, for the third
  time: `FinalizeHookResponse` hard-stamped `complete` (so a hook could not answer a round
  trip at all: the client would get a "finished" result with `requestState`, which
  it never looks at) and did not know the retry fields. It now gets the **request body**
  instead of just the method name and derives both itself.
- **`VarIsVoid` considers an empty object empty**: `inputResponses: {}` thus counted as
  "not present" and the personalized response would have been cacheable as `public`.
  Now the **presence** of the field decides (`HasInputResponses`/`HasRequestState`).
- **Retry fields without type check**: `requestState: 42` silently became `"42"`.
  Both fields are now type-checked (`-32602`).
- **`inputRequests` as an array slipped through as "requestState-only"** and was silently
  discarded → the client would have retried forever without the expected input. Only a
  truly absent value now counts as absent.
- **`McpInputRequest` accepted `params: null`** — the server would have produced
  a message that its own parser rejects.
- **Own follow-up error**: the type check made `CallContext` throwing, but it sat
  **outside** the `try` in `ExecuteRequest` — the exception would have escaped into the
  HTTP worker. (Angle A had noted the spot as an observation and discarded it for lack of
  a throwing path; the fix created exactly this path.)

### Review hardening round 4 (auth/resource server, MCP **560** assertions green)

Two Claude angles + Codex. The most severe finding came from **all three independently**:

- **The verified auth context never reached the handler.** Both transports checked
  the token and threw the result away; `ExecuteRequest` internally built itself a
  fail-closed context. So every tool saw an unauthenticated caller for **every** valid token —
  the whole seam was decorative, and `Scopes`/`Issuer`
  arrived nowhere. `ExecuteRequest` now accepts the context; the
  Streamable path resolves it again before the deferral, because it does not
  survive the hand-off.
- **The well-known URL was constructed wrongly**: RFC 9728 **inserts** the segment between
  host and path (`https://host/.well-known/oauth-protected-resource/mcp`), we
  appended it. Every client would have run into a 404 — and without metadata it
  does not find the authorization server. Our own test had cemented the error.
- **`authorization_servers` was missing** — according to the spec a MUST with at least one entry.
  `Start` now rejects a configuration without one, while that is still a developer error.
- **The scope gate was structurally unreachable**: `mtrInsufficientScope`, the
  `aScope` parameter and `McpScopeSatisfied` existed, but no path led there.
  New: `EMcpInsufficientScope` from the handler → 403 + challenge with **all** needed
  scopes at once.
- **A `subscriptions/listen` stream kept running indefinitely after the one-time check**
  — even if the token had long expired. The stream now ends itself
  as soon as `TMcpAuthContext.ExpiresUnix` is reached.
- **CORS would have locked out every browser client**: `Authorization` was not allowed
  (preflight fails) and `WWW-Authenticate` was not exposed (the challenge is unreadable
  for JavaScript). A protected server would have been unusable from the browser.
- **Swapping the verifier at runtime** was a data race (interface read + AddRef is not
  atomic) — my own comment claimed this was covered. Auth is now
  startup configuration and locked after `Start`.
- **The `:` scope hierarchy is a convention, not an OAuth rule** (Codex): where `admin`
  and `admin:delete` are independent, the first would silently grant the second. An exact
  check can now be requested.

### Review hardening round 5 (whole-system review, MCP **852** assertions green)

Four P1 from the Landrix review 2026-08 (own finders + Codex, adversarially verified).
The unit `ai-mcp` was the only surface that accepts foreign requests from the network and
had not been covered by any review until then.

- **Uninitialized pointer, reachable from the network.** `ExecuteToolCall` only wrapped the
  name check in `if _Safe(aParams, doc)`; the two-argument overload assigns its
  `out` pointer **only** on the success path (mORMot marks this itself with `{%H-}`), the
  `GetValueOrDefault(arguments)` one line below was outside. Reachable via a
  **notification** (`tools/call` without `id` and without `params`): `Preflight` skips both
  guards that would otherwise catch a non-object `params` when `id` is
  missing. As a result, foreign stack content was read as `TDocVariantData` and a value from it was **copied** — with
  garbage `VType` a refcount access to a wild address. The project already knew the
  error and had fixed it at the sister spot `GetPrompt`, including a comment;
  `ExecuteToolCall` and `ExecuteResourceRead` had been overlooked in the fix. Both now use
  the one-argument form.
- **`RecordLoadJson` result discarded, record not zeroed.** `TMcpToolBase<T>.Execute`
  ignored the return value and ran `ExecuteTyped` even if the arguments
  could not be parsed. `jpoClearValues` is in **neither** of the two
  default option sets, and the compiler initializes only the *managed* fields — so every
  simple field carried stack garbage into the tool. Now: `RecordZero` beforehand, return value
  evaluated, `-32602` on failure to parse (arguments that the tool cannot read are
  wrong input, not silent defaults).
- **`OnStreamCall` got no auth context.** A hook that returns `true` replaces the
  entire authorized dispatch including scope check and 403 path — but could not
  authorize at all: the type carried no context, the emitter holds only the transport, and a
  "current caller" on the transport would be racy under `THttpAsyncServer`. `TMcpStreamCall`
  now carries `aAuthCtx` (**breaking change**, deliberately now, while the extension is young). With that, the same rule applies to the hook as to every transport: whoever dispatches
  authorizes.
- **Docs promised fail-closed, the code was (spec-conformantly) open.** `README`/`SECURITY`
  claimed "without a verifier every request is rejected"; `AuthorizeToken` returns `mtrValid` without a
  verifier, because auth is `OPTIONAL` according to the spec (stdio even SHOULD not
  use it). `DESIGN.md` contradicted itself there — the "Auth" section said it
  correctly, two retrospective passages incorrectly. The path to the error is real: whoever believes the docs
  wires up no verifier and runs a Streamable HTTP server that executes `tools/call`
  anonymously. The **docs** were corrected, not the behavior.

The review of the fixes (two Claude angles + Codex) moved two of them again:

- **The argument rejection was first a `-32602` — that was against the spec.** The spec
  divides `tools/call` errors into two classes and explicitly puts "input validation errors"
  on the `isError` side, because that is the half from which a model can correct itself
  (`server/tools.mdx:760-783`); `-32602` is reserved there for an unknown tool name or
  a broken `CallToolRequest` envelope — and `arguments` is untyped in this envelope,
  so a violation of the **tool** `inputSchema` is not an envelope violation. Now
  `isError:true` with an explanatory text, the same form as the empty-query rejection of the
  RAG tool. (`schema.mdx` carries an older example with `-32602` for exactly this case —
  the two places contradict each other; we follow the more specific prose section.)
- **The deferred hand-off discarded the response of its own second token check**
  (`server.pas:521`, found by Codex). The Streamable path asks twice — preflight, then
  at the hand-off, because the context does not survive it — and the second response **can
  turn out differently**: expired, revoked, a verifier with a backend connection. Its result was
  ignored, the request continued with the nulled context that `AuthorizeToken` leaves behind on every
  rejection — **anonymous on a server that has auth switched on**, answered
  with 200 instead of 401. Now the second response is evaluated and rejected with an RFC 6750 challenge.
  The same class of error as the two points above: an auth result that
  is thrown away.

Remaining open (no fix, because feature instead of bugfix): the `inputSchema` generated from the
record declares all fields as `required`, **this is enforced nowhere** — an
`arguments` without a required field parses cleanly into default values. Codex reported it again, the
original finding mentions it as a cross reference (`:1994`). A real schema validation
against the published schema should be built as a separate step.

Taken along, because it is the same code spot:

- **The notification branch threw away the resolved context** (`server.pas`): token
  checked, then dispatched via the one-argument overload — the only path, while
  `:379`, the deferred SSE path and `StreamDeferredResponse` pass the identity through.
  The effect direction was fail-closed (identity is lost, rights do not arise), hence P2.
- **The test gate did not rebuild changed `src/` units.** While running counterproofs
  it turned out that `run-fpc-tests.sh` could have a fix removed without any test turning red — FPC
  did not recognize the changed `.pas` next to the existing `.ppu`, only a change
  under `tests/` triggered the rebuild. A gate that ignores source changes proves
  fixes that are not in. Both test scripts now throw away their own `.ppu` beforehand
  (the mORMot2 cache stays). That is the reason why in this section every
  counterproof counts: before, it would have proven nothing.

Counterproofs (fix removed individually, the test must turn red): for the argument rejection,
the notification context and the second token check **it holds**. For the
uninitialized pointer **not**: the AV is caught by the `try/except` in `ExecuteRequest`
and the response of a notification is discarded anyway, FPC does not warn for
`out` parameters. The evidence there is static (mORMot's own `{%H-}`, the
identical fix at the sister spot); the test only secures the behavior against
regression — whoever touches this spot cannot rely on it.

### Review hardening round 5b (the P2s/cleanups of the same unit, MCP **892** assertions green)

- **`fExtensions` without a lock** (`mcp.pas:2197`): `RegisterExtension` mutates, `HandleDiscover`
  reads and **copies** per request on a 32-thread pool. Deliberately **not** solved via
  `CheckNotStarted` like the sister setters — registering after `Start` is
  documented and used by the suite; taking a capability away to save a lock
  would be the wrong trade. Now a `TLightLock` around both accesses.
- **`AddFile` built a content block that the schema does not know** (`mcp.pas:4970`): flat
  `type:resource` + `data` + `fileName`, without the nested `resource` object that
  `EmbeddedResource` **requires** and without `uri`. `data` belongs to image/audio, `fileName`
  to nothing at all. Now `EmbeddedResource` → `BlobResourceContents { uri; mimeType; blob }`.
  The `uri` carries **only the base name** (`file:///name.pdf`) — giving the caller the
  server's directory layout is not part of delivering a file.
  The test encoded the flat form and thereby cemented the defect; it was updated along.
- **A throwing verifier answered the caller with its own error message**
  (`server.pas:704`): `AuthorizeToken` was in a `try` at none of the three call sites.
  mORMot renders class name + message into the 500 body, so a DB-backed verifier passed
  its SQLite error text on to an **unauthenticated** caller; on the
  deferred path the exception additionally escaped into `OnRead`, which has no handler of its own.
  It is now caught **in the core**, around the `VerifyToken` call — one place instead of three,
  and only the boundary to foreign code, so that the intentional wiring error
  ("verifier without AuthResource") remains hard. Result: `mtrInvalid` (whoever could not
  answer has authorized nobody), reason as `sllWarning` into the **local** log.
- **`subscriptions/listen` was capped only globally** (`server.pas:995`): eight slots, each
  holds an HTTP worker — a single principal could occupy all eight and deny everyone else
  the method. New: `MaxSubscriptionsPerPrincipal` (default 4, counted against
  `TMcpAuthContext.UserID`; unauthenticated callers share the `''` bucket, because without a verifier they
  **are** not distinguishable) and `MaxSubscriptionSeconds` (default 3600). The second
  limit was missing entirely: the expiry check only applies if a verifier reports an expiry — on
  an open server never, and the attacker did not even have to authenticate.
- **`EMcpInsufficientScope` went out as `-32600`** (`mcp.pas:4145`), the code for a broken
  request object. Not moved into `-32020..-32099`: this sub-range is "defined
  exclusively by the MCP specification" and we may **not** emit anything from it that it
  does not define (`basic/index.mdx:118-128`) — and it defines nothing for scope, because it
  regulates that at the HTTP level. So to where the spec wants application-defined codes:
  outside the reserved range (`:153-155`), `-31001`. In addition `error.data.
  requiredScopes` — on stdio there is no `WWW-Authenticate` header that could carry them.
- **DEL passed the OTel filter** (`mcp.pas:3440`): everything `< 0x20` was discarded, but
  0x7F is neither `VCHAR` nor `obs-text` according to RFC 9110 — JSON forbids only `< 0x20`, so it
  got through and a forwarding handler built an invalid header field.

**The `required` schema is now honest — and is enforced** (`mcp.pas:1994`). The
generator listed **every** RTTI property as `required`, nothing was enforced: a
missing argument parsed into its zero and the tool computed with a number that nobody
had sent. Both directions wrong, and the strict half was visible from the outside —
clients SHOULD validate against `inputSchema` (`server/tools.mdx:799-801`) and thereby rejected
calls that this server would have accepted. RTTI knows no optional marker, so the tool
itself names it: `MarkOptional([...])` at wiring time, checked against the real field names
(a typo blows up immediately, not only as a permanently rejected call). What is not marked
this way is in the schema **and** is checked; the rejection is an `isError`, for the
same reason as in round 5. Both production tools in the consumer repo were
affected and were updated along — their own descriptions had long promised the argument-less
call ("Leave query empty…", "Without arguments…").

Counterproofs run for: per-principal cap, throwing verifier, argument refusal, the
scope code and the second token check. For the lock (`fExtensions`) **none** — a
race test would be unreliable and would report green where it proves nothing; the fix is
structurally justified.

### Review hardening round 6 (LLM client, agent, SSE, RAG — MCP **892** + LLM **361** green)

The twelve findings of the unit `ai-llm`. The P1 stood on its own; the six P2s shared a
pattern that the report itself named: **the naive fix is almost always a regression** —
for one of them this is now also proven (see below).

**P1: Embedding vectors were falsified by orders of magnitude on German Windows.**
`_Json` parses floating point into `currency` and stores everything that does not fit there as
**text**. When reading into a `single` this goes through the RTL, and `PrepareFloatStr`
**deletes every character that equals `DefaultFormatSettings.ThousandSeparator`** — on
German Windows the **dot**. `-0.0069619063` becomes `-69619064`. Silently, without an exception,
straight into the vector store and the RAG index. The test sets the separator itself, so it
proves this on the Linux gate as well; without the fix it returns exactly the three values that the report
had predicted.

**And the same trap lay in twelve further places** — the report had seen only one.
Everywhere where foreign JSON is parsed and **serialized again**, a float went out as a
**string**:

- `anthropic.pas` response parser → `ToJson` of the `input` block: the arguments that the model
  itself had chosen reached the tool as `"threshold":"0.12345678"`. We misquoted the
  model to its own tool.
- Tool schemas and `response_format` in both request builders and in `structured.pas`: a
  constant like `"minimum":0.12345678` went out as a string — an invalid JSON schema
  that a provider rightly rejects.
- `agent.mcp.pas`: the `inputSchema` of an MCP tool is re-serialized and handed to the model
  as its contract; the arguments go the other way to a real MCP server, which validates
  against exactly this schema.
- `mcp.pas`/`mcp.server.pas` for consistency: there **no data error arises** (the
  typed path converts back via mORMot's own, locale-independent parser — checked with
  a probe), but a tool that reads the raw variant or mirrors it into
  `structuredContent` sees a string where its schema says `number`.

The rule is now without exception: **foreign JSON → `_JsonFastFloat`**.

The six P2s:

- **2xx response parsers were fail-open.** Invalid JSON → `_Json` returns `false`, `_Safe`
  returns `DocVariantDataFake`, whose `dvoReturnNullForUnknownProperty` reads every field as
  null — an empty response came out, without anything throwing anywhere. The agent loop
  takes that for "the model has answered" and ends in iteration 1 with empty content; the
  iteration cap does not apply, because the loop is left **regularly**. Both parsers
  now check root type and required fields and recognize a provider error object even on
  2xx. The embeddings consumer drew this line long ago ("fail loudly instead of returning an
  empty vector"); the chat path was the last unprotected one.
- **Truncated streams counted as complete.** The `Done` flag existed, but was checked
  in neither of the two clients. `ChatStream` returns nothing — so the caller could not
  check it itself either. Both now throw on 2xx without a terminal event, and the
  in-band error handling of the Anthropic branch is mirrored onto OpenAI (`fStreamError` now sits
  in the base class for this). **Limitation:** the `raise` itself is not tested —
  this suite would need an HTTP server for that, which it does not have; what is tested is
  the detection basis (`Done` stays false, `StreamError` is filled).
- **Schema-violating responses counted as a successful extraction.** `{}` parses without error, a
  wrapper object loses its content to `jpoIgnoreUnknownProperty` — and because
  `jpoClearValues` is missing, the record stayed untouched. `ChatStructured` now zeroes
  beforehand, demands a JSON object with **all** fields declared as `required` and leaves
  nothing standing on `false`. It thereby enforces the same promise that it
  publishes in the request — the other half of the schema hardening from round 5b.
- **`Extra` overwrote the transport mode.** `AddOrUpdateFrom` overwrites keys of the same
  name, and `Extra` is merged **after** `stream`. `ChatComplete` with
  `Extra.stream=true` parsed an SSE body as JSON (empty response, HTTP 200, no
  exception); `ChatStream` with `Extra.stream=false` fired **not a single** callback.
  Not "merge Extra first" — that would break that `Extra` may override `model`, which is
  tested. The mode is set again **after** the merge, deleted for Anthropic
  (this wire otherwise omits `stream`). The dead `TLlmChatRequest.Stream` field is removed:
  it was the third apparent adjusting screw, none of which had any effect.
- **Parallel tool calls were lost in streaming.** Only slot 0 was read, although the
  own delta model carries the slots and the Anthropic parser uses them correctly. The naive
  loop would have been a regression — **and this is now proven**: with it as a counterproof
  the text doubles and the usage is counted twice. Correct are separate deltas for
  slot 2..n that carry **only** the tool fields.
- **`TVec0Store` did not serialize its transactions.** `TSqlDataBase` locks per
  statement, but holds nothing across a transaction, and the direct
  `Prepare`/`Bind`/`Step` calls bypass even that. Two writers would interleave:
  `TransactionBegin` rolls back every foreign open transaction, and `rowid` comes from
  `LastInsertRowID` — **per connection**, not per statement. All four write paths now run
  under `fDB.Lock` (reentrant, the inner locking stays valid); readers stay
  unlocked, SQLite serializes those itself.

Cleanups: the `fRaw` buffer is now really capped (the comment claimed "bounded in
size" while nothing limited it — `MaxResponseBytes` is opt-in and **no** factory sets
it); `additionalProperties` is replaced in strict mode instead of duplicated; the only
German-language user output of the library is English and can be
overridden via `NoAnswerText`; and an empty question goes into the same deterministic miss branch that
`Ingest` and the RAG tool have long had (no `raise` — `Query` deliberately does not throw on a miss).

**And again a gate finding:** the vectorstore test skipped itself silently, because
`SQLITE_EXT_DIR` was not set — although the vec0 extension is in the repo. It reported
"1 assertion passed" in the process, so it looked like a run. The same class as the missing rebuild from
round 5: a gate that checks less than it could, and does not say so. The script now finds the
extension itself — the test runs with **10** assertions and thereby also covers the
lock rework above.


**The review of the fixes yielded six findings of its own** (two Claude angles + Codex) —
five of them in what this round newly built. The tightenings were too coarse in three
places:

- **A provider error was recognized by the KEY, not by the value.** `GetValueIndex('error')`
  only checks whether the name occurs. A server with a fixed response struct (Go, Rust, anything
  statically typed) serializes `"error":null` in the **success case** — and in **every**
  stream chunk. Every valid response of such a server would have been discarded, with an empty
  error message; every one of its streams would have failed at the first delta. The counterproof shows
  exactly that. `LlmProviderError` now decides on the value and lives in `llm.types`, because the
  SSE unit sits below the client and needs it as well.
- **The envelope checks were too shallow.** `{"choices":[{}]}` and `{"choices":[null]}`
  survive a pure count check and yield exactly the empty response that the guard was
  supposed to prevent; on the Anthropic side `"content":null` got through an existence check.
  Both now look one level deeper.
- **`ChatStructured` had no way out.** The generated schema declares every field
  `required`, and the new check thereby demanded them all too — a record with a
  really optional field (middle name, address line 2) would have become unusable, every
  otherwise correct extraction discarded. `aOptional` is now the same way out that MCP tools
  have with `MarkOptional`, and the published schema follows it: we do not advertise a
  stricter contract than we enforce.

In addition three that are older than this round:

- **The lock was drawn too narrowly — and the reasoning for it was wrong.** I had noted
  that readers needed none, "SQLite serializes those itself". That only holds under
  `SQLITE_CONFIG_SERIALIZED`. mORMot initializes with `SQLITE_CONFIG_MULTITHREAD`, and its
  own header says what that means: "application is responsible for serializing access to
  database connections and prepared statements — as is the case with our TSqlDatabase and
  its explicit Lock/LockJson/UnLock". `Search`, `Count` and `RowIdOfKey` now run under
  the same lock. (Codex)
- **The `fRaw` cap capped the wrong copy.** `fBuf` collects every chunk until an LF
  arrives — an endless line let it grow without limit, and `MaxResponseBytes` is opt-in.
  A line over 4 MB is now considered broken. (Codex)
- **Both truncations cut at the byte boundary** and could thereby split a UTF-8 character
  — the text ends up in exception messages, logs and JSON error bodies.
  `Utf8TruncatedLength` cuts at the codepoint boundary.

What the review **checked and found clean**, with evidence: the balance of the new
`try/finally` scaffolding on all paths, the reentrancy of `TOSLock`, that no reference to
the removed `Stream` field is left, that `_JsonFastFloat` leaves integers untouched
(only values with a dot/exponent go into the double branch), the initialization of
`moreCalls` on all paths, and that none of the new tests runs empty.

**Not covered remains the reader lock:** the vectorstore test is purely sequential, a
concurrency test would be unreliable here. The evidence is mORMot's own header promise,
not a green test run.

### Type check of the tool arguments (2026-10, MCP **992** green, FPC and Delphi 13)

Since round 5b `required` was enforced, but the **types** of the `inputSchema` were not.
`RecordLoadJson` converts deliberately tolerantly — `0.5` became 0, `"5"` became 5, and a
`4294967297` overflowed to 1 in a 32-bit field. The client silently got a different result
instead of an error from which a model can learn. Now `TMcpToolBase<T>.Execute` checks every
**sent** argument before loading (`InvalidArguments`, today `CheckArguments`, → `TMcpSchemaGenerator.ArgumentTypeError`)
and rejects deviations as `isError` with field names and the expected type.

The way there was instructive, because three versions failed on mORMot's peculiarities:

- **Deciding by parser identifier** was wrong: `char` runs under `ptByte`/`ptWord`,
  custom serializers keep their identifier, the loader also reads enumerations as numbers,
  `RawJson` takes any JSON. **By RTTI kind** was too broad: `TTimeLog`/`TUnixTime` are
  `Int64` aliases with an ISO text form, and `RegisterCustomSerializerFunction` leaves no
  trace. What holds is a **positive list by `TypeInfo` identity** — only
  the standard types themselves are checked; every custom type remains the loader's business.
- **`2.0` as an integer** is only correct as long as the value is written back exactly: `Execute`
  re-serializes the arguments before loading. Currency (up to four decimal places) is
  exact; a double (`2e9`) comes back in exponent form and is read from its first digits.
  So: integer or integral currency, never double. The same for currency fields,
  there additionally within the currency range — a larger integer would overflow when scaling by 10000.
- **`ShortInt`/`SmallInt`** are loaded unsigned by mORMot (`GetCardinal`): `-1` becomes 0. They
  stay unchecked and publish no range that promises anything else —
  upstream candidate for mORMot.

Unknown arguments remain **deliberately tolerated** (unchanged since round 5b). The schema
now carries `minimum`/`maximum` for integers and no `type` any more for `RawJson` — **only**
in the tool `inputSchema`; the `ChatStructured` path to LLM providers stays unchanged, because their
strict modes reject both and nothing would be enforced there.

Counterproofs: check removed → 23 assertions red; currency branch removed → the `2.0` case red.
Tested via the **real** parser path (`ExecRawArgs`): the old test helper `Exec` parses and
rewrites the request and had already turned `2.0` into a `2` — the claim "`2.0` is
fine" initially held only in the test. Codex found this in the third of four rounds,
the Claude review afterwards the `ChatStructured` side effect and the emptied-out
loader regression test.

### Complete parse of the client bodies (2026-10, MCP **1012** green, FPC and Delphi 13)

`InitJson` only checks whether the text **begins** with a valid value: `{"jsonrpc":"2.0",…}garbage`
passed as a request, and the parser stops at an embedded `#0`. New is
`McpInitJsonComplete` (`mormot.ai.mcp`): after the value only whitespace is allowed. Every control character
except TAB/LF/CR makes the text invalid (RFC 8259); mORMot's parser stops at `#0` and skips
`#1..#31` like whitespace. On failure the document is cleared, but initialized beforehand: callers
usually pass a never-initialized local record, and `Clear` reads its `VType` (under Delphi
`EVariantBadVarTypeError`). All entry points for client bodies use it:
`ParseRequest` (and thereby HTTP, stdio, legacy bridge), `McpValidateRequestHeaders` and the preflight
of the HTTP transport. A host that mounts the server as a route should use the same helper for its own
pre-check. Otherwise a body with trailing garbage runs into the header check there and
gets `-32020` instead of `-32700` (since issue #2 parse error, before that `-32600`). It must also, like the transport, call `PreflightRequest` before
`ExecuteRequest` and send its status. Only that way does a request without the mandatory `_meta` get
the 400 (`-32602`) demanded by the spec: it cannot be derived from the finished response, because
`-32602` also stands for an unknown tool (200).

`McpHttpStatus` now also maps `-32600`/`-32700` to HTTP 400. The spec fixes no status for this,
but the preflight of our own transport answers with 400 anyway. A mounted route
knows only the finished response and got 200 so far. It was inconsistent in the transport too: the
body `{` got 200, an array body 400.

### Findings from issue #2 (external integration, 2026-11-02)

An integrator ran `mormot.ai.mcp` (state 119518f) as a route in an own
mORMot2 application and measured under FPC heaptrc. All five findings
were correct:

- **Leak in `TMcpSchemaGenerator.GenerateSchema`**: `propSchema` was assigned
  anew with `InitObject` per field without being freed beforehand. `Init*` sets
  `VName`/`VValue` to nil without freeing them. This happened on every
  `tools/list`, `tools/call` and every header check of a typed tool.
  Now `Clear` stands **after** the `AddValue`. The place proposed in the issue,
  **before** the `InitObject`, would have crashed under Delphi on the first pass:
  `Clear` on a never-initialized local record reads
  stack garbage as `VType`.
- **The same pattern in `ProtectedResourceMetadata`**: `arr` was reused for three arrays.
  Now every `AddValue` is followed by a `Clear`. A scan of all
  `src` units found no further spot.
- heaptrc over `mcp.tests` (FPC 3.2.4, aarch64-linux): before 907
  unfreed blocks, 894 of them via `GenerateSchema`; after 7, none
  any more via one of the two routines. The 7 came from tests that
  call `RegisterTool(TFoo.Create(…))` deliberately with a duplicate name:
  a freshly created object at a `const` interface parameter
  never gets a reference count, and when the registration threw, nobody freed it.
  Since then `RegisterTool`/`RegisterResource`/
  `RegisterPrompt`/`RegisterResourceTemplate` take their interface **without** `const`,
  contrary to the usual mORMot style, and free a rejected object when
  throwing. Test: `RefusedRegistrationReleasesObject`. heaptrc now reports
  0 unfreed blocks.
- **`FinalizeHookResponse`** now reads in the hook response with `JSON_FAST_FLOAT`.
  With `JSON_FAST`, `0.0809461` went out as a string, contrary to the
  `outputSchema` of the tool.
- **Envelope check**: `ParseRequestEx` returns `TMcpRequestParse` and
  distinguishes “no JSON” (`-32700`) from “JSON, but not a request” (`-32600`).
  `ParseRequest` is kept as a boolean wrapper. An `id` must be a string
  or an integer (`McpIsValidRequestId`). A notification has
  **no** `id` member; `"id": null` is answered with `-32600` and no longer
  dropped with 202. An object `id` is rejected and no longer sent back as the `id` of the
  response. `1.0` and `1e3` do not count as an integer: they
  arrive as a double, and an echo as `1` or `1000` could no longer be matched by the client
  to its request. The Streamable HTTP transport checks
  the same in its own pre-check, before the header check. For that it
  now also parses with `JSON_FAST_FLOAT`: with `JSON_FAST`,
  `"id": 1e3` arrived as the string `"1e3"` and slipped through the type check.
- A valid JSON scalar (`42`, `"text"`) is `-32600`, not `-32700`:
  `InitJsonInPlace` builds only objects and arrays, so its failure alone does
  not prove the JSON invalid. The distinction is made by `McpJsonFailureCode`, which core and
  transport share. Known limit: mORMot's `IsValidJson` checks
  numbers and escapes only roughly, so a body like `1e` or `"\q"` gets
  `-32600` instead of `-32700`. Both are HTTP 400 and are not executed; a
  grammar validator of our own just for the more precise code is not worth it.
- **`"id": ""` is a request.** Whether a request is a notification is now decided by
  whether the `id` member is present (`GetValueIndex`, in the core
  `VarIsEmptyOrNull` on the result of `ParseRequestEx`). `VarIsVoid` took the
  empty string for “no id”, and the request stayed unanswered (HTTP 202).
  This affected `Preflight`, `ExecuteRequest`, the transport, the legacy bridge and
  `McpValidateRequestHeaders`. The error existed before issue #2.
- **`AdvertiseListNotifications`** (processor, default `true`): see the
  section on `subscriptions/listen`.

### Origin, bind address and schema details (reported by flydev, 2026-12-27)

- **One Origin check for both HTTP transports** (`TMcpTransportBase.CheckOrigin`), before
  the method, the token and the body: the spec asks for it on all incoming connections
  (`basic/transports/streamable-http.mdx`, "Security & Endpoint"). `TMcpHttpTransport` is
  not a transport of the spec, but a web page reaches it the same way. The old default `'*'`
  made the check of the Streamable transport void, so the default is now an empty list, and
  `BindAddress` is `127.0.0.1`. The RFC 9728 metadata stays readable from any origin: it is
  public and has to be read before there is a token.
- **`Host` is `BindAddress`**: it was a property nothing read, with the value `localhost`
  that suggested a protection there was not.
- **Dates**: told in `description`, not in `format`. `date-time` requires a time zone, which
  `TDateTime` has not, and the grammar of the native engine refuses `format`. Texts mORMot
  loads as 0 are refused by `ArgumentTypeError`, except the empty string, which stands
  for no date. A time zone in the text is ignored by the
  loader.
- **What the schema describes is what is checked** (B37): `SchemaHasItems` and
  `SchemaHasFields` decide for the generator and for `TMcpRecordTool.CheckArguments`
  alike, including the depth limit, so a schema never asks for more than the server
  enforces. One tolerance goes the other way: `null` for an optional field counts as
  absent, although the schema lists its type only. `CheckArguments` replaces `MissingRequired` and `InvalidArguments`.
  `ChatStructured` still demands the first level only from the model's answer.
- **The preflight repeats the `Mcp-Param-*` headers it is asked for** (B38), instead of
  listing those of the registered tools: a preflight carries no token, so such a list would
  tell anybody which parameters exist. Allowing a header grants nothing, the POST is
  checked as before.

### Contributions from PR #3 and #4 (flydev, 2026-11-05)

- **Header without separator (PR #3)**: `SetOutCustomHeader` is only an
  `AppendLine` and sets no separator. Five calls passed name and value
  as two arguments, so what was sent was `WWW-AuthenticateBearer …` and
  `Access-Control-Allow-Origin*`. A client thereby never found the RFC 6750 challenge
  and did not get to the `resource_metadata` URL, so
  OAuth discovery failed at first contact. The old test only searched
  for substrings that are also present in the glued-together line. Now it looks for
  the header via `FindNameValue` by name, also for `TMcpHttpTransport`
  (`HttpTransportAuthHeaders`).
- **`MaximumAllowedContentLength` (PR #4)**, default 0 (no cap): `Start`
  passes the value on to the `THttpAsyncServer`. An oversized body is then
  rejected with 413, even before it is read. A body with
  `Content-Length` already fails at the header, a chunked body as soon as it grows
  beyond the cap (`ContentMaxSize`). Both happen before the
  bearer check, which only runs after the body is read. Reworked:
  - The property sits in `TMcpTransportBase` and thereby also applies to
    `TMcpHttpTransport`, in the PR it was only on the Streamable transport.
  - **Chunked bodies bypassed the cap** (Codex review, five rounds):
    `THttpAsyncServer` compared `MaximumAllowedContentLength` only with the
    `Content-Length` header. `ContentMaxSize`, the running total for
    chunked bodies, was set by mORMot only if `OnBodyDownload` supplied a stream.
    Buffered in memory, a chunked body grew up to the
    1 GB default, for every method and also for upgrade requests. This is fixed
    upstream in synopse/mORMot2#724: `ContentMaxSize` now applies to
    every request.
    Until then a workaround ran in landrixai: `BoundChunkedBody` as
    `OnBodyDownload`, `RefuseUnboundedUpgrade` as `OnBeforeBody`,
    `ReadRequestBody` for the stream body. With the Synopse2 state
    `1b8bdad5b` it is removed; `ApplyBodyLimit` now only sets the value.
    Found along the way and reported upstream:
    - Keep-alive requests lost the request options
      (synopse/mORMot2#725, merged).
    - A header or chunk line without CR grew without limit in the `THttpAsyncServer`
      (synopse/mORMot2#726, merged). The socket server is not
      affected, it caps lines via `SockRecvLn` at 16 KB.
    Tests: `HttpTransportRefusesOversizedBody` (POST, OPTIONS, GET,
    upgrade, second request of a keep-alive connection, a small chunked
    body is served; without a cap chunked stays as before) and
    `OversizedBodyRefusedBeforeReading` (also via the SSE path). Against the
    mORMot state before #724, 8 assertions fail.
- **`OnStreamAuthorized` + `StreamCheckIntervalMs` (PR #4)**: an open
  listen subscription asks the host at most once per interval
  (default 1000 ms) whether the caller is still authorized, for example if their
  API key was revoked. On `false` it ends via `sub.Cancel`, like
  an expired token. Reworked:
  - The callback is foreign code. If it throws, the exception would escape into `OnRead`
    and tear down the worker in the middle of the stream. It is therefore
    caught and counts as `false`.
  - The expiry and callback check (`StreamAuthorizationEnded`) now stand
    **before** the drain. Behind the drain the check never ran with a steady
    notification flow, because a non-empty drain jumps back with
    `continue`. In addition, a caller without authorization would still
    get the queue delivered. The lifetime limit stays behind the
    drain, it is not a question of authorization.
  - There is no separate test for the starvation gap: it would need a
    producer that fires faster than the loop writes, and would thereby be
    time-dependent. Tested are the throwing callback
    (`SubscriptionStreamEndsWhenAuthorizationCheckRaises`) and the cap on the
    plain HTTP transport (`HttpTransportRefusesOversizedBody`). Both
    tests fail if the respective fix is missing.

## License / publication

> **Obsolete (2026-07-29):** a Synopse PR is **no longer** the goal — LandrixAI
> becomes a **standalone FPC-only extension** in its own repo. Reasoning and plan:
> [CONCEPT.md §1 / §7](CONCEPT.md). This document is a historical build log;
> CONCEPT.md is authoritative.
>
> **Obsolete:** "FPC-only" no longer applies. Since 2026-09-10 the extension also builds with
> Delphi 13, since 2026-10-14 with Delphi 7 to 13 (`scripts/run-delphi-tests.ps1`,
> `scripts/run-delphi7-tests.ps1`), authoritative is [CONCEPT.md §1](CONCEPT.md). The
> entries in this log that mention "FPC-only" (e.g. "Delphi artifacts removed"),
> are as of their date.

The license remains the mORMot triple license (MPL 1.1 / GPL 2.0 / LGPL 2.1) — the adopted
MCP units require it. The namespace `mormot.ai.*` stays, but is also taken at
[flydev](https://github.com/flydev-fr/mormot.ai) → to be coordinated with him in the course of
the full integration (CONCEPT §4).
