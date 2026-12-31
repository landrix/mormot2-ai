/// LandrixAI LLM Client - HTTP client and provider contract
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - clean-room from public provider API docs (OpenAI Chat Completions); no
//   third-party code
// - the OpenAI wire is canonical: the same TLlmClient drives OpenAI, LiteLLM and
//   Ollama (OpenAI-compatible endpoint) - only the provider config differs
unit mormot.ai.llm;

{
  *****************************************************************************

    - TLlmProviderConfig and the ILlmClient contract
    - OpenAI-wire request building and response parsing (free functions)
    - TLlmCall: one provider request with a time limit per phase, a total
      time limit and cancellation (ILlmCancel), errors sorted by kind, direct
      or through an HTTP proxy
    - LlmGet: a small GET on the same way, e.g. for the balance of a gateway
    - TLlmClient: blocking ChatComplete and streaming ChatStream over
      THttpClientSocket (the SSE body is parsed live by TLlmSseStream)

  *****************************************************************************
}

interface

{$I mormot.defines.inc}

uses
  sysutils,
  classes,
  mormot.core.base,
  mormot.core.os,
  mormot.core.text,
  mormot.core.unicode,
  mormot.core.buffers,
  mormot.core.variants,
  mormot.core.json,
  mormot.net.sock,
  mormot.net.client,
  mormot.ai.llm.types,
  mormot.ai.llm.sse;

type
  /// how the client authenticates to the provider
  TLlmAuthScheme = (
    lasNone,
    lasBearer);

  /// everything needed to reach one OpenAI-compatible endpoint
  // - BaseUrl points at the API root (e.g. 'https://api.openai.com/v1' or
  //   'http://localhost:11434/v1' for Ollama); '/chat/completions' is appended
  TLlmProviderConfig = record
    BaseUrl: RawUtf8;
    ApiKey: RawUtf8;
    AuthScheme: TLlmAuthScheme;
    DefaultModel: RawUtf8;
    /// one time limit in milliseconds for connecting, for the first byte of
    // the answer and between two parts of it (0 = the defaults below)
    // - each of ConnectTimeoutMs, FirstByteTimeoutMs and IdleTimeoutMs, when
    //   set, overrides it for its phase
    TimeoutMs: integer;
    /// optional cap on the total response size in bytes (0 = unlimited)
    // - guards against a runaway/oversized answer, streamed or not: the
    //   per-chunk global MaxHttpChunkSize bounds one chunk, this bounds the
    //   cumulative body; past it the request fails with lekProtocol
    MaxResponseBytes: Int64;
    /// time limit to connect, TLS handshake included, in milliseconds
    // - 0: TimeoutMs, else 30 seconds
    // - the TCP connect keeps to it through the socket; the TLS handshake
    //   through the watchdog thread, which aborts it
    ConnectTimeoutMs: integer;
    /// time limit from sending the request to the first byte of the answer
    // - 0: TimeoutMs, else 120 seconds for ChatStream and 600 seconds for
    //   ChatComplete and Embeddings (a long answer is computed before its
    //   first byte when it is not streamed)
    // - an answer sent with a Content-Length reaches the client only in
    //   complete blocks (test.llm.transport): until a block is complete, this
    //   limit still applies to each wait for data, not IdleTimeoutMs -
    //   TotalTimeoutMs is the bound of the whole answer
    FirstByteTimeoutMs: integer;
    /// time limit between two parts of a streamed answer, in milliseconds
    // - 0: TimeoutMs, else 120 seconds
    IdleTimeoutMs: integer;
    /// time limit of the whole request, connecting included (0 = none)
    // - enforced by one watchdog thread shared by all requests, started with
    //   the first request
    TotalTimeoutMs: integer;
    /// the message field a TLlmMessage.Reasoning goes back in
    // - '' is reasoning_content (DeepSeek requires it with tools, vLLM gives
    //   it to the chat template); OllamaConfig sets reasoning, the only name
    //   Ollama's OpenAI endpoint reads
    ReasoningField: RawUtf8;
    /// the API version the wire sends, '' = the driver's default
    // - Anthropic: the anthropic-version header (ANTHROPIC_VERSION when '')
    ApiVersion: RawUtf8;
    /// send an Idempotency-Key header with every chat call, made anew per
    // call when the request carries none (TLlmChatRequest.IdempotencyKey)
    // - for an endpoint that requires the header; a call is sent once
    //   (LlmPostOnce), so a key per call never joins two different calls
    // - no protection for a caller that repeats a call: the repetition has
    //   a new key; such a caller sets TLlmChatRequest.IdempotencyKey
    // - false by default: nothing changes towards a provider
    AutoIdempotencyKey: boolean;
    /// the request member TLlmChatRequest.MaxTokens goes out as on the Chat
    // Completions wire, '' = max_tokens
    // - OpenAIConfig sets max_completion_tokens: the recorded answer of a
    //   reasoning model refuses max_tokens (chat-reasoning-max-tokens) and
    //   takes the other name (chat-reasoning); gpt-4.1-mini and gpt-4o-mini
    //   are recorded taking it (chat-max-completion-classic, -4o-mini), for
    //   further models it rests on the provider's documentation
    // - the other configurations keep the name they sent before
    MaxTokensField: RawUtf8;
    /// optional cap on the request body in bytes (0 = unlimited)
    // - a larger body fails before connecting (lekUnknown, not sent)
    // - for an endpoint with a body limit of its own: a server that refuses
    //   a body without reading it closes the connection, and the client may
    //   then see the broken connection instead of the status
    MaxRequestBytes: Int64;
    /// the HTTP proxy to connect through, '' = connect directly
    // - 'http://proxy.example:8080' or 'proxy.example:8080', with a login
    //   (Basic) 'http://user:password@proxy.example:8080' - in both parts any
    //   of @ : / ? # % is percent-encoded, e.g. p%40ss for p@ss; the port is
    //   80 when none is given
    // - one proxy, not a list; anything else (a list, a path, another scheme,
    //   an https:// proxy) fails before connecting (lekUnknown, not sent)
    // - an https BaseUrl goes through a CONNECT tunnel: the proxy sees host and
    //   port, TLS runs to the provider and checks its certificate; a plain
    //   http BaseUrl is sent to the proxy, which reads all of it
    // - the login itself always goes to the proxy unencrypted (Basic over
    //   plain http), also with an https BaseUrl: who can read the network
    //   between this machine and the proxy can read it
    // - ConnectTimeoutMs, TotalTimeoutMs and Cancel cover the proxy handshake
    // - no system or environment setting is looked at, and no host is left
    //   out: a caller that wants that decides before setting this field
    // - no error message carries the login; the field itself does, so treat it
    //   like ApiKey
    Proxy: RawUtf8;
  end;

  /// what went wrong in a provider request
  // - lekUnknown: not sorted (e.g. a request the client refused to build)
  // - lekConnect: no connection (DNS, refused, TLS handshake, its time limit),
  //   or the proxy could not be reached or refused the tunnel
  // - lekTimeoutFirstByte / lekTimeoutIdle / lekTimeoutTotal: the time limit
  //   of TLlmProviderConfig with that name passed
  // - lekCancelled: TLlmChatRequest.Cancel was cancelled
  // - lekTransport: the connection broke otherwise
  // - lekHttpStatus: the provider answered with a status other than 2xx
  // - lekProvider: the provider reported an error inside a 2xx answer
  // - lekProtocol: the answer could not be used (no JSON, truncated stream,
  //   larger than MaxResponseBytes)
  TLlmErrorKind = (
    lekUnknown,
    lekConnect,
    lekTimeoutFirstByte,
    lekTimeoutIdle,
    lekTimeoutTotal,
    lekCancelled,
    lekTransport,
    lekHttpStatus,
    lekProvider,
    lekProtocol);

  /// raised on transport or provider errors
  // - Kind sorts the error; PossiblySent tells whether the provider may have
  //   received - and billed - the request
  ELlmClient = class(ESynException)
  protected
    fKind: TLlmErrorKind;
    fHttpStatus: integer;
    fBody: RawUtf8;
    fNotSent: boolean;
  public
    /// raise an ELlmClient of aKind
    // - aBody is kept shortened (LlmEllipsize); aNotSent = true only when the
    //   request certainly did not leave the client
    class procedure RaiseKind(aKind: TLlmErrorKind; aHttpStatus: integer;
      const aBody: RawUtf8; aNotSent: boolean; const aFormat: RawUtf8;
      const aArgs: array of const);
    function GetPossiblySent: boolean;
    procedure SetPossiblySent(aValue: boolean);
    /// false only when the request certainly never reached the provider
    // - true by default, also for an error raised without a kind; a client
    //   that sends nothing anywhere (the native one) sets it false
    property PossiblySent: boolean read GetPossiblySent write SetPossiblySent;
    /// what went wrong
    property Kind: TLlmErrorKind read fKind;
    /// the HTTP status: always for lekHttpStatus, the 2xx of a stream for its
    // lekProvider/lekProtocol errors; 0 otherwise
    property HttpStatus: integer read fHttpStatus;
    /// the start of the answer body, if any (LlmEllipsize)
    property Body: RawUtf8 read fBody;
  end;

  /// the provider contract - one implementation per genuinely different wire
  ILlmClient = interface
    ['{6F1A9C24-7B3E-4D58-9A0C-1E2F3A4B5C6D}']
    /// a blocking, non-streamed chat completion
    function ChatComplete(const aRequest: TLlmChatRequest): TLlmChatResponse;
    /// a streamed chat completion: aOnDelta fires per SSE event as it arrives
    procedure ChatStream(const aRequest: TLlmChatRequest;
      const aOnDelta: TLlmStreamDeltaEvent);
    /// the active provider configuration
    function Config: TLlmProviderConfig;
  end;


/// build the OpenAI Chat Completions request JSON for a neutral request
// - aStream toggles the "stream" flag; omitted fields stay absent
// - aReasoningField: the field of TLlmMessage.Reasoning, '' = reasoning_content
//   (TLlmProviderConfig.ReasoningField)
// - aMaxTokensField: the member MaxTokens goes out as, '' = max_tokens
//   (TLlmProviderConfig.MaxTokensField)
function OpenAIChatRequestJson(const aRequest: TLlmChatRequest;
  aStream: boolean; const aReasoningField: RawUtf8 = '';
  const aMaxTokensField: RawUtf8 = ''): RawUtf8;

/// parse a (non-streamed) OpenAI Chat Completions response into the neutral record
function ParseOpenAIChatResponse(const aJson: RawUtf8): TLlmChatResponse;

/// build the OpenAI Embeddings request JSON for a model + input texts
function OpenAIEmbeddingsRequestJson(const aModel: RawUtf8;
  const aInput: TRawUtf8DynArray): RawUtf8;

/// parse an OpenAI Embeddings response (data[].embedding) into vectors
// - honours each item's "index" field (the provider may reorder data[]), so a
//   batch response is mapped back to input order rather than array position
function ParseOpenAIEmbeddings(const aJson: RawUtf8): TLlmEmbeddingDynArray;

/// parse a TLlmProviderConfig.Proxy into server, port, scheme and login
// - false for anything but one http proxy: a list, a path, another scheme
//   (https too), a port that is no number - aUri is cleared then
// - user and password are percent-decoded; Address is always '', so that
//   aUri.URI never holds a part of a badly written login
function LlmParseProxy(const aProxy: RawUtf8; out aUri: TUri): boolean;

/// POST aBody (JSON) on aSock to a provider, sent at most once
// - THttpClientSocket.Request retries once by itself, on a new connection,
//   when no answer comes (no headers within the timeout, connection closed
//   while waiting): the provider may have received and billed the first call,
//   so the retry could run - and cost - it twice; AsRetry=true tells mORMot
//   this is the retry already, and it returns an error status instead
//   (mostly HTTP_CLIENTERROR) - on purpose against the advice of
//   THttpClientSocket.Request to keep AsRetry false
// - the answer goes to aSock.Content, or to aOut when not nil (streaming)
// - redirects are not followed (THttpClientSocket.RedirectMax stays 0)
function LlmPostOnce(aSock: THttpClientSocket; const aPath, aHeaders,
  aBody: RawUtf8; aOut: TStream): integer;


type
  /// one provider request: connect, POST once, receive - with the time
  // limits of a TLlmProviderConfig and an optional ILlmCancel
  // - a cancel or a passed time limit aborts the socket from another thread,
  //   which wakes a blocking read at once (test.llm.transport) and fails a
  //   TLS handshake; the TCP connect itself is not woken (the socket does not
  //   exist before it succeeds): a cancel then waits for its time limit
  // - one watchdog thread, shared by all calls, enforces the connect time
  //   limit (the TLS handshake does not keep to the socket's timeout) and
  //   TotalTimeoutMs
  // - every failure raises ELlmClient with its Kind; an exception raised by
  //   the body sink itself (e.g. by a stream callback) reaches the caller
  //   unchanged
  // - usage: Create, Connect, Post (with a TLlmCallStream as sink), Free
  TLlmCall = class
  protected
    fLock: TOSLock;
    fSock: THttpClientSocket;
    fCancel: ILlmCancel;
    fWhat: RawUtf8;
    fTripped: TLlmErrorKind;
    fSubscribed: boolean;
    fWatched: boolean;
    fSinkRaised: boolean;
    fStart: Int64;
    fDeadline: Int64; // 0 = no total time limit
    fConnectUntil: Int64; // while connecting: the connect deadline, else 0
    fConnectKind: TLlmErrorKind; // lekConnect, or lekTimeoutTotal when capped
    fConnectMs: integer;
    fFirstByteMs: integer;
    fIdleMs: integer;
    fTotalMs: integer;
    fMaxBytes: Int64;
    fProxy: RawUtf8;
    fVia: RawUtf8; // ' through the proxy host:port' for the connect errors
    fArmedKind: TLlmErrorKind; // the time limit the socket waits with
    fArmedMs: integer;
    fArmedAt: Int64;
    procedure OnCancel;
    function Limited(aMs: integer; var aKind: TLlmErrorKind): integer;
    procedure Arm(aMs: integer; aKind: TLlmErrorKind);
    procedure RaiseTripped(aKind: TLlmErrorKind; aNotSent: boolean);
    // send one request, at most once, and receive the answer into aOut
    function Exchange(const aMethod, aPath, aHeaders, aBody: RawUtf8;
      aOut: TStream): integer;
    procedure Watch;
    // the watchdog: trip what passed aNow, return the next deadline (0: none)
    function CheckDeadlines(aNow: Int64): Int64;
  public
    /// prepare a request; aStream selects the default first-byte limit
    // - aWhat names the request in error messages (e.g. 'ChatStream')
    // - a cancelled aCancel raises lekCancelled (not sent) here already
    constructor Create(const aConfig: TLlmProviderConfig;
      const aCancel: ILlmCancel; aStream: boolean; const aWhat: RawUtf8);
    /// unsubscribe, leave the watchdog, close the socket
    destructor Destroy; override;
    /// connect to aUrl, through the configured proxy if any; returns the
    // request path
    // - raises lekConnect, or the kind of a cancel or total time limit, all
    //   flagged as not sent; lekUnknown for an unusable proxy setting
    procedure Connect(const aUrl: RawUtf8; out aPath: RawUtf8);
    /// POST aBody once (LlmPostOnce) and receive the answer into aOut
    // - returns the HTTP status of an answer, 2xx or not; raises ELlmClient
    //   for every other outcome
    function Post(const aPath, aHeaders, aBody: RawUtf8; aOut: TStream): integer;
    /// stop the request with aKind, from any thread; the first kind stays
    procedure Trip(aKind: TLlmErrorKind);
    /// the kind the request was stopped with, lekUnknown while it runs
    function Tripped: TLlmErrorKind;
    /// true once the request was stopped - fits TLlmSseStreamBase.OnHalt
    function Halted: boolean;
    /// called by TLlmCallStream before each part of the body
    // - raises when the request was stopped or the part exceeds the cap
    procedure BeforeBody(aLen: PtrInt; aTotal: Int64);
    /// called by TLlmCallStream after each part: the idle limit starts
    procedure AfterBody;
    /// the socket, once connected
    property Socket: THttpClientSocket read fSock;
    /// MaxResponseBytes of the configuration
    property MaxBytes: Int64 read fMaxBytes;
  end;

  /// the body sink of a TLlmCall: forwards to aDest, which it owns
  // - checks the cap and the stop before each part, starts the idle time
  //   limit after it, and marks an exception of aDest as the sink's own
  TLlmCallStream = class(TStreamWithNoSeek)
  protected
    fCall: TLlmCall;
    fDest: TStream;
  public
    constructor Create(aCall: TLlmCall; aDest: TStream);
    destructor Destroy; override;
    function Write(const Buffer; Count: Longint): Longint; override;
    function Read(var Buffer; Count: Longint): Longint; override;
    property Dest: TStream read fDest;
  end;

/// BaseUrl + aEndpoint, without a doubled slash
function LlmUrl(const aBaseUrl, aEndpoint: RawUtf8): RawUtf8;

/// aHeaders with the Idempotency-Key line of a call, if it has one
// - the key is aRequestKey, else - with aConfig.AutoIdempotencyKey - a new
//   random one of 32 hex digits, else none (aHeaders comes back unchanged)
// - a key that is not LlmIdempotencyKeyValid raises ELlmClient, flagged as
//   not sent; aWhat names the call in its message
function LlmIdempotencyHeaders(const aHeaders: RawUtf8;
  const aConfig: TLlmProviderConfig; const aRequestKey, aWhat: RawUtf8): RawUtf8;

/// refuse a request body larger than TLlmProviderConfig.MaxRequestBytes
// - raises ELlmClient (lekUnknown, not sent); to call before connecting
procedure LlmCheckRequestBytes(const aConfig: TLlmProviderConfig;
  const aBody, aWhat: RawUtf8);

/// POST aBody on a connected aCall and return the body of its 2xx answer
// - raises ELlmClient with lekHttpStatus (and the start of the body) for
//   any other status, and as TLlmCall.Post for the rest
function LlmCallJson(aCall: TLlmCall; const aPath, aHeaders,
  aBody: RawUtf8): RawUtf8;

/// GET aConfig.BaseUrl + aEndpoint and return the body of its 2xx answer
// - for a small query next to the calls of a client, e.g. '/balance' of a
//   gateway: the same way as they take - connection, proxy, time limits,
//   cancel, MaxResponseBytes, ELlmClient with HttpStatus and Body
// - Authorization: Bearer with AuthScheme = lasBearer, no key otherwise (also
//   not the x-api-key of the Anthropic wire)
// - never an Idempotency-Key, whatever AutoIdempotencyKey says; sent once
// - the first byte is waited for as for a stream: FirstByteTimeoutMs, else
//   TimeoutMs, else 120 seconds
function LlmGet(const aConfig: TLlmProviderConfig; const aEndpoint: RawUtf8;
  const aCancel: ILlmCancel = nil): RawUtf8;

/// POST aBody on a connected aCall and decode its SSE answer with aSse
// - aSse is owned (and freed) from the call on; its events go out as they
//   arrive, none after a stop
// - raises ELlmClient with lekHttpStatus for a status other than 2xx,
//   lekProvider for an error inside the stream, lekProtocol for a stream
//   without its terminal event, and as TLlmCall.Post for the rest
procedure LlmCallSse(aCall: TLlmCall; const aPath, aHeaders, aBody: RawUtf8;
  aSse: TLlmSseStreamBase);


type
  /// OpenAI-wire LLM client driving OpenAI, LiteLLM and Ollama via config
  TLlmClient = class(TInterfacedObject, ILlmClient)
  protected
    fConfig: TLlmProviderConfig;
    // a call connected to BaseUrl + aEndpoint; returns the request path in
    // aPath; sets the bearer header when configured
    function NewCall(const aEndpoint: RawUtf8; const aCancel: ILlmCancel;
      aStream: boolean; const aWhat: RawUtf8; out aPath: RawUtf8): TLlmCall;
  public
    /// create the client for a given provider configuration
    constructor Create(const aConfig: TLlmProviderConfig); reintroduce;
    function ChatComplete(const aRequest: TLlmChatRequest): TLlmChatResponse;
    procedure ChatStream(const aRequest: TLlmChatRequest;
      const aOnDelta: TLlmStreamDeltaEvent);
    /// embed one or more input texts via the OpenAI-wire /embeddings endpoint
    // - one vector per input, in order; works against OpenAI/LiteLLM (and Ollama
    //   which also exposes /v1/embeddings)
    function Embeddings(const aModel: RawUtf8;
      const aInput: TRawUtf8DynArray): TLlmEmbeddingDynArray;
    function Config: TLlmProviderConfig;
  end;


implementation

uses
  mormot.ai.llm.usage;

{ ************ Request building }

// add a single chat message object to the messages array variant
// - aMsg.Reasoning goes out as aReasoningField (reasoning_content, Ollama:
//   reasoning): DeepSeek requires it back in every later request that carries
//   tools (HTTP 400 otherwise), vLLM hands it to the chat template, Ollama
//   to the model as its thinking; it only exists when a provider returned it
procedure AddMessage(const aMessages: variant; const aMsg: TLlmMessage;
  const aReasoningField: RawUtf8);
var
  m, calls, call, parts: variant;
  i: PtrInt;
begin
  if length(aMsg.Images) > 0 then
  begin
    // multimodal: content becomes an array of typed parts (text + image_url);
    // a base64 image is inlined as a data: URI, a URL is passed through
    parts := _Arr([]);
    if aMsg.Content <> '' then
      _Safe(parts)^.AddItem(_ObjFast(['type', 'text', 'text', aMsg.Content]));
    for i := 0 to high(aMsg.Images) do
      _Safe(parts)^.AddItem(_ObjFast([
        'type', 'image_url',
        'image_url', _ObjFast(['url', LlmImageDataUri(aMsg.Images[i])])]));
    m := _ObjFast(['role', LlmRoleText(aMsg.Role), 'content', parts]);
  end
  // an assistant turn that only calls tools omits content entirely: per the
  // OpenAI spec content is optional when tool_calls is present, and an empty
  // string "" is rejected by strict validators
  else if (aMsg.Content = '') and (aMsg.Role = lrAssistant) and
     (length(aMsg.ToolCalls) > 0) then
    m := _ObjFast(['role', LlmRoleText(aMsg.Role)])
  else
    m := _ObjFast(['role', LlmRoleText(aMsg.Role), 'content', aMsg.Content]);
  if aMsg.Name <> '' then
    _Safe(m)^.AddValue('name', aMsg.Name);
  if aMsg.ToolCallId <> '' then
    _Safe(m)^.AddValue('tool_call_id', aMsg.ToolCallId);
  if aMsg.Reasoning <> '' then
    if aReasoningField = '' then
      _Safe(m)^.AddValue('reasoning_content', aMsg.Reasoning)
    else
      _Safe(m)^.AddValue(aReasoningField, aMsg.Reasoning);
  if length(aMsg.ToolCalls) > 0 then
  begin
    calls := _Arr([]);
    for i := 0 to high(aMsg.ToolCalls) do
    begin
      call := _ObjFast([
        'id', aMsg.ToolCalls[i].Id,
        'type', 'function',
        'function', _ObjFast([
          'name', aMsg.ToolCalls[i].Name,
          'arguments', aMsg.ToolCalls[i].ArgumentsJson])]);
      _Safe(calls)^.AddItem(call);
    end;
    _Safe(m)^.AddValue('tool_calls', calls);
  end;
  _Safe(aMessages)^.AddItem(m);
end;

function OpenAIChatRequestJson(const aRequest: TLlmChatRequest;
  aStream: boolean; const aReasoningField, aMaxTokensField: RawUtf8): RawUtf8;
var
  body, messages, tools, tool, fn: variant;
  maxField: RawUtf8;
  i: PtrInt;
begin
  body := _ObjFast(['model', aRequest.Model, 'stream', aStream]);
  messages := _Arr([]);
  for i := 0 to high(aRequest.Messages) do
    AddMessage(messages, aRequest.Messages[i], aReasoningField);
  _Safe(body)^.AddValue('messages', messages);
  if aRequest.Temperature >= 0 then
    _Safe(body)^.AddValue('temperature', aRequest.Temperature);
  if aRequest.MaxTokens > 0 then
  begin
    maxField := aMaxTokensField;
    if maxField = '' then
      maxField := 'max_tokens';
    _Safe(body)^.AddValue(maxField, aRequest.MaxTokens);
  end;
  if length(aRequest.Tools) > 0 then
  begin
    tools := _Arr([]);
    for i := 0 to high(aRequest.Tools) do
    begin
      fn := _ObjFast([
        'name', aRequest.Tools[i].Name,
        'description', aRequest.Tools[i].Description]);
      if aRequest.Tools[i].ParametersJson <> '' then
        // _JsonFastFloat, not _Json: the default parses floats into currency and
        // stores what it cannot hold as TEXT, so a schema carrying e.g.
        // "minimum":0.12345678 would go out as "minimum":"0.12345678" - a
        // string where the provider expects a number, i.e. an invalid schema
        _Safe(fn)^.AddValue('parameters',
          _JsonFastFloat(aRequest.Tools[i].ParametersJson));
      tool := _ObjFast(['type', 'function', 'function', fn]);
      _Safe(tools)^.AddItem(tool);
    end;
    _Safe(body)^.AddValue('tools', tools);
  end;
  if aRequest.ResponseFormat <> '' then
    // same reason as the tool schema above: this one is re-serialized too
    _Safe(body)^.AddValue('response_format',
      _JsonFastFloat(aRequest.ResponseFormat));
  // merge any provider-specific passthrough fields; AddOrUpdateFrom overwrites
  // rather than blindly appending, so Extra cannot create a duplicate JSON key
  if _Safe(aRequest.Extra)^.Count > 0 then
  begin
    _Safe(body)^.AddOrUpdateFrom(aRequest.Extra);
    // ...but NOT over the transport mode. Extra winning here meant a
    // ChatComplete with Extra.stream=true parsing an SSE body as JSON (empty
    // answer, HTTP 200, no exception), and a ChatStream with Extra.stream=false
    // firing no callbacks at all. Which of the two calls the caller made is
    // not a passthrough field - it decides how the answer is read.
    // Re-set AFTER the merge rather than merging Extra first: merging first
    // would stop Extra from overriding `model`, which is tested behaviour.
    _Safe(body)^.AddOrUpdateValue('stream', aStream);
  end;
  result := _Safe(body)^.ToJson;
end;


{ ************ Response parsing }

function ParseOpenAIChatResponse(const aJson: RawUtf8): TLlmChatResponse;
var
  v: variant;
  d, choice, msg, calls, call, fn, usage: PDocVariantData;
  err: RawUtf8;
  i: PtrInt;
begin
  Finalize(result);
  FillCharFast(result, SizeOf(result), 0);
  v := _JsonFastFloat(aJson); // see ParseOpenAIEmbeddings for why
  d := _Safe(v);
  // A 2xx whose body is NOT a chat completion used to parse into an empty
  // response instead of failing: _Json returns false on malformed input and
  // _Safe then hands back DocVariantDataFake, which carries
  // dvoReturnNullForUnknownProperty - so every field below reads as null and
  // nothing raises. The agent loop then sees no tool calls, treats that as
  // "the model answered" and stops in iteration 1 with empty content. The
  // embeddings consumer already refuses exactly this shape (embed.provider:
  // "fail loudly instead of returning an empty vector"); the chat path was the
  // one consumer left unguarded. Realistic triggers: proxy/gateway HTML, a
  // misconfigured BaseUrl, or an OpenAI-compatible shim - and shims are a
  // documented target here (OllamaConfig/LiteLLMConfig).
  if not d^.IsObject then
    ELlmClient.RaiseKind(lekProtocol, 0, '', false,
      'ParseOpenAIChatResponse: not a JSON object: %',
      [LlmEllipsize(aJson)]);
  // A provider error object served with a 2xx status: the status check
  // upstream cannot see it, and it is the shape a shim most often gets wrong.
  // Judged by the VALUE, never by the key alone: a server built around a fixed
  // response struct (Go, Rust, anything statically typed) serializes
  // "error":null on success, and rejecting on key presence would discard every
  // perfectly good answer it ever sends.
  err := LlmProviderError(d);
  if err <> '' then
    ELlmClient.RaiseKind(lekProvider, 0, '', false,
      'ParseOpenAIChatResponse: provider error: %',
      [LlmEllipsize(err)]);
  // not merely "there is a choices array": `{"choices":[{}]}` and
  // `{"choices":[null]}` both survive a count check and yield an empty answer -
  // exactly the silent shape this guard exists to stop
  if (d^.A['choices']^.Count = 0) or
     (d^.A['choices']^._[0]^.O['message']^.Count = 0) then
    ELlmClient.RaiseKind(lekProtocol, 0, '', false,
      'ParseOpenAIChatResponse: no usable choice: %',
      [LlmEllipsize(aJson)]);
  result.Raw := v;
  result.Model := d^.U['model'];
  choice := d^.A['choices']^._[0];
  result.StopReason := choice^.U['finish_reason'];
  result.FinishReason := ToLlmFinishReason(result.StopReason);
  msg := choice^.O['message'];
  result.Content := msg^.U['content'];
  result.Reasoning := LlmReasoningOf(msg);
  calls := msg^.A['tool_calls'];
  SetLength(result.ToolCalls, calls^.Count);
  for i := 0 to calls^.Count - 1 do
  begin
    call := calls^._[i];
    fn := call^.O['function'];
    result.ToolCalls[i].Id := call^.U['id'];
    result.ToolCalls[i].Name := fn^.U['name'];
    result.ToolCalls[i].ArgumentsJson := fn^.U['arguments'];
  end;
  usage := d^.O['usage'];
  if usage^.Count > 0 then
  begin
    result.Usage.PromptTokens := usage^.I['prompt_tokens'];
    result.Usage.CompletionTokens := usage^.I['completion_tokens'];
    result.Usage.TotalTokens := usage^.I['total_tokens'];
  end;
  // false leaves only Raw: the answer stands, its usage is to be looked at
  LlmUsageFromResponse(lwOpenAIChat, aJson, result.UsageDetail);
end;

function OpenAIEmbeddingsRequestJson(const aModel: RawUtf8;
  const aInput: TRawUtf8DynArray): RawUtf8;
var
  body, inputArr: variant;
  i: PtrInt;
begin
  inputArr := _Arr([]);
  for i := 0 to high(aInput) do
    _Safe(inputArr)^.AddItem(aInput[i]);
  body := _ObjFast(['model', aModel, 'input', inputArr]);
  result := _Safe(body)^.ToJson;
end;

function ParseOpenAIEmbeddings(const aJson: RawUtf8): TLlmEmbeddingDynArray;
var
  v: variant;
  d, data, item, emb: PDocVariantData;
  i, j, idx: PtrInt;
begin
  result := nil;
  // JSON_FAST_FLOAT, not the plain default: without dvoAllowDoubleValue mORMot
  // parses floating point into currency and gives up on anything with more
  // than four decimals or an exponent - JsonToAnyVariant then stores it as
  // TEXT ('it may be a double value, but we didn''t allow them'). Reading that
  // back into a single below goes through the RTL string->float path, and
  // PrepareFloatStr DELETES every character equal to
  // DefaultFormatSettings.ThousandSeparator - which FPC fills from the OS
  // locale on Windows. On a German machine that is the DOT, so the decimal
  // point of every component vanishes: -0.0069619063 arrives as -69619064.
  // Silently, and straight into the vector store and the RAG index.
  v := _JsonFastFloat(aJson);
  d := _Safe(v);
  // a provider error object served with a 2xx status would give no vector
  if not d^.IsObject then
    ELlmClient.RaiseKind(lekProtocol, 0, '', false,
      'ParseOpenAIEmbeddings: not a JSON object: %', [LlmEllipsize(aJson)]);
  if LlmProviderError(d) <> '' then
    ELlmClient.RaiseKind(lekProvider, 0, '', false,
      'ParseOpenAIEmbeddings: provider error: %',
      [LlmEllipsize(LlmProviderError(d))]);
  data := d^.A['data'];
  SetLength(result, data^.Count);
  for i := 0 to data^.Count - 1 do
  begin
    item := data^._[i];
    // the provider may return data[] out of order: the "index" field is the
    // authoritative slot, not the array position (else a batch maps the wrong
    // vector to an input). A MISSING index reads as 0 - identical to a real
    // index 0 - which would collapse every vector onto slot 0, so fall back to
    // the array position when the field is absent or out of range.
    if item^.GetValueIndex('index') >= 0 then
      idx := item^.I['index']
    else
      idx := i;
    if (idx < 0) or (idx >= data^.Count) then
      idx := i;
    emb := item^.A['embedding'];
    SetLength(result[idx], emb^.Count);
    for j := 0 to emb^.Count - 1 do
      result[idx][j] := emb^.Values[j]; // variant number -> single
  end;
end;


{ ************ TLlmClient }

constructor TLlmClient.Create(const aConfig: TLlmProviderConfig);
begin
  inherited Create;
  fConfig := aConfig;
end;

function LlmPostOnce(aSock: THttpClientSocket; const aPath, aHeaders,
  aBody: RawUtf8; aOut: TStream): integer;
begin
  result := aSock.Request(aPath, 'POST', 0, aHeaders, aBody, 'application/json',
    {AsRetry=}true, nil, aOut);
end;

function LlmParseProxy(const aProxy: RawUtf8; out aUri: TUri): boolean;
var
  i, port: PtrInt;

  function Decoded(const aText: RawUtf8): RawUtf8;
  begin
    // a + stands for itself in a login, UrlDecode would make it a space
    result := UrlDecode(StringReplaceAll(aText, '+', '%2B'));
  end;

begin
  // a path is refused, not ignored: it is where the rest of a password with an
  // unescaped / ? or # ends up
  result := aUri.From(aProxy) and
            (aUri.UriScheme = usHttp) and
            (aUri.Layer = nlTcp) and
            (aUri.Address = '');
  if result then
  begin
    for i := 1 to length(aUri.Server) do
      if aUri.Server[i] in [#0..' ', ';', ',', '=', '<', '>', '"', '%', '\'] then
        result := false; // e.g. 'http=a:80;https=b:80' or 'a;b'
    for i := 1 to length(aUri.Port) do
      if not (aUri.Port[i] in ['0'..'9']) then
        result := false; // e.g. 'a:80;b:80'
    port := GetInteger(pointer(aUri.Port));
    if (length(aUri.Port) > 5) or
       (port < 1) or
       (port > 65535) then
      result := false;
  end;
  if result then
  begin
    aUri.User := Decoded(aUri.User);
    aUri.Password := Decoded(aUri.Password);
  end
  else
    aUri.Clear;
end;

{ ************ ELlmClient }

class procedure ELlmClient.RaiseKind(aKind: TLlmErrorKind; aHttpStatus: integer;
  const aBody: RawUtf8; aNotSent: boolean; const aFormat: RawUtf8;
  const aArgs: array of const);
var
  e: ELlmClient;
begin
  e := CreateUtf8(aFormat, aArgs);
  e.fKind := aKind;
  e.fHttpStatus := aHttpStatus;
  e.fBody := LlmEllipsize(aBody);
  e.fNotSent := aNotSent;
  raise e;
end;

function ELlmClient.GetPossiblySent: boolean;
begin
  result := not fNotSent;
end;

procedure ELlmClient.SetPossiblySent(aValue: boolean);
begin
  fNotSent := not aValue;
end;


{ ************ TLlmWatchdog }

type
  /// the one thread that enforces TotalTimeoutMs for every running TLlmCall
  // - a thread per request would cost more than the request; this one waits
  //   for the nearest deadline and trips what passed it
  TLlmWatchdog = class(TThread)
  protected
    fLock: TOSLock;
    fWake: TSynEvent;
    fCalls: array of TLlmCall;
    fCount: integer;
    procedure Execute; override;
  public
    constructor Create;
    destructor Destroy; override;
    procedure Add(aCall: TLlmCall);
    procedure Remove(aCall: TLlmCall);
  end;

var
  LlmWatchdogLock: TOSLock;
  LlmWatchdog: TLlmWatchdog;

constructor TLlmWatchdog.Create;
begin
  fLock.Init;
  fWake := TSynEvent.Create;
  FreeOnTerminate := false;
  inherited Create({suspended=}false);
end;

destructor TLlmWatchdog.Destroy;
begin
  Terminate;
  fWake.SetEvent;
  inherited Destroy; // waits for Execute to end
  fWake.Free;
  fLock.Done;
end;

procedure TLlmWatchdog.Execute;
var
  now, next, d: Int64;
  i: PtrInt;
begin
  while not Terminated do
  begin
    // use the same clock as the deadlines: inside a TThread method, an unqualified
    // call is TThread.GetTickCount64, which FPC 3.2.4 on macOS counts from 1970
    now := mormot.core.os.GetTickCount64;
    next := now + 1000;
    fLock.Lock;
    try
      // Trip runs under this lock: Remove waits for it, so a call is never
      // tripped after its owner left the watchdog
      for i := 0 to fCount - 1 do
      begin
        d := fCalls[i].CheckDeadlines(now);
        if (d <> 0) and (d < next) then
          next := d;
      end;
    finally
      fLock.UnLock;
    end;
    if not Terminated then
      fWake.WaitFor(next - now);
  end;
end;

procedure TLlmWatchdog.Add(aCall: TLlmCall);
begin
  fLock.Lock;
  try
    if fCount = length(fCalls) then
      SetLength(fCalls, fCount + 16);
    fCalls[fCount] := aCall;
    inc(fCount);
  finally
    fLock.UnLock;
  end;
  fWake.SetEvent; // its deadline may be the nearest now
end;

procedure TLlmWatchdog.Remove(aCall: TLlmCall);
var
  i: PtrInt;
begin
  fLock.Lock;
  try
    for i := fCount - 1 downto 0 do
      if fCalls[i] = aCall then
      begin
        dec(fCount);
        if i < fCount then
          fCalls[i] := fCalls[fCount];
        break;
      end;
  finally
    fLock.UnLock;
  end;
end;

function GetLlmWatchdog: TLlmWatchdog;
begin
  LlmWatchdogLock.Lock;
  try
    if LlmWatchdog = nil then
      LlmWatchdog := TLlmWatchdog.Create;
    result := LlmWatchdog;
  finally
    LlmWatchdogLock.UnLock;
  end;
end;


{ ************ TLlmCall }

const
  LLM_DEFAULT_CONNECT_MS = 30000;
  LLM_DEFAULT_FIRST_BYTE_STREAM_MS = 120000;
  LLM_DEFAULT_FIRST_BYTE_MS = 600000;
  LLM_DEFAULT_IDLE_MS = 120000;
  /// how often the watchdog aborts a connect that was stopped but goes on
  LLM_ABORT_AGAIN_MS = 50;

  LLM_TRIPPED: array[TLlmErrorKind] of RawUtf8 = (
    'stopped',
    'cannot connect',
    'no answer within the first-byte time limit of % ms',
    'no data within the idle time limit of % ms',
    'the total time limit of % ms passed',
    'cancelled',
    'the connection broke',
    'HTTP error',
    'provider error',
    'unusable answer');

function PhaseMs(aPhase, aCommon, aDefault: integer): integer;
begin
  if aPhase > 0 then
    result := aPhase
  else if aCommon > 0 then
    result := aCommon
  else
    result := aDefault;
end;

constructor TLlmCall.Create(const aConfig: TLlmProviderConfig;
  const aCancel: ILlmCancel; aStream: boolean; const aWhat: RawUtf8);
begin
  inherited Create;
  fLock.Init;
  fWhat := aWhat;
  fConnectMs := PhaseMs(aConfig.ConnectTimeoutMs, aConfig.TimeoutMs,
    LLM_DEFAULT_CONNECT_MS);
  if aStream then
    fFirstByteMs := PhaseMs(aConfig.FirstByteTimeoutMs, aConfig.TimeoutMs,
      LLM_DEFAULT_FIRST_BYTE_STREAM_MS)
  else
    fFirstByteMs := PhaseMs(aConfig.FirstByteTimeoutMs, aConfig.TimeoutMs,
      LLM_DEFAULT_FIRST_BYTE_MS);
  fIdleMs := PhaseMs(aConfig.IdleTimeoutMs, aConfig.TimeoutMs,
    LLM_DEFAULT_IDLE_MS);
  fTotalMs := aConfig.TotalTimeoutMs;
  fMaxBytes := aConfig.MaxResponseBytes;
  fProxy := TrimU(aConfig.Proxy);
  fStart := GetTickCount64;
  if fTotalMs > 0 then
    fDeadline := fStart + fTotalMs;
  fCancel := aCancel;
  if fCancel <> nil then
  begin
    fSubscribed := fCancel.Subscribe(OnCancel);
    if not fSubscribed then
      RaiseTripped(lekCancelled, {notsent=}true); // the destructor runs
  end;
  if fDeadline <> 0 then
    Watch;
end;

procedure TLlmCall.Watch;
begin
  if fWatched then
    LlmWatchdog.fWake.SetEvent // a nearer deadline: it must look again
  else
  begin
    GetLlmWatchdog.Add(self); // wakes it as well
    fWatched := true;
  end;
end;

function TLlmCall.CheckDeadlines(aNow: Int64): Int64;
begin
  result := 0;
  fLock.Lock; // reentrant: Trip takes it again
  try
    if fConnectUntil <> 0 then
      if aNow >= fConnectUntil then
        Trip(fConnectKind) // a call tripped before stays as it is
      else
        result := fConnectUntil;
    if fDeadline <> 0 then
      if aNow >= fDeadline then
        Trip(lekTimeoutTotal)
      else if (result = 0) or (fDeadline < result) then
        result := fDeadline;
    if (fConnectUntil <> 0) and
       (fTripped <> lekUnknown) then
    begin
      // stopped, but Connect did not return yet: the Abort of Trip may have
      // come before OpenBind reset the flags of the socket and be lost, so
      // repeat it (nothing happens when the socket still knows of it)
      fSock.Abort;
      result := aNow + LLM_ABORT_AGAIN_MS;
    end;
  finally
    fLock.UnLock;
  end;
end;

destructor TLlmCall.Destroy;
var
  s: THttpClientSocket;
begin
  // neither under fLock: both wait for a Trip that may be running, and Trip
  // takes fLock
  if fSubscribed then
    fCancel.Unsubscribe(OnCancel);
  if fWatched then
    LlmWatchdog.Remove(self);
  fLock.Lock;
  s := fSock;
  fSock := nil;
  fLock.UnLock;
  s.Free;
  fLock.Done;
  inherited Destroy;
end;

procedure TLlmCall.OnCancel;
begin
  Trip(lekCancelled);
end;

procedure TLlmCall.Trip(aKind: TLlmErrorKind);
begin
  fLock.Lock;
  try
    if fTripped <> lekUnknown then
      exit;
    fTripped := aKind;
    // wakes a TLS handshake or a read on the request thread; before the TCP
    // connect succeeded it only sets a flag (Connect checks the kind after it,
    // and a TLS handshake that follows is not woken)
    if fSock <> nil then
      fSock.Abort;
    if fConnectUntil <> 0 then
      LlmWatchdog.fWake.SetEvent; // it looks whether the Abort was lost
  finally
    fLock.UnLock;
  end;
end;

function TLlmCall.Tripped: TLlmErrorKind;
begin
  fLock.Lock;
  result := fTripped;
  fLock.UnLock;
end;

function TLlmCall.Halted: boolean;
begin
  result := Tripped <> lekUnknown;
end;

procedure TLlmCall.RaiseTripped(aKind: TLlmErrorKind; aNotSent: boolean);
var
  ms: integer;
begin
  case aKind of
    lekConnect:
      ms := fConnectMs;
    lekTimeoutFirstByte:
      ms := fFirstByteMs;
    lekTimeoutIdle:
      ms := fIdleMs;
    lekTimeoutTotal:
      ms := fTotalMs;
  else
    ms := 0;
  end;
  if aKind = lekConnect then // only tripped by its time limit
    ELlmClient.RaiseKind(aKind, 0, '', aNotSent,
      '%: %% within the time limit of % ms',
      [fWhat, LLM_TRIPPED[aKind], fVia, ms])
  else if ms > 0 then // only the time limits name their milliseconds
    ELlmClient.RaiseKind(aKind, 0, '', aNotSent, '%: ' + LLM_TRIPPED[aKind],
      [fWhat, ms])
  else
    ELlmClient.RaiseKind(aKind, 0, '', aNotSent, '%: ' + LLM_TRIPPED[aKind],
      [fWhat]);
end;

function TLlmCall.Limited(aMs: integer; var aKind: TLlmErrorKind): integer;
var
  rest: Int64;
begin
  result := aMs;
  if fDeadline = 0 then
    exit;
  rest := fDeadline - GetTickCount64;
  if rest < 1 then
    rest := 1;
  if rest < result then
  begin
    result := rest;
    aKind := lekTimeoutTotal;
  end;
end;

procedure TLlmCall.Arm(aMs: integer; aKind: TLlmErrorKind);
begin
  fArmedMs := Limited(aMs, aKind);
  fArmedKind := aKind;
  fArmedAt := GetTickCount64;
  fLock.Lock;
  try
    // not after a Trip: on Windows Abort closed the handle, which the OS
    // may already have given to another socket
    if fTripped <> lekUnknown then
      exit;
    fSock.ReceiveTimeout := fArmedMs;
    fSock.SendTimeout := fArmedMs;
  finally
    fLock.UnLock;
  end;
end;

procedure TLlmCall.Connect(const aUrl: RawUtf8; out aPath: RawUtf8);
var
  s: THttpClientSocket;
  proxy: TUri;
  kind: TLlmErrorKind;
  ms: integer;
begin
  proxy.Clear;
  if fProxy <> '' then
  begin
    // the setting is not quoted: it may hold a password
    if not LlmParseProxy(fProxy, proxy) then
      ELlmClient.RaiseKind(lekUnknown, 0, '', {notsent=}true,
        '%: Proxy must be one http://[user:password@]host:port', [fWhat]);
    fVia := FormatUtf8(' through the proxy %:%', [proxy.Server, proxy.Port]);
  end;
  kind := lekConnect;
  ms := Limited(fConnectMs, kind);
  s := THttpClientSocket.Create(ms);
  s.Tunnel := proxy; // void: a direct connection
  Watch; // before fConnectUntil is set: Trip then wakes the watchdog
  fLock.Lock;
  fSock := s; // from now on Trip can abort it
  fConnectKind := kind;
  kind := fTripped; // stopped since Create, with no socket to abort
  if kind = lekUnknown then
    fConnectUntil := GetTickCount64 + ms;
  fLock.UnLock;
  if kind <> lekUnknown then
    RaiseTripped(kind, {notsent=}true);
  Watch; // neither the TLS nor the proxy handshake keep to the socket's timeout
  try
    try
      s.ConnectUri(aUrl, @aPath);
    finally
      fLock.Lock;
      fConnectUntil := 0;
      fLock.UnLock;
    end;
  except
    on E: Exception do
    begin
      kind := Tripped;
      if kind <> lekUnknown then
        RaiseTripped(kind, {notsent=}true);
      // the socket's own timeout, cut to what was left of the total
      if (fConnectKind = lekTimeoutTotal) and
         (GetTickCount64 >= fDeadline - (Int64(ms) div 10)) then
        RaiseTripped(lekTimeoutTotal, {notsent=}true);
      ELlmClient.RaiseKind(lekConnect, 0, '', {notsent=}true, '%: %% - % %',
        [fWhat, LLM_TRIPPED[lekConnect], fVia, E.ClassType, E.Message]);
    end;
  end;
  // an Abort before the socket existed only set a flag: nothing was sent
  kind := Tripped;
  if kind <> lekUnknown then
    RaiseTripped(kind, {notsent=}true);
end;

function TLlmCall.Post(const aPath, aHeaders, aBody: RawUtf8;
  aOut: TStream): integer;
begin
  result := Exchange('POST', aPath, aHeaders, aBody, aOut);
end;

function TLlmCall.Exchange(const aMethod, aPath, aHeaders, aBody: RawUtf8;
  aOut: TStream): integer;
var
  kind: TLlmErrorKind;
  elapsed: Int64;
begin
  result := 0; // Delphi does not see that RaiseKind always raises
  kind := Tripped;
  if kind <> lekUnknown then
    RaiseTripped(kind, {notsent=}true);
  Arm(fFirstByteMs, lekTimeoutFirstByte);
  try
    if aMethod = 'POST' then
      result := LlmPostOnce(fSock, aPath, aHeaders, aBody, aOut)
    else
      // once as well, for the same reason: no silent second request
      result := fSock.Request(aPath, aMethod, 0, aHeaders, '', '',
        {AsRetry=}true, nil, aOut);
  except
    on E: Exception do
    begin
      // ours (a stop or the cap, raised in the sink), or one of the sink
      // itself (a stream callback): unchanged
      if (E is ELlmClient) or fSinkRaised then
        raise;
      kind := Tripped;
      if kind <> lekUnknown then
        RaiseTripped(kind, false);
      ELlmClient.RaiseKind(lekTransport, 0, '', false, '%: % - % %',
        [fWhat, LLM_TRIPPED[lekTransport], E.ClassType, E.Message]);
    end;
  end;
  kind := Tripped;
  if kind <> lekUnknown then
    RaiseTripped(kind, false); // a stop wins, even over a complete answer
  if (result < 100) or (result = HTTP_CLIENTERROR) then
  begin
    // mORMot reports a timeout as HTTP_CLIENTERROR, like any other broken
    // connection (test.llm.transport): it was the armed limit when the socket
    // waited (about) that long
    elapsed := GetTickCount64 - fArmedAt;
    if elapsed >= (Int64(fArmedMs) * 9) div 10 then
      RaiseTripped(fArmedKind, false);
    ELlmClient.RaiseKind(lekTransport, 0, '', false, '%: % (status %)',
      [fWhat, LLM_TRIPPED[lekTransport], result]);
  end;
end;

procedure TLlmCall.BeforeBody(aLen: PtrInt; aTotal: Int64);
var
  kind: TLlmErrorKind;
begin
  kind := Tripped;
  if kind <> lekUnknown then
    RaiseTripped(kind, false);
  if (fMaxBytes > 0) and (aTotal + aLen > fMaxBytes) then
    ELlmClient.RaiseKind(lekProtocol, 0, '', false,
      '%: the answer exceeds MaxResponseBytes = %', [fWhat, fMaxBytes]);
end;

procedure TLlmCall.AfterBody;
begin
  // the time spent in the sink (a stream callback) does not count
  Arm(fIdleMs, lekTimeoutIdle);
end;


{ ************ TLlmCallStream }

constructor TLlmCallStream.Create(aCall: TLlmCall; aDest: TStream);
begin
  inherited Create;
  fCall := aCall;
  fDest := aDest;
end;

destructor TLlmCallStream.Destroy;
begin
  fDest.Free;
  inherited Destroy;
end;

function TLlmCallStream.Write(const Buffer; Count: Longint): Longint;
begin
  fCall.BeforeBody(Count, fSize);
  try
    result := fDest.Write(Buffer, Count);
  except
    fCall.fSinkRaised := true;
    raise;
  end;
  if result > 0 then
  begin
    inc(fPosition, result);
    inc(fSize, result);
  end;
  fCall.AfterBody;
end;

function TLlmCallStream.Read(var Buffer; Count: Longint): Longint;
begin
  result := 0; // write-only sink
end;


{ ************ running a call }

function LlmUrl(const aBaseUrl, aEndpoint: RawUtf8): RawUtf8;
begin
  result := aBaseUrl;
  // tolerate a trailing slash on the configured base URL
  if (result <> '') and (result[length(result)] = '/') then
    SetLength(result, length(result) - 1);
  result := result + aEndpoint;
end;

function LlmIdempotencyHeaders(const aHeaders: RawUtf8;
  const aConfig: TLlmProviderConfig; const aRequestKey, aWhat: RawUtf8): RawUtf8;
var
  key: RawUtf8;
begin
  result := aHeaders;
  key := aRequestKey;
  if key = '' then
    if aConfig.AutoIdempotencyKey then
      key := CardinalToHexLower(Random32) + CardinalToHexLower(Random32) +
             CardinalToHexLower(Random32) + CardinalToHexLower(Random32)
    else
      exit;
  if not LlmIdempotencyKeyValid(key) then
    ELlmClient.RaiseKind(lekUnknown, 0, '', true,
      '%: IdempotencyKey must be 1 to 200 characters of A-Z a-z 0-9 . _ : -',
      [aWhat]);
  if result <> '' then
    result := result + #13#10;
  result := result + 'Idempotency-Key: ' + key;
end;

procedure LlmCheckRequestBytes(const aConfig: TLlmProviderConfig;
  const aBody, aWhat: RawUtf8);
begin
  if (aConfig.MaxRequestBytes > 0) and
     (length(aBody) > aConfig.MaxRequestBytes) then
    ELlmClient.RaiseKind(lekUnknown, 0, '', true,
      '%: the request body has % bytes, MaxRequestBytes is %',
      [aWhat, length(aBody), aConfig.MaxRequestBytes]);
end;

// the whole body of the 2xx answer to one request
function CallBody(aCall: TLlmCall; const aMethod, aPath, aHeaders,
  aBody: RawUtf8): RawUtf8;
var
  sink: TLlmCallStream;
  status: integer;
begin
  sink := TLlmCallStream.Create(aCall, TRawByteStringStream.Create);
  try
    status := aCall.Exchange(aMethod, aPath, aHeaders, aBody, sink);
    result := TRawByteStringStream(sink.Dest).DataString;
  finally
    sink.Free;
  end;
  if (status < 200) or (status >= 300) then
    ELlmClient.RaiseKind(lekHttpStatus, status, result, false, '%: HTTP % - %',
      [aCall.fWhat, status, LlmEllipsize(result)]);
end;

function LlmCallJson(aCall: TLlmCall; const aPath, aHeaders,
  aBody: RawUtf8): RawUtf8;
begin
  result := CallBody(aCall, 'POST', aPath, aHeaders, aBody);
end;

function LlmGet(const aConfig: TLlmProviderConfig; const aEndpoint: RawUtf8;
  const aCancel: ILlmCancel): RawUtf8;
var
  call: TLlmCall;
  path: RawUtf8;
begin
  call := TLlmCall.Create(aConfig, aCancel, {stream=}true, 'LlmGet');
  try
    call.Connect(LlmUrl(aConfig.BaseUrl, aEndpoint), path);
    if (aConfig.AuthScheme = lasBearer) and (aConfig.ApiKey <> '') then
      call.Socket.AuthBearer := TrimU(aConfig.ApiKey);
    result := CallBody(call, 'GET', path,
      'Accept: application/json'#13#10'Accept-Encoding: identity', '');
  finally
    call.Free;
  end;
end;

procedure LlmCallSse(aCall: TLlmCall; const aPath, aHeaders, aBody: RawUtf8;
  aSse: TLlmSseStreamBase);
var
  sink: TLlmCallStream;
  status: integer;
begin
  aSse.OnHalt := aCall.Halted; // no event after a stop, not even in this chunk
  sink := TLlmCallStream.Create(aCall, aSse); // owns aSse from now on
  try
    status := aCall.Post(aPath, aHeaders, aBody, sink);
    aSse.Flush; // emit a final event delivered without a closing newline
    if aCall.Halted then // a cancel in the callback of that final event
      aCall.RaiseTripped(aCall.Tripped, false);
    if (status < 200) or (status >= 300) then
      // a non-2xx body is a JSON error (not SSE): RawBody keeps it readable
      ELlmClient.RaiseKind(lekHttpStatus, status, aSse.RawBody, false,
        '%: HTTP % - %', [aCall.fWhat, status, LlmEllipsize(aSse.RawBody)]);
    // An inband error arrives with HTTP 200, so the status check above cannot
    // see it.
    if aSse.StreamError <> '' then
      ELlmClient.RaiseKind(lekProvider, status, aSse.StreamError, false,
        '%: stream error - %', [aCall.fWhat, LlmEllipsize(aSse.StreamError)]);
    // No terminal event on a 2xx means the body ended early - a proxy that
    // terminated the chunked body cleanly, or `Connection: close` without a
    // Content-Length. These are the quiet ones, and they used to pass for a
    // complete answer. ChatStream returns nothing, so the caller cannot check
    // this itself.
    if not aSse.Done then
      ELlmClient.RaiseKind(lekProtocol, status, '', false,
        '%: the stream ended without its terminal event - the answer is ' +
        'truncated (% characters received)', [aCall.fWhat, length(aSse.FullText)]);
  finally
    sink.Free; // frees aSse
  end;
end;


{ ************ TLlmClient methods }

function TLlmClient.Config: TLlmProviderConfig;
begin
  result := fConfig;
end;

function TLlmClient.NewCall(const aEndpoint: RawUtf8;
  const aCancel: ILlmCancel; aStream: boolean; const aWhat: RawUtf8;
  out aPath: RawUtf8): TLlmCall;
begin
  result := TLlmCall.Create(fConfig, aCancel, aStream, aWhat);
  try
    result.Connect(LlmUrl(fConfig.BaseUrl, aEndpoint), aPath);
    // trim defensively: a stray CR/space in the key (e.g. from a CRLF .env)
    // would inject a bad byte into the Authorization header
    if (fConfig.AuthScheme = lasBearer) and (fConfig.ApiKey <> '') then
      result.Socket.AuthBearer := TrimU(fConfig.ApiKey);
  except
    result.Free; // do not leak the open socket
    raise;
  end;
end;

function TLlmClient.ChatComplete(const aRequest: TLlmChatRequest): TLlmChatResponse;
var
  call: TLlmCall;
  path, body, headers: RawUtf8;
begin
  body := OpenAIChatRequestJson(aRequest, {stream=}false, fConfig.ReasoningField,
    fConfig.MaxTokensField);
  // before connecting: a refused key leaves no socket open
  headers := LlmIdempotencyHeaders(
    'Accept: application/json'#13#10'Accept-Encoding: identity', fConfig,
    aRequest.IdempotencyKey, 'ChatComplete');
  LlmCheckRequestBytes(fConfig, body, 'ChatComplete');
  call := NewCall('/chat/completions', aRequest.Cancel, false, 'ChatComplete',
    path);
  try
    body := LlmCallJson(call, path, headers, body);
  finally
    call.Free;
  end;
  result := ParseOpenAIChatResponse(body);
end;

function TLlmClient.Embeddings(const aModel: RawUtf8;
  const aInput: TRawUtf8DynArray): TLlmEmbeddingDynArray;
var
  call: TLlmCall;
  path, body: RawUtf8;
begin
  body := OpenAIEmbeddingsRequestJson(aModel, aInput);
  LlmCheckRequestBytes(fConfig, body, 'Embeddings');
  call := NewCall('/embeddings', nil, false, 'Embeddings', path);
  try
    body := LlmCallJson(call, path,
      'Accept: application/json'#13#10'Accept-Encoding: identity', body);
  finally
    call.Free;
  end;
  result := ParseOpenAIEmbeddings(body);
end;

procedure TLlmClient.ChatStream(const aRequest: TLlmChatRequest;
  const aOnDelta: TLlmStreamDeltaEvent);
var
  call: TLlmCall;
  path, body, headers: RawUtf8;
begin
  body := OpenAIChatRequestJson(aRequest, {stream=}true, fConfig.ReasoningField,
    fConfig.MaxTokensField);
  // no compression: GetBody streams each chunk into the sink live, but it
  // refuses a Content-Encoding'd body
  headers := LlmIdempotencyHeaders(
    'Accept: text/event-stream'#13#10'Accept-Encoding: identity', fConfig,
    aRequest.IdempotencyKey, 'ChatStream');
  LlmCheckRequestBytes(fConfig, body, 'ChatStream');
  call := NewCall('/chat/completions', aRequest.Cancel, true, 'ChatStream',
    path);
  try
    LlmCallSse(call, path, headers, body, TLlmSseStream.Create(aOnDelta));
  finally
    call.Free;
  end;
end;


initialization
  LlmWatchdogLock.Init;

finalization
  LlmWatchdog.Free; // stops and waits for the thread
  LlmWatchdogLock.Done;

end.
