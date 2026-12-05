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
    /// socket connect/receive timeout in milliseconds (0 = library default)
    TimeoutMs: integer;
    /// optional cap on the total streamed response size in bytes (0 = unlimited)
    // - guards ChatStream against a runaway/oversized stream: the per-chunk
    //   global MaxHttpChunkSize bounds one chunk, this bounds the cumulative body
    MaxResponseBytes: Int64;
    /// the message field a TLlmMessage.Reasoning goes back in
    // - '' is reasoning_content (DeepSeek requires it with tools, vLLM gives
    //   it to the chat template); OllamaConfig sets reasoning, the only name
    //   Ollama's OpenAI endpoint reads
    ReasoningField: RawUtf8;
  end;

  /// raised on transport or provider errors
  ELlmClient = class(ESynException);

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
function OpenAIChatRequestJson(const aRequest: TLlmChatRequest;
  aStream: boolean; const aReasoningField: RawUtf8 = ''): RawUtf8;

/// parse a (non-streamed) OpenAI Chat Completions response into the neutral record
function ParseOpenAIChatResponse(const aJson: RawUtf8): TLlmChatResponse;

/// build the OpenAI Embeddings request JSON for a model + input texts
function OpenAIEmbeddingsRequestJson(const aModel: RawUtf8;
  const aInput: TRawUtf8DynArray): RawUtf8;

/// parse an OpenAI Embeddings response (data[].embedding) into vectors
// - honours each item's "index" field (the provider may reorder data[]), so a
//   batch response is mapped back to input order rather than array position
function ParseOpenAIEmbeddings(const aJson: RawUtf8): TLlmEmbeddingDynArray;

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

/// the member aName of the JSON object at aJson, its value as written
// - the names are compared decoded and exactly (no case folding): a name
//   written with escapes is found as the one it means
// - returns how many members carry the name (the caller decides about a name
//   given twice) and the text of the first one's value in aValue..aValueEnd
//   (with the whitespace after it),
//   -1 when aJson holds no JSON object (the text after it is not looked at)
// - the value is left as written: a number read into a double may change
//   (1.00000000000000001 is 1 as a double)
// - check the text with LlmJsonIsOneValue first: the walk itself is not
//   strict about what lies between the members
function LlmJsonMember(aJson: PUtf8Char; const aName: RawUtf8;
  out aValue, aValueEnd: PUtf8Char): integer;


type
  /// OpenAI-wire LLM client driving OpenAI, LiteLLM and Ollama via config
  TLlmClient = class(TInterfacedObject, ILlmClient)
  protected
    fConfig: TLlmProviderConfig;
    // open a fresh connection to BaseUrl + aEndpoint; returns the request path in
    // aPath; sets the bearer header when configured
    function Connect(const aEndpoint: RawUtf8; out aPath: RawUtf8): THttpClientSocket;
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
  aStream: boolean; const aReasoningField: RawUtf8): RawUtf8;
var
  body, messages, tools, tool, fn: variant;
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
    _Safe(body)^.AddValue('max_tokens', aRequest.MaxTokens);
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
    ELlmClient.RaiseUtf8('ParseOpenAIChatResponse: not a JSON object: %',
      [LlmEllipsize(aJson)]);
  // A provider error object served with a 2xx status: the status check
  // upstream cannot see it, and it is the shape a shim most often gets wrong.
  // Judged by the VALUE, never by the key alone: a server built around a fixed
  // response struct (Go, Rust, anything statically typed) serializes
  // "error":null on success, and rejecting on key presence would discard every
  // perfectly good answer it ever sends.
  err := LlmProviderError(d);
  if err <> '' then
    ELlmClient.RaiseUtf8('ParseOpenAIChatResponse: provider error: %',
      [LlmEllipsize(err)]);
  // not merely "there is a choices array": `{"choices":[{}]}` and
  // `{"choices":[null]}` both survive a count check and yield an empty answer -
  // exactly the silent shape this guard exists to stop
  if (d^.A['choices']^.Count = 0) or
     (d^.A['choices']^._[0]^.O['message']^.Count = 0) then
    ELlmClient.RaiseUtf8('ParseOpenAIChatResponse: no usable choice: %',
      [LlmEllipsize(aJson)]);
  result.Raw := v;
  result.Model := d^.U['model'];
  choice := d^.A['choices']^._[0];
  result.FinishReason := ToLlmFinishReason(choice^.U['finish_reason']);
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

function LlmJsonMember(aJson: PUtf8Char; const aName: RawUtf8;
  out aValue, aValueEnd: PUtf8Char): integer;
var
  p, e: PUtf8Char;
  name: RawUtf8;
  v: variant;
  n: integer;
  skip: boolean;
begin
  result := -1;
  aValue := nil;
  aValueEnd := nil;
  if aJson = nil then
    exit;
  p := GotoNextNotSpace(aJson);
  if p^ <> '{' then
    exit;
  n := 0;
  p := GotoNextNotSpace(p + 1);
  if p^ <> '}' then
    repeat
      if p^ <> '"' then
        exit;
      e := LlmJsonStringEnd(p); // the name, without the whitespace after it
      if e = nil then
        exit;
      FastSetString(name, p, e - p);
      skip := false;
      if PosExChar('\', name) = 0 then
        name := copy(name, 2, length(name) - 2)
      else
      begin
        // decoded by the document parser, only to be compared; a name it
        // does not decode matches none, the walk goes on
        v := _JsonFast('[' + name + ']');
        if (_Safe(v)^.Count <> 1) or not VarIsString(_Safe(v)^.Values[0]) then
          skip := true
        else
          name := VariantToUtf8(_Safe(v)^.Values[0]);
      end;
      p := GotoNextNotSpace(e);
      if p^ <> ':' then
        exit;
      p := GotoNextNotSpace(p + 1);
      e := LlmJsonStrictEnd(p, LLM_JSON_FORMAT_DEPTH);
      if e = nil then
        exit;
      if not skip and (name = aName) then
      begin
        if n = 0 then
        begin
          aValue := p;
          aValueEnd := e;
        end;
        inc(n);
      end;
      p := GotoNextNotSpace(e);
      if p^ = ',' then
        p := GotoNextNotSpace(p + 1)
      else if p^ = '}' then
        break
      else
        exit;
    until false;
  result := n;
end;

function TLlmClient.Config: TLlmProviderConfig;
begin
  result := fConfig;
end;

function TLlmClient.Connect(const aEndpoint: RawUtf8;
  out aPath: RawUtf8): THttpClientSocket;
var
  url: RawUtf8;
  timeout: cardinal;
begin
  url := fConfig.BaseUrl;
  // tolerate a trailing slash on the configured base URL
  if (url <> '') and (url[length(url)] = '/') then
    SetLength(url, length(url) - 1);
  url := url + aEndpoint;
  if fConfig.TimeoutMs > 0 then
    timeout := fConfig.TimeoutMs
  else
    timeout := 30000;
  result := THttpClientSocket.OpenUri(url, aPath, '', timeout, nil);
  try
    // trim defensively: a stray CR/space in the key (e.g. from a CRLF .env)
    // would inject a bad byte into the Authorization header
    if (fConfig.AuthScheme = lasBearer) and (fConfig.ApiKey <> '') then
      result.AuthBearer := TrimU(fConfig.ApiKey);
  except
    result.Free; // do not leak the open socket if header setup fails
    raise;
  end;
end;

function TLlmClient.ChatComplete(const aRequest: TLlmChatRequest): TLlmChatResponse;
var
  sock: THttpClientSocket;
  path, body: RawUtf8;
  status: integer;
begin
  body := OpenAIChatRequestJson(aRequest, {stream=}false, fConfig.ReasoningField);
  sock := Connect('/chat/completions', path);
  try
    status := LlmPostOnce(sock, path,
      'Accept: application/json'#13#10'Accept-Encoding: identity', body, nil);
    if (status < 200) or (status >= 300) then
      ELlmClient.RaiseUtf8('ChatComplete: HTTP % - %', [status, sock.Content]);
    result := ParseOpenAIChatResponse(sock.Content);
  finally
    sock.Free;
  end;
end;

function TLlmClient.Embeddings(const aModel: RawUtf8;
  const aInput: TRawUtf8DynArray): TLlmEmbeddingDynArray;
var
  sock: THttpClientSocket;
  path, body: RawUtf8;
  status: integer;
begin
  body := OpenAIEmbeddingsRequestJson(aModel, aInput);
  sock := Connect('/embeddings', path);
  try
    status := LlmPostOnce(sock, path,
      'Accept: application/json'#13#10'Accept-Encoding: identity', body, nil);
    if (status < 200) or (status >= 300) then
      ELlmClient.RaiseUtf8('Embeddings: HTTP % - %', [status, sock.Content]);
    result := ParseOpenAIEmbeddings(sock.Content);
  finally
    sock.Free;
  end;
end;

procedure TLlmClient.ChatStream(const aRequest: TLlmChatRequest;
  const aOnDelta: TLlmStreamDeltaEvent);
var
  sock: THttpClientSocket;
  path, body: RawUtf8;
  sse: TLlmSseStream;
  outStream: TStream;
  status: integer;
begin
  body := OpenAIChatRequestJson(aRequest, {stream=}true, fConfig.ReasoningField);
  sock := Connect('/chat/completions', path);
  try
    sse := TLlmSseStream.Create(aOnDelta);
    outStream := sse; // until/unless wrapped, freeing outStream frees sse
    try
      // an optional cap forwards every chunk to sse but raises past the limit;
      // the wrapper owns sse and frees it - so we only ever free outStream
      if fConfig.MaxResponseBytes > 0 then
        outStream := TLimitedStreamWriter.Create(sse, fConfig.MaxResponseBytes);
      // no compression: GetBody streams each chunk into sse.Write live, but it
      // refuses a Content-Encoding'd body
      status := LlmPostOnce(sock, path,
        'Accept: text/event-stream'#13#10'Accept-Encoding: identity', body,
        outStream);
      sse.Flush; // emit a final event delivered without a closing newline
      if (status < 200) or (status >= 300) then
        // a non-2xx body is a JSON error (not SSE): RawBody keeps it readable
        ELlmClient.RaiseUtf8('ChatStream: HTTP % - %', [status, sse.RawBody]);
      // An inband error arrives with HTTP 200, so the status check above cannot
      // see it.
      if sse.StreamError <> '' then
        ELlmClient.RaiseUtf8('ChatStream: stream error - %',
          [LlmEllipsize(sse.StreamError)]);
      // No terminal event on a 2xx means the body ended early - a proxy that
      // terminated the chunked body cleanly, or `Connection: close` without a
      // Content-Length. The usual abort is loud (mORMot raises ENetSock); these
      // are the quiet ones, and they used to pass for a complete answer.
      // ChatStream returns nothing, so the caller cannot check this itself.
      if not sse.Done then
        ELlmClient.RaiseUtf8('ChatStream: the stream ended without its terminal event - the answer is truncated (% characters received)', [length(sse.FullText)]);
    finally
      outStream.Free; // frees sse (directly, or via the owning wrapper)
    end;
  finally
    sock.Free;
  end;
end;

end.
