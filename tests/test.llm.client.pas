// - regression tests for mormot.ai.llm (request building + response parsing)
unit test.llm.client;

interface

{$I mormot.defines.inc}

uses
  sysutils,
  mormot.core.base,
  mormot.core.text,
  mormot.core.variants,
  mormot.core.json,
  mormot.core.os,
  mormot.core.test,
  mormot.net.http,
  mormot.net.server,
  mormot.ai.llm.types,
  mormot.ai.llm,
  mormot.ai.llm.openai,
  mormot.ai.llm.anthropic;

type
  TTestLlmClient = class(TSynTestCase)
  published
    procedure RequestJsonMinimal;
    procedure RequestJsonWithToolsAndParams;
    procedure RequestJsonVision;
    procedure VisionDefaultMediaType;
    procedure ResponseParsing;
    procedure ProviderConfigs;
    procedure ExtraOverridesWithoutDuplicateKey;
    procedure AssistantToolOnlyOmitsContent;
    procedure EmbeddingsRequestJson;
    procedure EmbeddingsParsing;
    procedure EmbeddingsParsingReordered;
    procedure EmbeddingsParsingNoIndex;
    procedure EmbeddingsSurviveAThousandSeparatorLocale;
    procedure ToolSchemaFloatsStayNumeric;
    procedure NonChatBodyIsRefusedNotSilentlyEmpty;
    procedure ExtraCannotOverrideTheTransportMode;
    procedure FalsyErrorKeyIsNotAProviderError;
    procedure ReasoningRoundTrip;
    /// a provider call that times out is not sent again: mORMot's client
    // retries once by itself unless told the call is the retry already
    // (LlmPostOnce) - a second POST could run and bill the call twice
    procedure ProviderPostIsNeverRepeated;
  end;


implementation

type
  /// a provider that counts the requests and answers too late
  TSlowProvider = class
  public
    Count: integer;
    function OnRequest(Ctxt: THttpServerRequestAbstract): cardinal;
  end;

function TSlowProvider.OnRequest(Ctxt: THttpServerRequestAbstract): cardinal;
begin
  LockedInc32(@Count);
  SleepHiRes(1000); // past the client's timeout
  Ctxt.OutContent := '{}';
  Ctxt.OutContentType := 'application/json';
  result := HTTP_SUCCESS;
end;

/// set the RTL's global thousand separator, return the previous one
// - FPC: DefaultFormatSettings; Delphi XE and up: FormatSettings; older Delphi
//   (7): the plain SysUtils global, there is no settings record yet
function SwapThousandSeparator(aNew: char): char;
begin
  {$ifdef FPC}
  result := DefaultFormatSettings.ThousandSeparator;
  DefaultFormatSettings.ThousandSeparator := aNew;
  {$else}
  {$ifdef ISDELPHIXE}
  result := FormatSettings.ThousandSeparator;
  FormatSettings.ThousandSeparator := aNew;
  {$else}
  result := ThousandSeparator;
  ThousandSeparator := aNew;
  {$endif ISDELPHIXE}
  {$endif FPC}
end;

// count non-overlapping occurrences of aSub in aText
function CountSubstr(const aSub, aText: RawUtf8): integer;
var
  n: PtrInt;
begin
  result := 0;
  n := 1;
  repeat
    n := PosEx(aSub, aText, n);
    if n = 0 then
      break;
    inc(result);
    inc(n, length(aSub));
  until false;
end;

{ TTestLlmClient }

procedure TTestLlmClient.RequestJsonMinimal;
var
  jv: variant;
  req: TLlmChatRequest;
  msgs: TLlmMessageDynArray;
  json: RawUtf8;
  d, m0: PDocVariantData;
begin
  SetLength(msgs, 2);
  msgs[0] := LlmMessage(lrSystem, 'You are terse.');
  msgs[1] := LlmMessage(lrUser, 'Hi');
  req := LlmChatRequest('gpt-4o-mini', msgs);

  json := OpenAIChatRequestJson(req, {stream=}false);
  jv := _Json(json);
  d := _Safe(jv);
  CheckEqual(d^.U['model'], 'gpt-4o-mini', 'model');
  Check(Pos(RawUtf8('"stream":false'), json) > 0, 'stream false present');
  // omitted fields must be absent (sentinel Temperature=-1, MaxTokens=0)
  Check(Pos(RawUtf8('"temperature"'), json) = 0, 'temperature omitted');
  Check(Pos(RawUtf8('"max_tokens"'), json) = 0, 'max_tokens omitted');
  Check(Pos(RawUtf8('"tools"'), json) = 0, 'tools omitted');
  CheckEqual(d^.A['messages']^.Count, 2, 'two messages');
  m0 := d^.A['messages']^._[0];
  CheckEqual(m0^.U['role'], 'system', 'first role');
  CheckEqual(m0^.U['content'], 'You are terse.', 'first content');
  CheckEqual(d^.A['messages']^._[1]^.U['role'], 'user', 'second role');
end;

procedure TTestLlmClient.RequestJsonWithToolsAndParams;
var
  jv: variant;
  req: TLlmChatRequest;
  msgs: TLlmMessageDynArray;
  json: RawUtf8;
  d, tool0, fn, params: PDocVariantData;
begin
  SetLength(msgs, 1);
  msgs[0] := LlmMessage(lrUser, 'Weather in NYC?');
  req := LlmChatRequest('gpt-4o', msgs);
  req.Temperature := 0.7;
  req.MaxTokens := 256;
  SetLength(req.Tools, 1);
  req.Tools[0].Name := 'get_weather';
  req.Tools[0].Description := 'Get the weather for a location';
  req.Tools[0].ParametersJson :=
    '{"type":"object","properties":{"loc":{"type":"string"}},"required":["loc"]}';

  json := OpenAIChatRequestJson(req, {stream=}true);
  jv := _Json(json);
  d := _Safe(jv);
  Check(Pos(RawUtf8('"stream":true'), json) > 0, 'stream true');
  Check(Pos(RawUtf8('"temperature":0.7'), json) > 0, 'temperature present');
  Check(Pos(RawUtf8('"max_tokens":256'), json) > 0, 'max_tokens present');
  CheckEqual(d^.A['tools']^.Count, 1, 'one tool');
  tool0 := d^.A['tools']^._[0];
  CheckEqual(tool0^.U['type'], 'function', 'tool type');
  fn := tool0^.O['function'];
  CheckEqual(fn^.U['name'], 'get_weather', 'tool name');
  // the raw JSON-Schema must be embedded as a real nested object, not a string
  params := fn^.O['parameters'];
  CheckEqual(params^.U['type'], 'object', 'parameters is an object');
  CheckEqual(params^.O['properties']^.O['loc']^.U['type'], 'string', 'nested schema');
end;

procedure TTestLlmClient.RequestJsonVision;
var
  jv: variant;
  req: TLlmChatRequest;
  msgs: TLlmMessageDynArray;
  imgs: TLlmImageDynArray;
  json: RawUtf8;
  content, p0, p1, p2: PDocVariantData;
begin
  // a multimodal user turn: text + a base64 image + a URL image
  SetLength(imgs, 2);
  imgs[0] := LlmImageBase64('image/png', 'AAAA');
  imgs[1] := LlmImageUrl('https://example.com/cat.png');
  SetLength(msgs, 1);
  msgs[0] := LlmImageMessage(lrUser, 'What is in these?', imgs);
  req := LlmChatRequest('gpt-4o-mini', msgs);

  json := OpenAIChatRequestJson(req, {stream=}false);
  // content is an array of typed parts, not a plain string
  jv := _Json(json);
  content := _Safe(jv)^.A['messages']^._[0]^.A['content'];
  CheckEqual(content^.Count, 3, 'text part + two image parts');
  p0 := content^._[0];
  CheckEqual(p0^.U['type'], 'text', 'first part is text');
  CheckEqual(p0^.U['text'], 'What is in these?', 'text content');
  p1 := content^._[1];
  CheckEqual(p1^.U['type'], 'image_url', 'second part is image_url');
  // base64 is inlined as a data: URI
  CheckEqual(p1^.O['image_url']^.U['url'], 'data:image/png;base64,AAAA',
    'base64 image inlined as data URI');
  p2 := content^._[2];
  CheckEqual(p2^.O['image_url']^.U['url'], 'https://example.com/cat.png',
    'URL image passed through');
end;

procedure TTestLlmClient.VisionDefaultMediaType;
var
  img: TLlmImage;
begin
  // a base64 image constructed without a MediaType (bypassing LlmImageBase64)
  // must still serialize to a valid data: URI, not 'data:;base64,...'
  Finalize(img);
  FillCharFast(img, SizeOf(img), 0);
  img.Source := lisBase64;
  img.Data := 'ZZZZ';
  CheckEqual(LlmImageMediaType(img), 'image/png', 'empty media defaults to png');
  CheckEqual(LlmImageDataUri(img), 'data:image/png;base64,ZZZZ',
    'data URI uses the default media type');
  // an explicit media type is preserved
  img.MediaType := 'image/webp';
  CheckEqual(LlmImageDataUri(img), 'data:image/webp;base64,ZZZZ',
    'explicit media type wins');
end;

procedure TTestLlmClient.ResponseParsing;
const
  RESP_JSON =
    '{"id":"chatcmpl-1","model":"llama3.2","choices":[{"index":0,' +
    '"message":{"role":"assistant","content":"Hi there",' +
    '"tool_calls":[{"id":"call_1","type":"function","function":' +
    '{"name":"get_weather","arguments":"{\"loc\":\"NYC\"}"}}]},' +
    '"finish_reason":"tool_calls"}],' +
    '"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}';
var
  r: TLlmChatResponse;
begin
  r := ParseOpenAIChatResponse(RESP_JSON);
  CheckEqual(r.Model, 'llama3.2', 'model');
  CheckEqual(r.Content, 'Hi there', 'content');
  Check(r.FinishReason = lfrToolCalls, 'finish reason');
  CheckEqual(length(r.ToolCalls), 1, 'one tool call');
  CheckEqual(r.ToolCalls[0].Id, 'call_1', 'tool call id');
  CheckEqual(r.ToolCalls[0].Name, 'get_weather', 'tool call name');
  CheckEqual(r.ToolCalls[0].ArgumentsJson, '{"loc":"NYC"}', 'tool call args');
  CheckEqual(r.Usage.PromptTokens, 5, 'prompt tokens');
  CheckEqual(r.Usage.TotalTokens, 7, 'total tokens');
end;

procedure TTestLlmClient.ProviderConfigs;
var
  c: TLlmProviderConfig;
begin
  c := OpenAIConfig('sk-test');
  CheckEqual(c.BaseUrl, 'https://api.openai.com/v1', 'openai base url');
  Check(c.AuthScheme = lasBearer, 'openai bearer');
  CheckEqual(c.DefaultModel, 'gpt-4o-mini', 'openai default model');

  c := OllamaConfig('http://172.16.122.3:11434/v1', 'llama3.2');
  CheckEqual(c.BaseUrl, 'http://172.16.122.3:11434/v1', 'ollama base url');
  Check(c.AuthScheme = lasNone, 'ollama no auth');

  c := LiteLLMConfig('http://proxy:4000/v1', 'sk-litellm', 'claude-3-5-sonnet');
  Check(c.AuthScheme = lasBearer, 'litellm bearer');
  CheckEqual(c.DefaultModel, 'claude-3-5-sonnet', 'litellm model');
end;

procedure TTestLlmClient.ExtraOverridesWithoutDuplicateKey;
var
  jv: variant;
  req: TLlmChatRequest;
  msgs: TLlmMessageDynArray;
  json: RawUtf8;
  d: PDocVariantData;
begin
  SetLength(msgs, 1);
  msgs[0] := LlmMessage(lrUser, 'hi');
  req := LlmChatRequest('base-model', msgs);
  // Extra repeats 'model' (override) and adds 'seed' (passthrough)
  req.Extra := _ObjFast(['model', 'override-model', 'seed', 7]);

  json := OpenAIChatRequestJson(req, {stream=}false);
  // the merge must overwrite, not append a second "model" key (invalid JSON)
  CheckEqual(CountSubstr('"model"', json), 1, 'model key appears once');
  jv := _Json(json);
  d := _Safe(jv);
  CheckEqual(d^.U['model'], 'override-model', 'Extra overrides the base model');
  CheckEqual(d^.I['seed'], 7, 'Extra passthrough field merged');
end;

procedure TTestLlmClient.AssistantToolOnlyOmitsContent;
var
  jv: variant;
  req: TLlmChatRequest;
  msgs: TLlmMessageDynArray;
  am: TLlmMessage;
  json: RawUtf8;
  m0: PDocVariantData;
begin
  // an assistant turn that only calls a tool: content must be omitted, not ""
  am := LlmMessage(lrAssistant, '');
  SetLength(am.ToolCalls, 1);
  am.ToolCalls[0].Id := 'c1';
  am.ToolCalls[0].Name := 'f';
  am.ToolCalls[0].ArgumentsJson := '{}';
  SetLength(msgs, 1);
  msgs[0] := am;
  req := LlmChatRequest('m', msgs);

  json := OpenAIChatRequestJson(req, {stream=}false);
  Check(Pos(RawUtf8('"content":""'), json) = 0, 'no empty-string content');
  jv := _Json(json);
  m0 := _Safe(jv)^.A['messages']^._[0];
  Check(m0^.GetValueIndex('content') < 0, 'content omitted for tool-only assistant');
  CheckEqual(m0^.A['tool_calls']^.Count, 1, 'tool_calls present');
end;

procedure TTestLlmClient.EmbeddingsRequestJson;
var
  jv: variant;
  input: TRawUtf8DynArray;
  json: RawUtf8;
  d: PDocVariantData;
begin
  SetLength(input, 2);
  input[0] := 'Hund';
  input[1] := 'Katze';
  json := OpenAIEmbeddingsRequestJson('text-embedding-3-small', input);
  jv := _Json(json);
  d := _Safe(jv);
  CheckEqual(d^.U['model'], 'text-embedding-3-small', 'model');
  // input must be a real JSON string array, in order, not a single string
  CheckEqual(d^.A['input']^.Count, 2, 'two inputs');
  CheckEqual(VariantToUtf8(d^.A['input']^.Values[0]), 'Hund', 'first input');
  CheckEqual(VariantToUtf8(d^.A['input']^.Values[1]), 'Katze', 'second input');
end;

procedure TTestLlmClient.EmbeddingsParsing;
const
  EMB_RESP =
    '{"object":"list","data":[' +
    '{"object":"embedding","index":0,"embedding":[0.1,0.2,0.3]},' +
    '{"object":"embedding","index":1,"embedding":[0.4,0.5,0.6]}],' +
    '"model":"text-embedding-3-small","usage":{"prompt_tokens":4,"total_tokens":4}}';
var
  vecs: TLlmEmbeddingDynArray;
begin
  vecs := ParseOpenAIEmbeddings(EMB_RESP);
  CheckEqual(length(vecs), 2, 'one vector per input');
  CheckEqual(length(vecs[0]), 3, 'vector dimension');
  CheckSame(vecs[0][0], 0.1, 1e-4, 'first component');
  CheckSame(vecs[0][2], 0.3, 1e-4, 'third component');
  CheckSame(vecs[1][0], 0.4, 1e-4, 'second vector first component');
end;

procedure TTestLlmClient.EmbeddingsParsingReordered;
const
  // data[] returned out of order: index 1 before index 0 - the parser must map
  // each vector by its "index", not by array position
  EMB_RESP =
    '{"object":"list","data":[' +
    '{"object":"embedding","index":1,"embedding":[0.4,0.5,0.6]},' +
    '{"object":"embedding","index":0,"embedding":[0.1,0.2,0.3]}],' +
    '"model":"text-embedding-3-small","usage":{"prompt_tokens":4,"total_tokens":4}}';
var
  vecs: TLlmEmbeddingDynArray;
begin
  vecs := ParseOpenAIEmbeddings(EMB_RESP);
  CheckEqual(length(vecs), 2, 'one vector per input');
  // vec for input 0 must be [0.1..] even though it arrived second
  CheckSame(vecs[0][0], 0.1, 1e-4, 'index 0 mapped to slot 0');
  CheckSame(vecs[1][0], 0.4, 1e-4, 'index 1 mapped to slot 1');
end;

procedure TTestLlmClient.EmbeddingsParsingNoIndex;
const
  // a provider that omits the "index" field: each vector must map to its array
  // position, NOT collapse onto slot 0 (a missing index reads as 0)
  EMB_RESP =
    '{"object":"list","data":[' +
    '{"object":"embedding","embedding":[0.1,0.2,0.3]},' +
    '{"object":"embedding","embedding":[0.4,0.5,0.6]}],' +
    '"model":"text-embedding-3-small"}';
var
  vecs: TLlmEmbeddingDynArray;
begin
  vecs := ParseOpenAIEmbeddings(EMB_RESP);
  CheckEqual(length(vecs), 2, 'one vector per input');
  CheckSame(vecs[0][0], 0.1, 1e-4, 'first item -> slot 0 (not collapsed)');
  CheckSame(vecs[1][0], 0.4, 1e-4, 'second item -> slot 1 by position');
end;


procedure TTestLlmClient.EmbeddingsSurviveAThousandSeparatorLocale;
const
  // real embedding values: ten significant digits and an exponent. The
  // existing tests only use 0.1..0.6, which fit into varCurrency - the parser
  // never even reaches the path this test is about.
  EMB_RESP =
    '{"object":"list","data":[' +
    '{"object":"embedding","index":0,' +
    '"embedding":[-0.0069619063,0.12345678,4.9e-5]}],' +
    '"model":"text-embedding-3-small"}';
var
  vecs: TLlmEmbeddingDynArray;
  saved: char;
begin
  // A value mORMot cannot hold in currency is stored as TEXT unless the parser
  // was allowed doubles - and reading it back then goes through the RTL's
  // string->float conversion. PrepareFloatStr DELETES every character equal to
  // DefaultFormatSettings.ThousandSeparator, which FPC fills from the OS locale
  // on Windows (LOCALE_STHOUSAND) - a DOT on a German machine. The decimal
  // point of every vector component simply vanishes.
  // Set here rather than trusting the host locale, so the test proves the same
  // thing on the Linux CI as on the German Windows box where it was found.
  saved := SwapThousandSeparator('.');
  try
    vecs := ParseOpenAIEmbeddings(EMB_RESP);
    CheckEqual(length(vecs), 1, 'one vector');
    CheckEqual(length(vecs[0]), 3, 'three components');
    // without the fix these come back as -69619064, 12345678 and 49:
    // off by ten orders of magnitude, silently, and straight into the index
    CheckSame(vecs[0][0], -0.0069619063, 1e-6, 'ten significant digits');
    CheckSame(vecs[0][1], 0.12345678, 1e-6, 'eight decimals');
    CheckSame(vecs[0][2], 4.9e-5, 1e-9, 'exponent notation');
  finally
    SwapThousandSeparator(saved);
  end;
end;


procedure TTestLlmClient.ToolSchemaFloatsStayNumeric;
var
  req: TLlmChatRequest;
  msgs: TLlmMessageDynArray;
  json: RawUtf8;
begin
  // A tool schema is parsed and RE-SERIALIZED into the request body. With the
  // default parser mORMot keeps floats in currency and stores what it cannot
  // hold as text, so a constraint like "minimum":0.12345678 went out as a
  // STRING - an invalid JSON Schema, which the provider is entitled to reject.
  SetLength(msgs, 1);
  msgs[0] := LlmMessage(lrUser, 'hi');
  req := LlmChatRequest('gpt-4o', msgs);
  SetLength(req.Tools, 1);
  req.Tools[0].Name := 'search';
  req.Tools[0].Description := 'search';
  req.Tools[0].ParametersJson :=
    '{"type":"object","properties":{"threshold":{"type":"number",' +
    '"minimum":0.12345678}}}';
  json := OpenAIChatRequestJson(req, {stream=}false);
  Check(Pos(RawUtf8('"minimum":0.12345678'), json) > 0,
    'a float constraint stays a number');
  Check(Pos(RawUtf8('"0.12345678"'), json) = 0, 'and is not quoted');
end;


procedure TTestLlmClient.NonChatBodyIsRefusedNotSilentlyEmpty;

  procedure MustRaise(const aBody: RawUtf8; const aWhat: string);
  var
    resp: TLlmChatResponse;
    raised: boolean;
  begin
    raised := false;
    try
      resp := ParseOpenAIChatResponse(aBody);
    except
      on E: ELlmClient do
        raised := true;
    end;
    Check(raised, aWhat);
  end;

var
  resp: TLlmChatResponse;
begin
  // These bodies used to parse into a completely empty response WITHOUT
  // raising: _Json returns false and _Safe then yields DocVariantDataFake,
  // whose dvoReturnNullForUnknownProperty makes every field read as null. The
  // agent loop sees no tool calls, takes that for an answer and stops in
  // iteration 1 with empty content - the iteration cap never fires, because
  // the loop is left the regular way.
  MustRaise('<html><body>502 Bad Gateway</body></html>', 'proxy HTML is refused');
  MustRaise('{', 'malformed JSON is refused');
  MustRaise('[1,2,3]', 'a JSON array is not a chat completion');
  MustRaise('{"object":"chat.completion","choices":[]}', 'no choices is refused');
  // a provider error served with 2xx - the status check upstream cannot see it
  MustRaise('{"error":{"message":"model overloaded","type":"server_error"}}',
    'a provider error object is refused even on a 2xx');

  // and a real response still parses, including one with empty content (a
  // content filter stop is a legitimate empty answer, not a broken body)
  resp := ParseOpenAIChatResponse(
    '{"model":"gpt-4o","choices":[{"finish_reason":"content_filter",' +
    '"message":{"role":"assistant","content":""}}]}');
  CheckEqual(resp.Content, '', 'a legitimately empty answer still parses');
  Check(resp.FinishReason = lfrContentFilter, 'and keeps its finish reason');
end;


procedure TTestLlmClient.ExtraCannotOverrideTheTransportMode;
var
  req: TLlmChatRequest;
  msgs: TLlmMessageDynArray;
  json: RawUtf8;
begin
  SetLength(msgs, 1);
  msgs[0] := LlmMessage(lrUser, 'hi');
  req := LlmChatRequest('gpt-4o', msgs);
  req.Extra := _ObjFast(['stream', true, 'model', 'override-me']);

  // Extra is merged AFTER the canonical fields and overwrites same-named keys -
  // which is wanted for model, but for `stream` it decides how the ANSWER is
  // read. A ChatComplete with Extra.stream=true parsed an SSE body as JSON: an
  // empty answer on HTTP 200, no exception anywhere.
  json := OpenAIChatRequestJson(req, {stream=}false);
  Check(Pos(RawUtf8('"stream":false'), json) > 0,
    'the call decides the transport, not Extra');
  Check(Pos(RawUtf8('"stream":true'), json) = 0, 'and no second stream key');
  // still overridable where that is the point - this is tested behaviour
  Check(Pos(RawUtf8('"model":"override-me"'), json) > 0,
    'Extra still overrides everything else');

  // and the other direction: ChatStream with Extra.stream=false used to fire no
  // callbacks at all, because every line lacked the data: prefix
  req.Extra := _ObjFast(['stream', false]);
  json := OpenAIChatRequestJson(req, {stream=}true);
  Check(Pos(RawUtf8('"stream":true'), json) > 0, 'streaming stays streaming');
  Check(Pos(RawUtf8('"stream":false'), json) = 0, 'no leftover false');
end;


procedure TTestLlmClient.FalsyErrorKeyIsNotAProviderError;
var
  resp: TLlmChatResponse;
  raised: boolean;
begin
  // A server built around a fixed response struct - Go, Rust, anything
  // statically typed - serializes "error":null on SUCCESS. Rejecting on the
  // presence of the key would throw away every good answer it ever sends, and
  // this library lists OpenAI-compatible shims as supported targets.
  resp := ParseOpenAIChatResponse(
    '{"error":null,"model":"gpt-4o","choices":[{"finish_reason":"stop",' +
    '"message":{"role":"assistant","content":"hello"}}]}');
  CheckEqual(resp.Content, 'hello', 'a null error key is not an error');
  resp := ParseOpenAIChatResponse(
    '{"error":false,"model":"gpt-4o","choices":[{"finish_reason":"stop",' +
    '"message":{"role":"assistant","content":"hi"}}]}');
  CheckEqual(resp.Content, 'hi', 'nor a false one');

  // ...while a populated one still is
  raised := false;
  try
    resp := ParseOpenAIChatResponse(
      '{"error":{"message":"overloaded"},"choices":[]}');
  except
    on E: ELlmClient do
      raised := true;
  end;
  Check(raised, 'a populated error object is still refused');

  // and a choice that carries no message is as empty as no choice at all -
  // the count check alone let {"choices":[{}]} through
  raised := false;
  try
    resp := ParseOpenAIChatResponse('{"choices":[{}]}');
  except
    on E: ELlmClient do
      raised := true;
  end;
  Check(raised, 'a choice without a message is refused');
  raised := false;
  try
    resp := ParseOpenAIChatResponse('{"choices":[null]}');
  except
    on E: ELlmClient do
      raised := true;
  end;
  Check(raised, 'and so is a null choice');
end;

procedure TTestLlmClient.ReasoningRoundTrip;

  function Parsed(const aMessage: RawUtf8): TLlmChatResponse;
  begin
    result := ParseOpenAIChatResponse('{"choices":[{"index":0,"message":' +
      aMessage + ',"finish_reason":"stop"}]}');
  end;

var
  req: TLlmChatRequest;
  msgs: TLlmMessageDynArray;
  json: RawUtf8;
begin
  // vLLM, DeepSeek: reasoning_content
  CheckEqual(Parsed('{"role":"assistant","content":"4",' +
    '"reasoning_content":"2+2"}').Reasoning, '2+2', 'reasoning_content');
  // newer vLLM, Ollama, OpenRouter: reasoning
  CheckEqual(Parsed('{"role":"assistant","content":"4","reasoning":"2+2"}').Reasoning,
    '2+2', 'reasoning');
  CheckEqual(Parsed('{"role":"assistant","content":"4","reasoning_content":null,' +
    '"reasoning":"2+2"}').Reasoning, '2+2', 'a null reasoning_content: reasoning');
  CheckEqual(Parsed('{"role":"assistant","content":"4","reasoning_content":"",' +
    '"reasoning":"2+2"}').Reasoning, '2+2', 'an empty reasoning_content: reasoning');
  // only a string is reasoning
  CheckEqual(Parsed('{"role":"assistant","content":"4","reasoning":{"x":1}}').Reasoning,
    '', 'an object is no reasoning');
  CheckEqual(Parsed('{"role":"assistant","content":"4"}').Reasoning, '', 'none');
  // and it goes back as reasoning_content (DeepSeek requires it with tools)
  SetLength(msgs, 3);
  msgs[0] := LlmMessage(lrUser, '2+2?');
  msgs[1] := LlmMessage(lrAssistant, '4');
  msgs[1].Reasoning := 'add';
  msgs[2] := LlmMessage(lrUser, 'and 3+3?');
  req := LlmChatRequest('m', msgs);
  json := OpenAIChatRequestJson(req, {stream=}false);
  CheckEqual(_Safe(_Json(json))^.A['messages']^._[1]^.U['reasoning_content'], 'add',
    'reasoning sent back');
  CheckEqual(CountSubstr('reasoning', json), 1, 'only where there is one');
  // Ollama reads it as reasoning
  json := OpenAIChatRequestJson(req, {stream=}false,
    OllamaConfig('http://localhost:11434/v1', 'm').ReasoningField);
  CheckEqual(_Safe(_Json(json))^.A['messages']^._[1]^.U['reasoning'], 'add',
    'Ollama: reasoning');
  Check(PosEx('reasoning_content', json) = 0, 'Ollama: not reasoning_content');
end;


procedure TTestLlmClient.ProviderPostIsNeverRepeated;
var
  provider: TSlowProvider;
  server: THttpServer;
  port, base, i: integer;
  openai: TLlmClient;
  openaiRef, anthropic: ILlmClient;
  config: TLlmProviderConfig;
  msgs: TLlmMessageDynArray;
  req: TLlmChatRequest;
  inputs: TRawUtf8DynArray;

  procedure Expect(const aName: RawUtf8; aKind: integer);
  var
    before, waited: integer;
    raised: boolean;
  begin
    before := provider.Count;
    raised := false;
    try
      case aKind of
        0:
          openaiRef.ChatComplete(req);
        1:
          openaiRef.ChatStream(req, nil);
        2:
          openai.Embeddings('m', inputs);
        3:
          anthropic.ChatComplete(req);
        4:
          anthropic.ChatStream(req, nil);
      else
        LlmGet(config, '/balance');
      end;
    except
      on ELlmClient do
        raised := true;
    end;
    // the first request may reach the handler late on a loaded machine; a
    // retried one would follow right after the client's timeout of 300 ms
    waited := 0;
    while (provider.Count = before) and (waited < 3000) do
    begin
      SleepHiRes(50);
      inc(waited, 50);
    end;
    SleepHiRes(500);
    CheckUtf8(raised, '%: no answer is an error', [aName]);
    CheckEqual(provider.Count - before, 1, aName + ': sent once');
  end;

begin
  provider := TSlowProvider.Create;
  server := nil;
  try
    port := 0;
    base := 19000 + integer(GetTickCount64 mod 1000);
    for i := 0 to 19 do
    begin
      try
        // loopback only: no firewall prompt on Windows
        server := THttpServer.Create(FormatUtf8('127.0.0.1:%', [base + i]),
          nil, nil, 'llmtest', 4);
        server.OnRequest := provider.OnRequest;
        server.WaitStarted(5);
        port := base + i;
        break;
      except
        on Exception do
          FreeAndNil(server);
      end;
    end;
    if port = 0 then
    begin
      Check(false, 'no free port for the slow provider');
      exit;
    end;
    SetLength(msgs, 1);
    msgs[0] := LlmMessage(lrUser, 'Hi');
    req := LlmChatRequest('m', msgs);
    SetLength(inputs, 1);
    inputs[0] := 'text';
    config := OpenAIConfig('key', 'm');
    config.BaseUrl := FormatUtf8('http://127.0.0.1:%/v1', [port]);
    config.TimeoutMs := 300;
    openai := TLlmClient.Create(config);
    openaiRef := openai; // the interface owns the instance
    config := AnthropicConfig('key', 'm');
    config.BaseUrl := FormatUtf8('http://127.0.0.1:%/v1', [port]);
    config.TimeoutMs := 300;
    anthropic := TAnthropicClient.Create(config);
    Expect('chat', 0);
    Expect('chat stream', 1);
    Expect('embeddings', 2);
    Expect('anthropic', 3);
    Expect('anthropic stream', 4);
    Expect('get', 5);
  finally
    server.Free; // waits for the handlers still sleeping
    provider.Free;
  end;
end;

end.
