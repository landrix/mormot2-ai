// - tests of the OpenAI Responses wire (mormot.ai.llm.responses): the request
// built from the neutral record, the items of a turn sent back byte for byte,
// and the response read into the neutral record - against the recorded
// responses of tests/data/llm/openai
unit test.llm.responses;

interface

{$I mormot.defines.inc}

uses
  sysutils,
  classes,
  mormot.core.base,
  mormot.core.os,
  mormot.core.unicode,
  mormot.core.text,
  mormot.core.variants,
  mormot.core.json,
  mormot.core.test,
  mormot.net.http,
  mormot.net.server,
  mormot.ai.llm.types,
  mormot.ai.llm.sse,
  mormot.ai.llm,
  mormot.ai.llm.openai,
  mormot.ai.llm.usage,
  mormot.ai.llm.responses,
  test.llm.usage;

type
  /// keeps what a stream reports
  TResponsesCollector = class
  public
    Deltas, Dones, Finishes, Usages, RawEvents: integer;
    Text, TextAtDone, Reasoning: RawUtf8;
    FinishReason, StopReason: RawUtf8;
    ProviderRaw: RawUtf8;
    ProviderRawKind: TLlmProviderRawKind;
    Calls: TLlmToolCallDynArray;
    Usage: TLlmUsage;
    Detail: TLlmUsageDetail;
    LastRawEvent, RawData, RawNames: RawUtf8;
    /// arguments arrived for a call that had no id yet
    ArgsBeforeId: boolean;
    /// Halt answers true from the first finish reason on
    HaltAtFinish: boolean;
    procedure Handle(const aDelta: TLlmStreamDelta);
    function Halt: boolean;
    procedure HandleRaw(const aEvent, aData, aId: RawUtf8; aIncomplete: boolean);
  end;

  /// a provider that keeps the last request and answers as told
  TResponsesProvider = class
  public
    Count: integer;
    Url, Method, Headers, Body: RawUtf8;
    Status: cardinal;
    Answer, AnswerType: RawUtf8;
    function OnRequest(Ctxt: THttpServerRequestAbstract): cardinal;
  end;

  TTestLlmResponses = class(TSynTestCase)
  protected
    function Fixture(const aName: RawUtf8): RawUtf8;
    // aBody through the decoder in pieces of aChunk bytes (0: at once)
    function Stream(const aBody: RawUtf8; aChunk: integer; out aDone: boolean;
      out aError: RawUtf8): TResponsesCollector;
    function FinalResponse(const aBody: RawUtf8): RawUtf8;
    // the kind of the lekXxx error ParseResponsesResponse raises for aJson,
    // lekUnknown when it raises none
    function ParseKind(const aJson: RawUtf8): TLlmErrorKind;
  published
    /// each neutral field lands in its member of the request
    procedure RequestMapsTheNeutralFields;
    /// a history without the provider's items: the forms responses-history
    // shows accepted
    procedure RequestWritesAPlainHistory;
    /// the items of a recorded turn go back byte for byte, as in the
    // recorded second request (responses-tool-2.request)
    procedure RequestSendsTheItemsBack;
    /// ProviderRaw that is no JSON array, or of another kind, is not sent
    procedure InvalidRawIsNotSent;
    /// response_format in its Chat Completions form becomes text.format
    procedure ResponseFormatIsFlattened;
    /// Extra adds members, but not the input, the store flag or the mode
    procedure ExtraCannotReplaceTheFixedMembers;
    /// a function call after reasoning (responses-tool-1)
    procedure ResponseWithToolCall;
    /// the text answer of the second turn, and a structured one
    procedure ResponseWithText;
    /// status incomplete by max_output_tokens (responses-incomplete)
    procedure ResponseCutByTheTokenLimit;
    /// the usage of every recorded response, against its own numbers
    procedure UsageOfTheRecordings;
    /// an error body, a failed status, a body that is no response
    procedure ErrorsAreSorted;
    /// docs only: a refusal content part
    procedure RefusalIsAContentFilter;
    /// the deltas of a text stream, its one terminal chunk (responses-stream)
    procedure StreamOfText;
    /// two function calls after a reasoning item (responses-stream-tool)
    procedure StreamOfToolCalls;
    /// the summary of the reasoning as deltas (responses-stream-reasoning)
    procedure StreamOfReasoning;
    /// response.incomplete as the terminal event
    procedure StreamCutByTheTokenLimit;
    /// the same deltas however the body is cut into network chunks
    procedure StreamInAnySplit;
    /// a stream without its terminal event; docs only: an error event and
    // response.failed
    procedure StreamEndsAndErrors;
    /// a cancel in the callback of the outcome: no further callback
    procedure StreamHaltedAtTheOutcome;
    /// path, headers and bodies of the four calls, their errors, each sent once
    procedure ClientAgainstALocalServer;
  end;


implementation

function TTestLlmResponses.Fixture(const aName: RawUtf8): RawUtf8;
begin
  result := LoadLlmFixture(aName);
  CheckUtf8(result <> '', 'tests/data/llm/%.body found', [aName]);
end;

function TTestLlmResponses.ParseKind(const aJson: RawUtf8): TLlmErrorKind;
begin
  result := lekUnknown;
  try
    ParseResponsesResponse(aJson);
  except
    on E: ELlmClient do
      result := E.Kind;
  end;
end;

const
  WEATHER_SCHEMA: RawUtf8 = '{"type":"object","properties":{"city":' +
    '{"type":"string"}},"required":["city"]}';

procedure TTestLlmResponses.RequestMapsTheNeutralFields;
var
  req: TLlmChatRequest;
  msgs: TLlmMessageDynArray;
  imgs: TLlmImageDynArray;
  json: RawUtf8;
  v: variant;
  d, input, tool, parts: PDocVariantData;
begin
  SetLength(msgs, 2);
  msgs[0] := LlmMessage(lrSystem, 'Be brief.');
  SetLength(imgs, 2);
  imgs[0] := LlmImageBase64('image/png', 'QUJD');
  imgs[1] := LlmImageUrl('https://example.org/a.png');
  msgs[1] := LlmImageMessage(lrUser, 'What is this?', imgs);
  req := LlmChatRequest('m1', msgs);
  req.MaxTokens := 300;
  req.Temperature := 0.5;
  SetLength(req.Tools, 2);
  req.Tools[0].Name := 'get_weather';
  req.Tools[0].Description := 'Weather of a city';
  req.Tools[0].ParametersJson := WEATHER_SCHEMA;
  req.Tools[1].Name := 'now';
  json := ResponsesRequestJson(req, false);
  Check(LlmJsonIsOneValue(json), 'one strict JSON value');
  v := _JsonFastFloat(json);
  d := _Safe(v);
  CheckEqual(d^.U['model'], 'm1');
  Check(d^.GetValueIndex('store') >= 0, 'store is there');
  Check(not d^.B['store'], 'store:false');
  Check(d^.GetValueIndex('stream') < 0, 'no stream member unless streaming');
  CheckEqual(d^.A['include']^.Count, 1);
  CheckEqual(RawUtf8(d^.A['include']^.ToJson),
    '["reasoning.encrypted_content"]');
  CheckEqual(d^.I['max_output_tokens'], 300);
  CheckSame(d^.D['temperature'], 0.5);
  Check(d^.GetValueIndex('max_tokens') < 0, 'not the Chat name');
  Check(d^.GetValueIndex('messages') < 0, 'not the Chat member');
  input := d^.A['input'];
  CheckEqual(input^.Count, 2, 'the system message stays an item');
  CheckEqual(input^._[0]^.U['role'], 'system');
  CheckEqual(input^._[0]^.U['content'], 'Be brief.');
  CheckEqual(input^._[1]^.U['role'], 'user');
  parts := input^._[1]^.A['content'];
  CheckEqual(parts^.Count, 3, 'text and two images');
  CheckEqual(parts^._[0]^.U['type'], 'input_text');
  CheckEqual(parts^._[0]^.U['text'], 'What is this?');
  CheckEqual(parts^._[1]^.U['type'], 'input_image');
  CheckEqual(parts^._[1]^.U['image_url'], 'data:image/png;base64,QUJD');
  CheckEqual(parts^._[2]^.U['image_url'], 'https://example.org/a.png');
  CheckEqual(d^.A['tools']^.Count, 2);
  tool := d^.A['tools']^._[0];
  CheckEqual(tool^.U['type'], 'function', 'a flat function tool');
  CheckEqual(tool^.U['name'], 'get_weather');
  CheckEqual(tool^.U['description'], 'Weather of a city');
  CheckEqual(tool^.O['parameters']^.A['required']^.Count, 1);
  Check(tool^.GetValueIndex('function') < 0, 'not the Chat nesting');
  Check(tool^.GetValueIndex('strict') < 0, 'strict is left to the provider');
  tool := d^.A['tools']^._[1];
  CheckEqual(tool^.O['parameters']^.U['type'], 'object',
    'a tool without parameters gets an empty schema');
  // the mode and the defaults
  json := ResponsesRequestJson(LlmChatRequest('m1', msgs), true);
  v := _JsonFastFloat(json);
  Check(_Safe(v)^.B['stream'], 'stream:true when streaming');
  Check(_Safe(v)^.GetValueIndex('max_output_tokens') < 0, 'no cap by default');
  Check(_Safe(v)^.GetValueIndex('temperature') < 0, 'no temperature by default');
  Check(_Safe(v)^.GetValueIndex('tools') < 0, 'no tools member without tools');
  Check(_Safe(v)^.GetValueIndex('text') < 0, 'no text member without a format');
end;

procedure TTestLlmResponses.RequestWritesAPlainHistory;
var
  msgs: TLlmMessageDynArray;
  json: RawUtf8;
  v: variant;
  input: PDocVariantData;
begin
  SetLength(msgs, 6);
  msgs[0] := LlmMessage(lrUser, 'Hello.');
  msgs[1] := LlmMessage(lrAssistant, 'Hello, how can I help?');
  msgs[2] := LlmMessage(lrUser, 'What is the weather in Berlin?');
  msgs[3] := LlmMessage(lrAssistant, '');
  SetLength(msgs[3].ToolCalls, 2);
  msgs[3].ToolCalls[0].Id := 'call_1';
  msgs[3].ToolCalls[0].Name := 'get_weather';
  msgs[3].ToolCalls[0].ArgumentsJson := '{"city":"Berlin"}';
  msgs[3].ToolCalls[1].Id := 'call_2';
  msgs[3].ToolCalls[1].Name := 'now';
  msgs[4] := LlmMessage(lrTool, 'Sunny, 21 degrees Celsius.');
  msgs[4].ToolCallId := 'call_1';
  msgs[5] := LlmMessage(lrTool, '12:00');
  msgs[5].ToolCallId := 'call_2';
  json := ResponsesRequestJson(LlmChatRequest('m', msgs), false);
  Check(LlmJsonIsOneValue(json), 'one strict JSON value');
  v := _JsonFastFloat(json);
  input := _Safe(v)^.A['input'];
  CheckEqual(input^.Count, 7, 'three messages, two calls, two outputs');
  CheckEqual(input^._[1]^.U['role'], 'assistant');
  CheckEqual(input^._[1]^.U['content'], 'Hello, how can I help?',
    'assistant text as a string');
  // an assistant turn that only calls tools writes no empty message
  CheckEqual(input^._[3]^.U['type'], 'function_call');
  CheckEqual(input^._[3]^.U['call_id'], 'call_1');
  CheckEqual(input^._[3]^.U['name'], 'get_weather');
  CheckEqual(input^._[3]^.U['arguments'], '{"city":"Berlin"}',
    'arguments stay a string holding JSON');
  Check(input^._[3]^.GetValueIndex('id') < 0, 'no item id of our own');
  CheckEqual(input^._[4]^.U['arguments'], '{}', 'no arguments: an empty object');
  CheckEqual(input^._[5]^.U['type'], 'function_call_output');
  CheckEqual(input^._[5]^.U['call_id'], 'call_1');
  CheckEqual(input^._[5]^.U['output'], 'Sunny, 21 degrees Celsius.');
  CheckEqual(input^._[6]^.U['call_id'], 'call_2');
  // text beside the calls: the message comes first
  msgs[3].Content := 'Let me look.';
  json := ResponsesRequestJson(LlmChatRequest('m', msgs), false);
  v := _JsonFastFloat(json);
  input := _Safe(v)^.A['input'];
  CheckEqual(input^.Count, 8);
  CheckEqual(input^._[3]^.U['content'], 'Let me look.');
  CheckEqual(input^._[4]^.U['type'], 'function_call');
end;

procedure TTestLlmResponses.RequestSendsTheItemsBack;
var
  r: TLlmChatResponse;
  msgs: TLlmMessageDynArray;
  json, inner, recorded: RawUtf8;
  v, rec: variant;
  input, recInput: PDocVariantData;
  i: PtrInt;
begin
  r := ParseResponsesResponse(Fixture('openai/responses-tool-1'));
  Check(r.ProviderRawKind = lprOpenAIResponsesOutput);
  SetLength(msgs, 3);
  msgs[0] := LlmMessage(lrUser, 'Which city? Use the tool.');
  msgs[1] := LlmMessage(lrAssistant, r.Content);
  msgs[1].ToolCalls := r.ToolCalls;
  msgs[1].ProviderRaw := r.ProviderRaw;
  msgs[1].ProviderRawKind := r.ProviderRawKind;
  msgs[2] := LlmMessage(lrTool, 'Sunny, 21 degrees Celsius.');
  msgs[2].ToolCallId := r.ToolCalls[0].Id;
  json := ResponsesRequestJson(LlmChatRequest('m', msgs), false);
  Check(LlmJsonIsOneValue(json), 'one strict JSON value');
  // the items as the provider wrote them: the array without its brackets
  inner := TrimU(copy(r.ProviderRaw, 2, length(r.ProviderRaw) - 2));
  Check(inner <> '');
  Check(PosEx(',' + inner + ',{"type":"function_call_output"', json) > 0,
    'the items byte for byte, between the user message and the output');
  v := _JsonFastFloat(json);
  input := _Safe(v)^.A['input'];
  // the recorded second request, which the provider accepted
  recorded := LoadLlmFixtureFile('openai/responses-tool-2.request');
  Check(recorded <> '', 'tests/data/llm/openai/responses-tool-2.request found');
  rec := _JsonFastFloat(recorded);
  recInput := _Safe(rec)^.A['input'];
  CheckEqual(input^.Count, recInput^.Count, 'as many items as recorded');
  for i := 1 to recInput^.Count - 1 do
    // item for item the same value (the first is the user prompt)
    CheckEqual(RawUtf8(input^._[i]^.ToJson), RawUtf8(recInput^._[i]^.ToJson),
      'the item as recorded');
  CheckEqual(input^._[1]^.U['type'], 'reasoning');
  Check(input^._[1]^.U['encrypted_content'] <> '', 'with its encrypted content');
  CheckEqual(input^._[2]^.U['type'], 'function_call');
  Check(input^._[2]^.U['id'] <> '', 'the call keeps the item id of the provider');
  // Content and ToolCalls are not written beside the raw items
  CheckEqual(input^._[3]^.U['type'], 'function_call_output');
end;

procedure TTestLlmResponses.InvalidRawIsNotSent;
var
  msgs: TLlmMessageDynArray;
  json: RawUtf8;
  v: variant;
begin
  SetLength(msgs, 2);
  msgs[0] := LlmMessage(lrUser, 'q');
  msgs[1] := LlmMessage(lrAssistant, 'answer');
  msgs[1].ProviderRaw := '[{"type":"message"}],"model":"other"';
  msgs[1].ProviderRawKind := lprOpenAIResponsesOutput;
  json := ResponsesRequestJson(LlmChatRequest('m', msgs), false);
  Check(PosEx('"other"', json) = 0, 'not one JSON array: not sent');
  Check(PosEx('"content":"answer"', json) > 0, 'Content sent instead');
  msgs[1].ProviderRaw := '{"type":"message"}';
  json := ResponsesRequestJson(LlmChatRequest('m', msgs), false);
  Check(PosEx('"content":"answer"', json) > 0, 'an object is no item list');
  // the form of another wire
  msgs[1].ProviderRaw := '[{"type":"text","text":"other wire"}]';
  msgs[1].ProviderRawKind := lprAnthropicContent;
  json := ResponsesRequestJson(LlmChatRequest('m', msgs), false);
  Check(PosEx('other wire', json) = 0, 'another kind: not sent');
  Check(PosEx('"content":"answer"', json) > 0);
  // an empty item list adds nothing, and leaves no stray comma
  msgs[1].ProviderRaw := ' [ ] ';
  msgs[1].ProviderRawKind := lprOpenAIResponsesOutput;
  json := ResponsesRequestJson(LlmChatRequest('m', msgs), false);
  Check(LlmJsonIsOneValue(json), 'still one strict JSON value');
  v := _JsonFastFloat(json);
  CheckEqual(_Safe(v)^.A['input']^.Count, 1, 'only the user message');
end;

procedure TTestLlmResponses.ResponseFormatIsFlattened;
var
  req: TLlmChatRequest;
  msgs: TLlmMessageDynArray;
  v: variant;
  f: PDocVariantData;
begin
  SetLength(msgs, 1);
  msgs[0] := LlmMessage(lrUser, 'q');
  req := LlmChatRequest('m', msgs);
  // the form mormot.ai.llm.structured writes
  req.ResponseFormat := '{"type":"json_schema","json_schema":{"name":"verdict",' +
    '"strict":true,"schema":{"type":"object","properties":{"prime":' +
    '{"type":"boolean"}},"required":["prime"],"additionalProperties":false}}}';
  v := _JsonFastFloat(ResponsesRequestJson(req, false));
  f := _Safe(v)^.O['text']^.O['format'];
  CheckEqual(f^.U['type'], 'json_schema');
  CheckEqual(f^.U['name'], 'verdict', 'name beside type');
  Check(f^.B['strict'], 'strict beside type');
  CheckEqual(f^.O['schema']^.A['required']^.Count, 1, 'schema beside type');
  Check(f^.GetValueIndex('json_schema') < 0, 'no nesting left');
  Check(_Safe(v)^.GetValueIndex('response_format') < 0, 'not the Chat member');
  // json_object, and a form that is flat already, stay
  req.ResponseFormat := '{"type":"json_object"}';
  v := _JsonFastFloat(ResponsesRequestJson(req, false));
  CheckEqual(RawUtf8(_Safe(v)^.O['text']^.O['format']^.ToJson),
    '{"type":"json_object"}');
  req.ResponseFormat := '{"type":"json_schema","name":"n","schema":{}}';
  v := _JsonFastFloat(ResponsesRequestJson(req, false));
  CheckEqual(_Safe(v)^.O['text']^.O['format']^.U['name'], 'n');
  // no object: no text member
  req.ResponseFormat := '"json"';
  v := _JsonFastFloat(ResponsesRequestJson(req, false));
  Check(_Safe(v)^.GetValueIndex('text') < 0);
end;

procedure TTestLlmResponses.ExtraCannotReplaceTheFixedMembers;
var
  req: TLlmChatRequest;
  msgs: TLlmMessageDynArray;
  v: variant;
  d: PDocVariantData;
begin
  SetLength(msgs, 1);
  msgs[0] := LlmMessage(lrUser, 'the real question');
  req := LlmChatRequest('m', msgs);
  req.Extra := _JsonFast('{"input":"smuggled","store":true,"stream":true,' +
    '"reasoning":{"effort":"low"},"include":[]}');
  v := _JsonFastFloat(ResponsesRequestJson(req, false));
  d := _Safe(v);
  CheckEqual(d^.A['input']^.Count, 1, 'the input stays the conversation');
  CheckEqual(d^.A['input']^._[0]^.U['content'], 'the real question');
  Check(not d^.B['store'], 'store stays false');
  Check(d^.GetValueIndex('stream') < 0, 'the mode is the method called');
  CheckEqual(d^.O['reasoning']^.U['effort'], 'low', 'other members are added');
  CheckEqual(d^.A['include']^.Count, 1, 'an emptied include is filled again');
  CheckEqual(d^.A['include']^.ToJson, '["reasoning.encrypted_content"]');
  // an include of the caller (the gateway recording resp-logprobs-1 asks for
  // this value) keeps its value and gets the one for the reasoning items
  req.Extra := _JsonFast('{"include":["message.output_text.logprobs"]}');
  v := _JsonFastFloat(ResponsesRequestJson(req, false));
  CheckEqual(_Safe(v)^.A['include']^.ToJson,
    '["message.output_text.logprobs","reasoning.encrypted_content"]');
  req.Extra := _JsonFast('{"include":["reasoning.encrypted_content"]}');
  v := _JsonFastFloat(ResponsesRequestJson(req, false));
  CheckEqual(_Safe(v)^.A['include']^.Count, 1, 'not twice');
  req.Extra := _JsonFast('{"include":null,"reasoning":{"effort":"low"}}');
  v := _JsonFastFloat(ResponsesRequestJson(req, false));
  CheckEqual(_Safe(v)^.A['include']^.ToJson, '["reasoning.encrypted_content"]');
  req.Extra := _JsonFast('{"input":"smuggled","store":true,"stream":true,' +
    '"reasoning":{"effort":"low"},"include":[]}');
  v := _JsonFastFloat(ResponsesRequestJson(req, true));
  Check(_Safe(v)^.B['stream'], 'streaming stays streaming');
  req.Extra := _JsonFast('{"stream":false}');
  v := _JsonFastFloat(ResponsesRequestJson(req, true));
  Check(_Safe(v)^.B['stream'], 'Extra cannot switch the stream off');
end;

procedure TTestLlmResponses.ResponseWithToolCall;
var
  body: RawUtf8;
  r: TLlmChatResponse;
  v: variant;
  call: PDocVariantData;
begin
  body := Fixture('openai/responses-tool-1');
  r := ParseResponsesResponse(body);
  v := _JsonFast(body);
  CheckEqual(r.Content, '', 'no text beside the call');
  CheckEqual(length(r.ToolCalls), 1);
  call := _Safe(v)^.A['output']^._[1];
  CheckEqual(r.ToolCalls[0].Id, call^.U['call_id'], 'answered by call_id');
  Check(r.ToolCalls[0].Id <> call^.U['id'], 'not by the item id');
  CheckEqual(r.ToolCalls[0].Name, 'get_weather');
  CheckEqual(r.ToolCalls[0].ArgumentsJson, call^.U['arguments']);
  Check(IsValidJson(r.ToolCalls[0].ArgumentsJson), 'the arguments are JSON');
  Check(r.FinishReason = lfrToolCalls);
  CheckEqual(r.StopReason, 'completed');
  CheckEqual(r.Reasoning,
    _Safe(v)^.A['output']^._[0]^.A['summary']^._[0]^.U['text'],
    'the summary of the reasoning item');
  Check(r.Reasoning <> '');
  Check(r.ProviderRawKind = lprOpenAIResponsesOutput);
  Check(PosEx(r.ProviderRaw, body) > 0, 'the output as written in the body');
  Check(r.ProviderRaw[1] = '[');
  Check(r.ProviderRaw[length(r.ProviderRaw)] = ']', 'no whitespace kept after it');
  CheckEqual(r.Model, _Safe(v)^.U['model']);
  Check(_Safe(r.Raw)^.U['id'] <> '', 'the whole payload in Raw');
end;

procedure TTestLlmResponses.ResponseWithText;
var
  body: RawUtf8;
  r: TLlmChatResponse;
  v: variant;
begin
  body := Fixture('openai/responses-tool-2');
  r := ParseResponsesResponse(body);
  v := _JsonFast(body);
  CheckEqual(r.Content,
    _Safe(v)^.A['output']^._[0]^.A['content']^._[0]^.U['text']);
  Check(r.Content <> '');
  CheckEqual(length(r.ToolCalls), 0);
  Check(r.FinishReason = lfrStop);
  CheckEqual(r.StopReason, 'completed');
  CheckEqual(r.Reasoning, '', 'no reasoning item in this turn');
  // a structured answer is the text of the message
  r := ParseResponsesResponse(Fixture('openai/responses-schema'));
  v := _JsonFast(r.Content);
  Check(_Safe(v)^.GetValueIndex('prime') >= 0, 'the object of the schema');
  Check(r.FinishReason = lfrStop);
  // the answer to the plain history
  r := ParseResponsesResponse(Fixture('openai/responses-history'));
  Check(r.Content <> '');
  Check(r.FinishReason = lfrStop);
end;

procedure TTestLlmResponses.ResponseCutByTheTokenLimit;
var
  r: TLlmChatResponse;
begin
  r := ParseResponsesResponse(Fixture('openai/responses-incomplete'));
  Check(r.FinishReason = lfrLength);
  CheckEqual(r.StopReason, 'max_output_tokens');
  Check(r.Content <> '', 'the text up to the cut');
  CheckEqual(r.Usage.CompletionTokens, 16, 'the cap of the request');
  // the words of the other states
  CheckEqual(ResponsesFinishWord('incomplete', 'content_filter', false, false),
    'content_filter');
  CheckEqual(ResponsesFinishWord('incomplete', 'other', false, false), 'stop');
  CheckEqual(ResponsesFinishWord('incomplete', 'max_output_tokens', true, false),
    'length', 'a cut answer is cut, calls or not');
  CheckEqual(ResponsesFinishWord('completed', '', true, false), 'tool_calls');
  CheckEqual(ResponsesFinishWord('completed', '', false, false), 'stop');
  CheckEqual(ResponsesFinishWord('in_progress', '', false, false), '');
  CheckEqual(ResponsesStopWord('incomplete', '', false), 'incomplete');
  CheckEqual(ResponsesStopWord('completed', 'ignored', false), 'completed');
end;

procedure TTestLlmResponses.UsageOfTheRecordings;
const
  NAMES: array[0..4] of RawUtf8 = ('openai/responses-tool-1',
    'openai/responses-tool-2', 'openai/responses-schema',
    'openai/responses-history', 'openai/responses-incomplete');
var
  i: PtrInt;
  body: RawUtf8;
  r: TLlmChatResponse;
  v: variant;
  u: PDocVariantData;
begin
  for i := 0 to high(NAMES) do
  begin
    body := Fixture(NAMES[i]);
    r := ParseResponsesResponse(body);
    v := _JsonFast(body);
    u := _Safe(v)^.O['usage'];
    CheckUtf8(u^.I['input_tokens'] > 0, '% has usage', [NAMES[i]]);
    CheckEqual(r.Usage.PromptTokens, u^.I['input_tokens'], NAMES[i]);
    CheckEqual(r.Usage.CompletionTokens, u^.I['output_tokens'], NAMES[i]);
    CheckEqual(r.Usage.TotalTokens, u^.I['total_tokens'], NAMES[i]);
    CheckUtf8(r.UsageDetail.Known <> [], '% has the parts', [NAMES[i]]);
    CheckEqual(LlmUsageInput(r.UsageDetail), u^.I['input_tokens'], NAMES[i]);
    CheckEqual(LlmUsageOutput(r.UsageDetail), u^.I['output_tokens'], NAMES[i]);
  end;
end;

procedure TTestLlmResponses.ErrorsAreSorted;
begin
  // the error body of the endpoint, should it arrive with a 2xx
  Check(ParseKind(Fixture('openai/responses-err-400')) = lekProvider);
  Check(ParseKind(Fixture('openai/responses-stream-err')) = lekProvider);
  // docs only: a response that failed
  Check(ParseKind('{"id":"r","status":"failed","error":{"code":"server_error",' +
    '"message":"boom"},"output":[]}') = lekProvider);
  Check(ParseKind('{"id":"r","status":"failed","error":null,"output":[]}') =
    lekProvider, 'failed counts without an error object');
  // "error":null is no error (every recorded response has it)
  Check(ParseKind('{"status":"completed","error":null,"output":[]}') =
    lekUnknown);
  // no response
  Check(ParseKind('[1,2]') = lekProtocol);
  Check(ParseKind('not json') = lekProtocol);
  Check(ParseKind('{"status":"completed","output":null}') = lekProtocol);
  Check(ParseKind('{"status":"completed"}') = lekProtocol);
end;

procedure TTestLlmResponses.RefusalIsAContentFilter;
var
  r: TLlmChatResponse;
begin
  r := ParseResponsesResponse('{"status":"completed","output":[{"type":' +
    '"message","role":"assistant","content":[{"type":"refusal","refusal":' +
    '"I cannot help with that."}]}]}');
  Check(r.FinishReason = lfrContentFilter);
  CheckEqual(r.StopReason, 'refusal');
  CheckEqual(r.Content, '', 'the refusal is not the answer');
  CheckEqual(ResponsesFinishWord('completed', '', true, true), 'content_filter');
end;


{ ************ the stream }

procedure TResponsesCollector.Handle(const aDelta: TLlmStreamDelta);
begin
  inc(Deltas);
  Text := Text + aDelta.ContentDelta;
  Reasoning := Reasoning + aDelta.ReasoningDelta;
  if aDelta.HasToolCall then
  begin
    if aDelta.ToolCallIndex >= length(Calls) then
      SetLength(Calls, aDelta.ToolCallIndex + 1);
    // the id has to be there from an earlier delta, not from this one
    if (aDelta.ToolCallArgsDelta <> '') and
       (Calls[aDelta.ToolCallIndex].Id = '') then
      ArgsBeforeId := true;
    if aDelta.ToolCallId <> '' then
      Calls[aDelta.ToolCallIndex].Id := aDelta.ToolCallId;
    if aDelta.ToolCallName <> '' then
      Calls[aDelta.ToolCallIndex].Name := aDelta.ToolCallName;
    Calls[aDelta.ToolCallIndex].ArgumentsJson :=
      Calls[aDelta.ToolCallIndex].ArgumentsJson + aDelta.ToolCallArgsDelta;
  end;
  if aDelta.FinishReason <> '' then
  begin
    inc(Finishes);
    FinishReason := aDelta.FinishReason;
    StopReason := aDelta.StopReason;
  end;
  if aDelta.HasUsage then
  begin
    inc(Usages);
    Usage := aDelta.Usage;
    Detail := aDelta.UsageDetail;
  end;
  if aDelta.Done then
  begin
    inc(Dones);
    ProviderRaw := aDelta.ProviderRaw;
    ProviderRawKind := aDelta.ProviderRawKind;
    TextAtDone := Text;
  end;
end;

procedure TResponsesCollector.HandleRaw(const aEvent, aData, aId: RawUtf8;
  aIncomplete: boolean);
begin
  inc(RawEvents);
  LastRawEvent := aEvent;
  RawData := RawData + aData + #10; // one line per event
  RawNames := RawNames + aEvent + #10;
end;

function TResponsesCollector.Halt: boolean;
begin
  result := HaltAtFinish and (Finishes > 0);
end;

function TTestLlmResponses.Stream(const aBody: RawUtf8; aChunk: integer;
  out aDone: boolean; out aError: RawUtf8): TResponsesCollector;
var
  s: TResponsesSseStream;
  p, n: PtrInt;
begin
  result := TResponsesCollector.Create;
  s := TResponsesSseStream.Create(result.Handle);
  try
    if aChunk <= 0 then
      aChunk := length(aBody);
    p := 0;
    while p < length(aBody) do
    begin
      n := length(aBody) - p;
      if n > aChunk then
        n := aChunk;
      s.WriteBuffer(PByteArray(aBody)[p], n);
      inc(p, n);
    end;
    s.Flush;
    aDone := s.Done;
    aError := s.StreamError;
    CheckEqual(s.FullText, result.Text, 'FullText is the text of the deltas');
  finally
    s.Free;
  end;
end;

// the response object of the last event of a recorded stream
function TTestLlmResponses.FinalResponse(const aBody: RawUtf8): RawUtf8;
var
  p: PtrInt;
  data: RawUtf8;
  b, e: PUtf8Char;
begin
  result := '';
  p := 0;
  repeat
    if PosEx(#10'data: ', aBody, p + 1) = 0 then
      break;
    p := PosEx(#10'data: ', aBody, p + 1);
  until false;
  if p = 0 then
    exit;
  data := TrimU(copy(aBody, p + 7, maxInt));
  if LlmJsonMember(pointer(data), 'response', b, e) = 1 then
    FastSetString(result, b, e - b);
end;

procedure TTestLlmResponses.StreamOfText;
var
  body: RawUtf8;
  c: TResponsesCollector;
  r: TLlmChatResponse;
  done: boolean;
  err: RawUtf8;
begin
  body := Fixture('openai/responses-stream');
  r := ParseResponsesResponse(FinalResponse(body));
  c := Stream(body, 0, done, err);
  try
    Check(done, 'response.completed ends the stream (no [DONE] line)');
    CheckEqual(err, '');
    Check(c.Text <> '');
    CheckEqual(c.Text, r.Content, 'the deltas give the text of the response');
    CheckEqual(c.TextAtDone, c.Text, 'no text after the terminal chunk');
    CheckEqual(c.Dones, 1, 'one terminal chunk');
    CheckEqual(c.Finishes, 1, 'one finish reason');
    CheckEqual(c.FinishReason, 'stop');
    CheckEqual(c.StopReason, 'completed');
    CheckEqual(c.Usages, 1, 'usage reported once');
    CheckEqual(c.Usage.TotalTokens, r.Usage.TotalTokens);
    CheckEqual(c.Usage.PromptTokens, r.Usage.PromptTokens);
    Check(c.Detail.Known <> [], 'with its parts');
    CheckEqual(c.ProviderRaw, r.ProviderRaw, 'the turn on the terminal chunk');
    Check(c.ProviderRawKind = lprOpenAIResponsesOutput);
    CheckEqual(length(c.Calls), 0);
  finally
    c.Free;
  end;
end;

procedure TTestLlmResponses.StreamOfToolCalls;
var
  body: RawUtf8;
  c: TResponsesCollector;
  r: TLlmChatResponse;
  done: boolean;
  err: RawUtf8;
  i: PtrInt;
begin
  body := Fixture('openai/responses-stream-tool');
  r := ParseResponsesResponse(FinalResponse(body));
  CheckEqual(length(r.ToolCalls), 2, 'the recording holds two calls');
  c := Stream(body, 0, done, err);
  try
    Check(done);
    CheckEqual(length(c.Calls), 2, 'a slot per call, the reasoning item has none');
    for i := 0 to high(c.Calls) do
      if i <= high(r.ToolCalls) then
      begin
        CheckEqual(c.Calls[i].Id, r.ToolCalls[i].Id, 'call_id at the start');
        CheckEqual(c.Calls[i].Name, r.ToolCalls[i].Name);
        CheckEqual(c.Calls[i].ArgumentsJson, r.ToolCalls[i].ArgumentsJson,
          'the argument deltas give the arguments of the item');
      end;
    if length(c.Calls) = 2 then
      Check(c.Calls[0].Id <> c.Calls[1].Id);
    Check(not c.ArgsBeforeId, 'the id of a call comes before its arguments');
    CheckEqual(c.FinishReason, 'tool_calls');
    CheckEqual(c.Text, '');
    CheckEqual(c.ProviderRaw, r.ProviderRaw);
    Check(PosEx(c.ProviderRaw, body) > 0, 'the output as written in the stream');
    Check(PosEx('"encrypted_content"', c.ProviderRaw) > 0,
      'with the reasoning item that goes back');
  finally
    c.Free;
  end;
end;

procedure TTestLlmResponses.StreamOfReasoning;
var
  body: RawUtf8;
  c: TResponsesCollector;
  r: TLlmChatResponse;
  done: boolean;
  err: RawUtf8;
begin
  body := Fixture('openai/responses-stream-reasoning');
  r := ParseResponsesResponse(FinalResponse(body));
  c := Stream(body, 0, done, err);
  try
    Check(done);
    Check(r.Reasoning <> '', 'the recording holds a summary');
    CheckEqual(c.Reasoning, r.Reasoning,
      'the summary deltas give the summary of the response');
    CheckEqual(c.Text, r.Content);
    CheckEqual(c.FinishReason, 'stop');
    CheckEqual(c.Usage.CompletionTokens, r.Usage.CompletionTokens);
  finally
    c.Free;
  end;
end;

procedure TTestLlmResponses.StreamCutByTheTokenLimit;
var
  body: RawUtf8;
  c: TResponsesCollector;
  done: boolean;
  err: RawUtf8;
begin
  body := Fixture('openai/responses-stream-incomplete');
  c := Stream(body, 0, done, err);
  try
    Check(done, 'response.incomplete ends the stream too');
    CheckEqual(err, '');
    CheckEqual(c.FinishReason, 'length');
    CheckEqual(c.StopReason, 'max_output_tokens');
    Check(c.Text <> '', 'the text up to the cut');
    CheckEqual(c.Dones, 1);
    CheckEqual(c.Usage.CompletionTokens, 16);
  finally
    c.Free;
  end;
end;

procedure TTestLlmResponses.StreamInAnySplit;
const
  NAMES: array[0..2] of RawUtf8 = ('openai/responses-stream-tool',
    'openai/responses-stream-reasoning', 'openai/responses-stream-incomplete');
  CHUNKS: array[0..4] of integer = (1, 7, 64, 1000, 4096);
var
  n, k, c: PtrInt;
  body: RawUtf8;
  whole, part: TResponsesCollector;
  done: boolean;
  err: RawUtf8;
begin
  for n := 0 to high(NAMES) do
  begin
    body := Fixture(NAMES[n]);
    whole := Stream(body, 0, done, err);
    try
      for k := 0 to high(CHUNKS) do
      begin
        part := Stream(body, CHUNKS[k], done, err);
        try
          CheckUtf8(done, '% in chunks of %: done', [NAMES[n], CHUNKS[k]]);
          CheckEqual(part.Text, whole.Text, NAMES[n]);
          CheckEqual(part.Reasoning, whole.Reasoning, NAMES[n]);
          CheckEqual(part.Deltas, whole.Deltas, NAMES[n]);
          CheckEqual(part.ProviderRaw, whole.ProviderRaw, NAMES[n]);
          CheckEqual(part.FinishReason, whole.FinishReason, NAMES[n]);
          CheckEqual(length(part.Calls), length(whole.Calls), NAMES[n]);
          CheckEqual(part.StopReason, whole.StopReason, NAMES[n]);
          CheckEqual(part.Usage.TotalTokens, whole.Usage.TotalTokens, NAMES[n]);
          CheckEqual(part.Finishes, 1, NAMES[n]);
          CheckEqual(part.Dones, 1, NAMES[n]);
          CheckUtf8(part.ArgsBeforeId = whole.ArgsBeforeId, '%: id before arguments',
            [NAMES[n]]);
          if length(part.Calls) = length(whole.Calls) then
            for c := 0 to high(whole.Calls) do
            begin
              CheckEqual(part.Calls[c].Id, whole.Calls[c].Id, NAMES[n]);
              CheckEqual(part.Calls[c].Name, whole.Calls[c].Name, NAMES[n]);
              CheckEqual(part.Calls[c].ArgumentsJson, whole.Calls[c].ArgumentsJson,
                NAMES[n]);
            end;
        finally
          part.Free;
        end;
      end;
    finally
      whole.Free;
    end;
  end;
end;

procedure TTestLlmResponses.StreamEndsAndErrors;
var
  body, cut: RawUtf8;
  c: TResponsesCollector;
  done: boolean;
  err: RawUtf8;
  p: PtrInt;
begin
  // the stream ends before its terminal event: not done, whatever came
  body := Fixture('openai/responses-stream');
  p := PosEx('event: response.completed', body);
  Check(p > 0);
  cut := copy(body, 1, p - 1);
  c := Stream(cut, 0, done, err);
  try
    Check(not done, 'no terminal event: the stream is not done');
    CheckEqual(err, '');
    Check(c.Text <> '', 'the text so far was handed out');
    CheckEqual(c.Dones, 0);
    CheckEqual(c.Finishes, 0);
  finally
    c.Free;
  end;
  // response.output_text.done finalizes a part, it does not end the stream
  c := Stream(cut + 'event: response.output_text.done'#10 +
    'data: {"type":"response.output_text.done","text":"x"}'#10#10, 0, done, err);
  try
    Check(not done);
  finally
    c.Free;
  end;
  // docs only: an error event
  c := Stream(cut + 'event: error'#10 +
    'data: {"type":"error","code":"server_error","message":"boom"}'#10#10,
    0, done, err);
  try
    Check(not done, 'an error event does not complete the stream');
    CheckEqual(err, 'boom');
    CheckEqual(c.Dones, 0);
  finally
    c.Free;
  end;
  // nothing is reported after it, whatever the provider still sends
  c := Stream('event: error'#10 +
    'data: {"type":"error","code":"server_error","message":"boom"}'#10#10 +
    'event: response.output_text.delta'#10 +
    'data: {"type":"response.output_text.delta","delta":"late"}'#10#10,
    0, done, err);
  try
    CheckEqual(err, 'boom');
    CheckEqual(c.Deltas, 0, 'no delta after the error');
    CheckEqual(c.Text, '');
  finally
    c.Free;
  end;
  // docs only: response.failed
  c := Stream(cut + 'event: response.failed'#10 +
    'data: {"type":"response.failed","response":{"status":"failed",' +
    '"error":{"code":"server_error","message":"went wrong"},"output":[]}}'#10#10,
    0, done, err);
  try
    Check(not done);
    Check(PosEx('went wrong', err) > 0, 'the message of the provider');
    CheckEqual(c.Dones, 0);
    CheckEqual(c.Finishes, 0);
  finally
    c.Free;
  end;
  // a terminal event without its response object
  c := Stream(cut + 'event: response.completed'#10 +
    'data: {"type":"response.completed"}'#10#10, 0, done, err);
  try
    Check(not done);
    Check(err <> '');
  finally
    c.Free;
  end;
  // argument deltas of an item that never started are dropped
  c := Stream('data: {"type":"response.function_call_arguments.delta",' +
    '"output_index":3,"delta":"{}"}'#10#10, 0, done, err);
  try
    CheckEqual(length(c.Calls), 0);
    CheckEqual(c.Deltas, 0);
  finally
    c.Free;
  end;
end;


procedure TTestLlmResponses.StreamHaltedAtTheOutcome;
var
  body: RawUtf8;
  c: TResponsesCollector;
  s: TResponsesSseStream;
  halt: integer;
begin
  body := Fixture('openai/responses-stream-tool');
  for halt := 0 to 1 do
  begin
    c := TResponsesCollector.Create;
    s := TResponsesSseStream.Create(c.Handle);
    try
      c.HaltAtFinish := halt = 1;
      s.OnHalt := c.Halt;
      s.WriteBuffer(pointer(body)^, length(body));
      s.Flush;
      CheckEqual(c.Finishes, 1, 'the outcome is reported');
      CheckEqual(c.Usages, 1);
      // without the cancel the terminal chunk follows; with it, nothing
      CheckEqual(c.Dones, 1 - halt);
      if halt = 1 then
        CheckEqual(c.ProviderRaw, '', 'no chunk after the cancel');
    finally
      s.Free;
      c.Free;
    end;
  end;
end;


{ ************ the client against a local server }

function TResponsesProvider.OnRequest(Ctxt: THttpServerRequestAbstract): cardinal;
begin
  LockedInc32(@Count);
  Url := Ctxt.Url;
  Method := Ctxt.Method;
  Headers := Ctxt.InHeaders;
  Body := Ctxt.InContent;
  Ctxt.OutContent := Answer;
  Ctxt.OutContentType := AnswerType;
  result := Status;
end;

// the event names and the data (each with LF) of a recorded stream whose
// events are one event: line and one data: line each, as the recordings are
procedure RawLines(const aBody: RawUtf8; out aNames, aDatas: RawUtf8;
  out aEvents: integer);
var
  p, e: PtrInt;
  line: RawUtf8;
begin
  aNames := '';
  aDatas := '';
  aEvents := 0;
  p := 1;
  while p <= length(aBody) do
  begin
    e := PosEx(#10, aBody, p);
    if e = 0 then
      e := length(aBody) + 1;
    line := copy(aBody, p, e - p);
    if copy(line, 1, 7) = 'event: ' then
    begin
      aNames := aNames + copy(line, 8, maxInt) + #10;
      inc(aEvents);
    end
    else if copy(line, 1, 6) = 'data: ' then
      aDatas := aDatas + copy(line, 7, maxInt) + #10;
    p := e + 1;
  end;
end;

procedure TTestLlmResponses.ClientAgainstALocalServer;
var
  provider: TResponsesProvider;
  server: THttpServer;
  port, base, i: integer;
  config: TLlmProviderConfig;
  client: TResponsesClient;
  ref: ILlmClient;
  msgs: TLlmMessageDynArray;
  req: TLlmChatRequest;
  r: TLlmChatResponse;
  c: TResponsesCollector;
  raw, sent, names, datas: RawUtf8;
  events: integer;
  v: variant;
  kind: TLlmErrorKind;
  status: integer;
  errBody: RawUtf8;
begin
  provider := TResponsesProvider.Create;
  server := nil;
  c := TResponsesCollector.Create;
  try
    port := 0;
    base := 20000 + integer(GetTickCount64 mod 1000);
    for i := 0 to 19 do
    begin
      try
        // loopback only: no firewall prompt on Windows
        server := THttpServer.Create(FormatUtf8('127.0.0.1:%', [base + i]),
          nil, nil, 'llmtest', 2);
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
      Check(false, 'no free port for the provider');
      exit;
    end;
    config := OpenAIResponsesConfig('the-key', 'm');
    CheckEqual(config.BaseUrl, 'https://api.openai.com/v1');
    Check(config.AuthScheme = lasBearer);
    CheckEqual(config.DefaultModel, 'm');
    config.BaseUrl := FormatUtf8('http://127.0.0.1:%/v1', [port]);
    config.TimeoutMs := 5000;
    client := TResponsesClient.Create(config);
    ref := client; // the interface owns the instance
    CheckEqual(ref.Config.BaseUrl, config.BaseUrl);
    SetLength(msgs, 1);
    msgs[0] := LlmMessage(lrUser, 'Hi');
    req := LlmChatRequest('m', msgs);
    // ChatComplete
    provider.Status := HTTP_SUCCESS;
    provider.AnswerType := 'application/json';
    provider.Answer := Fixture('openai/responses-tool-2');
    r := ref.ChatComplete(req);
    CheckEqual(provider.Count, 1, 'sent once');
    CheckEqual(provider.Url, '/v1/responses');
    CheckEqual(provider.Method, 'POST');
    Check(PosEx('Authorization: Bearer the-key', provider.Headers) > 0,
      'the key as a bearer token');
    Check(r.Content <> '');
    Check(r.FinishReason = lfrStop);
    v := _JsonFast(provider.Body);
    Check(_Safe(v)^.GetValueIndex('store') >= 0);
    Check(not _Safe(v)^.B['store'], 'the request is stateless');
    Check(_Safe(v)^.GetValueIndex('stream') < 0);
    // ChatStream
    provider.AnswerType := 'text/event-stream';
    provider.Answer := Fixture('openai/responses-stream-tool');
    ref.ChatStream(req, c.Handle);
    CheckEqual(provider.Count, 2);
    CheckEqual(provider.Url, '/v1/responses');
    Check(PosEx('Accept: text/event-stream', provider.Headers) > 0);
    v := _JsonFast(provider.Body);
    Check(_Safe(v)^.B['stream'], 'the request asks for a stream');
    CheckEqual(length(c.Calls), 2);
    CheckEqual(c.Dones, 1);
    // CreateRaw: both bodies unchanged, nothing added
    sent := '{"model":"m", "input":"raw"  }';
    provider.AnswerType := 'application/json';
    provider.Answer := Fixture('openai/responses-schema');
    raw := client.CreateRaw(sent);
    CheckEqual(provider.Count, 3);
    CheckEqual(provider.Body, sent, 'the body as the caller wrote it');
    CheckEqual(raw, provider.Answer, 'the answer as the provider wrote it');
    CheckEqual(provider.Url, '/v1/responses');
    // StreamRaw: the events themselves
    provider.AnswerType := 'text/event-stream';
    provider.Answer := Fixture('openai/responses-stream-incomplete');
    sent := '{"model":"m","stream":true,"input":"raw"}';
    c.RawEvents := 0;
    c.RawNames := '';
    c.RawData := '';
    client.StreamRaw(sent, c.HandleRaw);
    CheckEqual(provider.Count, 4);
    CheckEqual(provider.Body, sent);
    // every event of the recording, in its order, with its data unchanged
    RawLines(provider.Answer, names, datas, events);
    CheckEqual(events, 24, 'the recording holds 24 events');
    CheckEqual(c.RawEvents, events);
    CheckEqual(c.RawNames, names);
    CheckEqual(c.RawData, datas);
    CheckEqual(c.LastRawEvent, 'response.incomplete');
    // an error status with its body
    provider.Status := HTTP_BADREQUEST;
    provider.AnswerType := 'application/json';
    provider.Answer := Fixture('openai/responses-err-400');
    for i := 0 to 3 do
    begin
      kind := lekUnknown;
      status := 0;
      errBody := '';
      try
        case i of
          0:
            ref.ChatComplete(req);
          1:
            ref.ChatStream(req, c.Handle);
          2:
            client.CreateRaw(sent);
        else
          client.StreamRaw(sent, c.HandleRaw);
        end;
      except
        on E: ELlmClient do
        begin
          kind := E.Kind;
          status := E.HttpStatus;
          errBody := E.Body;
        end;
      end;
      CheckUtf8(kind = lekHttpStatus, 'call %: the status is the error', [i]);
      CheckEqual(status, HTTP_BADREQUEST);
      Check(PosEx('"error"', errBody) > 0, 'with the start of the body');
    end;
    CheckEqual(provider.Count, 8, 'each sent once');
    // a stream that ends before its terminal event
    provider.Status := HTTP_SUCCESS;
    provider.AnswerType := 'text/event-stream';
    provider.Answer := Fixture('openai/responses-stream');
    provider.Answer := copy(provider.Answer, 1,
      PosEx('event: response.completed', provider.Answer) - 1);
    for i := 0 to 1 do
    begin
      kind := lekUnknown;
      try
        if i = 0 then
          ref.ChatStream(req, c.Handle)
        else
          client.StreamRaw(sent, c.HandleRaw);
      except
        on E: ELlmClient do
          kind := E.Kind;
      end;
      CheckUtf8(kind = lekProtocol, 'call %: a cut stream is refused', [i]);
    end;
    // a 2xx body that is no response
    provider.AnswerType := 'application/json';
    provider.Answer := '{"error":{"message":"inside a 200","type":"x"}}';
    kind := lekUnknown;
    try
      ref.ChatComplete(req);
    except
      on E: ELlmClient do
        kind := E.Kind;
    end;
    Check(kind = lekProvider, 'an error inside a 2xx');
    // the raw path hands it back: the caller reads it
    raw := client.CreateRaw(sent);
    CheckEqual(raw, provider.Answer);
  finally
    ref := nil;
    server.Free;
    provider.Free;
    c.Free;
  end;
end;

end.
