// - tests of the Anthropic turn in its own form: ProviderRaw read from a
// response and from a stream, sent back byte for byte, the thinking text in
// Reasoning, StopReason, ContainerId, ApiVersion, and the agent going on after
// a paused turn - against the recorded responses of tests/data/llm
unit test.llm.anthropic.turn;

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
  mormot.core.test,
  mormot.ai.llm.types,
  mormot.ai.llm.sse,
  mormot.ai.llm,
  mormot.ai.llm.anthropic,
  mormot.ai.agent,
  test.llm.agent,
  test.llm.usage;

type
  /// keeps what a stream reports about the turn
  TTurnCollector = class
  public
    Reasoning: RawUtf8;
    StopReason: RawUtf8;
    ContainerId: RawUtf8;
    ProviderRaw: RawUtf8;
    ProviderRawKind: TLlmProviderRawKind;
    Dones: integer;
    ToolDeltas: integer;
    Text: RawUtf8;
    procedure Handle(const aDelta: TLlmStreamDelta);
  end;

  /// reaches the protected header block
  TAnthropicClientAccess = class(TAnthropicClient)
  public
    function HeadersOf(aStream: boolean): RawUtf8;
  end;

  TTestLlmAnthropicTurn = class(TSynTestCase)
  protected
    function Fixture(const aName: RawUtf8): RawUtf8;
    function Stream(const aBody: RawUtf8): TTurnCollector;
  published
    /// a response keeps its content array as written, its thinking text,
    // its stop word and its container
    procedure ResponseKeepsTheTurn;
    /// the turn goes back byte for byte (msg-thinking-tool-followup shows the
    // same content accepted back)
    procedure RequestSendsTheTurnBack;
    /// ProviderRaw that is no JSON array, or of another kind, is not sent
    procedure InvalidRawIsNotSent;
    /// Extra cannot replace the messages
    procedure ExtraCannotReplaceTheMessages;
    /// a stream puts the turn together: thinking with signature, text,
    // tool_use with its input
    procedure StreamPutsTheTurnTogether;
    /// a delta this decoder does not know: no ProviderRaw
    procedure UnknownDeltaGivesNoTurn;
    /// server tool blocks stream their input too: no tool call for the
    // client, but all of them in ProviderRaw
    procedure ServerToolsAreNoToolCalls;
    /// thinking with display omitted: an empty thinking text, its signature
    procedure OmittedThinkingKeepsItsSignature;
    /// ContainerId goes out as container; the agent passes it on
    procedure ContainerGoesBack;
    /// the anthropic-version header follows ApiVersion
    procedure ApiVersionIsSent;
    /// the agent sends a paused turn back and asks again
    procedure AgentGoesOnAfterAPause;
    /// the agent sends the turn with the tool calls back in its own form
    procedure AgentSendsTheToolTurnBack;
  end;


implementation

const
  // SYNTHETIC, not recorded: a paused turn with one server tool call, only
  // to drive the decoding and the agent; no statement about the provider
  SYNTH_PAUSE =
    '{"id":"msg_synthetic","type":"message","role":"assistant","model":"m",' +
    '"content":[{"type":"server_tool_use","id":"srvtoolu_1",' +
    '"name":"web_search","input":{"query":"x"}}],' +
    '"stop_reason":"pause_turn","usage":{"input_tokens":5,"output_tokens":3}}';

  // a stream with a delta type this decoder does not know
  SSE_UNKNOWN_DELTA =
    'data: {"type":"message_start","message":{"role":"assistant",' +
    '"usage":{"input_tokens":5,"output_tokens":1}}}'#10#10 +
    'data: {"type":"content_block_start","index":0,"content_block":' +
    '{"type":"text","text":""}}'#10#10 +
    'data: {"type":"content_block_delta","index":0,"delta":' +
    '{"type":"some_unknown_delta","value":1}}'#10#10 +
    'data: {"type":"content_block_delta","index":0,"delta":' +
    '{"type":"text_delta","text":"x"}}'#10#10 +
    'data: {"type":"content_block_stop","index":0}'#10#10 +
    'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},' +
    '"usage":{"output_tokens":2}}'#10#10 +
    'data: {"type":"message_stop"}'#10#10;


{ TTurnCollector }

procedure TTurnCollector.Handle(const aDelta: TLlmStreamDelta);
begin
  Reasoning := Reasoning + aDelta.ReasoningDelta;
  Text := Text + aDelta.ContentDelta;
  if aDelta.HasToolCall then
    inc(ToolDeltas);
  if aDelta.StopReason <> '' then
    StopReason := aDelta.StopReason;
  if aDelta.ContainerId <> '' then
    ContainerId := aDelta.ContainerId;
  if aDelta.Done then
  begin
    inc(Dones);
    ProviderRaw := aDelta.ProviderRaw;
    ProviderRawKind := aDelta.ProviderRawKind;
  end;
end;


{ TAnthropicClientAccess }

function TAnthropicClientAccess.HeadersOf(aStream: boolean): RawUtf8;
begin
  result := Headers(aStream);
end;


{ TTestLlmAnthropicTurn }

function TTestLlmAnthropicTurn.Fixture(const aName: RawUtf8): RawUtf8;
begin
  result := LoadLlmFixture(aName);
  CheckUtf8(result <> '', 'tests/data/llm/%.body found', [aName]);
end;

function TTestLlmAnthropicTurn.Stream(const aBody: RawUtf8): TTurnCollector;
var
  s: TAnthropicSseStream;
begin
  result := TTurnCollector.Create;
  s := TAnthropicSseStream.Create(result.Handle);
  try
    s.WriteBuffer(pointer(aBody)^, length(aBody));
  finally
    s.Free;
  end;
end;

procedure TTestLlmAnthropicTurn.ResponseKeepsTheTurn;
var
  body: RawUtf8;
  r: TLlmChatResponse;
  v: variant;
begin
  body := Fixture('anthropic/msg-thinking-tool');
  r := ParseAnthropicChatResponse(body);
  Check(r.ProviderRawKind = lprAnthropicContent, 'kind');
  Check(PosEx('"content":' + r.ProviderRaw, body) > 0,
    'the content array as written');
  v := _JsonFast(r.ProviderRaw);
  CheckEqual(_Safe(v)^.Count, 3, 'thinking, text, tool_use');
  CheckEqual(_Safe(v)^._[0]^.U['type'], 'thinking', 'first block');
  Check(_Safe(v)^._[0]^.U['signature'] <> '', 'signature kept');
  CheckEqual(r.Reasoning, _Safe(v)^._[0]^.U['thinking'], 'thinking text');
  Check(IdemPChar(pointer(r.Reasoning), 'I''M WEIGHING'), 'reasoning read');
  CheckEqual(r.StopReason, 'tool_use', 'stop word');
  Check(r.FinishReason = lfrToolCalls, 'finish reason');
  CheckEqual(length(r.ToolCalls), 1, 'tool call');
  CheckEqual(r.ContainerId, '', 'no container');
  r := ParseAnthropicChatResponse(Fixture('anthropic/msg-web-search'));
  CheckEqual(r.ContainerId, 'container_01MKtCUiP4fngNXjn1RWTtK7', 'container');
  Check(PosEx('"server_tool_use"', r.ProviderRaw) > 0, 'server tool blocks');
  r := ParseAnthropicChatResponse(SYNTH_PAUSE);
  Check(r.FinishReason = lfrPauseTurn, 'pause_turn');
  CheckEqual(r.StopReason, 'pause_turn', 'pause word');
end;

procedure TTestLlmAnthropicTurn.RequestSendsTheTurnBack;
var
  r: TLlmChatResponse;
  msgs: TLlmMessageDynArray;
  json: RawUtf8;
  v: variant;
begin
  r := ParseAnthropicChatResponse(Fixture('anthropic/msg-thinking-tool'));
  SetLength(msgs, 3);
  msgs[0] := LlmMessage(lrUser, 'Weather in Berlin or Hamburg?');
  msgs[1] := LlmMessage(lrAssistant, r.Content);
  msgs[1].ToolCalls := r.ToolCalls;
  msgs[1].ProviderRaw := r.ProviderRaw;
  msgs[1].ProviderRawKind := r.ProviderRawKind;
  msgs[2] := LlmMessage(lrTool, '{"temp":3}');
  msgs[2].ToolCallId := r.ToolCalls[0].Id;
  json := AnthropicChatRequestJson(LlmChatRequest('m', msgs), false);
  Check(LlmJsonIsOneValue(json), 'one strict JSON value');
  Check(PosEx('{"role":"assistant","content":' + r.ProviderRaw + '}', json) > 0,
    'the turn byte for byte');
  v := _JsonFast(json);
  CheckEqual(_Safe(v)^.A['messages']^.Count, 3, 'user, assistant, tool');
  CheckEqual(_Safe(v)^.A['messages']^._[2]^.A['content']^._[0]^.U['type'],
    'tool_result', 'tool result after the turn');
  CheckEqual(_Safe(v)^.U['model'], 'm', 'the other members stay');
end;

procedure TTestLlmAnthropicTurn.InvalidRawIsNotSent;
var
  msgs: TLlmMessageDynArray;
  json: RawUtf8;
begin
  SetLength(msgs, 2);
  msgs[0] := LlmMessage(lrUser, 'q');
  msgs[1] := LlmMessage(lrAssistant, 'answer');
  msgs[1].ProviderRaw := '[{"type":"text","text":"x"}],"model":"other"';
  msgs[1].ProviderRawKind := lprAnthropicContent;
  json := AnthropicChatRequestJson(LlmChatRequest('m', msgs), false);
  Check(PosEx('"other"', json) = 0, 'not one JSON array: not sent');
  Check(PosEx('"content":"answer"', json) > 0, 'Content sent instead');
  msgs[1].ProviderRaw := '{"type":"text"}';
  json := AnthropicChatRequestJson(LlmChatRequest('m', msgs), false);
  Check(PosEx('"content":"answer"', json) > 0, 'an object is no content array');
  msgs[1].ProviderRaw := '[{"type":"text","text":"raw"}]';
  msgs[1].ProviderRawKind := lprNone;
  json := AnthropicChatRequestJson(LlmChatRequest('m', msgs), false);
  Check(PosEx('"content":"answer"', json) > 0, 'another kind is ignored');
end;

procedure TTestLlmAnthropicTurn.ExtraCannotReplaceTheMessages;
var
  req: TLlmChatRequest;
  json: RawUtf8;
  v: variant;
begin
  req := LlmChatRequest('m', nil);
  SetLength(req.Messages, 1);
  req.Messages[0] := LlmMessage(lrUser, 'mine');
  req.Extra := _JsonFast('{"messages":[],"top_k":5}');
  json := AnthropicChatRequestJson(req, true);
  v := _JsonFast(json);
  CheckEqual(_Safe(v)^.A['messages']^.Count, 1, 'the request''s messages');
  CheckEqual(_Safe(v)^.I['top_k'], 5, 'the rest of Extra merged');
  Check(_Safe(v)^.B['stream'], 'stream kept');
end;

procedure TTestLlmAnthropicTurn.StreamPutsTheTurnTogether;
var
  c: TTurnCollector;
  v: variant;
  blk: PDocVariantData;
begin
  c := Stream(Fixture('anthropic/msg-stream-thinking'));
  try
    CheckEqual(c.Dones, 1, 'one end');
    CheckEqual(c.StopReason, 'end_turn', 'stop word');
    Check(c.ProviderRawKind = lprAnthropicContent, 'kind');
    v := _JsonFast(c.ProviderRaw);
    CheckEqual(_Safe(v)^.Count, 2, 'thinking and text');
    blk := _Safe(v)^._[0];
    CheckEqual(blk^.U['type'], 'thinking', 'thinking block');
    CheckEqual(blk^.U['thinking'], c.Reasoning,
      'the thinking deltas, also as ReasoningDelta');
    Check(IdemPChar(pointer(c.Reasoning), 'I''M LISTING THE PRIMES'), 'text');
    Check(IdemPChar(pointer(blk^.U['signature']), 'CAQS/GYKEAGKGAI4'),
      'signature from signature_delta');
    CheckEqual(_Safe(v)^._[1]^.U['text'], '17', 'text block');
  finally
    c.Free;
  end;
  c := Stream(Fixture('anthropic/msg-stream-thinking-tool'));
  try
    v := _JsonFast(c.ProviderRaw);
    CheckEqual(_Safe(v)^.Count, 1, 'one tool_use');
    blk := _Safe(v)^._[0];
    CheckEqual(blk^.O['input']^.U['city'], 'Berlin', 'input from partial_json');
    CheckEqual(blk^.O['caller']^.U['type'], 'direct', 'other members kept');
    CheckEqual(c.StopReason, 'tool_use', 'stop word');
  finally
    c.Free;
  end;
end;

procedure TTestLlmAnthropicTurn.UnknownDeltaGivesNoTurn;
var
  c: TTurnCollector;
begin
  c := Stream(SSE_UNKNOWN_DELTA);
  try
    CheckEqual(c.Dones, 1, 'the stream ends');
    CheckEqual(c.ProviderRaw, '', 'no turn rather than a wrong one');
    Check(c.ProviderRawKind = lprNone, 'no kind');
  finally
    c.Free;
  end;
end;

procedure TTestLlmAnthropicTurn.ServerToolsAreNoToolCalls;
var
  c: TTurnCollector;
  v: variant;
  blocks: PDocVariantData;
  i, results: integer;
begin
  c := Stream(Fixture('anthropic/msg-stream-web-search'));
  try
    CheckEqual(c.ToolDeltas, 0, 'server_tool_use is no client tool call');
    Check(c.Text <> '', 'the answer text');
    v := _JsonFast(c.ProviderRaw);
    blocks := _Safe(v);
    CheckEqual(blocks^.Count, 10, 'every block of the turn');
    results := 0;
    for i := 0 to blocks^.Count - 1 do
      if blocks^._[i]^.U['type'] = 'web_search_tool_result' then
        inc(results)
      else if blocks^._[i]^.U['type'] = 'server_tool_use' then
        Check(blocks^._[i]^.O['input']^.Count > 0, 'server tool input');
    CheckEqual(results, 3, 'search results kept whole');
    CheckEqual(c.ContainerId, '', 'no container in this answer');
  finally
    c.Free;
  end;
end;

procedure TTestLlmAnthropicTurn.OmittedThinkingKeepsItsSignature;
var
  c: TTurnCollector;
  v: variant;
begin
  c := Stream(Fixture('anthropic/msg-stream-omitted'));
  try
    CheckEqual(c.Reasoning, '', 'no thinking text');
    v := _JsonFast(c.ProviderRaw);
    CheckEqual(_Safe(v)^._[0]^.U['type'], 'thinking', 'thinking block');
    CheckEqual(_Safe(v)^._[0]^.U['thinking'], '', 'empty');
    Check(_Safe(v)^._[0]^.U['signature'] <> '', 'with its signature');
    CheckEqual(_Safe(v)^._[1]^.U['text'], c.Text, 'the answer');
  finally
    c.Free;
  end;
end;

procedure TTestLlmAnthropicTurn.ContainerGoesBack;
var
  req: TLlmChatRequest;
  json: RawUtf8;
  stub: TStubLlmClient;
  client: ILlmClient;
  agent: TLlmAgent;
  msgs: TLlmMessageDynArray;
  first, source: TLlmChatResponse;
begin
  SetLength(msgs, 1);
  msgs[0] := LlmMessage(lrUser, 'q');
  req := LlmChatRequest('m', msgs);
  json := AnthropicChatRequestJson(req, false);
  Check(PosEx('"container"', json) = 0, 'none without ContainerId');
  source := ParseAnthropicChatResponse(Fixture('anthropic/msg-container-source'));
  CheckEqual(source.ContainerId, 'container_012wVsTMJZuoj1tjCiS9RnYP',
    'the container of the answer');
  req.ContainerId := source.ContainerId;
  json := AnthropicChatRequestJson(req, false);
  Check(PosEx('"container":"container_012wVsTMJZuoj1tjCiS9RnYP"', json) > 0,
    'sent as a string');
  // the agent: the container of a tool round goes into the next request
  stub := TStubLlmClient.Create;
  client := stub;
  first := ParseAnthropicChatResponse(Fixture('anthropic/msg-thinking-tool'));
  first.ContainerId := source.ContainerId;
  stub.Push(first);
  stub.Push(ParseAnthropicChatResponse(
    Fixture('anthropic/msg-thinking-tool-followup')));
  agent := TLlmAgent.Create(client, TLlmCallbackToolbox.Create, 'm');
  try
    agent.Run(msgs);
  finally
    agent.Free;
  end;
  CheckEqual(stub.LastRequest.ContainerId, source.ContainerId,
    'passed on to the next round');
end;

procedure TTestLlmAnthropicTurn.ApiVersionIsSent;
var
  cfg: TLlmProviderConfig;
  c: TAnthropicClientAccess;
begin
  cfg := AnthropicConfig('key', 'm');
  c := TAnthropicClientAccess.Create(cfg);
  try
    Check(PosEx('anthropic-version: ' + ANTHROPIC_VERSION + #13#10,
      c.HeadersOf(false)) > 0, 'the default');
  finally
    c.Free;
  end;
  cfg.ApiVersion := '2026-10-21';
  c := TAnthropicClientAccess.Create(cfg);
  try
    Check(PosEx('anthropic-version: 2026-10-21'#13#10, c.HeadersOf(true)) > 0,
      'ApiVersion');
  finally
    c.Free;
  end;
end;

procedure TTestLlmAnthropicTurn.AgentGoesOnAfterAPause;
var
  stub: TStubLlmClient;
  client: ILlmClient;
  agent: TLlmAgent;
  msgs: TLlmMessageDynArray;
  r, paused: TLlmChatResponse;
  json: RawUtf8;
begin
  stub := TStubLlmClient.Create;
  client := stub;
  paused := ParseAnthropicChatResponse(SYNTH_PAUSE);
  stub.Push(paused);
  stub.Push(ParseAnthropicChatResponse(Fixture('anthropic/msg-basic')));
  agent := TLlmAgent.Create(client, TLlmCallbackToolbox.Create, 'm');
  try
    SetLength(msgs, 1);
    msgs[0] := LlmMessage(lrUser, 'search x');
    r := agent.Run(msgs);
  finally
    agent.Free;
  end;
  CheckEqual(stub.Calls, 2, 'asked again after the pause');
  Check(r.FinishReason = lfrStop, 'the final answer');
  CheckEqual(length(stub.LastRequest.Messages), 2, 'user and paused turn');
  CheckEqual(stub.LastRequest.Messages[1].ProviderRaw, paused.ProviderRaw,
    'the paused turn as it came');
  json := AnthropicChatRequestJson(stub.LastRequest, false);
  Check(PosEx('{"role":"assistant","content":[{"type":"server_tool_use",' +
    '"id":"srvtoolu_1","name":"web_search","input":{"query":"x"}}]}', json) > 0,
    'sent back byte for byte');
end;

procedure TTestLlmAnthropicTurn.AgentSendsTheToolTurnBack;
var
  stub: TStubLlmClient;
  client: ILlmClient;
  agent: TLlmAgent;
  tools: TLlmCallbackToolbox;
  msgs: TLlmMessageDynArray;
  first: TLlmChatResponse;
  json: RawUtf8;
begin
  stub := TStubLlmClient.Create;
  client := stub;
  first := ParseAnthropicChatResponse(Fixture('anthropic/msg-thinking-tool'));
  stub.Push(first);
  stub.Push(ParseAnthropicChatResponse(
    Fixture('anthropic/msg-thinking-tool-followup')));
  tools := TLlmCallbackToolbox.Create;
  agent := TLlmAgent.Create(client, tools, 'm');
  try
    SetLength(msgs, 1);
    msgs[0] := LlmMessage(lrUser, 'Weather?');
    agent.Run(msgs);
  finally
    agent.Free;
  end;
  CheckEqual(stub.Calls, 2, 'tool round and answer');
  CheckEqual(length(stub.LastRequest.Messages), 3, 'user, turn, tool result');
  Check(stub.LastRequest.Messages[1].ProviderRawKind = lprAnthropicContent,
    'turn kind');
  json := AnthropicChatRequestJson(stub.LastRequest, false);
  Check(PosEx('{"role":"assistant","content":' + first.ProviderRaw + '}',
    json) > 0, 'thinking and its signature go back unchanged');
end;

end.
